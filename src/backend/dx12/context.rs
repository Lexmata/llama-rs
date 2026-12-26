//! DirectX 12 device initialization, pipeline management, buffer management, and command submission.

use std::collections::HashMap;
use std::sync::Mutex;

use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventA, WaitForSingleObject};
use windows::core::Interface;

use crate::backend::BackendError;

/// How long `Drop` waits for the GPU to go idle before giving up. A wedged or
/// removed device must not hang process shutdown.
const DEVICE_TEARDOWN_TIMEOUT_MS: u32 = 5_000;

/// Upper bound on a single dispatch/upload fence wait. A lost or wedged device
/// must surface as an error, not an infinite hang. Generous enough for a large
/// grid-stride dequant on the WARP software rasterizer.
const DISPATCH_TIMEOUT_MS: u32 = 120_000;

/// True when a fence wait completed successfully.
pub(crate) fn fence_wait_ok(status: windows::Win32::Foundation::WAIT_EVENT) -> bool {
    status == WAIT_OBJECT_0
}

/// Word-aligned allocation size and padding for a raw byte buffer, rejecting
/// sizes that cannot be addressed by 32-bit shader offsets.
pub(crate) fn raw_buffer_allocation(len: usize) -> Result<(u64, usize), BackendError> {
    let len = len as u64;
    if len > (u32::MAX - 3) as u64 {
        return Err(BackendError::AllocationFailed(format!(
            "raw buffer of {len} bytes exceeds the 32-bit addressable limit"
        )));
    }
    let size = (len + 3) & !3u64;
    Ok((size, (size - len) as usize))
}

/// Whether a failed hardware adapter/device attempt should fall back to WARP.
/// An explicit WARP request, an explicit non-zero device index, and a prior
/// fallback are all terminal.
pub(crate) fn warp_fallback_allowed(
    prefer_warp: bool,
    device_index: usize,
    already_warp: bool,
) -> bool {
    !prefer_warp && !already_warp && device_index == 0
}

/// Lock a submission mutex, treating a poisoned lock (a panic while it was
/// held) as device poisoning, then reject an already-poisoned device. The
/// poison verdict comes from the `lock()` result itself, so it cannot be
/// raced by a concurrent panic between a check and the acquisition.
pub(crate) fn lock_healthy_impl<'a>(
    fence_value: &'a Mutex<u64>,
    health: &DeviceHealth,
) -> Result<std::sync::MutexGuard<'a, u64>, BackendError> {
    let guard = match fence_value.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            health.poison();
            poisoned.into_inner()
        }
    };
    health.ensure_ok()?;
    Ok(guard)
}

/// Poison flag for a device context, set once a fence signal/wait fails. Kept
/// separate from the COM objects so its state machine is unit-testable without
/// a device.
#[derive(Default)]
pub(crate) struct DeviceHealth(std::sync::atomic::AtomicBool);

impl DeviceHealth {
    /// Mark the device unusable.
    pub(crate) fn poison(&self) {
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// Reject use of a poisoned device.
    pub(crate) fn ensure_ok(&self) -> Result<(), BackendError> {
        if self.0.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(BackendError::OperationFailed(
                "DX12 device poisoned by an earlier fence-wait failure".to_string(),
            ));
        }
        Ok(())
    }
}

/// Core DX12 context holding device, command queue, pipelines, and synchronization primitives.
pub struct Dx12Context {
    pub device: ID3D12Device,
    pub command_queue: ID3D12CommandQueue,
    pub command_allocator: ID3D12CommandAllocator,
    pub pipelines: HashMap<String, ComputePipeline>,
    pub fence: ID3D12Fence,
    pub fence_value: Mutex<u64>,
    pub fence_event: HANDLE,
    /// Name of the adapter the device was actually created on (WARP included).
    pub device_name: String,
    /// True when the device runs on the WARP software rasterizer, either
    /// because it was requested or because the hardware adapter rejected D3D12.
    pub using_warp: bool,
    /// Set once a fence signal/wait fails. The context must not be reused:
    /// the auto-reset `fence_event` can retain a stale signal that makes the
    /// next wait succeed before its work has run, and resetting the command
    /// allocator while a timed-out list is still in flight is a D3D12
    /// violation.
    health: DeviceHealth,
}

/// A compiled compute pipeline with root signature and PSO.
///
/// Root parameter order (must match `create_compute_pipeline` and both dispatch paths):
/// 1. Root constants (`cbuffer ... : register(b0)`), if `root_constant_count > 0`
/// 2. SRV root descriptors (`ByteAddressBuffer ... : register(t0..)`), `num_srv_params` of them
/// 3. UAV root descriptors (`RWStructuredBuffer ... : register(u0..)`), `num_uav_params` of them
///
/// The buffers passed to `dispatch`/`dispatch_persistent` are ordered SRV inputs first,
/// then UAV buffers, matching this parameter order.
pub struct ComputePipeline {
    pub root_signature: ID3D12RootSignature,
    pub pipeline_state: ID3D12PipelineState,
    pub num_srv_params: u32,
    pub num_uav_params: u32,
    pub root_constant_count: u32,
}

/// A GPU buffer with upload, default (UAV), and optional readback heaps.
pub struct GpuBuffer {
    pub default_resource: ID3D12Resource,
    pub upload_resource: Option<ID3D12Resource>,
    pub readback_resource: Option<ID3D12Resource>,
    pub size: u64,
    pub num_elements: usize,
}

impl Dx12Context {
    /// Initialize DX12: create device, command queue, allocator, fence, and load pipelines.
    pub fn new(device_index: usize, prefer_warp: bool) -> Result<Self, BackendError> {
        unsafe { Self::init(device_index, prefer_warp) }
    }

    unsafe fn init(device_index: usize, prefer_warp: bool) -> Result<Self, BackendError> {
        // Create DXGI factory
        let factory: IDXGIFactory4 =
            CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(|e| {
                BackendError::InitializationFailed(format!("CreateDXGIFactory2 failed: {}", e))
            })?;

        // Select an adapter. Prefer a hardware adapter (or WARP when
        // requested), but fall back to WARP when the chosen adapter cannot
        // create a D3D12 device — some virtual/display adapters advertise
        // DXGI without supporting feature level 12.0. WARP is available on
        // every Windows 10+ machine, so the DX12 path stays usable instead of
        // the caller silently dropping to CPU.
        let mut using_warp = prefer_warp;
        let mut adapter = if prefer_warp {
            Self::warp_adapter(&factory)?
        } else {
            match Self::select_adapter(&factory, device_index) {
                Ok(adapter) => adapter,
                Err(e) => {
                    if !warp_fallback_allowed(prefer_warp, device_index, using_warp) {
                        return Err(e);
                    }
                    tracing::warn!("no DX12 hardware adapter ({}); using WARP", e);
                    using_warp = true;
                    Self::warp_adapter(&factory)?
                }
            }
        };

        // Create the device, falling back to WARP only when a hardware adapter
        // rejected feature level 12.0. An explicit WARP request, an already-WARP
        // adapter, or a non-zero device index is terminal.
        let device = match Self::create_device(&adapter) {
            Ok(device) => device,
            Err(e) => {
                if !warp_fallback_allowed(prefer_warp, device_index, using_warp) {
                    return Err(e);
                }
                tracing::warn!(
                    "DX12 hardware adapter rejected feature level 12.0 ({}); using WARP",
                    e
                );
                using_warp = true;
                adapter = Self::warp_adapter(&factory)?;
                Self::create_device(&adapter)?
            }
        };

        // Create compute command queue
        let queue_desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
            Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
            NodeMask: 0,
        };
        let command_queue: ID3D12CommandQueue =
            device.CreateCommandQueue(&queue_desc).map_err(|e| {
                BackendError::InitializationFailed(format!("CreateCommandQueue failed: {}", e))
            })?;

        // Create command allocator
        let command_allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
            .map_err(|e| {
                BackendError::InitializationFailed(format!("CreateCommandAllocator failed: {}", e))
            })?;

        // Create fence for synchronization
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| {
            BackendError::InitializationFailed(format!("CreateFence failed: {}", e))
        })?;

        let fence_event = CreateEventA(None, false, false, None).map_err(|e| {
            BackendError::InitializationFailed(format!("CreateEvent failed: {}", e))
        })?;

        // Load compute pipelines
        let mut pipelines = HashMap::new();
        Self::load_pipelines(&device, &mut pipelines)?;

        let adapter_desc = adapter
            .GetDesc1()
            .map_err(|e| BackendError::InitializationFailed(format!("GetDesc1 failed: {}", e)))?;

        let device_name = String::from_utf16_lossy(
            &adapter_desc.Description[..adapter_desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(adapter_desc.Description.len())],
        );

        if using_warp {
            tracing::warn!(
                "DX12 is running on the WARP software adapter: {} ({} pipelines)",
                device_name.trim(),
                pipelines.len()
            );
        } else {
            tracing::info!(
                "DX12 backend initialized: {} ({} pipelines)",
                device_name.trim(),
                pipelines.len()
            );
        }

        Ok(Self {
            device,
            command_queue,
            command_allocator,
            pipelines,
            fence,
            fence_value: Mutex::new(0),
            fence_event,
            device_name: device_name.trim().to_string(),
            using_warp,
            health: DeviceHealth::default(),
        })
    }

    /// Acquire the submission lock and reject a poisoned context while holding
    /// it. A panic in another thread's critical section (poisoned lock) also
    /// poisons the device, so the recovered guard is never used.
    fn lock_healthy(&self) -> Result<std::sync::MutexGuard<'_, u64>, BackendError> {
        lock_healthy_impl(&self.fence_value, &self.health)
    }

    /// Signal the fence at `value` and block until the GPU reaches it.
    ///
    /// Reports a failed signal or wait (lost/removed device) instead of
    /// returning as if the work had completed, and poisons the context so a
    /// stale auto-reset signal cannot be mistaken for a later op's completion.
    fn signal_and_wait(&self, value: u64) -> Result<(), BackendError> {
        // SAFETY: operates on this context's live queue/fence/event, all
        // created together in `init`; a failure poisons the context so it is
        // never reused.
        unsafe {
            if let Err(e) = self.command_queue.Signal(&self.fence, value) {
                self.health.poison();
                return Err(BackendError::OperationFailed(format!(
                    "Signal fence failed: {}",
                    e
                )));
            }
            if let Err(e) = self.fence.SetEventOnCompletion(value, self.fence_event) {
                self.health.poison();
                return Err(BackendError::OperationFailed(format!(
                    "SetEventOnCompletion failed: {}",
                    e
                )));
            }
            let status = WaitForSingleObject(self.fence_event, DISPATCH_TIMEOUT_MS);
            if !fence_wait_ok(status) {
                self.health.poison();
                return Err(BackendError::OperationFailed(format!(
                    "fence wait failed (status {:?}, fence {})",
                    status, value
                )));
            }
        }
        Ok(())
    }

    /// The WARP software adapter.
    unsafe fn warp_adapter(factory: &IDXGIFactory4) -> Result<IDXGIAdapter1, BackendError> {
        factory.EnumWarpAdapter().map_err(|e| {
            BackendError::InitializationFailed(format!("WARP adapter not available: {}", e))
        })
    }

    /// Create a D3D12 device at feature level 12.0 on `adapter`.
    unsafe fn create_device(adapter: &IDXGIAdapter1) -> Result<ID3D12Device, BackendError> {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(|e| {
            BackendError::InitializationFailed(format!("D3D12CreateDevice failed: {}", e))
        })?;
        device.ok_or_else(|| {
            BackendError::InitializationFailed("D3D12CreateDevice returned no device".to_string())
        })
    }

    /// Select a non-WARP adapter by index.
    unsafe fn select_adapter(
        factory: &IDXGIFactory4,
        device_index: usize,
    ) -> Result<IDXGIAdapter1, BackendError> {
        let mut idx = 0u32;
        let mut found = Vec::new();

        loop {
            match factory.EnumAdapters1(idx) {
                Ok(adapter) => {
                    let desc = match adapter.GetDesc1() {
                        Ok(d) => d,
                        Err(_) => {
                            idx += 1;
                            continue;
                        }
                    };

                    // Skip software/WARP adapters
                    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0 {
                        found.push(adapter);
                    }
                    idx += 1;
                }
                Err(_) => break,
            }
        }

        if found.is_empty() {
            return Err(BackendError::InitializationFailed(
                "No DX12-capable GPU found".to_string(),
            ));
        }

        if device_index >= found.len() {
            return Err(BackendError::InitializationFailed(format!(
                "Device index {} out of range (found {} devices)",
                device_index,
                found.len()
            )));
        }

        Ok(found.into_iter().nth(device_index).unwrap())
    }

    /// Load CSO shaders and create compute pipelines.
    fn load_pipelines(
        device: &ID3D12Device,
        pipelines: &mut HashMap<String, ComputePipeline>,
    ) -> Result<(), BackendError> {
        // Each shader: (name, CSO bytes, num_srv_params, num_uav_params, root_constant_count in
        // 32-bit words). Buffers are bound SRV-first then UAV; see `ComputePipeline` docs.
        let shader_defs: Vec<(&str, &[u8], u32, u32, u32)> = vec![
            (
                "add",
                include_bytes!(concat!(env!("OUT_DIR"), "/add.cso")),
                0,
                3,
                1,
            ),
            (
                "mul",
                include_bytes!(concat!(env!("OUT_DIR"), "/mul.cso")),
                0,
                3,
                1,
            ),
            (
                "scale",
                include_bytes!(concat!(env!("OUT_DIR"), "/scale.cso")),
                0,
                2,
                2,
            ),
            (
                "silu",
                include_bytes!(concat!(env!("OUT_DIR"), "/silu.cso")),
                0,
                2,
                1,
            ),
            (
                "gelu",
                include_bytes!(concat!(env!("OUT_DIR"), "/gelu.cso")),
                0,
                2,
                1,
            ),
            (
                "softmax_max",
                include_bytes!(concat!(env!("OUT_DIR"), "/softmax_max.cso")),
                0,
                2,
                1,
            ),
            (
                "softmax_exp",
                include_bytes!(concat!(env!("OUT_DIR"), "/softmax_exp.cso")),
                0,
                2,
                2,
            ),
            (
                "softmax_div",
                include_bytes!(concat!(env!("OUT_DIR"), "/softmax_div.cso")),
                0,
                1,
                2,
            ),
            (
                "rms_norm_sum",
                include_bytes!(concat!(env!("OUT_DIR"), "/rms_norm_sum.cso")),
                0,
                2,
                1,
            ),
            (
                "rms_norm_scale",
                include_bytes!(concat!(env!("OUT_DIR"), "/rms_norm_scale.cso")),
                0,
                3,
                2,
            ),
            (
                "vec_mat",
                include_bytes!(concat!(env!("OUT_DIR"), "/vec_mat.cso")),
                0,
                3,
                2,
            ),
            (
                "rope",
                include_bytes!(concat!(env!("OUT_DIR"), "/rope.cso")),
                0,
                2,
                10,
            ),
            // Dequant pipelines: HLSL binds `ByteAddressBuffer raw : register(t0)` (SRV) for the
            // packed input, `RWStructuredBuffer<float> result : register(u0)` (UAV) for the f32
            // output, and `cbuffer Params : register(b0)` with a single `int num_blocks` root
            // constant. Buffers must be passed as [raw_input (SRV), result_output (UAV)].
            (
                "dequant_q8_0",
                include_bytes!(concat!(env!("OUT_DIR"), "/dequant_q8_0.cso")),
                1,
                1,
                1,
            ),
            (
                "dequant_q4_k",
                include_bytes!(concat!(env!("OUT_DIR"), "/dequant_q4_k.cso")),
                1,
                1,
                1,
            ),
            (
                "dequant_q6_k",
                include_bytes!(concat!(env!("OUT_DIR"), "/dequant_q6_k.cso")),
                1,
                1,
                1,
            ),
            (
                "dequant_q5_0",
                include_bytes!(concat!(env!("OUT_DIR"), "/dequant_q5_0.cso")),
                1,
                1,
                1,
            ),
            // UAV-only matmul/matvec/attention pipelines. Counts verified against each
            // shader's HLSL: matmul binds a/b/result (u0..u2) + {m,K,n} constants; matvec
            // binds a/x/result (u0..u2) + {mm,n}; attention binds q/k/v/out (u0..u3) + 6
            // constants; attention_cached binds q/k/v/out + 8 constants (num_heads,
            // num_kv_heads, kv_len, max_seq_len, head_dim, scale, softcap, sliding_window).
            (
                "matmul",
                include_bytes!(concat!(env!("OUT_DIR"), "/matmul.cso")),
                0,
                3,
                3,
            ),
            (
                "matvec",
                include_bytes!(concat!(env!("OUT_DIR"), "/matvec.cso")),
                0,
                3,
                2,
            ),
            (
                "attention",
                include_bytes!(concat!(env!("OUT_DIR"), "/attention.cso")),
                0,
                4,
                6,
            ),
            (
                "attention_cached",
                include_bytes!(concat!(env!("OUT_DIR"), "/attention_cached.cso")),
                0,
                4,
                8,
            ),
        ];

        for (name, cso_bytes, num_srv_params, num_uav_params, root_constant_count) in shader_defs {
            let pipeline = unsafe {
                Self::create_compute_pipeline(
                    device,
                    cso_bytes,
                    num_srv_params,
                    num_uav_params,
                    root_constant_count,
                )?
            };
            pipelines.insert(name.to_string(), pipeline);
        }

        Ok(())
    }

    /// Create a single compute pipeline from CSO bytecode.
    ///
    /// Root signature layout (order matters — the dispatch paths bind params in this order):
    /// - Param 0: Root constants (32-bit values), if `root_constant_count > 0`
    /// - Next `num_srv_params`: Root SRV descriptors (register(t0), t1, ...)
    /// - Next `num_uav_params`: Root UAV descriptors (register(u0), u1, ...)
    unsafe fn create_compute_pipeline(
        device: &ID3D12Device,
        cso_bytes: &[u8],
        num_srv_params: u32,
        num_uav_params: u32,
        root_constant_count: u32,
    ) -> Result<ComputePipeline, BackendError> {
        // Build root parameters
        let mut root_params: Vec<D3D12_ROOT_PARAMETER> = Vec::new();

        // Param 0: Root constants (cbuffer Params : register(b0))
        if root_constant_count > 0 {
            let mut param = D3D12_ROOT_PARAMETER::default();
            param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            param.Anonymous.Constants = D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Num32BitValues: root_constant_count,
            };
            param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            root_params.push(param);
        }

        // SRV root descriptors (register(t0), t1, ...) — e.g. dequant `ByteAddressBuffer raw`.
        for i in 0..num_srv_params {
            let mut param = D3D12_ROOT_PARAMETER::default();
            param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
            param.Anonymous.Descriptor = D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: i,
                RegisterSpace: 0,
            };
            param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            root_params.push(param);
        }

        // UAV root descriptors (register(u0), u1, u2, ...)
        for i in 0..num_uav_params {
            let mut param = D3D12_ROOT_PARAMETER::default();
            param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
            param.Anonymous.Descriptor = D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: i,
                RegisterSpace: 0,
            };
            param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            root_params.push(param);
        }

        // Serialize root signature
        let root_sig_desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: root_params.len() as u32,
            pParameters: if root_params.is_empty() {
                std::ptr::null()
            } else {
                root_params.as_ptr()
            },
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };

        let mut signature_blob = None;
        let mut error_blob = None;

        D3D12SerializeRootSignature(
            &root_sig_desc,
            D3D_ROOT_SIGNATURE_VERSION_1,
            &mut signature_blob,
            Some(&mut error_blob),
        )
        .map_err(|e| {
            let msg = if let Some(ref err) = error_blob {
                let ptr = err.GetBufferPointer() as *const u8;
                let len = err.GetBufferSize();
                String::from_utf8_lossy(std::slice::from_raw_parts(ptr, len)).to_string()
            } else {
                format!("{}", e)
            };
            BackendError::InitializationFailed(format!(
                "Root signature serialization failed: {}",
                msg
            ))
        })?;

        let signature_blob = signature_blob.unwrap();

        let root_signature: ID3D12RootSignature = device
            .CreateRootSignature(
                0,
                std::slice::from_raw_parts(
                    signature_blob.GetBufferPointer() as *const u8,
                    signature_blob.GetBufferSize(),
                ),
            )
            .map_err(|e| {
                BackendError::InitializationFailed(format!("CreateRootSignature failed: {}", e))
            })?;

        // Create pipeline state object
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root_signature.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: cso_bytes.as_ptr() as *const _,
                BytecodeLength: cso_bytes.len(),
            },
            NodeMask: 0,
            CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
            Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        };

        let pipeline_state: ID3D12PipelineState =
            device.CreateComputePipelineState(&pso_desc).map_err(|e| {
                BackendError::InitializationFailed(format!(
                    "CreateComputePipelineState failed: {}",
                    e
                ))
            })?;

        // Prevent the ManuallyDrop from dropping the cloned reference
        let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);

        Ok(ComputePipeline {
            root_signature,
            pipeline_state,
            num_srv_params,
            num_uav_params,
            root_constant_count,
        })
    }

    // =========================================================================
    // Buffer management
    // =========================================================================

    /// Create a GPU buffer from raw bytes.
    ///
    /// The allocation is rounded up to a 4-byte boundary (zero-padded): the
    /// dequant shaders read the raw buffer in 32-bit words, so a block whose
    /// last byte is not word-aligned would otherwise issue an out-of-bounds
    /// word load.
    pub fn create_buffer_with_raw_bytes(&self, data: &[u8]) -> Result<GpuBuffer, BackendError> {
        self.create_uploaded_buffer(data, data.len(), false)
    }

    /// Create a GPU buffer and upload f32 data to it.
    pub fn create_buffer_with_data(&self, data: &[f32]) -> Result<GpuBuffer, BackendError> {
        self.create_uploaded_buffer(bytemuck::cast_slice(data), data.len(), false)
    }

    /// Create a read-write GPU buffer (upload + default UAV + readback).
    /// Used for in-place operations like RoPE that modify input data and need to read it back.
    pub fn create_readwrite_buffer(&self, data: &[f32]) -> Result<GpuBuffer, BackendError> {
        self.create_uploaded_buffer(bytemuck::cast_slice(data), data.len(), true)
    }

    /// Create a buffer whose `bytes` are uploaded to both an upload heap and a
    /// default-heap resource (plus an optional readback resource). The default
    /// heap is seeded from the upload heap so both dispatch paths see the data.
    /// The allocation is rounded up to a 4-byte boundary and zero-padded.
    fn create_uploaded_buffer(
        &self,
        bytes: &[u8],
        num_elements: usize,
        with_readback: bool,
    ) -> Result<GpuBuffer, BackendError> {
        let (size, padding) = raw_buffer_allocation(bytes.len())?;

        unsafe {
            let upload_resource = self.create_committed_resource(
                D3D12_HEAP_TYPE_UPLOAD,
                size,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )?;

            let mut mapped_ptr = std::ptr::null_mut();
            upload_resource
                .Map(0, None, Some(&mut mapped_ptr))
                .map_err(|e| BackendError::AllocationFailed(format!("Map upload failed: {}", e)))?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped_ptr as *mut u8, bytes.len());
            if padding > 0 {
                std::ptr::write_bytes((mapped_ptr as *mut u8).add(bytes.len()), 0, padding);
            }
            upload_resource.Unmap(0, None);

            let default_resource = self.create_committed_resource(
                D3D12_HEAP_TYPE_DEFAULT,
                size,
                D3D12_RESOURCE_STATE_COMMON,
            )?;

            let readback_resource = if with_readback {
                Some(self.create_committed_resource(
                    D3D12_HEAP_TYPE_READBACK,
                    size,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )?)
            } else {
                None
            };

            let buf = GpuBuffer {
                default_resource,
                upload_resource: Some(upload_resource),
                readback_resource,
                size,
                num_elements,
            };
            // Seed the default heap (what compute shaders read) from the upload
            // heap; both dispatch paths then see the data.
            self.copy_upload_to_default(&buf)?;
            Ok(buf)
        }
    }

    /// Create an output GPU buffer (default heap + readback heap).
    pub fn create_output_buffer(&self, num_floats: usize) -> Result<GpuBuffer, BackendError> {
        let size = (num_floats * std::mem::size_of::<f32>()) as u64;

        unsafe {
            let default_resource = self.create_committed_resource(
                D3D12_HEAP_TYPE_DEFAULT,
                size,
                D3D12_RESOURCE_STATE_COMMON,
            )?;

            let readback_resource = self.create_committed_resource(
                D3D12_HEAP_TYPE_READBACK,
                size,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )?;

            Ok(GpuBuffer {
                default_resource,
                upload_resource: None,
                readback_resource: Some(readback_resource),
                size,
                num_elements: num_floats,
            })
        }
    }

    /// Read float data back from a GPU buffer's readback heap.
    pub fn read_buffer(&self, buf: &GpuBuffer) -> Result<Vec<f32>, BackendError> {
        self.health.ensure_ok()?;
        let readback = buf.readback_resource.as_ref().ok_or_else(|| {
            BackendError::OperationFailed("Buffer has no readback resource".to_string())
        })?;

        unsafe {
            let mut mapped_ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut mapped_ptr)).map_err(|e| {
                BackendError::OperationFailed(format!("Map readback failed: {}", e))
            })?;

            let mut result = vec![0.0f32; buf.num_elements];
            std::ptr::copy_nonoverlapping(
                mapped_ptr as *const f32,
                result.as_mut_ptr(),
                buf.num_elements,
            );
            readback.Unmap(0, None);
            Ok(result)
        }
    }

    /// Helper to create a committed resource on a specific heap type.
    unsafe fn create_committed_resource(
        &self,
        heap_type: D3D12_HEAP_TYPE,
        size: u64,
        initial_state: D3D12_RESOURCE_STATES,
    ) -> Result<ID3D12Resource, BackendError> {
        let heap_props = D3D12_HEAP_PROPERTIES {
            Type: heap_type,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
            MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
            CreationNodeMask: 0,
            VisibleNodeMask: 0,
        };

        let resource_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if heap_type == D3D12_HEAP_TYPE_DEFAULT {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
        };

        let mut resource: Option<ID3D12Resource> = None;
        self.device
            .CreateCommittedResource(
                &heap_props,
                D3D12_HEAP_FLAG_NONE,
                &resource_desc,
                initial_state,
                None,
                &mut resource,
            )
            .map_err(|e| {
                BackendError::AllocationFailed(format!("CreateCommittedResource failed: {}", e))
            })?;

        resource.ok_or_else(|| BackendError::AllocationFailed("Resource was None".to_string()))
    }

    // =========================================================================
    // Command submission
    // =========================================================================

    /// Dispatch a compute shader with the given buffers and root constants.
    ///
    /// This is a synchronous operation: records commands, submits, and waits for completion.
    pub fn dispatch(
        &self,
        pipeline_name: &str,
        buffers: &[&GpuBuffer],
        root_constants: &[u32],
        workgroup_count: (u32, u32, u32),
    ) -> Result<(), BackendError> {
        let pipeline = self.pipelines.get(pipeline_name).ok_or_else(|| {
            BackendError::OperationFailed(format!("Pipeline not found: {}", pipeline_name))
        })?;

        unsafe {
            // Lock for mutable state (allocator reset, fence value)
            let mut fence_val = self.lock_healthy()?;

            // Reset command allocator
            self.command_allocator.Reset().map_err(|e| {
                BackendError::OperationFailed(format!("Reset allocator failed: {}", e))
            })?;

            // Create command list
            let command_list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    &self.command_allocator,
                    None,
                )
                .map_err(|e| {
                    BackendError::OperationFailed(format!("CreateCommandList failed: {}", e))
                })?;

            // The first `num_srv_params` buffers are SRV inputs (bound as shader resource
            // views, so they live in NON_PIXEL_SHADER_RESOURCE state); the rest are UAVs.
            let num_srv = pipeline.num_srv_params as usize;
            let compute_state = |i: usize| -> D3D12_RESOURCE_STATES {
                if i < num_srv {
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                } else {
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                }
            };

            // Buffers created from data already hold it in their default heap
            // (see `create_uploaded_buffer`); transition COMMON → compute state.
            for (i, buf) in buffers.iter().enumerate() {
                let barrier = Self::transition_barrier(
                    &buf.default_resource,
                    D3D12_RESOURCE_STATE_COMMON,
                    compute_state(i),
                );
                command_list.ResourceBarrier(&[barrier]);
            }

            // Set pipeline state and root signature
            command_list.SetComputeRootSignature(&pipeline.root_signature);
            command_list.SetPipelineState(&pipeline.pipeline_state);

            // Set root constants (param 0)
            let mut param_idx = 0u32;
            if pipeline.root_constant_count > 0 {
                for (i, &val) in root_constants.iter().enumerate() {
                    command_list.SetComputeRoot32BitConstant(param_idx, val, i as u32);
                }
                param_idx += 1;
            }

            // Set root SRV descriptors, then root UAV descriptors, matching the root signature
            // parameter order and the SRV-first buffer ordering.
            for buf in buffers.iter().take(num_srv) {
                let gpu_addr = buf.default_resource.GetGPUVirtualAddress();
                command_list.SetComputeRootShaderResourceView(param_idx, gpu_addr);
                param_idx += 1;
            }
            for buf in buffers.iter().skip(num_srv) {
                let gpu_addr = buf.default_resource.GetGPUVirtualAddress();
                command_list.SetComputeRootUnorderedAccessView(param_idx, gpu_addr);
                param_idx += 1;
            }

            // Dispatch
            command_list.Dispatch(workgroup_count.0, workgroup_count.1, workgroup_count.2);

            // UAV barrier for compute writes
            let uav_barrier = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            };
            command_list.ResourceBarrier(&[uav_barrier]);

            // Copy default → readback for output buffers, transitioning each buffer back to
            // COMMON from whichever compute state it was left in (SRV or UAV).
            for (i, buf) in buffers.iter().enumerate() {
                let state = compute_state(i);
                if buf.readback_resource.is_some() {
                    // Barrier: compute state → COPY_SOURCE
                    let barrier = Self::transition_barrier(
                        &buf.default_resource,
                        state,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    );
                    command_list.ResourceBarrier(&[barrier]);

                    command_list.CopyResource(
                        buf.readback_resource.as_ref().unwrap(),
                        &buf.default_resource,
                    );

                    // Barrier: COPY_SOURCE → COMMON
                    let barrier = Self::transition_barrier(
                        &buf.default_resource,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COMMON,
                    );
                    command_list.ResourceBarrier(&[barrier]);
                } else {
                    // Input buffer: compute state → COMMON
                    let barrier = Self::transition_barrier(
                        &buf.default_resource,
                        state,
                        D3D12_RESOURCE_STATE_COMMON,
                    );
                    command_list.ResourceBarrier(&[barrier]);
                }
            }

            // Close command list
            command_list.Close().map_err(|e| {
                BackendError::OperationFailed(format!("Close command list failed: {}", e))
            })?;

            // Execute
            let cmd_lists: [Option<ID3D12CommandList>; 1] = [Some(command_list.cast().unwrap())];
            self.command_queue.ExecuteCommandLists(&cmd_lists);

            // Signal and wait on fence
            *fence_val += 1;
            self.signal_and_wait(*fence_val)?;
        }

        Ok(())
    }

    /// Create a resource transition barrier.
    unsafe fn transition_barrier(
        resource: &ID3D12Resource,
        before: D3D12_RESOURCE_STATES,
        after: D3D12_RESOURCE_STATES,
    ) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    }

    /// Compute workgroup count for 1D dispatch.
    pub fn workgroup_count_1d(n: usize, local_size: u32) -> (u32, u32, u32) {
        let count = ((n as u32) + local_size - 1) / local_size;
        (count, 1, 1)
    }

    /// Dispatch grid for the block-per-workgroup dequant shaders.
    ///
    /// Each `Dispatch` dimension is capped at 65535, but a large quantized
    /// weight easily has more blocks than that. The shaders grid-stride over
    /// blocks by `DEQUANT_BLOCK_STRIDE` (see `dequant_common.hlsli`, which must
    /// match `MAX` here), so this caps the launch and each workgroup processes
    /// several blocks.
    pub fn dequant_grid(num_blocks: u32) -> (u32, u32, u32) {
        const MAX: u32 = 65535;
        (num_blocks.clamp(1, MAX), 1, 1)
    }

    // =========================================================================
    // Persistent buffer management (for gpu_only inference)
    // =========================================================================

    /// Create a persistent GPU buffer (default UAV + upload + readback).
    /// The upload heap is used for CPU writes; readback for CPU reads.
    pub fn create_persistent_buffer(&self, num_floats: usize) -> Result<GpuBuffer, BackendError> {
        let data = vec![0.0f32; num_floats];
        self.create_readwrite_buffer(&data)
    }

    /// Write f32 data into a persistent buffer's upload resource, then copy to default.
    pub fn write_to_persistent_buffer(
        &self,
        buf: &GpuBuffer,
        data: &[f32],
    ) -> Result<(), BackendError> {
        let upload = buf.upload_resource.as_ref().ok_or_else(|| {
            BackendError::OperationFailed("Buffer has no upload resource".to_string())
        })?;

        let byte_len = data.len() * std::mem::size_of::<f32>();
        if byte_len as u64 > buf.size {
            return Err(BackendError::OperationFailed(format!(
                "Data too large for buffer: {} bytes > {} bytes",
                byte_len, buf.size
            )));
        }

        unsafe {
            let mut mapped_ptr = std::ptr::null_mut();
            upload
                .Map(0, None, Some(&mut mapped_ptr))
                .map_err(|e| BackendError::OperationFailed(format!("Map upload failed: {}", e)))?;
            std::ptr::copy_nonoverlapping(
                data.as_ptr() as *const u8,
                mapped_ptr as *mut u8,
                byte_len,
            );
            upload.Unmap(0, None);
        }

        self.copy_upload_to_default(buf)
    }

    /// Write f32 data at a byte offset into a persistent buffer.
    pub fn write_to_persistent_buffer_offset(
        &self,
        buf: &GpuBuffer,
        data: &[f32],
        byte_offset: usize,
    ) -> Result<(), BackendError> {
        let upload = buf.upload_resource.as_ref().ok_or_else(|| {
            BackendError::OperationFailed("Buffer has no upload resource".to_string())
        })?;

        let byte_len = data.len() * std::mem::size_of::<f32>();
        if (byte_offset + byte_len) as u64 > buf.size {
            return Err(BackendError::OperationFailed(
                "Write exceeds buffer size".to_string(),
            ));
        }

        unsafe {
            let mut mapped_ptr = std::ptr::null_mut();
            upload
                .Map(0, None, Some(&mut mapped_ptr))
                .map_err(|e| BackendError::OperationFailed(format!("Map upload failed: {}", e)))?;
            let dst = (mapped_ptr as *mut u8).add(byte_offset);
            std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, dst, byte_len);
            upload.Unmap(0, None);
        }

        self.copy_upload_to_default(buf)
    }

    /// Copy a buffer's upload resource to its default resource.
    fn copy_upload_to_default(&self, buf: &GpuBuffer) -> Result<(), BackendError> {
        let upload = buf.upload_resource.as_ref().ok_or_else(|| {
            BackendError::OperationFailed("Buffer has no upload resource".to_string())
        })?;

        unsafe {
            let mut fence_val = self.lock_healthy()?;
            self.command_allocator.Reset().map_err(|e| {
                BackendError::OperationFailed(format!("Reset allocator failed: {}", e))
            })?;

            let command_list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    &self.command_allocator,
                    None,
                )
                .map_err(|e| {
                    BackendError::OperationFailed(format!("CreateCommandList failed: {}", e))
                })?;

            let barrier = Self::transition_barrier(
                &buf.default_resource,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            command_list.ResourceBarrier(&[barrier]);

            command_list.CopyResource(&buf.default_resource, upload);

            let barrier = Self::transition_barrier(
                &buf.default_resource,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            );
            command_list.ResourceBarrier(&[barrier]);

            command_list.Close().map_err(|e| {
                BackendError::OperationFailed(format!("Close command list failed: {}", e))
            })?;

            let cmd_lists: [Option<ID3D12CommandList>; 1] = [Some(command_list.cast().unwrap())];
            self.command_queue.ExecuteCommandLists(&cmd_lists);

            *fence_val += 1;
            self.signal_and_wait(*fence_val)?;
        }

        Ok(())
    }

    /// GPU-to-GPU buffer copy (default → default).
    pub fn copy_buffer(
        &self,
        src: &GpuBuffer,
        dst: &GpuBuffer,
        size_bytes: u64,
    ) -> Result<(), BackendError> {
        unsafe {
            let mut fence_val = self.lock_healthy()?;
            self.command_allocator.Reset().map_err(|e| {
                BackendError::OperationFailed(format!("Reset allocator failed: {}", e))
            })?;

            let command_list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    &self.command_allocator,
                    None,
                )
                .map_err(|e| {
                    BackendError::OperationFailed(format!("CreateCommandList failed: {}", e))
                })?;

            let barrier_src = Self::transition_barrier(
                &src.default_resource,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            let barrier_dst = Self::transition_barrier(
                &dst.default_resource,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            command_list.ResourceBarrier(&[barrier_src, barrier_dst]);

            command_list.CopyBufferRegion(
                &dst.default_resource,
                0,
                &src.default_resource,
                0,
                size_bytes,
            );

            let barrier_src2 = Self::transition_barrier(
                &src.default_resource,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            );
            let barrier_dst2 = Self::transition_barrier(
                &dst.default_resource,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            );
            command_list.ResourceBarrier(&[barrier_src2, barrier_dst2]);

            command_list.Close().map_err(|e| {
                BackendError::OperationFailed(format!("Close command list failed: {}", e))
            })?;

            let cmd_lists: [Option<ID3D12CommandList>; 1] = [Some(command_list.cast().unwrap())];
            self.command_queue.ExecuteCommandLists(&cmd_lists);

            *fence_val += 1;
            self.signal_and_wait(*fence_val)?;
        }

        Ok(())
    }

    /// Read specific number of floats from a persistent buffer via readback.
    pub fn read_persistent_buffer(
        &self,
        buf: &GpuBuffer,
        num_floats: usize,
    ) -> Result<Vec<f32>, BackendError> {
        let readback = buf.readback_resource.as_ref().ok_or_else(|| {
            BackendError::OperationFailed("Buffer has no readback resource".to_string())
        })?;

        unsafe {
            let mut fence_val = self.lock_healthy()?;
            self.command_allocator.Reset().map_err(|e| {
                BackendError::OperationFailed(format!("Reset allocator failed: {}", e))
            })?;

            let command_list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    &self.command_allocator,
                    None,
                )
                .map_err(|e| {
                    BackendError::OperationFailed(format!("CreateCommandList failed: {}", e))
                })?;

            let barrier = Self::transition_barrier(
                &buf.default_resource,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            command_list.ResourceBarrier(&[barrier]);

            command_list.CopyResource(readback, &buf.default_resource);

            let barrier = Self::transition_barrier(
                &buf.default_resource,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            );
            command_list.ResourceBarrier(&[barrier]);

            command_list.Close().map_err(|e| {
                BackendError::OperationFailed(format!("Close command list failed: {}", e))
            })?;

            let cmd_lists: [Option<ID3D12CommandList>; 1] = [Some(command_list.cast().unwrap())];
            self.command_queue.ExecuteCommandLists(&cmd_lists);

            *fence_val += 1;
            self.signal_and_wait(*fence_val)?;

            let mut mapped_ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut mapped_ptr)).map_err(|e| {
                BackendError::OperationFailed(format!("Map readback failed: {}", e))
            })?;

            let mut result = vec![0.0f32; num_floats];
            std::ptr::copy_nonoverlapping(
                mapped_ptr as *const f32,
                result.as_mut_ptr(),
                num_floats,
            );
            readback.Unmap(0, None);

            Ok(result)
        }
    }

    /// Dispatch a compute shader on persistent buffers (no automatic upload/readback copies).
    /// Buffers are assumed to already have data in their default resources.
    pub fn dispatch_persistent(
        &self,
        pipeline_name: &str,
        buffers: &[&GpuBuffer],
        root_constants: &[u32],
        workgroup_count: (u32, u32, u32),
    ) -> Result<(), BackendError> {
        let pipeline = self.pipelines.get(pipeline_name).ok_or_else(|| {
            BackendError::OperationFailed(format!("Pipeline not found: {}", pipeline_name))
        })?;

        unsafe {
            let mut fence_val = self.lock_healthy()?;
            self.command_allocator.Reset().map_err(|e| {
                BackendError::OperationFailed(format!("Reset allocator failed: {}", e))
            })?;

            let command_list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    &self.command_allocator,
                    None,
                )
                .map_err(|e| {
                    BackendError::OperationFailed(format!("CreateCommandList failed: {}", e))
                })?;

            // The first `num_srv_params` buffers are SRV inputs (NON_PIXEL_SHADER_RESOURCE); the
            // rest are UAVs. Persistent buffers already hold their data in the default resource.
            let num_srv = pipeline.num_srv_params as usize;
            let compute_state = |i: usize| -> D3D12_RESOURCE_STATES {
                if i < num_srv {
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                } else {
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                }
            };

            // Transition all buffers COMMON → compute state (SRV or UAV)
            let barriers: Vec<D3D12_RESOURCE_BARRIER> = buffers
                .iter()
                .enumerate()
                .map(|(i, buf)| {
                    Self::transition_barrier(
                        &buf.default_resource,
                        D3D12_RESOURCE_STATE_COMMON,
                        compute_state(i),
                    )
                })
                .collect();
            if !barriers.is_empty() {
                command_list.ResourceBarrier(&barriers);
            }

            command_list.SetComputeRootSignature(&pipeline.root_signature);
            command_list.SetPipelineState(&pipeline.pipeline_state);

            let mut param_idx = 0u32;
            if pipeline.root_constant_count > 0 {
                for (i, &val) in root_constants.iter().enumerate() {
                    command_list.SetComputeRoot32BitConstant(param_idx, val, i as u32);
                }
                param_idx += 1;
            }

            // Set root SRV descriptors first, then root UAV descriptors, matching the root
            // signature parameter order and the SRV-first buffer ordering.
            for buf in buffers.iter().take(num_srv) {
                let gpu_addr = buf.default_resource.GetGPUVirtualAddress();
                command_list.SetComputeRootShaderResourceView(param_idx, gpu_addr);
                param_idx += 1;
            }
            for buf in buffers.iter().skip(num_srv) {
                let gpu_addr = buf.default_resource.GetGPUVirtualAddress();
                command_list.SetComputeRootUnorderedAccessView(param_idx, gpu_addr);
                param_idx += 1;
            }

            command_list.Dispatch(workgroup_count.0, workgroup_count.1, workgroup_count.2);

            // UAV barrier
            let uav_barrier = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            };
            command_list.ResourceBarrier(&[uav_barrier]);

            // Transition back to COMMON from whichever compute state each buffer was left in.
            let barriers_back: Vec<D3D12_RESOURCE_BARRIER> = buffers
                .iter()
                .enumerate()
                .map(|(i, buf)| {
                    Self::transition_barrier(
                        &buf.default_resource,
                        compute_state(i),
                        D3D12_RESOURCE_STATE_COMMON,
                    )
                })
                .collect();
            if !barriers_back.is_empty() {
                command_list.ResourceBarrier(&barriers_back);
            }

            command_list.Close().map_err(|e| {
                BackendError::OperationFailed(format!("Close command list failed: {}", e))
            })?;

            let cmd_lists: [Option<ID3D12CommandList>; 1] = [Some(command_list.cast().unwrap())];
            self.command_queue.ExecuteCommandLists(&cmd_lists);

            *fence_val += 1;
            self.signal_and_wait(*fence_val)?;
        }

        Ok(())
    }
}

impl Drop for Dx12Context {
    fn drop(&mut self) {
        unsafe {
            // Wait for GPU idle. Use catch_unwind to prevent access violations
            // during process exit when COM objects may already be partially
            // released. The wait is bounded so a wedged/lost device cannot hang
            // shutdown.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let fence_val = *self.fence_value.lock().unwrap_or_else(|p| p.into_inner()) + 1;
                if self.command_queue.Signal(&self.fence, fence_val).is_err()
                    || self
                        .fence
                        .SetEventOnCompletion(fence_val, self.fence_event)
                        .is_err()
                {
                    tracing::error!("DX12 teardown could not signal fence; device may be lost");
                    return;
                }
                let status = WaitForSingleObject(self.fence_event, DEVICE_TEARDOWN_TIMEOUT_MS);
                if !fence_wait_ok(status) {
                    tracing::error!(
                        "DX12 teardown fence wait did not complete (status {:?}); continuing",
                        status
                    );
                }
            }));

            if !self.fence_event.is_invalid() {
                let _ = CloseHandle(self.fence_event);
            }
        }
    }
}

// Safety: DX12 COM objects are thread-safe (they use internal reference counting),
// and mutable state is protected by Mutex.
unsafe impl Send for Dx12Context {}
unsafe impl Sync for Dx12Context {}
