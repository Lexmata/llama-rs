//! Expert worker server for V41 expert-parallel inference (Plan 3).
//!
//! A worker owns one contiguous expert range (e.g. spark2 holds 128..256)
//! for EVERY layer and serves it over `ExpertService`. It holds ONLY its
//! range resident — owned per-expert byte copies, never the fused tensors,
//! and no attention/norms/embeddings, no KV cache, no engram. The
//! coordinator (spark1) runs the full non-expert path plus its own range
//! locally and fans the remote ranges out via [`crate::distributed::expert`].
//!
//! Per-expert byte math reuses `TensorSpec::expert_slice_major`, whose
//! equal-chunk division mirrors `deepseek::split_experts` exactly (same
//! fused layout, mixed IQ2_XXS/Q2_K block sizes included) — only the
//! stamped per-expert `[in, out]` shape differs. The fused tensors are
//! never materialized: each owned expert is copied straight from its mmap
//! byte range into an owned [`MoeExpert`].

use std::net::SocketAddr;
use std::path::Path;

use tonic::{Request, Response, Status};

use super::proto::expert_service_server::{ExpertService, ExpertServiceServer};
use super::tensor_transfer::{tensor_from_proto, tensor_to_proto};
use super::{DistributedError, DistributedResult, EXPERT_PROTOCOL_VERSION, MAX_MESSAGE_BYTES};
use crate::backend::cpu::CpuBackend;
use crate::gguf::GgufFile;
use crate::model::deepseek_v41::V41_SWIGLU_LIMIT;
use crate::model::moe::MoeExpert;
use crate::tensor::Tensor;

/// Owned experts for one contiguous range across every layer.
///
/// `experts[layer]` holds the owned [`MoeExpert`]s for global ids
/// `start..end`, in global-id order. Nothing else is resident: no fused
/// tensors (each expert is an owned copy of its own byte range), no
/// attention/norms/embeddings, no KV cache, no engram.
pub struct ExpertShardData {
    start: u32,
    end: u32,
    num_layers: usize,
    hidden: usize,
    experts: Vec<Vec<MoeExpert>>,
}

impl ExpertShardData {
    /// Owned expert range, half-open, matching `GetCapabilities` semantics.
    pub fn range(&self) -> std::ops::Range<u32> {
        self.start..self.end
    }

    /// Number of layers every range covers.
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Hidden width every expert maps `[hidden] -> [hidden]`.
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// Owned experts for `layer` (global ids `start..end`, in order).
    pub fn experts_for_layer(&self, layer: usize) -> &[MoeExpert] {
        &self.experts[layer]
    }

    /// Run owned experts: one F32 `[hidden]` output per requested GLOBAL
    /// id, in request order. Pure compute — the gRPC handler and the
    /// tests share this, so the bytes the tests assert are the bytes the
    /// wire serves.
    pub fn dispatch(
        &self,
        worker: &str,
        layer_idx: u32,
        expert_ids: &[u32],
        hidden: &[f32],
    ) -> DistributedResult<Vec<Vec<f32>>> {
        let layer = self.experts.get(layer_idx as usize).ok_or_else(|| {
            DistributedError::Shard(format!(
                "expert worker '{worker}' (layer {layer_idx}): layer out of range (worker holds {} layers)",
                self.num_layers
            ))
        })?;
        if hidden.len() != self.hidden {
            return Err(DistributedError::Shard(format!(
                "expert worker '{worker}' (layer {layer_idx}): hidden width {} but worker holds {}",
                hidden.len(),
                self.hidden
            )));
        }
        let backend = CpuBackend::new();
        let x = Tensor::from_f32(hidden, vec![hidden.len()]).map_err(|e| {
            DistributedError::TensorTransfer(format!(
                "expert worker '{worker}' (layer {layer_idx}): cannot encode hidden state: {e}"
            ))
        })?;
        let mut out = Vec::with_capacity(expert_ids.len());
        for id in expert_ids {
            let owned = id
                .checked_sub(self.start)
                .and_then(|i| layer.get(i as usize));
            match owned {
                Some(expert) => {
                    let y = expert.forward(&x, &backend).map_err(|e| {
                        DistributedError::Shard(format!(
                            "expert worker '{worker}' (layer {layer_idx}): expert {id} forward failed: {e}"
                        ))
                    })?;
                    out.push(y.as_f32().map_err(|e| {
                        DistributedError::TensorTransfer(format!(
                            "expert worker '{worker}' (layer {layer_idx}): expert {id} output is not F32: {e}"
                        ))
                    })?.to_vec());
                }
                None => {
                    return Err(DistributedError::Shard(format!(
                        "expert worker '{worker}' (layer {layer_idx}): expert {id} outside owned range {}..{}; refusing instead of running a partial MoE",
                        self.start, self.end
                    )));
                }
            }
        }
        Ok(out)
    }
}

impl std::fmt::Debug for ExpertShardData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertShardData")
            .field("start", &self.start)
            .field("end", &self.end)
            .field("num_layers", &self.num_layers)
            .field("hidden", &self.hidden)
            .finish_non_exhaustive()
    }
}

/// Parse a CLI `--experts` range (`"128-255"`, INCLUSIVE on both ends, as
/// in the Plan 3 task table) into the half-open `(start, end)` the worker
/// and the `GetCapabilities` handshake use. `"128-255"` → `(128, 256)`.
pub fn parse_expert_range(s: &str) -> DistributedResult<(u32, u32)> {
    let (lo, hi) = s.split_once('-').ok_or_else(|| {
        DistributedError::Config(format!(
            "invalid --experts range '{s}': expected INCLUSIVE 'START-END' (e.g. '128-255')"
        ))
    })?;
    let start: u32 = lo.trim().parse().map_err(|_| {
        DistributedError::Config(format!(
            "invalid --experts range '{s}': '{lo}' is not a u32 expert index"
        ))
    })?;
    let inclusive_end: u32 = hi.trim().parse().map_err(|_| {
        DistributedError::Config(format!(
            "invalid --experts range '{s}': '{hi}' is not a u32 expert index"
        ))
    })?;
    if inclusive_end < start {
        return Err(DistributedError::Config(format!(
            "invalid --experts range '{s}': end {inclusive_end} is below start {start}"
        )));
    }
    let end = inclusive_end.checked_add(1).ok_or_else(|| {
        DistributedError::Config(format!(
            "invalid --experts range '{s}': end {inclusive_end} overflows u32"
        ))
    })?;
    Ok((start, end))
}

/// Load ONLY the `[start, end)` experts of every layer from a (split-aware)
/// GGUF, as owned per-expert copies.
///
/// Opens with `GgufFile::open`, which resolves `-00001-of-` splits, reads
/// the V41 expert geometry (`deepseek4.block_count/expert_count/
/// embedding_length` plus the shared `resolve_v41_expert_ffn` chain for
/// the expert width) plus the bare per-layer
/// fused names (`blk.{i}.ffn_{gate,up,down}_exps` — never a `.weight`
/// suffix), and copies each owned expert's byte range (via
/// `TensorSpec::expert_slice_major`, the same equal-chunk math as
/// `deepseek::split_experts`) into an owned [`MoeExpert`]. The fused
/// tensors are never materialized — not even transiently — and nothing
/// but the owned experts is kept.
///
/// Range errors (empty, `end > n_experts`) and missing/misshapen fused
/// tensors fail LOUDLY here, before any port is bound.
pub fn load_expert_range(
    model_path: &Path,
    start: u32,
    end: u32,
) -> DistributedResult<ExpertShardData> {
    if end <= start {
        return Err(DistributedError::Config(format!(
            "expert worker range {start}..{end} is empty: --experts takes an INCLUSIVE 'START-END' with END >= START"
        )));
    }
    let gguf = GgufFile::open(model_path).map_err(|e| {
        DistributedError::Config(format!(
            "expert worker: cannot open GGUF '{}': {e}",
            model_path.display()
        ))
    })?;
    let arch = gguf
        .data
        .get_string("general.architecture")
        .ok_or_else(|| {
            DistributedError::Config(
                "expert worker: GGUF has no 'general.architecture' metadata".to_string(),
            )
        })?;
    if arch != "deepseek4" {
        return Err(DistributedError::Config(format!(
            "expert worker: GGUF architecture is '{arch}', not 'deepseek4' (V41 expert ranges)"
        )));
    }
    let meta = |key: &str| {
        gguf.data.get_u32(key).ok_or_else(|| {
            DistributedError::Config(format!(
                "expert worker: GGUF metadata '{key}' is missing (needed for the V41 expert geometry)"
            ))
        })
    };
    let num_layers = meta("deepseek4.block_count")? as usize;
    let n_experts = meta("deepseek4.expert_count")?;
    let hidden = meta("deepseek4.embedding_length")? as usize;
    // V41 expert width via the shared controller-ruled resolver
    // (`expert_feed_forward_length` → `feed_forward_length` → sidecar
    // `moe_intermediate_size` → loud error), never a worker-local
    // duplicate. The sidecar loads exactly like `ModelLoader::load`
    // does: the sibling `config.json` next to the GGUF.
    let sidecar = crate::model::load_v41_sidecar(model_path);
    let expert_ffn = gguf
        .data
        .get_u32("deepseek4.expert_feed_forward_length")
        .unwrap_or(0) as usize;
    let inter =
        crate::model::resolve_v41_expert_ffn(&gguf.data, "deepseek4", expert_ffn, sidecar.as_ref())
            .map_err(|e| {
                DistributedError::Config(format!(
                    "expert worker: {e} (needed for the V41 expert geometry)"
                ))
            })?;
    if end > n_experts {
        return Err(DistributedError::Config(format!(
            "expert worker range {start}..{end} exceeds the checkpoint's {n_experts} experts"
        )));
    }
    if num_layers == 0 {
        return Err(DistributedError::Config(
            "expert worker: GGUF metadata 'deepseek4.block_count' is 0".to_string(),
        ));
    }
    // Full V41 schedule discriminator, not just arch+geometry: a non-V41
    // `deepseek4` file (V4 schedule `{0,4,128}`, no `v41.*` packer keys)
    // with coincidentally-shaped fused tensors must not serve over the
    // V41 expert protocol. Canonical check in `crate::model::loader`,
    // re-exported through `crate::model` (the `loader` module is private).
    if !crate::model::detect_v41(&gguf.data, "deepseek4") {
        return Err(DistributedError::Config(format!(
            "expert worker: GGUF '{}' is not a V41 checkpoint (arch 'deepseek4' but the \
             'deepseek4.attention.compress_ratios' schedule has no 1/2 entries and no \
             'v41.*' packer keys; V4 schedules stay in {{0,4,128}}): refusing to serve \
             its experts over the V41 expert protocol",
            model_path.display()
        )));
    }

    let mut experts = Vec::with_capacity(num_layers);
    for layer_idx in 0..num_layers {
        let p = format!("blk.{layer_idx}");
        let mut layer: Vec<MoeExpert> = Vec::with_capacity((end - start) as usize);
        // Per-projection owned experts for the range, copied straight
        // from each fused tensor's mmap byte ranges. `expert_slice_major`
        // cross-checks the stamped `[in, out]` shape against the byte
        // length, so a cracked file fails here with the tensor named.
        let mut proj_experts: Vec<Vec<Tensor>> = Vec::with_capacity(3);
        for proj in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
            let name = format!("{p}.{proj}");
            let spec = gguf.tensor_spec(&name).ok_or_else(|| {
                DistributedError::Config(format!(
                    "expert worker (layer {layer_idx}): fused tensor '{name}' is missing"
                ))
            })?;
            // Confirm the fused tensor really encodes `n_experts` before
            // slicing: `expert_slice_major` accepts EITHER axis, and a
            // file whose NEITHER axis matches must fail named, not
            // mis-slice.
            let shape = spec.shape.clone();
            if shape.len() != 3 || (shape[0] as u32 != n_experts && shape[2] as u32 != n_experts) {
                return Err(DistributedError::Config(format!(
                    "expert worker (layer {layer_idx}): fused tensor '{name}' shape {shape:?} encodes neither expert-major nor GGUF order for {n_experts} experts"
                )));
            }
            let mut owned = Vec::with_capacity((end - start) as usize);
            for id in start..end {
                let sub = spec.expert_slice_major(id as usize, n_experts as usize).map_err(|e| {
                    DistributedError::Config(format!(
                        "expert worker (layer {layer_idx}): cannot slice expert {id} of '{name}': {e}"
                    ))
                })?;
                let bytes = gguf.tensor_slice(sub.shard, sub.offset, sub.len).ok_or_else(|| {
                    DistributedError::Config(format!(
                        "expert worker (layer {layer_idx}): expert {id} byte range of '{name}' is out of bounds"
                    ))
                })?;
                let mut t = Tensor::new(bytes.to_vec(), sub.shape.clone(), sub.dtype).map_err(|e| {
                    DistributedError::Config(format!(
                        "expert worker (layer {layer_idx}): expert {id} tensor of '{name}' is undecodable: {e}"
                    ))
                })?;
                t.set_name(format!("{name}.expert.{id}"));
                owned.push(t);
            }
            proj_experts.push(owned);
        }
        let [gate, up, down] = proj_experts.try_into().map_err(|_| {
            DistributedError::Config(
                "expert worker: internal error building expert projections".to_string(),
            )
        })?;
        let gate: Vec<Tensor> = gate;
        let up: Vec<Tensor> = up;
        let down: Vec<Tensor> = down;
        // The stamped shapes are the contract with `MoeExpert::forward`:
        // gate/up `[hidden, inter]`, down `[inter, hidden]`.
        for ((g, u), d) in gate.into_iter().zip(up).zip(down) {
            let id = start + layer.len() as u32;
            if g.shape() != [hidden, inter] || u.shape() != [hidden, inter] {
                return Err(DistributedError::Config(format!(
                    "expert worker (layer {layer_idx}): expert {id} gate/up shape {:?}/{:?} is not [{hidden}, {inter}]",
                    g.shape(),
                    u.shape()
                )));
            }
            if d.shape() != [inter, hidden] {
                return Err(DistributedError::Config(format!(
                    "expert worker (layer {layer_idx}): expert {id} down shape {:?} is not [{inter}, {hidden}]",
                    d.shape()
                )));
            }
            layer.push(MoeExpert {
                gate_proj: g,
                up_proj: u,
                down_proj: d,
                use_gelu: false,
                swiglu_limit: V41_SWIGLU_LIMIT,
            });
        }
        experts.push(layer);
    }
    tracing::info!(
        "expert worker: materialized experts {start}..{end} of {n_experts} across {num_layers} layers from '{}' (fused tensors never resident)",
        model_path.display()
    );
    Ok(ExpertShardData {
        start,
        end,
        num_layers,
        hidden,
        experts,
    })
}

/// gRPC worker serving one expert range: `DispatchExperts` runs the owned
/// experts, `GetCapabilities` reports the range + protocol version for the
/// coordinator's handshake.
pub struct ExpertShardServer {
    name: String,
    data: ExpertShardData,
}

impl ExpertShardServer {
    /// Load `start..end` (half-open, as parsed by [`parse_expert_range`])
    /// from `model_path`. Range errors fail here, before any port binds.
    pub fn load(
        name: impl Into<String>,
        model_path: &Path,
        start: u32,
        end: u32,
    ) -> DistributedResult<Self> {
        Ok(Self {
            name: name.into(),
            data: load_expert_range(model_path, start, end)?,
        })
    }

    /// Worker name (used in every error).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Owned expert range, half-open.
    pub fn range(&self) -> std::ops::Range<u32> {
        self.data.range()
    }

    /// Number of layers served.
    pub fn num_layers(&self) -> usize {
        self.data.num_layers()
    }

    /// Serve on the given address (mirror of `ShardServer::serve`, with
    /// the expert message cap so prefill hidden states fit).
    pub async fn serve(self, addr: SocketAddr) -> Result<(), tonic::transport::Error> {
        tracing::info!(
            "Expert shard '{}' serving experts {}..{} ({} layers) on {}",
            self.name,
            self.data.start,
            self.data.end,
            self.data.num_layers,
            addr
        );
        tonic::transport::Server::builder()
            .add_service(self.into_service())
            .serve(addr)
            .await
    }

    /// Serve on an already-bound listener (race-free port holding, like
    /// `ShardServer::serve_on`).
    pub async fn serve_on(
        self,
        listener: tokio::net::TcpListener,
    ) -> Result<(), tonic::transport::Error> {
        if let Ok(addr) = listener.local_addr() {
            tracing::info!(
                "Expert shard '{}' serving experts {}..{} ({} layers) on {}",
                self.name,
                self.data.start,
                self.data.end,
                self.data.num_layers,
                addr
            );
        }
        tonic::transport::Server::builder()
            .add_service(self.into_service())
            .serve_with_incoming(tonic::transport::server::TcpIncoming::from(listener))
            .await
    }

    fn into_service(self) -> ExpertServiceServer<Self> {
        ExpertServiceServer::new(self)
            .max_decoding_message_size(MAX_MESSAGE_BYTES)
            .max_encoding_message_size(MAX_MESSAGE_BYTES)
    }
}

#[tonic::async_trait]
impl ExpertService for ExpertShardServer {
    async fn dispatch_experts(
        &self,
        request: Request<super::proto::DispatchExpertsRequest>,
    ) -> Result<Response<super::proto::DispatchExpertsResponse>, Status> {
        let req = request.into_inner();
        let fail = |msg: String| {
            Status::invalid_argument(format!(
                "expert worker '{}' (layer {}): {msg}",
                self.name, req.layer_idx
            ))
        };
        let hidden_proto = req
            .hidden
            .ok_or_else(|| fail("missing hidden state".to_string()))?;
        let hidden = tensor_from_proto(&hidden_proto)
            .map_err(|e| fail(format!("cannot decode hidden state: {e}")))?;
        let x = hidden
            .as_f32()
            .map_err(|e| fail(format!("hidden state is not F32: {e}")))?;
        let outputs = self
            .data
            .dispatch(&self.name, req.layer_idx, &req.expert_ids, x)
            .map_err(|e| match e {
                DistributedError::Shard(msg) | DistributedError::Config(msg) => {
                    Status::invalid_argument(msg)
                }
                other => Status::internal(other.to_string()),
            })?;
        // One F32 `[hidden]` output per requested id, in request order —
        // the coordinator weights and sums in selection order.
        let mut protos = Vec::with_capacity(outputs.len());
        for (id, v) in req.expert_ids.iter().zip(outputs.iter()) {
            let t = Tensor::from_f32(v, vec![v.len()])
                .map_err(|e| Status::internal(format!("expert {id} output encode failed: {e}")))?;
            protos.push(tensor_to_proto(&t));
        }
        Ok(Response::new(super::proto::DispatchExpertsResponse {
            outputs: protos,
        }))
    }

    async fn get_capabilities(
        &self,
        _request: Request<super::proto::ExpertCapabilitiesRequest>,
    ) -> Result<Response<super::proto::ExpertCapabilitiesResponse>, Status> {
        Ok(Response::new(super::proto::ExpertCapabilitiesResponse {
            expert_protocol_version: EXPERT_PROTOCOL_VERSION,
            expert_start: self.data.start,
            expert_end: self.data.end,
            num_layers: self.data.num_layers as u32,
        }))
    }
}

#[cfg(test)]
mod tests {
    use tonic::Request;

    use super::super::EXPERT_PROTOCOL_VERSION;
    use super::super::proto::expert_service_server::ExpertService;
    use super::super::proto::{DispatchExpertsRequest, ExpertCapabilitiesRequest};
    use super::super::tensor_transfer::tensor_to_proto;
    use super::{ExpertShardServer, load_expert_range, parse_expert_range};
    use crate::backend::cpu::CpuBackend;
    use crate::gguf::{GgmlType, GgufBuilder, MetadataArray, MetadataValue, TensorToWrite};
    use crate::model::moe::MoeExpert;
    use crate::tensor::quant::{
        BlockIQ2XXS, BlockQ2K, dequantize_iq2_xxs, dequantize_q2_k, quantize_q2_k,
    };
    use crate::tensor::{DType, Tensor};

    const H: usize = 8;
    const E: usize = 8;
    const NE: usize = 4;
    const LAYERS: usize = 2;

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn varied(n: usize, salt: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (i.wrapping_mul(2654435761).wrapping_add(salt) % 2000) as f32 / 1000.0 - 1.0)
            .collect()
    }

    /// Minimal expert-only V41-shaped GGUF: arch + expert geometry keys +
    /// per-layer fused `blk.{i}.ffn_{gate,up,down}_exps` (bare names, no
    /// `.weight`). No attention/norms/embeddings — the worker must not
    /// need them. V41 identity comes from the `v41.source_repo` packer key
    /// (no schedule key at all — the placeholder-schedule arm).
    fn write_expert_fixture(path: &std::path::Path) {
        write_expert_fixture_with_keys(path, None, Some(E as u32));
    }

    /// Caller-chosen FFN keys over the same V41-shaped expert fixture (same
    /// arch + `v41.source_repo` packer identity + fused tensors): `None`
    /// omits the key, so the fallback arms resolve in isolation.
    fn write_expert_fixture_with_keys(
        path: &std::path::Path,
        feed_forward_length: Option<u32>,
        expert_feed_forward_length: Option<u32>,
    ) {
        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata(
                "v41.source_repo",
                MetadataValue::String("deepseek-ai/DeepSeek-V4.1-Flash".into()),
            )
            .metadata(
                "deepseek4.block_count",
                MetadataValue::Uint32(LAYERS as u32),
            )
            .metadata("deepseek4.expert_count", MetadataValue::Uint32(NE as u32))
            .metadata(
                "deepseek4.embedding_length",
                MetadataValue::Uint32(H as u32),
            );
        if let Some(v) = feed_forward_length {
            b = b.metadata("deepseek4.feed_forward_length", MetadataValue::Uint32(v));
        }
        if let Some(v) = expert_feed_forward_length {
            b = b.metadata(
                "deepseek4.expert_feed_forward_length",
                MetadataValue::Uint32(v),
            );
        }
        add_fused_f32_tensors(b).write_to_file(path).unwrap();
    }

    /// Shared F32 fused-tensor writer: per-layer `blk.{i}.ffn_{gate,up,down}_exps`
    /// with distinct salts, so the V41 and V4-decoy fixtures differ ONLY in
    /// identity metadata — a refusal then proves the discriminator fired,
    /// not a missing tensor.
    fn add_fused_f32_tensors(b: GgufBuilder) -> GgufBuilder {
        let mut b = b;
        for layer in 0..LAYERS {
            let p = format!("blk.{layer}");
            for (proj, salt) in [
                ("ffn_gate_exps", 11),
                ("ffn_up_exps", 101),
                ("ffn_down_exps", 1001),
            ] {
                let (dims, n) = if proj == "ffn_down_exps" {
                    (vec![E as u64, H as u64, NE as u64], E * H * NE)
                } else {
                    (vec![H as u64, E as u64, NE as u64], H * E * NE)
                };
                b = b.tensor(TensorToWrite::new(
                    format!("{p}.{proj}"),
                    dims,
                    GgmlType::F32,
                    f32_bytes(&varied(n, salt + layer)),
                ));
            }
        }
        b
    }

    /// V4-shaped decoy: same arch + expert geometry + fused tensors as the
    /// V41 fixture, but a V4 schedule (all entries in `{0,4,128}`, no `1`/`2`)
    /// and NO `v41.*` packer keys — so the full `detect_v41` discriminator
    /// says V4 and the worker must refuse to load it.
    fn write_v4_shaped_fixture(path: &std::path::Path) {
        let b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata(
                "deepseek4.block_count",
                MetadataValue::Uint32(LAYERS as u32),
            )
            .metadata("deepseek4.expert_count", MetadataValue::Uint32(NE as u32))
            .metadata(
                "deepseek4.embedding_length",
                MetadataValue::Uint32(H as u32),
            )
            .metadata(
                "deepseek4.expert_feed_forward_length",
                MetadataValue::Uint32(E as u32),
            )
            .metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(MetadataArray {
                    values: vec![MetadataValue::Uint32(0), MetadataValue::Uint32(4)],
                }),
            );
        add_fused_f32_tensors(b).write_to_file(path).unwrap();
    }

    fn fixture() -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("experts.gguf");
        write_expert_fixture(&path);
        (dir, path)
    }

    /// Mixed-quant geometry: 16x16 per expert = 256 elements = exactly one
    /// quant block per expert per projection, so the fused tensors hold one
    /// real block per expert with no padding ambiguity.
    const HQ: usize = 16;
    const EQ: usize = 16;
    const NEQ: usize = 2;

    /// Real mixed-quant expert weights in the production V41 layout: gate/up
    /// as IQ2_XXS blocks (hand-built varying `qs`, the same construction as
    /// the `test_iq2_xxs_dequantize` fixture), down as Q2_K blocks via the
    /// production `quantize_q2_k` encoder over a varied ramp (same
    /// construction as the `test_q2_k_roundtrip` fixture). Distinct
    /// scales/contents per expert so the test can tell experts apart.
    fn mixed_quant_expert_blocks() -> (Vec<BlockIQ2XXS>, Vec<BlockIQ2XXS>, Vec<BlockQ2K>) {
        let mut gates = Vec::new();
        let mut ups = Vec::new();
        let mut downs = Vec::new();
        for expert in 0..NEQ {
            let salt = (expert * 977 + 13) as u16;
            gates.push(BlockIQ2XXS {
                d: half::f16::from_f32(0.5 + 0.25 * expert as f32),
                qs: std::array::from_fn(|i| {
                    (i as u16)
                        .wrapping_mul(7919)
                        .wrapping_add(salt)
                        .wrapping_add(7)
                }),
            });
            ups.push(BlockIQ2XXS {
                d: half::f16::from_f32(0.4 + 0.2 * expert as f32),
                qs: std::array::from_fn(|i| {
                    (i as u16)
                        .wrapping_mul(479)
                        .wrapping_add(salt)
                        .wrapping_add(131)
                }),
            });
            let ramp: [f32; 256] = std::array::from_fn(|i| {
                (i as f32 - 128.0) * 0.02 * (1.0 + expert as f32) + 0.05 * (i % 7) as f32
            });
            downs.push(quantize_q2_k(&ramp));
        }
        (gates, ups, downs)
    }

    /// Single-layer mixed-quant V41 GGUF: IQ2_XXS gate/up + Q2_K down fused
    /// tensors, bare per-layer names. V41 identity comes from the schedule
    /// arm here (single compressing layer `2`, no `v41.*` keys) — the
    /// complement of the F32 fixture's pack-key arm.
    fn write_mixed_quant_fixture(path: &std::path::Path) {
        let (gates, ups, downs) = mixed_quant_expert_blocks();
        let mut gate_bytes = Vec::new();
        let mut up_bytes = Vec::new();
        let mut down_bytes = Vec::new();
        for b in &gates {
            gate_bytes.extend_from_slice(bytemuck::bytes_of(b));
        }
        for b in &ups {
            up_bytes.extend_from_slice(bytemuck::bytes_of(b));
        }
        for b in &downs {
            down_bytes.extend_from_slice(bytemuck::bytes_of(b));
        }
        GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.block_count", MetadataValue::Uint32(1))
            .metadata("deepseek4.expert_count", MetadataValue::Uint32(NEQ as u32))
            .metadata(
                "deepseek4.embedding_length",
                MetadataValue::Uint32(HQ as u32),
            )
            .metadata(
                "deepseek4.expert_feed_forward_length",
                MetadataValue::Uint32(EQ as u32),
            )
            .metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(MetadataArray {
                    values: vec![MetadataValue::Uint32(2)],
                }),
            )
            .tensor(TensorToWrite::new(
                "blk.0.ffn_gate_exps",
                vec![HQ as u64, EQ as u64, NEQ as u64],
                GgmlType::IQ2XXS,
                gate_bytes,
            ))
            .tensor(TensorToWrite::new(
                "blk.0.ffn_up_exps",
                vec![HQ as u64, EQ as u64, NEQ as u64],
                GgmlType::IQ2XXS,
                up_bytes,
            ))
            .tensor(TensorToWrite::new(
                "blk.0.ffn_down_exps",
                vec![EQ as u64, HQ as u64, NEQ as u64],
                GgmlType::Q2K,
                down_bytes,
            ))
            .write_to_file(path)
            .unwrap();
    }

    /// Independent oracle: split the fused tensors straight from the file
    /// with `deepseek::split_experts` (the production byte math) and run
    /// one expert directly. The worker must agree bit-for-bit.
    fn oracle_expert_output(
        path: &std::path::Path,
        layer: usize,
        expert: usize,
        x: &[f32],
    ) -> Vec<f32> {
        let file = crate::gguf::GgufFile::open(path).unwrap();
        let backend = CpuBackend::new();
        let load = |proj: &str| {
            let t = file
                .tensor_data(&format!("blk.{layer}.{proj}"))
                .expect("fixture tensor present");
            let info = file
                .data
                .get_tensor(&format!("blk.{layer}.{proj}"))
                .unwrap();
            let shape: Vec<usize> = info.dims.iter().map(|&d| d as usize).collect();
            Tensor::new(t.to_vec(), shape, DType::from(info.dtype)).unwrap()
        };
        let gate = load("ffn_gate_exps");
        let up = load("ffn_up_exps");
        let down = load("ffn_down_exps");
        let in_dim = gate.shape()[0];
        let gates =
            crate::model::deepseek::split_experts(&gate, NE, in_dim, "oracle.gate").unwrap();
        let ups = crate::model::deepseek::split_experts(&up, NE, in_dim, "oracle.up").unwrap();
        let inter = gates[0].shape()[1];
        let downs = crate::model::deepseek::split_experts(&down, NE, inter, "oracle.down").unwrap();
        let expert = MoeExpert {
            gate_proj: gates[expert].clone(),
            up_proj: ups[expert].clone(),
            down_proj: downs[expert].clone(),
            use_gelu: false,
            swiglu_limit: crate::model::deepseek_v41::V41_SWIGLU_LIMIT,
        };
        let x_t = Tensor::from_f32(x, vec![x.len()]).unwrap();
        expert
            .forward(&x_t, &backend)
            .unwrap()
            .as_f32()
            .unwrap()
            .to_vec()
    }

    #[test]
    fn worker_loads_only_its_range() {
        let (_dir, path) = fixture();
        // "1-2" inclusive → owned [1, 3).
        let shard = load_expert_range(&path, 1, 3).unwrap();
        assert_eq!(shard.num_layers(), LAYERS);
        assert_eq!(shard.range(), 1..3);
        for layer in 0..LAYERS {
            assert_eq!(
                shard.experts_for_layer(layer).len(),
                2,
                "layer {layer}: exactly the owned experts resident"
            );
        }
        // Probe every owned (layer, expert): worker bytes == file bytes.
        let x = varied(H, 7);
        for layer in 0..LAYERS {
            for expert in 1..3 {
                let got = shard.dispatch("test", layer as u32, &[expert], &x).unwrap();
                let want = oracle_expert_output(&path, layer, expert as usize, &x);
                assert_eq!(got.len(), 1);
                assert_eq!(
                    got[0], want,
                    "layer {layer} expert {expert}: worker output must match direct MoeExpert::forward"
                );
            }
        }
    }

    #[test]
    fn worker_falls_back_to_feed_forward_length() {
        // Staged-GGUF shape: ONLY `deepseek4.feed_forward_length` (= E),
        // no `expert_*` variant. The shared resolver must supply the
        // expert width; a wrong `inter` fails the stamped gate/up/down
        // shape checks (or mis-slices), so a matching dispatch proves the
        // 2304-equivalent fallback fired with fixture dims.
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("experts.gguf");
        write_expert_fixture_with_keys(&path, Some(E as u32), None);
        let shard = load_expert_range(&path, 0, NE as u32).unwrap();
        assert_eq!(shard.num_layers(), LAYERS);
        let x = varied(H, 7);
        for layer in 0..LAYERS {
            for expert in 0..NE as u32 {
                let got = shard.dispatch("test", layer as u32, &[expert], &x).unwrap();
                let want = oracle_expert_output(&path, layer, expert as usize, &x);
                assert_eq!(
                    got[0], want,
                    "layer {layer} expert {expert}: fallback width must match the stamped experts"
                );
            }
        }
    }

    #[test]
    fn worker_falls_back_to_sidecar_moe_intermediate_size() {
        // Neither GGUF key + sibling `config.json` carrying
        // `moe_intermediate_size` (= E): one temp JSON, no new harness.
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("experts.gguf");
        write_expert_fixture_with_keys(&path, None, None);
        std::fs::write(
            dir.path().join("config.json"),
            format!(
                r#"{{"model_type": "deepseek_v41", "text_config": {{"moe_intermediate_size": {E}}}}}"#
            ),
        )
        .unwrap();
        let shard = load_expert_range(&path, 0, NE as u32).unwrap();
        assert_eq!(shard.num_layers(), LAYERS);
        let x = varied(H, 7);
        let got = shard.dispatch("test", 0, &[0], &x).unwrap();
        let want = oracle_expert_output(&path, 0, 0, &x);
        assert_eq!(got[0], want, "sidecar width must match the stamped experts");
    }

    #[test]
    fn worker_refuses_v4_shaped_checkpoint() {
        // Same fused tensors as the V41 fixture — only the identity
        // metadata differs — so a refusal proves the full `detect_v41`
        // schedule discriminator fired, not a missing/misshapen tensor.
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v4decoy.gguf");
        write_v4_shaped_fixture(&path);
        let err = load_expert_range(&path, 0, NE as u32)
            .expect_err("V4-shaped deepseek4 file must be refused by the V41 worker");
        let msg = err.to_string();
        assert!(
            msg.contains("V41"),
            "refusal must name the V41 protocol, got: {msg}"
        );
        assert!(
            msg.contains("refusing"),
            "refusal must say it refuses loudly, got: {msg}"
        );
    }

    #[test]
    fn worker_dispatch_matches_cpu_dequantized_reference_on_mixed_quant() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("mixedquant.gguf");
        write_mixed_quant_fixture(&path);
        // Schedule-identified V41 (no v41.* keys) must load.
        let shard = load_expert_range(&path, 0, NEQ as u32).unwrap();
        assert_eq!(shard.num_layers(), 1);
        let x = varied(HQ, 7);
        let backend = CpuBackend::new();
        let (gates, ups, downs) = mixed_quant_expert_blocks();
        for expert in 0..NEQ {
            // CPU-dequantized reference: decode each real quant block to
            // F32 and run a plain F32 expert. TOLERANCE (1e-4), not exact:
            // the worker's `vec_mat_q` dequantizes on the fly while the
            // reference runs pure-F32 matmuls, so rounding/accumulation may
            // differ by ulps; 1e-4 still catches any byte-slice or layout
            // bug, which shows up as O(1) deviations.
            let mut g = [0.0f32; 256];
            dequantize_iq2_xxs(&gates[expert], &mut g);
            let mut u = [0.0f32; 256];
            dequantize_iq2_xxs(&ups[expert], &mut u);
            let mut d = [0.0f32; 256];
            dequantize_q2_k(&downs[expert], &mut d);
            let reference = MoeExpert {
                gate_proj: Tensor::from_f32(&g, vec![HQ, EQ]).unwrap(),
                up_proj: Tensor::from_f32(&u, vec![HQ, EQ]).unwrap(),
                down_proj: Tensor::from_f32(&d, vec![EQ, HQ]).unwrap(),
                use_gelu: false,
                swiglu_limit: crate::model::deepseek_v41::V41_SWIGLU_LIMIT,
            };
            let x_t = Tensor::from_f32(&x, vec![x.len()]).unwrap();
            let want = reference
                .forward(&x_t, &backend)
                .unwrap()
                .as_f32()
                .unwrap()
                .to_vec();
            assert!(
                want.iter().any(|v| v.abs() > 1e-6),
                "expert {expert}: reference must be nonzero (real blocks, not a zero decode)"
            );
            let got = shard.dispatch("test", 0, &[expert as u32], &x).unwrap();
            assert_eq!(got.len(), 1);
            assert_eq!(got[0].len(), HQ);
            for (i, (a, b)) in got[0].iter().zip(want.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-4,
                    "expert {expert} output[{i}]: worker {a} vs CPU-dequantized reference {b}"
                );
            }
        }
        // Per-expert slicing is real: distinct blocks must give distinct outputs.
        let o0 = shard.dispatch("test", 0, &[0], &x).unwrap().pop().unwrap();
        let o1 = shard.dispatch("test", 0, &[1], &x).unwrap().pop().unwrap();
        assert!(
            o0.iter().zip(o1.iter()).any(|(a, b)| (a - b).abs() > 1e-3),
            "experts 0 and 1 must produce distinct outputs (else slicing is vacuous)"
        );
    }

    #[test]
    fn worker_refuses_bad_range() {
        let (_dir, path) = fixture();
        let err = load_expert_range(&path, 0, NE as u32 + 1)
            .expect_err("end beyond expert count must fail");
        let msg = err.to_string();
        assert!(
            msg.contains('4'),
            "error must name the expert count, got: {msg}"
        );
        assert!(
            msg.contains('5'),
            "error must name the offending end, got: {msg}"
        );

        let err = load_expert_range(&path, 2, 2).expect_err("empty range must fail");
        assert!(
            err.to_string().contains("empty"),
            "empty range must say so, got: {err}"
        );

        let err = load_expert_range(&path, 3, 1).expect_err("inverted range must fail");
        assert!(
            err.to_string().contains("empty"),
            "inverted range must say so, got: {err}"
        );
    }

    #[tokio::test]
    async fn capabilities_report_range_and_version() {
        let (_dir, path) = fixture();
        let server = ExpertShardServer::load("spark2", &path, 128 - 127, 3).unwrap();
        let caps = server
            .get_capabilities(Request::new(ExpertCapabilitiesRequest {}))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(caps.expert_protocol_version, EXPERT_PROTOCOL_VERSION);
        assert_eq!(caps.expert_protocol_version, 1);
        assert_eq!((caps.expert_start, caps.expert_end), (1, 3));
        assert_eq!(caps.num_layers as usize, LAYERS);
    }

    #[tokio::test]
    async fn dispatch_rejects_experts_outside_owned_range() {
        let (_dir, path) = fixture();
        let server = ExpertShardServer::load("spark2", &path, 1, 3).unwrap();
        let x = varied(H, 7);
        let hidden = Some(tensor_to_proto(
            &Tensor::from_f32(&x, vec![x.len()]).unwrap(),
        ));
        for bad in [0u32, 3u32] {
            let err = server
                .dispatch_experts(Request::new(DispatchExpertsRequest {
                    layer_idx: 0,
                    expert_ids: vec![bad],
                    hidden: hidden.clone(),
                }))
                .await
                .expect_err("expert outside the owned range must be refused");
            let msg = err.message();
            assert!(
                msg.contains("spark2"),
                "refusal must name the worker, got: {msg}"
            );
            assert!(
                msg.contains(&bad.to_string()),
                "refusal must name the expert id, got: {msg}"
            );
        }
    }

    #[test]
    fn expert_range_arg_parses_inclusive_bounds() {
        assert_eq!(parse_expert_range("128-255").unwrap(), (128, 256));
        assert_eq!(parse_expert_range("0-127").unwrap(), (0, 128));
        assert!(parse_expert_range("255-128").is_err());
        assert!(parse_expert_range("128").is_err());
        assert!(parse_expert_range("a-b").is_err());
    }
}
