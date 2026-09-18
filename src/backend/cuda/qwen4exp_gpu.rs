//! Fused Qwen3.8-Flash-Next (`qwen4exp`) GPU inference skeleton.
//!
//! Mirrors [`super::v4_gpu`]'s true-fused shape (a persistent device scratch
//! arena plus a per-op kernel chain) rather than [`super::v41_gpu`]'s hybrid
//! shape. Stage 1 keeps the static weights device-resident and fuses the
//! hyper-connection blocks through the Task-1 `hc_mix`/`hc_combine` kernels;
//! the token mixer (GDN / dense attention), the MoE and PLE stay
//! host-orchestrated through the per-op CUDA backend. Later Plan-5 tasks move
//! those on-device.
//!
//! [`crate::model::qwen4exp::qwen4exp_forward_range`] stays the single
//! orchestrator. The engine implements
//! [`crate::model::qwen4exp::Qwen4ExpHcHook`], so only the four per-layer HC
//! invocations leave the host; every other op runs through the same `Backend`
//! trait the CPU path uses. A `None` hook is the host path, byte-identical to
//! the forward before this module existed.
//!
//! Init never fails a load: [`Qwen4ExpGpuInference::from_model`] returns
//! `Result`, and the dispatch (Task 3) falls back to the per-op path / CPU on
//! any error.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};

use crate::backend::{Backend, BackendError, BackendResult, GpuInference};
use crate::model::layers::Linear;
use crate::model::qwen4exp::{HcBlock, Qwen4ExpHcHook, Qwen4ExpModel};
use crate::model::{Model, ModelError, ModelResult};
use crate::tensor::{DType, Tensor};

use super::CudaBackend;
use super::dequant_weights::GpuWeightStore;
use super::kernels::HcWeight;

// Test-only injection scoped to the calling thread: the dispatch tests force
// the fused constructor to fail so the fused -> per-op -> CPU degrade chain
// can be exercised on a healthy GPU host. A `thread_local` (not a process
// static) keeps it from racing with the parity tests, which build a real
// fused engine on their own threads. Compiled out of every non-test build.
#[cfg(test)]
thread_local! {
    static FORCE_FUSED_INIT_FAILURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Set this thread's forced-failure flag; see [`FORCE_FUSED_INIT_FAILURE`].
#[cfg(test)]
pub(crate) fn force_fused_init_failure_for_test(force: bool) {
    FORCE_FUSED_INIT_FAILURE.with(|f| f.set(force));
}

fn alloc_f32(stream: &Arc<CudaStream>, n: usize, what: &str) -> BackendResult<CudaSlice<f32>> {
    stream
        .alloc_zeros::<f32>(n.max(1))
        .map_err(|e| BackendError::AllocationFailed(format!("qwen4exp {what} scratch: {e}")))
}

/// Persistent device scratch, reused across the four HC calls of every layer
/// and across tokens (the forward is sequential). Sized once at init for
/// `max_t` tokens.
struct Scratch {
    /// `[n_embd, hc, max_t]` residual, row-major with the token axis last.
    res: CudaSlice<f32>,
    /// `[n_embd, max_t]` mixed read.
    mixed: CudaSlice<f32>,
    /// `[hc, max_t]` injection.
    inject: CudaSlice<f32>,
    /// `[n_embd, max_t]` sub-block output staged for `hc_combine`.
    block_out: CudaSlice<f32>,
    /// `[n_embd, hc, max_t]` combine output.
    combined: CudaSlice<f32>,
}

impl Scratch {
    fn new(
        stream: &Arc<CudaStream>,
        n_embd: usize,
        hc: usize,
        max_t: usize,
    ) -> BackendResult<Self> {
        let res_len = n_embd
            .checked_mul(hc)
            .and_then(|v| v.checked_mul(max_t))
            .ok_or_else(|| {
                BackendError::AllocationFailed("qwen4exp res scratch overflow".into())
            })?;
        let n_t = n_embd.checked_mul(max_t).ok_or_else(|| {
            BackendError::AllocationFailed("qwen4exp mixed scratch overflow".into())
        })?;
        let hc_t = hc.checked_mul(max_t).ok_or_else(|| {
            BackendError::AllocationFailed("qwen4exp inject scratch overflow".into())
        })?;
        Ok(Self {
            res: alloc_f32(stream, res_len, "res")?,
            mixed: alloc_f32(stream, n_t, "mixed")?,
            inject: alloc_f32(stream, hc_t, "inject")?,
            block_out: alloc_f32(stream, n_t, "block_out")?,
            combined: alloc_f32(stream, res_len, "combined")?,
        })
    }
}

/// Resolve a `Linear`'s resident device weight by tensor name: F32 when the
/// upload kept it dense, otherwise the transposed quantized block layout the
/// `vec_mat_q*_rows` kernels read. A missing weight is an error, not a silent
/// CPU fall-back: the hook's whole point is the device path.
fn hc_weight<'a>(
    store: &'a GpuWeightStore,
    linear: &Linear,
    what: &str,
) -> ModelResult<HcWeight<'a>> {
    let name = linear.weight.name().ok_or_else(|| {
        ModelError::ConfigError(format!("qwen4exp fused: {what} weight has no tensor name"))
    })?;
    if let Some(w) = store.get(name) {
        return Ok(HcWeight::F32(w.data.slice(..)));
    }
    if let Some(w) = store.get_quantized(name) {
        return Ok(HcWeight::Quant(w.data.slice(..), w.dtype));
    }
    Err(ModelError::ConfigError(format!(
        "qwen4exp fused: {what} weight {name:?} is not device-resident"
    )))
}

/// Probe that every HC weight and gamma the fused hook looks up by name is
/// device-resident. [`Qwen4ExpGpuInference::from_model`] runs this so a missing
/// gamma or projection fails init — engaging Task 3's degrade — instead of
/// building an engine that errors on every token. The head mixer is checked
/// too: its projections are resolved through the same per-op backend, and a
/// partially-resident fused engine is a load-time bug, not a forward-time
/// surprise.
fn require_hc_residency(store: &GpuWeightStore, block: &HcBlock, what: &str) -> BackendResult<()> {
    let gamma = block.norm.weight.name().ok_or_else(|| {
        BackendError::OperationFailed(format!("qwen4exp fused: {what} gamma has no tensor name"))
    })?;
    if store.get(gamma).is_none() {
        return Err(BackendError::OperationFailed(format!(
            "qwen4exp fused: {what} gamma {gamma:?} is not device-resident (f32)"
        )));
    }
    let projections = [
        ("down", Some(&block.down)),
        ("up", Some(&block.up)),
        ("inject", block.inject.as_ref()),
    ];
    for (label, linear) in projections {
        let Some(linear) = linear else { continue };
        hc_weight(store, linear, &format!("{what} {label}")).map_err(|e| {
            BackendError::OperationFailed(format!("qwen4exp fused residency probe: {e}"))
        })?;
    }
    Ok(())
}

/// [`Qwen4ExpHcHook`] implementor backing the fused engine: copies the host
/// residual through the persistent scratch and runs the Task-1 device kernels
/// for the hyper-connection read/write. The rest of the layer's ops stay on
/// the `Backend` the orchestrator was handed.
struct HcDeviceHook<'a> {
    backend: &'a CudaBackend,
    scratch: &'a mut Scratch,
    n_embd: usize,
    max_t: usize,
}

impl Qwen4ExpHcHook for HcDeviceHook<'_> {
    fn hc_mix(
        &mut self,
        block: &HcBlock,
        residual: &Tensor,
        hc: usize,
        _backend: &dyn Backend,
    ) -> ModelResult<(Tensor, Tensor)> {
        let shape = residual.shape();
        if shape.len() != 3 || shape[1] != hc || shape[0] != self.n_embd {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc residual".into(),
                expected: vec![self.n_embd, hc, 0],
                got: shape.to_vec(),
            });
        }
        let t = shape[2];
        if t == 0 || t > self.max_t {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp fused hc_mix: token count {t} outside 1..={}",
                self.max_t
            )));
        }
        let n_embd = self.n_embd;
        let rank = block.down.out_features;
        let res_len = n_embd * hc * t;
        let mixed_len = n_embd * t;
        let inj_len = hc * t;

        let store = self.backend.gpu_weights.as_ref().ok_or_else(|| {
            ModelError::ConfigError("qwen4exp fused engine has no resident weights".into())
        })?;
        let gamma_name = block.norm.weight.name().ok_or_else(|| {
            ModelError::ConfigError("qwen4exp fused: hc gamma has no tensor name".into())
        })?;
        let gamma = store.get(gamma_name).ok_or_else(|| {
            ModelError::ConfigError(format!(
                "qwen4exp fused: hc gamma {gamma_name:?} is not device-resident (f32)"
            ))
        })?;
        let down = hc_weight(store, &block.down, "hc down")?;
        let up = hc_weight(store, &block.up, "hc up")?;
        let inject = match &block.inject {
            Some(l) => Some(hc_weight(store, l, "hc inject")?),
            None => None,
        };

        let stream = &self.backend.stream;
        stream
            .memcpy_htod(
                residual.as_f32()?,
                &mut self.scratch.res.slice_mut(..res_len),
            )
            .map_err(|e| BackendError::OperationFailed(format!("qwen4exp hc_mix htod: {e}")))?;

        self.backend
            .kernels
            .hc_mix(
                stream,
                &self.scratch.res.slice(..res_len),
                &gamma.data.slice(..),
                &down,
                &up,
                inject.as_ref(),
                &mut self.scratch.mixed.slice_mut(..mixed_len),
                &mut self.scratch.inject.slice_mut(..inj_len),
                n_embd,
                hc,
                rank,
                t,
                block.norm.eps,
            )
            .map_err(ModelError::Backend)?;

        let mixed = stream
            .clone_dtoh(&self.scratch.mixed.slice(..mixed_len))
            .map_err(|e| {
                BackendError::OperationFailed(format!("qwen4exp hc_mix dtoh mixed: {e}"))
            })?;
        let inj = stream
            .clone_dtoh(&self.scratch.inject.slice(..inj_len))
            .map_err(|e| {
                BackendError::OperationFailed(format!("qwen4exp hc_mix dtoh inject: {e}"))
            })?;
        Ok((
            Tensor::from_f32(&mixed, vec![n_embd, t])?,
            Tensor::from_f32(&inj, vec![hc, t])?,
        ))
    }

    fn hc_combine(
        &mut self,
        residual: &Tensor,
        block_out: &Tensor,
        inject: &Tensor,
        hc: usize,
        _backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        let shape = residual.shape();
        if shape.len() != 3 || shape[1] != hc || shape[0] != self.n_embd {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc residual".into(),
                expected: vec![self.n_embd, hc, 0],
                got: shape.to_vec(),
            });
        }
        let t = shape[2];
        if t == 0 || t > self.max_t {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp fused hc_combine: token count {t} outside 1..={}",
                self.max_t
            )));
        }
        let n_embd = self.n_embd;
        let total = n_embd * hc * t;
        let n_t = n_embd * t;
        let hc_t = hc * t;
        if block_out.shape() != [n_embd, t] {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc block output".into(),
                expected: vec![n_embd, t],
                got: block_out.shape().to_vec(),
            });
        }
        if inject.shape() != [hc, t] {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc inject".into(),
                expected: vec![hc, t],
                got: inject.shape().to_vec(),
            });
        }

        let stream = &self.backend.stream;
        stream
            .memcpy_htod(residual.as_f32()?, &mut self.scratch.res.slice_mut(..total))
            .map_err(|e| {
                BackendError::OperationFailed(format!("qwen4exp hc_combine htod res: {e}"))
            })?;
        stream
            .memcpy_htod(
                block_out.as_f32()?,
                &mut self.scratch.block_out.slice_mut(..n_t),
            )
            .map_err(|e| {
                BackendError::OperationFailed(format!("qwen4exp hc_combine htod block: {e}"))
            })?;
        stream
            .memcpy_htod(inject.as_f32()?, &mut self.scratch.inject.slice_mut(..hc_t))
            .map_err(|e| {
                BackendError::OperationFailed(format!("qwen4exp hc_combine htod inject: {e}"))
            })?;

        self.backend
            .kernels
            .hc_combine(
                stream,
                &self.scratch.res.slice(..total),
                &self.scratch.block_out.slice(..n_t),
                &self.scratch.inject.slice(..hc_t),
                &mut self.scratch.combined.slice_mut(..total),
                n_embd,
                hc,
                t,
            )
            .map_err(ModelError::Backend)?;

        let out = stream
            .clone_dtoh(&self.scratch.combined.slice(..total))
            .map_err(|e| BackendError::OperationFailed(format!("qwen4exp hc_combine dtoh: {e}")))?;
        Tensor::from_f32(&out, vec![n_embd, hc, t]).map_err(Into::into)
    }
}

/// Fused Qwen3.8-Flash-Next inference engine (single sequence).
pub(crate) struct Qwen4ExpGpuInference {
    /// The per-op backend the host-orchestrated ops (mixer, MoE, PLE) dispatch
    /// through, and the owner of the resident weight store the HC hook reads.
    backend: Arc<CudaBackend>,
    model: Qwen4ExpModel,
    ctx: crate::model::InferenceContext,
    scratch: Scratch,
    n_embd: usize,
    vocab: usize,
    max_t: usize,
}

impl Qwen4ExpGpuInference {
    /// Build the fused engine for `model`, sizing the scratch to `max_batch`
    /// tokens — the most one `run_hooked` call may carry.
    ///
    /// The skeleton is single-token: `forward`, `prefill_token` and
    /// `hidden_states` all call `run_hooked(&[token])`. The arena is capped at
    /// `max_batch` (Task 3 passes 1), deliberately NOT sized to
    /// `config.max_seq_len`: at the real checkpoint's context (262144) that
    /// would reserve tens of GiB of always-zero-touch scratch and turn a
    /// recoverable init into an OOM, defeating the degrade goal. A future
    /// batched caller must raise the cap here; [`HcDeviceHook`] rejects any
    /// chunk larger than the allocation, so the cap cannot be silently
    /// exceeded.
    ///
    /// Borrows `model` for weight upload and context creation only. Fallible
    /// by design: a CUDA init/OOM/upload failure or a missing required HC
    /// weight must stay recoverable so the dispatch (Task 3) can degrade to
    /// the per-op path or CPU rather than failing the load.
    pub(crate) fn from_model(model: Qwen4ExpModel, max_batch: usize) -> BackendResult<Self> {
        #[cfg(test)]
        if FORCE_FUSED_INIT_FAILURE.with(std::cell::Cell::get) {
            return Err(BackendError::OperationFailed(
                "qwen4exp fused: forced init failure (test)".into(),
            ));
        }
        let mut backend = CudaBackend::new()?;
        backend.load_qwen4exp_weights(&model)?;
        Self::from_loaded_backend(backend, model, max_batch)
    }

    /// Build on an already-uploaded backend. Split from [`Self::from_model`]
    /// so a test can hand in a store with a required HC weight removed and
    /// prove the residency probe rejects it.
    fn from_loaded_backend(
        backend: CudaBackend,
        model: Qwen4ExpModel,
        max_batch: usize,
    ) -> BackendResult<Self> {
        let config = model.config();
        let n_embd = config.hidden_size;
        let vocab = config.vocab_size;
        let max_seq = config.max_seq_len;
        if max_batch == 0 {
            return Err(BackendError::OperationFailed(
                "qwen4exp fused: max_batch must be nonzero".into(),
            ));
        }
        if max_batch > max_seq {
            return Err(BackendError::OperationFailed(format!(
                "qwen4exp fused: max_batch {max_batch} exceeds model context {max_seq}"
            )));
        }

        // Residency probe before any allocation: a missing weight must fail
        // here, not on every token at forward time.
        {
            let store = backend.gpu_weights.as_ref().ok_or_else(|| {
                BackendError::OperationFailed(
                    "qwen4exp fused: weight upload produced no device store".into(),
                )
            })?;
            require_hc_residency(store, model.hc_head(), "hc_head")?;
            for (i, layer) in model.layers().iter().enumerate() {
                require_hc_residency(store, &layer.hc_attn, &format!("layer {i} hc_attn"))?;
                require_hc_residency(store, &layer.hc_ffn, &format!("layer {i} hc_ffn"))?;
            }
        }

        let backend = Arc::new(backend);
        let hc = model.hc_count();
        let scratch = Scratch::new(&backend.stream, n_embd, hc, max_batch)?;
        let ctx = model.create_context(Arc::clone(&backend) as Arc<dyn Backend>);
        Ok(Self {
            backend,
            model,
            ctx,
            scratch,
            n_embd,
            vocab,
            max_t: max_batch,
        })
    }

    /// One chunk through the orchestrator with the HC hook installed, returning
    /// the post-head-mixer hidden states `[n_embd, n]`.
    fn run_hidden(&mut self, tokens: &[u32]) -> BackendResult<Tensor> {
        let mut hook = HcDeviceHook {
            backend: &self.backend,
            scratch: &mut self.scratch,
            n_embd: self.n_embd,
            max_t: self.max_t,
        };
        self.model
            .run_hooked(tokens, &mut self.ctx, &mut hook)
            .map_err(|e| BackendError::OperationFailed(format!("qwen4exp fused forward: {e}")))
    }

    /// Hidden states plus the LM head, as [`GpuInference::forward`] consumes.
    fn run_logits(&mut self, tokens: &[u32]) -> BackendResult<Vec<f32>> {
        let hidden = self.run_hidden(tokens)?;
        let last = Qwen4ExpModel::last_column(&hidden).map_err(|e| {
            BackendError::OperationFailed(format!("qwen4exp fused last column: {e}"))
        })?;
        let mut logits = Tensor::zeros(vec![self.vocab], DType::F32);
        self.model
            .output()
            .forward_no_bias(&last, &mut logits, self.backend.as_ref())
            .map_err(|e| BackendError::OperationFailed(format!("qwen4exp fused logits: {e}")))?;
        logits
            .as_f32()
            .map(<[f32]>::to_vec)
            .map_err(|e| BackendError::OperationFailed(format!("qwen4exp fused logits: {e}")))
    }
}

impl GpuInference for Qwen4ExpGpuInference {
    fn forward(&mut self, token_id: u32) -> BackendResult<Vec<f32>> {
        self.run_logits(&[token_id])
    }

    fn prefill_token(&mut self, token_id: u32) -> BackendResult<()> {
        // There is no logits-free entry, so run the full per-token forward and
        // drop the logits (the same trade-off as `V41FusedEngine`): the
        // cache/QSA/PLE/DeltaNet state it files is exactly what prefill needs.
        self.run_logits(&[token_id]).map(|_| ())
    }

    fn reset(&mut self) {
        // `InferenceContext::reset` rewinds `position`, the recurrent state and
        // the lazily-built qwen4exp (QSA/PLE) state, so it is equivalent to a
        // rebuild: the next forward reallocates the qwen4exp state fresh.
        self.ctx.reset();
    }

    fn position(&self) -> usize {
        self.ctx.position
    }

    fn supports_hidden_states(&self) -> bool {
        true
    }

    fn hidden_states(&mut self, token_id: u32) -> Option<BackendResult<Vec<f32>>> {
        let hidden = match self.run_hidden(&[token_id]) {
            Ok(h) => h,
            Err(e) => return Some(Err(e)),
        };
        let last = match Qwen4ExpModel::last_column(&hidden) {
            Ok(l) => l,
            Err(e) => {
                return Some(Err(BackendError::OperationFailed(format!(
                    "qwen4exp fused hidden: {e}"
                ))));
            }
        };
        Some(
            last.as_f32()
                .map(<[f32]>::to_vec)
                .map_err(|e| BackendError::OperationFailed(format!("qwen4exp fused hidden: {e}"))),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;
    use crate::model::ModelLoader;
    use crate::model::qwen4exp::{build_qwen4exp_model, tests::write_qwen4exp_model_gguf};

    /// Return whether a CUDA device is present; `LLAMA_RS_REQUIRE_CUDA=1`
    /// turns the absent-device skip into a hard failure so a CUDA build on a
    /// GPU host cannot go vacuously green.
    fn cuda_present_or_skip(what: &str) -> bool {
        if CudaBackend::new().is_ok() {
            return true;
        }
        if std::env::var("LLAMA_RS_REQUIRE_CUDA").ok().as_deref() == Some("1") {
            panic!("LLAMA_RS_REQUIRE_CUDA=1 but no CUDA device for {what}");
        }
        eprintln!("skipping {what} (no CUDA device)");
        false
    }

    /// Greedy parity, mirroring `v41_gpu.rs`'s
    /// `fused_engine_forward_matches_cpu_forward`: the same tiny qwen4exp
    /// fixture on the CPU reference and the fused engine, prefill plus final
    /// token, logits within 1e-3 and the same argmax, and `reset()` rewinds.
    #[test]
    fn fused_engine_forward_matches_cpu_forward() {
        if !cuda_present_or_skip("qwen4exp fused parity") {
            return;
        }
        let tokens = [1u32, 2, 3, 0, 2];
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);

        // Reference: CPU forward over the whole prompt, last-token logits.
        let cpu_loader = ModelLoader::load(&path).unwrap();
        let cpu_model = build_qwen4exp_model(&cpu_loader).unwrap();
        let mut cpu_ctx = cpu_model.create_context(Arc::new(CpuBackend::new()) as Arc<dyn Backend>);
        let cpu_logits = cpu_model.forward(&tokens, &mut cpu_ctx).unwrap();
        let cpu_logits = cpu_logits.as_f32().unwrap().to_vec();

        // Fused engine, driven exactly as `GpuModelWrapper` would.
        let gpu_loader = ModelLoader::load(&path).unwrap();
        let gpu_model = build_qwen4exp_model(&gpu_loader).unwrap();
        let mut engine = Qwen4ExpGpuInference::from_model(gpu_model, 1)
            .expect("fused engine must build on a CUDA host");
        let last = tokens.len() - 1;
        for &t in &tokens[..last] {
            engine.prefill_token(t).unwrap();
        }
        let fused = engine.forward(tokens[last]).unwrap();

        assert_eq!(
            engine.position(),
            tokens.len(),
            "position advances per token"
        );
        assert_eq!(fused.len(), cpu_logits.len(), "logit shape parity");
        assert!(
            fused.iter().all(|v| v.is_finite()),
            "fused logits must be finite"
        );
        let max_abs = fused
            .iter()
            .zip(cpu_logits.iter())
            .map(|(f, c)| (f - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs < 1e-3,
            "fused vs CPU logits must agree within 1e-3, max abs {max_abs}"
        );

        // First-maximum argmax, matching the oracle harness's `>` scan.
        let argmax = |v: &[f32]| {
            let mut best = 0usize;
            for (i, &x) in v.iter().enumerate().skip(1) {
                if x > v[best] {
                    best = i;
                }
            }
            best
        };
        assert_eq!(
            argmax(&fused),
            argmax(&cpu_logits),
            "fused and CPU forwards must pick the same next token"
        );
        eprintln!(
            "qwen4exp fused parity: max_abs={max_abs:e}, argmax fused={} cpu={}",
            argmax(&fused),
            argmax(&cpu_logits)
        );

        engine.reset();
        assert_eq!(engine.position(), 0, "reset must rewind the cache");
    }

    /// Important 2: a required HC weight that is not device-resident must fail
    /// init (engaging Task 3's degrade) rather than build an engine that errors
    /// on every token. Drop the head mixer's gamma from the store and drive the
    /// same construction path `from_model` uses.
    #[test]
    fn from_model_rejects_a_nonresident_hc_weight() {
        if !cuda_present_or_skip("qwen4exp HC residency probe") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let gamma = model
            .hc_head()
            .norm
            .weight
            .name()
            .expect("fixture gamma is named")
            .to_string();

        let mut backend = CudaBackend::new().unwrap();
        backend.load_qwen4exp_weights(&model).unwrap();
        // The gamma is uploaded best-effort, so it must be present before the
        // removal proves anything.
        assert!(
            backend.gpu_weights.as_ref().unwrap().get(&gamma).is_some(),
            "fixture gamma must be resident before the negative case"
        );
        backend.gpu_weights.as_mut().unwrap().remove(&gamma);

        let err = match Qwen4ExpGpuInference::from_loaded_backend(backend, model, 1) {
            Ok(_) => panic!("a non-resident HC gamma must fail init, not build an engine"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("gamma") && msg.contains(&gamma),
            "init error should name the missing gamma, got: {msg}"
        );
    }

    /// `max_batch == 0` would size a zero-length arena and make every hook
    /// chunk overflow; it must be rejected at init (so Task 3 can degrade)
    /// rather than build an engine that cannot run a single token.
    #[test]
    fn from_model_rejects_zero_max_batch() {
        if !cuda_present_or_skip("qwen4exp max_batch guard") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let err = match Qwen4ExpGpuInference::from_model(model, 0) {
            Ok(_) => panic!("max_batch == 0 must be rejected at init"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("max_batch must be nonzero"),
            "zero-cap error should say so, got: {err}"
        );
    }

    /// A cap above the model context is unreachable for the same reason a cap
    /// below it is: positions past `max_seq_len` have no RoPE table. Reject it
    /// at init.
    #[test]
    fn from_model_rejects_max_batch_above_context() {
        if !cuda_present_or_skip("qwen4exp max_batch guard") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let max_seq = model.config().max_seq_len;
        let err = match Qwen4ExpGpuInference::from_model(model, max_seq + 1) {
            Ok(_) => panic!("a cap above the model context must be rejected at init"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("exceeds model context"),
            "over-cap error should name the bound, got: {err}"
        );
    }

    /// The init cap is a hard runtime guard, not documentation: a chunk wider
    /// than `max_t` must error through the hook instead of writing past the
    /// scratch arena.
    #[test]
    fn hook_rejects_a_chunk_larger_than_max_t() {
        if !cuda_present_or_skip("qwen4exp chunk cap") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let mut engine =
            Qwen4ExpGpuInference::from_model(model, 1).expect("engine builds with max_batch 1");
        let err = engine
            .run_hidden(&[1, 2])
            .expect_err("a 2-token chunk must exceed the max_batch=1 arena");
        assert!(
            err.to_string().contains("outside 1..=1"),
            "chunk-cap error should name the bound, got: {err}"
        );
    }
}
