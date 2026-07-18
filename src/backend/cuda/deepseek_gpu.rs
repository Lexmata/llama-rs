//! Fused full-GPU forward for DeepSeek-family models (MLA + DeepSeek MoE).
//!
//! Activations stay resident on the device across all layers; per token the
//! only host↔device traffic is the embedding upload (hidden floats), one
//! small normed-hidden download per MoE layer for the routing decision
//! (top-k over ≤ a few hundred experts is trivial CPU work), and the final
//! logits download. All matmuls run against the [`GpuWeightStore`] by
//! tensor name; MLA rope/cache/attention run in dedicated kernels
//! (`mla_rope_write`, `mla_attn`).
//!
//! The CPU [`DeepSeekModel`] is kept inside for the embedding table, the
//! routing weights/config, and layer metadata. MTP heads are not used on
//! this path (the speculative loop stays on the CPU model).

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, LaunchConfig};

use crate::backend::{BackendError, BackendResult, GpuInference};
use crate::model::deepseek::{DeepSeekFfn, DeepSeekModel};
use crate::model::streaming::{ExpertStore, VramExpertCache};

use super::dequant_weights::{GpuWeightStore, upload_deepseek_weights};
use super::gpu_only::{add_gpu, linear_gpu, mul_gpu, norm_gpu, silu_gpu};
use super::kernels::CudaKernels;
use super::vram_uploader::{ExpertVramNames, StagingRing};

struct LayerMeta {
    has_q_lora: bool,
    is_moe: bool,
    cos_sin_mscale: f32,
    softmax_scale: f32,
}

pub struct DeepSeekGpuInference {
    model: DeepSeekModel,
    cfg: crate::model::ModelConfig,
    layer_meta: Vec<LayerMeta>,
    stream: Arc<CudaStream>,
    kernels: CudaKernels,
    weights: GpuWeightStore,
    /// Present only under `--streaming` + CUDA on the DeepSeek path: the RAM
    /// expert store (NVMe → page cache → RAM tier). `None` = experts are
    /// pre-uploaded resident (unchanged non-streaming behavior).
    expert_store: Option<Arc<ExpertStore>>,
    /// VRAM expert cache (spec §3). Inert when `expert_store` is `None`.
    vram_cache: VramExpertCache<ExpertVramNames>,
    /// Async staging ring (Task 6): overlaps VRAM expert uploads with GPU
    /// compute via a dedicated copy stream. `Some` only when `expert_store`
    /// is `Some` (streaming enabled) — inert (and unallocated) otherwise.
    /// Falls back to the synchronous upload path transparently on any
    /// per-tensor ineligibility (see `vram_uploader.rs` module doc).
    upload_ring: Option<StagingRing>,
    max_seq: usize,
    pos: usize,

    // Per-layer KV caches: K [heads, max_seq, qk_head], V [heads, max_seq, v_head].
    k_caches: Vec<CudaSlice<f32>>,
    v_caches: Vec<CudaSlice<f32>>,

    // Rope table.
    inv_freq: CudaSlice<f32>,

    // Resident activation / scratch buffers.
    hidden: CudaSlice<f32>,
    hidden_alt: CudaSlice<f32>,
    h_norm: CudaSlice<f32>,
    q_buf: CudaSlice<f32>,
    qa_buf: CudaSlice<f32>,
    qa_norm_buf: CudaSlice<f32>,
    kva_buf: CudaSlice<f32>,
    ckv_buf: CudaSlice<f32>,
    ckv_norm_buf: CudaSlice<f32>,
    kvb_buf: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    proj_buf: CudaSlice<f32>,
    ffn_gate: CudaSlice<f32>,
    ffn_up: CudaSlice<f32>,
    ffn_act: CudaSlice<f32>,
    ffn_down: CudaSlice<f32>,
    ffn_accum: CudaSlice<f32>,
    scores_scratch: CudaSlice<f32>,
    logits_buf: CudaSlice<f32>,
}

impl DeepSeekGpuInference {
    pub fn from_model(
        model: DeepSeekModel,
        max_seq: usize,
        expert_store: Option<Arc<ExpertStore>>,
        vram_budget: Option<u64>,
    ) -> BackendResult<Self> {
        let ctx = cudarc::driver::CudaContext::new(0)
            .map_err(|e| BackendError::InitializationFailed(format!("CUDA init: {e}")))?;
        let stream = ctx.default_stream();
        let kernels = CudaKernels::new(Arc::clone(&ctx))?;

        eprintln!("Uploading DeepSeek weights to GPU (fused path)...");
        let weights = upload_deepseek_weights(Arc::clone(&stream), &model)?;
        let vram_mb = weights.vram_usage() as f64 / (1024.0 * 1024.0);

        let cfg = model.config().clone();
        let heads = cfg.num_heads;
        let qk_head = cfg.mla.qk_head_dim();
        let v_head = cfg.mla.v_head_dim;
        let hidden_size = cfg.hidden_size;
        let kv_lora = cfg.mla.kv_lora_rank;
        let q_lora = cfg.mla.q_lora_rank.unwrap_or(0);

        let alloc = |n: usize| -> BackendResult<CudaSlice<f32>> {
            stream
                .alloc_zeros::<f32>(n.max(1))
                .map_err(|e| BackendError::AllocationFailed(format!("{e}")))
        };

        let mut k_caches = Vec::with_capacity(cfg.num_layers);
        let mut v_caches = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            k_caches.push(alloc(heads * max_seq * qk_head)?);
            v_caches.push(alloc(heads * max_seq * v_head)?);
        }

        // The rope inv_freq (YaRN-scaled) is precomputed on every MlaLayer;
        // all layers share it. Same for the cos/sin mscale.
        let first_mla = &model.layers()[0].mla;
        let inv_freq = stream
            .clone_htod(&first_mla.rope_inv_freq)
            .map_err(|e| BackendError::AllocationFailed(format!("{e}")))?;

        let layer_meta: Vec<LayerMeta> = model
            .layers()
            .iter()
            .map(|l| LayerMeta {
                has_q_lora: l.mla.q_proj.is_none(),
                is_moe: matches!(l.ffn, DeepSeekFfn::Moe(_)),
                cos_sin_mscale: l.mla.rope_cos_sin_mscale,
                softmax_scale: l.mla.softmax_scale,
            })
            .collect();

        let expert_inter = cfg.expert_intermediate_size.max(1);
        let dense_inter = cfg.intermediate_size.max(expert_inter);
        // Shared experts are stored fused: n_shared * expert_inter wide.
        let shexp_inter = cfg.deepseek_moe.n_shared_experts.max(1) * expert_inter;
        let ffn_inter = dense_inter.max(shexp_inter);

        // Default VRAM budget when the flag is absent: a conservative fixed
        // cap (12 GiB — comfortably under a 24 GB 4090's free VRAM after the
        // resident dense core + KV + workspace). A precise free-VRAM query is
        // added in Task 6 once the capability probe confirms cudarc's exact
        // memory-info API. An explicit `--streaming-vram-budget` always wins.
        //
        // WARNING: this is a fixed cap, not device-aware. On CUDA GPUs with
        // <24 GB VRAM, 12 GiB (plus the `vram_budget / 4` pinned sub-tier
        // below, which the degradation path does NOT reclaim once entries
        // are pinned — see `VramExpertCache::mark_hot`) can over-commit the
        // card alongside the resident dense core + KV + workspace. Users on
        // smaller cards should pass an explicit `--streaming-vram-budget`
        // rather than relying on this default.
        const DEFAULT_VRAM_BUDGET: u64 = 12 * 1024 * 1024 * 1024;
        let vram_budget_bytes = vram_budget.unwrap_or(DEFAULT_VRAM_BUDGET);
        // Pin sub-tier gets up to a quarter of the VRAM budget for hot experts.
        let vram_pin_budget = vram_budget_bytes / 4;
        let vram_cache = VramExpertCache::new(vram_budget_bytes, vram_pin_budget);

        // Async staging ring (Task 6): only when streaming is enabled — 3
        // slots x 128 MiB (384 MiB constant footprint, independent of the
        // VRAM cache's own budget). A ring construction failure (e.g. pinned
        // host memory exhausted) is non-fatal: streaming still works, just
        // synchronously (Task 5's correctness path), so this only logs and
        // falls back rather than propagating an error.
        let upload_ring = if expert_store.is_some() {
            const RING_SLOTS: usize = 3;
            const RING_SLOT_BYTES: usize = 128 * 1024 * 1024;
            match StagingRing::new(&ctx, RING_SLOTS, RING_SLOT_BYTES) {
                Ok(ring) => Some(ring),
                Err(e) => {
                    eprintln!(
                        "Async VRAM upload ring unavailable ({e}); falling back to synchronous expert uploads"
                    );
                    None
                }
            }
        } else {
            None
        };

        let this = Self {
            cfg: cfg.clone(),
            layer_meta,
            stream: Arc::clone(&stream),
            kernels,
            weights,
            expert_store,
            vram_cache,
            upload_ring,
            max_seq,
            pos: 0,
            k_caches,
            v_caches,
            inv_freq,
            hidden: alloc(hidden_size)?,
            hidden_alt: alloc(hidden_size)?,
            h_norm: alloc(hidden_size)?,
            q_buf: alloc(heads * qk_head)?,
            qa_buf: alloc(q_lora)?,
            qa_norm_buf: alloc(q_lora)?,
            kva_buf: alloc(kv_lora + cfg.mla.qk_rope_head_dim)?,
            ckv_buf: alloc(kv_lora)?,
            ckv_norm_buf: alloc(kv_lora)?,
            kvb_buf: alloc(heads * (cfg.mla.qk_nope_head_dim + v_head))?,
            attn_out: alloc(heads * v_head)?,
            proj_buf: alloc(hidden_size)?,
            ffn_gate: alloc(ffn_inter)?,
            ffn_up: alloc(ffn_inter)?,
            ffn_act: alloc(ffn_inter)?,
            ffn_down: alloc(hidden_size)?,
            ffn_accum: alloc(hidden_size)?,
            scores_scratch: alloc(heads * max_seq)?,
            logits_buf: alloc(cfg.vocab_size)?,
            model,
        };
        eprintln!(
            "DeepSeek fused GPU inference ready: {:.1} MB VRAM, {} layers",
            vram_mb,
            this.model.config().num_layers
        );
        Ok(this)
    }

    /// VRAM expert cache counters (spec §3), for callers that want to
    /// confirm the streamed GPU path actually uploaded/evicted experts
    /// (rather than silently running some other path). Always reflects the
    /// cache's current state, even when streaming is disabled (in which
    /// case it stays all-zero since `get_or_upload` is never called).
    pub fn vram_cache_stats(&self) -> crate::model::streaming::VramCacheStats {
        self.vram_cache.stats()
    }

    fn process_token(&mut self, token_id: u32, need_logits: bool) -> BackendResult<Vec<f32>> {
        if self.pos >= self.max_seq {
            return Err(BackendError::OperationFailed(format!(
                "context length exceeded: {} >= {}",
                self.pos, self.max_seq
            )));
        }

        if let Some(store) = self.expert_store.as_ref() {
            // Designate the hottest experts (spec §3 heat-pin sub-tier). Take
            // a bounded top slice — heat_snapshot is already sorted
            // hottest-first — so the mark cost stays O(k), not O(all experts).
            let hot: Vec<(usize, usize)> = store
                .heat_snapshot()
                .into_iter()
                .take(256)
                .map(|(key, _heat)| key)
                .collect();
            self.vram_cache.mark_hot(&hot);
        }

        let cfg = self.cfg.clone();
        let hidden_size = cfg.hidden_size;
        let heads = cfg.num_heads;
        let qk_head = cfg.mla.qk_head_dim();
        let qk_nope = cfg.mla.qk_nope_head_dim;
        let qk_rope = cfg.mla.qk_rope_head_dim;
        let v_head = cfg.mla.v_head_dim;
        let kv_lora = cfg.mla.kv_lora_rank;
        let norm_eps = cfg.norm_eps;
        let position = self.pos;

        // Embedding lookup on CPU (row copy), upload once.
        let emb = self
            .model
            .embed_token_pub(token_id)
            .map_err(|e| BackendError::OperationFailed(format!("embed: {e}")))?;
        self.stream
            .memcpy_htod(emb.as_f32()?, &mut self.hidden)
            .map_err(|e| BackendError::OperationFailed(format!("embed upload: {e}")))?;

        let num_layers = cfg.num_layers;
        for layer_idx in 0..num_layers {
            let p = format!("blk.{layer_idx}");
            let meta_q_lora = self.layer_meta[layer_idx].has_q_lora;
            let meta_is_moe = self.layer_meta[layer_idx].is_moe;
            let meta_mscale = self.layer_meta[layer_idx].cos_sin_mscale;
            let meta_softmax_scale = self.layer_meta[layer_idx].softmax_scale;

            // ---- Attention ----
            norm_gpu(
                &self.kernels,
                &self.weights,
                &self.stream,
                hidden_size,
                norm_eps,
                &format!("{p}.attn_norm.weight"),
                "__no_bias__",
                &self.hidden,
                &mut self.h_norm,
            )?;

            if !meta_q_lora {
                linear_gpu(
                    &self.kernels,
                    &self.weights,
                    &self.stream,
                    &format!("{p}.attn_q.weight"),
                    None,
                    &self.h_norm,
                    &mut self.q_buf,
                )?;
            } else {
                linear_gpu(
                    &self.kernels,
                    &self.weights,
                    &self.stream,
                    &format!("{p}.attn_q_a.weight"),
                    None,
                    &self.h_norm,
                    &mut self.qa_buf,
                )?;
                norm_gpu(
                    &self.kernels,
                    &self.weights,
                    &self.stream,
                    cfg.mla.q_lora_rank.unwrap_or(0),
                    norm_eps,
                    &format!("{p}.attn_q_a_norm.weight"),
                    "__no_bias__",
                    &self.qa_buf,
                    &mut self.qa_norm_buf,
                )?;
                linear_gpu(
                    &self.kernels,
                    &self.weights,
                    &self.stream,
                    &format!("{p}.attn_q_b.weight"),
                    None,
                    &self.qa_norm_buf,
                    &mut self.q_buf,
                )?;
            }

            linear_gpu(
                &self.kernels,
                &self.weights,
                &self.stream,
                &format!("{p}.attn_kv_a_mqa.weight"),
                None,
                &self.h_norm,
                &mut self.kva_buf,
            )?;
            // c_kv = first kv_lora dims; norm it.
            self.stream
                .memcpy_dtod(&self.kva_buf.slice(0..kv_lora), &mut self.ckv_buf)
                .map_err(|e| BackendError::OperationFailed(format!("ckv slice: {e}")))?;
            norm_gpu(
                &self.kernels,
                &self.weights,
                &self.stream,
                kv_lora,
                norm_eps,
                &format!("{p}.attn_kv_a_norm.weight"),
                "__no_bias__",
                &self.ckv_buf,
                &mut self.ckv_norm_buf,
            )?;
            linear_gpu(
                &self.kernels,
                &self.weights,
                &self.stream,
                &format!("{p}.attn_kv_b.weight"),
                None,
                &self.ckv_norm_buf,
                &mut self.kvb_buf,
            )?;

            // Rope + cache write, then attention.
            {
                let config = LaunchConfig {
                    grid_dim: (heads as u32, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                };
                crate::launch_kernel!(
                    self.stream,
                    self.kernels.mla_rope_write,
                    config,
                    &mut self.q_buf,
                    &self.kva_buf,
                    &self.kvb_buf,
                    &mut self.k_caches[layer_idx],
                    &mut self.v_caches[layer_idx],
                    &self.inv_freq,
                    &meta_mscale,
                    &(position as i32),
                    &(heads as i32),
                    &(qk_nope as i32),
                    &(qk_rope as i32),
                    &(v_head as i32),
                    &(self.max_seq as i32),
                    &(kv_lora as i32)
                )
                .map_err(|e| BackendError::OperationFailed(format!("mla_rope_write: {e}")))?;

                crate::launch_kernel!(
                    self.stream,
                    self.kernels.mla_attn,
                    config,
                    &self.q_buf,
                    &self.k_caches[layer_idx],
                    &self.v_caches[layer_idx],
                    &mut self.scores_scratch,
                    &mut self.attn_out,
                    &meta_softmax_scale,
                    &(position as i32),
                    &(heads as i32),
                    &(qk_head as i32),
                    &(v_head as i32),
                    &(self.max_seq as i32)
                )
                .map_err(|e| BackendError::OperationFailed(format!("mla_attn: {e}")))?;
            }

            linear_gpu(
                &self.kernels,
                &self.weights,
                &self.stream,
                &format!("{p}.attn_output.weight"),
                None,
                &self.attn_out,
                &mut self.proj_buf,
            )?;
            add_gpu(
                &self.kernels,
                &self.stream,
                hidden_size,
                &self.hidden,
                &self.proj_buf,
                &mut self.hidden_alt,
            )?;
            std::mem::swap(&mut self.hidden, &mut self.hidden_alt);

            // ---- FFN ----
            norm_gpu(
                &self.kernels,
                &self.weights,
                &self.stream,
                hidden_size,
                norm_eps,
                &format!("{p}.ffn_norm.weight"),
                "__no_bias__",
                &self.hidden,
                &mut self.h_norm,
            )?;

            if !meta_is_moe {
                {
                    self.swiglu_ffn(
                        &format!("{p}.ffn_gate.weight"),
                        &format!("{p}.ffn_up.weight"),
                        &format!("{p}.ffn_down.weight"),
                        cfg.intermediate_size,
                        hidden_size,
                    )?;
                    self.stream
                        .memcpy_dtod(&self.ffn_down, &mut self.ffn_accum)
                        .map_err(|e| BackendError::OperationFailed(format!("ffn copy: {e}")))?;
                }
            } else {
                {
                    // Routing decision on CPU from the (tiny) normed hidden.
                    let h_cpu = self
                        .stream
                        .clone_dtoh(&self.h_norm)
                        .map_err(|e| BackendError::OperationFailed(format!("route dl: {e}")))?;
                    let (idx, w) = {
                        let DeepSeekFfn::Moe(moe) = &self.model.layers()[layer_idx].ffn else {
                            return Err(BackendError::OperationFailed(
                                "layer meta says MoE but layer is dense".into(),
                            ));
                        };
                        moe.select_experts(&h_cpu)
                            .map_err(|e| BackendError::OperationFailed(format!("route: {e}")))?
                    };

                    self.stream
                        .memset_zeros(&mut self.ffn_accum)
                        .map_err(|e| BackendError::OperationFailed(format!("zero: {e}")))?;

                    let e_inter = cfg.expert_intermediate_size;
                    if let Some(store) = self.expert_store.clone() {
                        // Streamed path (spec §3): source each selected
                        // expert's bytes from the RAM store (NVMe → page
                        // cache → RAM), upload-on-miss into the VRAM cache,
                        // resolve swiglu from the cached VRAM handle.
                        let cached = store
                            .get_many(layer_idx, &idx)
                            .map_err(|e| BackendError::OperationFailed(format!("stream get_many: {e}")))?;
                        for ((&e, &we), c) in idx.iter().zip(w.iter()).zip(cached.iter()) {
                            let key = (layer_idx, e);
                            let handle = {
                                let mut uploader = match self.upload_ring.as_mut() {
                                    Some(ring) => super::vram_uploader::GpuExpertUploader::with_ring(
                                        &mut self.weights,
                                        ring,
                                    ),
                                    None => super::vram_uploader::GpuExpertUploader::new(
                                        &mut self.weights,
                                    ),
                                };
                                self.vram_cache
                                    .get_or_upload(key, c.as_ref(), &mut uploader)
                                    .map_err(|e| BackendError::OperationFailed(format!("vram cache: {e}")))?
                            };
                            self.swiglu_ffn(&handle.gate, &handle.up, &handle.down, e_inter, hidden_size)?;
                            self.scale_add(we, hidden_size)?;
                        }
                    } else {
                        // Resident path (streaming off) — unchanged.
                        for (&e, &we) in idx.iter().zip(w.iter()) {
                            self.swiglu_ffn(
                                &format!("{p}.ffn_gate_exps.{e}.weight"),
                                &format!("{p}.ffn_up_exps.{e}.weight"),
                                &format!("{p}.ffn_down_exps.{e}.weight"),
                                e_inter,
                                hidden_size,
                            )?;
                            self.scale_add(we, hidden_size)?;
                        }
                    }
                    if cfg.deepseek_moe.n_shared_experts > 0 {
                        let shexp_inter = cfg.deepseek_moe.n_shared_experts * e_inter;
                        self.swiglu_ffn(
                            &format!("{p}.ffn_gate_shexp.weight"),
                            &format!("{p}.ffn_up_shexp.weight"),
                            &format!("{p}.ffn_down_shexp.weight"),
                            shexp_inter,
                            hidden_size,
                        )?;
                        self.scale_add(1.0, hidden_size)?;
                    }
                }
            }

            add_gpu(
                &self.kernels,
                &self.stream,
                hidden_size,
                &self.hidden,
                &self.ffn_accum,
                &mut self.hidden_alt,
            )?;
            std::mem::swap(&mut self.hidden, &mut self.hidden_alt);
        }

        self.pos += 1;

        if !need_logits {
            return Ok(Vec::new());
        }
        norm_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            hidden_size,
            norm_eps,
            "output_norm.weight",
            "__no_bias__",
            &self.hidden,
            &mut self.h_norm,
        )?;
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            "output.weight",
            None,
            &self.h_norm,
            &mut self.logits_buf,
        )?;
        self.stream
            .clone_dtoh(&self.logits_buf)
            .map_err(|e| BackendError::OperationFailed(format!("logits dl: {e}")))
    }

    /// gate/up/silu/mul/down into `ffn_down`, using `ffn_gate/ffn_up/ffn_act`
    /// scratch (sized for the largest intermediate; kernels are launched at
    /// the actual `inter` size).
    fn swiglu_ffn(
        &mut self,
        gate_name: &str,
        up_name: &str,
        down_name: &str,
        inter: usize,
        _hidden: usize,
    ) -> BackendResult<()> {
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            gate_name,
            None,
            &self.h_norm,
            &mut self.ffn_gate,
        )?;
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            up_name,
            None,
            &self.h_norm,
            &mut self.ffn_up,
        )?;
        silu_gpu(&self.kernels, &self.stream, inter, &mut self.ffn_gate)?;
        mul_gpu(
            &self.kernels,
            &self.stream,
            inter,
            &self.ffn_gate,
            &self.ffn_up,
            &mut self.ffn_act,
        )?;
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            down_name,
            None,
            &self.ffn_act,
            &mut self.ffn_down,
        )?;
        Ok(())
    }

    /// ffn_accum += w * ffn_down
    fn scale_add(&mut self, w: f32, n: usize) -> BackendResult<()> {
        let config = LaunchConfig {
            grid_dim: (n.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        crate::launch_kernel!(
            self.stream,
            self.kernels.scale_add_f32,
            config,
            &mut self.ffn_accum,
            &self.ffn_down,
            &w,
            &(n as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("scale_add: {e}")))
    }
}

impl GpuInference for DeepSeekGpuInference {
    fn forward(&mut self, token_id: u32) -> BackendResult<Vec<f32>> {
        self.process_token(token_id, true)
    }

    fn prefill_token(&mut self, token_id: u32) -> BackendResult<()> {
        self.process_token(token_id, false).map(|_| ())
    }

    fn reset(&mut self) {
        self.pos = 0;
    }

    fn position(&self) -> usize {
        self.pos
    }

    fn vram_cache_stats(&self) -> Option<crate::model::streaming::VramCacheStats> {
        Some(self.vram_cache_stats())
    }
}
