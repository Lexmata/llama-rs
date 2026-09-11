//! Multi-head Latent Attention for DeepSeek V4 (Flash).
//!
//! V4's MLA differs from V2/V3's in five ways (all pinned against the
//! reference `inference/model.py` of `deepseek-ai/DeepSeek-V4-Flash-0731`
//! and the real UD-Q4_K_XL GGUF tensor inventory):
//!
//! 1. **Shared compressed KV.** There is no per-head `kv_b` expansion:
//!    `attn_kv` projects straight to one 512-dim vector per position that
//!    serves as BOTH keys and values for every head (`sparse_attn(q, kv,
//!    ...)` takes a single `[n, head_dim]` KV tensor).
//! 2. **Parameter-free RMS norm on Q.** After `q_b`, each head's 512-dim
//!    query is RMS-normalized (`q *= rsqrt(mean(q^2) + eps)`); no weight.
//! 3. **Attention sinks.** A per-head scalar (`attn_sinks[64]`) contributes
//!    `exp(sink)` to the softmax denominator only — pure attention-mass
//!    absorber, no value vector.
//! 4. **Grouped low-rank O projection.** Per-head 512-dim outputs are
//!    grouped (`o_groups`, 8) through `attn_output_a` (`[4096, 8192]` =
//!    eight `[4096, 1024]` blocks) then `attn_output_b` (`[8192, 4096]`).
//! 5. **Sliding window + compression.** Decode attends the last
//!    `window_size` (128) full-resolution positions plus compressed
//!    positions selected by the indexer (P1b-4). This file implements the
//!    dense/window path; the compressed path plugs into
//!    [`MlaV4Layer::forward_decode`] via the cache's compressed region.
//!
//! ```text
//!   q    = rmsnorm_noweight(q_b(rmsnorm(q_a(x))))   # [heads, 512]
//!   q    -> q_nope [heads, 448] | q_pe [heads, 64]
//!   kv   = rmsnorm(kv_proj(x))                      # [512] shared
//!   q_pe, kv_pe = rope(q_pe, kv_pe, position)       # plain theta, dense layers
//!   scores_h[i] = scale * q_h . kv[slot_i]          # over window slots
//!   attn = softmax(scores; sink)                    # denom += exp(sink_h)
//!   o_h  = sum_i attn[i] * kv[slot_i]               # values == keys
//!   o    = derotate(o[..., -64:])                   # inverse RoPE
//!   out  = wo_b(concat_g wo_a_g(o_group_g))         # grouped low-rank O
//! ```

use crate::backend::Backend;
use crate::model::error::{ModelError, ModelResult};
use crate::model::layers::{Linear, RMSNorm};
use crate::model::rope_yarn::{YarnParams, build_yarn_inv_freq};
use crate::tensor::{DType, Tensor, TensorStorage};

/// YaRN rope parameters for one V4 rope table (dense or compressed).
/// `factor == 1.0` reduces to plain RoPE (the extra/interpolated terms
/// coincide), which is how dense layers disable YaRN.
#[derive(Debug, Clone, Copy)]
pub struct MlaV4RopeParams {
    /// Base frequency (`rope_theta` dense, `compress_rope_theta` compressed).
    pub freq_base: f32,
    /// YaRN factor (1.0 dense / 16.0 compressed).
    pub factor: f32,
    /// Original context length (0.0 dense / 65536.0 compressed).
    pub orig_ctx: f32,
    /// YaRN fast/slow boundaries (32.0 / 1.0).
    pub beta_fast: f32,
    /// YaRN fast/slow boundaries (32.0 / 1.0).
    pub beta_slow: f32,
}

/// Indexer geometry for ratio-4 (CSA) layers.
#[derive(Debug, Clone, Copy)]
pub struct MlaV4IndexerConfig {
    /// Indexer heads (64).
    pub n_heads: usize,
    /// Indexer head dim (128).
    pub head_dim: usize,
    /// Top-k compressed positions (512).
    pub top_k: usize,
}

/// Configuration for one V4 MLA layer.
#[derive(Debug, Clone, Copy)]
pub struct MlaV4Config {
    /// Attention heads (64).
    pub num_heads: usize,
    /// Q LoRA rank (1024).
    pub q_lora_rank: usize,
    /// Non-positional head dim (448 = head_dim - rope).
    pub qk_nope_head_dim: usize,
    /// Rotary head dim (64).
    pub qk_rope_head_dim: usize,
    /// Shared KV dim == per-head dim (512).
    pub head_dim: usize,
    /// Output groups (8).
    pub o_groups: usize,
    /// Per-group output LoRA rank (1024).
    pub o_lora_rank: usize,
    /// Sliding window (128).
    pub window_size: usize,
    /// RMS norm epsilon.
    pub norm_eps: f32,
    /// Compression ratio for this layer: 0 = dense, 4 = CSA (indexer),
    /// 128 = HCA (uniform). From the per-layer `compress_ratios` schedule.
    pub compress_ratio: u32,
    /// Indexer geometry. `Some` iff `compress_ratio == 4`.
    pub indexer: Option<MlaV4IndexerConfig>,
    /// Dense-position rope table params (YaRN disabled, base theta).
    pub dense_rope: MlaV4RopeParams,
    /// Compressed-position rope table params (compress theta + YaRN).
    pub compress_rope: MlaV4RopeParams,
}

/// Ring cache of full-resolution compressed-KV vectors, `[window, head_dim]`,
/// plus the compressed region and compressor/indexer decode state for
/// CSA/HCA layers (empty on dense layers).
///
/// `non_exhaustive`: construction goes through `new` (which validates the
/// geometry); fields stay `pub` for cross-module reads.
#[derive(Debug)]
#[non_exhaustive]
pub struct MlaV4Cache {
    /// Ring buffer, slot `position % window_size`.
    pub ring: Tensor,
    /// Number of tokens written so far (drives the valid window).
    pub len: usize,
    /// Compressed region, `[comp_slots, head_dim]`: pooled vectors in slot
    /// order (slot `g` holds tokens `[g * ratio, (g + 1) * ratio)`).
    /// Zero-slot on dense layers.
    pub comp: Tensor,
    /// Pooled vectors written so far (`(position + 1) / ratio`).
    pub comp_len: usize,
    /// Main compressor decode state, created on first use.
    pub comp_state: Option<Dsv4CompressorState>,
    /// Indexer's own compressed region, `[comp_slots, index_head_dim]`
    /// (the indexer's private compressor pools 128-dim vectors for
    /// scoring; only the main region feeds attention).
    pub idx_cache: Tensor,
    /// Indexer compressor decode state, created on first use.
    pub idx_state: Option<Dsv4CompressorState>,
}

impl MlaV4Cache {
    /// `window_size` and `head_dim` must be nonzero; a zero window would
    /// divide by zero on every decode (`position % win`). `comp_slots`
    /// sizes the compressed region (`max_seq_len / ratio + 1` from the
    /// builder; 0 on dense layers). `idx_head_dim` is the indexer head dim
    /// (128) on CSA layers, 0 elsewhere.
    pub fn new(
        window_size: usize,
        head_dim: usize,
        comp_slots: usize,
        idx_head_dim: usize,
    ) -> ModelResult<Self> {
        if window_size == 0 || head_dim == 0 {
            return Err(ModelError::ConfigError(format!(
                "MlaV4Cache needs nonzero window_size and head_dim, got {window_size} x {head_dim}"
            )));
        }
        Ok(Self {
            ring: Tensor::zeros(vec![window_size, head_dim], DType::F32),
            len: 0,
            comp: Tensor::zeros(vec![comp_slots, head_dim], DType::F32),
            comp_len: 0,
            comp_state: None,
            idx_cache: Tensor::zeros(vec![comp_slots, idx_head_dim], DType::F32),
            idx_state: None,
        })
    }

    /// Forget all cached positions (start a new sequence). Compressor
    /// states are dropped (not just rewound): their `-inf` score seeding
    /// is part of construction, and re-seeding is cheaper than trusting a
    /// manual reset to reproduce it.
    pub fn reset(&mut self) {
        self.len = 0;
        self.comp_len = 0;
        self.comp_state = None;
        self.idx_state = None;
    }
}

/// One V4 MLA attention layer (dense sliding-window path plus the
/// CSA/HCA compressed path when the layer's schedule entry is nonzero).
#[derive(Debug)]
pub struct MlaV4Layer {
    /// Architecture configuration.
    pub mla: MlaV4Config,
    /// Q path: `attn_q_a` + `attn_q_a_norm` + `attn_q_b`.
    pub q_a_proj: Linear,
    pub q_a_norm: RMSNorm,
    pub q_b_proj: Linear,
    /// Shared compressed KV: `attn_kv` + `attn_kv_a_norm`.
    pub kv_proj: Linear,
    pub kv_norm: RMSNorm,
    /// Grouped output: `attn_output_a` (`[4096, 8192]`, eight column
    /// blocks) + `attn_output_b` (`[8192, 4096]`).
    pub output_a: Tensor,
    pub output_b: Linear,
    /// Per-head attention sinks (`attn_sinks[64]`).
    pub sinks: Vec<f32>,
    /// Gated-pooling compressor (`attn_compressor_*`). `Some` exactly on
    /// CSA/HCA layers (`compress_ratio != 0`).
    pub compressor: Option<Dsv4Compressor>,
    /// Sparse indexer (`indexer.*`). `Some` exactly on CSA layers
    /// (`compress_ratio == 4`).
    pub indexer: Option<Dsv4Indexer>,

    /// Inverse rope frequencies for the rope dims: the dense table
    /// (`rope_theta`, YaRN disabled) on dense layers, the compress table
    /// (`compress_rope_theta` + YaRN) on CSA/HCA layers. The reference
    /// ropes window positions with the compress table whenever the layer
    /// compresses, so the table follows the schedule, not the position.
    pub rope_inv_freq: Vec<f32>,
    /// Attention scale: `head_dim^-0.5` with NO YaRN mscale correction
    /// (the reference uses the bare `head_dim ** -0.5`).
    pub softmax_scale: f32,
}

impl MlaV4Layer {
    /// Build from already-loaded weights.
    // Rationale for the allow: single call-site constructor bundle; cap:
    // no 12th param without folding into a params struct.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mla: MlaV4Config,
        q_a_proj: Linear,
        q_a_norm: RMSNorm,
        q_b_proj: Linear,
        kv_proj: Linear,
        kv_norm: RMSNorm,
        output_a: Tensor,
        output_b: Linear,
        sinks: Vec<f32>,
        compressor: Option<Dsv4Compressor>,
        indexer: Option<Dsv4Indexer>,
    ) -> ModelResult<Self> {
        // Validate geometry BEFORE any division or modulo: every field
        // here ultimately derives from GGUF metadata, so a zero or
        // inverted value must be a loud ConfigError, never a panic.
        if mla.num_heads == 0 || mla.o_groups == 0 {
            return Err(ModelError::ConfigError(format!(
                "num_heads and o_groups must be nonzero, got {} and {}",
                mla.num_heads, mla.o_groups
            )));
        }
        if mla.head_dim == 0 || mla.window_size == 0 {
            return Err(ModelError::ConfigError(format!(
                "head_dim and window_size must be nonzero, got {} and {}",
                mla.head_dim, mla.window_size
            )));
        }
        if mla.qk_rope_head_dim > mla.head_dim {
            return Err(ModelError::ConfigError(format!(
                "qk_rope_head_dim {} exceeds head_dim {}",
                mla.qk_rope_head_dim, mla.head_dim
            )));
        }
        if sinks.len() != mla.num_heads {
            return Err(ModelError::ConfigError(format!(
                "attn_sinks len {} != num_heads {}",
                sinks.len(),
                mla.num_heads
            )));
        }
        if !mla.num_heads.is_multiple_of(mla.o_groups) {
            return Err(ModelError::ConfigError(format!(
                "num_heads {} not divisible by o_groups {}",
                mla.num_heads, mla.o_groups
            )));
        }
        // build_yarn_inv_freq asserts even dims with a panic; reject first.
        if mla.qk_rope_head_dim % 2 == 1 {
            return Err(ModelError::ConfigError(format!(
                "qk_rope_head_dim {} must be even",
                mla.qk_rope_head_dim
            )));
        }
        let heads_per_group = mla.num_heads / mla.o_groups;
        // output_a is [group_in, groups * o_lora_rank] with
        // group_in = heads_per_group * head_dim. Every alloc-size
        // product here is checked: hostile geometry must fail loudly
        // (ConfigError) BEFORE the shape compare or any per-decode
        // `vec![0.0; n]` alloc, never wrap or panic mid-decode.
        let group_in = heads_per_group.checked_mul(mla.head_dim).ok_or_else(|| {
            ModelError::ConfigError("attn_output_a group width overflows usize".into())
        })?;
        let group_out = mla.o_groups.checked_mul(mla.o_lora_rank).ok_or_else(|| {
            ModelError::ConfigError("attn_output_a group output overflows usize".into())
        })?;
        if mla.num_heads.checked_mul(mla.head_dim).is_none() {
            return Err(ModelError::ConfigError(
                "num_heads * head_dim overflows usize".into(),
            ));
        }
        if output_a.shape() != [group_in, group_out] {
            return Err(ModelError::ConfigError(format!(
                "attn_output_a shape {:?} != [{group_in}, {group_out}]",
                output_a.shape()
            )));
        }
        if mla.compress_ratio != 0 && mla.compress_ratio != 4 && mla.compress_ratio != 128 {
            return Err(ModelError::ConfigError(format!(
                "unsupported compress_ratio {} (expected 0, 4, or 128)",
                mla.compress_ratio
            )));
        }
        if (mla.compress_ratio == 4) != mla.indexer.is_some() {
            return Err(ModelError::ConfigError(
                "indexer config must be present exactly on ratio-4 (CSA) layers".into(),
            ));
        }
        // Weights must match the schedule: a compressor exactly on
        // CSA/HCA layers, an indexer exactly on CSA layers. A present
        // compressor on a dense layer (or vice versa) is a builder bug
        // or a mis-sliced checkpoint, never something to run around.
        if (mla.compress_ratio != 0) != compressor.is_some() {
            return Err(ModelError::ConfigError(format!(
                "compressor weights must be present exactly on compress layers, ratio {}",
                mla.compress_ratio
            )));
        }
        if (mla.compress_ratio == 4) != indexer.is_some() {
            return Err(ModelError::ConfigError(format!(
                "indexer weights must be present exactly on CSA layers, ratio {}",
                mla.compress_ratio
            )));
        }
        // Rope table follows the schedule: dense layers rope at
        // `rope_theta` with YaRN disabled (factor 1 makes the ramp a
        // no-op, inter == extra); CSA/HCA layers rope everything —
        // window queries/keys AND pooled vectors — at
        // `compress_rope_theta` with YaRN, exactly like the reference,
        // which builds one freqs table per layer from its own
        // compress-or-dense branch.
        let rope_params = if mla.compress_ratio == 0 {
            mla.dense_rope
        } else {
            mla.compress_rope
        };
        let yarn = YarnParams {
            freq_base: rope_params.freq_base,
            factor: rope_params.factor,
            original_max_position_embeddings: rope_params.orig_ctx,
            beta_fast: rope_params.beta_fast,
            beta_slow: rope_params.beta_slow,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        };
        // Reference V4 attention uses bare `head_dim ** -0.5` with
        // unit-magnitude cos/sin (no mscale folding): assert the params
        // actually give that rather than assuming it.
        if yarn.cos_sin_mscale() != 1.0 {
            return Err(ModelError::ConfigError(format!(
                "rope params must yield unit cos/sin magnitude, got {}",
                yarn.cos_sin_mscale()
            )));
        }
        let rope_inv_freq = build_yarn_inv_freq(mla.qk_rope_head_dim, &yarn);
        let softmax_scale = (mla.head_dim as f32).powf(-0.5);
        Ok(Self {
            mla,
            q_a_proj,
            q_a_norm,
            q_b_proj,
            kv_proj,
            kv_norm,
            output_a,
            output_b,
            sinks,
            compressor,
            indexer,
            rope_inv_freq,
            softmax_scale,
        })
    }

    /// Decode one token at `position`.
    ///
    /// Writes the shared KV into `cache` slot `position % window_size` and
    /// attends over the valid window (up to `window_size` most recent
    /// positions) plus the sink term. `hidden_in`/`out` are `[hidden]`
    /// with `hidden == num_heads * head_dim / groups... ` — precisely,
    /// `hidden == group_out_total` is NOT required: `hidden` is the model
    /// dim (4096); the grouped projection maps back to it via `output_b`.
    ///
    /// TODO(P1b-6): thread a reusable scratch workspace through this path
    /// (per-token `zeros`/`to_vec`/view rebuilds) and precompute the
    /// grouped-O column views once at build instead of per decode.
    /// Acceptance: per-token allocation benchmark before/after; expires
    /// before the V4 perf pass (revisit or remove then).
    pub fn forward_decode(
        &self,
        hidden_in: &Tensor,
        out: &mut Tensor,
        cache: &mut MlaV4Cache,
        position: usize,
        backend: &dyn Backend,
    ) -> ModelResult<()> {
        let m = self.mla;
        if hidden_in.shape().len() != 1 {
            return Err(ModelError::ConfigError(format!(
                "MlaV4Layer expects 1D [hidden] input, got shape {:?}",
                hidden_in.shape()
            )));
        }
        let hidden = hidden_in.shape()[0];
        if cache.ring.shape() != [m.window_size, m.head_dim] {
            return Err(ModelError::ConfigError(format!(
                "MlaV4Cache ring shape {:?} != [window {}, head_dim {}]",
                cache.ring.shape(),
                m.window_size,
                m.head_dim
            )));
        }
        if out.shape() != [hidden] {
            return Err(ModelError::ConfigError(format!(
                "MlaV4Layer output shape {:?} != [hidden={hidden}]",
                out.shape()
            )));
        }
        // Strictly sequential driving: token `position` must follow
        // `position - 1` (the model loop guarantees it). A repeated or
        // skipped position would silently corrupt the window order — the
        // compressor already enforces this for pooled slots; the dense
        // path needs the same guard.
        if position != cache.len {
            return Err(ModelError::ConfigError(format!(
                "non-sequential decode position {position} != cache len {}",
                cache.len
            )));
        }

        // ---- Q path: q_a -> norm -> q_b -> per-head RMS norm ----
        let mut q_low = Tensor::zeros(vec![m.q_lora_rank], DType::F32);
        self.q_a_proj
            .forward(hidden_in, &mut q_low, backend)
            .map_err(ModelError::Backend)?;
        let mut q_low_n = Tensor::zeros(vec![m.q_lora_rank], DType::F32);
        self.q_a_norm
            .forward(&q_low, &mut q_low_n, backend)
            .map_err(ModelError::Backend)?;
        let q_flat_len = m.num_heads.checked_mul(m.head_dim).ok_or_else(|| {
            ModelError::ConfigError("num_heads * head_dim overflows usize".into())
        })?;
        let mut q_flat = Tensor::zeros(vec![q_flat_len], DType::F32);
        self.q_b_proj
            .forward(&q_low_n, &mut q_flat, backend)
            .map_err(ModelError::Backend)?;
        // Parameter-free per-head RMS norm (reference: `q *= rsqrt(...)`).
        {
            let q = q_flat.as_f32_mut()?;
            for h in 0..m.num_heads {
                let row = &mut q[h * m.head_dim..(h + 1) * m.head_dim];
                let mean = row.iter().map(|&v| v * v).sum::<f32>() / m.head_dim as f32;
                let rsqrt = (mean + m.norm_eps).sqrt().recip();
                for v in row.iter_mut() {
                    *v *= rsqrt;
                }
            }
        }

        // ---- KV path: shared compressed vector ----
        let mut kv = Tensor::zeros(vec![m.head_dim], DType::F32);
        self.kv_proj
            .forward(hidden_in, &mut kv, backend)
            .map_err(ModelError::Backend)?;
        let mut kv_n = Tensor::zeros(vec![m.head_dim], DType::F32);
        self.kv_norm
            .forward(&kv, &mut kv_n, backend)
            .map_err(ModelError::Backend)?;

        // ---- RoPE on the trailing rope dims of q (per head) and kv ----
        // Interleaved pairing (adjacent dims), matching the reference
        // `view_as_complex(unflatten(-1, (-1, 2)))`.
        Self::rope_trailing(
            &mut q_flat,
            m.num_heads,
            m.head_dim,
            m.qk_rope_head_dim,
            position,
            &self.rope_inv_freq,
            false,
        )?;
        Self::rope_trailing(
            &mut kv_n,
            1,
            m.head_dim,
            m.qk_rope_head_dim,
            position,
            &self.rope_inv_freq,
            false,
        )?;

        // ---- Write cache slot ----
        let win = m.window_size;
        {
            let ring = cache.ring.as_f32_mut()?;
            let kv_data = kv_n.as_f32()?;
            let slot = position % win;
            ring[slot * m.head_dim..(slot + 1) * m.head_dim].copy_from_slice(kv_data);
        }
        cache.len += 1;

        // ---- Compressed path (CSA/HCA layers): step the pooling
        // compressor, file newly pooled vectors, and select the
        // compressed slots for this position (see `step_compressed`).
        // Dense layers skip all of this (their cache carries no
        // compressed region).
        let comp_slots: Vec<usize> =
            self.step_compressed(hidden_in, &q_low_n, cache, position, backend)?;

        // ---- Window positions, oldest -> newest (matches
        // `get_window_topk_idxs` for decode: ring order starting after the
        // just-written slot, wrapping around) ----
        let valid = cache.len.min(win);
        let newest_slot = position % win;
        let mut slots = Vec::with_capacity(valid);
        for i in 0..valid {
            slots.push((newest_slot + win - valid + 1 + i) % win);
        }

        // ---- Sparse softmax with sink over window + compressed keys ----
        // (see `attend`). The key set is the reference's concatenated
        // `[window_topk, compress_topk]` index list; order is irrelevant
        // (attention sums), only membership matters.
        let q_data = q_flat.as_f32()?;
        let ring = cache.ring.as_f32()?;
        // Never touch the compressed region on dense layers: it is a
        // zero-slot tensor, and `as_f32` on an empty buffer aborts under
        // the debug UB checks.
        let comp_data_opt: Option<&[f32]> = if m.compress_ratio != 0 {
            Some(cache.comp.as_f32()?)
        } else {
            None
        };
        let mut keys: Vec<&[f32]> = Vec::with_capacity(slots.len() + comp_slots.len());
        for &s in slots.iter() {
            keys.push(&ring[s * m.head_dim..(s + 1) * m.head_dim]);
        }
        if let Some(comp_data) = comp_data_opt {
            for &s in comp_slots.iter() {
                keys.push(&comp_data[s * m.head_dim..(s + 1) * m.head_dim]);
            }
        }
        // o[h][d], heads-major (see `attend`).
        let mut o = self.attend(q_data, &keys)?;

        // ---- Inverse RoPE on the output rope dims (reference applies
        // `apply_rotary_emb(o[..., -rd:], freqs, inverse=True)`) ----
        {
            let mut o_t = Tensor::from_f32(&o, vec![m.num_heads * m.head_dim])?;
            Self::rope_trailing(
                &mut o_t,
                m.num_heads,
                m.head_dim,
                m.qk_rope_head_dim,
                position,
                &self.rope_inv_freq,
                true,
            )?;
            o = o_t.as_f32()?.to_vec();
        }

        // ---- Grouped low-rank O: per group g, out_g = o_group_g @ A_g
        // (columns [g*o_lora_rank, (g+1)*o_lora_rank) of output_a), then
        // wo_b over the concatenated 8192-dim vector. ----
        let heads_per_group = m.num_heads / m.o_groups;
        let group_in = heads_per_group * m.head_dim;
        // Column-block geometry, validated once: group_in must cover whole
        // blocks or the per-group byte ranges would split a block.
        let blk = self.output_a.dtype().block_size();
        let blkb = self.output_a.dtype().block_bytes();
        if !group_in.is_multiple_of(blk) {
            return Err(ModelError::ConfigError(format!(
                "attn_output_a group width {group_in} is not a multiple of {blk}-element blocks"
            )));
        }
        let col_bytes = (group_in / blk)
            .checked_mul(blkb)
            .ok_or_else(|| ModelError::ConfigError("attn_output_a column size overflow".into()))?;
        let mut o_low = vec![
            0.0f32;
            m.o_groups.checked_mul(m.o_lora_rank).ok_or_else(|| {
                ModelError::ConfigError("o_groups * o_lora_rank overflows usize".into())
            })?
        ];
        {
            let a_bytes = self.output_a.data();
            for g in 0..m.o_groups {
                // Column block g of the GGUF [group_in, groups*o_lora_rank]
                // matrix: columns are contiguous byte ranges. Bounds are
                // checked BEFORE the raw-pointer add below — `from_storage`
                // validates too, but only after the pointer arithmetic.
                let byte_off = g
                    .checked_mul(m.o_lora_rank)
                    .and_then(|v| v.checked_mul(col_bytes))
                    .ok_or_else(|| {
                        ModelError::ConfigError("attn_output_a group offset overflow".into())
                    })?;
                let byte_len = m.o_lora_rank.checked_mul(col_bytes).ok_or_else(|| {
                    ModelError::ConfigError("attn_output_a group length overflow".into())
                })?;
                let byte_end = byte_off.checked_add(byte_len).ok_or_else(|| {
                    ModelError::ConfigError("attn_output_a group range overflow".into())
                })?;
                if byte_end > a_bytes.len() {
                    return Err(ModelError::ConfigError(format!(
                        "attn_output_a group {g} range {byte_off}..{byte_end} exceeds {} bytes",
                        a_bytes.len()
                    )));
                }
                // SAFETY: pointer borrows `self.output_a`'s bytes, which
                // outlive this call; the view is dropped before return,
                // mirroring the streaming zero-copy pattern.
                let storage =
                    unsafe { TensorStorage::view(a_bytes.as_ptr().add(byte_off), byte_len) };
                let a_g = unsafe {
                    Tensor::from_storage(
                        storage,
                        vec![group_in, m.o_lora_rank],
                        self.output_a.dtype(),
                        0,
                    )
                }
                .map_err(ModelError::Tensor)?;
                let in_g = Tensor::from_f32(&o[g * group_in..(g + 1) * group_in], vec![group_in])?;
                let mut out_g = Tensor::zeros(vec![m.o_lora_rank], DType::F32);
                backend
                    .vec_mat_q(&in_g, &a_g, &mut out_g)
                    .map_err(ModelError::Backend)?;
                o_low[g * m.o_lora_rank..(g + 1) * m.o_lora_rank].copy_from_slice(out_g.as_f32()?);
            }
        }
        let o_low_t = Tensor::from_f32(&o_low, vec![m.o_groups * m.o_lora_rank])?;
        self.output_b
            .forward(&o_low_t, out, backend)
            .map_err(ModelError::Backend)?;
        // The grouped-O output is final: a non-finite here (overflowed
        // projection, NaN weights) must fail loudly, never return silent
        // garbage as logits input.
        if out.as_f32()?.iter().any(|v| !v.is_finite()) {
            return Err(ModelError::ConfigError(
                "MlaV4Layer grouped-O output non-finite".into(),
            ));
        }
        Ok(())
    }

    /// Compressed decode step for CSA/HCA layers; dense layers return an
    /// empty selection immediately.
    ///
    /// Steps the pooling compressor, files newly pooled vectors into the
    /// cache's compressed region in slot order, and selects the
    /// compressed slots for this position (indexer top-k on CSA layers,
    /// uniform over all pooled slots on HCA layers). Returns the selected
    /// slot ids.
    ///
    /// Driving is strictly sequential: token `position` must follow
    /// `position - 1` (the model loop guarantees it). A pooled slot
    /// that does not extend `comp_len` is a caller bug, not a silent
    /// hole in the attention set.
    fn step_compressed(
        &self,
        hidden_in: &Tensor,
        q_low_n: &Tensor,
        cache: &mut MlaV4Cache,
        position: usize,
        backend: &dyn Backend,
    ) -> ModelResult<Vec<usize>> {
        let m = self.mla;
        let mut comp_slots: Vec<usize> = Vec::new();
        if m.compress_ratio != 0 {
            let ratio = m.compress_ratio as usize;
            let comp_ref = self.compressor.as_ref().ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "compress layer (ratio {ratio}) carries no compressor weights"
                ))
            })?;
            let xs = hidden_in.as_f32()?;
            if cache.comp_state.is_none() {
                cache.comp_state = Some(Dsv4CompressorState::new(ratio, comp_ref.wide())?);
            }
            let st = cache.comp_state.as_mut().ok_or_else(|| {
                ModelError::ConfigError("compressor state creation failed".into())
            })?;
            if let Some((slot, v)) = comp_ref.step(xs, position, st, backend)? {
                if slot != cache.comp_len {
                    return Err(ModelError::ConfigError(format!(
                        "compressor pooled slot {slot} != comp_len {} (positions must be sequential)",
                        cache.comp_len
                    )));
                }
                let rows = cache.comp.shape()[0];
                if slot >= rows {
                    return Err(ModelError::ConfigError(format!(
                        "compressor pooled slot {slot} exceeds comp rows {rows}"
                    )));
                }
                let comp_data = cache.comp.as_f32_mut()?;
                comp_data[slot * m.head_dim..(slot + 1) * m.head_dim].copy_from_slice(&v);
                cache.comp_len += 1;
            }
            if ratio == 4 {
                let idxr = self.indexer.as_ref().ok_or_else(|| {
                    ModelError::ConfigError("CSA layer (ratio 4) carries no indexer weights".into())
                })?;
                // The indexer reuses `qr` — the post-norm Q-LoRA vector
                // the attention path already computed above.
                let qr = q_low_n.as_f32()?;
                if cache.idx_state.is_none() {
                    cache.idx_state =
                        Some(Dsv4CompressorState::new(ratio, idxr.compressor.wide())?);
                }
                let idx_st = cache.idx_state.as_mut().ok_or_else(|| {
                    ModelError::ConfigError("indexer state creation failed".into())
                })?;
                let sel = idxr.select(xs, qr, position, idx_st, &mut cache.idx_cache, backend)?;
                for s in sel {
                    let s = s as usize;
                    if s >= cache.comp_len {
                        return Err(ModelError::ConfigError(format!(
                            "indexer selected slot {s} beyond pooled comp_len {}",
                            cache.comp_len
                        )));
                    }
                    comp_slots.push(s);
                }
            } else {
                // HCA (ratio 128): uniform selection — every pooled slot
                // precedes the current token, exactly like the reference's
                // decode branch (`arange((pos + 1) // ratio) + win`).
                comp_slots.extend(0..cache.comp_len);
            }
        }
        Ok(comp_slots)
    }

    /// Sparse softmax with sink over `keys` (window + compressed).
    ///
    /// Score each key once (dot is deterministic, so reusing the value
    /// is bit-identical to recomputing it in the accumulation loop).
    /// Returns `o[h][d]`, heads-major.
    fn attend(&self, q_data: &[f32], keys: &[&[f32]]) -> ModelResult<Vec<f32>> {
        let m = self.mla;
        let flat_len = m.num_heads.checked_mul(m.head_dim).ok_or_else(|| {
            ModelError::ConfigError("num_heads * head_dim overflows usize".into())
        })?;
        let mut o = vec![0.0f32; flat_len];
        let mut slot_scores = vec![0.0f32; keys.len()];
        for h in 0..m.num_heads {
            let qh = &q_data[h * m.head_dim..(h + 1) * m.head_dim];
            // Max over valid keys for stability.
            let mut max = f32::NEG_INFINITY;
            for (sc, &kv_s) in slot_scores.iter_mut().zip(keys.iter()) {
                let score = dot(qh, kv_s) * self.softmax_scale;
                if score > max {
                    max = score;
                }
                *sc = score;
            }
            let mut denom = (self.sinks[h] - max).exp();
            let mut acc = vec![0.0f32; m.head_dim];
            for (sc, &kv_s) in slot_scores.iter().zip(keys.iter()) {
                let w = (sc - max).exp();
                denom += w;
                for (a, &v) in acc.iter_mut().zip(kv_s.iter()) {
                    *a += w * v;
                }
            }
            let inv = denom.recip();
            let oh = &mut o[h * m.head_dim..(h + 1) * m.head_dim];
            for (d, &a) in oh.iter_mut().zip(acc.iter()) {
                *d = a * inv;
            }
        }
        // A non-finite output (NaN from inf - inf weights, overflowed
        // exp) must fail loudly, never flow into the O projection as
        // silent garbage.
        if o.iter().any(|v| !v.is_finite()) {
            return Err(ModelError::ConfigError(
                "MlaV4Layer attention output non-finite".into(),
            ));
        }
        Ok(o)
    }

    /// Rotate the trailing `rope_dim` of every `head_dim`-wide row in a
    /// flat F32 tensor holding `rows` rows. Interleaved pairing (adjacent
    /// dims); `inverse` conjugates (de-rotation).
    fn rope_trailing(
        flat: &mut Tensor,
        rows: usize,
        head_dim: usize,
        rope_dim: usize,
        position: usize,
        inv_freq: &[f32],
        inverse: bool,
    ) -> ModelResult<()> {
        let data = flat.as_f32_mut()?;
        if data.len() != rows * head_dim {
            return Err(ModelError::ConfigError(format!(
                "rope_trailing: {} values != {rows} rows x {head_dim}",
                data.len()
            )));
        }
        if rope_dim > head_dim {
            return Err(ModelError::ConfigError(format!(
                "rope_trailing: rope_dim {rope_dim} exceeds head_dim {head_dim}"
            )));
        }
        let half = rope_dim / 2;
        let pos = position as f32;
        for r in 0..rows {
            let base = r * head_dim + (head_dim - rope_dim);
            rope_pair(data, base, half, pos, inv_freq, inverse);
        }
        Ok(())
    }
}

/// Plain dot product over equal-length slices.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Rotate `half` interleaved pairs at `dst[base..base + 2 * half]` by
/// `pos * inv_freq` (`inverse` conjugates for de-rotation). Single
/// rotation kernel shared by [`MlaV4Layer::rope_trailing`] (flat,
/// multi-row) and [`Dsv4Compressor::rope_in_place_vec`] (one vector).
fn rope_pair(dst: &mut [f32], base: usize, half: usize, pos: f32, inv_freq: &[f32], inverse: bool) {
    for i in 0..half {
        let theta = pos * inv_freq[i];
        let (sin_t, cos_t) = theta.sin_cos();
        let (sin_t, cos_t) = if inverse {
            (-sin_t, cos_t)
        } else {
            (sin_t, cos_t)
        };
        let x0 = dst[base + 2 * i];
        let x1 = dst[base + 2 * i + 1];
        dst[base + 2 * i] = x0 * cos_t - x1 * sin_t;
        dst[base + 2 * i + 1] = x0 * sin_t + x1 * cos_t;
    }
}

// =============================================================================
// Compressed KV (CSA/HCA): gated-pooling compressor + sparse indexer
// =============================================================================
//
// Reference: `Compressor` / `Indexer` in `inference/model.py`. Two
// deliberate divergences, both documented at the use sites:
// - QAT activation simulations (`act_quant` FP8, `fp4_act_quant`) are NOT
//   reproduced: upstream llama.cpp (the parity target) omits them too,
//   and skipping round-trip noise is quality-neutral-to-better for a
//   QAT-trained model. Revisit if parity gaps demand it.
// - The indexer's Hadamard `rotate_activation` is omitted alongside the
//   FP4 sim it feeds: rotation is orthogonal, so with the sim skipped the
//   scores are exact without it (up to fp rounding).

/// Gated-pooling KV compressor: pools `ratio` consecutive full-resolution
/// vectors into one compressed vector via learned per-position weights.
///
/// `coff` (channel overlap factor) is 2 when `ratio == 4` (overlapping
/// windows with smoother boundaries) and 1 otherwise; the projected width
/// is always `coff * head_dim`.
#[derive(Debug)]
pub struct Dsv4Compressor {
    /// Compression ratio (4 or 128).
    pub ratio: usize,
    /// Compressed vector dim (512 attention / 128 indexer).
    pub head_dim: usize,
    /// Rotary dim (64).
    pub rope_dim: usize,
    /// KV projection `[dim, coff * head_dim]` (`attn_compressor_kv`).
    pub wkv: Linear,
    /// Gate projection `[dim, coff * head_dim]` (`attn_compressor_gate`).
    pub wgate: Linear,
    /// Positional bias `[coff * head_dim, ratio]` GGUF order
    /// (`attn_compressor_ape`, torch `[ratio, coff * head_dim]`).
    pub ape: Tensor,
    /// Output norm over `head_dim` (`attn_compressor_norm`).
    pub norm: RMSNorm,
    /// Compress-path rope table (compress theta + YaRN).
    pub rope_inv_freq: Vec<f32>,
    /// Overlapping windows (`ratio == 4`).
    pub overlap: bool,
}

/// Decode state for one [`Dsv4Compressor`]: overlapping + current window
/// rows (`[coff * ratio, coff * head_dim]`, row-major).
///
/// Split out of the compressor itself so the weights can live on the
/// (immutable) layer while the state lives on the (mutable) per-sequence
/// cache — the same weights/state split `MlaLayer`/`MlaKvCache` uses, and
/// required by the `Model::forward(&self, ..)` signature.
#[derive(Debug, Clone)]
pub struct Dsv4CompressorState {
    /// Decode KV rows.
    pub kv_state: Vec<f32>,
    /// Decode score rows. Unwritten rows stay `-inf` (they must
    /// contribute nothing), matching the reference init.
    pub score_state: Vec<f32>,
}

impl Dsv4CompressorState {
    /// `ratio` is 4 (overlap, `coff` 2) or 128 (plain, `coff` 1);
    /// `wide = coff * head_dim` is the projected width.
    pub fn new(ratio: usize, wide: usize) -> ModelResult<Self> {
        if ratio != 4 && ratio != 128 {
            return Err(ModelError::ConfigError(format!(
                "compressor state ratio {ratio} (expected 4 or 128)"
            )));
        }
        if wide == 0 {
            return Err(ModelError::ConfigError(
                "compressor state needs a nonzero projected width".into(),
            ));
        }
        let coff: usize = if ratio == 4 { 2 } else { 1 };
        let state_len = coff
            .checked_mul(ratio)
            .and_then(|v| v.checked_mul(wide))
            .ok_or_else(|| {
                ModelError::ConfigError("compressor state length overflows usize".into())
            })?;
        Ok(Self {
            kv_state: vec![0.0; state_len],
            score_state: vec![f32::NEG_INFINITY; state_len],
        })
    }
}

impl Dsv4Compressor {
    /// Channel overlap factor: 2 for ratio 4, else 1.
    pub fn coff(&self) -> usize {
        if self.overlap { 2 } else { 1 }
    }

    /// Projected width (`coff * head_dim`).
    pub fn wide(&self) -> usize {
        self.coff() * self.head_dim
    }

    /// Build from loaded weights, validating geometry. `dim` is the input
    /// hidden size (4096 for both the attention and indexer compressors).
    /// Nine parameters because the constructor takes every loaded weight
    /// plus its geometry in one validated step; bundling them into a
    /// struct would just move the same nine fields one level down.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ratio: usize,
        head_dim: usize,
        rope_dim: usize,
        dim: usize,
        wkv: Linear,
        wgate: Linear,
        ape: Tensor,
        norm: RMSNorm,
        rope_inv_freq: Vec<f32>,
    ) -> ModelResult<Self> {
        if ratio != 4 && ratio != 128 {
            return Err(ModelError::ConfigError(format!(
                "compressor ratio {ratio} (expected 4 or 128)"
            )));
        }
        let overlap = ratio == 4;
        let coff: usize = if overlap { 2 } else { 1 };
        let wide = coff.checked_mul(head_dim).ok_or_else(|| {
            ModelError::ConfigError("compressor projected width overflows usize".into())
        })?;
        if wkv.weight.shape() != [dim, wide] {
            return Err(ModelError::ConfigError(format!(
                "compressor wkv shape {:?} != [{dim}, {wide}]",
                wkv.weight.shape()
            )));
        }
        if wgate.weight.shape() != [dim, wide] {
            return Err(ModelError::ConfigError(format!(
                "compressor wgate shape {:?} != [{dim}, {wide}]",
                wgate.weight.shape()
            )));
        }
        // ape is GGUF [wide, ratio] (torch [ratio, wide]).
        if ape.shape() != [wide, ratio] {
            return Err(ModelError::ConfigError(format!(
                "compressor ape shape {:?} != [{wide}, {ratio}]",
                ape.shape()
            )));
        }
        if norm.weight.shape() != [head_dim] {
            return Err(ModelError::ConfigError(format!(
                "compressor norm len {} != head_dim {head_dim}",
                norm.weight.shape()[0]
            )));
        }
        if rope_inv_freq.len() * 2 != rope_dim {
            return Err(ModelError::ConfigError(format!(
                "compressor rope table {} entries != rope_dim {rope_dim} / 2",
                rope_inv_freq.len()
            )));
        }
        Ok(Self {
            ratio,
            head_dim,
            rope_dim,
            wkv,
            wgate,
            ape,
            norm,
            rope_inv_freq,
            overlap,
        })
    }

    /// Project one token: `(kv_row, score_row)` with the positional bias
    /// for window slot `j` already added to the scores. Every score row in
    /// this module carries its `ape[j]` from birth, exactly like the
    /// reference (which adds `ape` at pooling/state-write time for the
    /// row's own window position `j = global_idx % ratio`).
    fn project(
        &self,
        x: &[f32],
        j: usize,
        backend: &dyn Backend,
    ) -> ModelResult<(Vec<f32>, Vec<f32>)> {
        let wide = self.wide();
        let x_t = Tensor::from_f32(x, vec![x.len()])?;
        let mut kv = Tensor::zeros(vec![wide], DType::F32);
        let mut sc = Tensor::zeros(vec![wide], DType::F32);
        self.wkv
            .forward(&x_t, &mut kv, backend)
            .map_err(ModelError::Backend)?;
        self.wgate
            .forward(&x_t, &mut sc, backend)
            .map_err(ModelError::Backend)?;
        let ape = self.ape.as_f32()?;
        let sc_data = sc.as_f32_mut()?;
        for (s, &a) in sc_data.iter_mut().zip(ape[j * wide..(j + 1) * wide].iter()) {
            *s += a;
        }
        Ok((kv.as_f32()?.to_vec(), sc_data.to_vec()))
    }

    /// Pool one window from `d`-dim `(kv, score)` rows: per-column
    /// softmax over rows, weighted sum, RMS norm. Unroped — the caller
    /// ropes at the slot position.
    fn pool_one(
        &self,
        k_rows: &[Vec<f32>],
        s_rows: &[Vec<f32>],
        backend: &dyn Backend,
    ) -> ModelResult<Vec<f32>> {
        let d = self.head_dim;
        let n = k_rows.len();
        debug_assert_eq!(n, s_rows.len());
        let mut pooled = vec![0.0f32; d];
        for c in 0..d {
            let mut max = f32::NEG_INFINITY;
            for s_row in s_rows {
                if s_row[c] > max {
                    max = s_row[c];
                }
            }
            let mut denom = 0.0f32;
            for s_row in s_rows {
                denom += (s_row[c] - max).exp();
            }
            for (k_row, s_row) in k_rows.iter().zip(s_rows.iter()) {
                pooled[c] += ((s_row[c] - max).exp() / denom) * k_row[c];
            }
        }
        let p_t = Tensor::from_f32(&pooled, vec![d])?;
        let mut n_t = Tensor::zeros(vec![d], DType::F32);
        self.norm
            .forward(&p_t, &mut n_t, backend)
            .map_err(ModelError::Backend)?;
        Ok(n_t.as_f32()?.to_vec())
    }

    /// Pool complete windows from wide `(kv, score)` row-pairs.
    ///
    /// Overlap groups interleave halves: group `g` pools the previous
    /// group's first halves with its own second halves (zeros / -inf for
    /// `g == 0`, matching `overlap_transform(..., 0 / -inf)`).
    ///
    /// NOTE: test-only via `prefill` (same un-gating as above).
    #[cfg(test)]
    fn pool_groups(
        &self,
        kvs: &[Vec<f32>],
        scs: &[Vec<f32>],
        backend: &dyn Backend,
    ) -> ModelResult<Vec<Vec<f32>>> {
        let d = self.head_dim;
        let ratio = self.ratio;
        assert_eq!(kvs.len() % ratio, 0);
        assert_eq!(kvs.len(), scs.len());
        let mut out = Vec::with_capacity(kvs.len() / ratio);
        for g in 0..kvs.len() / ratio {
            let mut rows_k = Vec::with_capacity(if self.overlap { 2 * ratio } else { ratio });
            let mut rows_s = Vec::with_capacity(if self.overlap { 2 * ratio } else { ratio });
            if self.overlap {
                for j in 0..ratio {
                    if g == 0 {
                        rows_k.push(vec![0.0; d]);
                        rows_s.push(vec![f32::NEG_INFINITY; d]);
                    } else {
                        rows_k.push(kvs[(g - 1) * ratio + j][..d].to_vec());
                        rows_s.push(scs[(g - 1) * ratio + j][..d].to_vec());
                    }
                }
                for j in 0..ratio {
                    rows_k.push(kvs[g * ratio + j][d..].to_vec());
                    rows_s.push(scs[g * ratio + j][d..].to_vec());
                }
            } else {
                for j in 0..ratio {
                    rows_k.push(kvs[g * ratio + j].clone());
                    rows_s.push(scs[g * ratio + j].clone());
                }
            }
            out.push(self.pool_one(&rows_k, &rows_s, backend)?);
        }
        Ok(out)
    }

    /// Rope a pooled vector in place at compressed-slot position `pos`
    /// (window-start token position) with the compress table.
    fn rope_slot(&self, v: &mut [f32], pos: usize) -> ModelResult<()> {
        let d = self.head_dim;
        if v.len() != d {
            return Err(ModelError::ConfigError(format!(
                "compressor rope: len {} != head_dim {d}",
                v.len()
            )));
        }
        Self::rope_in_place_vec(v, d, self.rope_dim, pos, &self.rope_inv_freq)
    }

    /// Rotate trailing `rope_dim` of a `[head_dim]` vector in place
    /// (interleaved pairs).
    fn rope_in_place_vec(
        v: &mut [f32],
        head_dim: usize,
        rope_dim: usize,
        position: usize,
        inv_freq: &[f32],
    ) -> ModelResult<()> {
        if rope_dim > head_dim {
            return Err(ModelError::ConfigError(format!(
                "compressor rope: rope_dim {rope_dim} exceeds head_dim {head_dim}"
            )));
        }
        let half = rope_dim / 2;
        let pos = position as f32;
        let base = head_dim - rope_dim;
        rope_pair(v, base, half, pos, inv_freq, false);
        Ok(())
    }

    /// Prefill `xs` (row-major `[dim]` tokens): pool every complete
    /// window, seed the decode `state` from the remainder (and the overlap
    /// head when present), and return `(global_slot, vector)` pairs.
    ///
    /// Mirrors the reference `start_pos == 0` branch: complete windows
    /// pool straight from the prompt; only the tail lives in state.
    ///
    /// NOTE: test-only for now — no production caller exists (verified
    /// by grep: only the unit tests below call it). The batch prefill
    /// driver will un-gate this when it lands.
    #[cfg(test)]
    pub fn prefill(
        &self,
        xs: &[Vec<f32>],
        state: &mut Dsv4CompressorState,
        backend: &dyn Backend,
    ) -> ModelResult<Vec<(usize, Vec<f32>)>> {
        let ratio = self.ratio;
        let wide = self.wide();
        let n = xs.len();
        let mut kvs = Vec::with_capacity(n);
        let mut scs = Vec::with_capacity(n);
        for (i, x) in xs.iter().enumerate() {
            let (k, s) = self.project(x, i % ratio, backend)?;
            kvs.push(k);
            scs.push(s);
        }
        let cutoff = n - n % ratio;
        // Seed the overlap head from real tokens (reference seeds
        // `kv_state[:, :ratio]` from the last complete window's tail).
        if self.overlap && cutoff >= ratio {
            for j in 0..ratio {
                for i in 0..wide {
                    state.kv_state[j * wide + i] = kvs[cutoff - ratio + j][i];
                    state.score_state[j * wide + i] = scs[cutoff - ratio + j][i];
                }
            }
        }
        // Remainder lives in state for the decode loop.
        let offset = if self.overlap { ratio } else { 0 };
        for j in 0..n - cutoff {
            for i in 0..wide {
                state.kv_state[(offset + j) * wide + i] = kvs[cutoff + j][i];
                state.score_state[(offset + j) * wide + i] = scs[cutoff + j][i];
            }
        }
        // Pool complete windows; slot g ropes at window-start g * ratio.
        let mut out = Vec::new();
        if cutoff > 0 {
            let pooled = self.pool_groups(&kvs[..cutoff], &scs[..cutoff], backend)?;
            for (g, mut v) in pooled.into_iter().enumerate() {
                self.rope_slot(&mut v, g * ratio)?;
                out.push((g, v));
            }
        }
        Ok(out)
    }

    /// Single decode step for token `x` at absolute `start_pos`.
    /// Returns `(global_slot, vector)` when a window completes, else
    /// `None`. Mirrors the reference `start_pos > 0` branch (steady
    /// state: the prefill seeded overlap/remainder).
    pub fn step(
        &self,
        x: &[f32],
        start_pos: usize,
        state: &mut Dsv4CompressorState,
        backend: &dyn Backend,
    ) -> ModelResult<Option<(usize, Vec<f32>)>> {
        let ratio = self.ratio;
        let wide = self.wide();
        let (kv, sc) = self.project(x, start_pos % ratio, backend)?;
        if self.overlap {
            let slot = ratio + start_pos % ratio;
            for i in 0..wide {
                state.kv_state[slot * wide + i] = kv[i];
                state.score_state[slot * wide + i] = sc[i];
            }
            if !(start_pos + 1).is_multiple_of(ratio) {
                return Ok(None);
            }
            // Pool overlap head (first halves) + current window (second
            // halves), then carry the current window forward as the next
            // overlap head.
            let d = self.head_dim;
            let mut rows_k = Vec::with_capacity(2 * ratio);
            let mut rows_s = Vec::with_capacity(2 * ratio);
            for j in 0..ratio {
                rows_k.push(self.state_row(&state.kv_state, j, 0, d));
                rows_s.push(self.state_row(&state.score_state, j, 0, d));
            }
            for j in 0..ratio {
                rows_k.push(self.state_row(&state.kv_state, ratio + j, d, d));
                rows_s.push(self.state_row(&state.score_state, ratio + j, d, d));
            }
            let mut v = self.pool_one(&rows_k, &rows_s, backend)?;
            self.rope_slot(&mut v, start_pos + 1 - ratio)?;
            for j in 0..ratio {
                let (src, dst) = ((ratio + j) * wide, j * wide);
                state.kv_state.copy_within(src..src + wide, dst);
                state.score_state.copy_within(src..src + wide, dst);
            }
            Ok(Some((start_pos / ratio, v)))
        } else {
            let slot = start_pos % ratio;
            for i in 0..wide {
                state.kv_state[slot * wide + i] = kv[i];
                state.score_state[slot * wide + i] = sc[i];
            }
            if !(start_pos + 1).is_multiple_of(ratio) {
                return Ok(None);
            }
            let rows_k = self.state_rows(&state.kv_state, 0, ratio);
            let rows_s = self.state_rows(&state.score_state, 0, ratio);
            let mut v = self.pool_one(&rows_k, &rows_s, backend)?;
            self.rope_slot(&mut v, start_pos + 1 - ratio)?;
            Ok(Some((start_pos / ratio, v)))
        }
    }

    /// One state row's `[off, off + len)` slice as a plain vector.
    /// Used to pick halves out of wide rows on the overlap path.
    fn state_row(&self, state: &[f32], row: usize, off: usize, len: usize) -> Vec<f32> {
        let wide = self.wide();
        state[row * wide + off..row * wide + off + len].to_vec()
    }

    /// Whole state rows `[first, first + count)` (plain path: rows are
    /// already `[head_dim]`).
    fn state_rows(&self, state: &[f32], first: usize, count: usize) -> Vec<Vec<f32>> {
        let d = self.head_dim;
        (0..count)
            .map(|j| self.state_row(state, first + j, 0, d))
            .collect()
    }
}

/// Sparse indexer for CSA (ratio-4) layers: scores every pooled
/// compressed position with a learned per-head query and returns the
/// top-k slots for attention.
///
/// Reference: `Indexer` in `inference/model.py`. Two deliberate
/// divergences (same rationale as the compressor header): the Hadamard
/// `rotate_activation` and the FP4/FP8 activation simulations are
/// omitted — with the simulations skipped the rotation is orthogonal
/// noise, and upstream llama.cpp omits them too.
#[derive(Debug)]
pub struct Dsv4Indexer {
    /// Indexer heads (64).
    pub n_heads: usize,
    /// Query LoRA rank the rope query projects from (1024, shared with
    /// the attention Q path: the indexer reuses `qr`, the post-norm Q
    /// LoRA vector).
    pub q_lora_rank: usize,
    /// Top-k compressed positions (512).
    pub top_k: usize,
    /// Query projection `[q_lora_rank, n_heads * head_dim]`
    /// (`indexer.attn_q_b`).
    pub wq_b: Linear,
    /// Per-head score weights `[hidden, n_heads]` (`indexer.proj`).
    pub weights_proj: Linear,
    /// The indexer's own gated-pooling compressor
    /// (`indexer_compressor_*`, 128-dim, ratio 4, rotated in the
    /// reference — rotation skipped, see above).
    pub compressor: Dsv4Compressor,
    /// Compress-path rope table (same compress theta + YaRN the main
    /// path uses on this layer).
    pub rope_inv_freq: Vec<f32>,
}

impl Dsv4Indexer {
    /// Attention scale for the indexer queries: `head_dim^-0.5`, exactly
    /// like the reference (`self.softmax_scale = self.head_dim ** -0.5`).
    pub fn softmax_scale(&self) -> f32 {
        (self.compressor.head_dim as f32).powf(-0.5)
    }

    /// Build from loaded weights, validating geometry. `dim` is the model
    /// hidden size (4096).
    // Rationale for the allow: single call-site constructor bundle; cap:
    // no 9th param without folding into a params struct.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_heads: usize,
        q_lora_rank: usize,
        top_k: usize,
        dim: usize,
        wq_b: Linear,
        weights_proj: Linear,
        compressor: Dsv4Compressor,
        rope_inv_freq: Vec<f32>,
    ) -> ModelResult<Self> {
        if n_heads == 0 || top_k == 0 {
            return Err(ModelError::ConfigError(format!(
                "indexer needs nonzero n_heads and top_k, got {n_heads} and {top_k}"
            )));
        }
        let head_dim = compressor.head_dim;
        if head_dim == 0 || q_lora_rank == 0 {
            return Err(ModelError::ConfigError(format!(
                "indexer needs nonzero head_dim and q_lora_rank, got {head_dim} and {q_lora_rank}"
            )));
        }
        if wq_b.weight.shape() != [q_lora_rank, n_heads * head_dim] {
            return Err(ModelError::ConfigError(format!(
                "indexer wq_b shape {:?} != [{q_lora_rank}, {}]",
                wq_b.weight.shape(),
                n_heads * head_dim
            )));
        }
        if weights_proj.weight.shape() != [dim, n_heads] {
            return Err(ModelError::ConfigError(format!(
                "indexer proj shape {:?} != [{dim}, {n_heads}]",
                weights_proj.weight.shape()
            )));
        }
        if rope_inv_freq.len() * 2 != compressor.rope_dim {
            return Err(ModelError::ConfigError(format!(
                "indexer rope table {} entries != rope_dim {} / 2",
                rope_inv_freq.len(),
                compressor.rope_dim
            )));
        }
        Ok(Self {
            n_heads,
            q_lora_rank,
            top_k,
            wq_b,
            weights_proj,
            compressor,
            rope_inv_freq,
        })
    }

    /// Score the pooled compressed positions for token `x` at absolute
    /// `start_pos` and return the top-k compressed-slot ids (raw slots;
    /// the caller maps them into the attention key space).
    ///
    /// `qr` is the post-norm Q-LoRA vector (`q_lora_rank` elements) the
    /// attention path already computed for this token. `idx_cache` is the
    /// indexer's `[slots, head_dim]` pooled region (written here on pool
    /// boundaries); `idx_state` its compressor decode state.
    ///
    /// Mirrors the reference decode branch: the indexer compressor steps
    /// the token, the query ropes at `start_pos`, scores are
    /// `relu(q . kv) * weights` summed over heads, and the top
    /// `min(top_k, pooled)` slots win. (`start_pos == 0` prefill masking
    /// has no decode equivalent: every pooled slot precedes the current
    /// token by construction.)
    pub fn select(
        &self,
        x: &[f32],
        qr: &[f32],
        start_pos: usize,
        idx_state: &mut Dsv4CompressorState,
        idx_cache: &mut Tensor,
        backend: &dyn Backend,
    ) -> ModelResult<Vec<u32>> {
        let ratio = self.compressor.ratio;
        let hd = self.compressor.head_dim;
        let n_heads = self.n_heads;
        if qr.len() != self.q_lora_rank {
            return Err(ModelError::ConfigError(format!(
                "indexer qr len {} != q_lora_rank {}",
                qr.len(),
                self.q_lora_rank
            )));
        }
        // Query: wq_b(qr), roped per head at start_pos.
        let qr_t = Tensor::from_f32(qr, vec![self.q_lora_rank])?;
        let mut q_t = Tensor::zeros(vec![n_heads * hd], DType::F32);
        self.wq_b
            .forward(&qr_t, &mut q_t, backend)
            .map_err(ModelError::Backend)?;
        {
            let q = q_t.as_f32_mut()?;
            for h in 0..n_heads {
                let base = h * hd;
                Dsv4Compressor::rope_in_place_vec(
                    &mut q[base..base + hd],
                    hd,
                    self.compressor.rope_dim,
                    start_pos,
                    &self.rope_inv_freq,
                )?;
            }
        }
        // Step the indexer's own compressor; file pooled vectors into
        // the indexer cache in slot order.
        if let Some((slot, v)) = self.compressor.step(x, start_pos, idx_state, backend)? {
            let rows = idx_cache.shape()[0];
            if slot >= rows {
                return Err(ModelError::ConfigError(format!(
                    "indexer pooled slot {slot} exceeds cache rows {rows}"
                )));
            }
            let kv = idx_cache.as_f32_mut()?;
            kv[slot * hd..(slot + 1) * hd].copy_from_slice(&v);
        }
        let pooled = (start_pos + 1) / ratio;
        if pooled == 0 {
            return Ok(Vec::new());
        }
        // Per-head weights from the token: proj(x) scaled by
        // `head_dim^-0.5 * n_heads^-0.5`, exactly like the reference.
        let x_t = Tensor::from_f32(x, vec![x.len()])?;
        let mut w_t = Tensor::zeros(vec![n_heads], DType::F32);
        self.weights_proj
            .forward(&x_t, &mut w_t, backend)
            .map_err(ModelError::Backend)?;
        let w_scale = self.softmax_scale() * (n_heads as f32).powf(-0.5);
        let w_data = w_t.as_f32()?;
        let q_data = q_t.as_f32()?;
        let kv_data = idx_cache.as_f32()?;
        let mut scores = vec![0.0f32; pooled];
        for h in 0..n_heads {
            let qh = &q_data[h * hd..(h + 1) * hd];
            let wh = w_data[h] * w_scale;
            if wh == 0.0 {
                continue;
            }
            for s in 0..pooled {
                let kv_s = &kv_data[s * hd..(s + 1) * hd];
                let d: f32 = qh.iter().zip(kv_s.iter()).map(|(&a, &b)| a * b).sum();
                if d > 0.0 {
                    scores[s] += d * wh;
                }
            }
        }
        // A non-finite score would silently corrupt the top-k order
        // below (`partial_cmp` returns `None`, `unwrap_or(Equal)` keeps
        // a wrong slot). Fail loudly instead; the `wh == 0` skip and
        // the `d > 0` relu above are documented perf fast paths, not
        // error paths, and stay as-is.
        if scores.iter().any(|s| !s.is_finite()) {
            return Err(ModelError::ConfigError(format!(
                "indexer scores non-finite at position {start_pos} (pooled {pooled})"
            )));
        }
        // Top min(top_k, pooled) slots, largest first (order among the
        // selected slots is irrelevant downstream — attention sums).
        let k = self.top_k.min(pooled);
        let mut ids: Vec<u32> = (0..pooled as u32).collect();
        ids.sort_by(|&a, &b| {
            scores[b as usize]
                .partial_cmp(&scores[a as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        ids.truncate(k);
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    // Machine-generated reference vectors (`%.7f`): the trailing zeros
    // trip `excessive_precision`, which is noise here — the values are
    // compared with tolerance, never for exact decimal identity.
    // Machine-generated reference vectors (`%.7f`): the trailing zeros
    // trip `excessive_precision`, which is noise here — the values are
    // compared with tolerance, never for exact decimal identity.
    #![allow(clippy::excessive_precision)]
    use super::*;
    use crate::backend::cpu::CpuBackend;

    /// Plain-RoPE test params (YaRN disabled via factor 1).
    fn test_rope(freq_base: f32) -> MlaV4RopeParams {
        MlaV4RopeParams {
            freq_base,
            factor: 1.0,
            orig_ctx: 0.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }

    const W_QA: &[f32] = &[
        -1.1552059, -0.1866254, -0.5304083, 0.4997547, -0.4420125, -0.6377735, -0.3116123,
        -0.4332208, -0.6478136, 0.7618158, 0.1618303, 1.0088630, 0.5678712, -0.6134407, 0.0356942,
        0.1690087, 0.0767594, -0.3166373, -0.6304623, -0.3634755, -0.0099824, 0.1051499, 0.0885947,
        -0.4152550, 0.5055946, -0.1213397, -0.3865056, -0.7975907, -0.3435018, 0.7440372,
        -0.2242079, -0.4455015,
    ];
    const W_QA_N: &[f32] = &[1.2000000, 1.2000000, 1.2000000, 1.2000000];
    const W_QB: &[f32] = &[
        -0.0458709, 0.2781614, -0.0047231, -0.6088439, -0.6327327, -0.5597676, 0.5832429,
        0.4631162, 0.3269622, 0.0741077, -0.5730546, 0.9363882, -0.1549575, 0.1200901, -0.6743805,
        0.1221995, -1.5726481, -0.0568656, 0.8481012, -0.3326017, -0.2936113, 1.4160521, 0.4519987,
        0.4739183, -0.6904683, -1.0273755, 0.0237883, -0.1927844, -0.1375175, 0.4432948, 0.7428708,
        -0.0039278,
    ];
    const W_KV: &[f32] = &[
        -0.5643993, -0.0468843, 0.4991718, -0.0413108, 0.0912660, 0.4754519, -0.8815809, 0.5053658,
        0.3747442, -0.2802776, 0.0371234, 0.9968229, 0.2249327, 0.7765727, 0.0269930, 0.7372208,
        -0.3506152, 0.1631279, -0.4369320, 0.1970635, 0.4457585, 0.5865778, -0.1974517, 0.2232113,
        -0.0863268, 0.4875602, 0.2082271, -0.2493257, -0.2377349, 0.1431720, -0.6590936, 0.4443572,
    ];
    const W_KV_N: &[f32] = &[0.8000000, 0.8000000, 0.8000000, 0.8000000];
    const W_OA: &[f32] = &[
        -0.2959412, 0.3097546, -0.7436475, 0.6813412, 0.2094096, 0.1717074, -0.1742999, -0.6045350,
        0.1035501, -0.0586370, -0.0087184, -0.1215857, -0.2197112, 1.3572330, -0.7315868,
        0.2178663,
    ];
    const W_OB: &[f32] = &[
        -0.2656166, -0.0670422, 0.6821362, 0.1163853, 0.5532229, 0.4263677, -0.3150860, -0.3009936,
        0.5574595, -0.2779949, 0.2665844, -0.0939374, 0.1996843, -0.3380437, 0.8310844, -0.3018420,
        0.0267096, 0.0067138, -0.7703089, -0.2409544, 0.3811605, 0.1083961, -0.2394560, -0.1289380,
        0.1315712, -0.2026644, -0.0363562, -0.0699281, 0.3929977, -1.0284286, -0.3355550,
        -0.2004841,
    ];
    const SINKS: &[f32] = &[0.3000000, -0.2000000];
    const IN_0: &[f32] = &[
        0.7753020, 0.4604571, -0.0296249, 0.3206277, 0.1013599, -0.9936345, 1.4307399, 0.6746654,
    ];
    const OUT_0: &[f32] = &[
        -0.0810247, 0.0750376, -0.0672265, -0.0082903, -0.0115340, 0.4798594, 0.0400144, 0.0185474,
    ];
    const IN_1: &[f32] = &[
        0.2294680, -1.0109449, -0.9684655, -0.5590708, -0.6493128, 0.5424645, 0.8658341, -0.5388983,
    ];
    const OUT_1: &[f32] = &[
        -0.6011648, 0.3524412, -0.3971439, 0.0223429, -0.0438070, 1.2936396, -0.6091112, 0.2055637,
    ];
    const IN_2: &[f32] = &[
        -0.6942567, 1.1887722, 0.0810910, -0.6458375, 0.7190722, -0.7847175, 0.5115263, -0.0307652,
    ];
    const OUT_2: &[f32] = &[
        -0.3723612, 0.1980350, -0.4883128, -0.0505930, 0.0920283, 0.5253853, -0.5923711, 0.1037592,
    ];
    const IN_3: &[f32] = &[
        0.8143938, 0.1063708, 0.4963920, 0.2850550, -1.3568109, -0.8959536, -0.9437647, 0.0421604,
    ];
    const OUT_3: &[f32] = &[
        0.1663046, 0.0076446, -0.1867957, -0.0887723, -0.0323232, 0.4224488, 0.4250733, -0.0351545,
    ];
    const IN_4: &[f32] = &[
        -0.2081446, 1.0823318, -0.3015716, -0.3677728, -0.3336828, 1.1864952, 0.2432161, 0.4062471,
    ];
    const OUT_4: &[f32] = &[
        0.4938417, -0.2515274, 0.4612528, 0.0047187, -0.0172408, -0.5481436, 0.7614687, -0.1788283,
    ];
    const IN_5: &[f32] = &[
        -0.0902270, 0.7044038, 0.3736480, -0.0568497, -0.3465616, 1.3529334, -1.1082498, -0.4127842,
    ];
    const OUT_5: &[f32] = &[
        -0.1585731, 0.0346015, 0.5593951, 0.2095446, -0.2744701, -0.1413432, -0.0948262, 0.1405640,
    ];

    fn tiny_layer() -> (MlaV4Layer, MlaV4Cache) {
        let m = MlaV4Config {
            num_heads: 2,
            q_lora_rank: 4,
            qk_nope_head_dim: 2,
            qk_rope_head_dim: 2,
            head_dim: 4,
            o_groups: 2,
            o_lora_rank: 2,
            window_size: 4,
            norm_eps: 1e-6,
            compress_ratio: 0,
            indexer: None,
            dense_rope: test_rope(10000.0),
            compress_rope: test_rope(160000.0),
        };
        // Pack row-major reference matrices into GGUF column-major
        // (vec_mat reads W[i,j] at i + j*rows). 1D norm weights pass
        // through untouched.
        let t = |v: &[f32], shape: Vec<usize>| {
            if shape.len() == 1 {
                return Tensor::from_f32(v, shape).unwrap();
            }
            let (r, c) = (shape[0], shape[1]);
            let mut col_major = vec![0.0f32; v.len()];
            for i in 0..r {
                for j in 0..c {
                    col_major[j * r + i] = v[i * c + j];
                }
            }
            Tensor::from_f32(&col_major, shape).unwrap()
        };
        let layer = MlaV4Layer::new(
            m,
            Linear::new(t(W_QA, vec![8, 4]), None).unwrap(),
            RMSNorm::new(t(W_QA_N, vec![4]), 1e-6).unwrap(),
            Linear::new(t(W_QB, vec![4, 8]), None).unwrap(),
            Linear::new(t(W_KV, vec![8, 4]), None).unwrap(),
            RMSNorm::new(t(W_KV_N, vec![4]), 1e-6).unwrap(),
            t(W_OA, vec![4, 4]),
            Linear::new(t(W_OB, vec![4, 8]), None).unwrap(),
            SINKS.to_vec(),
            None,
            None,
        )
        .unwrap();
        (layer, MlaV4Cache::new(4, 4, 0, 0).unwrap())
    }

    /// Six decode steps against the pure-torch reference
    /// (`/tmp/v4_dense_ref.py`): exercises the ring wrap at `win = 4`
    /// (steps 4-5 reuse slots), sinks, inverse RoPE and grouped O.
    /// Reference runs float64; tolerance absorbs f32 rounding.
    #[test]
    fn dense_decode_matches_reference() {
        let (layer, mut cache) = tiny_layer();
        let backend = CpuBackend::new();
        let ins = [IN_0, IN_1, IN_2, IN_3, IN_4, IN_5];
        let wants = [OUT_0, OUT_1, OUT_2, OUT_3, OUT_4, OUT_5];
        for (pos, (inp, want)) in ins.iter().zip(wants.iter()).enumerate() {
            let x = Tensor::from_f32(inp, vec![8]).unwrap();
            let mut out = Tensor::zeros(vec![8], DType::F32);
            layer
                .forward_decode(&x, &mut out, &mut cache, pos, &backend)
                .unwrap();
            let got = out.as_f32().unwrap();
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                // 5e-4 over values of magnitude ~1: f32-vs-f64 rounding
                // accounts for ~1e-6 per op chain; anything structurally
                // wrong (missing norm, wrong scale, dropped sink) misses
                // by 1e-2 or more, as the pos-1 debugging history showed.
                assert!((g - w).abs() < 5e-4, "pos {pos} dim {i}: got {g}, want {w}");
            }
        }
    }

    /// `rope_trailing` agrees with the V2-validated `apply_yarn_rope`
    /// (interleaved) on the same input, in both directions.
    #[test]
    fn rope_trailing_matches_apply_yarn_rope() {
        use crate::model::rope_yarn::{RopePairing, apply_yarn_rope};

        let inv_freq: Vec<f32> = (0..32)
            .map(|i| 10000f32.powf(-(2 * i) as f32 / 64.0))
            .collect();
        let data: Vec<f32> = (0..2 * 64).map(|i| (i as f32) * 0.01 - 0.5).collect();
        let mut mine = Tensor::from_f32(&data, vec![2 * 64]).unwrap();
        MlaV4Layer::rope_trailing(&mut mine, 2, 64, 64, 7, &inv_freq, false).unwrap();
        let mut theirs = Tensor::from_f32(&data, vec![2, 1, 64]).unwrap();
        apply_yarn_rope(&mut theirs, 7, &inv_freq, 1.0, RopePairing::Interleaved).unwrap();
        for (a, b) in mine
            .as_f32()
            .unwrap()
            .iter()
            .zip(theirs.as_f32().unwrap().iter())
        {
            assert!((a - b).abs() < 1e-5, "got {a}, want {b}");
        }
        // Inverse is the exact inverse: rot(inv(rot(x))) == x.
        let mut t = Tensor::from_f32(&data, vec![2 * 64]).unwrap();
        MlaV4Layer::rope_trailing(&mut t, 2, 64, 64, 7, &inv_freq, false).unwrap();
        MlaV4Layer::rope_trailing(&mut t, 2, 64, 64, 7, &inv_freq, true).unwrap();
        for (a, b) in t.as_f32().unwrap().iter().zip(data.iter()) {
            assert!((a - b).abs() < 1e-5, "got {a}, want {b}");
        }
        // Wrong-dims control: rotating 64 dims but de-rotating only 32
        // must NOT round-trip (this is the exact class of the
        // reference-script bug caught during development — a helper that
        // ignored its dim argument would pass the round-trip above).
        let mut u = Tensor::from_f32(&data, vec![2 * 64]).unwrap();
        MlaV4Layer::rope_trailing(&mut u, 2, 64, 64, 7, &inv_freq, false).unwrap();
        MlaV4Layer::rope_trailing(&mut u, 2, 64, 32, 7, &inv_freq[..16], true).unwrap();
        let changed: bool = u
            .as_f32()
            .unwrap()
            .iter()
            .zip(data.iter())
            .any(|(a, b)| (a - b).abs() > 1e-5);
        assert!(
            changed,
            "de-rotating fewer dims than were rotated must not round-trip"
        );
    }

    /// Quantized grouped-O agrees with F32: the column-block views and
    /// `vec_mat_q` path must compute the same grouped projection as the
    /// F32 reference. Weights are small integers, exactly representable
    /// in Q8_0 (`d = 1.0`), so any slicing/stride bug shows up far above
    /// tolerance (production V4 ships Q8_0 `attn_output_a`).
    #[test]
    fn grouped_o_quantized_agrees_with_f32() {
        let m = MlaV4Config {
            num_heads: 2,
            q_lora_rank: 4,
            qk_nope_head_dim: 30,
            qk_rope_head_dim: 2,
            head_dim: 32,
            o_groups: 2,
            o_lora_rank: 2,
            window_size: 2,
            norm_eps: 1e-6,
            compress_ratio: 0,
            indexer: None,
            dense_rope: test_rope(10000.0),
            compress_rope: test_rope(160000.0),
        };
        let t = |v: &[f32], shape: Vec<usize>| Tensor::from_f32(v, shape).unwrap();
        // Small-integer matrix, exactly representable in Q8_0.
        let oa_vals: Vec<f32> = (0..32 * 4).map(|i| ((i * 7) % 61) as f32 - 30.0).collect();
        let mut q8_bytes = Vec::new();
        for j in 0..4 {
            q8_bytes.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
            for i in 0..32 {
                q8_bytes.push(oa_vals[i * 4 + j] as i8 as u8);
            }
        }
        // One 34-byte block per column: d + 32 int8s.
        assert_eq!(q8_bytes.len(), 4 * (2 + 32));
        let build = |output_a: Tensor| {
            MlaV4Layer::new(
                m,
                Linear::new(t(&[0.1; 8 * 4], vec![8, 4]), None).unwrap(),
                RMSNorm::new(t(&[1.0; 4], vec![4]), 1e-6).unwrap(),
                Linear::new(t(&[0.1; 4 * 64], vec![4, 64]), None).unwrap(),
                Linear::new(t(&[0.1; 8 * 32], vec![8, 32]), None).unwrap(),
                RMSNorm::new(t(&[1.0; 32], vec![32]), 1e-6).unwrap(),
                output_a,
                Linear::new(t(&[0.1; 4 * 8], vec![4, 8]), None).unwrap(),
                vec![0.0, 0.0],
                None,
                None,
            )
            .unwrap()
        };
        // F32 reference: pack row-major integers column-major like tiny_layer.
        let mut col_major = vec![0.0f32; 32 * 4];
        for i in 0..32 {
            for j in 0..4 {
                col_major[j * 32 + i] = oa_vals[i * 4 + j];
            }
        }
        let ref_layer = build(t(&col_major, vec![32, 4]));
        let q_layer = build(Tensor::new(q8_bytes, vec![32, 4], DType::Q8_0).unwrap());

        let backend = CpuBackend::new();
        let x = t(
            &[
                0.5,
                -0.25,
                0.125,
                -0.0625,
                0.03125,
                -0.015625,
                0.0078125,
                -0.00390625,
            ],
            vec![8],
        );
        let mut ref_cache = MlaV4Cache::new(2, 32, 0, 0).unwrap();
        let mut q_cache = MlaV4Cache::new(2, 32, 0, 0).unwrap();
        for pos in 0..2 {
            let mut r_out = Tensor::zeros(vec![8], DType::F32);
            let mut q_out = Tensor::zeros(vec![8], DType::F32);
            ref_layer
                .forward_decode(&x, &mut r_out, &mut ref_cache, pos, &backend)
                .unwrap();
            q_layer
                .forward_decode(&x, &mut q_out, &mut q_cache, pos, &backend)
                .unwrap();
            for (i, (r, q)) in r_out
                .as_f32()
                .unwrap()
                .iter()
                .zip(q_out.as_f32().unwrap().iter())
                .enumerate()
            {
                assert!((r - q).abs() < 1e-4, "pos {pos} dim {i}: f32 {r} vs q8 {q}");
            }
        }
    }

    const C_WKV: &[f32] = &[
        0.0397605, 0.0281949, 1.1019232, 0.8206142, 0.6728152, 1.1158483, 0.3607374, 0.4426977,
        -0.4840689, -0.4790085, 0.4606643, 0.3104133, 1.1785484, 0.2688834, 0.3482183, -0.6295288,
        0.0772632, -0.1746249, 0.2748102, 1.0159650, 0.8744730, 1.1593289, -0.8650884, 0.4366562,
        -0.0600094, -1.4575511, -0.0912790, -1.6145503, 1.0452630, -0.3143766, -0.1703274,
        0.2715453, -0.7614869, 0.7707861, -0.3349419, -0.2020174, 0.0671934, 0.0957797, 0.3451249,
        -0.3399782, 0.4042948, -0.5623037, 0.4368354, 0.0267940, 0.3837797, 0.1903290, -0.9174279,
        0.4391747, 0.7409897, 0.5856030, 0.0805992, -0.0489882, 0.1251567, -1.0317734, 0.3233680,
        -1.3316319, -0.2239299, -0.9264759, -0.0977051, -0.5815614, -0.3924662, -0.8273482,
        -0.8547391, -0.2565417,
    ];
    const C_WG: &[f32] = &[
        -0.1935586, 0.1527784, -0.1525749, 0.6531087, -0.3212094, -0.4860231, -0.4908453,
        -0.0358235, 0.8282828, 0.7176786, 0.4405876, -0.1243094, 0.6578978, -0.2024229, 0.2508975,
        0.7204928, 0.7180278, 0.0981004, -0.7341363, -0.6163994, -0.0063141, -0.8373917,
        -0.4697801, -0.6954754, 1.2639460, 0.9507424, 0.6799879, 1.8947710, 0.0765417, 0.8300858,
        0.3360523, 0.7818471, -1.0232128, -0.2013821, 0.3974222, -0.2913709, -0.7738835,
        -0.1906218, -0.8993072, -0.7388537, -0.0121028, 1.3076813, -0.4017325, -0.0650716,
        -0.8182189, -0.4481398, -0.0167877, -1.2139628, 1.0424314, -0.3968477, 0.3579806,
        1.1197564, 0.5597055, 1.3222525, 0.9320497, 0.2849817, -0.6339098, 0.8631664, 0.8214573,
        0.0517105, 0.3361371, -0.2975201, -1.1776467, 0.4272406,
    ];
    const C_APE: &[f32] = &[
        -0.0269419, -0.6303369, 0.3261050, -0.6518376, 0.0252782, -0.4036589, 0.0373470,
        -1.5486873, 0.2531243, -0.6532057, -0.4126238, 0.2253768, -0.0588933, 0.6385651,
        -0.4566563, -0.8674211, 0.3627576, -0.7150229, -0.9086173, -0.5862278, 0.4972061,
        -0.3351801, 0.0360524, 0.2739978, -0.6293705, -0.5586182, -0.6627815, -0.5475859,
        0.0893846, 0.0540854, -0.6992763, -0.7959136,
    ];
    const C_NW: &[f32] = &[1.1000000, 1.1000000, 1.1000000, 1.1000000];
    const C_IN_0: &[f32] = &[
        -0.1417052, -0.2489937, -0.1019274, -0.3373418, 1.1682998, -0.7016240, -0.2746752,
        0.0153472,
    ];
    const C_IN_1: &[f32] = &[
        0.3435421, -0.1035834, -0.0045457, -0.1684550, 0.2878074, 0.3530427, -0.1934694, 0.1315106,
    ];
    const C_IN_2: &[f32] = &[
        0.2851795, -0.2730747, -0.1364077, -0.0137501, -0.2218112, -0.3651661, -0.2090189,
        -0.0772506,
    ];
    const C_IN_3: &[f32] = &[
        -0.0060080, 0.1400991, 0.4861807, -0.2903750, -1.1648948, -0.1208783, 0.5830924, -0.5235070,
    ];
    const C_IN_4: &[f32] = &[
        -0.9078321, -0.0594219, 0.6211661, -0.4658232, -0.4904821, 0.0269352, -0.9187986, 0.2186449,
    ];
    const C_IN_5: &[f32] = &[
        0.4143238, 0.0023121, -1.0822301, 0.7979308, 1.0874534, 0.6897125, 0.4006097, 0.0306478,
    ];
    const C_IN_6: &[f32] = &[
        -0.9343355, 0.5913046, -0.3063575, -0.6300557, -0.5738867, -0.6354986, 0.4322424, 0.6747196,
    ];
    const C_IN_7: &[f32] = &[
        0.1576023, -0.6180881, -0.0632675, -0.2014140, 0.6116586, 0.3194838, -0.0909377, -0.3415937,
    ];
    const C_IN_8: &[f32] = &[
        0.2082024, 0.7952033, 0.5393612, -0.0828908, -0.7493168, -1.6866895, -0.3084531, 0.6690735,
    ];
    const C_IN_9: &[f32] = &[
        -0.4494985, -0.1203481, -0.0306351, 0.4080718, -0.1684154, -0.1922779, 0.5090699,
        -0.4338482,
    ];
    const C_POOL_0: &[f32] = &[0.2356488, 1.7588405, 0.6129661, 1.1467909];
    const C_POOL_1: &[f32] = &[-0.6973529, -1.3104661, 1.5774108, 0.3848982];
    const C_DIN_10: &[f32] = &[
        0.3063429, -0.5876768, -0.3823246, -0.3332828, 0.3721830, -0.3226587, -0.6945139,
        -0.1364838,
    ];
    const C_DIN_11: &[f32] = &[
        0.4702994, -1.3088347, -0.4755725, -0.1098242, 0.0838670, -0.0026698, -1.0464145, 0.0902868,
    ];
    const C_DIN_12: &[f32] = &[
        -0.0135309, -0.0220787, -0.1385253, -0.7168163, -0.4125372, -0.0909422, -0.5060468,
        -0.2271395,
    ];
    const C_DIN_13: &[f32] = &[
        0.4315344, -0.7714797, -0.8377002, -0.8013483, 0.4187911, 0.2523349, 0.6018092, -0.2625182,
    ];
    const C_STEP_11: &[f32] = &[0.2846479, -0.7404702, -1.5944633, 1.2916502];
    const C_STATE_KV: &[f32] = &[
        -0.8197190, -0.7780499, 0.1754719, 0.8316841, 0.4634214, 0.4693969, 0.5167150, -0.4423250,
        0.5384057, 0.1339075, -0.5405847, -0.8399572, 0.1043628, -0.9167643, 0.4066586, -0.6195760,
        -0.6108096, 1.0307249, -0.3160509, 0.2482040, -1.3013736, 0.6490889, 0.6099215, 0.9397440,
        -0.2384315, 0.2530370, -0.3277857, -0.3444531, -1.9185605, 0.6685288, -0.2401420,
        2.1352567, -0.0042755, 0.7264366, 0.0821361, 1.2364307, -0.9423350, 0.6969463, 0.2009225,
        0.5852260, 0.6618063, 2.4725493, 0.0071751, 0.6027355, -1.8857182, -0.7607546, 1.0802301,
        -0.6722836, -0.6108096, 1.0307249, -0.3160509, 0.2482040, -1.3013736, 0.6490889, 0.6099215,
        0.9397440, -0.2384315, 0.2530370, -0.3277857, -0.3444531, -1.9185605, 0.6685288,
        -0.2401420, 2.1352567,
    ];
    const C_STATE_SC: &[f32] = &[
        0.9153694, -1.4085466, 1.0113639, -1.0869407, 2.4840365, -0.8944874, -0.5198147, 1.3760376,
        1.7145731, -1.2173135, -0.2609296, 1.3480348, 0.4644971, 2.1662497, 1.0253915, -0.2801022,
        -1.8934535, -1.7834334, -1.2434325, -1.5811202, -0.4695429, -1.1256745, -1.0100350,
        -0.2946006, -3.5186030, -1.1043384, -1.3027641, -1.1840013, -1.5462169, -1.0277527,
        -2.2290096, -1.8292434, -1.0084116, -1.3744280, -0.5624454, -2.3830215, -0.0048137,
        -1.3537820, 0.0309914, -1.8542621, -1.7215679, -2.2047923, -0.6834362, 0.1229656,
        -1.0430751, 1.3022262, -0.2485833, -2.0390621, -1.8934535, -1.7834334, -1.2434325,
        -1.5811202, -0.4695429, -1.1256745, -1.0100350, -0.2946006, -3.5186030, -1.1043384,
        -1.3027641, -1.1840013, -1.5462169, -1.0277527, -2.2290096, -1.8292434,
    ];

    const P_WKV: &[f32] = &[
        1.0507273, 0.0916930, -0.7416368, -0.4473329, 0.6931626, 0.5246179, -0.1019910, 0.5699582,
        0.1211555, 0.2544108, 0.0874382, 0.1629759, -0.6795459, -1.6389543, -0.1693454, -0.7172358,
        0.2812653, 0.7498370, 0.1271862, -0.2016465, -0.0356081, -1.5281929, 0.3653714, -0.2716086,
        0.4420167, 0.1354294, 0.1482769, -1.4267082, -0.1989239, -0.1479457, 0.3958115, 0.2988377,
    ];
    const P_WG: &[f32] = &[
        0.3716110, -0.3655218, 0.0929200, -0.4267301, 0.1759676, -1.0693833, -0.2816278, 1.1567291,
        1.1450615, 0.2472351, 0.3031731, -0.1574333, -0.5299404, -0.6414947, 0.2169718, 0.0410309,
        -0.9686954, -0.0632016, 0.4185690, 0.1762437, 0.3885486, 0.3007363, -0.0840283, 1.1031600,
        -0.1398671, 1.3415661, 0.2198783, 0.7830995, -0.6074015, 0.6764377, 0.1313523, -0.4177716,
    ];
    const P_APE: &[f32] = &[
        -0.1378399, -0.0006352, -0.5889486, -0.4774148, 0.0868575, 0.1486373, -0.0317612,
        0.1921743, -0.1076045, -0.8661410, 0.7122685, 0.3803219, -0.8622410, -0.0409082,
        -0.0914824, -0.1906727, -1.1382216, 1.4280012, -1.2650094, 0.1619212, -0.3841000,
        0.3132118, -0.4393568, -0.2128971, 0.1058500, -0.1123429, -0.9767833, 1.2973648, 0.8216534,
        1.0440433, -0.6184023, 0.6941425, -0.0386623, 0.9872475, 0.1823202, 0.8421488, 0.3631422,
        -0.8899958, -0.8474878, -0.9191583, -0.2144341, -0.7878227, -0.7860100, 0.1927564,
        -0.1363961, -0.9193328, -0.4603903, -0.1588534, 0.0822200, 1.0258456, 0.6787322, 0.3926410,
        0.5085135, -0.3497666, 0.4318469, -0.0348474, 0.1540878, 0.3895728, -0.3435961, 0.3174836,
        -0.0103076, 0.0493127, -0.2048377, 0.0343707, -0.4783979, -0.2348613, -0.4760443,
        0.0758678, 0.2577616, -0.0477127, -0.0548876, -0.4905428, -0.7492404, 0.7609227, 0.0552236,
        0.7217264, 0.4142654, 0.8693714, 1.1527927, 0.0987960, -0.1008805, 0.9630270, 0.1640206,
        -0.3889953, -1.2775384, -1.0137267, -0.7129547, -1.1773459, 0.0862055, -0.8231572,
        0.0883065, -0.6603405, -0.3161420, -0.4064147, -0.5903999, 1.5283857, -1.1215904,
        0.2088096, 0.1569882, 0.6639351, 0.2809100, 0.0727413, 0.0291751, 0.0404135, 0.1707962,
        -1.0884058, -0.1484824, -0.4229288, 0.1676189, 0.4287482, 0.9460289, -0.2289433,
        -0.9220147, -0.0685873, 0.9762157, 0.2373679, -1.6642115, -0.7366195, -0.7303391,
        1.1107903, 0.5022445, 0.3480581, 0.1455773, 0.1899646, -0.6258663, 0.2276846, -0.3006677,
        0.1252385, -1.1285685, 1.1945951, 0.3388282, 0.4025698, 0.2806049, 0.1304749, -1.2849112,
        -0.1030972, 0.1524646, 0.0650571, 0.2972833, 0.2120652, 0.0125556, -0.0758632, -0.2615484,
        0.4280873, -0.7397159, 0.0930918, -0.0165554, 0.3931277, 0.3494611, -0.7862673, 0.3517031,
        -0.1670935, 0.6703425, -0.6473272, 0.4541338, -1.0703161, 0.2125355, -0.0551772, 0.5012696,
        -0.0006870, -0.0425124, -0.4752431, -0.0089570, 0.1920416, -0.0873473, 0.4678940,
        -0.5145741, 0.0553011, -0.2805964, 0.3993269, 0.3124061, 0.6011677, 1.0114616, 0.3557543,
        0.0582257, 0.4252763, -1.0263304, 0.3115853, -0.7251758, -0.7672537, -0.4030596, 0.2238321,
        0.0332528, -0.4893109, -0.4410021, 0.3461635, 1.1133764, 0.3866843, 0.7480734, 0.2151257,
        0.2438526, 0.5584215, -1.0864695, -0.3261667, -0.4195698, 0.1508215, 0.2777036, -0.3685215,
        -0.4968088, -0.8226906, 0.0040037, -0.3784461, 0.6923664, 0.0650447, 1.1774725, -0.3396226,
        -0.5953388, 0.1223556, 0.1765970, -0.0143702, 0.5536768, -0.5614635, 0.5358388, -0.1730095,
        1.2861235, 0.4021691, -0.1625397, 0.6987195, 0.4469203, 0.5366023, -1.1043087, 0.5286833,
        -0.7629815, -0.6499768, -0.1540892, -0.1213505, -0.6923563, 0.1716235, 0.3573149,
        -0.6863824, 1.0341900, -0.5792333, 0.0555329, -0.5010622, 0.4841889, 0.3176560, 0.6885523,
        0.0336869, 0.5484957, -0.3415523, 0.0257205, -0.7507511, -0.5807716, -0.8598822,
        -0.7262523, -0.4744306, 0.1140857, -0.7292291, -0.2807422, -0.2390492, 1.3582952,
        -0.6534686, -0.1539717, -0.5863255, -0.6154817, -0.1672259, -0.7302755, -0.1874883,
        -0.5284900, 0.0187287, -0.1112882, 0.1767046, -0.0111653, -0.5912305, -0.3438391,
        -0.4545477, 0.5668602, 0.3670311, 0.2662933, -0.2931884, -1.3261058, 1.1302205, 0.3756662,
        0.0885379, 0.3995869, -0.3042652, -0.1288864, 0.7598750, -0.1090251, -0.2343778, 0.6448048,
        -0.1272923, -0.7013455, -0.1949555, -0.3943291, 0.8351975, 0.1137728, 1.0971465,
        -0.7502704, 0.1578403, -0.5942751, -1.2634446, -0.2587264, -0.2602952, 0.5071080,
        -1.0479099, -0.1478559, -0.2861689, -0.1045953, -0.7310695, -0.3038438, -0.6032503,
        0.5613482, -0.2960221, -0.6679548, -0.8867876, -0.6735892, -0.6460683, 0.0820528,
        0.8382365, -0.2475141, -0.7818578, -0.6066056, -0.3137913, -1.6938559, -0.9021042,
        0.6001331, -0.0238773, -0.5618379, 0.5527802, 0.3764384, 0.0090475, -0.0378829, -0.3652526,
        -0.7702617, 0.3611982, -0.2864587, 0.8288200, 0.8789399, -0.2777399, -0.5385898,
        -0.1917015, -0.7539290, -0.1741081, -1.0968673, -0.6553893, -0.4417611, 0.0104719,
        0.0615392, 0.0521215, 0.3062274, 1.1257432, -0.2949559, 0.2148892, -0.3064872, -0.6158170,
        -0.7329228, -0.4048435, -0.7054547, -0.2232529, 0.1094833, 0.0877256, 0.2160091, 1.0443064,
        1.1464282, -0.9406393, -0.8226955, 1.1750714, -0.5011758, 0.4016859, 0.0730268, -1.0659659,
        0.6251899, 0.4787847, -0.5343328, 0.5342228, 0.9785518, 0.0535003, 0.5352389, 0.0014695,
        -0.8663095, -0.3235092, -0.8748841, -0.6470614, -0.5244512, -0.0502365, 0.0800201,
        0.7743052, 0.6507670, -0.5665969, 0.1018625, 0.4126837, 0.0858800, -0.0616423, 0.4972046,
        -0.1084930, 0.1747975, -1.2570122, -0.4635941, -0.1933920, -0.0615876, 0.1929604,
        -0.5077489, -0.1280396, -0.5269374, 1.2414393, 1.0203156, 0.2845183, 0.3222167, -0.3498666,
        0.4574785, -0.6879048, 0.5833995, 0.0941436, 0.2072841, 0.1140146, -0.1186711, -0.7355753,
        -0.7024848, 0.5451843, -0.4727406, -0.0419080, 0.4700131, 0.6849673, -0.4417543, 0.2995296,
        0.2009336, -0.0448081, -0.7270782, 0.2927813, -0.0508518, -0.7226565, -0.1117822,
        -0.5923372, -0.4840812, 0.0632267, -1.0100602, 0.1367732, -0.3479574, -1.4686540,
        -1.0391694, -0.9237830, 0.7866200, 0.1091008, -0.8100190, -0.5173957, -0.8602252,
        -0.3889363, -0.1261331, 0.1339948, 0.0969535, 0.7457744, -0.3680265, 0.9889173, 0.0733265,
        -0.5640114, 0.2874883, -0.8257640, 0.2017223, -0.3245683, -0.7402793, 0.8906169,
        -0.4932634, 0.0180807, -0.1098503, -0.3766897, 0.5143751, -0.6977615, -1.0812683,
        0.8303442, -0.2347187, -0.6128894, 0.6813454, 0.0246246, 0.6452695, 1.0922054, 0.8542239,
        0.6651097, 0.7903853, -0.0408628, 0.0352087, -0.6173120, -0.4429559, -0.1789182, 1.0478091,
        -1.1926184, 0.3318183, -0.7082394, 0.2804466, 0.1726049, -0.6999064, -1.1913420, 0.0649403,
        0.3727568, -0.3245222, -0.3798622, -0.2450027, -0.2941137, -1.3351785, 0.4671100,
        0.3630203, 0.5439789, 0.0673932, -0.5776084, -0.4530215, 0.0418302, -0.2400324, -0.9488418,
        -0.1849687, 1.5634242, 0.8938111, 0.0718820, -1.1603108, 0.7366325, 0.6236017, 0.4653970,
        -0.1226095, -1.2853781, -0.2930921, 0.5811906, -1.0395942, 0.9676287,
    ];
    const P_NW: &[f32] = &[0.9000000, 0.9000000, 0.9000000, 0.9000000];
    const P_IN_0: &[f32] = &[
        0.0034475, 0.2462808, -0.0338285, 0.3923947, -0.3509811, 0.2367176, -0.2702375, 0.1563618,
    ];
    const P_IN_1: &[f32] = &[
        0.5113306, -0.3042235, 0.0827959, 0.4175935, -0.6971037, 1.4850681, -0.9483051, -0.2104772,
    ];
    const P_IN_2: &[f32] = &[
        1.1558600, -0.2586352, 0.1313819, -0.6139768, -0.3843646, 0.6261623, -0.2918686, -0.1256974,
    ];
    const P_IN_3: &[f32] = &[
        0.0713043, 0.5405207, -0.0186232, 0.2657534, 0.4213441, -0.2946250, 1.0834370, -0.0061183,
    ];
    const P_IN_4: &[f32] = &[
        -0.0600626, 0.4184710, -0.1921175, 0.6068548, 0.3248908, 0.0903444, -0.0465267, -0.5012676,
    ];
    const P_IN_5: &[f32] = &[
        0.4002923, -0.7899596, -0.2202047, -0.0129057, -0.4982116, 0.5606451, 0.2434112, -0.5467524,
    ];
    const P_IN_6: &[f32] = &[
        -0.6660096, -0.0284495, -0.1846845, 0.3544938, -0.2785218, -0.6098510, 0.0706907, 0.0841767,
    ];
    const P_IN_7: &[f32] = &[
        -0.1726536, -0.2863779, 0.4144555, 0.9785205, 0.7316574, 0.1840843, -0.1808058, -0.0548226,
    ];
    const P_IN_8: &[f32] = &[
        -0.6009023, -1.0074897, 0.2710652, -0.0621245, -0.7437895, -0.3773210, 0.0226646,
        -0.2235841,
    ];
    const P_IN_9: &[f32] = &[
        0.0178509, 0.0890889, 0.3923360, 0.0909416, -0.4685274, -0.5297978, 0.5140793, -1.1172893,
    ];
    const P_IN_10: &[f32] = &[
        0.4275409, 0.6009242, -0.8495519, 0.5138295, -0.8673800, 0.3730224, 0.4203014, -0.5966661,
    ];
    const P_IN_11: &[f32] = &[
        -0.0594429, 0.4789362, 0.7476247, -0.5081915, -0.3966035, -0.6861505, 0.0976732, -0.2540766,
    ];
    const P_IN_12: &[f32] = &[
        -0.4275468, -0.4936524, -0.4481580, -0.0632752, -0.4861446, 0.4739059, -0.1349524,
        0.0148273,
    ];
    const P_IN_13: &[f32] = &[
        -0.7934349, 0.5100079, 0.2341242, 0.0782570, 0.3515229, 0.4385270, -0.0080350, 0.4803525,
    ];
    const P_IN_14: &[f32] = &[
        0.0679127, 0.2952585, -0.4053789, -0.0305262, -0.2910129, 0.4312852, 0.3380586, 0.6821955,
    ];
    const P_IN_15: &[f32] = &[
        -0.2464744, 0.4904446, 0.2521904, 0.8716683, -0.1728735, 0.9430348, -0.0983317, 0.5690040,
    ];
    const P_IN_16: &[f32] = &[
        0.0132269, 0.5111128, -0.1499514, -0.6459397, -0.0633760, -0.1957782, -0.8642016,
        -0.0874137,
    ];
    const P_IN_17: &[f32] = &[
        -0.7748770, -0.9128162, 0.5786714, -0.0053023, -0.3016245, -0.0884912, -0.1890538,
        0.0542858,
    ];
    const P_IN_18: &[f32] = &[
        -0.3443749, -0.3914124, 0.6678393, 0.1482313, 0.1751033, -0.6389239, -1.3173754, -1.0700515,
    ];
    const P_IN_19: &[f32] = &[
        -0.0624336, -0.0300144, 0.3694582, 0.0490469, -0.8090673, -0.0880896, 0.5493337, -0.8416165,
    ];
    const P_IN_20: &[f32] = &[
        -0.1120049, -0.7405619, 0.2696663, 0.5633820, -0.2415925, 0.2997009, 0.0131699, 0.2601378,
    ];
    const P_IN_21: &[f32] = &[
        -0.0127194, -0.2956356, 0.3543501, 0.5867939, -0.2702019, 0.0461628, 0.0075327, 0.1766967,
    ];
    const P_IN_22: &[f32] = &[
        0.5688380, -0.6568963, -0.6462674, -0.1697186, -0.0326167, -0.7342508, 0.4249088,
        -0.3038662,
    ];
    const P_IN_23: &[f32] = &[
        1.0209529, 0.2099956, 0.3637555, -0.1265069, 0.1599900, -0.4181020, 0.2891368, 0.2010087,
    ];
    const P_IN_24: &[f32] = &[
        0.5881535, -0.2216743, 0.0205156, 0.0175839, -0.3976409, 0.4973587, -0.1763766, 0.0648128,
    ];
    const P_IN_25: &[f32] = &[
        0.4103864, 0.4916318, 0.4982681, 0.0523479, 0.2505386, -0.2129380, 0.8721400, 0.5474069,
    ];
    const P_IN_26: &[f32] = &[
        0.1970554, -0.7704718, -1.2318052, -0.0924813, 0.5148886, -0.5206360, -0.4981127,
        -0.2490967,
    ];
    const P_IN_27: &[f32] = &[
        0.3841114, 0.3789823, 0.7461024, 0.7769192, 0.9843018, 0.6667630, -0.0137924, 0.0184590,
    ];
    const P_IN_28: &[f32] = &[
        -0.4427066, -0.4138153, -0.0600264, 0.9835257, 0.3370399, -0.1840020, -0.2120052,
        -0.1954146,
    ];
    const P_IN_29: &[f32] = &[
        -0.7424545, -0.2567047, 0.6642246, -0.1882158, -0.1163709, 0.0495993, 0.5473431, 0.7392236,
    ];
    const P_IN_30: &[f32] = &[
        -0.0478841, -0.2918834, -0.4149481, -0.3347270, 0.2385175, 0.4017939, -0.4615115, 1.0962606,
    ];
    const P_IN_31: &[f32] = &[
        0.2532474, 0.0808137, 1.0093933, 0.0026421, 0.3403286, -0.9860194, 0.2979838, -0.3208243,
    ];
    const P_IN_32: &[f32] = &[
        0.1457903, -0.0760772, 0.8419367, -0.0316540, 0.6439496, -0.1614923, -0.4211745, 0.0223205,
    ];
    const P_IN_33: &[f32] = &[
        0.3301504, 0.2111040, 0.4620425, -0.1731706, 0.3627880, -1.2923619, -0.9881740, -0.2027498,
    ];
    const P_IN_34: &[f32] = &[
        0.1829402, -0.5636101, 0.2229081, 0.2440036, -0.3254577, 0.9125523, -0.7238040, -0.3318282,
    ];
    const P_IN_35: &[f32] = &[
        0.6066715, 0.1346268, -0.4235739, -0.1128271, -0.8941940, 0.1441472, -0.3885433, -0.0764816,
    ];
    const P_IN_36: &[f32] = &[
        -0.6392731, -0.0725345, -0.0547309, -0.1714700, 0.1791836, -0.3731233, -0.4101847,
        0.3528890,
    ];
    const P_IN_37: &[f32] = &[
        -0.7321540, 0.4860081, -0.4370349, 0.0072416, -0.1132576, 0.0253517, -0.2406378, -0.6171712,
    ];
    const P_IN_38: &[f32] = &[
        0.1514486, 0.3552835, -0.3836541, -0.2218065, -0.8325191, -0.1767155, -0.4095714, 0.4697597,
    ];
    const P_IN_39: &[f32] = &[
        -0.4446943, -0.4083505, -0.6499667, 0.8263425, 0.0549540, 0.1168707, 0.0427313, 0.1227886,
    ];
    const P_IN_40: &[f32] = &[
        0.2807622, -0.4187245, 0.0661887, -0.6922640, -0.5568733, -0.3579363, -0.2128582, 0.5414967,
    ];
    const P_IN_41: &[f32] = &[
        -0.7350943, -1.0131055, 0.5645382, -0.5682646, -0.3876944, -0.0948599, 0.8653326,
        -0.1846533,
    ];
    const P_IN_42: &[f32] = &[
        -0.6367560, -0.5849558, 1.0853449, 0.5028547, 0.4521310, 0.5407267, -0.3697695, -0.2821134,
    ];
    const P_IN_43: &[f32] = &[
        -0.5089691, -0.1445562, -0.7810435, 0.1556223, -0.0335237, -1.0004344, -0.2902494,
        0.4150589,
    ];
    const P_IN_44: &[f32] = &[
        -0.0829662, 0.4933819, 0.1534035, -0.2361846, 0.1859686, -0.3070999, -0.2607368, 0.2150896,
    ];
    const P_IN_45: &[f32] = &[
        0.5994161, -0.5386815, 0.1504411, 0.1567088, -0.6464866, -0.1655098, -0.3080787, 0.1807416,
    ];
    const P_IN_46: &[f32] = &[
        0.6566626, -0.1136475, 0.7407373, 0.3006402, 1.1766915, 0.2981235, 0.1191143, -0.2147140,
    ];
    const P_IN_47: &[f32] = &[
        0.3007239, 0.3516553, -0.3329355, -0.0383000, -0.2189030, 0.5888880, -0.1133078, -0.6090395,
    ];
    const P_IN_48: &[f32] = &[
        -0.3817873, 0.1298133, 0.1793122, 0.2421234, 0.2439050, -0.1136341, -0.9240829, -0.7598063,
    ];
    const P_IN_49: &[f32] = &[
        -0.3861919, 0.6886781, -0.1884037, 0.6556582, -0.7495088, -0.2606060, -0.3809178,
        -0.0626775,
    ];
    const P_IN_50: &[f32] = &[
        0.0085585, -0.0580896, 0.2356963, -0.6950632, -0.8585192, 0.2959295, -0.7139901, -0.2363891,
    ];
    const P_IN_51: &[f32] = &[
        -0.1940098, -0.1461232, 0.1825609, -0.3946988, 0.3158225, -0.6185098, 0.4632757, 0.4084262,
    ];
    const P_IN_52: &[f32] = &[
        0.4736596, 0.0808353, -0.2117523, -0.1500724, 0.6748294, -0.4340092, 0.3505358, 0.6090319,
    ];
    const P_IN_53: &[f32] = &[
        -0.4944895, -0.5563611, -0.0117297, -0.1476333, -0.3897892, -0.7363634, -0.5645071,
        -0.3653717,
    ];
    const P_IN_54: &[f32] = &[
        -0.4167235, -0.5857957, -0.3550223, 0.7233901, -0.5146026, -0.0945829, -0.0281089,
        0.2797147,
    ];
    const P_IN_55: &[f32] = &[
        0.7884244, 0.5531318, 0.3274619, 0.2052073, -0.5386393, 0.6157390, -0.3877926, 0.1827424,
    ];
    const P_IN_56: &[f32] = &[
        -0.2074716, 0.2627502, 0.3534251, 0.8034938, -0.6015890, 0.4370285, 0.8110227, -0.8178654,
    ];
    const P_IN_57: &[f32] = &[
        -0.1829681, -1.0980221, -0.6551489, 1.2208587, 0.2188297, -0.2553054, -0.0240826, 0.4722998,
    ];
    const P_IN_58: &[f32] = &[
        -0.7615289, -0.3655626, -0.0689323, 0.3801208, 0.0185251, 0.7972690, 0.0507073, 0.3953243,
    ];
    const P_IN_59: &[f32] = &[
        0.0327863, -0.6501589, -0.4475334, -0.4769684, -0.8980943, -0.1982452, -0.1954069,
        -0.8559173,
    ];
    const P_IN_60: &[f32] = &[
        0.5034495, 0.7664339, 0.1514799, 1.0980895, 0.2816370, -0.1347011, 0.4018096, 0.3439662,
    ];
    const P_IN_61: &[f32] = &[
        -0.2217304, -0.2378001, 0.0170189, -0.1040408, -0.0907269, 0.4595294, -0.2711481, 0.4028765,
    ];
    const P_IN_62: &[f32] = &[
        0.4854947, -0.4616558, 0.0880402, 0.7279558, -0.0629365, 0.0353132, 1.0746418, 0.2194532,
    ];
    const P_IN_63: &[f32] = &[
        -0.1328259, -0.2183956, -1.3400347, 0.3810217, 0.0415037, 0.6435007, 0.0756932, 1.1320197,
    ];
    const P_IN_64: &[f32] = &[
        0.2828676, -0.8684797, 0.3896666, 0.3650467, 0.0079113, -0.2719764, 0.4745766, 0.4688121,
    ];
    const P_IN_65: &[f32] = &[
        -0.7060916, -0.0172222, 0.9042234, -0.0935440, 0.5670959, 0.4041965, 0.3350535, -0.1859159,
    ];
    const P_IN_66: &[f32] = &[
        -0.1237867, -0.6307066, -0.0596555, -0.5867525, -0.1717191, 0.4206762, -0.1417135,
        -0.0116288,
    ];
    const P_IN_67: &[f32] = &[
        0.3803622, -0.0903802, 0.6004697, -0.4679535, -0.5900340, 0.8948325, 0.3607896, 0.8215853,
    ];
    const P_IN_68: &[f32] = &[
        0.4467849, -0.7569463, -0.2064763, -0.4299689, -0.8001173, 0.4282964, 0.1475276, -0.0043700,
    ];
    const P_IN_69: &[f32] = &[
        -0.1595729, -0.4576615, 0.9419292, -0.6479607, -0.1904998, 0.9952636, -0.0378015, 0.5899353,
    ];
    const P_IN_70: &[f32] = &[
        -0.2847718, -0.4317164, 0.3259772, 0.2138847, 0.4613580, -0.2436629, 0.0325745, -0.0994335,
    ];
    const P_IN_71: &[f32] = &[
        0.2647475, 0.2362204, 0.1118565, -0.6574228, -1.2337626, -0.1858937, -0.1998832, -0.2690009,
    ];
    const P_IN_72: &[f32] = &[
        0.1707432, 0.1054219, 0.0241591, -0.0864464, -0.6859358, -1.6654614, 1.0870399, -0.1911422,
    ];
    const P_IN_73: &[f32] = &[
        -0.2404779, 0.1835126, -0.6539418, -0.0692948, 0.2462933, 0.2917852, 0.3598913, 0.6574891,
    ];
    const P_IN_74: &[f32] = &[
        -0.1274367, 0.3936797, 1.3840727, 0.3049717, -0.6330779, 0.3401309, -0.0292216, -0.0655155,
    ];
    const P_IN_75: &[f32] = &[
        -0.1978539, -0.5769294, -0.1683814, -0.3777278, 0.0039748, 1.2116087, 0.2880762, 0.4160433,
    ];
    const P_IN_76: &[f32] = &[
        0.4125024, 0.1469694, 0.1006364, 0.9599337, 0.6614592, -0.8019097, 0.2021517, 0.1946419,
    ];
    const P_IN_77: &[f32] = &[
        0.5025484, -0.5382548, -0.3215480, 0.2803954, 0.2032230, 0.3307473, 0.6743161, -0.6697680,
    ];
    const P_IN_78: &[f32] = &[
        -0.8023584, 0.0780320, 0.3580260, 0.1331202, 0.0067561, 0.8446889, 0.0075368, -0.2630539,
    ];
    const P_IN_79: &[f32] = &[
        0.7839059, 0.3857572, 0.1755421, 0.7231945, 0.0242524, 0.2218465, -0.1142812, -0.7338118,
    ];
    const P_IN_80: &[f32] = &[
        -0.3535682, -0.1231557, 0.6575772, -0.0333598, 0.2553663, -0.6472581, 0.5940274, -0.2120628,
    ];
    const P_IN_81: &[f32] = &[
        0.4104750, -1.2190129, 0.0886423, 0.1633905, -1.3076600, -0.9073883, 0.2678535, 0.3112713,
    ];
    const P_IN_82: &[f32] = &[
        0.3999028, -0.3384926, -0.2834790, 0.0646433, -0.6522372, -0.3542536, 0.0745294, 0.4017891,
    ];
    const P_IN_83: &[f32] = &[
        0.0231512, 0.0870008, -0.0548684, 0.5286648, 0.0105808, 0.3166156, 0.4848086, 0.0511842,
    ];
    const P_IN_84: &[f32] = &[
        -0.4047454, 0.2843468, -0.0528472, 0.1496122, 0.0265498, 0.9018002, -0.2923200, 1.1304018,
    ];
    const P_IN_85: &[f32] = &[
        -0.0490736, -0.0225596, -0.4599242, -0.8893839, -0.6496892, -0.5590959, -0.5547836,
        0.1042433,
    ];
    const P_IN_86: &[f32] = &[
        0.1014895, 1.0322714, -0.2524250, 0.2497444, 0.2017691, -0.4117059, -0.8414606, -0.0026275,
    ];
    const P_IN_87: &[f32] = &[
        -0.5703804, -0.7509451, 0.1046632, 0.9576527, -0.2697283, 0.3950302, 0.2426401, 0.1916376,
    ];
    const P_IN_88: &[f32] = &[
        -0.6250405, 0.1043667, -0.1021130, 0.4339759, 0.3719708, -0.0637557, -0.2771783, -0.2745958,
    ];
    const P_IN_89: &[f32] = &[
        -0.5154816, 0.9287908, 0.0475027, 0.6687506, 0.3354438, -0.2068990, 0.6085290, -0.3915883,
    ];
    const P_IN_90: &[f32] = &[
        -0.7364143, 0.1255996, 0.4925562, 0.7080601, -0.0725583, -1.5098741, 0.3462062, 0.2661493,
    ];
    const P_IN_91: &[f32] = &[
        -0.3453628, 1.2316603, -0.7079167, -0.5326419, 0.7612207, -0.3385966, -0.5837335, 0.3831240,
    ];
    const P_IN_92: &[f32] = &[
        0.2072009, 0.6851952, 0.3434018, 0.0021049, -0.4745009, 0.7908990, 0.3042002, -0.2950842,
    ];
    const P_IN_93: &[f32] = &[
        -0.0100162, 0.4550061, -0.0894172, 0.5596634, 0.1287021, -0.6794373, 0.9869565, -0.2860350,
    ];
    const P_IN_94: &[f32] = &[
        0.1010393, -0.9473377, -0.3462725, -0.0640357, 0.0475787, -0.8146053, 0.0688931, -1.1619614,
    ];
    const P_IN_95: &[f32] = &[
        0.3472203, 0.2345589, 0.0152604, 0.9006792, -0.3334209, 0.9066689, -0.5780296, -0.6194523,
    ];
    const P_IN_96: &[f32] = &[
        0.7305707, -0.5770346, -0.4397750, 0.3823299, 0.1028249, -0.1193131, -0.2736430, 0.2353279,
    ];
    const P_IN_97: &[f32] = &[
        0.0516508, -0.4084066, 0.2081580, -1.6086138, -0.7389674, -0.6324093, -0.2900511,
        -0.4018518,
    ];
    const P_IN_98: &[f32] = &[
        -0.8698529, 0.2502647, 0.7783508, 1.1782240, 0.0864534, 0.3379878, 0.4159466, 0.1843598,
    ];
    const P_IN_99: &[f32] = &[
        0.3797307, -0.4510497, 0.3689446, 0.0477939, 1.0072286, 0.1690397, 0.1103298, -0.2004744,
    ];
    const P_IN_100: &[f32] = &[
        0.1561805, -0.7350066, 0.7752690, -0.8104827, 0.0575410, 0.4752519, 0.1101046, -0.1189720,
    ];
    const P_IN_101: &[f32] = &[
        -0.4989985, 0.6853383, 0.5447531, 0.5659968, 0.4638371, 0.3095549, -0.0521426, 0.1880266,
    ];
    const P_IN_102: &[f32] = &[
        -0.9623480, -0.1274449, 1.2550100, 0.4483877, -0.2571780, 0.3556250, -0.4922312, -0.9342359,
    ];
    const P_IN_103: &[f32] = &[
        -0.3939825, 0.0051502, 0.2529033, 0.3337459, 0.0720750, 0.2976072, -0.4879941, -0.2699290,
    ];
    const P_IN_104: &[f32] = &[
        -0.5664737, -0.0804355, 0.0854361, -0.5208057, 0.0039152, 0.2432107, 0.8227332, -0.1456921,
    ];
    const P_IN_105: &[f32] = &[
        -0.6334600, -0.7824000, 0.5496516, -0.7767278, -0.2558046, 0.1292433, 0.6664790, -0.3331691,
    ];
    const P_IN_106: &[f32] = &[
        -0.4255295, 0.0566290, -0.6321027, -0.0048916, -0.4300967, -0.1629712, -0.0987068,
        -0.2767061,
    ];
    const P_IN_107: &[f32] = &[
        0.9465879, 0.3924629, -0.8102085, 0.1542011, -0.9709177, -0.0046258, -0.5021282, 0.7348234,
    ];
    const P_IN_108: &[f32] = &[
        -0.6489771, -0.2860215, -0.6246980, -0.6258973, 0.0904222, -0.8028510, -0.1884964,
        -0.6576117,
    ];
    const P_IN_109: &[f32] = &[
        0.8945340, -0.0678496, -0.0732604, 0.2726515, -0.5671226, -1.4815073, 0.6149325, 0.7760570,
    ];
    const P_IN_110: &[f32] = &[
        -0.4546897, -0.0255547, -0.2316597, 1.2214751, 1.0213656, 0.5525444, -0.0018090, -0.0060103,
    ];
    const P_IN_111: &[f32] = &[
        0.1557894, 0.5239219, 0.3305921, 0.0839858, -0.1670984, -0.9932939, -0.2555007, 0.5604631,
    ];
    const P_IN_112: &[f32] = &[
        0.3358343, -0.1279720, 0.3394343, 0.4069648, 0.3628565, -0.0745493, -0.6225228, -0.4385354,
    ];
    const P_IN_113: &[f32] = &[
        0.0358372, -0.3664644, -0.4029569, 0.4590803, -0.5909702, -0.3098151, 0.8592132, 0.7677501,
    ];
    const P_IN_114: &[f32] = &[
        -0.1440771, 0.1693012, -0.2756838, 0.2989889, 0.1846089, 0.1424399, 0.1392592, 0.2046927,
    ];
    const P_IN_115: &[f32] = &[
        -0.3108739, -0.3778156, 0.3127546, 0.2627439, 0.1903215, 0.2084883, -0.2359409, 0.2041575,
    ];
    const P_IN_116: &[f32] = &[
        -0.5067103, -0.1257367, -0.4677596, 0.3047947, 0.1250139, 0.9224170, 0.2251512, -0.0652621,
    ];
    const P_IN_117: &[f32] = &[
        -0.4124768, -0.4371778, -0.3499545, -0.8186111, 0.7929407, -0.1097640, 0.4359339, 0.3125356,
    ];
    const P_IN_118: &[f32] = &[
        -0.0816501, 0.0122174, -1.1934707, -0.0701811, 0.3533284, 0.0948161, 0.7516840, -0.0780486,
    ];
    const P_IN_119: &[f32] = &[
        -0.2922709, -0.5751182, 1.1045434, -0.3837541, 0.4468773, -0.5249467, 0.2840127, 0.1365837,
    ];
    const P_IN_120: &[f32] = &[
        -1.1856267, -0.1627570, -0.8148754, -0.6318007, 0.3023865, 0.1156877, -0.1491813, 0.2308320,
    ];
    const P_IN_121: &[f32] = &[
        -0.0540797, -0.0840754, 0.2673164, 0.7513941, -0.3852240, 0.0552093, 0.8492907, 0.0053998,
    ];
    const P_IN_122: &[f32] = &[
        -0.3234839, -0.0910748, 0.0892452, 0.1806334, -0.8089026, 0.0705672, 0.3713275, 0.0242995,
    ];
    const P_IN_123: &[f32] = &[
        0.6029975, 0.1226075, 0.0800905, 0.2121982, -0.3099171, -0.0078890, 0.5799264, 0.0259218,
    ];
    const P_IN_124: &[f32] = &[
        0.0805911, 1.2545105, -0.1277041, -0.9235359, 0.1399371, -0.0616435, 0.3916544, 0.3221248,
    ];
    const P_IN_125: &[f32] = &[
        -0.0909078, -1.1266802, -1.1215266, -0.4464804, -0.6137000, -0.5396701, -0.4933674,
        -0.1940819,
    ];
    const P_IN_126: &[f32] = &[
        0.6416987, -0.4546803, 0.0337150, -0.1647899, 0.3054113, 0.4077817, -0.1655791, -0.6955220,
    ];
    const P_IN_127: &[f32] = &[
        0.0682155, -0.3086033, 0.3804554, 0.3518986, -0.1572332, 0.0361475, 0.1250509, 0.2853572,
    ];
    const P_IN_128: &[f32] = &[
        -0.7166306, 0.4955267, -0.6230729, 0.7893081, -0.0010530, -0.5154400, 0.3516768, -0.5925859,
    ];
    const P_IN_129: &[f32] = &[
        -0.2152756, -0.1093381, -0.6086691, 0.2173123, 0.0636090, -0.3373291, -0.0502051, 0.3267900,
    ];
    const P_POOL_0: &[f32] = &[-0.0421448, -1.3602109, 0.3188250, -1.1341508];
    const P_STATE_KV: &[f32] = &[
        -0.7299783, -0.3357040, -0.0780735, -0.6032809, -0.5806975, -0.0800630, 0.0875288,
        0.0269993,
    ];
    const P_STATE_SC: &[f32] = &[
        -1.3371981, -1.0129762, -0.7703739, 0.4862267, -1.2086646, 0.1025928, -0.0714979,
        -0.2744507,
    ];
    const P_DIN_130: &[f32] = &[
        0.5151124, -0.2536359, -0.0508414, 0.6793458, -1.5372501, -0.3829710, 0.3620091, 0.1207828,
    ];
    const P_DIN_131: &[f32] = &[
        -0.7800267, 0.6581991, -0.4288048, -0.1667899, -1.2936479, -0.0914671, -0.2027826,
        0.6232754,
    ];
    const P_DIN_132: &[f32] = &[
        0.4351909, 0.5672914, -0.4891185, -0.2256570, 0.3292037, -0.4583893, 1.1372280, -0.3555462,
    ];
    const P_DIN_133: &[f32] = &[
        -0.4693967, -0.5199366, 0.2965343, -0.0045954, 0.2298433, -0.2894524, -0.3057223, 0.5005780,
    ];
    const P_DIN_134: &[f32] = &[
        -0.1537166, -0.0482094, 0.4164997, -0.5581203, -0.8519638, -0.3921454, 0.1669462,
        -0.3916698,
    ];
    const P_DIN_135: &[f32] = &[
        -0.5907278, 0.1125874, -0.3299594, 0.3513994, -0.5175689, -0.3298439, 0.3281346, 0.4103854,
    ];
    const P_DIN_136: &[f32] = &[
        -0.4150581, 0.8394187, -0.6873328, -0.4982543, 0.4100945, -0.0424255, 0.3982963, 1.1197036,
    ];
    const P_DIN_137: &[f32] = &[
        0.0870354, -0.0224104, -0.8095304, 0.6553272, 0.3408211, -0.6411723, 0.1465401, 0.8756768,
    ];
    const P_DIN_138: &[f32] = &[
        -0.3450778, -0.9119893, 0.4545685, -0.4963278, 0.3149023, 0.2677256, -0.1494866, 0.0452560,
    ];
    const P_DIN_139: &[f32] = &[
        0.0170492, -0.3376758, -0.1228237, 0.2025336, -0.9815197, -0.2199781, -0.1015383, 0.4069871,
    ];
    const P_DIN_140: &[f32] = &[
        0.5426312, 0.1265149, -0.0218741, -0.1471545, -0.8045776, -0.2537969, -0.9703338,
        -0.3551825,
    ];
    const P_DIN_141: &[f32] = &[
        0.4099835, -0.2492186, 0.3180969, 0.6104051, -0.1436644, 0.0974724, 0.0656868, -0.7301788,
    ];
    const P_DIN_142: &[f32] = &[
        -0.0638312, 0.2356349, -0.2407792, -0.5811140, -0.1600222, -0.3720920, 0.0826406, 0.6459351,
    ];
    const P_DIN_143: &[f32] = &[
        0.0174743, 0.4604396, -0.6405588, -0.7210741, -0.5580563, 0.4082056, 0.2125515, -0.2012299,
    ];
    const P_DIN_144: &[f32] = &[
        0.7316054, -0.2151326, 1.3217293, -0.2573373, 0.4921970, -0.3260988, 0.0876769, -0.1153001,
    ];
    const P_DIN_145: &[f32] = &[
        0.6994961, -0.3018270, -0.7469983, -0.9933524, -0.1487376, -0.2703128, -0.0343802,
        0.5059318,
    ];
    const P_DIN_146: &[f32] = &[
        -0.4288488, 0.3702273, 0.1202006, 0.5705396, -0.5554015, -0.1057739, -0.4432365, -1.2142584,
    ];
    const P_DIN_147: &[f32] = &[
        -0.1017366, -0.3159835, 0.0212042, 0.4838891, 0.5967211, -0.6354696, 0.4050446, 0.3500642,
    ];
    const P_DIN_148: &[f32] = &[
        0.3768438, 1.0600212, -0.2600166, -0.2928931, -0.1537966, -0.7133862, 0.3370161, -0.0425339,
    ];
    const P_DIN_149: &[f32] = &[
        0.0179737, -0.6311633, -0.5153786, -0.5013412, -0.2656251, 0.1406990, -0.8045045, 0.2664810,
    ];
    const P_DIN_150: &[f32] = &[
        0.7621633, 0.2922737, -0.4214103, 0.3060083, 0.4111396, -0.4491898, 0.4882052, 0.1737298,
    ];
    const P_DIN_151: &[f32] = &[
        0.0137101, -0.2566985, 0.1171705, -0.6374416, 0.1725072, -0.4647126, 0.2981060, -0.0280000,
    ];
    const P_DIN_152: &[f32] = &[
        -0.5283195, 0.2369177, 0.0691055, -0.6139101, 0.1916320, -0.4203346, -0.6666332, -0.8094285,
    ];
    const P_DIN_153: &[f32] = &[
        -0.5489609, 0.8980778, 0.0340315, 0.2793308, 0.7104465, -0.7540046, -0.2016922, -1.0027253,
    ];
    const P_DIN_154: &[f32] = &[
        0.2289810, 1.2083468, 0.1416561, -0.3860830, 0.5928888, 0.7445725, -0.3964602, -0.7952139,
    ];
    const P_DIN_155: &[f32] = &[
        0.5452234, -1.2694226, 0.6551039, -0.8326114, 0.7368479, 0.5436723, -0.7260143, -0.6111284,
    ];
    const P_DIN_156: &[f32] = &[
        0.8125015, 0.0031756, 0.0775608, 0.3779397, 0.4507571, 0.2219011, 0.0348309, -0.1731134,
    ];
    const P_DIN_157: &[f32] = &[
        -0.4541279, 0.8012604, 0.1820184, -0.3913009, -0.4833425, 0.7167913, 0.5848261, -0.3987163,
    ];
    const P_DIN_158: &[f32] = &[
        -0.6624883, 0.4865814, -0.1356862, -0.9482957, 0.2269210, 0.0250148, 0.4185447, 0.2590666,
    ];
    const P_DIN_159: &[f32] = &[
        -0.0975462, -0.1284494, -0.0951658, -0.3846284, 0.6740702, -0.6278708, 0.2064521,
        -0.5532950,
    ];
    const P_DIN_160: &[f32] = &[
        0.2728809, -0.1647139, 0.8376033, -0.3590843, -0.3879395, 0.2044434, -0.1831659, -0.0172279,
    ];
    const P_DIN_161: &[f32] = &[
        0.1604773, -0.3729706, -0.4095488, 0.3508707, -0.4131291, -0.8142274, 0.2931673, -0.0066430,
    ];
    const P_DIN_162: &[f32] = &[
        0.3913223, -0.1019496, 0.9688707, 0.0221888, -0.8746783, -0.7670653, -0.3287451, -0.4748817,
    ];
    const P_DIN_163: &[f32] = &[
        -0.5890106, -0.5654142, -0.2110180, 0.2205869, 0.3587291, 0.5791424, 0.5368108, 0.1819345,
    ];
    const P_DIN_164: &[f32] = &[
        0.0052421, -0.6684485, -0.5793419, -0.2142779, -0.0795263, 0.1917953, -0.3946061, 0.6268047,
    ];
    const P_DIN_165: &[f32] = &[
        0.2345788, 0.2816273, -0.5100899, -0.5887617, -0.2555064, 0.4404417, -0.1465889, -0.3102290,
    ];
    const P_DIN_166: &[f32] = &[
        -1.0395639, -0.2489934, 0.1322618, -0.0325322, 0.3743337, -0.2322084, -0.8184426, 0.1360258,
    ];
    const P_DIN_167: &[f32] = &[
        0.3573487, -0.1922943, -0.3238468, 1.2549973, -0.7490968, -0.5734092, 0.3106468, 0.3241262,
    ];
    const P_DIN_168: &[f32] = &[
        -0.2184814, 0.5041542, 0.6709026, -0.1885962, 0.3990125, 0.5166963, -0.3864982, -0.0419788,
    ];
    const P_DIN_169: &[f32] = &[
        -0.0197191, 0.6606235, -0.1990365, -0.0435854, 0.0098938, -0.2937978, -0.0755800, 0.4910856,
    ];
    const P_DIN_170: &[f32] = &[
        0.4407803, -0.2291676, 0.1238218, -0.4873175, 0.2212775, 0.2370977, -0.3427770, 0.0334228,
    ];
    const P_DIN_171: &[f32] = &[
        1.2760058, 0.6538092, -0.0109230, -0.0891372, 0.5802341, 0.3724748, -0.1854376, -0.3433211,
    ];
    const P_DIN_172: &[f32] = &[
        -0.1057859, -0.4876239, 0.9511790, -0.6624979, 0.0653141, -0.8208137, -0.8679747, 0.6228909,
    ];
    const P_DIN_173: &[f32] = &[
        -0.5723400, -0.6144146, -0.1368163, -1.1560586, 0.1730154, 0.4278911, -0.7683258,
        -0.4055553,
    ];
    const P_DIN_174: &[f32] = &[
        0.3106015, 0.0958284, -0.6131581, -0.4161020, -0.2764701, 0.2603775, 0.9549196, -0.1414374,
    ];
    const P_DIN_175: &[f32] = &[
        0.4233718, 0.1071525, -0.3734622, -0.2296247, -1.5029944, -0.1506948, 0.8228120, -0.3043301,
    ];
    const P_DIN_176: &[f32] = &[
        -0.2926363, -0.2716149, -0.7539546, -0.2383283, 0.2771311, 0.3549978, -0.1331924,
        -0.1243221,
    ];
    const P_DIN_177: &[f32] = &[
        -0.6291986, 0.1389940, 0.6209208, -0.9228657, 0.1291920, 0.3912834, 0.0459977, 0.1178002,
    ];
    const P_DIN_178: &[f32] = &[
        0.4808417, -0.5864612, -0.6155289, 0.1132216, -0.5593388, 0.1342145, -0.2083528, -0.8541316,
    ];
    const P_DIN_179: &[f32] = &[
        -0.1838918, 0.4708636, 0.2509409, -0.9801638, 0.2403653, -0.2772496, -0.6446871, -0.1465855,
    ];
    const P_DIN_180: &[f32] = &[
        -0.5363159, 0.2222565, -0.6077620, 0.0866799, 0.4378853, 0.0467608, -0.6947451, 0.2232134,
    ];
    const P_DIN_181: &[f32] = &[
        0.6946513, 0.6007337, 0.3657901, 0.1764097, 0.1221574, 0.2293213, -0.6334565, 0.5240243,
    ];
    const P_DIN_182: &[f32] = &[
        0.5725776, -1.0637800, 0.0332300, -0.5768107, -0.9584428, 0.1657528, -0.2950747, -0.2306036,
    ];
    const P_DIN_183: &[f32] = &[
        -0.2800823, 1.1913583, 0.0478599, 0.0838727, 0.0244578, 0.8137390, -0.5907617, -0.0514058,
    ];
    const P_DIN_184: &[f32] = &[
        0.0961017, 0.4497766, 0.7391519, 0.4533000, -0.4761496, -1.1992751, 0.2335541, -0.0351246,
    ];
    const P_DIN_185: &[f32] = &[
        -0.0760906, -0.2486363, -0.2816949, 0.1841335, 0.5155944, 0.2883007, 0.4818987, -0.3167053,
    ];
    const P_DIN_186: &[f32] = &[
        -0.0542018, -0.1598519, 0.3917003, -0.0891844, 0.2450185, 0.7406583, 0.8593201, 0.9818748,
    ];
    const P_DIN_187: &[f32] = &[
        -1.0053255, -0.2910801, -0.1257153, 0.9190257, 0.5812547, 0.2592610, 0.0312493, 0.1329910,
    ];
    const P_DIN_188: &[f32] = &[
        1.7584021, -0.9794974, 0.0775553, 0.2362660, 0.4692330, 0.0834257, -0.5066442, 1.4005695,
    ];
    const P_DIN_189: &[f32] = &[
        -0.8415707, 0.0903481, 0.2461517, 0.9744277, -0.6645330, -0.0000420, -0.2716951, -0.5566323,
    ];
    const P_DIN_190: &[f32] = &[
        -0.7408787, 0.3678409, 0.7860826, 0.2641055, -0.1319658, 0.4010738, -0.7118183, -0.4308558,
    ];
    const P_DIN_191: &[f32] = &[
        0.3374949, -0.1022351, -0.2200515, -0.2278720, -0.1173638, -0.4532944, 0.7527673,
        -0.0696071,
    ];
    const P_DIN_192: &[f32] = &[
        -0.0867895, -0.6578391, 0.1414079, 0.0930557, 0.5275163, -0.0720134, 0.1891747, -0.7132772,
    ];
    const P_DIN_193: &[f32] = &[
        0.9131728, -0.2198539, 0.4892965, -0.0779134, -0.0039021, -0.4523384, -0.2631967,
        -0.4602079,
    ];
    const P_DIN_194: &[f32] = &[
        0.5280201, -0.5954786, 0.1009858, 0.1556909, -1.3501914, -0.6457983, 0.4216080, -0.2290222,
    ];
    const P_DIN_195: &[f32] = &[
        0.0150095, 0.0491315, -0.5740457, -0.1941689, 0.3977797, -0.1125932, 0.0507163, -0.2308972,
    ];
    const P_DIN_196: &[f32] = &[
        -0.1727002, -0.0957703, -0.6568178, -0.5323168, -0.4972323, -0.2777863, 0.1191071,
        0.1550557,
    ];
    const P_DIN_197: &[f32] = &[
        -0.3859032, 0.0485569, 0.1524886, 0.2212752, -0.3053683, 0.6598542, 0.1244493, -0.8717861,
    ];
    const P_DIN_198: &[f32] = &[
        -0.3991307, -0.5083599, 0.4363344, 0.3422790, 0.3618045, -0.1023163, -0.1311409, -0.6255803,
    ];
    const P_DIN_199: &[f32] = &[
        1.3606614, -0.2056190, 0.2623069, 0.1125966, 0.3159680, -0.2514646, -0.5355292, 0.3098229,
    ];
    const P_DIN_200: &[f32] = &[
        -0.6914532, -0.1662863, 0.4448380, -0.4016164, 0.0917116, 0.1897974, -1.1047493, 0.8078769,
    ];
    const P_DIN_201: &[f32] = &[
        -0.1076263, -0.2949582, -0.4817773, -0.9014441, 0.3872605, 0.2180794, 0.8396146, -0.3842638,
    ];
    const P_DIN_202: &[f32] = &[
        -0.3992795, 0.1698542, -0.0470288, -0.2261457, -0.3621978, 0.1722314, 1.0154206, 1.0695574,
    ];
    const P_DIN_203: &[f32] = &[
        0.1977697, 0.4276651, 0.0159189, 0.0625886, 0.2233351, 0.0114959, -0.2853402, -0.0772212,
    ];
    const P_DIN_204: &[f32] = &[
        0.3044223, 0.5165574, -0.0516526, 0.3052326, -0.5275858, 0.3645449, 1.2981332, -0.3600664,
    ];
    const P_DIN_205: &[f32] = &[
        1.4055657, 0.4525153, 0.6413396, 0.3970261, 0.7133231, -0.4945517, -0.4198859, 0.2617307,
    ];
    const P_DIN_206: &[f32] = &[
        0.9625362, -0.1985371, -0.6260678, -0.4722509, 0.1029465, 0.7403043, 0.5210503, 0.5578476,
    ];
    const P_DIN_207: &[f32] = &[
        0.5688168, -0.1571543, 0.8791397, -0.4980667, -0.9526283, -0.1035039, -0.3247658, 0.7223281,
    ];
    const P_DIN_208: &[f32] = &[
        -0.4053265, -0.3313749, 0.5972109, -0.2602075, -0.3737184, 0.2762126, 0.1765143, -0.3100396,
    ];
    const P_DIN_209: &[f32] = &[
        0.4902700, -0.1228977, 0.7301644, -0.1219971, -0.1030786, 0.1228316, 0.6495140, -0.3652501,
    ];
    const P_DIN_210: &[f32] = &[
        0.5106372, -1.0221032, 0.5792497, -0.9535348, 0.2152358, -0.3807419, 0.2672556, 0.0543657,
    ];
    const P_DIN_211: &[f32] = &[
        0.0926513, -0.3311660, -0.2291216, -0.7485825, 0.2385023, 0.4708963, -0.4217932, -0.5934216,
    ];
    const P_DIN_212: &[f32] = &[
        0.3496928, 0.4308025, -0.2297253, 0.0509992, 0.8940675, 0.3573678, -0.2433017, -0.8838160,
    ];
    const P_DIN_213: &[f32] = &[
        0.3132903, 0.4170176, 0.1277724, 0.2394058, 0.6623065, 0.8414779, 0.1021815, 0.8308500,
    ];
    const P_DIN_214: &[f32] = &[
        -0.6146445, -0.2133298, 0.0371590, 0.4187966, -0.1279400, -0.2073550, -0.2155220,
        -0.4056100,
    ];
    const P_DIN_215: &[f32] = &[
        0.7969042, 0.3593948, -0.1816437, -0.5903651, 0.4334291, -0.0464272, -1.2531849, 0.6938474,
    ];
    const P_DIN_216: &[f32] = &[
        -0.7508726, -0.4368307, -0.4031528, 0.0668293, 0.4624210, -0.0013442, -1.1472037, 0.3838303,
    ];
    const P_DIN_217: &[f32] = &[
        -0.5796097, -0.1355952, -0.1774527, -0.2195620, -0.4474884, -0.4982360, -0.5251774,
        0.2316460,
    ];
    const P_DIN_218: &[f32] = &[
        -0.3312403, -0.1289470, -0.2136143, -0.3336926, -0.3553222, 0.0064227, 0.7125193,
        -0.0322992,
    ];
    const P_DIN_219: &[f32] = &[
        -0.0026420, 0.7180776, -0.4270552, 0.1962748, 0.3833332, 1.2236844, -0.5848915, -0.9386325,
    ];
    const P_DIN_220: &[f32] = &[
        -0.1779946, -0.0488060, -0.6236010, 0.7014752, 0.6574953, -0.0545812, 0.2933245, -0.0345204,
    ];
    const P_DIN_221: &[f32] = &[
        0.2502911, 0.6978784, -0.6431004, 0.5870783, 0.1768580, -0.6382821, -0.2403845, 0.4763382,
    ];
    const P_DIN_222: &[f32] = &[
        0.0045015, -0.1613378, -0.8976399, -1.0493574, 0.2800386, 0.1335398, 0.8873619, -0.2503852,
    ];
    const P_DIN_223: &[f32] = &[
        0.0599254, -0.2385467, 0.0235535, -0.4237780, -0.6329573, 0.0228238, -0.2868774, 0.2695331,
    ];
    const P_DIN_224: &[f32] = &[
        -0.4764200, 0.0689666, 0.0615360, 0.1781880, 0.3459528, 0.0512342, -0.1037116, -1.2820884,
    ];
    const P_DIN_225: &[f32] = &[
        0.0614628, -0.3841900, -0.8089724, -0.7441124, 0.5665491, 0.2545008, 0.2488779, 1.2927488,
    ];
    const P_DIN_226: &[f32] = &[
        -0.1060441, 0.7713041, -0.0769442, -0.5345201, -1.6570423, -0.4241662, 0.2670326,
        -0.5138863,
    ];
    const P_DIN_227: &[f32] = &[
        0.3507272, 0.0199842, -0.5236026, -0.2177366, -1.1313379, -0.8149310, 0.3331480, -0.3540575,
    ];
    const P_DIN_228: &[f32] = &[
        0.2212348, -0.2314528, -0.1506555, -0.0782869, -0.2099253, 0.4269613, 0.2544133, -0.0566728,
    ];
    const P_DIN_229: &[f32] = &[
        -1.3308779, -0.3686240, -0.2958030, -0.6014504, -0.3028342, 0.7040803, 0.0179163, 0.4366394,
    ];
    const P_DIN_230: &[f32] = &[
        -0.0568447, 0.1452485, -0.1599470, -0.2052838, 0.3769887, -0.0049448, -0.2638484,
        -0.5947734,
    ];
    const P_DIN_231: &[f32] = &[
        0.2554682, -0.0178529, 0.1125703, -0.7089405, 0.3806205, -0.9517708, 0.9920149, 0.0669310,
    ];
    const P_DIN_232: &[f32] = &[
        -0.5900208, 0.0598995, 0.4474431, -0.1275620, 0.3642786, 0.0632377, 0.5390496, -0.4612542,
    ];
    const P_DIN_233: &[f32] = &[
        0.0140976, -0.6016697, 0.4452030, -0.1077724, 0.2528847, 0.4543276, -0.2967560, -0.4522963,
    ];
    const P_DIN_234: &[f32] = &[
        -0.7633996, -0.4710319, 0.2088377, 0.2215451, -0.0054781, 0.1779489, 0.1056169, 0.2087737,
    ];
    const P_DIN_235: &[f32] = &[
        0.3417352, 0.1288946, -0.3163450, -0.3995624, -0.6225689, 0.1457429, -0.6390791, 1.1259385,
    ];
    const P_DIN_236: &[f32] = &[
        0.4817679, 0.1309282, 0.0392440, -0.5805774, -0.1879246, 0.4825558, -0.4187102, -0.2879656,
    ];
    const P_DIN_237: &[f32] = &[
        -0.2951594, -0.1493340, -1.3815577, 0.5321625, 0.4476713, 0.6242689, -0.1976041, 1.1398955,
    ];
    const P_DIN_238: &[f32] = &[
        -0.2286432, -0.1385616, 0.3445008, 0.1180131, -0.2702783, 0.3175422, 0.0866201, -0.0319230,
    ];
    const P_DIN_239: &[f32] = &[
        -0.0277322, 0.8071888, -0.0115805, 0.5117591, -0.3965879, -0.4086275, -0.6156818, 0.4142925,
    ];
    const P_DIN_240: &[f32] = &[
        -0.2186687, -0.2592080, -0.2806074, 0.5812119, -0.4441465, 0.2250263, -0.4417115, 0.4212425,
    ];
    const P_DIN_241: &[f32] = &[
        -0.0106865, 0.3619108, 0.2889501, -1.0647861, 0.0131416, 0.1685895, 0.2675133, -0.2764786,
    ];
    const P_DIN_242: &[f32] = &[
        -0.5004843, -0.4834610, -0.3383887, 0.2279595, 1.2159013, -0.8251475, 0.3913349, 0.4022167,
    ];
    const P_DIN_243: &[f32] = &[
        -0.0766899, -0.3375437, -0.0881474, 0.0120058, 0.1822330, 0.2895979, 0.0381939, 0.3513804,
    ];
    const P_DIN_244: &[f32] = &[
        1.0353430, -0.0946543, -0.1601918, 0.5600436, 0.0119680, -0.7128443, -0.1107737, -1.2247017,
    ];
    const P_DIN_245: &[f32] = &[
        -0.6397930, 0.1991355, -0.8833908, 0.4635279, 0.0544196, 0.3479179, 0.0199130, -0.4492237,
    ];
    const P_DIN_246: &[f32] = &[
        0.4171942, 0.5880400, 0.3294364, -0.4856917, -0.0628829, 0.6425857, -0.5436296, -0.2661770,
    ];
    const P_DIN_247: &[f32] = &[
        -0.4277781, 0.0088086, 0.3949405, 0.4474724, 0.1441885, 0.3049807, -0.4857345, 0.8076933,
    ];
    const P_DIN_248: &[f32] = &[
        -0.7996814, -0.2314890, 0.5179469, -0.8099832, 0.4162813, 0.3415302, -0.5885382, 0.7003581,
    ];
    const P_DIN_249: &[f32] = &[
        -0.2817574, -0.0480998, -0.2927021, 0.2184624, -0.3076765, -0.9035087, -0.2810856,
        -0.6008043,
    ];
    const P_DIN_250: &[f32] = &[
        0.0407653, -0.2530607, -0.4907297, 0.7242550, 0.9583704, 0.3564693, -0.4159633, 0.0596879,
    ];
    const P_DIN_251: &[f32] = &[
        0.1854007, 0.2156474, 0.8666613, 0.6480433, -0.4551143, -0.6931496, 0.9273287, -0.3362283,
    ];
    const P_DIN_252: &[f32] = &[
        0.0888004, -0.3926017, 0.5270358, -0.0036641, 0.3626319, 0.3833236, 1.2947053, -0.4871313,
    ];
    const P_DIN_253: &[f32] = &[
        -0.8591112, -0.8685354, -0.8420453, -0.5503293, -0.4985501, -1.0011268, -0.0785620,
        0.1559863,
    ];
    const P_DIN_254: &[f32] = &[
        0.6138323, 0.1633359, 0.6243464, 0.8827351, -0.7001391, -0.2551504, -0.1754968, -0.3989407,
    ];
    const P_DIN_255: &[f32] = &[
        0.2769825, 0.5236984, 0.3934113, 0.8784520, -0.3236362, 0.6166257, -0.2105363, 0.4045577,
    ];
    const P_STEP_255: &[f32] = &[0.9064938, 1.4307738, 0.4906966, -0.3610017];

    /// Plain compressor (ratio 128) against the torch reference: 130-token
    /// prefill pools one window with a 2-token remainder; decode runs to
    /// the next boundary at pos 255.
    #[test]
    fn compressor_plain_prefill_and_decode_match_reference() {
        use crate::model::layers::{Linear, RMSNorm};
        let pack = |v: &[f32], r: usize, c: usize| {
            let mut col_major = vec![0.0f32; v.len()];
            for i in 0..r {
                for j in 0..c {
                    col_major[j * r + i] = v[i * c + j];
                }
            }
            Tensor::from_f32(&col_major, vec![r, c]).unwrap()
        };
        let t = |v: &[f32], shape: Vec<usize>| Tensor::from_f32(v, shape).unwrap();
        let comp = Dsv4Compressor::new(
            128,
            4,
            2,
            8,
            Linear::new(pack(P_WKV, 8, 4), None).unwrap(),
            Linear::new(pack(P_WG, 8, 4), None).unwrap(),
            // torch [128, 4] row-major == GGUF [4, 128] column-major bytes.
            t(P_APE, vec![4, 128]),
            RMSNorm::new(t(P_NW, vec![4]), 1e-6).unwrap(),
            vec![0.5],
        )
        .unwrap();
        // Plain ratio-128: projected width 1 * 4.
        let mut st = Dsv4CompressorState::new(128, 4).unwrap();
        let backend = CpuBackend::new();
        let xs: Vec<Vec<f32>> = [
            P_IN_0, P_IN_1, P_IN_2, P_IN_3, P_IN_4, P_IN_5, P_IN_6, P_IN_7, P_IN_8, P_IN_9,
            P_IN_10, P_IN_11, P_IN_12, P_IN_13, P_IN_14, P_IN_15, P_IN_16, P_IN_17, P_IN_18,
            P_IN_19, P_IN_20, P_IN_21, P_IN_22, P_IN_23, P_IN_24, P_IN_25, P_IN_26, P_IN_27,
            P_IN_28, P_IN_29, P_IN_30, P_IN_31, P_IN_32, P_IN_33, P_IN_34, P_IN_35, P_IN_36,
            P_IN_37, P_IN_38, P_IN_39, P_IN_40, P_IN_41, P_IN_42, P_IN_43, P_IN_44, P_IN_45,
            P_IN_46, P_IN_47, P_IN_48, P_IN_49, P_IN_50, P_IN_51, P_IN_52, P_IN_53, P_IN_54,
            P_IN_55, P_IN_56, P_IN_57, P_IN_58, P_IN_59, P_IN_60, P_IN_61, P_IN_62, P_IN_63,
            P_IN_64, P_IN_65, P_IN_66, P_IN_67, P_IN_68, P_IN_69, P_IN_70, P_IN_71, P_IN_72,
            P_IN_73, P_IN_74, P_IN_75, P_IN_76, P_IN_77, P_IN_78, P_IN_79, P_IN_80, P_IN_81,
            P_IN_82, P_IN_83, P_IN_84, P_IN_85, P_IN_86, P_IN_87, P_IN_88, P_IN_89, P_IN_90,
            P_IN_91, P_IN_92, P_IN_93, P_IN_94, P_IN_95, P_IN_96, P_IN_97, P_IN_98, P_IN_99,
            P_IN_100, P_IN_101, P_IN_102, P_IN_103, P_IN_104, P_IN_105, P_IN_106, P_IN_107,
            P_IN_108, P_IN_109, P_IN_110, P_IN_111, P_IN_112, P_IN_113, P_IN_114, P_IN_115,
            P_IN_116, P_IN_117, P_IN_118, P_IN_119, P_IN_120, P_IN_121, P_IN_122, P_IN_123,
            P_IN_124, P_IN_125, P_IN_126, P_IN_127, P_IN_128, P_IN_129,
        ]
        .iter()
        .map(|v| v.to_vec())
        .collect();
        let pooled = comp.prefill(&xs, &mut st, &backend).unwrap();
        assert_eq!(pooled.len(), 1);
        assert_eq!(pooled[0].0, 0);
        for (i, (g, w)) in pooled[0].1.iter().zip(P_POOL_0.iter()).enumerate() {
            assert!((g - w).abs() < 1e-3, "pool dim {i}: got {g}, want {w}");
        }
        // Remainder state rows 0..2 hold tokens 128..129.
        for (i, (g, w)) in st.kv_state[..8].iter().zip(P_STATE_KV.iter()).enumerate() {
            assert!((g - w).abs() < 1e-3, "kv_state[{i}]: got {g}, want {w}");
        }
        // Score rows carry the ape bias from birth; unwritten rows stay
        // -inf, so compare with the same inf-tolerant check as the
        // overlap test.
        for (i, (g, w)) in st.score_state[..8]
            .iter()
            .zip(P_STATE_SC.iter())
            .enumerate()
        {
            if g.is_infinite() && w.is_infinite() {
                assert_eq!(g.signum(), w.signum());
            } else {
                assert!((g - w).abs() < 1e-3, "score_state[{i}]: got {g}, want {w}");
            }
        }
        // Decode to the next boundary: only pos 255 pools (slot 1).
        let dins: Vec<Vec<f32>> = [
            P_DIN_130, P_DIN_131, P_DIN_132, P_DIN_133, P_DIN_134, P_DIN_135, P_DIN_136, P_DIN_137,
            P_DIN_138, P_DIN_139, P_DIN_140, P_DIN_141, P_DIN_142, P_DIN_143, P_DIN_144, P_DIN_145,
            P_DIN_146, P_DIN_147, P_DIN_148, P_DIN_149, P_DIN_150, P_DIN_151, P_DIN_152, P_DIN_153,
            P_DIN_154, P_DIN_155, P_DIN_156, P_DIN_157, P_DIN_158, P_DIN_159, P_DIN_160, P_DIN_161,
            P_DIN_162, P_DIN_163, P_DIN_164, P_DIN_165, P_DIN_166, P_DIN_167, P_DIN_168, P_DIN_169,
            P_DIN_170, P_DIN_171, P_DIN_172, P_DIN_173, P_DIN_174, P_DIN_175, P_DIN_176, P_DIN_177,
            P_DIN_178, P_DIN_179, P_DIN_180, P_DIN_181, P_DIN_182, P_DIN_183, P_DIN_184, P_DIN_185,
            P_DIN_186, P_DIN_187, P_DIN_188, P_DIN_189, P_DIN_190, P_DIN_191, P_DIN_192, P_DIN_193,
            P_DIN_194, P_DIN_195, P_DIN_196, P_DIN_197, P_DIN_198, P_DIN_199, P_DIN_200, P_DIN_201,
            P_DIN_202, P_DIN_203, P_DIN_204, P_DIN_205, P_DIN_206, P_DIN_207, P_DIN_208, P_DIN_209,
            P_DIN_210, P_DIN_211, P_DIN_212, P_DIN_213, P_DIN_214, P_DIN_215, P_DIN_216, P_DIN_217,
            P_DIN_218, P_DIN_219, P_DIN_220, P_DIN_221, P_DIN_222, P_DIN_223, P_DIN_224, P_DIN_225,
            P_DIN_226, P_DIN_227, P_DIN_228, P_DIN_229, P_DIN_230, P_DIN_231, P_DIN_232, P_DIN_233,
            P_DIN_234, P_DIN_235, P_DIN_236, P_DIN_237, P_DIN_238, P_DIN_239, P_DIN_240, P_DIN_241,
            P_DIN_242, P_DIN_243, P_DIN_244, P_DIN_245, P_DIN_246, P_DIN_247, P_DIN_248, P_DIN_249,
            P_DIN_250, P_DIN_251, P_DIN_252, P_DIN_253, P_DIN_254, P_DIN_255,
        ]
        .iter()
        .map(|v| v.to_vec())
        .collect();
        for (k, pos) in (130..256).enumerate() {
            let r = comp.step(&dins[k], pos, &mut st, &backend).unwrap();
            if pos == 255 {
                let (slot, v) = r.expect("pos 255 must pool");
                assert_eq!(slot, 1);
                for (i, (g, w)) in v.iter().zip(P_STEP_255.iter()).enumerate() {
                    assert!((g - w).abs() < 1e-3, "step dim {i}: got {g}, want {w}");
                }
            } else {
                assert!(r.is_none(), "pos {pos} must not pool");
            }
        }
    }

    /// Overlap compressor (ratio 4) against the torch reference:    /// Overlap compressor (ratio 4) against the torch reference:
    /// prefill pools complete windows and seeds overlap/remainder state;
    /// decode steps pool at boundaries and carry state. Compares pools,
    /// `None`-ness of non-boundary steps, and the full final state.
    #[test]
    fn compressor_overlap_prefill_and_decode_match_reference() {
        use crate::model::layers::{Linear, RMSNorm};
        // GGUF column-major packer (see tiny_layer).
        let pack = |v: &[f32], r: usize, c: usize| {
            let mut col_major = vec![0.0f32; v.len()];
            for i in 0..r {
                for j in 0..c {
                    col_major[j * r + i] = v[i * c + j];
                }
            }
            Tensor::from_f32(&col_major, vec![r, c]).unwrap()
        };
        let t = |v: &[f32], shape: Vec<usize>| Tensor::from_f32(v, shape).unwrap();
        // NOTE: C_APE is torch [ratio, wide] row-major, whose byte
        // stream IS the GGUF [wide, ratio] column-major stream (torch
        // row j == GGUF column j), so it needs no transpose — unlike
        // the Linear weights, which pack() transposes.
        let comp = Dsv4Compressor::new(
            4,
            4,
            2,
            8,
            Linear::new(pack(C_WKV, 8, 8), None).unwrap(),
            Linear::new(pack(C_WG, 8, 8), None).unwrap(),
            t(C_APE, vec![8, 4]),
            RMSNorm::new(t(C_NW, vec![4]), 1e-6).unwrap(),
            vec![0.5],
        )
        .unwrap();
        // Overlap ratio-4: projected width 2 * 4.
        let mut st = Dsv4CompressorState::new(4, 8).unwrap();
        let backend = CpuBackend::new();
        let xs: Vec<Vec<f32>> = [
            C_IN_0, C_IN_1, C_IN_2, C_IN_3, C_IN_4, C_IN_5, C_IN_6, C_IN_7, C_IN_8, C_IN_9,
        ]
        .iter()
        .map(|v| v.to_vec())
        .collect();
        let pooled = comp.prefill(&xs, &mut st, &backend).unwrap();
        assert_eq!(pooled.len(), 2);
        for ((slot, v), want) in pooled.iter().zip([C_POOL_0, C_POOL_1]) {
            assert!(*slot < 2);
            for (i, (g, w)) in v.iter().zip(want.iter()).enumerate() {
                assert!((g - w).abs() < 1e-3, "pool dim {i}: got {g}, want {w}");
            }
        }
        // Decode continuation: only step 11 (completing tokens 8..11)
        // pools; the rest return None.
        let dins = [C_DIN_10, C_DIN_11, C_DIN_12, C_DIN_13];
        for (k, pos) in (10..14).enumerate() {
            let r = comp.step(dins[k], pos, &mut st, &backend).unwrap();
            if pos == 11 {
                let (slot, v) = r.expect("step 11 must pool");
                assert_eq!(slot, 2);
                for (i, (g, w)) in v.iter().zip(C_STEP_11.iter()).enumerate() {
                    assert!((g - w).abs() < 1e-3, "step dim {i}: got {g}, want {w}");
                }
            } else {
                assert!(r.is_none(), "step {pos} must not pool");
            }
        }
        // Full final state (overlap head + current window, kv and scores).
        for (i, (g, w)) in st.kv_state.iter().zip(C_STATE_KV.iter()).enumerate() {
            assert!((g - w).abs() < 1e-3, "kv_state[{i}]: got {g}, want {w}");
        }
        for (i, (g, w)) in st.score_state.iter().zip(C_STATE_SC.iter()).enumerate() {
            if g.is_infinite() && w.is_infinite() {
                assert_eq!(g.signum(), w.signum());
            } else {
                assert!((g - w).abs() < 1e-3, "score_state[{i}]: got {g}, want {w}");
            }
        }
    }

    /// Tiny CSA indexer: 1 head, 2-dim everything, identity projections,
    /// zero gate + ape (uniform pooling), no-op rope.
    ///
    /// Stepping tokens 0, 1, 2, ... from a fresh state is exactly what
    /// the reference prefill branch computes for the same prefix (same
    /// per-position ape indices, same window pooling, same overlap-head
    /// seeding from the last complete window) — see
    /// `sequential_steps_match_prefill_then_steps`. There is no separate
    /// "cold" regime: the first pool mixes the zero head in both paths,
    /// just like prefill group 0 mixes zeros.
    /// Sequential decode from position 0 computes exactly what the
    /// reference prefill branch computes for the same prefix: same
    /// per-position ape indices (`i % ratio` vs `start_pos % ratio`),
    /// same window pooling at the same boundaries, same overlap-head
    /// seeding from the last complete window's tail, same remainder
    /// state. Ten tokens prefilled plus two stepped must equal twelve
    /// stepped — pools (slot order and values) and full decode state.
    /// This is why the model driver needs no separate prefill path:
    /// token-major sequential driving IS prefill-equivalent, including
    /// the zero-head first pool (prefill group 0 mixes zeros too).
    #[test]
    fn sequential_steps_match_prefill_then_steps() {
        let lin = |w: &[f32], shape: Vec<usize>| {
            Linear::new(Tensor::from_f32(w, shape).unwrap(), None).unwrap()
        };
        let mk = || {
            Dsv4Compressor::new(
                4,
                2,
                2,
                2,
                lin(&[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0], vec![2, 4]),
                lin(&[0.0; 8], vec![2, 4]),
                Tensor::from_f32(&[0.0; 16], vec![4, 4]).unwrap(),
                RMSNorm::new(Tensor::from_f32(&[1.0, 1.0], vec![2]).unwrap(), 1e-6).unwrap(),
                vec![0.0],
            )
            .unwrap()
        };
        // Distinct per-token values so any index/offset slip changes pools.
        let xs: Vec<Vec<f32>> = (0..12)
            .map(|i| vec![i as f32 * 0.5 + 1.0, -(i as f32) * 0.25 - 0.5])
            .collect();
        let backend = CpuBackend::new();
        // Path A: prefill 10, then step 10..12.
        let a = mk();
        let mut sa = Dsv4CompressorState::new(4, 4).unwrap();
        let mut pools_a = a.prefill(&xs[..10], &mut sa, &backend).unwrap();
        for (k, pos) in (10..12).enumerate() {
            if let Some(p) = a.step(&xs[10 + k], pos, &mut sa, &backend).unwrap() {
                pools_a.push(p);
            }
        }
        // Path B: step 0..12 from fresh state.
        let b = mk();
        let mut sb = Dsv4CompressorState::new(4, 4).unwrap();
        let mut pools_b = Vec::new();
        for (pos, x) in xs.iter().enumerate() {
            if let Some(p) = b.step(x, pos, &mut sb, &backend).unwrap() {
                pools_b.push(p);
            }
        }
        assert_eq!(pools_a.len(), pools_b.len(), "same pool count");
        assert_eq!(pools_a.len(), 3, "windows [0..4), [4..8), [8..12)");
        for ((sa_slot, sa_v), (sb_slot, sb_v)) in pools_a.iter().zip(pools_b.iter()) {
            assert_eq!(sa_slot, sb_slot, "pool slot order");
            for (i, (&g, &w)) in sa_v.iter().zip(sb_v.iter()).enumerate() {
                assert!(
                    (g - w).abs() < 1e-5,
                    "pool {sa_slot} dim {i}: prefill {g} vs steps {w}"
                );
            }
        }
        for (i, (&g, &w)) in sa.kv_state.iter().zip(sb.kv_state.iter()).enumerate() {
            assert!(
                (g - w).abs() < 1e-5,
                "kv_state[{i}]: prefill {g} vs steps {w}"
            );
        }
        for (i, (&g, &w)) in sa.score_state.iter().zip(sb.score_state.iter()).enumerate() {
            if g.is_infinite() && w.is_infinite() {
                assert_eq!(g.signum(), w.signum());
            } else {
                assert!(
                    (g - w).abs() < 1e-5,
                    "score_state[{i}]: prefill {g} vs steps {w}"
                );
            }
        }
    }

    fn tiny_indexer() -> Dsv4Indexer {
        tiny_indexer_cfg(1, &[1.0, 1.0])
    }

    /// [`tiny_indexer`] with configurable top-k and `weights_proj`
    /// values (lets the clamp/zero-weight tests vary them).
    fn tiny_indexer_cfg(top_k: usize, proj: &[f32]) -> Dsv4Indexer {
        // GGUF [in, out] column-major: identity maps.
        let lin = |w: &[f32], shape: Vec<usize>| {
            Linear::new(Tensor::from_f32(w, shape).unwrap(), None).unwrap()
        };
        // wkv duplicates [a, b] into both halves ([a, b, a, b]); wgate is
        // zero so every score is its ape bias (zero) and pooling weights
        // are exactly uniform.
        let comp = Dsv4Compressor::new(
            4,
            2,
            2,
            2,
            lin(&[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0], vec![2, 4]),
            lin(&[0.0; 8], vec![2, 4]),
            Tensor::from_f32(&[0.0; 16], vec![4, 4]).unwrap(),
            RMSNorm::new(Tensor::from_f32(&[1.0, 1.0], vec![2]).unwrap(), 1e-6).unwrap(),
            vec![0.0],
        )
        .unwrap();
        Dsv4Indexer::new(
            1,
            2,
            top_k,
            2,
            lin(&[1.0, 0.0, 0.0, 1.0], vec![2, 2]),
            lin(proj, vec![2, 1]),
            comp,
            vec![0.0],
        )
        .unwrap()
    }

    /// Indexer top-k discriminates between pooled slots. Phase 0 (`[3, 0]`
    /// tokens) pools to `[0, 0]` — the first window pools against the
    /// zero-initialized overlap head, exactly like the reference prefill
    /// branch pools group 0 against zeros — while phase 1 (`[0, 2]`
    /// tokens) pools to `[1, 1]` (uniform column means over a real head,
    /// RMS-normalized). A query of `[0, 5]` scores 0 on slot 0 and
    /// positive on slot 1, so the selection must be `[1]`.
    /// Also pins the handoff (pooled vectors land in the indexer cache
    /// in slot order) and the empty-prefix behavior (no pools yet -> no
    /// selection).
    #[test]
    fn indexer_selects_the_matching_pooled_slot() {
        let idxr = tiny_indexer();
        let backend = CpuBackend::new();
        let mut st = Dsv4CompressorState::new(4, 4).unwrap();
        let mut cache = Tensor::zeros(vec![2, 2], DType::F32);
        // Phase 0: constant [3, 0] pools at pos 3 to RMSNorm([3, 0]).
        let x0 = vec![3.0, 0.0];
        for pos in 0..3 {
            let sel = idxr
                .select(&x0, &[0.0, 5.0], pos, &mut st, &mut cache, &backend)
                .unwrap();
            assert!(sel.is_empty(), "pos {pos}: nothing pooled yet");
        }
        let sel = idxr
            .select(&x0, &[0.0, 5.0], 3, &mut st, &mut cache, &backend)
            .unwrap();
        assert_eq!(sel, vec![0]);
        // Phase 1: constant [0, 2] pools at pos 7.
        let x1 = vec![0.0, 2.0];
        for pos in 4..7 {
            let sel = idxr
                .select(&x1, &[0.0, 5.0], pos, &mut st, &mut cache, &backend)
                .unwrap();
            assert_eq!(sel, vec![0], "pos {pos}: only slot 0 pooled");
        }
        let sel = idxr
            .select(&x1, &[0.0, 5.0], 7, &mut st, &mut cache, &backend)
            .unwrap();
        assert_eq!(sel, vec![1], "query [0, 5] must pick slot 1");
        // Handoff: slot 0 is the cold-start pool (zero head + zero
        // second halves); slot 1 is the uniform column means [2.5, 2.5]
        // RMS-normalized to [1, 1].
        let got = cache.as_f32().unwrap();
        for (i, (&g, &w)) in got.iter().zip([0.0, 0.0, 1.0, 1.0].iter()).enumerate() {
            assert!((g - w).abs() < 1e-4, "idx_cache[{i}]: got {g}, want {w}");
        }
    }

    /// Tiny HCA layer (hidden 4, 2 heads, head_dim 4, window 4) with an
    /// identity-ish Q/KV path and a uniform-pooling ratio-128
    /// compressor. `dense == true` builds the ratio-0 twin sharing every
    /// weight and rope table.
    fn tiny_hca_layer(dense: bool) -> (MlaV4Layer, MlaV4Cache) {
        tiny_hca_layer_with_ropes(dense, test_rope(10000.0), test_rope(10000.0))
    }

    /// [`tiny_hca_layer`] with explicit rope tables (lets the
    /// compress-table test split dense/compress thetas).
    fn tiny_hca_layer_with_ropes(
        dense: bool,
        dense_rope: MlaV4RopeParams,
        compress_rope: MlaV4RopeParams,
    ) -> (MlaV4Layer, MlaV4Cache) {
        let t = |v: &[f32], shape: Vec<usize>| Tensor::from_f32(v, shape).unwrap();
        // q_b duplicates x into both heads; kv is identity; O is identity.
        let qb = vec![
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let eye4: Vec<f32> = (0..16)
            .map(|i| if i % 5 == 0 { 1.0 } else { 0.0 })
            .collect();
        let m = MlaV4Config {
            num_heads: 2,
            q_lora_rank: 4,
            qk_nope_head_dim: 2,
            qk_rope_head_dim: 2,
            head_dim: 4,
            o_groups: 2,
            o_lora_rank: 2,
            window_size: 4,
            norm_eps: 1e-6,
            compress_ratio: if dense { 0 } else { 128 },
            indexer: None,
            dense_rope,
            compress_rope,
        };
        let comp = if dense {
            None
        } else {
            Some(
                Dsv4Compressor::new(
                    128,
                    4,
                    2,
                    4,
                    Linear::new(t(&eye4, vec![4, 4]), None).unwrap(),
                    Linear::new(t(&[0.0; 16], vec![4, 4]), None).unwrap(),
                    t(&[0.0; 4 * 128], vec![4, 128]),
                    RMSNorm::new(t(&[1.0; 4], vec![4]), 1e-6).unwrap(),
                    vec![0.0],
                )
                .unwrap(),
            )
        };
        let layer = MlaV4Layer::new(
            m,
            Linear::new(t(&eye4, vec![4, 4]), None).unwrap(),
            RMSNorm::new(t(&[1.0; 4], vec![4]), 1e-6).unwrap(),
            Linear::new(t(&qb, vec![4, 8]), None).unwrap(),
            Linear::new(t(&eye4, vec![4, 4]), None).unwrap(),
            RMSNorm::new(t(&[1.0; 4], vec![4]), 1e-6).unwrap(),
            t(&eye4, vec![4, 4]),
            Linear::new(t(&eye4, vec![4, 4]), None).unwrap(),
            vec![0.0, 0.0],
            comp,
            None,
        )
        .unwrap();
        let cache = MlaV4Cache::new(4, 4, if dense { 0 } else { 2 }, 0).unwrap();
        (layer, cache)
    }

    /// HCA boundary behavior: a ratio-128 layer matches its dense twin
    /// bit-for-bit while nothing has pooled, then diverges once the
    /// first window pools (pos 127) and the compressed key joins
    /// attention. Also pins the pool content (uniform mean of a constant
    /// stream, RMS-normalized, roped at slot position 0 = identity).
    #[test]
    fn hca_layer_matches_dense_until_first_pool_then_diverges() {
        let (layer, mut cache) = tiny_hca_layer(false);
        let (twin, mut twin_cache) = tiny_hca_layer(true);
        let backend = CpuBackend::new();
        let x = Tensor::from_f32(&[1.0, 1.0, 1.0, 1.0], vec![4]).unwrap();
        for pos in 0..130 {
            let mut out = Tensor::zeros(vec![4], DType::F32);
            layer
                .forward_decode(&x, &mut out, &mut cache, pos, &backend)
                .unwrap();
            let mut want = Tensor::zeros(vec![4], DType::F32);
            twin.forward_decode(&x, &mut want, &mut twin_cache, pos, &backend)
                .unwrap();
            let (g, w) = (out.as_f32().unwrap(), want.as_f32().unwrap());
            assert!(g.iter().all(|v| v.is_finite()), "pos {pos}: non-finite");
            let diff: f32 = g.iter().zip(w.iter()).map(|(&a, &b)| (a - b).abs()).sum();
            if pos < 127 {
                assert_eq!(cache.comp_len, 0, "pos {pos}: nothing pooled yet");
                assert!(
                    diff < 1e-7,
                    "pos {pos}: compress path inactive, must match dense (diff {diff})"
                );
            } else {
                assert_eq!(cache.comp_len, 1, "pos {pos}: first window pooled");
            }
        }
        // Uniform pool of a constant stream, RMS-normalized (rms == 1),
        // roped at window-start 0 (theta 0 = identity).
        let comp = cache.comp.as_f32().unwrap();
        for (i, &v) in comp[..4].iter().enumerate() {
            assert!((v - 1.0).abs() < 1e-4, "comp[{i}]: got {v}, want 1.0");
        }
        // Post-pool the compressed key joins: outputs must differ.
        // (Position 130 continues the sequence; 129 already decoded.)
        let mut out = Tensor::zeros(vec![4], DType::F32);
        layer
            .forward_decode(&x, &mut out, &mut cache, 130, &backend)
            .unwrap();
        let mut want = Tensor::zeros(vec![4], DType::F32);
        twin.forward_decode(&x, &mut want, &mut twin_cache, 130, &backend)
            .unwrap();
        let (g, w) = (out.as_f32().unwrap(), want.as_f32().unwrap());
        let diff: f32 = g.iter().zip(w.iter()).map(|(&a, &b)| (a - b).abs()).sum();
        assert!(
            diff > 1e-6,
            "pos 130: compressed key must move the output (diff {diff})"
        );
    }

    /// Compress layers rope at the compress table, not the dense one: a
    /// ratio-128 layer built with dense theta 10000 / compress theta
    /// 160000 (+YaRN) must carry the compress table, which must differ
    /// from the dense table — with the dense twin as control.
    ///
    /// Rope dim 4 (two table entries): at dim 2 every table is the
    /// single entry `base^0 == 1.0`, so the tables could never differ.
    #[test]
    fn compress_uses_compress_table_not_dense() {
        use crate::model::rope_yarn::{YarnParams, build_yarn_inv_freq};
        let t = |v: &[f32], shape: Vec<usize>| Tensor::from_f32(v, shape).unwrap();
        let eye4: Vec<f32> = (0..16)
            .map(|i| if i % 5 == 0 { 1.0 } else { 0.0 })
            .collect();
        let dense = test_rope(10000.0);
        let compress = MlaV4RopeParams {
            freq_base: 160000.0,
            factor: 16.0,
            orig_ctx: 65536.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        };
        let yarn_of = |p: MlaV4RopeParams| YarnParams {
            freq_base: p.freq_base,
            factor: p.factor,
            original_max_position_embeddings: p.orig_ctx,
            beta_fast: p.beta_fast,
            beta_slow: p.beta_slow,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        };
        let want_compress = build_yarn_inv_freq(4, &yarn_of(compress));
        let want_dense = build_yarn_inv_freq(4, &yarn_of(dense));
        // Sanity: the two tables really differ past entry 0
        // (`base^0 == 1.0` coincides by construction).
        assert!(
            (want_compress[1] - want_dense[1]).abs() > 1e-6,
            "test setup: tables must differ"
        );
        let mk = |ratio: u32| {
            let m = MlaV4Config {
                num_heads: 2,
                q_lora_rank: 4,
                qk_nope_head_dim: 4,
                qk_rope_head_dim: 4,
                head_dim: 8,
                o_groups: 2,
                o_lora_rank: 2,
                window_size: 4,
                norm_eps: 1e-6,
                compress_ratio: ratio,
                indexer: None,
                dense_rope: dense,
                compress_rope: compress,
            };
            let comp = if ratio == 0 {
                None
            } else {
                Some(
                    Dsv4Compressor::new(
                        128,
                        8,
                        4,
                        4,
                        Linear::new(t(&[0.1; 32], vec![4, 8]), None).unwrap(),
                        Linear::new(t(&[0.1; 32], vec![4, 8]), None).unwrap(),
                        t(&vec![0.0; 8 * 128], vec![8, 128]),
                        RMSNorm::new(t(&[1.0; 8], vec![8]), 1e-6).unwrap(),
                        want_compress.clone(),
                    )
                    .unwrap(),
                )
            };
            MlaV4Layer::new(
                m,
                Linear::new(t(&eye4, vec![4, 4]), None).unwrap(),
                RMSNorm::new(t(&[1.0; 4], vec![4]), 1e-6).unwrap(),
                Linear::new(t(&[0.1; 64], vec![4, 16]), None).unwrap(),
                Linear::new(t(&[0.1; 32], vec![4, 8]), None).unwrap(),
                RMSNorm::new(t(&[1.0; 8], vec![8]), 1e-6).unwrap(),
                t(&[0.0; 32], vec![8, 4]),
                Linear::new(t(&eye4, vec![4, 4]), None).unwrap(),
                vec![0.0, 0.0],
                comp,
                None,
            )
            .unwrap()
        };
        // Compress layer carries the compress table, not the dense one.
        let layer = mk(128);
        assert_eq!(layer.rope_inv_freq, want_compress);
        assert_ne!(layer.rope_inv_freq, want_dense);
        // Dense-twin control: same weights, ratio 0, carries dense.
        let twin = mk(0);
        assert_eq!(twin.rope_inv_freq, want_dense);
    }

    /// Tiny CSA layer (hidden 2, 1 head, head_dim 2, window 4) with a
    /// uniform-pooling ratio-4 compressor and a 1-head indexer.
    /// `dense == true` builds the ratio-0 twin sharing every weight and
    /// rope table.
    fn tiny_csa_layer(dense: bool) -> (MlaV4Layer, MlaV4Cache) {
        let t = |v: &[f32], shape: Vec<usize>| Tensor::from_f32(v, shape).unwrap();
        let eye2 = vec![1.0, 0.0, 0.0, 1.0];
        // wkv duplicates into both overlap halves; wgate/ape are zero.
        let dup = vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0];
        let mk_comp = || {
            Dsv4Compressor::new(
                4,
                2,
                2,
                2,
                Linear::new(t(&dup, vec![2, 4]), None).unwrap(),
                Linear::new(t(&[0.0; 8], vec![2, 4]), None).unwrap(),
                t(&[0.0; 16], vec![4, 4]),
                RMSNorm::new(t(&[1.0, 1.0], vec![2]), 1e-6).unwrap(),
                vec![0.0],
            )
            .unwrap()
        };
        let m = MlaV4Config {
            num_heads: 1,
            q_lora_rank: 2,
            qk_nope_head_dim: 0,
            qk_rope_head_dim: 2,
            head_dim: 2,
            o_groups: 1,
            o_lora_rank: 2,
            window_size: 4,
            norm_eps: 1e-6,
            compress_ratio: if dense { 0 } else { 4 },
            indexer: if dense {
                None
            } else {
                Some(MlaV4IndexerConfig {
                    n_heads: 1,
                    head_dim: 2,
                    top_k: 2,
                })
            },
            dense_rope: test_rope(10000.0),
            compress_rope: test_rope(10000.0),
        };
        let (comp, idxr) = if dense {
            (None, None)
        } else {
            (
                Some(mk_comp()),
                Some(
                    Dsv4Indexer::new(
                        1,
                        2,
                        2,
                        2,
                        Linear::new(t(&eye2, vec![2, 2]), None).unwrap(),
                        Linear::new(t(&[1.0, 1.0], vec![2, 1]), None).unwrap(),
                        mk_comp(),
                        vec![0.0],
                    )
                    .unwrap(),
                ),
            )
        };
        let layer = MlaV4Layer::new(
            m,
            Linear::new(t(&eye2, vec![2, 2]), None).unwrap(),
            RMSNorm::new(t(&[1.0, 1.0], vec![2]), 1e-6).unwrap(),
            Linear::new(t(&eye2, vec![2, 2]), None).unwrap(),
            Linear::new(t(&eye2, vec![2, 2]), None).unwrap(),
            RMSNorm::new(t(&[1.0, 1.0], vec![2]), 1e-6).unwrap(),
            t(&eye2, vec![2, 2]),
            Linear::new(t(&eye2, vec![2, 2]), None).unwrap(),
            vec![0.0],
            comp,
            idxr,
        )
        .unwrap();
        let cache =
            MlaV4Cache::new(4, 2, if dense { 0 } else { 3 }, if dense { 0 } else { 2 }).unwrap();
        (layer, cache)
    }

    /// CSA layer: matches its dense twin until the first pool (pos 3),
    /// then pools on every 4th token and keeps selecting. The cold-start
    /// slot 0 is `[0, 0]`; slot 1 is the uniform column means of phase 1
    /// (`[0, 2]` tokens over a real head), RMS-normalized to `[1, 1]`
    /// up to the head/tail mixing — asserted here through the layer
    /// cache rather than re-derived.
    #[test]
    fn csa_layer_pools_and_selects_on_schedule() {
        let (layer, mut cache) = tiny_csa_layer(false);
        let (twin, mut twin_cache) = tiny_csa_layer(true);
        let backend = CpuBackend::new();
        let x0 = Tensor::from_f32(&[3.0, 0.0], vec![2]).unwrap();
        let x1 = Tensor::from_f32(&[0.0, 2.0], vec![2]).unwrap();
        for pos in 0..8 {
            let x = if pos < 4 { &x0 } else { &x1 };
            let mut out = Tensor::zeros(vec![2], DType::F32);
            layer
                .forward_decode(x, &mut out, &mut cache, pos, &backend)
                .unwrap();
            let mut want = Tensor::zeros(vec![2], DType::F32);
            twin.forward_decode(x, &mut want, &mut twin_cache, pos, &backend)
                .unwrap();
            let (g, w) = (out.as_f32().unwrap(), want.as_f32().unwrap());
            assert!(g.iter().all(|v| v.is_finite()), "pos {pos}: non-finite");
            let want_len = if pos < 3 {
                0
            } else if pos < 7 {
                1
            } else {
                2
            };
            assert_eq!(cache.comp_len, want_len, "pos {pos}: pool schedule");
            if pos < 3 {
                let diff: f32 = g.iter().zip(w.iter()).map(|(&a, &b)| (a - b).abs()).sum();
                assert!(
                    diff < 1e-7,
                    "pos {pos}: pre-pool must match dense (diff {diff})"
                );
            }
        }
        // Slot 1 pooled over a real head: uniform column means [2.5, 2.5]
        // RMS-normalized. (Slot 0 is the cold-start pool; covered pins
        // its degenerate value in the indexer test.)
        let comp = cache.comp.as_f32().unwrap();
        for (i, &v) in comp[2..4].iter().enumerate() {
            assert!((v - 1.0).abs() < 1e-4, "comp slot 1 dim {i}: got {v}");
        }
        // Post-pool the compressed keys join: the output must diverge
        // from the dense twin (mirrors the HCA divergence check).
        let mut out = Tensor::zeros(vec![2], DType::F32);
        layer
            .forward_decode(&x1, &mut out, &mut cache, 8, &backend)
            .unwrap();
        let mut want = Tensor::zeros(vec![2], DType::F32);
        twin.forward_decode(&x1, &mut want, &mut twin_cache, 8, &backend)
            .unwrap();
        let (g, w) = (out.as_f32().unwrap(), want.as_f32().unwrap());
        let diff: f32 = g.iter().zip(w.iter()).map(|(&a, &b)| (a - b).abs()).sum();
        assert!(
            diff > 1e-6,
            "pos 8: compressed keys must move the output (diff {diff})"
        );
        // Selection membership on discriminating phases: a phase-1 query
        // (`[0, 5]`, positive only on the phase-1 slot) must rank slot 1
        // first — slot 0 is the cold-start pool and scores exactly 0.
        let idxr = layer.indexer.as_ref().unwrap();
        let sel = idxr
            .select(
                &[0.0, 2.0],
                &[0.0, 5.0],
                9,
                cache.idx_state.as_mut().unwrap(),
                &mut cache.idx_cache,
                &backend,
            )
            .unwrap();
        assert_eq!(sel, vec![1, 0], "phase-1 query must rank slot 1 first");
    }

    /// A pooled slot that does not extend `comp_len` is a caller bug:
    /// pre-seeding `comp_len` ahead of the pool boundary errors loudly
    /// instead of punching a hole in the attention set.
    #[test]
    fn compressed_slot_mismatch_is_an_error() {
        let (layer, mut cache) = tiny_csa_layer(false);
        let backend = CpuBackend::new();
        let x0 = Tensor::from_f32(&[3.0, 0.0], vec![2]).unwrap();
        for pos in 0..3 {
            let mut out = Tensor::zeros(vec![2], DType::F32);
            layer
                .forward_decode(&x0, &mut out, &mut cache, pos, &backend)
                .unwrap();
        }
        // Pos 3 pools slot 0; lie about the pooled prefix first.
        cache.comp_len = 7;
        let mut out = Tensor::zeros(vec![2], DType::F32);
        let err = layer
            .forward_decode(&x0, &mut out, &mut cache, 3, &backend)
            .unwrap_err();
        assert!(
            err.to_string().contains("pooled slot"),
            "unexpected error: {err}"
        );
    }

    /// A ratio-128 layer whose compressed region is too small overflows
    /// it at the second pool boundary instead of writing OOB. (A
    /// zero-slot region would abort even earlier — `as_f32` on an empty
    /// buffer trips the debug UB checks — so the smallest meaningful
    /// overflow is one slot holding the first pool.)
    #[test]
    fn compressed_rows_overflow_is_an_error() {
        let (layer, _) = tiny_hca_layer(false);
        // One slot: the first pool (pos 127) fits, the second (pos 255)
        // does not.
        let mut cache = MlaV4Cache::new(4, 4, 1, 0).unwrap();
        let backend = CpuBackend::new();
        let x = Tensor::from_f32(&[1.0, 1.0, 1.0, 1.0], vec![4]).unwrap();
        for pos in 0..255 {
            let mut out = Tensor::zeros(vec![4], DType::F32);
            layer
                .forward_decode(&x, &mut out, &mut cache, pos, &backend)
                .unwrap();
        }
        assert_eq!(cache.comp_len, 1);
        // Pos 255 pools slot 1 into a one-row region.
        let mut out = Tensor::zeros(vec![4], DType::F32);
        let err = layer
            .forward_decode(&x, &mut out, &mut cache, 255, &backend)
            .unwrap_err();
        assert!(
            err.to_string().contains("exceeds comp rows"),
            "unexpected error: {err}"
        );
    }

    /// An indexer selection past the pooled prefix errors instead of
    /// reading unpooled (zero) rows into attention.
    #[test]
    fn indexer_selection_beyond_pooled_is_an_error() {
        let (layer, mut cache) = tiny_csa_layer(false);
        let backend = CpuBackend::new();
        let x0 = Tensor::from_f32(&[3.0, 0.0], vec![2]).unwrap();
        let x1 = Tensor::from_f32(&[0.0, 2.0], vec![2]).unwrap();
        for pos in 0..8 {
            let x = if pos < 4 { &x0 } else { &x1 };
            let mut out = Tensor::zeros(vec![2], DType::F32);
            layer
                .forward_decode(x, &mut out, &mut cache, pos, &backend)
                .unwrap();
        }
        assert_eq!(cache.comp_len, 2);
        // Rewind the pooled prefix: the indexer still sees 2 pooled
        // slots at pos 8 and selects slot 1 past the prefix.
        cache.comp_len = 1;
        let mut out = Tensor::zeros(vec![2], DType::F32);
        let err = layer
            .forward_decode(&x1, &mut out, &mut cache, 8, &backend)
            .unwrap_err();
        assert!(
            err.to_string().contains("beyond pooled"),
            "unexpected error: {err}"
        );
    }

    /// `top_k` clamps to the pooled prefix: top-4 over 1 pooled slot
    /// selects exactly that slot.
    #[test]
    fn indexer_topk_clamps_to_pooled() {
        let idxr = tiny_indexer_cfg(4, &[1.0, 1.0]);
        let backend = CpuBackend::new();
        let mut st = Dsv4CompressorState::new(4, 4).unwrap();
        let mut cache = Tensor::zeros(vec![2, 2], DType::F32);
        let x0 = vec![3.0, 0.0];
        for pos in 0..3 {
            let sel = idxr
                .select(&x0, &[0.0, 5.0], pos, &mut st, &mut cache, &backend)
                .unwrap();
            assert!(sel.is_empty(), "pos {pos}: nothing pooled yet");
        }
        let sel = idxr
            .select(&x0, &[0.0, 5.0], 3, &mut st, &mut cache, &backend)
            .unwrap();
        assert_eq!(sel, vec![0], "top_k=4 over 1 pooled slot clamps to [0]");
    }

    /// Zero head weights score every slot 0: selection is the stable
    /// index order regardless of query direction (the `wh == 0` fast
    /// path skips accumulation without changing the result).
    #[test]
    fn indexer_zero_weight_heads_select_in_index_order() {
        let idxr = tiny_indexer_cfg(1, &[0.0, 0.0]);
        let backend = CpuBackend::new();
        let mut st = Dsv4CompressorState::new(4, 4).unwrap();
        let mut cache = Tensor::zeros(vec![2, 2], DType::F32);
        let x0 = vec![3.0, 0.0];
        let x1 = vec![0.0, 2.0];
        for pos in 0..4 {
            idxr.select(&x0, &[0.0, 5.0], pos, &mut st, &mut cache, &backend)
                .unwrap();
        }
        for pos in 4..7 {
            idxr.select(&x1, &[0.0, 5.0], pos, &mut st, &mut cache, &backend)
                .unwrap();
        }
        // Two slots pooled; every score is 0, so top-1 is slot 0 for
        // either query direction.
        let sel = idxr
            .select(&x1, &[0.0, 5.0], 7, &mut st, &mut cache, &backend)
            .unwrap();
        assert_eq!(sel, vec![0], "zero weights must select slot 0");
        let sel = idxr
            .select(&x1, &[5.0, 0.0], 8, &mut st, &mut cache, &backend)
            .unwrap();
        assert_eq!(sel, vec![0], "zero weights must select slot 0");
    }

    /// A one-row indexer cache overflows at the second pool boundary
    /// instead of writing OOB.
    #[test]
    fn indexer_cache_slot_overflow_is_an_error() {
        let idxr = tiny_indexer();
        let backend = CpuBackend::new();
        let mut st = Dsv4CompressorState::new(4, 4).unwrap();
        let mut cache = Tensor::zeros(vec![1, 2], DType::F32);
        let x0 = vec![3.0, 0.0];
        let x1 = vec![0.0, 2.0];
        for pos in 0..7 {
            let x = if pos < 4 { &x0 } else { &x1 };
            idxr.select(x, &[0.0, 5.0], pos, &mut st, &mut cache, &backend)
                .unwrap();
        }
        // Pos 7 pools slot 1 into a one-row cache.
        let err = idxr
            .select(&x1, &[0.0, 5.0], 7, &mut st, &mut cache, &backend)
            .unwrap_err();
        assert!(
            err.to_string().contains("exceeds cache rows"),
            "unexpected error: {err}"
        );
    }

    /// Compressed-region sizing: `max_seq_len / ratio + 1` slots on the
    /// main region plus the indexer's private region; zero-slot on dense.
    #[test]
    fn v4_cache_sizes_compressed_region() {
        // Ratio 4 over 512 tokens: 128 pooled + 1.
        let csa = MlaV4Cache::new(128, 512, 129, 128).unwrap();
        assert_eq!(csa.ring.shape(), &[128, 512]);
        assert_eq!(csa.comp.shape(), &[129, 512]);
        assert_eq!(csa.idx_cache.shape(), &[129, 128]);
        assert_eq!(csa.len, 0);
        assert_eq!(csa.comp_len, 0);
        // Ratio 128 over 512 tokens: 4 pooled + 1; no indexer region.
        let hca = MlaV4Cache::new(128, 512, 5, 0).unwrap();
        assert_eq!(hca.comp.shape(), &[5, 512]);
        assert_eq!(hca.idx_cache.shape(), &[5, 0]);
        // Dense: zero-slot everywhere past the ring.
        let dense = MlaV4Cache::new(128, 512, 0, 0).unwrap();
        assert_eq!(dense.comp.shape(), &[0, 512]);
        assert_eq!(dense.idx_cache.shape(), &[0, 0]);
    }

    /// `reset` drops both compressor states and rewinds the counters, so
    /// a re-decoded prefix reproduces its outputs bit-for-bit.
    #[test]
    fn reset_drops_compressor_states() {
        let (layer, mut cache) = tiny_hca_layer(false);
        let backend = CpuBackend::new();
        let x = Tensor::from_f32(&[1.0, 1.0, 1.0, 1.0], vec![4]).unwrap();
        let mut first: Vec<Vec<f32>> = Vec::new();
        for pos in 0..128 {
            let mut out = Tensor::zeros(vec![4], DType::F32);
            layer
                .forward_decode(&x, &mut out, &mut cache, pos, &backend)
                .unwrap();
            if pos < 3 {
                first.push(out.as_f32().unwrap().to_vec());
            }
        }
        assert_eq!(cache.comp_len, 1);
        assert!(cache.comp_state.is_some());
        cache.reset();
        assert_eq!(cache.len, 0);
        assert_eq!(cache.comp_len, 0);
        assert!(cache.comp_state.is_none());
        assert!(cache.idx_state.is_none());
        for (pos, want) in first.iter().enumerate() {
            let mut out = Tensor::zeros(vec![4], DType::F32);
            layer
                .forward_decode(&x, &mut out, &mut cache, pos, &backend)
                .unwrap();
            assert_eq!(out.as_f32().unwrap(), want.as_slice());
        }
    }

    /// Compressor state construction rejects bad ratios and a zero
    /// projected width; happy paths size `coff * ratio * wide` with the
    /// score rows seeded to `-inf` (unwritten rows contribute nothing).
    #[test]
    fn compressor_state_rejects_bad_geometry() {
        for bad_ratio in [0, 1, 3, 5, 127, 129] {
            assert!(
                Dsv4CompressorState::new(bad_ratio, 8).is_err(),
                "ratio {bad_ratio} must be rejected"
            );
        }
        assert!(Dsv4CompressorState::new(4, 0).is_err());
        assert!(Dsv4CompressorState::new(128, 0).is_err());
        // Overlap ratio 4: coff 2.
        let st = Dsv4CompressorState::new(4, 8).unwrap();
        assert_eq!(st.kv_state.len(), 2 * 4 * 8);
        assert_eq!(st.score_state.len(), 2 * 4 * 8);
        assert!(st.kv_state.iter().all(|&v| v == 0.0));
        assert!(st.score_state.iter().all(|&s| s == f32::NEG_INFINITY));
        // Plain ratio 128: coff 1.
        let st = Dsv4CompressorState::new(128, 4).unwrap();
        assert_eq!(st.kv_state.len(), 128 * 4);
        assert_eq!(st.score_state.len(), 128 * 4);
        assert!(st.score_state.iter().all(|&s| s == f32::NEG_INFINITY));
    }

    /// Constructor rejects mismatched geometry loudly (never panics on
    /// untrusted metadata): bad sinks len, indivisible heads/groups,
    /// wrong `output_a` shape, and zero window/groups/head_dim.
    #[test]
    fn constructor_rejects_bad_geometry() {
        let (good, _) = tiny_layer();
        let cfg = good.mla;
        let t = |v: &[f32], shape: Vec<usize>| Tensor::from_f32(v, shape).unwrap();
        let lin = |r: usize, c: usize| Linear::new(t(&vec![0.0; r * c], vec![r, c]), None).unwrap();
        let norm = |n: usize| RMSNorm::new(t(&vec![1.0; n], vec![n]), 1e-6).unwrap();
        let good_oa = t(W_OA, vec![4, 4]);
        // Sinks length must equal head count.
        assert!(
            MlaV4Layer::new(
                cfg,
                lin(8, 4),
                norm(4),
                lin(4, 8),
                lin(8, 4),
                norm(4),
                good_oa.clone(),
                lin(4, 8),
                vec![0.0],
                None,
                None
            )
            .unwrap_err()
            .to_string()
            .contains("attn_sinks")
        );
        // Heads must split evenly over groups.
        let mut bad_groups = cfg;
        bad_groups.num_heads = 3;
        assert!(
            MlaV4Layer::new(
                bad_groups,
                lin(8, 4),
                norm(4),
                lin(4, 12),
                lin(8, 4),
                norm(4),
                good_oa.clone(),
                lin(4, 8),
                vec![0.0; 3],
                None,
                None
            )
            .unwrap_err()
            .to_string()
            .contains("not divisible")
        );
        // output_a must be [group_in, groups * o_lora_rank] ([4,4]
        // here); a [4,2] imposter must fail naming attn_output_a.
        assert!(
            MlaV4Layer::new(
                cfg,
                lin(8, 4),
                norm(4),
                lin(4, 8),
                lin(8, 4),
                norm(4),
                t(&[0.0; 8], vec![4, 2]),
                lin(2, 8),
                vec![0.0, 0.0],
                None,
                None
            )
            .unwrap_err()
            .to_string()
            .contains("attn_output_a")
        );
        // Zero window/groups/head_dim rejected, not divided by later.
        let mut bad_win = cfg;
        bad_win.window_size = 0;
        let mut bad_groups0 = cfg;
        bad_groups0.o_groups = 0;
        let mut bad_hd = cfg;
        bad_hd.head_dim = 0;
        for bad in [bad_win, bad_groups0, bad_hd] {
            assert!(
                MlaV4Layer::new(
                    bad,
                    lin(8, 4),
                    norm(4),
                    lin(4, 8),
                    lin(8, 4),
                    norm(4),
                    good_oa.clone(),
                    lin(4, 8),
                    vec![0.0, 0.0],
                    None,
                    None
                )
                .is_err()
            );
        }
        // Cache validates too.
        assert!(MlaV4Cache::new(0, 4, 0, 0).is_err());
        assert!(MlaV4Cache::new(4, 0, 0, 0).is_err());
    }

    /// Sinks only enter the denominator: with a huge sink the output
    /// collapses toward zero; with -inf sink it equals plain softmax.
    /// Single-position cache makes the softmax weight exactly 1.
    #[test]
    fn sink_absorbs_attention_mass() {
        let (mut layer, mut cache) = tiny_layer();
        let backend = CpuBackend::new();
        let x = Tensor::from_f32(IN_0, vec![8]).unwrap();
        let mut out = Tensor::zeros(vec![8], DType::F32);
        layer
            .forward_decode(&x, &mut out, &mut cache, 0, &backend)
            .unwrap();
        let base = out.as_f32().unwrap().to_vec();

        layer.sinks = vec![50.0, 50.0];
        let mut cache2 = MlaV4Cache::new(4, 4, 0, 0).unwrap();
        let mut out2 = Tensor::zeros(vec![8], DType::F32);
        layer
            .forward_decode(&x, &mut out2, &mut cache2, 0, &backend)
            .unwrap();
        for (b, s) in base.iter().zip(out2.as_f32().unwrap().iter()) {
            assert!(
                s.abs() < b.abs() * 1e-3 + 1e-6,
                "huge sink must absorb mass: base {b}, sunk {s}"
            );
        }

        // A -inf sink is a no-op: exp(-inf) adds nothing to the
        // denominator, so with a single slot the attention weight is
        // EXACTLY 1.0 and o_h == kv for both heads. Recompute the grouped
        // O projection by hand (plain loops over the W_OA/W_OB constants,
        // no backend calls) for an independent check of the whole tail.
        layer.sinks = vec![f32::NEG_INFINITY, f32::NEG_INFINITY];
        let mut cache3 = MlaV4Cache::new(4, 4, 0, 0).unwrap();
        let mut out3 = Tensor::zeros(vec![8], DType::F32);
        layer
            .forward_decode(&x, &mut out3, &mut cache3, 0, &backend)
            .unwrap();
        let kv = cache3.ring.as_f32().unwrap()[..4].to_vec();
        // Group g takes head g's copy of kv through W_OA's column block.
        // (The W_* constants are row-major; the layer packs them
        // column-major in `tiny_layer`, so index accordingly here.)
        let mut low = Vec::new();
        for g in 0..2 {
            let block: Vec<f32> = (0..2)
                .map(|j| {
                    let col = g * 2 + j;
                    (0..4).map(|i| kv[i] * W_OA[i * 4 + col]).sum::<f32>()
                })
                .collect();
            low.extend(block);
        }
        let want: Vec<f32> = (0..8)
            .map(|j| (0..4).map(|i| low[i] * W_OB[i * 8 + j]).sum())
            .collect();
        let got = out3.as_f32().unwrap();
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!((g - w).abs() < 1e-4, "dim {i}: got {g}, want {w}");
        }
        // -inf sink output must also be finite and nonzero (mass goes to
        // the single slot, not into the void).
        let total: f32 = got.iter().map(|v| v.abs()).sum();
        assert!(total > 1e-3, "sink -inf must not zero the output");
    }
}
