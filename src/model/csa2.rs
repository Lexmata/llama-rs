//! CSA2 attention for DeepSeek-V4.1 (CPU decode path).
//!
//! Reference: `Compressor` / `Indexer` / `Attention` / `select_candidate_blocks`
//! / `apply_rotary_emb` / `get_window_topk_idxs` / `SharedAttentionRuntime` in
//! the V4.1 `inference_model.py` (batch 1, text-only). Three deliberate
//! divergences, all shared with the V4 sibling (`mla_v4.rs`):
//! - The FP8/FP4 activation-quantization simulations (`act_quant`,
//!   `fp4_act_quant`) are NOT reproduced: upstream llama.cpp (the parity
//!   target) omits them too.
//! - The indexer's Hadamard `rotate_activation` is omitted alongside the FP4
//!   sim it feeds: rotation is orthogonal, so with the sim skipped the scores
//!   are exact without it (up to fp rounding).
//! - There is NO `ape` positional bias anywhere: V4.1 compressors carry no
//!   `attn_compressor_ape` tensor (unlike V4's `Dsv4Compressor`).
//!
//! ```text
//!   ratio 1 (Reuse):  latent = norm(wkv(x))                       every token
//!   ratio 2:          (kv, sc) = (wkv(x), wgate(x)); state[slot] = …
//!                     on (pos+1)%2==0: pool Σ softmax(sc)·kv → norm → caller
//!                     ropes at pos+1-ratio with the compress table
//!   window:           ring of `win` slots, oldest-first, rope trailing-64
//!                     (rope_head_dim) at write
//!   indexer:          q = rope(wq_b(qr)); k = rope(knorm(wk(latent))) into
//!                     shared index_k; scores relu(q·k) weighted by
//!                     proj(x)·(hd^-0.5·nh^-0.5); candidate mask from the
//!                     source layer (block-max, pin newest, topk blocks);
//!                     top-k sorted into position order + window offset
//!   attend:           softmax(q·k·hd^-0.5) with per-head sink, values == keys;
//!                     caller inverse-ropes the trailing-64 of the output
//!   grouped-O:        per group o_g @ A_g (block-diagonal), concat, wo_b
//! ```
//!
//! Decode-only: every entry point here advances one token at an absolute
//! `pos` with strictly sequential driving (`pos` must follow `pos - 1`; the
//! model loop in Task 5 guarantees it). Prefill batching is Task 5's
//! problem and will reuse these same kernels per position.

use crate::backend::Backend;
use crate::model::error::{ModelError, ModelResult};
use crate::model::layers::{Linear, RMSNorm};
use crate::tensor::{DType, Tensor, TensorStorage};

// =============================================================================
// RoPE (interleaved pairs + inverse, same convention as `mla_v4.rs`)
// =============================================================================

/// Rotate `half` interleaved pairs at `dst[base..base + 2 * half]` by
/// `pos * inv_freq` (`inverse` conjugates for de-rotation). Matches the
/// reference `apply_rotary_emb` (`view_as_complex(unflatten(-1, (-1, 2)))`).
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

/// Rotate the trailing `rope_dim` of one `head_dim`-wide vector in place
/// (interleaved adjacent pairs; `inverse` conjugates for de-rotation).
///
/// `inv_freq` is the caller's YaRN/plain table (`rope_dim / 2` entries);
/// this module never builds tables, it only applies them. Used for window
/// writes, pooled compressor vectors, indexer queries/keys, and the
/// attention-output derotation.
pub fn csa2_rope_in_place(
    v: &mut [f32],
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    inv_freq: &[f32],
    inverse: bool,
) -> ModelResult<()> {
    if rope_dim > head_dim {
        return Err(ModelError::ConfigError(format!(
            "csa2 rope: rope_dim {rope_dim} exceeds head_dim {head_dim}"
        )));
    }
    if v.len() != head_dim {
        return Err(ModelError::ConfigError(format!(
            "csa2 rope: vector len {} != head_dim {head_dim}",
            v.len()
        )));
    }
    if inv_freq.len() * 2 != rope_dim {
        return Err(ModelError::ConfigError(format!(
            "csa2 rope: table {} entries != rope_dim {rope_dim} / 2",
            inv_freq.len()
        )));
    }
    if rope_dim % 2 == 1 {
        return Err(ModelError::ConfigError(format!(
            "csa2 rope: rope_dim {rope_dim} must be even (interleaved pairs)"
        )));
    }
    rope_pair(
        v,
        head_dim - rope_dim,
        rope_dim / 2,
        pos as f32,
        inv_freq,
        inverse,
    );
    Ok(())
}

// =============================================================================
// Sparse attention with sinks (`sparse_attn` without the index gather)
// =============================================================================

/// Sparse softmax-with-sink over `keys` (window slots + compressed slots
/// concatenated; order is irrelevant, attention sums).
///
/// `q` is heads-major (`[n_heads * head_dim]`), `sinks` has one scalar per
/// head, `scale` is `head_dim^-0.5`. Keys double as values (the shared
/// latent serves as both, exactly like the reference `sparse_attn(q, kv,
/// ...)` with a single KV tensor). Returns `o[h][d]`, heads-major.
///
/// The caller inverse-ropes the trailing `rope_dim` of every head afterwards
/// (reference: `apply_rotary_emb(o[..., -rd:], freqs, inverse=True)`).
///
/// Shape violations are pinpointed `assert!`s, not `Result`s: the signature
/// is the Task 3 contract (`-> Vec<f32>`), and a mismatched caller buffer is
/// a programming bug, never a runtime condition. Shapes are validated by
/// the callers and the builder before any token flows (`V41SeqPrep::prepare`
/// checks the router/bias/sink geometry, layer construction checks the
/// projections), so tripping one of these means the caller mis-sliced, not
/// that the checkpoint is bad — do NOT widen the signature to `Result` to
/// "handle" them.
pub fn csa2_attend(q: &[f32], keys: &[&[f32]], sinks: &[f32], scale: f32) -> Vec<f32> {
    let n_heads = sinks.len();
    assert!(n_heads > 0, "csa2_attend: need at least one head");
    assert!(
        !keys.is_empty(),
        "csa2_attend: need at least one key (the window always holds the current token)"
    );
    let head_dim = keys[0].len();
    assert!(head_dim > 0, "csa2_attend: keys must be nonempty vectors");
    assert_eq!(
        q.len(),
        n_heads * head_dim,
        "csa2_attend: q len {} != {n_heads} heads x {head_dim}",
        q.len()
    );
    for (i, k) in keys.iter().enumerate() {
        assert_eq!(
            k.len(),
            head_dim,
            "csa2_attend: key {i} len {} != head_dim {head_dim}",
            k.len()
        );
    }

    let mut o = vec![0.0f32; n_heads * head_dim];
    let mut slot_scores = vec![0.0f32; keys.len()];
    for h in 0..n_heads {
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let mut max = f32::NEG_INFINITY;
        for (sc, &kv_s) in slot_scores.iter_mut().zip(keys.iter()) {
            let score: f32 = qh
                .iter()
                .zip(kv_s.iter())
                .map(|(&a, &b)| a * b)
                .sum::<f32>()
                * scale;
            if score > max {
                max = score;
            }
            *sc = score;
        }
        // The sink absorbs attention mass through the denominator only —
        // it has no value vector (`exp(sink)` joins the normalizer).
        let mut denom = (sinks[h] - max).exp();
        let mut acc = vec![0.0f32; head_dim];
        for (sc, &kv_s) in slot_scores.iter().zip(keys.iter()) {
            let w = (sc - max).exp();
            denom += w;
            for (a, &v) in acc.iter_mut().zip(kv_s.iter()) {
                *a += w * v;
            }
        }
        let inv = denom.recip();
        let oh = &mut o[h * head_dim..(h + 1) * head_dim];
        for (d, &a) in oh.iter_mut().zip(acc.iter()) {
            *d = a * inv;
        }
    }
    // A non-finite output (inf - inf weights, overflowed exp) must fail
    // loudly at the source, never flow into the O projection as garbage.
    assert!(
        o.iter().all(|v| v.is_finite()),
        "csa2_attend: non-finite output (check sinks/scale for inf)"
    );
    o
}

// =============================================================================
// Compressor (ratio 1 = plain projection, ratio 2 = gated pooling)
// =============================================================================

/// Gated-pooling KV compressor: pools `ratio` consecutive tokens into one
/// latent via learned per-position softmax weights.
///
/// Reference: `Compressor` in `inference_model.py`. Ratio 1 is a plain
/// projection (`norm(wkv(x))`, no gate, no state); ratio 2 writes
/// `(wkv(x), wgate(x))` rows into the decode state and pools on
/// `(pos + 1) % ratio == 0` via per-column softmax. The pooled vector is
/// returned UNROPED — the caller ropes it at `pos + 1 - ratio` with the
/// compress table (the indexer needs the unrotated form first).
#[derive(Debug)]
pub struct Csa2Compressor {
    /// Compression ratio: 1 (Reuse-group) or 2 (compressing layer).
    pub ratio: usize,
    /// Compressed vector dim (`head_dim`, 512).
    pub head_dim: usize,
    /// KV projection `[hidden, head_dim]` (`attn_compressor_kv`).
    pub wkv: Linear,
    /// Gate projection `[hidden, head_dim]` (`attn_compressor_gate`).
    /// `Some` exactly when `ratio > 1`.
    pub wgate: Option<Linear>,
    /// Output norm over `head_dim` (`attn_compressor_norm`).
    pub norm: RMSNorm,
}

/// Decode state for one [`Csa2Compressor`]: the current group's
/// `(kv, score)` rows (`[ratio, head_dim]`, row-major).
///
/// Split out of the compressor itself so the weights can live on the
/// (immutable) layer while the state lives on the (mutable) per-sequence
/// cache — the same weights/state split `mla_v4.rs` uses, and required by
/// the `Model::forward(&self, ..)` signature. Ratio-1 layers never touch
/// the state (there is no gate and nothing to pool).
#[derive(Debug, Clone)]
pub struct Csa2CompressorState {
    /// Decode KV rows.
    pub kv_state: Vec<f32>,
    /// Decode score rows. Unwritten rows stay `-inf` (they must contribute
    /// nothing), matching the reference init.
    pub score_state: Vec<f32>,
}

impl Csa2CompressorState {
    /// `ratio` is 1 (empty state: unused) or 2 (`[ratio, head_dim]` rows);
    /// `head_dim` is the projected width.
    pub fn new(ratio: usize, head_dim: usize) -> ModelResult<Self> {
        if ratio != 1 && ratio != 2 {
            return Err(ModelError::ConfigError(format!(
                "compressor state ratio {ratio} (expected 1 or 2)"
            )));
        }
        if head_dim == 0 {
            return Err(ModelError::ConfigError(
                "compressor state needs a nonzero head_dim".into(),
            ));
        }
        if ratio == 1 {
            return Ok(Self {
                kv_state: Vec::new(),
                score_state: Vec::new(),
            });
        }
        let len = ratio.checked_mul(head_dim).ok_or_else(|| {
            ModelError::ConfigError("compressor state length overflows usize".into())
        })?;
        Ok(Self {
            kv_state: vec![0.0; len],
            score_state: vec![f32::NEG_INFINITY; len],
        })
    }
}

impl Csa2Compressor {
    /// Build from loaded weights, validating geometry. `wgate` must be
    /// present exactly when `ratio > 1` (the reference builds `wgate` iff
    /// `compress_ratio > 1`).
    pub fn new(
        ratio: usize,
        head_dim: usize,
        wkv: Linear,
        wgate: Option<Linear>,
        norm: RMSNorm,
    ) -> ModelResult<Self> {
        if ratio != 1 && ratio != 2 {
            return Err(ModelError::ConfigError(format!(
                "compressor ratio {ratio} (expected 1 or 2)"
            )));
        }
        if head_dim == 0 {
            return Err(ModelError::ConfigError(
                "compressor needs a nonzero head_dim".into(),
            ));
        }
        let hidden = wkv.in_features;
        if wkv.weight.shape() != [hidden, head_dim] {
            return Err(ModelError::ConfigError(format!(
                "compressor wkv shape {:?} != [{hidden}, {head_dim}]",
                wkv.weight.shape()
            )));
        }
        if (ratio > 1) != wgate.is_some() {
            return Err(ModelError::ConfigError(format!(
                "compressor gate must be present exactly when ratio > 1 (ratio {ratio})"
            )));
        }
        if let Some(ref g) = wgate
            && g.weight.shape() != [hidden, head_dim]
        {
            return Err(ModelError::ConfigError(format!(
                "compressor wgate shape {:?} != [{hidden}, {head_dim}]",
                g.weight.shape()
            )));
        }
        if norm.weight.shape() != [head_dim] {
            return Err(ModelError::ConfigError(format!(
                "compressor norm len {} != head_dim {head_dim}",
                norm.weight.shape()[0]
            )));
        }
        Ok(Self {
            ratio,
            head_dim,
            wkv,
            wgate,
            norm,
        })
    }

    /// Single decode step for token `x` at absolute `pos`.
    ///
    /// Returns `(global_slot, unroped_vector)` when a group completes —
    /// every token for ratio 1 (`slot == pos`), every `ratio`-th token for
    /// ratio 2 (`slot == pos / ratio`) — else `None`. The caller ropes the
    /// vector at `pos + 1 - ratio` with the compress table before filing it
    /// into the shared compressed region.
    pub fn step(
        &self,
        x: &[f32],
        pos: usize,
        state: &mut Csa2CompressorState,
        backend: &dyn Backend,
    ) -> ModelResult<Option<(usize, Vec<f32>)>> {
        let d = self.head_dim;
        let x_t = Tensor::from_f32(x, vec![x.len()])?;
        let mut kv_t = Tensor::zeros(vec![d], DType::F32);
        self.wkv
            .forward(&x_t, &mut kv_t, backend)
            .map_err(ModelError::Backend)?;
        if self.ratio == 1 {
            // Plain projection: no gate, no state, one latent per token.
            let mut n_t = Tensor::zeros(vec![d], DType::F32);
            self.norm
                .forward(&kv_t, &mut n_t, backend)
                .map_err(ModelError::Backend)?;
            return Ok(Some((pos, n_t.as_f32()?.to_vec())));
        }
        let gate = self.wgate.as_ref().ok_or_else(|| {
            ModelError::ConfigError(format!(
                "compressor ratio {} carries no gate weights",
                self.ratio
            ))
        })?;
        let mut sc_t = Tensor::zeros(vec![d], DType::F32);
        gate.forward(&x_t, &mut sc_t, backend)
            .map_err(ModelError::Backend)?;
        let kv = kv_t.as_f32()?;
        let sc = sc_t.as_f32()?;
        let ratio = self.ratio;
        if state.kv_state.len() != ratio * d || state.score_state.len() != ratio * d {
            return Err(ModelError::ConfigError(format!(
                "compressor state len {} != ratio {ratio} x head_dim {d}",
                state.kv_state.len()
            )));
        }
        let slot = pos % ratio;
        state.kv_state[slot * d..(slot + 1) * d].copy_from_slice(kv);
        state.score_state[slot * d..(slot + 1) * d].copy_from_slice(sc);
        if !(pos + 1).is_multiple_of(ratio) {
            return Ok(None);
        }
        // Pool the group: per-column softmax over the rows, weighted sum
        // of the kv rows, then the output norm.
        let mut pooled = vec![0.0f32; d];
        for (c, p) in pooled.iter_mut().enumerate() {
            let mut max = f32::NEG_INFINITY;
            for j in 0..ratio {
                let s = state.score_state[j * d + c];
                if s > max {
                    max = s;
                }
            }
            let mut denom = 0.0f32;
            for j in 0..ratio {
                denom += (state.score_state[j * d + c] - max).exp();
            }
            for j in 0..ratio {
                *p += ((state.score_state[j * d + c] - max).exp() / denom)
                    * state.kv_state[j * d + c];
            }
        }
        let p_t = Tensor::from_f32(&pooled, vec![d])?;
        let mut n_t = Tensor::zeros(vec![d], DType::F32);
        self.norm
            .forward(&p_t, &mut n_t, backend)
            .map_err(ModelError::Backend)?;
        Ok(Some((pos / ratio, n_t.as_f32()?.to_vec())))
    }
}

// =============================================================================
// Sliding-window ring
// =============================================================================

/// Sliding-window ring of full-resolution KV vectors (`[win, head_dim]`).
///
/// Reference: `window_kv_cache` + `get_window_topk_idxs` (decode branch:
/// one query sees the whole ring, oldest first). Vectors are stored
/// post-RoPE — the caller ropes the trailing dims at `pos` via
/// [`csa2_rope_in_place`] BEFORE [`Csa2WindowCache::write`].
#[derive(Debug, Clone)]
pub struct Csa2WindowCache {
    /// Ring slots (always `win`).
    pub win: usize,
    /// KV vector dim.
    pub head_dim: usize,
    /// Ring buffer, slot `pos % win`.
    pub slots: Vec<Vec<f32>>,
    /// Tokens written so far (drives the valid window).
    pub len: usize,
}

impl Csa2WindowCache {
    /// `win` and `head_dim` must be nonzero; a zero window would divide by
    /// zero on every decode (`pos % win`).
    pub fn new(win: usize, head_dim: usize) -> ModelResult<Self> {
        if win == 0 || head_dim == 0 {
            return Err(ModelError::ConfigError(format!(
                "Csa2WindowCache needs nonzero win and head_dim, got {win} x {head_dim}"
            )));
        }
        Ok(Self {
            win,
            head_dim,
            slots: vec![vec![0.0; head_dim]; win],
            len: 0,
        })
    }

    /// File the post-RoPE vector for token `pos` into slot `pos % win`.
    /// Strictly sequential: `pos` must equal `len` (a repeated or skipped
    /// position would silently corrupt the window order).
    pub fn write(&mut self, kv_roped: Vec<f32>, pos: usize) -> ModelResult<()> {
        if kv_roped.len() != self.head_dim {
            return Err(ModelError::ConfigError(format!(
                "window write len {} != head_dim {}",
                kv_roped.len(),
                self.head_dim
            )));
        }
        if pos != self.len {
            return Err(ModelError::ConfigError(format!(
                "non-sequential window write pos {pos} != len {}",
                self.len
            )));
        }
        let slot = pos % self.win;
        self.slots[slot] = kv_roped;
        self.len += 1;
        Ok(())
    }

    /// Valid window contents, oldest first (up to `win` most recent
    /// positions). Matches the reference decode row: ring order starting
    /// after the just-written slot, wrapping around.
    pub fn ordered(&self) -> Vec<&[f32]> {
        let valid = self.len.min(self.win);
        if valid == 0 {
            return Vec::new();
        }
        let oldest_slot = (self.len - valid) % self.win;
        (0..valid)
            .map(|i| self.slots[(oldest_slot + i) % self.win].as_slice())
            .collect()
    }

    /// Forget all cached positions (start a new sequence).
    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// Drop the last `n` written positions. Only the counter moves: the
    /// rejected rows stay in their slots until the next sequential write
    /// overwrites them, which is exactly what makes this sound — a write
    /// at the restored position cannot read a stale row first (`write`
    /// replaces the slot before anything reads it). Refuses `n > len`
    /// loudly rather than wrapping.
    pub fn rollback(&mut self, n: usize) -> ModelResult<()> {
        if n > self.len {
            return Err(ModelError::ConfigError(format!(
                "window rollback of {n} positions exceeds len {}",
                self.len
            )));
        }
        self.len -= n;
        Ok(())
    }
}

// =============================================================================
// Shared cross-layer runtime
// =============================================================================

/// What attention layers hand down the stack instead of recomputing. Layers
/// run in order and every source writes before its consumers read, so one
/// slot each is enough. Mirrors the reference `SharedAttentionRuntime`
/// field-for-field (`compress_kv`, `index_k`, `topk_idxs`, `candidates`).
#[derive(Debug, Default, Clone)]
pub struct SharedAttentionRuntime {
    /// Shared compressed KV: roped pooled vectors in slot order (written
    /// by kv_source layers after their compressor pools).
    pub compress_kv: Vec<Vec<f32>>,
    /// Shared index keys: roped, normed `wk(latent)` vectors in slot
    /// order (written by kv_source layers via the indexer).
    pub index_k: Vec<Vec<f32>>,
    /// Last published compressed selection (window-offset, position
    /// order); non-index-source layers reuse this verbatim.
    pub topk_idxs: Vec<u32>,
    /// Candidate-block mask over compressed positions (written by the
    /// candidate-source layer, read by later index sources).
    pub candidates: Vec<bool>,
}

impl SharedAttentionRuntime {
    /// Forget all shared state (start a new sequence).
    pub fn reset(&mut self) {
        self.compress_kv.clear();
        self.index_k.clear();
        self.topk_idxs.clear();
        self.candidates.clear();
    }
}

// =============================================================================
// Candidate-block selection (level one of the two-level top-k)
// =============================================================================

/// Level one of the two-level top-k: keep the `topk_blocks` highest-scoring
/// blocks of `block_size` per query. Reference `select_candidate_blocks`:
/// score each block by its best position (`-inf` pads the last one out to
/// `block_size`); pin the block holding this query's newest position
/// (`(compress_len - 1) / block_size`) — it is only partly filled but holds
/// the most recent tokens; drop leftover picks that came back `-inf`.
/// Returns a bool mask over the `scores` positions.
pub fn select_candidate_blocks(
    scores: &[f32],
    compress_len: usize,
    topk_blocks: usize,
    block_size: usize,
) -> Vec<bool> {
    assert!(block_size > 0, "candidate block_size must be nonzero");
    assert!(
        compress_len <= scores.len(),
        "candidate compress_len {compress_len} exceeds scores len {}",
        scores.len()
    );
    let width = scores.len();
    if width == 0 {
        return Vec::new();
    }
    let num_blocks = width.div_ceil(block_size);
    // Block score = max position score; missing tail slots score -inf.
    let mut block_scores = vec![f32::NEG_INFINITY; num_blocks];
    for (b, bs) in block_scores.iter_mut().enumerate() {
        let end = ((b + 1) * block_size).min(width);
        for s in &scores[b * block_size..end] {
            if *s > *bs {
                *bs = *s;
            }
        }
    }
    if compress_len > 0 {
        let newest = (compress_len - 1) / block_size;
        if newest < num_blocks {
            block_scores[newest] = f32::INFINITY;
        }
    }
    let k = topk_blocks.min(num_blocks);
    let mut order: Vec<usize> = (0..num_blocks).collect();
    order.sort_by(|&a, &b| {
        block_scores[b]
            .partial_cmp(&block_scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut keep_block = vec![false; num_blocks];
    for &b in order.iter().take(k) {
        // A leftover pick that came back -inf means "fewer reachable
        // blocks than topk": drop it (the pinned newest block scores
        // +inf, so it always survives this filter).
        if block_scores[b] > f32::NEG_INFINITY {
            keep_block[b] = true;
        }
    }
    (0..width).map(|p| keep_block[p / block_size]).collect()
}

// =============================================================================
// Sparse indexer
// =============================================================================

/// Geometry + sharing flags for one [`Csa2Indexer`]. Bundled so the
/// constructor stays under the argument cap (same rationale as the
/// `mla_v4.rs` constructor bundles).
#[derive(Debug, Clone, Copy)]
pub struct Csa2IndexerConfig {
    /// Indexer heads (32).
    pub n_heads: usize,
    /// Indexer head dim (128).
    pub index_dim: usize,
    /// Rotary dims within the index dim (64).
    pub rope_dim: usize,
    /// Query LoRA rank the rope query projects from (shared with the
    /// attention Q path: the indexer reuses `qr`, the post-norm Q-LoRA
    /// vector).
    pub q_lora_rank: usize,
    /// Top-k compressed positions (512).
    pub top_k: usize,
    /// Compress ratio of the kv_source this indexer scores (1 or 2;
    /// drives the pooled-slot count `(pos + 1) / ratio`).
    pub compress_ratio: usize,
    /// This layer compresses its own KV: it publishes index keys from the
    /// pooled latent into the shared `index_k`.
    pub owns_k: bool,
    /// This layer is the candidate source: it publishes the
    /// candidate-block mask into the shared `candidates`.
    pub is_candidate_source: bool,
    /// This layer reads the candidate-source mask (its own scores are
    /// masked to the candidate blocks).
    pub uses_candidates: bool,
    /// Candidate top-k blocks (2048).
    pub candidate_topk_blocks: usize,
    /// Candidate block size (8).
    pub candidate_block_size: usize,
}

/// Sparse indexer: scores every pooled compressed position with a learned
/// per-head query and returns the top-k slots for attention.
///
/// Reference: `Indexer` in `inference_model.py` (decode branch). The query
/// ropes at the current token `pos`; an owning layer turns the fresh
/// (unroped) pooled latent into an index key roped at the group's
/// first-token position (`pos + 1 - ratio`) and publishes it into the
/// shared `index_k` BEFORE scoring, so the current group is visible
/// immediately. Scores are `relu(q·k)` weighted by
/// `proj(x)·(index_dim^-0.5·n_heads^-0.5)` summed over heads; the winners
/// are the top `min(top_k, pooled)` slots re-sorted into position order and
/// shifted by the window `offset` (compressed positions sit past the window
/// keys in the concatenated key list).
#[derive(Debug)]
pub struct Csa2Indexer {
    /// Indexer geometry + sharing flags.
    pub cfg: Csa2IndexerConfig,
    /// Query projection `[q_lora_rank, n_heads * index_dim]`
    /// (`indexer.attn_q_b`).
    pub wq_b: Linear,
    /// Per-head score weights `[hidden, n_heads]` (`indexer.proj`).
    pub weights_proj: Linear,
    /// Index key projection `[kv_dim, index_dim]` (`indexer.attn_k`).
    /// `Some` exactly when `owns_k`.
    pub wk: Option<Linear>,
    /// Index key norm over `index_dim` (`indexer.k_norm`). `Some` exactly
    /// when `owns_k`.
    pub k_norm: Option<RMSNorm>,
    /// Compress-path rope table (`rope_dim / 2` entries; shared with the
    /// attention path on this layer).
    pub rope_inv_freq: Vec<f32>,
}

impl Csa2Indexer {
    /// Attention scale for the indexer queries: `index_dim^-0.5`, exactly
    /// like the reference (`self.softmax_scale = self.index_head_dim **
    /// -0.5`).
    pub fn softmax_scale(&self) -> f32 {
        (self.cfg.index_dim as f32).powf(-0.5)
    }

    /// Build from loaded weights, validating geometry. `hidden_dim` is the
    /// model hidden size (`weights_proj` input); `kv_dim` is the pooled
    /// latent dim (`wk` input, == attention `head_dim`).
    // Rationale for the allow: single call-site constructor bundle; cap:
    // no 9th param without folding into a params struct.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: Csa2IndexerConfig,
        hidden_dim: usize,
        kv_dim: usize,
        wq_b: Linear,
        weights_proj: Linear,
        wk: Option<Linear>,
        k_norm: Option<RMSNorm>,
        rope_inv_freq: Vec<f32>,
    ) -> ModelResult<Self> {
        if cfg.n_heads == 0 || cfg.top_k == 0 {
            return Err(ModelError::ConfigError(format!(
                "indexer needs nonzero n_heads and top_k, got {} and {}",
                cfg.n_heads, cfg.top_k
            )));
        }
        if cfg.index_dim == 0 || cfg.q_lora_rank == 0 {
            return Err(ModelError::ConfigError(format!(
                "indexer needs nonzero index_dim and q_lora_rank, got {} and {}",
                cfg.index_dim, cfg.q_lora_rank
            )));
        }
        if cfg.compress_ratio != 1 && cfg.compress_ratio != 2 {
            return Err(ModelError::ConfigError(format!(
                "indexer compress_ratio {} (expected 1 or 2)",
                cfg.compress_ratio
            )));
        }
        if cfg.rope_dim > cfg.index_dim {
            return Err(ModelError::ConfigError(format!(
                "indexer rope_dim {} exceeds index_dim {}",
                cfg.rope_dim, cfg.index_dim
            )));
        }
        if cfg.rope_dim % 2 == 1 {
            return Err(ModelError::ConfigError(format!(
                "indexer rope_dim {} must be even (interleaved pairs)",
                cfg.rope_dim
            )));
        }
        let heads_x_dim = cfg.n_heads.checked_mul(cfg.index_dim).ok_or_else(|| {
            ModelError::ConfigError("indexer n_heads * index_dim overflows usize".into())
        })?;
        if wq_b.weight.shape() != [cfg.q_lora_rank, heads_x_dim] {
            return Err(ModelError::ConfigError(format!(
                "indexer wq_b shape {:?} != [{}, {heads_x_dim}]",
                wq_b.weight.shape(),
                cfg.q_lora_rank
            )));
        }
        if weights_proj.weight.shape() != [hidden_dim, cfg.n_heads] {
            return Err(ModelError::ConfigError(format!(
                "indexer proj shape {:?} != [{hidden_dim}, {}]",
                weights_proj.weight.shape(),
                cfg.n_heads
            )));
        }
        // Index keys exist exactly on layers that compress their own KV
        // (reference `owns_k`): a present `wk` on a non-owner (or vice
        // versa) is a builder bug, never something to run around.
        if cfg.owns_k != wk.is_some() || cfg.owns_k != k_norm.is_some() {
            return Err(ModelError::ConfigError(format!(
                "indexer key weights must be present exactly when owns_k (owns_k {})",
                cfg.owns_k
            )));
        }
        if let Some(ref k) = wk
            && k.weight.shape() != [kv_dim, cfg.index_dim]
        {
            return Err(ModelError::ConfigError(format!(
                "indexer wk shape {:?} != [{kv_dim}, {}]",
                k.weight.shape(),
                cfg.index_dim
            )));
        }
        if let Some(ref kn) = k_norm
            && kn.weight.shape() != [cfg.index_dim]
        {
            return Err(ModelError::ConfigError(format!(
                "indexer k_norm len {} != index_dim {}",
                kn.weight.shape()[0],
                cfg.index_dim
            )));
        }
        if rope_inv_freq.len() * 2 != cfg.rope_dim {
            return Err(ModelError::ConfigError(format!(
                "indexer rope table {} entries != rope_dim {} / 2",
                rope_inv_freq.len(),
                cfg.rope_dim
            )));
        }
        if (cfg.is_candidate_source || cfg.uses_candidates) && cfg.candidate_block_size == 0 {
            return Err(ModelError::ConfigError(
                "indexer candidate path needs a nonzero candidate_block_size".into(),
            ));
        }
        Ok(Self {
            cfg,
            wq_b,
            weights_proj,
            wk,
            k_norm,
            rope_inv_freq,
        })
    }

    /// Score the pooled compressed positions for token `x` at absolute
    /// `pos` and return the top-k compressed-slot ids shifted by `offset`
    /// (position order, ascending).
    ///
    /// `qr` is the post-norm Q-LoRA vector the attention path already
    /// computed for this token. `latent` is this layer's unroped pooled
    /// latent (`Some` on pool boundaries of kv_source layers, `None`
    /// otherwise — and always `None` on non-owners). `offset` is the window
    /// key count (compressed positions sit past the window keys).
    ///
    /// Publishes into `shared`: the fresh index key (owners), the
    /// candidate mask (candidate source), and the final `topk_idxs` (every
    /// index source, for non-source layers to reuse).
    // Rationale for the allow: Task 3/5 contract mirroring the reference
    // `Indexer.forward(x, qr, latent, start_pos, offset)` plus the shared
    // runtime and backend; bundling would just move the same params down.
    #[allow(clippy::too_many_arguments)]
    pub fn select(
        &self,
        x: &[f32],
        qr: &[f32],
        latent: Option<&[f32]>,
        pos: usize,
        offset: usize,
        shared: &mut SharedAttentionRuntime,
        backend: &dyn Backend,
    ) -> ModelResult<Vec<u32>> {
        let cfg = self.cfg;
        let hd = cfg.index_dim;
        let ratio = cfg.compress_ratio;
        if qr.len() != cfg.q_lora_rank {
            return Err(ModelError::ConfigError(format!(
                "indexer qr len {} != q_lora_rank {}",
                qr.len(),
                cfg.q_lora_rank
            )));
        }
        // Owners publish the fresh index key first (reference: the
        // `owns_k` block runs before the query is even built, and the key
        // lands in the shared cache the scores then read).
        if cfg.owns_k
            && let Some(lat) = latent
        {
            let wk = self.wk.as_ref().ok_or_else(|| {
                ModelError::ConfigError("indexer owns_k but carries no wk weights".into())
            })?;
            let kn = self.k_norm.as_ref().ok_or_else(|| {
                ModelError::ConfigError("indexer owns_k but carries no k_norm weights".into())
            })?;
            let lat_t = Tensor::from_f32(lat, vec![lat.len()])?;
            let mut k_t = Tensor::zeros(vec![hd], DType::F32);
            wk.forward(&lat_t, &mut k_t, backend)
                .map_err(ModelError::Backend)?;
            let mut kn_t = Tensor::zeros(vec![hd], DType::F32);
            kn.forward(&k_t, &mut kn_t, backend)
                .map_err(ModelError::Backend)?;
            let mut kv = kn_t.as_f32()?.to_vec();
            // A latent stands for the first token of its group, so group
            // `slot` takes position `slot * ratio == pos + 1 - ratio`.
            csa2_rope_in_place(
                &mut kv,
                hd,
                cfg.rope_dim,
                pos + 1 - ratio,
                &self.rope_inv_freq,
                false,
            )?;
            let slot = pos / ratio;
            if slot > shared.index_k.len() {
                return Err(ModelError::ConfigError(format!(
                    "indexer key slot {slot} skips past shared index_k len {}",
                    shared.index_k.len()
                )));
            }
            if slot == shared.index_k.len() {
                shared.index_k.push(kv);
            } else {
                shared.index_k[slot] = kv;
            }
        }
        // Query: wq_b(qr), roped per head at the current token position.
        let qr_t = Tensor::from_f32(qr, vec![cfg.q_lora_rank])?;
        let q_flat_len = cfg.n_heads.checked_mul(hd).ok_or_else(|| {
            ModelError::ConfigError("indexer n_heads * index_dim overflows".into())
        })?;
        let mut q_t = Tensor::zeros(vec![q_flat_len], DType::F32);
        self.wq_b
            .forward(&qr_t, &mut q_t, backend)
            .map_err(ModelError::Backend)?;
        {
            let q = q_t.as_f32_mut()?;
            for h in 0..cfg.n_heads {
                csa2_rope_in_place(
                    &mut q[h * hd..(h + 1) * hd],
                    hd,
                    cfg.rope_dim,
                    pos,
                    &self.rope_inv_freq,
                    false,
                )?;
            }
        }
        // Compressed positions visible to this query: a group becomes
        // visible once the query has passed its last token (`end_pos //
        // ratio`; decode has one query, so this is just a number).
        let pooled = (pos + 1) / ratio;
        if pooled == 0 {
            shared.topk_idxs = Vec::new();
            return Ok(Vec::new());
        }
        if shared.index_k.len() < pooled {
            return Err(ModelError::ConfigError(format!(
                "indexer needs {pooled} shared index keys at pos {pos}, has {}",
                shared.index_k.len()
            )));
        }
        // Per-head weights from the token: proj(x) scaled by
        // `index_dim^-0.5 * n_heads^-0.5`, exactly like the reference.
        let x_t = Tensor::from_f32(x, vec![x.len()])?;
        let mut w_t = Tensor::zeros(vec![cfg.n_heads], DType::F32);
        self.weights_proj
            .forward(&x_t, &mut w_t, backend)
            .map_err(ModelError::Backend)?;
        let w_scale = self.softmax_scale() * (cfg.n_heads as f32).powf(-0.5);
        let w_data = w_t.as_f32()?;
        let q_data = q_t.as_f32()?;
        let mut scores = vec![0.0f32; pooled];
        for h in 0..cfg.n_heads {
            let qh = &q_data[h * hd..(h + 1) * hd];
            let wh = w_data[h] * w_scale;
            if wh == 0.0 {
                continue;
            }
            for (sc, ks) in scores.iter_mut().zip(shared.index_k.iter()) {
                let d: f32 = qh.iter().zip(ks.iter()).map(|(&a, &b)| a * b).sum();
                // Rectified (relu) before the head weighting.
                if d > 0.0 {
                    *sc += d * wh;
                }
            }
        }
        if scores.iter().any(|s| !s.is_finite()) {
            return Err(ModelError::ConfigError(format!(
                "indexer scores non-finite at position {pos} (pooled {pooled})"
            )));
        }
        // Level one (candidate source): publish the block mask; level two:
        // score with our own weights, but only inside the source's blocks.
        if cfg.is_candidate_source {
            shared.candidates = select_candidate_blocks(
                &scores,
                pooled,
                cfg.candidate_topk_blocks,
                cfg.candidate_block_size,
            );
        } else if cfg.uses_candidates {
            if shared.candidates.len() < pooled {
                return Err(ModelError::ConfigError(format!(
                    "indexer uses_candidates but shared mask len {} < pooled {pooled}",
                    shared.candidates.len()
                )));
            }
            for (s, sc) in scores.iter_mut().enumerate() {
                if !shared.candidates[s] {
                    *sc = f32::NEG_INFINITY;
                }
            }
        }
        // Top min(top_k, pooled) by score, re-sorted into position order
        // (ascending), shifted past the window keys by `offset`.
        let k = cfg.top_k.min(pooled);
        let mut ids: Vec<u32> = (0..pooled as u32).collect();
        ids.sort_by(|&a, &b| {
            scores[b as usize]
                .partial_cmp(&scores[a as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        ids.truncate(k);
        ids.sort_unstable();
        let out: Vec<u32> = ids
            .iter()
            .map(|&s| {
                s.checked_add(offset as u32).ok_or_else(|| {
                    ModelError::ConfigError("indexer topk idx + offset overflows u32".into())
                })
            })
            .collect::<ModelResult<Vec<_>>>()?;
        shared.topk_idxs = out.clone();
        Ok(out)
    }
}

// =============================================================================
// Grouped low-rank O projection
// =============================================================================

/// Grouped low-rank output projection: per group `g`, `o_low[g] = o_group_g
/// @ A_g` (columns `[g*o_lora, (g+1)*o_lora)` of `output_a` — the
/// block-diagonal einsum `bsgd,grd->bsgr`), concatenated and fed through
/// `wo_b` (`output_b`). Returns the `[hidden]` output vector.
///
/// `output_a` may be quantized (GGUF column-major): each group's column
/// block is viewed as a byte range, mirroring the `mla_v4.rs` grouped-O
/// path, so F32 and quantized checkpoints share this exact code.
pub fn csa2_grouped_o(
    o_heads: &[f32],
    output_a: &Tensor,
    output_b: &Linear,
    n_groups: usize,
    backend: &dyn Backend,
) -> ModelResult<Vec<f32>> {
    if n_groups == 0 {
        return Err(ModelError::ConfigError(
            "grouped-O needs a nonzero group count".into(),
        ));
    }
    if !o_heads.len().is_multiple_of(n_groups) {
        return Err(ModelError::ConfigError(format!(
            "grouped-O heads len {} not divisible by groups {n_groups}",
            o_heads.len()
        )));
    }
    let group_in = o_heads.len() / n_groups;
    if !output_b.in_features.is_multiple_of(n_groups) {
        return Err(ModelError::ConfigError(format!(
            "grouped-O wo_b in_features {} not divisible by groups {n_groups}",
            output_b.in_features
        )));
    }
    let o_lora = output_b.in_features / n_groups;
    // Column-block geometry, validated once: group_in must cover whole
    // blocks or the per-group byte ranges would split a block.
    let blk = output_a.dtype().block_size();
    let blkb = output_a.dtype().block_bytes();
    if !group_in.is_multiple_of(blk) {
        return Err(ModelError::ConfigError(format!(
            "grouped-O group width {group_in} is not a multiple of {blk}-element blocks"
        )));
    }
    if output_a.shape() != [group_in, n_groups * o_lora] {
        return Err(ModelError::ConfigError(format!(
            "grouped-O output_a shape {:?} != [{group_in}, {}]",
            output_a.shape(),
            n_groups * o_lora
        )));
    }
    let col_bytes = (group_in / blk)
        .checked_mul(blkb)
        .ok_or_else(|| ModelError::ConfigError("grouped-O column size overflow".into()))?;
    let total_low = n_groups.checked_mul(o_lora).ok_or_else(|| {
        ModelError::ConfigError("grouped-O groups * o_lora overflows usize".into())
    })?;
    let mut o_low = vec![0.0f32; total_low];
    {
        let a_bytes = output_a.data();
        for g in 0..n_groups {
            // Column block g of the GGUF [group_in, groups*o_lora]
            // matrix: columns are contiguous byte ranges. Bounds are
            // checked BEFORE the raw-pointer add below — `from_storage`
            // validates too, but only after the pointer arithmetic.
            let byte_off = g
                .checked_mul(o_lora)
                .and_then(|v| v.checked_mul(col_bytes))
                .ok_or_else(|| ModelError::ConfigError("grouped-O group offset overflow".into()))?;
            let byte_len = o_lora
                .checked_mul(col_bytes)
                .ok_or_else(|| ModelError::ConfigError("grouped-O group length overflow".into()))?;
            let byte_end = byte_off
                .checked_add(byte_len)
                .ok_or_else(|| ModelError::ConfigError("grouped-O group range overflow".into()))?;
            if byte_end > a_bytes.len() {
                return Err(ModelError::ConfigError(format!(
                    "grouped-O group {g} range {byte_off}..{byte_end} exceeds {} bytes",
                    a_bytes.len()
                )));
            }
            // SAFETY: pointer borrows `output_a`'s bytes, which outlive
            // this call; the view is dropped before return, mirroring the
            // streaming zero-copy pattern in `mla_v4.rs`.
            let storage = unsafe { TensorStorage::view(a_bytes.as_ptr().add(byte_off), byte_len) };
            let a_g = unsafe {
                Tensor::from_storage(storage, vec![group_in, o_lora], output_a.dtype(), 0)
            }
            .map_err(ModelError::Tensor)?;
            let in_g =
                Tensor::from_f32(&o_heads[g * group_in..(g + 1) * group_in], vec![group_in])?;
            let mut out_g = Tensor::zeros(vec![o_lora], DType::F32);
            backend
                .vec_mat_q(&in_g, &a_g, &mut out_g)
                .map_err(ModelError::Backend)?;
            o_low[g * o_lora..(g + 1) * o_lora].copy_from_slice(out_g.as_f32()?);
        }
    }
    let o_low_t = Tensor::from_f32(&o_low, vec![total_low])?;
    let mut out_t = Tensor::zeros(vec![output_b.out_features], DType::F32);
    output_b
        .forward(&o_low_t, &mut out_t, backend)
        .map_err(ModelError::Backend)?;
    let out = out_t.as_f32()?.to_vec();
    if out.iter().any(|v| !v.is_finite()) {
        return Err(ModelError::ConfigError(
            "grouped-O output non-finite".into(),
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;

    /// Build an F32 GGUF `[rows, cols]` weight from row-major values
    /// (packs into the column-major layout `vec_mat` reads).
    fn mat_f32(rows: usize, cols: usize, row_major: &[f32]) -> Tensor {
        assert_eq!(row_major.len(), rows * cols);
        let mut col_major = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                col_major[j * rows + i] = row_major[i * cols + j];
            }
        }
        Tensor::from_f32(&col_major, vec![rows, cols]).unwrap()
    }

    fn ones_1d(n: usize) -> Tensor {
        Tensor::from_f32(&vec![1.0; n], vec![n]).unwrap()
    }

    fn backend() -> CpuBackend {
        CpuBackend::new()
    }

    fn approx(a: &[f32], b: &[f64], tol: f64) {
        assert_eq!(a.len(), b.len(), "len {a:?} vs {b:?}");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                ((x as f64) - y).abs() < tol,
                "idx {i}: got {x}, want {y} (tol {tol})"
            );
        }
    }

    #[test]
    fn compressor_ratio2_pools_at_boundary() {
        // Hand-computed 2-token pool: wkv = identity, wgate = zeros, so
        // both score rows are [0, 0] -> softmax weights [0.5, 0.5] ->
        // pooled = mean of the kv rows, then unit-weight RMS norm.
        let b = backend();
        let comp = Csa2Compressor::new(
            2,
            2,
            Linear::new(mat_f32(2, 2, &[1.0, 0.0, 0.0, 1.0]), None).unwrap(),
            Some(Linear::new(mat_f32(2, 2, &[0.0, 0.0, 0.0, 0.0]), None).unwrap()),
            RMSNorm::new(ones_1d(2), 1e-12).unwrap(),
        )
        .unwrap();
        let mut st = Csa2CompressorState::new(2, 2).unwrap();

        // First token of the group: still filling, no output.
        assert!(comp.step(&[2.0, 0.0], 0, &mut st, &b).unwrap().is_none());

        // Second token completes the group: slot 0, mean [1, 2], normed.
        let (slot, v) = comp.step(&[0.0, 4.0], 1, &mut st, &b).unwrap().unwrap();
        assert_eq!(slot, 0);
        let rms: f64 = ((1.0f64 * 1.0 + 2.0 * 2.0) / 2.0 + 1e-12).sqrt();
        approx(&v, &[1.0 / rms, 2.0 / rms], 1e-6);

        // Next group starts fresh: token at pos 2 fills, pos 3 pools.
        assert!(comp.step(&[1.0, 1.0], 2, &mut st, &b).unwrap().is_none());
        let (slot, _) = comp.step(&[1.0, 1.0], 3, &mut st, &b).unwrap().unwrap();
        assert_eq!(slot, 1);
    }

    #[test]
    fn compressor_ratio1_is_plain_proj() {
        // Ratio 1: norm(wkv(x)) every token, no gate, no state, slot == pos.
        let b = backend();
        let comp = Csa2Compressor::new(
            1,
            2,
            Linear::new(mat_f32(2, 2, &[1.0, 0.0, 0.0, 1.0]), None).unwrap(),
            None,
            RMSNorm::new(ones_1d(2), 1e-12).unwrap(),
        )
        .unwrap();
        assert!(comp.wgate.is_none());
        let mut st = Csa2CompressorState::new(1, 2).unwrap();
        let (slot, v) = comp.step(&[3.0, 4.0], 5, &mut st, &b).unwrap().unwrap();
        assert_eq!(slot, 5);
        let rms: f64 = ((9.0f64 + 16.0) / 2.0 + 1e-12).sqrt();
        approx(&v, &[3.0 / rms, 4.0 / rms], 1e-6);
    }

    #[test]
    fn window_ring_oldest_first() {
        let mut w = Csa2WindowCache::new(4, 2).unwrap();
        assert!(w.ordered().is_empty());
        for pos in 0..6usize {
            w.write(vec![pos as f32, pos as f32 + 0.5], pos).unwrap();
        }
        assert_eq!(w.len, 6);
        // Ring holds positions 2,3,4,5 in slots 2,3,0,1: oldest first.
        let got: Vec<Vec<f32>> = w.ordered().iter().map(|s| s.to_vec()).collect();
        assert_eq!(
            got,
            vec![
                vec![2.0, 2.5],
                vec![3.0, 3.5],
                vec![4.0, 4.5],
                vec![5.0, 5.5],
            ]
        );
        // Non-sequential writes refuse loudly (a repeat would corrupt order).
        assert!(w.write(vec![0.0, 0.0], 3).is_err());
        w.reset();
        assert_eq!(w.len, 0);
        assert!(w.ordered().is_empty());
    }

    #[test]
    fn attend_sink_matches_hand_softmax() {
        // 2 heads x dim 2, 3 keys; f64 reference computed inline.
        let q = vec![1.0f32, 0.0, 0.0, 1.0];
        let k0 = vec![1.0f32, 0.0];
        let k1 = vec![0.0f32, 1.0];
        let k2 = vec![1.0f32, 1.0];
        let keys: Vec<&[f32]> = vec![&k0, &k1, &k2];
        let sinks = vec![0.5f32, -0.5f32];
        let got = csa2_attend(&q, &keys, &sinks, 1.0);

        let mut want = Vec::new();
        for (h, &sink) in sinks.iter().enumerate() {
            let qh = if h == 0 { [1.0f64, 0.0] } else { [0.0, 1.0] };
            let ks = [[1.0f64, 0.0], [0.0, 1.0], [1.0, 1.0]];
            let scores: Vec<f64> = ks.iter().map(|k| qh[0] * k[0] + qh[1] * k[1]).collect();
            let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let sink = sink as f64;
            let denom = (sink - max).exp() + scores.iter().map(|s| (s - max).exp()).sum::<f64>();
            for d in 0..2 {
                let acc: f64 = scores
                    .iter()
                    .zip(ks.iter())
                    .map(|(s, k)| (s - max).exp() * k[d])
                    .sum();
                want.push(acc / denom);
            }
        }
        approx(&got, &want, 1e-5);
    }

    #[test]
    fn grouped_o_block_diagonal() {
        // 2 heads x dim 2, 2 groups, o_lora 1, hidden 2. Distinct A blocks:
        // group 0 sees only heads[0..2] through [1, 2]; group 1 sees only
        // heads[2..4] through [3, 4]. wo_b = identity.
        let b = backend();
        let a = mat_f32(2, 2, &[1.0, 3.0, 2.0, 4.0]);
        let wo_b = Linear::new(mat_f32(2, 2, &[1.0, 0.0, 0.0, 1.0]), None).unwrap();
        let out = csa2_grouped_o(&[1.0, 1.0, 1.0, 1.0], &a, &wo_b, 2, &b).unwrap();
        // o_low = [1*1 + 1*2, 1*3 + 1*4] = [3, 7].
        approx(&out, &[3.0, 7.0], 1e-6);
        // No cross-talk: group-0-only input leaves the group-1 output zero
        // despite A_1 being nonzero, and vice versa.
        let out0 = csa2_grouped_o(&[2.0, 0.0, 0.0, 0.0], &a, &wo_b, 2, &b).unwrap();
        approx(&out0, &[2.0, 0.0], 1e-6);
        let out1 = csa2_grouped_o(&[0.0, 0.0, 1.0, 1.0], &a, &wo_b, 2, &b).unwrap();
        approx(&out1, &[0.0, 7.0], 1e-6);
    }

    #[test]
    fn indexer_selects_topk_in_order() {
        // 1 head, dim 2, top-2 over 5 preset slots, window offset 10.
        // q = [1, 0] (identity wq_b, identity rope): slot score =
        // relu(k[0]) * w, so slots 3 (2.0) and 1 (1.0) win -> [1, 3]
        // in position order -> shifted [11, 13].
        let b = backend();
        let cfg = Csa2IndexerConfig {
            n_heads: 1,
            index_dim: 2,
            rope_dim: 2,
            q_lora_rank: 2,
            top_k: 2,
            compress_ratio: 2,
            owns_k: false,
            is_candidate_source: false,
            uses_candidates: false,
            candidate_topk_blocks: 4,
            candidate_block_size: 8,
        };
        let idx = Csa2Indexer::new(
            cfg,
            2,
            2,
            Linear::new(mat_f32(2, 2, &[1.0, 0.0, 0.0, 1.0]), None).unwrap(),
            Linear::new(mat_f32(2, 1, &[1.0, 1.0]), None).unwrap(),
            None,
            None,
            vec![0.0],
        )
        .unwrap();
        let mut shared = SharedAttentionRuntime {
            index_k: vec![
                vec![-1.0, 0.0],
                vec![1.0, 0.0],
                vec![0.5, 0.0],
                vec![2.0, 0.0],
                vec![0.0, 0.0],
            ],
            ..Default::default()
        };
        // pooled = (9 + 1) / 2 = 5 slots visible at pos 9.
        let got = idx
            .select(&[1.0, 1.0], &[1.0, 0.0], None, 9, 10, &mut shared, &b)
            .unwrap();
        assert_eq!(got, vec![11, 13]);
        assert_eq!(shared.topk_idxs, vec![11, 13]);
    }

    #[test]
    fn candidate_blocks_pin_newest_and_topk() {
        // 10 positions, block size 4 -> blocks [0..4) [4..8) [8..10).
        // Block 1 scores highest (9.0); block 2 scores 1.0 but holds the
        // newest position (9) so it is pinned. topk 2 -> blocks {1, 2}.
        let scores = vec![5.0, 4.0, 3.0, 2.0, 9.0, 1.0, 1.0, 1.0, 1.0, 0.5];
        let mask = select_candidate_blocks(&scores, 10, 2, 4);
        assert_eq!(
            mask,
            vec![
                false, false, false, false, true, true, true, true, true, true
            ]
        );
        // Fewer reachable blocks than topk: the -inf leftover is dropped.
        let scores2 = vec![1.0, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        let mask2 = select_candidate_blocks(&scores2, 1, 4, 2);
        assert_eq!(mask2, vec![true, true, false, false]);
    }

    /// DSpark speculative rollback: dropping the tail restores the
    /// sequential-write invariant, so the next write at the restored
    /// position overwrites the rejected row (same discipline as the V3 MTP
    /// rollback, which un-counts slots).
    #[test]
    fn window_rollback_restores_sequential_writes() {
        let mut w = Csa2WindowCache::new(4, 2).unwrap();
        w.write(vec![1.0, 1.0], 0).unwrap();
        w.write(vec![2.0, 2.0], 1).unwrap();
        w.write(vec![3.0, 3.0], 2).unwrap();
        w.rollback(2).unwrap();
        assert_eq!(w.len, 1);
        // Rolling back past the start refuses loudly.
        assert!(w.rollback(2).is_err());
        // The next write lands on the restored position and overwrites the
        // rejected row; older rows are untouched.
        w.write(vec![9.0, 9.0], 1).unwrap();
        let got: Vec<Vec<f32>> = w.ordered().iter().map(|r| r.to_vec()).collect();
        assert_eq!(got, vec![vec![1.0, 1.0], vec![9.0, 9.0]]);
    }
}
