//! DeepSeek Sparse Attention (DSA) "lightning indexer" (GLM-5.2).
//!
//! Computes a single scalar importance score per (query, key) position pair,
//! used upstream (in a later phase) to select the top-`k` past positions
//! that dense MLA attention actually attends to. Pinned from the published
//! DeepSeek-V3.2 DSA description:
//!
//! ```text
//!   I_{t,s} = sum_{j=1..H_I}  W_{t,j} * ReLU( Q^I_{t,j} . K^I_s )
//! ```
//!
//! - `H_I` indexer heads, each of dimension `index_head_dim`.
//! - `K^I_s` is a single MQA key vector per token (shared across all heads).
//! - `W_{t,j}` are per-head scalar gates for query `t`, from the `proj`
//!   tensor.
//! - The gated per-head dot products are summed into one scalar per `s`.
//!
//! Real per-layer tensors (verified against `blk.0.indexer.*` in a
//! GLM-5.2-Q8_0 GGUF; GGUF `Linear` weights are stored `[in_features,
//! out_features]`):
//!
//! | Tensor | Shape | Wiring |
//! |---|---|---|
//! | `attn_q_b.weight` | `[q_lora_rank=2048, H_I*index_head_dim=4096]` | `q_lora_rank -> H_I*d_I` (`H_I=32`, `d_I=128`) |
//! | `attn_k.weight` | `[hidden=6144, index_head_dim=128]` | `hidden -> d_I` (single MQA key, shared across heads) |
//! | `k_norm.weight` / `k_norm.bias` | `[128]` / `[128]` | LayerNorm (mean/var + scale/shift) — has both weight AND bias, unlike the crate's weight-only RMSNorm |
//! | `proj.weight` | `[hidden=6144, H_I=32]` | `hidden -> H_I` per-head scalar gate |
//!
//! RoPE convention: mirrors the MLA convention already pinned in
//! [`crate::model::mla`] for this same model family — each head's
//! `index_head_dim` splits into `[nope | rope]` with the rotary part in the
//! LAST `rope_dims` dimensions (`rope_dims` from `{arch}.rope.dimension_count`,
//! 64 of 128 for GLM-5.2), interleaved `(2i, 2i+1)` pairing, no YaRN scaling
//! (indexer rope uses a plain base frequency, no context-extension ramp).
//! `rope_dims == 0` disables rope entirely (used by unit tests to keep the
//! ReLU-gated sum hand-computable).

use crate::backend::Backend;
use crate::model::error::{ModelError, ModelResult};
use crate::model::layers::{LayerNorm, Linear};
use crate::model::rope_yarn::{RopePairing, apply_yarn_rope};
use crate::tensor::{DType, Tensor};

/// The DSA lightning indexer for one transformer layer.
#[derive(Debug)]
pub struct DsaIndexer {
    /// `q_lora_rank -> H_I * index_head_dim`.
    pub attn_q_b: Linear,
    /// `hidden -> index_head_dim` (single MQA key, shared across heads).
    pub attn_k: Linear,
    /// LayerNorm (weight + bias) applied to the projected MQA key.
    pub k_norm: LayerNorm,
    /// `hidden -> H_I` per-head scalar gate weights.
    pub proj: Linear,
    /// Number of indexer heads (`H_I`).
    pub index_n_heads: usize,
    /// Per-head / per-key dimension (`d_I`).
    pub index_head_dim: usize,
    /// Number of rotated dimensions at the end of each `index_head_dim`
    /// vector (`0` disables rope).
    pub rope_dims: usize,
    /// Precomputed inverse-frequency vector, length `rope_dims / 2`.
    pub rope_inv_freq: Vec<f32>,
}

/// Reusable per-call scratch for the indexer hot path, so `write_key` and
/// `scores` don't heap-allocate their projection outputs on every token of
/// every DSA layer. Dimensions are constant across all of a model's DSA
/// layers, so one instance (owned by the KV cache) is shared by them all.
#[derive(Debug)]
pub struct DsaScratch {
    /// `attn_k` output `[index_head_dim]`.
    k: Tensor,
    /// `k_norm` output `[index_head_dim]`.
    k_normed: Tensor,
    /// `attn_q_b` output `[index_n_heads * index_head_dim]`.
    q: Tensor,
    /// `proj` output (per-head gate weights) `[index_n_heads]`.
    w: Tensor,
    /// Reused score buffer (`cleared` and refilled each call, keeping capacity).
    scores: Vec<f32>,
}

impl DsaScratch {
    /// Allocate scratch sized for an indexer with `index_n_heads` heads of
    /// `index_head_dim` each.
    pub fn new(index_n_heads: usize, index_head_dim: usize) -> Self {
        Self {
            k: Tensor::zeros(vec![index_head_dim], DType::F32),
            k_normed: Tensor::zeros(vec![index_head_dim], DType::F32),
            q: Tensor::zeros(vec![index_n_heads * index_head_dim], DType::F32),
            w: Tensor::zeros(vec![index_n_heads], DType::F32),
            scores: Vec::new(),
        }
    }
}

impl DsaIndexer {
    /// Apply partial interleaved RoPE, in place, to the last `rope_dims` of
    /// each `index_head_dim`-wide row in `data` (there are `num_rows` rows,
    /// each stored contiguously). No-op when `rope_dims == 0`.
    fn apply_partial_rope(
        &self,
        data: &mut [f32],
        num_rows: usize,
        position: usize,
    ) -> ModelResult<()> {
        if self.rope_dims == 0 {
            return Ok(());
        }
        let d_i = self.index_head_dim;
        let rope_off = d_i - self.rope_dims;

        let mut scratch = Tensor::zeros(vec![num_rows, 1, self.rope_dims], DType::F32);
        {
            let scratch_data = scratch.as_f32_mut()?;
            for r in 0..num_rows {
                let src = r * d_i + rope_off;
                let dst = r * self.rope_dims;
                scratch_data[dst..dst + self.rope_dims]
                    .copy_from_slice(&data[src..src + self.rope_dims]);
            }
        }
        apply_yarn_rope(
            &mut scratch,
            position,
            &self.rope_inv_freq,
            1.0,
            RopePairing::Interleaved,
        )
        .map_err(ModelError::Backend)?;
        {
            let scratch_data = scratch.as_f32()?;
            for r in 0..num_rows {
                let src = r * self.rope_dims;
                let dst = r * d_i + rope_off;
                data[dst..dst + self.rope_dims]
                    .copy_from_slice(&scratch_data[src..src + self.rope_dims]);
            }
        }
        Ok(())
    }

    /// Project this position's MQA indexer key from `hidden` (shape
    /// `[hidden_size]`) and write it into `key_cache[position]`.
    ///
    /// `key_cache` has shape `[max_seq_len, index_head_dim]`.
    pub fn write_key(
        &self,
        hidden: &Tensor,
        position: usize,
        key_cache: &mut Tensor,
        scratch: &mut DsaScratch,
        backend: &dyn Backend,
    ) -> ModelResult<()> {
        let d_i = self.index_head_dim;

        self.attn_k
            .forward_no_bias(hidden, &mut scratch.k, backend)
            .map_err(ModelError::Backend)?;

        self.k_norm
            .forward(&scratch.k, &mut scratch.k_normed, backend)
            .map_err(ModelError::Backend)?;

        {
            let k_data = scratch.k_normed.as_f32_mut()?;
            self.apply_partial_rope(k_data, 1, position)?;
        }

        let cache_shape = key_cache.shape();
        if cache_shape.len() != 2 || cache_shape[1] != d_i {
            return Err(ModelError::TensorShapeMismatch {
                name: "key_cache".into(),
                expected: vec![cache_shape.first().copied().unwrap_or(0), d_i],
                got: cache_shape.to_vec(),
            });
        }
        let max_seq_len = cache_shape[0];
        if position >= max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                current: position + 1,
                max: max_seq_len,
            });
        }

        // `scratch.k_normed` and `key_cache` are distinct tensors, so the
        // immutable read of one and the mutable borrow of the other do not
        // alias — no intermediate `Vec` copy is needed.
        let src = scratch.k_normed.as_f32()?;
        let cache_data = key_cache.as_f32_mut()?;
        let off = position * d_i;
        cache_data[off..off + d_i].copy_from_slice(src);
        Ok(())
    }

    /// Score every cached key at positions `0..=position` against the
    /// current query. Returns one scalar score per position.
    ///
    /// `q_compressed` has shape `[q_lora_rank]`; `hidden` (shape
    /// `[hidden_size]`) is the current query position's hidden state, used
    /// to derive the per-head gate weights `W_{t,j}` via `proj`.
    pub fn scores<'s>(
        &self,
        q_compressed: &Tensor,
        hidden: &Tensor,
        position: usize,
        key_cache: &Tensor,
        scratch: &'s mut DsaScratch,
        backend: &dyn Backend,
    ) -> ModelResult<&'s [f32]> {
        let h_i = self.index_n_heads;
        let d_i = self.index_head_dim;

        self.attn_q_b
            .forward_no_bias(q_compressed, &mut scratch.q, backend)
            .map_err(ModelError::Backend)?;
        {
            let q_data = scratch.q.as_f32_mut()?;
            self.apply_partial_rope(q_data, h_i, position)?;
        }

        self.proj
            .forward_no_bias(hidden, &mut scratch.w, backend)
            .map_err(ModelError::Backend)?;

        let cache_shape = key_cache.shape();
        if cache_shape.len() != 2 || cache_shape[1] != d_i {
            return Err(ModelError::TensorShapeMismatch {
                name: "key_cache".into(),
                expected: vec![cache_shape.first().copied().unwrap_or(0), d_i],
                got: cache_shape.to_vec(),
            });
        }
        if position >= cache_shape[0] {
            return Err(ModelError::ContextLengthExceeded {
                current: position + 1,
                max: cache_shape[0],
            });
        }

        let q_data = scratch.q.as_f32()?;
        let w_data = scratch.w.as_f32()?;
        let cache_data = key_cache.as_f32()?;

        let scores = &mut scratch.scores;
        scores.clear();
        scores.reserve(position + 1);
        for s in 0..=position {
            let key_row = &cache_data[s * d_i..s * d_i + d_i];
            let mut score = 0.0f32;
            for j in 0..h_i {
                let q_row = &q_data[j * d_i..j * d_i + d_i];
                let dot: f32 = q_row.iter().zip(key_row.iter()).map(|(a, b)| a * b).sum();
                score += w_data[j] * dot.max(0.0);
            }
            scores.push(score);
        }
        Ok(&scratch.scores)
    }
}

/// Select the `top_k` highest-scoring positions, returned in ASCENDING
/// position order so downstream attention iterates the KV cache in cache
/// order. When `scores.len() <= top_k` every position is selected — this is
/// the dense-equivalence fast path that makes DSA bit-identical to dense
/// attention below `top_k`.
pub fn select_topk(scores: &[f32], top_k: usize) -> Vec<u32> {
    let mut indices = Vec::new();
    let mut selected = Vec::new();
    select_topk_into(scores, top_k, &mut indices, &mut selected);
    selected
}

/// [`select_topk`] writing into caller-owned buffers instead of returning a
/// fresh `Vec`, for hot paths that run it per layer per token.
///
/// `scratch` and `out` are cleared on entry and may be any length/capacity;
/// on return `out` holds the selection (same contents and ASCENDING order as
/// [`select_topk`]) and `scratch` holds unspecified working state. Reusing the
/// same two buffers across calls makes the selection allocation-free once
/// their capacity has grown to `scores.len()`.
pub fn select_topk_into(scores: &[f32], top_k: usize, scratch: &mut Vec<u32>, out: &mut Vec<u32>) {
    // Both buffers are cleared before either early return, so the documented
    // contract holds on every path. The GPU hot path shares one `topk_scratch`
    // across every layer and token, so leaving stale indices in it on the
    // early-return paths would hand a future caller another layer's selection.
    out.clear();
    scratch.clear();
    if top_k == 0 {
        return;
    }
    if scores.len() <= top_k {
        out.extend(0..scores.len() as u32);
        return;
    }

    // NaN-safe comparator: NaN sorts as the lowest possible value so it is
    // never preferred over a real score (and never causes a panic/UB via
    // `.unwrap()` on `partial_cmp`).
    let cmp = |a: f32, b: f32| a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Less);

    scratch.extend(0..scores.len() as u32);
    // Partial selection: partition so the top_k highest-scoring indices end
    // up in the tail, in O(n) rather than a full O(n log n) sort.
    scratch.select_nth_unstable_by(scores.len() - top_k, |&a, &b| {
        cmp(scores[a as usize], scores[b as usize])
    });
    out.extend_from_slice(&scratch[scores.len() - top_k..]);
    out.sort_unstable();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;

    #[test]
    fn select_topk_picks_highest_and_preserves_ascending_order() {
        let scores = [0.1, 5.0, 0.2, 4.0, 0.3];
        assert_eq!(select_topk(&scores, 2), vec![1, 3]); // highest two, ascending by POSITION
    }

    #[test]
    fn select_topk_returns_all_when_len_le_topk() {
        let scores = [0.5, 0.1, 0.9];
        assert_eq!(select_topk(&scores, 8), vec![0, 1, 2]); // top_k > len
        assert_eq!(select_topk(&scores, 3), vec![0, 1, 2]); // top_k == len
    }

    #[test]
    fn select_topk_handles_ties_and_edges() {
        assert_eq!(select_topk(&[], 4), Vec::<u32>::new());
        assert_eq!(select_topk(&[1.0, 1.0, 1.0], 2).len(), 2); // ties: any 2, but exactly 2
        assert_eq!(select_topk(&[0.0, 1.0], 0), Vec::<u32>::new()); // top_k == 0
        // NaN must not panic and must not be selected over a real score.
        let sel = select_topk(&[f32::NAN, 1.0], 1);
        assert_eq!(sel, vec![1]);
    }

    /// The GPU fused path calls `select_topk_into` with two long-lived buffers,
    /// so reuse across differently-sized calls must not leak stale indices from
    /// a previous, longer selection into the next result.
    #[test]
    fn select_topk_into_matches_select_topk_across_reuse() {
        let mut scratch = Vec::new();
        let mut out = Vec::new();
        let cases: &[(&[f32], usize)] = &[
            (&[0.1, 0.9, 0.2, 0.8, 0.5], 3),
            (&[5.0, 4.0], 4),  // len <= top_k: every index
            (&[1.0, 2.0], 0),  // top_k == 0: empty
            (&[], 2),          // empty scores
            (&[3.0, -1.0], 1), // shorter than the first case
            (&[0.4, 0.7, 0.1, 0.6, 0.3, 0.9], 2),
        ];
        for &(scores, top_k) in cases {
            select_topk_into(scores, top_k, &mut scratch, &mut out);
            assert_eq!(
                out,
                select_topk(scores, top_k),
                "select_topk_into disagreed for {scores:?} top_k={top_k}"
            );
        }
        // Pre-sized buffers make the steady state allocation-free.
        let mut scratch = Vec::with_capacity(16);
        let mut out = Vec::with_capacity(16);
        let scores: Vec<f32> = (0..16).map(|i| (i % 5) as f32).collect();
        select_topk_into(&scores, 4, &mut scratch, &mut out);
        assert_eq!(out.len(), 4);
        // `with_capacity` guarantees *at least* the request, so assert no
        // regrow rather than an exact figure the allocator never promised.
        assert!(scratch.capacity() >= 16);
        assert!(out.capacity() >= 16);
    }

    /// The docstring promises both buffers are cleared on entry. Each early
    /// return (`top_k == 0`, `scores.len() <= top_k`) used to bail before
    /// `scratch.clear()`, leaving the previous call's indices visible to the
    /// next caller of a shared scratch (the GPU path shares one across every
    /// layer and token).
    #[test]
    fn select_topk_into_clears_scratch_on_every_early_return() {
        let mut scratch = Vec::new();
        let mut out = Vec::new();
        // Prime `scratch` with a full-length working state from a real selection.
        select_topk_into(&[0.1, 0.9, 0.2, 0.8, 0.5], 3, &mut scratch, &mut out);
        assert!(!scratch.is_empty(), "the priming call must fill scratch");

        for (scores, top_k) in [
            (&[1.0f32, 2.0][..], 0usize), // top_k == 0
            (&[1.0, 2.0][..], 4),         // scores.len() <= top_k
            (&[][..], 2),                 // empty scores (also len <= top_k)
        ] {
            select_topk_into(scores, top_k, &mut scratch, &mut out);
            assert!(
                scratch.is_empty(),
                "scratch must be cleared for scores={scores:?} top_k={top_k}"
            );
        }
    }

    /// Builds a `Linear` whose GGUF-convention `[in, out]` weight matrix is
    /// given directly as a flat row-major `in x out` buffer, so tests can
    /// hand-pick "selector" matrices that make the projection trivially
    /// predictable.
    fn linear(weight: &[f32], in_features: usize, out_features: usize) -> Linear {
        let w = Tensor::from_f32(weight, vec![in_features, out_features]).unwrap();
        Linear::new(w, None).unwrap()
    }

    fn identity(n: usize) -> Vec<f32> {
        let mut m = vec![0.0f32; n * n];
        for i in 0..n {
            m[i * n + i] = 1.0;
        }
        m
    }

    #[test]
    fn indexer_scores_match_hand_computed_relu_gated_sum() {
        // H_I=2 heads, d_I=4, hidden_size=4, q_lora_rank=8 (=H_I*d_I).
        // All projections are identity/selector matrices so q, k (pre-norm),
        // and w are exactly the raw inputs — only the LayerNorm and the
        // ReLU-gated weighted sum are nontrivial, and both are computed by
        // hand below.
        let attn_q_b = linear(&identity(8), 8, 8);
        let attn_k = linear(&identity(4), 4, 4);
        // k_norm: weight=1, bias=0 -> pure standardization (mean/var).
        let k_norm = LayerNorm::new(
            Tensor::from_f32(&[1.0, 1.0, 1.0, 1.0], vec![4]).unwrap(),
            Tensor::from_f32(&[0.0, 0.0, 0.0, 0.0], vec![4]).unwrap(),
            1e-8,
        )
        .unwrap();
        // proj: hidden[0] -> w[0], hidden[1] -> w[1] (columns select coords).
        // GGUF-convention `[in, out]` weights are column-major in memory
        // (element (i, j) at offset `i + j*in_features`, per
        // `backend::cpu::ops::vec_mat`): column 0 = e0, column 1 = e1.
        #[rustfmt::skip]
        let proj_w = vec![
            1.0, 0.0, 0.0, 0.0, // column 0 (out index 0): selects hidden[0]
            0.0, 1.0, 0.0, 0.0, // column 1 (out index 1): selects hidden[1]
        ];
        let proj = linear(&proj_w, 4, 2);

        let indexer = DsaIndexer {
            attn_q_b,
            attn_k,
            k_norm,
            proj,
            index_n_heads: 2,
            index_head_dim: 4,
            rope_dims: 0, // disabled: isolates the ReLU-gated sum for hand verification
            rope_inv_freq: vec![],
        };
        let backend = CpuBackend::default();

        // Write 3 keys. Pre-norm k = hidden (identity attn_k), so choosing
        // hidden lets us pick the post-LayerNorm k directly:
        //   hidden=[0,0,1,1] -> mean=0.5,var=0.25,std=0.5 -> k_normed=[-1,-1,1,1]
        //   hidden=[1,1,0,0] -> k_normed=[ 1, 1,-1,-1]
        //   hidden=[0,1,0,1] -> k_normed=[-1, 1,-1, 1]
        let mut key_cache = Tensor::zeros(vec![3, 4], DType::F32);
        let mut scratch = DsaScratch::new(indexer.index_n_heads, indexer.index_head_dim);
        for (pos, hidden_vals) in [
            (0usize, [0.0f32, 0.0, 1.0, 1.0]),
            (1, [1.0, 1.0, 0.0, 0.0]),
            (2, [0.0, 1.0, 0.0, 1.0]),
        ] {
            let hidden = Tensor::from_f32(&hidden_vals, vec![4]).unwrap();
            indexer
                .write_key(&hidden, pos, &mut key_cache, &mut scratch, &backend)
                .unwrap();
        }

        // q_compressed (identity attn_q_b): head0 q=[1,0,0,0], head1 q=[0,0,0,1].
        let q_compressed =
            Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], vec![8]).unwrap();
        // hidden at the query position selects w=[2,3] via proj.
        let hidden_query = Tensor::from_f32(&[2.0, 3.0, 0.0, 0.0], vec![4]).unwrap();

        let scores = indexer
            .scores(
                &q_compressed,
                &hidden_query,
                2,
                &key_cache,
                &mut scratch,
                &backend,
            )
            .unwrap();

        // dot(q0=[1,0,0,0], k0=[-1,-1,1,1]) = -1 -> ReLU = 0  (negative dot -> exactly 0)
        // dot(q1=[0,0,0,1], k0)             =  1 -> ReLU = 1
        // score[0] = w0*0 + w1*1 = 2*0 + 3*1 = 3
        //
        // dot(q0, k1=[1,1,-1,-1]) =  1 -> ReLU = 1
        // dot(q1, k1)             = -1 -> ReLU = 0  (negative dot -> exactly 0)
        // score[1] = 2*1 + 3*0 = 2
        //
        // dot(q0, k2=[-1,1,-1,1]) = -1 -> ReLU = 0  (negative dot -> exactly 0)
        // dot(q1, k2)             =  1 -> ReLU = 1
        // score[2] = 2*0 + 3*1 = 3
        assert_eq!(scores.len(), 3);
        assert!((scores[0] - 3.0).abs() < 1e-4, "score[0] = {}", scores[0]);
        assert!((scores[1] - 2.0).abs() < 1e-4, "score[1] = {}", scores[1]);
        assert!((scores[2] - 3.0).abs() < 1e-4, "score[2] = {}", scores[2]);
    }

    #[test]
    fn indexer_key_cache_is_mqa_one_key_per_token() {
        // A single shared key per token, independent of index_n_heads:
        // key_cache is [max_seq_len, index_head_dim] — NOT
        // [max_seq_len, H_I, index_head_dim] — proving the key is MQA
        // (one vector per token, shared across all indexer heads).
        let attn_q_b = linear(&identity(12), 12, 12); // H_I=3, d_I=4 -> 12
        let attn_k = linear(&identity(4), 4, 4);
        let k_norm = LayerNorm::new(
            Tensor::from_f32(&[1.0, 1.0, 1.0, 1.0], vec![4]).unwrap(),
            Tensor::from_f32(&[0.0, 0.0, 0.0, 0.0], vec![4]).unwrap(),
            1e-8,
        )
        .unwrap();
        // proj needs hidden(4) -> H_I(3); its values are irrelevant here
        // since this test only exercises `write_key`.
        let proj = linear(&[0.0f32; 4 * 3], 4, 3);

        let indexer = DsaIndexer {
            attn_q_b,
            attn_k,
            k_norm,
            proj,
            index_n_heads: 3,
            index_head_dim: 4,
            rope_dims: 0,
            rope_inv_freq: vec![],
        };
        let backend = CpuBackend::default();

        let max_seq_len = 5;
        let mut key_cache = Tensor::zeros(vec![max_seq_len, 4], DType::F32);
        let mut scratch = DsaScratch::new(indexer.index_n_heads, indexer.index_head_dim);
        assert_eq!(key_cache.shape(), &[max_seq_len, 4]);

        // Three distinct (non-shift-equivalent) hidden patterns so their
        // LayerNorm-normalized keys are guaranteed pairwise distinct.
        let hiddens: [[f32; 4]; 3] = [
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
        ];
        for (pos, h) in hiddens.iter().enumerate() {
            let hidden = Tensor::from_f32(h, vec![4]).unwrap();
            indexer
                .write_key(&hidden, pos, &mut key_cache, &mut scratch, &backend)
                .unwrap();
        }

        // Row count is max_seq_len (fixed cache capacity); each row is
        // exactly index_head_dim=4 wide, and only one row is written per
        // call regardless of index_n_heads (3 heads share this one key).
        assert_eq!(key_cache.shape(), &[max_seq_len, 4]);
        let data = key_cache.as_f32().unwrap();
        assert_eq!(data.len(), max_seq_len * 4);

        // The three written rows must be pairwise distinct (each token's own
        // key), proving per-token (not per-head, not shared-across-positions)
        // key storage.
        let row = |p: usize| &data[p * 4..p * 4 + 4];
        assert_ne!(row(0), row(1));
        assert_ne!(row(1), row(2));
        assert_ne!(row(0), row(2));
    }
}
