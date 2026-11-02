//! Fused full-GPU forward for DeepSeek-family models (MLA + DeepSeek MoE).
//!
//! Activations stay resident on the device across all layers; per token the
//! only host↔device traffic is the embedding upload (hidden floats), one
//! small normed-hidden download per MoE layer for the routing decision —
//! one per LAYER, covering every row of the batch, not one per row (top-k
//! over ≤ a few hundred experts is trivial CPU work) — and the final
//! logits download. All matmuls run against the [`GpuWeightStore`] by
//! tensor name; MLA rope/cache/attention run in dedicated kernels
//! (`mla_rope_write`, `mla_attn`).
//!
//! The CPU [`DeepSeekModel`] is kept inside for the embedding table, the
//! routing weights/config, and layer metadata. A loaded MTP head is driven
//! on this path too, through
//! [`crate::model::speculative::SpeculativeBackend`]: the draft block is
//! addressed as block index `num_layers` of the same per-block vectors the
//! main stack uses (weight names, KV cache, DSA key cache), so it runs
//! through the same `run_layer` body rather than a second implementation,
//! and the draft/verify acceptance policy stays in
//! [`crate::model::speculative::mtp_generate`] — shared with the CPU path
//! so there is exactly one acceptance rule.
//!
//! GLM-5.2's DSA sparse attention (see `DsaGpu`) rides on the same fused
//! path: per DSA layer per token the indexer key is projected/normed/roped
//! into a per-layer MQA key cache, every cached position is scored on-device,
//! and top-k selection runs on the *host* through the same
//! `model::dsa::select_topk` the CPU path uses, before the `mla_attn_sparse`
//! kernel attends over the chosen positions. Sharing the selector means GPU
//! and CPU selection agree whenever the score ordering is stable under float
//! noise — the two paths compute the *scores* with different summation orders,
//! so scores within ~1e-6 of each other around the top-k cutoff can still
//! order differently. `--dsa off` and `seq_len <= top_k` route to the
//! untouched dense `mla_attn` kernel.
//!
//! Only `IndexerType::Full` layers compute a selection
//! ([`crate::model::DsaConfig::layer_is_scheduled`]); per arXiv 2603.12201
//! §3, a `Full` layer "retains its indexer, computes fresh T_t^(l)... and
//! performs sparse core attention on the selected subset, identical to
//! standard DSA", while a `Shared` layer "has no indexer" and "inherits the
//! index set from the nearest preceding F layer" (f(l) = max{j < l :
//! c_j = F}), applying sparse core attention with those inherited indices —
//! not densely, and not recomputed. The `Shared` layers after one attend
//! over the selection it produced, exactly as the CPU path does
//! (`model::deepseek::forward_deepseek_layer`). See
//! `DeepSeekGpuInference::dsa_layer_role`.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, LaunchConfig};

use crate::backend::{BackendError, BackendResult, GpuInference};
use crate::model::deepseek::{DeepSeekFfn, DeepSeekLayer, DeepSeekModel};
use crate::model::speculative::SpeculativeBackend;
use crate::model::streaming::{ExpertStore, VramExpertCache};
use crate::model::{ModelError, ModelResult};
use crate::tensor::Tensor;

use super::dequant_weights::{
    GpuWeightStore, upload_deepseek_layer_weights, upload_deepseek_weights,
};
use super::gpu_only::{
    add_gpu_rows, linear_gpu_rows, mla_attn_gpu_rows, mla_attn_sparse_gpu_rows,
    mla_rope_write_gpu_rows, mul_gpu_rows, norm_gpu_rows, silu_gpu_rows,
};
use super::kernels::CudaKernels;
use super::vram_uploader::{ExpertVramNames, StagingRing};

/// Maximum rows a single [`DeepSeekGpuInference::process_tokens`] call may
/// process.
///
/// Derived (GLM-5.2 phase 6d, Task 5), against the two things T actually
/// costs: streamed-expert budget pressure and per-row scratch VRAM.
///
/// **Budget.** A T-row MoE union pulls up to `T * top_k` distinct experts
/// (GLM-5.2 `top_k = 8`, so T=8 → 64). That does NOT raise
/// `ExpertStore::validate_budget`'s floor, which stays `top_k * largest
/// expert * 2` and must, since raising it with T would invalidate every
/// existing `--streaming-budget`. `chunk_union_by_budget` splits the union
/// to fit instead.
///
/// Its worst case is ONE expert per chunk, so `T * top_k` = 64 chunks per
/// MoE layer at T=8. The packer's headroom is
/// `(budget - pinned_bytes).max(max_expert)` (`store.rs`
/// `chunk_union_by_budget`), and that `.max` is the binding term: it exists
/// so a single expert larger than the remaining headroom still gets a chunk
/// of its own instead of producing empty chunks forever. Once headroom
/// collapses to `max_expert`, every expert of that size chunks alone. It is
/// tempting to argue the floor is two experts per chunk — the pinned tier
/// may only grow to `budget - working_set_floor(1)`, leaving `2 *
/// largest_expert` of budget — but that bounds the PINNED tier's growth,
/// not the packer's headroom, which is clamped independently and can sit at
/// exactly `max_expert`. So the worst case is 64 chunks, not 32. A budget
/// merely at the `top_k` floor with nothing pinned gives 4 chunks.
///
/// Chunk count changes only how the same `T * top_k` expert applications are
/// GROUPED into `get_many` calls; it changes neither the set of experts
/// applied nor the per-row reduce order, which the indexed `expert_slots`
/// fill makes independent of fetch order.
///
/// **Scratch VRAM.** Every `MAX_BATCH_ROWS *` buffer below scales linearly
/// in T. At GLM-5.2's shape (hidden 6144, 64 heads, qk_head 256, v_head 256,
/// vocab 154880, `top_k` 8) the position-independent per-row cost is ~1.4 MB
/// (of which `logits_buf` is ~0.6 MB and the new `expert_slots` ~0.2 MB) and
/// the position-dependent part — dominated by `scores_scratch`, `heads *
/// max_seq` f32 per row — is ~264 bytes per row per context position. At a
/// 128K context that is ~36 MB per row, so T=8 costs ~290 MB of scratch.
/// That is a rounding error against the ~21.5 GB device-resident dense core
/// and the multi-GB VRAM expert cache, so there is no reason to trade batch
/// width for it.
///
/// 8 therefore stands: it gives MTP's T=2 wide headroom, gives prefill a
/// batch width worth having, and costs bounded chunking plus ~290 MB.
///
/// Being wrong here still cannot cause incorrect output — only oversized
/// buffers (wasted VRAM) or unnecessary chunking (slower prefill). Task 5's
/// union does not change that: see `expert_slots`.
pub const MAX_BATCH_ROWS: usize = 8;

/// Running total of DEDUPED streamed-MoE union sizes, summed over every MoE
/// layer of every [`DeepSeekGpuInference::process_tokens`] call.
///
/// Exists because nothing else can see the dedup. The obvious candidate,
/// `StoreStats::hits + misses`, is only conditionally blind to duplicate ids:
/// `get_many_lru` dedupes misses internally, so a duplicate that is NOT
/// already resident costs nothing and never shows up — but an already-resident
/// duplicate does count a second hit, and `CacheMode::ViewOnly` counts every
/// occurrence. A counter that reads differently depending on cache mode and
/// residency cannot be asserted against, so the union length is recorded
/// directly. Dropping the `seen` dedup moves this counter on the very first
/// layer whose rows overlap.
///
/// Monotonic and never reset (same contract as
/// `crate::model::FORWARD_BATCH_PASS_COUNT`): readers take a delta around the
/// call under test. Gated to builds that can afford diagnostics — a
/// `Relaxed` `fetch_add` per MoE layer is cheap but not free, and release
/// inference has no use for it.
#[cfg(any(debug_assertions, feature = "diagnostics"))]
pub static MOE_UNION_EXPERT_TOTAL: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// The scalar shape constants one forward call's layer bodies need, read out
/// of [`crate::model::ModelConfig`] once per call.
///
/// A `Copy` bundle rather than a dozen positional arguments: `run_layer`
/// already takes four, and every one of these is the same for every layer of
/// every row of a call. Reading them once per call (not once per layer) is
/// the property the old inline locals had, and this preserves it while
/// letting the layer body move out of `process_tokens`.
#[derive(Debug, Clone, Copy)]
struct LayerDims {
    hidden_size: usize,
    heads: usize,
    qk_head: usize,
    qk_nope: usize,
    qk_rope: usize,
    v_head: usize,
    kv_lora: usize,
    norm_eps: f32,
    /// `0` when the model takes the direct `q_proj` path (no Q-LoRA), which
    /// is also the only case where nothing reads it.
    q_lora_rank: usize,
    intermediate_size: usize,
    expert_intermediate_size: usize,
    n_shared_experts: usize,
    /// Row stride of `expert_slots`: slot `(row, position)` lives at
    /// `row * top_k + position`.
    top_k: usize,
}

impl LayerDims {
    fn from_config(cfg: &crate::model::ModelConfig) -> Self {
        Self {
            hidden_size: cfg.hidden_size,
            heads: cfg.num_heads,
            qk_head: cfg.mla.qk_head_dim(),
            qk_nope: cfg.mla.qk_nope_head_dim,
            qk_rope: cfg.mla.qk_rope_head_dim,
            v_head: cfg.mla.v_head_dim,
            kv_lora: cfg.mla.kv_lora_rank,
            norm_eps: cfg.norm_eps,
            q_lora_rank: cfg.mla.q_lora_rank.unwrap_or(0),
            intermediate_size: cfg.intermediate_size,
            expert_intermediate_size: cfg.expert_intermediate_size,
            n_shared_experts: cfg.deepseek_moe.n_shared_experts,
            top_k: cfg.num_experts_per_token,
        }
    }
}

struct LayerMeta {
    has_q_lora: bool,
    is_moe: bool,
    cos_sin_mscale: f32,
    softmax_scale: f32,
}

/// Which per-row outputs a caller wants materialized and copied back.
///
/// MTP verify needs logits for every row (to check the draft against the
/// main model's own choice) but the hidden state only for the LAST row
/// (to draft the next speculation from). A `bool` cannot say that, and
/// materializing both for every row is a D2H copy per row per step that
/// the policy never reads — see `SpeculativeBackend::forward_batch`'s
/// doc, which records this as a known cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowMask {
    /// Rows whose logits are wanted. `All` for verify, `Last` for decode.
    pub logits: RowSelect,
    /// Rows whose final pre-`output_norm` hidden state is wanted.
    pub hidden: RowSelect,
}

/// Which rows of a [`RowMask`] field are wanted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowSelect {
    /// No row wants this output.
    None,
    /// Only the last row wants this output.
    Last,
    /// Every row wants this output.
    All,
}

impl RowSelect {
    /// Whether row `row` of `len` total rows wants this output.
    fn wants(self, row: usize, len: usize) -> bool {
        match self {
            RowSelect::None => false,
            RowSelect::Last => row + 1 == len,
            RowSelect::All => true,
        }
    }
}

/// One input row's materialized outputs, per the [`RowMask`] that produced
/// them. A row the mask excluded carries `None` — not an empty `Vec`, which
/// would be indistinguishable from a real (zero-length) result.
#[derive(Debug, Clone, PartialEq)]
pub struct RowOutput {
    /// This row's output logits, if [`RowMask::logits`] wanted them.
    pub logits: Option<Vec<f32>>,
    /// This row's final pre-`output_norm` hidden state, if
    /// [`RowMask::hidden`] wanted it.
    pub hidden: Option<Vec<f32>>,
}

/// Static GPU weight-tensor names for one layer, precomputed once in
/// [`DeepSeekGpuInference::from_model`] so the per-token hot path
/// (`process_token`) indexes strings instead of rebuilding them via `format!`
/// every token (AGENTS.md: hot paths avoid allocations). The per-expert name
/// vectors are populated only for MoE layers (empty otherwise) and are used by
/// the resident, non-streaming expert path.
struct LayerWeightNames {
    attn_norm: String,
    attn_q: String,
    attn_q_a: String,
    attn_q_a_norm: String,
    attn_q_b: String,
    attn_kv_a_mqa: String,
    attn_kv_a_norm: String,
    attn_kv_b: String,
    attn_output: String,
    ffn_norm: String,
    ffn_gate: String,
    ffn_up: String,
    ffn_down: String,
    ffn_gate_shexp: String,
    ffn_up_shexp: String,
    ffn_down_shexp: String,
    idx_q_b: String,
    idx_k: String,
    idx_k_norm: String,
    idx_k_norm_bias: String,
    idx_proj: String,
    expert_gate: Vec<String>,
    expert_up: Vec<String>,
    expert_down: Vec<String>,
}

impl LayerWeightNames {
    fn new(layer_idx: usize, is_moe: bool, num_experts: usize) -> Self {
        let p = format!("blk.{layer_idx}");
        let (expert_gate, expert_up, expert_down) = if is_moe {
            (
                (0..num_experts)
                    .map(|e| format!("{p}.ffn_gate_exps.{e}.weight"))
                    .collect(),
                (0..num_experts)
                    .map(|e| format!("{p}.ffn_up_exps.{e}.weight"))
                    .collect(),
                (0..num_experts)
                    .map(|e| format!("{p}.ffn_down_exps.{e}.weight"))
                    .collect(),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        Self {
            attn_norm: format!("{p}.attn_norm.weight"),
            attn_q: format!("{p}.attn_q.weight"),
            attn_q_a: format!("{p}.attn_q_a.weight"),
            attn_q_a_norm: format!("{p}.attn_q_a_norm.weight"),
            attn_q_b: format!("{p}.attn_q_b.weight"),
            attn_kv_a_mqa: format!("{p}.attn_kv_a_mqa.weight"),
            attn_kv_a_norm: format!("{p}.attn_kv_a_norm.weight"),
            attn_kv_b: format!("{p}.attn_kv_b.weight"),
            attn_output: format!("{p}.attn_output.weight"),
            ffn_norm: format!("{p}.ffn_norm.weight"),
            ffn_gate: format!("{p}.ffn_gate.weight"),
            ffn_up: format!("{p}.ffn_up.weight"),
            ffn_down: format!("{p}.ffn_down.weight"),
            ffn_gate_shexp: format!("{p}.ffn_gate_shexp.weight"),
            ffn_up_shexp: format!("{p}.ffn_up_shexp.weight"),
            ffn_down_shexp: format!("{p}.ffn_down_shexp.weight"),
            idx_q_b: format!("{p}.indexer.attn_q_b.weight"),
            idx_k: format!("{p}.indexer.attn_k.weight"),
            idx_k_norm: format!("{p}.indexer.k_norm.weight"),
            idx_k_norm_bias: format!("{p}.indexer.k_norm.bias"),
            idx_proj: format!("{p}.indexer.proj.weight"),
            expert_gate,
            expert_up,
            expert_down,
        }
    }
}

/// GPU weight-store names for the MTP draft head's non-block tensors.
///
/// `Some` exactly when [`DeepSeekModel::mtp`] is `Some`. The draft block's
/// transformer weights, KV cache, and (when it indexes) DSA key cache are NOT
/// here — they live at index `num_layers` of the same per-block vectors the
/// main stack uses, which is what lets [`DeepSeekGpuInference::draft`] reuse
/// [`DeepSeekGpuInference::run_layer`] rather than reimplement a layer. What
/// is left over is exactly the head's own five tensors.
///
/// Names, not device slices: the two scratch buffers the head needs are
/// direct fields of [`DeepSeekGpuInference`] instead, because a `&mut` to a
/// buffer inside this `Option` cannot coexist with the `&` to the name beside
/// it, while two distinct fields of `self` borrow disjointly.
struct MtpNames {
    /// `enorm(emb(token))` / `hnorm(hidden)` norm weights.
    enorm: String,
    hnorm: String,
    /// `[enorm | hnorm] -> hidden_size` fusion projection.
    eh_proj: String,
    /// Pre-logits norm (`nextn.shared_head_norm`).
    head_norm: String,
    /// Draft logits projection. On GLM-5.2's partial-block shape this is
    /// literally the main model's `output.weight` (the head is a clone of
    /// `lm_head`), which is why nothing extra had to be uploaded for it.
    head: String,
}

/// Device state for GLM-5.2's DSA sparse attention on the fused path.
/// `None` for every model without a loaded indexer or with DSA switched off
/// (`--dsa off`), in which case the forward is byte-for-byte the dense path.
struct DsaGpu {
    /// Indexer heads (`H_I`).
    h_i: usize,
    /// Per-head / per-key indexer dim (`d_I`).
    d_i: usize,
    /// Rotated dims at the end of each `d_I` row (`0` = rope disabled).
    rope_dims: usize,
    /// Selection size (`--dsa-topk`, else the model metadata's `index_topk`).
    top_k: usize,
    /// Plain-base indexer rope frequencies (no YaRN ramp), length rope_dims/2.
    inv_freq: CudaSlice<f32>,
    /// Per-layer MQA key cache `[max_seq, d_I]`. `Some` exactly for the
    /// layers that COMPUTE a selection — an `IndexerType::Full` layer
    /// (`DsaConfig::layer_is_scheduled`) that also carries loaded indexer
    /// weights. `None` for a `Shared` layer, which attends over the carried
    /// selection instead and so writes no indexer key of its own, and for a
    /// layer with no indexer at all (e.g. an MTP `nextn` block).
    key_caches: Vec<Option<CudaSlice<f32>>>,
    /// Per-layer `DsaConfig::layer_is_scheduled`, i.e. `IndexerType::Full`.
    /// Distinct from `key_caches[i].is_some()` in exactly one case: a
    /// scheduled layer with no loaded indexer weights. That layer computes
    /// nothing, but it must still CLEAR the carried selection rather than
    /// pass an earlier `Full` layer's down the stack while claiming to be
    /// the layer that defines it — the same distinction
    /// `DeepSeekModel::forward_layer` draws on the CPU path.
    scheduled: Vec<bool>,
    /// Scratch: projected key, normed key, indexer query rows, head gates.
    /// All T-wide as of Task 4 (`MAX_BATCH_ROWS * <per-row dim>`, row `r` at
    /// `r * <per-row dim>`): the indexer now runs one launch set per LAYER
    /// rather than per row, so every row's key/query/gates have to coexist
    /// for the duration of a single `dsa_select_rows` call.
    k: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    q: CudaSlice<f32>,
    w: CudaSlice<f32>,
    /// Device scores `[MAX_BATCH_ROWS * max_seq]`, row `r` at `r * max_seq`.
    /// Still scratch — produced and consumed inside one `dsa_select_rows`
    /// call — but T-wide so that all T rows' scores come back in ONE
    /// `memcpy_dtoh`. That download is a stream synchronisation, not just a
    /// transfer: one per row per `Computes` layer is what makes MTP-on-GPU
    /// lose to plain decode (21 `Full` layers x T stalls on GLM-5.2).
    scores: CudaSlice<f32>,
    /// Selected positions, `[MAX_BATCH_ROWS * max_seq]`, row `r` at offset
    /// `r * max_seq`. Unlike `k`/`k_norm`/`q`/`w`/`scores` above, this is NOT
    /// scratch local to one `dsa_select_rows` call: a `Computes` layer writes row
    /// `r`'s selection here, and the NEXT layer (if `Shared`) reads it back
    /// for that same row `r` — cross-layer, per-row state that must survive
    /// between `dsa_select_rows` and the attention kernel launch for every row in
    /// the batch, not just the last one written. GLM-5.2 phase 6d, Task 2.
    sel: CudaSlice<i32>,
    /// Reused host buffers: score download + i32 selection upload, plus the
    /// two `select_topk_into` working buffers. Pre-sized so the per-token hot
    /// path allocates nothing — `scores_host` mirrors the T-wide device
    /// `scores` layout exactly (`MAX_BATCH_ROWS * max_seq`, row `r` at
    /// `r * max_seq`); the other three are per-row working space reused
    /// across rows, so they stay `max_seq`.
    scores_host: Vec<f32>,
    sel_host: Vec<i32>,
    topk_scratch: Vec<u32>,
    topk_out: Vec<u32>,
}

/// What this engine holds weights for.
///
/// `Full` is the single-node engine: the whole `DeepSeekModel` (embedding,
/// every layer, output head, optional MTP head), entered by token id through
/// [`DeepSeekGpuInference::process_tokens`]. `Range` is a pipeline shard's
/// slice `first..first + layers.len()` of the SAME stack, entered by hidden
/// state through [`DeepSeekGpuInference::process_hidden`]: no embedding, no
/// head, no MTP. Every per-block vector on the engine (`layer_meta`,
/// `layer_names`, `k_caches`, ...) is indexed by `layer_idx - first` (see
/// [`DeepSeekGpuInference::local`]); weight names and the expert store are
/// keyed by the ABSOLUTE layer index either way, which is what lets a shard
/// share the checkpoint's `blk.{idx}.*` names and `*.llrs-usage` heat with a
/// single-node run.
enum GpuBlocks {
    /// Boxed: a `DeepSeekModel` is a few KB of struct, a `Range` is three
    /// words, and one `GpuBlocks` lives on every engine -- so the indirection
    /// costs a pointer hop on the cold construction path and saves the enum
    /// (and with it every `DeepSeekGpuInference`) from carrying the larger
    /// variant's footprint.
    Full(Box<DeepSeekModel>),
    Range {
        layers: Vec<DeepSeekLayer>,
        first: usize,
    },
}

impl GpuBlocks {
    fn first_layer(&self) -> usize {
        match self {
            GpuBlocks::Full(_) => 0,
            GpuBlocks::Range { first, .. } => *first,
        }
    }
    fn main_layers(&self) -> &[DeepSeekLayer] {
        match self {
            GpuBlocks::Full(m) => m.layers(),
            GpuBlocks::Range { layers, .. } => layers,
        }
    }
    fn mtp(&self) -> Option<&crate::model::deepseek::MtpHead> {
        match self {
            GpuBlocks::Full(m) => m.mtp(),
            GpuBlocks::Range { .. } => None,
        }
    }
    fn embed(&self, token: u32) -> BackendResult<Tensor> {
        match self {
            GpuBlocks::Full(m) => m
                .embed_token_pub(token)
                .map_err(|e| BackendError::OperationFailed(format!("embed: {e}"))),
            GpuBlocks::Range { first, layers } => Err(BackendError::Unsupported(format!(
                "this engine holds layer range {}..{} only (a pipeline shard): it has no \
                 embedding table, so it cannot be entered by token id — use \
                 process_hidden",
                first,
                first + layers.len()
            ))),
        }
    }
}

/// What a shard-range forward returns: the hidden rows after the range's
/// last block, and the per-row DSA selection in force at that point (`None`
/// for a row attending densely). Both are indexed by row, so the two halves
/// stay aligned with the `[T, hidden]` block that went in.
pub type HiddenRows = (Vec<f32>, Vec<Option<Vec<u32>>>);

/// Per-block device cache lengths (in f32 elements), recorded at build time.
///
/// A pipeline shard allocates one attention cache set per sequence it
/// serves; sizing those from the buffers the builder actually produced —
/// rather than recomputing the shapes from `ModelConfig` a second time —
/// is what keeps a per-sequence set and the engine's own set from drifting
/// apart if the builder's geometry ever changes.
struct CacheGeometry {
    /// `k_caches[i].len()`, one entry per block.
    k: Vec<usize>,
    /// `v_caches[i].len()`, one entry per block.
    v: Vec<usize>,
    /// `dsa.key_caches[i]`'s length; `None` for a block that has no indexer
    /// key cache (a `Shared` layer, a layer with no indexer, the MTP block),
    /// so a per-sequence set reproduces the same `None`s and
    /// `dsa_layer_role` keeps answering what it answered before.
    dsa_key: Vec<Option<usize>>,
}

/// One sequence's device-resident attention state on a pipeline shard: the
/// per-block MLA K/V caches and the per-block DSA indexer key caches.
///
/// The shard's `SequenceTable` owns these, keyed by the coordinator's
/// sequence id, exactly as it owns an `MlaKvCache` on the CPU path;
/// [`DeepSeekGpuInference::process_hidden_in`] swaps one into the engine for
/// the duration of a forward. Dropping it frees the device buffers, which is
/// how a `Reset` (or an LRU eviction) gives a sequence's VRAM back.
///
/// Weights are NOT here: every sequence on a shard runs the same layer
/// range, and the uploaded weights are what makes the fused path worth
/// having, so they stay on the engine and are shared.
pub struct GpuSequenceCache {
    k_caches: Vec<CudaSlice<f32>>,
    v_caches: Vec<CudaSlice<f32>>,
    dsa_key_caches: Vec<Option<CudaSlice<f32>>>,
    /// Positions written so far, i.e. `start_pos + rows` of the last forward
    /// that used this cache. Reported, not enforced: the shard's
    /// `SequenceTable` decides which sequence a position belongs to.
    seq_len: usize,
    /// Set when a forward on this cache did not return `Ok` — an error, or a
    /// panic caught by `process_hidden_in`'s restore guard.
    ///
    /// A forward is NOT atomic in the KV: `process_hidden_chunked` writes
    /// chunk by chunk, and within one chunk `run_layer` writes layer by
    /// layer, while `seq_len` only advances once the whole call succeeds.
    /// A failure partway therefore leaves some layers (and some positions)
    /// holding the aborted attempt's keys while the reported position still
    /// points before them. Retrying at the reported position rewrites the
    /// early ones and leaves the later ones stale: attention then mixes two
    /// different forwards' keys and the answer is quietly degraded, with no
    /// error anywhere. Refusing every later forward instead turns that into
    /// one loud `aborted` the coordinator can act on; the sequence recovers
    /// by restarting at position 0 (or after a `Reset`), which drops this
    /// cache and builds a fresh one.
    poisoned: bool,
}

impl GpuSequenceCache {
    /// Device bytes this sequence holds. The number the shard's `Health`
    /// reports as `memory_used`, so an operator can see what raising
    /// `max_sequences` costs in VRAM.
    pub fn memory_usage(&self) -> usize {
        let f32s: usize = self
            .k_caches
            .iter()
            .chain(self.v_caches.iter())
            .map(|c| c.len())
            .chain(
                self.dsa_key_caches
                    .iter()
                    .filter_map(|c| c.as_ref().map(|c| c.len())),
            )
            .sum();
        f32s * std::mem::size_of::<f32>()
    }

    /// Positions this sequence has written.
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Whether a forward on this cache failed partway and left the KV
    /// inconsistent with [`Self::seq_len`]. See the `poisoned` field: the
    /// only recovery is to drop the cache and start the sequence again.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Refuse to run against a cache whose KV cannot be trusted.
    fn ensure_usable(&self) -> BackendResult<()> {
        if self.poisoned {
            return Err(BackendError::OperationFailed(format!(
                "this sequence's GPU KV cache is poisoned: a forward failed after writing \
                 part of the KV past position {}, so any further forward would attend over \
                 a mix of two attempts' keys. Restart the sequence at position 0.",
                self.seq_len
            )));
        }
        Ok(())
    }

    /// Record that a forward wrote the KV consistently through `end_pos`.
    fn commit(&mut self, end_pos: usize) {
        self.seq_len = end_pos;
        self.poisoned = false;
    }

    /// Record that a forward touched the KV and did not complete.
    fn poison(&mut self) {
        self.poisoned = true;
    }
}

/// Cap on the default VRAM budget for streamed experts when
/// `--streaming-vram-budget` is not given: 12 GiB (comfortably under a 24 GB
/// card's free VRAM after the resident dense core, KV and workspace). Below
/// the cap the default is `streaming::derived_expert_budget` — three
/// quarters of what the cache may use (free plus what it already holds)
/// after 1 GiB of headroom for per-token allocations — so a smaller card is
/// not over-committed. The pinned sub-tier, a quarter of the budget, comes
/// out of the same figure. 0 if the device cannot report free memory, which
/// degrades to holding only the expert in use.
const DEFAULT_EXPERT_VRAM_CAP: u64 = 12 * 1024 * 1024 * 1024;

/// Host-side scratch for the streamed MoE fetch, reused across layers and
/// calls so the per-layer union/fill bookkeeping allocates nothing once
/// warm. Every buffer is cleared before use; taken out of the engine with
/// `std::mem::take` for the duration of one layer (the expert application
/// borrows `self` mutably) and put back afterwards.
#[derive(Default)]
struct StreamedMoeScratch {
    seen: std::collections::HashSet<usize>,
    union: Vec<usize>,
    filled_slots: Vec<bool>,
    to_fetch: Vec<usize>,
    vram_hits: Vec<usize>,
}

pub struct DeepSeekGpuInference {
    blocks: GpuBlocks,
    cfg: crate::model::ModelConfig,
    layer_meta: Vec<LayerMeta>,
    /// Static per-layer GPU weight names, precomputed once (see
    /// [`LayerWeightNames`]) so `process_token` allocates no name strings.
    layer_names: Vec<LayerWeightNames>,
    stream: Arc<CudaStream>,
    kernels: CudaKernels,
    weights: GpuWeightStore,
    /// Present only under `--streaming` + CUDA on the DeepSeek path: the RAM
    /// expert store (NVMe → page cache → RAM tier). `None` = experts are
    /// pre-uploaded resident (unchanged non-streaming behavior).
    expert_store: Option<Arc<ExpertStore>>,
    /// VRAM expert cache (spec §3). Inert when `expert_store` is `None`.
    /// An explicit `--streaming-vram-budget` is kept as given; a default
    /// one is re-derived from free VRAM at every sequence start (`reset`),
    /// whenever a fresh per-sequence cache set is allocated
    /// (`take_sequence_cache`; not when the engine's own set is handed over
    /// by the first call), and on `restore_device_caches`.
    vram_cache: VramExpertCache<ExpertVramNames>,
    /// Test seam: make the next `alloc_sequence_cache` fail as if out of
    /// VRAM (see `fail_next_sequence_cache_alloc`).
    fail_next_sequence_cache_alloc: bool,
    /// Async staging ring (Task 6): overlaps VRAM expert uploads with GPU
    /// compute via a dedicated copy stream. `Some` only when `expert_store`
    /// is `Some` (streaming enabled) — inert (and unallocated) otherwise.
    /// Falls back to the synchronous upload path transparently on any
    /// per-tensor ineligibility (see `vram_uploader.rs` module doc).
    upload_ring: Option<StagingRing>,
    /// Reused bookkeeping for the streamed MoE fetch (see
    /// [`StreamedMoeScratch`]).
    moe_scratch: StreamedMoeScratch,
    max_seq: usize,
    pos: usize,

    /// True only for the duration of a `draft_head_step`'s draft-block
    /// `run_layer` (phase 7: MTP-aware heat exclusion). When set, the MoE
    /// streaming fetch uses `ExpertStore::get_many_speculative` so a
    /// speculative draft's experts warm the cache but do NOT accumulate
    /// routing heat — a rejected draft must not pollute the persisted usage
    /// profile with experts the main model never committed to.
    drafting: bool,

    // Per-layer KV caches: K [heads, max_seq, qk_head], V [heads, max_seq, v_head].
    k_caches: Vec<CudaSlice<f32>>,
    v_caches: Vec<CudaSlice<f32>>,

    /// Shapes of `k_caches` / `v_caches` / `dsa.key_caches`, so a pipeline
    /// shard can allocate additional per-sequence sets ([`GpuSequenceCache`])
    /// identical to the ones built here.
    cache_geometry: CacheGeometry,
    /// True while `k_caches` / `v_caches` / `dsa.key_caches` are held by a
    /// [`GpuSequenceCache`] instead of by the engine, i.e. between
    /// `take_sequence_cache` and the swap inside `process_hidden_in`. Every
    /// forward entry point refuses to run in that state rather than indexing
    /// the empty vectors left behind.
    caches_detached: bool,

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
    /// Per-(row, selected-position) routed-expert output slots for the
    /// STREAMED MoE path, `[MAX_BATCH_ROWS * top_k, hidden_size]`, slot
    /// `(row, position)` at `(row * top_k + position) * hidden_size`.
    ///
    /// Unioning the fetch across rows means an expert arrives when its
    /// budget chunk happens to be fetched, which is not any row's selection
    /// order. Accumulating into `ffn_accum` as experts arrive would therefore
    /// reorder every row's float reduce and silently perturb the output.
    /// Writing into an INDEXED slot instead makes fill order irrelevant —
    /// the same property `model::moe::fill_union_expert_slots` relies on on
    /// the CPU side — so the reduce below can still run strictly in each
    /// row's own selection order.
    ///
    /// The resident (non-streaming) path never fetches, applies experts in
    /// selection order already, and so keeps accumulating straight out of
    /// `ffn_down` without touching this buffer.
    ///
    /// Oracle:
    /// `gpu_streamed_t2_reduces_slots_in_selection_order_not_arrival_order`
    /// in `tests/glm_dsa_gpu.rs`, which needs a `top_k = 3` fixture — a
    /// two-position reduce out of a zeroed `ffn_accum` is `0 + a + b`, and
    /// IEEE-754 addition of two terms is commutative bit-for-bit, so at
    /// `top_k = 2` an arrival-order reduce is genuinely indistinguishable.
    expert_slots: CudaSlice<f32>,
    scores_scratch: CudaSlice<f32>,
    logits_buf: CudaSlice<f32>,

    /// Per-row absolute causal position for the batched attention kernels
    /// (GLM-5.2 phase 6d, Task 3): `positions[row] = start_pos + row`,
    /// uploaded once per `process_tokens` call (identical for every layer,
    /// unlike `sel_lens_buf` below) and read by `mla_rope_write_rows`/
    /// `mla_attn_rows` as a DEVICE ARRAY — never a scalar base — so that
    /// causality rests on each row's own position, not a shared/derived
    /// bound. Sized `MAX_BATCH_ROWS`, not `max_seq`: one entry per row in
    /// this batch, not one per cached position.
    positions_buf: CudaSlice<i32>,
    /// Per-row DSA selection length for `mla_attn_sparse_rows`, indexed the
    /// same way as `positions_buf`. Unlike `positions_buf` this is
    /// re-uploaded every layer: which rows are sparse (and how long their
    /// selections are) is a per-layer, per-row fact (`carried_selection`),
    /// not a per-token constant. Entries for rows attending densely this
    /// layer are never read (the dense run uses `mla_attn_rows` instead).
    sel_lens_buf: CudaSlice<i32>,

    /// DSA sparse-attention state (GLM-5.2). `None` = dense attention.
    dsa: Option<DsaGpu>,

    /// MTP draft-head weight names. `None` = this model cannot draft, and
    /// [`GpuInference::as_speculative`] answers `None` so `--mtp` falls back
    /// to plain decode rather than half-running a head that is not there.
    mtp: Option<MtpNames>,
    /// `[2 * hidden_size]`: `enorm(emb(token))` in row 0 and
    /// `hnorm(hidden)` in row 1, so `eh_proj` (whose input width IS
    /// `2 * hidden_size`) reads the concatenation as one row without a
    /// separate concat kernel or a host round-trip. Length 1 (the `alloc`
    /// floor) when no MTP head is loaded.
    mtp_fused: CudaSlice<f32>,
    /// `[hidden_size]`: the main model's hidden state as handed to
    /// [`crate::model::speculative::SpeculativeBackend::draft`]. A dedicated
    /// buffer rather than `hidden_alt`, which the draft's own layer pass
    /// overwrites on its first residual add — while `hnorm` still needs to
    /// read this. Length 1 when no MTP head is loaded.
    mtp_hidden_in: CudaSlice<f32>,
}

/// What one layer does with the DSA selection carried through a single
/// token's layer loop. Mirrors the three cases `DeepSeekModel::forward_layer`
/// distinguishes on the CPU path; naming them keeps the "a `Shared` layer is
/// not a dense layer" distinction explicit rather than implied by a `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DsaLayerRole {
    /// `IndexerType::Full` with loaded indexer weights: runs the indexer and
    /// OVERWRITES the carried selection with its answer — including with
    /// `None` when `seq_len <= top_k`, which is dense-equivalent.
    Computes,
    /// `IndexerType::Full` but nothing to compute with: DSA is off, or the
    /// layer carries no indexer weights. Clears the carried selection, so a
    /// preceding `Full` layer's answer cannot slide past the layer that was
    /// supposed to replace it.
    ClearsCarried,
    /// `IndexerType::Shared`: has no indexer of its own (arXiv 2603.12201
    /// §3) and attends over whatever the most recent `Full` layer of this
    /// same token selected. Dense only when there is nothing carried (no
    /// `Full` layer has run yet at this position, or the last one was below
    /// `top_k`).
    ReusesCarried,
}

/// Row count of a `[T, hidden_size]` hidden-state batch, with the two shape
/// checks every hidden-state entry point shares.
///
/// `caller` names the entry point in the message. All of
/// [`DeepSeekGpuInference::process_hidden`],
/// [`DeepSeekGpuInference::process_hidden_rows`] and
/// `process_hidden_chunked` reject exactly these shapes, and while the check
/// was copied into each of them every message said `process_hidden:` — so a
/// bug report could not say which entry point the bad shape came in through,
/// which is the one thing the message exists to tell you.
///
/// `carried_in_len` is `None` for the single-selection entry point, whose
/// carried argument is one optional selection rather than one per row and
/// which therefore has its own arity rule.
fn hidden_batch_rows(
    caller: &str,
    hidden: &[f32],
    hidden_size: usize,
    carried_in_len: Option<usize>,
) -> BackendResult<usize> {
    if hidden_size == 0 || !hidden.len().is_multiple_of(hidden_size) {
        return Err(BackendError::OperationFailed(format!(
            "{caller}: {} values is not a whole number of {hidden_size}-wide rows",
            hidden.len()
        )));
    }
    let t = hidden.len() / hidden_size;
    if let Some(carried) = carried_in_len
        && carried != t
    {
        return Err(BackendError::OperationFailed(format!(
            "{caller}: {carried} carried DSA selections for {t} hidden rows"
        )));
    }
    Ok(t)
}

/// What DSA state one engine's layer range needs. Decided once at
/// construction by [`dsa_engine_mode`] and then expressed entirely by the
/// shape of the `DsaGpu` that gets built, so no later code has to re-derive
/// "does this range compute selections or only inherit them?".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DsaMode {
    /// No sparse attention anywhere on this engine: `--dsa off` / a zero
    /// top-k, or a model that carries no indexer config at all. `dsa` stays
    /// `None` and every layer is [`DsaLayerRole::ClearsCarried`].
    Off,
    /// This range carries at least one indexer, so it computes selections on
    /// its `Full` layers and reuses them on its `Shared` ones. The single-node
    /// case, and any shard whose slice contains a `Full` layer.
    Computes(usize),
    /// The model selects sparsely but NO layer in this range carries an
    /// indexer: a pipeline shard whose slice fell entirely inside a run of
    /// `Shared` layers. Every layer here attends over the selection the
    /// upstream stage computed and passes it on untouched.
    ///
    /// Only a pipeline shard can be in this state — a single-node engine's
    /// range is the whole stack, whose first layer is always `Full`.
    CarriedOnly(usize),
}

/// [`DsaMode`] from the three facts that decide it, as plain values so the
/// choice is exercisable without a CUDA device or a checkpoint.
///
/// `model_has_dsa` is `ModelConfig::dsa.is_some()` and is what keeps
/// `--dsa-topk` pointed at a model with no indexers from being read as
/// "somebody upstream is selecting": there is no upstream selection on such
/// a model, and inventing `CarriedOnly` for it would allocate a `sel` buffer
/// nothing ever writes.
fn dsa_engine_mode(
    dsa_top_k: Option<usize>,
    model_has_dsa: bool,
    range_has_indexer: bool,
) -> DsaMode {
    match dsa_top_k {
        Some(top_k) if top_k > 0 && range_has_indexer => DsaMode::Computes(top_k),
        Some(top_k) if top_k > 0 && model_has_dsa => DsaMode::CarriedOnly(top_k),
        _ => DsaMode::Off,
    }
}

/// One layer's DSA-relevant shape, reduced to plain integers and a bool so
/// [`validate_dsa_supported`] is exercisable without a CUDA device, a GGUF
/// fixture, or a real `DsaIndexer`.
struct DsaLayerShape {
    /// `(index_n_heads, index_head_dim, rope_dims)`; `None` = no indexer on
    /// this layer (e.g. an MTP `nextn` block).
    indexer_dims: Option<(usize, usize, usize)>,
    /// True when the layer takes the MLA Q-LoRA path
    /// (`q_a_proj` → `q_a_norm` → `q_b_proj`) rather than a direct `q_proj`.
    /// This is [`LayerMeta::has_q_lora`], whose name reads backwards from its
    /// definition (`q_proj.is_none()`) — hence the explicit field name here.
    uses_q_lora: bool,
    /// True when this layer's indexer `k_norm.bias` tensor carries a name.
    /// Meaningless (and ignored) when `indexer_dims` is `None`.
    k_norm_bias_named: bool,
}

/// Rejects DSA models the fused GPU path cannot honor, before any device state
/// is allocated. No-op for models without indexers.
///
/// Four things are checked, all of which would otherwise be silent corruption
/// rather than an error:
///
/// 1. **Q-LoRA.** The indexer's query rows are `attn_q_b` applied to the
///    *normalized Q-LoRA latent* (`qa_norm_buf`). A layer that projects Q
///    directly from the hidden state never writes that buffer, so `dsa_select_rows`
///    would score keys against whatever a previous Q-LoRA layer left behind.
///    The CPU builder rejects the same shape with a `ConfigError`.
/// 2. **Uniform indexer geometry.** [`DsaGpu`]'s scratch and per-layer key
///    caches are sized once from the first indexer's dims, so a later indexer
///    with different dims would be scored with the wrong shapes into undersized
///    buffers.
/// 3. **A named `k_norm.bias`.** The indexer key is LayerNorm'd, not
///    RMSNorm'd, and `norm_gpu` picks between the two purely on whether the
///    bias name is present in the [`GpuWeightStore`] — while `upload_*`'s
///    per-tensor closure silently skips any tensor with no name. An unnamed
///    bias therefore degrades the indexer to RMSNorm (dropping the learned
///    shift) with no error anywhere, producing quietly wrong indexer keys and
///    hence a wrong selection. Not reachable through today's GGUF/SafeTensors
///    loaders, which always name what they load; checked here so it stays
///    unreachable.
/// 4. **`rope_dims <= index_head_dim`.** The `dsa_rope` kernel addresses the
///    rotary slice as `data + r * d_i + (d_i - rope_dims)`, with both operands
///    `int`: a `rope_dims` wider than `d_i` makes that offset *negative* and
///    the kernel writes outside the key/query buffers entirely — device memory
///    corruption with no error reported anywhere. (The CPU twin,
///    `DsaIndexer::apply_partial_rope`, computes the same offset on `usize`
///    and underflow-panics instead; it rejects this shape at construction, see
///    `model::deepseek`.) `rope_dims` and `index_head_dim` come from two
///    unrelated metadata keys (`{arch}.rope.dimension_count` and
///    `{arch}.attention.indexer.key_length`), so nothing else forces the
///    relationship.
fn validate_dsa_supported(
    q_lora_rank: Option<usize>,
    layers: &[DsaLayerShape],
) -> BackendResult<()> {
    let Some(first_dims) = layers.iter().find_map(|l| l.indexer_dims) else {
        return Ok(()); // No indexers: nothing DSA-specific to honor.
    };
    if q_lora_rank.is_none() {
        return Err(BackendError::Unsupported(
            "DSA indexer requires the MLA layer's Q-LoRA path (q_lora_rank)".into(),
        ));
    }
    for (idx, layer) in layers.iter().enumerate() {
        let Some(dims) = layer.indexer_dims else {
            continue;
        };
        let (_, d_i, rope_dims) = dims;
        if rope_dims > d_i {
            return Err(BackendError::Unsupported(format!(
                "layer {idx}: DSA indexer rope_dims {rope_dims} exceeds index_head_dim \
                 {d_i}; the partial-rope offset (index_head_dim - rope_dims) would be \
                 negative and dsa_rope would write outside the indexer key/query buffers"
            )));
        }
        if !layer.uses_q_lora {
            return Err(BackendError::Unsupported(format!(
                "layer {idx}: DSA indexer requires the MLA layer's Q-LoRA path \
                 (q_a_proj/q_a_norm/q_b_proj), but this layer projects Q directly"
            )));
        }
        if dims != first_dims {
            return Err(BackendError::Unsupported(format!(
                "layer {idx}: DSA indexer dims {dims:?} differ from the first indexer's \
                 {first_dims:?} (index_n_heads, index_head_dim, rope_dims); per-layer \
                 indexer geometry is not supported on the fused GPU path"
            )));
        }
        if !layer.k_norm_bias_named {
            return Err(BackendError::Unsupported(format!(
                "layer {idx}: DSA indexer k_norm.bias has no tensor name, so it cannot be \
                 uploaded or looked up; the indexer key would silently be RMSNorm'd instead \
                 of LayerNorm'd"
            )));
        }
    }
    Ok(())
}

impl DeepSeekGpuInference {
    /// Fused engine over `layers`, which are blocks `first_layer..first_layer
    /// + layers.len()` of a model described by `cfg` — the pipeline-shard
    /// form of [`Self::from_model`]. Entered through [`Self::process_hidden`].
    ///
    /// `dsa_top_k` plays the role `DeepSeekModel::dsa_top_k` plays for the
    /// full model (`None` = dense attention everywhere, `--dsa off`); a shard
    /// gets it from the coordinator's `Configure`, not from a model it does
    /// not own.
    pub fn from_layer_range(
        layers: Vec<DeepSeekLayer>,
        first_layer: usize,
        cfg: crate::model::ModelConfig,
        max_seq: usize,
        expert_store: Option<Arc<ExpertStore>>,
        vram_budget: Option<u64>,
        dsa_top_k: Option<usize>,
    ) -> BackendResult<Self> {
        if layers.is_empty() {
            return Err(BackendError::Unsupported(
                "from_layer_range: an empty layer range has nothing to run".into(),
            ));
        }
        if first_layer + layers.len() > cfg.num_layers {
            return Err(BackendError::Unsupported(format!(
                "from_layer_range: layers {}..{} exceed the model's {} layers",
                first_layer,
                first_layer + layers.len(),
                cfg.num_layers
            )));
        }
        Self::build(
            GpuBlocks::Range {
                layers,
                first: first_layer,
            },
            cfg,
            max_seq,
            expert_store,
            vram_budget,
            dsa_top_k,
        )
    }

    pub fn from_model(
        model: DeepSeekModel,
        max_seq: usize,
        expert_store: Option<Arc<ExpertStore>>,
        vram_budget: Option<u64>,
    ) -> BackendResult<Self> {
        // Supported-configuration boundary, not a stub. `draft_head_step`
        // embeds the drafted token with `model.embed_token_pub`, i.e. the MAIN
        // model's `token_embd` — correct for GLM-5.2's partial-block shape,
        // where the head's table IS a clone of the main one, and wrong for a
        // full-MTP DeepSeek-V3/Kimi block that ships its own
        // `blk.<num_layers>.nextn.token_embd`.
        //
        // Rejecting rather than diverging, because the divergence is
        // undetectable from the output: `mtp_generate` is exact by
        // construction (every emitted token is the main model's own sample;
        // drafts only ever propose), so drafting from the wrong embeddings
        // changes nothing but the acceptance rate — `--mtp --gpu` would
        // quietly become SLOWER than plain decode with no error anywhere.
        //
        // Rejecting rather than uploading, because `mtp.token_embd` is
        // deliberately not sent to the device (see the MTP arm of
        // `src/backend/cuda/dequant_weights.rs`), so nothing resident could
        // satisfy the CPU semantics today, and a vocab x hidden f32 table is
        // 3.7 GB at GLM's dimensions. Putting one on the device belongs to
        // whichever ticket brings DeepSeek/Kimi GPU MTP up, not here.
        //
        // The flag comes from the loader because the two shapes are
        // indistinguishable afterwards — same dims, same dtype, possibly the
        // same values. See `MtpHead::shares_main_token_embd`.
        //
        // Checked before the CUDA context and the weight upload so an
        // unsupported checkpoint fails in microseconds rather than after a
        // multi-gigabyte transfer.
        if model.mtp().is_some_and(|head| !head.shares_main_token_embd) {
            return Err(BackendError::Unsupported(
                "this checkpoint's MTP head carries its own token_embd \
                 (blk.<num_layers>.nextn.token_embd, the full-MTP \
                 DeepSeek-V3/Kimi shape); GPU MTP currently supports only the \
                 GLM-style shape whose nextn block shares the main model's \
                 token_embd, because the fused draft path embeds from the main \
                 table. Run this model's MTP on the CPU path."
                    .into(),
            ));
        }

        let cfg = model.config().clone();
        let dsa_top_k = model.dsa_top_k();
        Self::build(
            GpuBlocks::Full(Box::new(model)),
            cfg,
            max_seq,
            expert_store,
            vram_budget,
            dsa_top_k,
        )
    }

    /// Shared constructor body of [`Self::from_model`] and
    /// [`Self::from_layer_range`]. Everything per-block below is built over
    /// `blocks` in stack order, so a `Range` allocates state for its own
    /// layers only; absolute layer indices (weight names, DSA scheduling, the
    /// expert store) come from `blocks.first_layer() + i`.
    fn build(
        blocks: GpuBlocks,
        cfg: crate::model::ModelConfig,
        max_seq: usize,
        expert_store: Option<Arc<ExpertStore>>,
        vram_budget: Option<u64>,
        dsa_top_k: Option<usize>,
    ) -> BackendResult<Self> {
        let ctx = cudarc::driver::CudaContext::new(0)
            .map_err(|e| BackendError::InitializationFailed(format!("CUDA init: {e}")))?;
        let stream = ctx.default_stream();
        let kernels = CudaKernels::new(Arc::clone(&ctx))?;

        let first_layer = blocks.first_layer();
        let weights = match &blocks {
            GpuBlocks::Full(model) => {
                tracing::info!("uploading DeepSeek weights to GPU (fused path)");
                upload_deepseek_weights(Arc::clone(&stream), model)?
            }
            GpuBlocks::Range { layers, first } => {
                tracing::info!(
                    "uploading DeepSeek layers {}..{} to GPU (fused path)",
                    first,
                    first + layers.len()
                );
                upload_deepseek_layer_weights(Arc::clone(&stream), layers)?
            }
        };
        let vram_mb = weights.vram_usage() as f64 / (1024.0 * 1024.0);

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

        // Every block this path can run, main stack first and the MTP draft
        // block LAST when one is loaded — the draft block lives at
        // `blk.{num_layers}` (`ModelConfig::num_nextn_predict_layers > 0`,
        // set up by `build_deepseek_layer` at that very index), so appending
        // it here makes its index into every per-block vector below equal
        // `cfg.num_layers`. That is the same index
        // `DsaConfig::layer_is_scheduled` is asked about for it, which is why
        // the draft block can reuse the main per-layer machinery wholesale
        // instead of getting a parallel copy of it.
        //
        // Gated on a LOADED head (`DeepSeekModel::mtp`), not on
        // `num_nextn_predict_layers > 0`: a head the loader dropped (e.g.
        // quantized below the MTP floor) is never drafted from, so a model
        // that declares MTP but did not load it allocates nothing extra.
        let block_refs: Vec<&crate::model::deepseek::DeepSeekLayer> = blocks
            .main_layers()
            .iter()
            .chain(blocks.mtp().map(|m| &m.block))
            .collect();

        // One K/V pair per block. The draft block's pair (Task 7, Step 2) is
        // sized exactly as any single main layer's and is never written by
        // the main stack: `process_tokens` only ever loops `0..num_layers`,
        // and only `draft` addresses index `num_layers`.
        let mut k_caches = Vec::with_capacity(block_refs.len());
        let mut v_caches = Vec::with_capacity(block_refs.len());
        for _ in 0..block_refs.len() {
            k_caches.push(alloc(heads * max_seq * qk_head)?);
            v_caches.push(alloc(heads * max_seq * v_head)?);
        }

        // The rope inv_freq (YaRN-scaled) is precomputed on every MlaLayer;
        // all layers share it. Same for the cos/sin mscale.
        let first_mla = &block_refs[0].mla;
        let inv_freq = stream
            .clone_htod(&first_mla.rope_inv_freq)
            .map_err(|e| BackendError::AllocationFailed(format!("{e}")))?;

        let layer_meta: Vec<LayerMeta> = block_refs
            .iter()
            .map(|l| LayerMeta {
                has_q_lora: l.mla.q_proj.is_none(),
                is_moe: matches!(l.ffn, DeepSeekFfn::Moe(_)),
                cos_sin_mscale: l.mla.rope_cos_sin_mscale,
                softmax_scale: l.mla.softmax_scale,
            })
            .collect();

        // Precompute the static per-layer weight-tensor names once so the
        // per-token hot path never rebuilds them via `format!`.
        let layer_names: Vec<LayerWeightNames> = layer_meta
            .iter()
            .enumerate()
            .map(|(i, m)| LayerWeightNames::new(first_layer + i, m.is_moe, cfg.num_experts))
            .collect();

        let expert_inter = cfg.expert_intermediate_size.max(1);
        let dense_inter = cfg.intermediate_size.max(expert_inter);
        // Shared experts are stored fused: n_shared * expert_inter wide.
        let shexp_inter = cfg.deepseek_moe.n_shared_experts.max(1) * expert_inter;
        let ffn_inter = dense_inter.max(shexp_inter);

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
                    tracing::warn!(
                        "async VRAM upload ring unavailable ({e}); falling back to synchronous expert uploads"
                    );
                    None
                }
            }
        } else {
            None
        };

        // DSA (GLM-5.2): active only when the model carries indexers AND the
        // runtime top-k is set (`--dsa off` clears it).
        let local_indexer = blocks.main_layers().iter().find_map(|l| l.dsa.as_ref());
        let dsa = match (
            dsa_engine_mode(dsa_top_k, cfg.dsa.is_some(), local_indexer.is_some()),
            local_indexer,
        ) {
            // DSA is on for the model, but no layer in THIS range carries an
            // indexer — a pipeline shard whose slice fell entirely inside a
            // run of `Shared` layers. It still needs DSA state: its layers
            // attend sparsely over the selection the upstream stage computed
            // (arXiv 2603.12201 §3, and `forward_deepseek_layer_gated` on the
            // CPU path), and that selection has to reach the next stage
            // unchanged. All of that falls out of a `DsaGpu` whose
            // `key_caches` are empty and whose `scheduled` flags are all
            // false: `dsa_layer_role` then answers `ReusesCarried` for every
            // layer, `process_hidden_rows` uploads `carried_in` into `sel`
            // and reads `carried_out` back out of it, and the attention
            // dispatch takes the sparse kernel. Only `sel` is sized for real
            // work — the indexer scratch (`k`/`k_norm`/`q`/`w`/`scores` and
            // their host mirrors) is never touched, because nothing here
            // computes a selection, so it collapses to the `alloc` floor.
            (DsaMode::CarriedOnly(top_k), _) => Some(DsaGpu {
                h_i: 0,
                d_i: 0,
                rope_dims: 0,
                top_k,
                inv_freq: alloc(0)?,
                key_caches: (0..block_refs.len()).map(|_| None).collect(),
                scheduled: vec![false; block_refs.len()],
                k: alloc(0)?,
                k_norm: alloc(0)?,
                q: alloc(0)?,
                w: alloc(0)?,
                scores: alloc(0)?,
                sel: stream
                    .alloc_zeros::<i32>(MAX_BATCH_ROWS * max_seq)
                    .map_err(|e| BackendError::AllocationFailed(format!("{e}")))?,
                scores_host: Vec::new(),
                sel_host: Vec::new(),
                topk_scratch: Vec::new(),
                topk_out: Vec::new(),
            }),
            (DsaMode::Computes(top_k), Some(first)) => {
                let (h_i, d_i) = (first.index_n_heads, first.index_head_dim);

                validate_dsa_supported(
                    cfg.mla.q_lora_rank,
                    &block_refs
                        .iter()
                        .zip(&layer_meta)
                        .map(|(l, m)| DsaLayerShape {
                            indexer_dims: l
                                .dsa
                                .as_ref()
                                .map(|d| (d.index_n_heads, d.index_head_dim, d.rope_dims)),
                            uses_q_lora: m.has_q_lora,
                            k_norm_bias_named: l
                                .dsa
                                .as_ref()
                                .is_some_and(|d| d.k_norm.bias.name().is_some()),
                        })
                        .collect::<Vec<_>>(),
                )?;

                let inv_freq = stream
                    .clone_htod(&first.rope_inv_freq)
                    .map_err(|e| BackendError::AllocationFailed(format!("{e}")))?;
                // Only an `IndexerType::Full` layer gets a key cache: it is
                // the layer that computes a selection, and the `Shared`
                // layers after it reuse that selection rather than indexing
                // (or attending densely) on their own. Same rule the CPU
                // path applies via `DeepSeekModel::dsa_layer_is_scheduled`,
                // so both backends compute on exactly the same layers — the
                // premise of the whole fused DSA path.
                let scheduled: Vec<bool> = (0..block_refs.len())
                    .map(|i| {
                        cfg.dsa
                            .as_ref()
                            .is_some_and(|d| d.layer_is_scheduled(first_layer + i))
                    })
                    .collect();
                // `index_share_for_mtp_iteration` (CAI-31): when set, the
                // draft block skips its own indexer and attends DENSELY over
                // its own private cache — it is a skip, not a transplant of
                // the main stack's selection (see `DsaConfig`'s field doc and
                // `MtpHead::forward`). Withholding the draft block's indexer
                // key cache is how that skip is expressed here: with no key
                // cache but `scheduled` still true, `dsa_layer_role` answers
                // `ClearsCarried`, which is the dense path. Allocating the
                // cache anyway would leave `max_seq * d_i` f32 dead for the
                // whole run on exactly the shape the published GLM-5.2
                // checkpoint ships.
                let index_share_for_mtp = cfg
                    .dsa
                    .as_ref()
                    .is_some_and(|d| d.index_share_for_mtp_iteration);
                let key_caches = block_refs
                    .iter()
                    .enumerate()
                    .map(|(i, l)| {
                        let layer_idx = first_layer + i;
                        let shares = layer_idx == cfg.num_layers && index_share_for_mtp;
                        match l.dsa {
                            // `is_some_and`, matching the CPU path exactly: a
                            // layer with a loaded indexer but no `config.dsa` is
                            // inconsistent state, and both backends resolve it
                            // the same way (dense) rather than disagreeing.
                            Some(_) if scheduled[i] && !shares => alloc(max_seq * d_i).map(Some),
                            _ => Ok(None),
                        }
                    })
                    .collect::<BackendResult<Vec<_>>>()?;
                Some(DsaGpu {
                    h_i,
                    d_i,
                    rope_dims: first.rope_dims,
                    top_k,
                    inv_freq,
                    key_caches,
                    scheduled,
                    k: alloc(MAX_BATCH_ROWS * d_i)?,
                    k_norm: alloc(MAX_BATCH_ROWS * d_i)?,
                    q: alloc(MAX_BATCH_ROWS * h_i * d_i)?,
                    w: alloc(MAX_BATCH_ROWS * h_i)?,
                    scores: alloc(MAX_BATCH_ROWS * max_seq)?,
                    sel: stream
                        .alloc_zeros::<i32>(MAX_BATCH_ROWS * max_seq)
                        .map_err(|e| BackendError::AllocationFailed(format!("{e}")))?,
                    scores_host: vec![0.0; MAX_BATCH_ROWS * max_seq],
                    sel_host: vec![0; max_seq],
                    topk_scratch: Vec::with_capacity(max_seq),
                    topk_out: Vec::with_capacity(max_seq),
                })
            }
            _ => None,
        };

        // MTP draft head (Task 7). Names come off the LOADED tensors rather
        // than being re-formatted from `blk.{num_layers}.nextn.*`: on
        // GLM-5.2's partial-block shape the head is a clone of the main
        // `lm_head`, so its name is `output.weight` and no formatted name
        // would find it. Reading the name the uploader keyed on is the only
        // way the two cannot drift.
        let mtp = match blocks.mtp() {
            None => None,
            Some(head) => {
                let name = |t: &crate::tensor::Tensor, what: &str| -> BackendResult<String> {
                    t.name().map(str::to_string).ok_or_else(|| {
                        BackendError::Unsupported(format!(
                            "MTP draft head's {what} tensor has no name, so it cannot be \
                             uploaded to or looked up in the GPU weight store"
                        ))
                    })
                };
                Some(MtpNames {
                    enorm: name(&head.enorm.weight, "enorm")?,
                    hnorm: name(&head.hnorm.weight, "hnorm")?,
                    eh_proj: name(&head.eh_proj.weight, "eh_proj")?,
                    head_norm: name(&head.head_norm.weight, "shared_head_norm")?,
                    head: name(&head.head.weight, "shared_head")?,
                })
            }
        };
        // Zero-width (well, `alloc`-floor) when there is no head to draft
        // with, so a non-MTP model pays nothing for these.
        let (mtp_fused_len, mtp_hidden_len) = match mtp {
            Some(_) => (2 * hidden_size, hidden_size),
            None => (0, 0),
        };

        // Recorded from the buffers just built, so a per-sequence set
        // (`take_sequence_cache`) is shaped by what exists rather than by a
        // second, independently-maintained copy of the sizing arithmetic.
        let cache_geometry = CacheGeometry {
            k: k_caches.iter().map(|c| c.len()).collect(),
            v: v_caches.iter().map(|c| c.len()).collect(),
            dsa_key: dsa
                .as_ref()
                .map(|d| {
                    d.key_caches
                        .iter()
                        .map(|c| c.as_ref().map(|c| c.len()))
                        .collect()
                })
                .unwrap_or_default(),
        };

        let mut this = Self {
            cfg: cfg.clone(),
            cache_geometry,
            caches_detached: false,
            layer_meta,
            layer_names,
            stream: Arc::clone(&stream),
            kernels,
            weights,
            expert_store,
            // An explicit `--streaming-vram-budget` always wins; the pinned
            // sub-tier gets up to a quarter of the budget for hot experts. A
            // default budget starts at 0 and is derived below, once every
            // field here (the workspace included) is on the device.
            vram_cache: match vram_budget {
                Some(budget) => VramExpertCache::new(budget, budget / 4),
                None => VramExpertCache::new_derived(None, DEFAULT_EXPERT_VRAM_CAP, 4),
            },
            fail_next_sequence_cache_alloc: false,
            upload_ring,
            moe_scratch: StreamedMoeScratch::default(),
            max_seq,
            pos: 0,
            drafting: false,
            k_caches,
            v_caches,
            inv_freq,
            // T-row scratch (GLM-5.2 phase 6d, Task 2): row-major BY ROW, row
            // `i` at offset `i * <dim>` — every kernel above indexes
            // `row * dim + j`. Sized to `MAX_BATCH_ROWS`, not `max_seq`: these
            // hold one batch call's rows, not the whole context. The KV
            // caches, DSA key caches, and expert-store buffers above/below are
            // per-layer or per-position, not per-row scratch, and stay their
            // existing size — Tasks 3-5 own those.
            hidden: alloc(MAX_BATCH_ROWS * hidden_size)?,
            hidden_alt: alloc(MAX_BATCH_ROWS * hidden_size)?,
            h_norm: alloc(MAX_BATCH_ROWS * hidden_size)?,
            q_buf: alloc(MAX_BATCH_ROWS * heads * qk_head)?,
            qa_buf: alloc(MAX_BATCH_ROWS * q_lora)?,
            qa_norm_buf: alloc(MAX_BATCH_ROWS * q_lora)?,
            kva_buf: alloc(MAX_BATCH_ROWS * (kv_lora + cfg.mla.qk_rope_head_dim))?,
            ckv_buf: alloc(MAX_BATCH_ROWS * kv_lora)?,
            ckv_norm_buf: alloc(MAX_BATCH_ROWS * kv_lora)?,
            kvb_buf: alloc(MAX_BATCH_ROWS * heads * (cfg.mla.qk_nope_head_dim + v_head))?,
            attn_out: alloc(MAX_BATCH_ROWS * heads * v_head)?,
            proj_buf: alloc(MAX_BATCH_ROWS * hidden_size)?,
            ffn_gate: alloc(MAX_BATCH_ROWS * ffn_inter)?,
            ffn_up: alloc(MAX_BATCH_ROWS * ffn_inter)?,
            ffn_act: alloc(MAX_BATCH_ROWS * ffn_inter)?,
            ffn_down: alloc(MAX_BATCH_ROWS * hidden_size)?,
            ffn_accum: alloc(MAX_BATCH_ROWS * hidden_size)?,
            // Only the streamed path writes here, but allocating it
            // unconditionally keeps the buffer's size a pure function of the
            // config (a dense model has `num_experts_per_token == 0`, so this
            // collapses to the `alloc` minimum).
            expert_slots: alloc(MAX_BATCH_ROWS * cfg.num_experts_per_token * hidden_size)?,
            // `heads * max_seq` f32s per row: at GLM-5.2 scale this buffer
            // alone grows roughly 50 MB -> ~400 MB from the 8x widening.
            // Task 3 batches attention across all `t` rows per launch (one
            // dense run + one sparse run, worst case), so this is fully
            // used on a T-row call rather than sized to a narrower
            // single-row need.
            scores_scratch: alloc(MAX_BATCH_ROWS * heads * max_seq)?,
            logits_buf: alloc(MAX_BATCH_ROWS * cfg.vocab_size)?,
            positions_buf: stream
                .alloc_zeros::<i32>(MAX_BATCH_ROWS)
                .map_err(|e| BackendError::AllocationFailed(format!("{e}")))?,
            sel_lens_buf: stream
                .alloc_zeros::<i32>(MAX_BATCH_ROWS)
                .map_err(|e| BackendError::AllocationFailed(format!("{e}")))?,
            dsa,
            mtp,
            mtp_fused: alloc(mtp_fused_len)?,
            mtp_hidden_in: alloc(mtp_hidden_len)?,
            blocks,
        };
        // Sized only now that the resident dense core, KV caches and the
        // whole workspace above are allocated.
        this.rederive_expert_vram_budget();
        tracing::info!(
            "DeepSeek fused GPU inference ready: {:.1} MB VRAM, {} layers",
            vram_mb,
            this.layer_meta.len()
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

    /// How many transformer blocks this engine allocated per-block state for:
    /// `num_layers`, plus one for the MTP draft block when a head is loaded.
    ///
    /// Exposed because Step 1's scope gate ("a model with no MTP head
    /// allocates nothing extra") is otherwise unobservable: the extra block
    /// shows up only as a longer `layer_meta` / `k_caches` / `v_caches` /
    /// `key_caches`, and a regression that allocated it unconditionally would
    /// waste `heads * max_seq * (qk_head + v_head)` floats per model with no
    /// wrong answer anywhere. `layer_meta` is the right thing to measure
    /// because every one of those vectors is built to `blocks.len()` in
    /// `from_model`, so they cannot disagree.
    pub fn device_block_count(&self) -> usize {
        self.layer_meta.len()
    }

    /// Which of the three DSA roles `layer_idx` plays for the carried
    /// selection. See [`DsaLayerRole`]; the CPU twin is the `scheduled` /
    /// `dsa` pair in `DeepSeekModel::forward_layer`, and this must agree with
    /// it layer for layer or the two backends attend over different
    /// positions.
    fn dsa_layer_role(&self, layer_idx: usize) -> DsaLayerRole {
        let li = self.local(layer_idx);
        match self.dsa.as_ref() {
            // A key cache exists exactly for scheduled layers with loaded
            // indexer weights (see the `key_caches` field).
            Some(dsa) if dsa.key_caches[li].is_some() => DsaLayerRole::Computes,
            Some(dsa) if dsa.scheduled[li] => DsaLayerRole::ClearsCarried,
            // Either a `Shared` layer of a range that computes elsewhere, or
            // every layer of a [`DsaMode::CarriedOnly`] range. Both inherit
            // the selection in force and attend sparsely over it.
            Some(_) => DsaLayerRole::ReusesCarried,
            // No DSA state at all (`--dsa off`, or a model with no indexers):
            // nothing is ever carried, so every layer is dense either way.
            // `ClearsCarried` is the honest answer — it is what the CPU path
            // does for `dsa_top_k == None`.
            None => DsaLayerRole::ClearsCarried,
        }
    }

    /// Compute this layer's DSA selection for ALL `T = carried_selection.len()`
    /// rows of the batch at once (the slice IS the row count — see the top of
    /// the body), writing each row's indexer key into the layer's key cache and
    /// its selected positions (device-side, ascending) into that row's slice
    /// of `dsa.sel`, and recording how many positions that is in
    /// `carried_selection[row]` — or `None` when selection covers every
    /// cached position (`seq_len <= top_k`), the dense-equivalent case that
    /// routes to the plain `mla_attn_rows` kernel.
    ///
    /// Row `row` sits at absolute position `start_pos + row`, so its
    /// candidate pool is `seq_len = start_pos + row + 1` keys — **one longer
    /// for every successive row**. That is the single most dangerous fact in
    /// this function: slicing all rows' scores at a common length would let
    /// an earlier row select a position it cannot causally see, with finite,
    /// plausible logits and no fault. Every per-row slice below is therefore
    /// computed from that row's own `seq_len`, and the device kernels take
    /// `positions_buf` as an array rather than a base.
    ///
    /// GLM-5.2 phase 6d, Task 4: what used to be one launch set plus one
    /// score download PER ROW is now one launch set per LAYER and exactly one
    /// `memcpy_dtoh`. The download is the reason: it drains the CUDA stream,
    /// so T rows meant T stalls per `Computes` layer (42 where 21 would do on
    /// a T=2 GLM-5.2 call). All of `dsa`'s scratch (`k`/`k_norm`/`q`/`w`/
    /// `scores`) is T-wide to make that possible, indexed row-major by row
    /// like the rest of the forward's activation buffers.
    ///
    /// The selection UPLOAD deliberately stays one small `memcpy_htod` per
    /// computing row rather than one big contiguous one: `dsa.sel`'s row
    /// stride is `max_seq` while a row's selection is only `top_k` long, so a
    /// single copy spanning rows would push `t * max_seq` ints across the bus
    /// instead of `t * top_k` (~0.5 MB vs 16 KB per layer at a 128k context)
    /// to save a transfer that is not a stream drain in the first place.
    ///
    /// `dsa.sel` is also the one buffer here that is NOT scratch: a `Shared`
    /// layer at a LATER point in the same layer loop reads row `row`'s
    /// selection back (see `DsaLayerRole::ReusesCarried`), so it must be
    /// written at row `row`'s offset — writing every row at offset 0 would
    /// let every row's `Shared`-layer attention read whichever row was
    /// written last.
    ///
    /// Callers must only invoke this for [`DsaLayerRole::Computes`] layers;
    /// for any other layer it clears every row, which the caller would be
    /// unable to tell apart from the dense-equivalent case above.
    ///
    /// ponytail: top-k runs on the host over the downloaded score buffer
    /// (`sum(seq_len)` floats down, `top_k` ints up per DSA layer per call) so
    /// it reuses `model::dsa::select_topk_into`, giving selection identical to
    /// the CPU path whenever the score ordering is stable under float noise. It
    /// is not identical *by construction*: the GPU and CPU score kernels reduce
    /// in different orders, so a near-tie straddling the top-k cutoff can flip.
    /// That is the one latent flakiness source in the
    /// `gpu_and_cpu_sparse_selection_agree` test, which is why it asserts a
    /// bounded divergence rather than exact index equality.
    /// The O(seq_len * H_I * d_I) score FLOPs — the part
    /// that actually scales — stay on the device. Upgrade path if the transfer
    /// shows up in a profile at 100k+ context: a device-side top-k writing
    /// `dsa.sel` directly, validated against `select_topk`.
    fn dsa_select_rows(
        &mut self,
        layer_idx: usize,
        start_pos: usize,
        carried_selection: &mut [Option<usize>],
    ) -> BackendResult<()> {
        // The row count is DERIVED from the output slice rather than passed
        // alongside it: two sources of truth for `t` would panic on a short
        // slice and silently leave rows unwritten on a long one, and every
        // launch below is sized from it.
        let t = carried_selection.len();
        let max_seq = self.max_seq;
        let li = self.local(layer_idx);
        let Some(dsa) = self.dsa.as_mut() else {
            carried_selection.fill(None);
            return Ok(());
        };
        let Some(key_cache) = dsa.key_caches[li].as_mut() else {
            carried_selection.fill(None);
            return Ok(());
        };
        let (h_i, d_i, rope_dims, top_k) = (dsa.h_i, dsa.d_i, dsa.rope_dims, dsa.top_k);

        // --- indexer key per row: attn_k -> LayerNorm -> rope -> key cache ---
        linear_gpu_rows(
            &self.kernels,
            &self.weights,
            &self.stream,
            &self.layer_names[li].idx_k,
            None,
            0,
            0,
            t,
            &self.h_norm,
            &mut dsa.k,
        )?;
        norm_gpu_rows(
            &self.kernels,
            &self.weights,
            &self.stream,
            d_i,
            self.cfg.norm_eps,
            &self.layer_names[li].idx_k_norm,
            &self.layer_names[li].idx_k_norm_bias,
            0,
            0,
            t,
            &dsa.k,
            &mut dsa.k_norm,
        )?;
        let rope_cfg = |rows_per_token: usize| LaunchConfig {
            grid_dim: (rows_per_token as u32, t as u32, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        crate::launch_kernel!(
            self.stream,
            self.kernels.dsa_rope_rows,
            rope_cfg(1),
            &mut dsa.k_norm,
            &dsa.inv_freq,
            &1i32,
            &(d_i as i32),
            &(rope_dims as i32),
            &self.positions_buf,
            &0i32,
            &(t as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("dsa_rope_rows(key): {e}")))?;
        // Every row's key must be in the cache before ANY row is scored: row
        // `r`'s candidate pool includes the keys of rows `< r` in this same
        // batch, exactly as the sequential path had them written by earlier
        // `process_token` calls. These are device-to-device copies on the
        // same stream, so they cost no synchronisation.
        for row in 0..t {
            let position = start_pos + row;
            self.stream
                .memcpy_dtod(
                    &dsa.k_norm.slice(row * d_i..(row + 1) * d_i),
                    &mut key_cache.slice_mut(position * d_i..(position + 1) * d_i),
                )
                .map_err(|e| BackendError::OperationFailed(format!("dsa key cache write: {e}")))?;
        }

        // Below top_k every position is selected: dense attention is
        // mathematically identical, so skip scoring entirely (the CPU path
        // scores and discards; the output is the same either way). Positions
        // increase with `row`, so the LAST row having a pool no bigger than
        // `top_k` means every row does and there is nothing left to score.
        if start_pos + t <= top_k {
            carried_selection.fill(None);
            return Ok(());
        }

        // --- indexer query rows + per-head gates, then score every key ---
        //
        // Rows whose own pool is `<= top_k` are still scored here (their
        // `q`/`w`/`scores` rows are computed and then discarded on the host
        // below, matching what the CPU path does). Launching only the
        // suffix of scoring rows would save work on at most the first few
        // positions of a sequence and would put a second, differently
        // offset launch set in the hot path for the rest of it.
        linear_gpu_rows(
            &self.kernels,
            &self.weights,
            &self.stream,
            &self.layer_names[li].idx_q_b,
            None,
            0,
            0,
            t,
            &self.qa_norm_buf,
            &mut dsa.q,
        )?;
        crate::launch_kernel!(
            self.stream,
            self.kernels.dsa_rope_rows,
            rope_cfg(h_i),
            &mut dsa.q,
            &dsa.inv_freq,
            &(h_i as i32),
            &(d_i as i32),
            &(rope_dims as i32),
            &self.positions_buf,
            &0i32,
            &(t as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("dsa_rope_rows(query): {e}")))?;
        linear_gpu_rows(
            &self.kernels,
            &self.weights,
            &self.stream,
            &self.layer_names[li].idx_proj,
            None,
            0,
            0,
            t,
            &self.h_norm,
            &mut dsa.w,
        )?;
        // Grid x covers the LONGEST row's pool (the last row's); each row's
        // own `kv_len` comes from `positions_buf` inside the kernel, so the
        // extra threads on shorter rows return without writing.
        let max_kv_len = start_pos + t;
        crate::launch_kernel!(
            self.stream,
            self.kernels.dsa_scores_rows,
            LaunchConfig {
                grid_dim: (max_kv_len.div_ceil(256) as u32, t as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
            &dsa.q,
            &*key_cache,
            &dsa.w,
            &mut dsa.scores,
            &self.positions_buf,
            &(h_i as i32),
            &(d_i as i32),
            &(max_seq as i32),
            &0i32,
            &(t as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("dsa_scores_rows: {e}")))?;

        // --- ONE score download for the whole batch ---
        //
        // Rows are `max_seq` apart in both buffers, so the smallest
        // contiguous range covering every row's live scores runs from row 0's
        // offset to the end of the LAST row's own pool. Everything in between
        // (each row's tail past its own `seq_len`) comes along for the ride
        // and is never sliced.
        let dl_len = (t - 1) * max_seq + max_kv_len;
        self.stream
            .memcpy_dtoh(&dsa.scores.slice(0..dl_len), &mut dsa.scores_host[..dl_len])
            .map_err(|e| BackendError::OperationFailed(format!("dsa score dl: {e}")))?;

        // --- host top-k per row, over that row's OWN candidate pool ---
        for (row, carried) in carried_selection.iter_mut().enumerate() {
            // `seq_len` grows by one per row. Using a shared length here —
            // the last row's, say — is the silent-corruption bug this whole
            // function is shaped to avoid: earlier rows would be handed
            // scores for positions ahead of themselves.
            let seq_len = start_pos + row + 1;
            if seq_len <= top_k {
                *carried = None;
                continue;
            }
            let base = row * max_seq;
            crate::model::dsa::select_topk_into(
                &dsa.scores_host[base..base + seq_len],
                top_k,
                &mut dsa.topk_scratch,
                &mut dsa.topk_out,
            );
            let n = dsa.topk_out.len();
            for (dst, &src) in dsa.sel_host[..n].iter_mut().zip(dsa.topk_out.iter()) {
                *dst = src as i32;
            }
            // Row `row`'s slice of the T-wide `sel` buffer — this is
            // cross-layer state (a `Shared` layer at this same row reads it
            // back later), not scratch, so it must land at THIS row's offset,
            // not offset 0.
            let sel_off = row * max_seq;
            self.stream
                .memcpy_htod(
                    &dsa.sel_host[..n],
                    &mut dsa.sel.slice_mut(sel_off..sel_off + n),
                )
                .map_err(|e| BackendError::OperationFailed(format!("dsa sel ul: {e}")))?;
            *carried = Some(n);
        }
        Ok(())
    }

    /// One MTP draft step on the device: predict the token after `token`,
    /// given the MAIN model's final pre-`output_norm` hidden state at
    /// `token`'s predecessor. Returns raw draft logits.
    ///
    /// The head is `eh_proj([enorm(emb(token)) | hnorm(hidden)])` fed through
    /// the draft block, then `shared_head_norm` and the draft head's logits
    /// projection — the same five tensors and the same order as
    /// `MtpHead::forward` on the CPU path, with the block itself running
    /// through [`Self::run_layer`] at block index `num_layers` so it is
    /// literally the same layer implementation the main stack uses.
    ///
    /// Does NOT touch `self.pos`: `SpeculativeBackend::draft` requires the
    /// draft not advance the position the next `forward_batch` writes at, and
    /// the draft block's cache is indexed by the main model's current
    /// position rather than a counter of its own — matching
    /// `CpuMtpDriver::draft`, which re-points `mtp_cache.seq_len` at
    /// `cache.seq_len` on every step for exactly that reason (after a
    /// rejection the draft must re-target the corrected position, not march
    /// past it).
    fn draft_head_step(&mut self, hidden: &Tensor, token: u32) -> BackendResult<Vec<f32>> {
        let dims = LayerDims::from_config(&self.cfg);
        let hidden_size = dims.hidden_size;
        let layer_idx = self.cfg.num_layers;
        let position = self.pos;

        if self.mtp.is_none() {
            return Err(BackendError::Unsupported(
                "MTP draft requested but this model carries no loaded MTP head".into(),
            ));
        }
        if position >= self.max_seq {
            return Err(BackendError::OperationFailed(format!(
                "MTP draft at position {position} would exceed context length {}",
                self.max_seq
            )));
        }
        let h = hidden.as_f32()?;
        if h.len() != hidden_size {
            return Err(BackendError::OperationFailed(format!(
                "MTP draft: hidden state is {} wide, expected hidden_size {hidden_size}",
                h.len()
            )));
        }

        self.stream
            .memcpy_htod(h, &mut self.mtp_hidden_in.slice_mut(0..hidden_size))
            .map_err(|e| BackendError::OperationFailed(format!("MTP hidden upload: {e}")))?;
        // The MAIN model's `token_embd`, which is the head's table only
        // because `from_model` refuses to build for a head that carries its
        // own — see the `shares_main_token_embd` guard there. Do not relax
        // that guard without giving this call the head's own table: the
        // difference is invisible in the emitted tokens and shows up only as
        // a collapsed acceptance rate.
        let emb = self.blocks.embed(token)?;
        self.stream
            .memcpy_htod(emb.as_f32()?, &mut self.hidden.slice_mut(0..hidden_size))
            .map_err(|e| BackendError::OperationFailed(format!("MTP embed upload: {e}")))?;
        // Row 0's causal position for the draft block's kernels. Written
        // fresh here rather than inherited from the last `process_tokens`
        // call, whose `positions_buf[0]` is the FIRST verified row's
        // position, not the draft's.
        self.stream
            .memcpy_htod(&[position as i32], &mut self.positions_buf.slice_mut(0..1))
            .map_err(|e| BackendError::OperationFailed(format!("MTP positions upload: {e}")))?;

        {
            // Borrowing the names out of `self.mtp` while the buffers below
            // are borrowed mutably works only because they are DISJOINT
            // fields of `self` — see `MtpNames`'s doc.
            let names = self
                .mtp
                .as_ref()
                .ok_or_else(|| BackendError::Unsupported("MTP head vanished mid-draft".into()))?;
            norm_gpu_rows(
                &self.kernels,
                &self.weights,
                &self.stream,
                hidden_size,
                dims.norm_eps,
                &names.enorm,
                "__no_bias__",
                0,
                0,
                1,
                &self.hidden,
                &mut self.mtp_fused,
            )?;
            // `out_row_offset = 1` at row stride `hidden_size` puts this in
            // the SECOND half of `mtp_fused`, which is the concatenation
            // `eh_proj` expects — `[enorm(emb) | hnorm(h)]`, embedding first,
            // matching `MtpHead::forward`'s `fused_in`. Swapping the halves
            // would multiply each half by the other's weight block and is
            // silent.
            norm_gpu_rows(
                &self.kernels,
                &self.weights,
                &self.stream,
                hidden_size,
                dims.norm_eps,
                &names.hnorm,
                "__no_bias__",
                0,
                1,
                1,
                &self.mtp_hidden_in,
                &mut self.mtp_fused,
            )?;
            linear_gpu_rows(
                &self.kernels,
                &self.weights,
                &self.stream,
                &names.eh_proj,
                None,
                0,
                0,
                1,
                &self.mtp_fused,
                &mut self.hidden,
            )?;
        }

        // The draft block's own selection slot, scoped to this call — never
        // the main stack's. A DSA selection names rows of the specific KV
        // cache its indexer scored, and the draft block's cache is private
        // (CAI-31, and `DsaConfig::index_share_for_mtp_iteration`'s doc).
        // `run_layer` derives its row count from this slice's length, so a
        // draft is a one-row pass.
        let mut carried_selection = [None; 1];
        // Phase 7: mark this run_layer as speculative so its MoE expert fetch
        // warms the cache without accumulating routing heat. Restored before
        // the `?` so an error can't leave the engine stuck in drafting mode.
        self.drafting = true;
        let draft_layer = self.run_layer(layer_idx, dims, position, &mut carried_selection);
        self.drafting = false;
        draft_layer?;

        let names = self
            .mtp
            .as_ref()
            .ok_or_else(|| BackendError::Unsupported("MTP head vanished mid-draft".into()))?;
        norm_gpu_rows(
            &self.kernels,
            &self.weights,
            &self.stream,
            hidden_size,
            dims.norm_eps,
            &names.head_norm,
            "__no_bias__",
            0,
            0,
            1,
            &self.hidden,
            &mut self.h_norm,
        )?;
        linear_gpu_rows(
            &self.kernels,
            &self.weights,
            &self.stream,
            &names.head,
            None,
            0,
            0,
            1,
            &self.h_norm,
            &mut self.logits_buf,
        )?;
        let vocab_size = self.cfg.vocab_size;
        self.stream
            .clone_dtoh(&self.logits_buf.slice(0..vocab_size))
            .map_err(|e| BackendError::OperationFailed(format!("MTP draft logits dl: {e}")))
    }

    /// The transformer block at `layer_idx`, which for `layer_idx ==
    /// num_layers` is the MTP draft block. It is deliberately NOT reachable
    /// through `self.model.layers()`, which would panic on that index: the
    /// draft block lives on `DeepSeekModel::mtp`, and the fused path merely
    /// addresses it as one past the main stack (see `from_model`'s `blocks`).
    fn block(&self, layer_idx: usize) -> BackendResult<&crate::model::deepseek::DeepSeekLayer> {
        let first = self.blocks.first_layer();
        if let Some(layer) = layer_idx
            .checked_sub(first)
            .and_then(|i| self.blocks.main_layers().get(i))
        {
            return Ok(layer);
        }
        if layer_idx == self.cfg.num_layers
            && let Some(mtp) = self.blocks.mtp()
        {
            return Ok(&mtp.block);
        }
        Err(BackendError::OperationFailed(format!(
            "no block at index {layer_idx} (this engine holds layers {}..{}, MTP draft block {})",
            first,
            first + self.blocks.main_layers().len(),
            if self.blocks.mtp().is_some() {
                "loaded"
            } else {
                "absent"
            },
        )))
    }

    /// Index of absolute block `layer_idx` into this engine's per-block
    /// vectors (`layer_meta`, `layer_names`, `k_caches`, `v_caches`, the DSA
    /// `key_caches`/`scheduled`). Identity for a `Full` engine; `layer_idx -
    /// first` for a `Range`. Every per-block lookup goes through here so a
    /// shard's vectors can be sized to its own layers only.
    #[inline]
    fn local(&self, layer_idx: usize) -> usize {
        layer_idx - self.blocks.first_layer()
    }

    /// One block's forward over `n_rows` rows: attention (norm, Q/KV
    /// projections, DSA selection, rope-write, dense/sparse attend, output
    /// projection, residual) then FFN (norm, dense-or-MoE, residual). Rows
    /// `0..n_rows` of every T-wide activation buffer are consumed and
    /// produced in place, and `self.hidden` holds the block's output on
    /// return (the two residual adds each swap `hidden`/`hidden_alt`, so the
    /// count is even and `hidden` is the live buffer either way).
    ///
    /// Extracted from [`Self::process_tokens`]'s layer loop so the MTP draft
    /// head can run its block (`layer_idx == num_layers`) through the SAME
    /// body rather than a second implementation of it. That sharing is the
    /// whole correctness argument for GPU MTP: the draft block is an ordinary
    /// DeepSeek block with its own weights and caches, and every oracle that
    /// pins the main stack's per-layer behavior therefore pins the draft
    /// block's too. Nothing in here reads `self.pos` or
    /// `FORWARD_BATCH_PASS_COUNT` — `start_pos` is a parameter and the
    /// counter belongs to `process_tokens`, so a draft neither advances the
    /// position the next verify writes at (which
    /// `SpeculativeBackend::draft` forbids) nor inflates the batching
    /// counter.
    ///
    /// `carried_selection` is the per-row DSA selection LENGTH in force,
    /// carried across the caller's layer loop; its length IS the row count.
    fn run_layer(
        &mut self,
        layer_idx: usize,
        dims: LayerDims,
        start_pos: usize,
        carried_selection: &mut [Option<usize>],
    ) -> BackendResult<()> {
        let LayerDims {
            hidden_size,
            heads,
            qk_head,
            qk_nope,
            qk_rope,
            v_head,
            kv_lora,
            norm_eps,
            q_lora_rank,
            intermediate_size,
            expert_intermediate_size,
            n_shared_experts,
            top_k,
        } = dims;
        let t = carried_selection.len();
        let li = self.local(layer_idx);
        let meta_q_lora = self.layer_meta[li].has_q_lora;
        let meta_is_moe = self.layer_meta[li].is_moe;
        let meta_mscale = self.layer_meta[li].cos_sin_mscale;
        let meta_softmax_scale = self.layer_meta[li].softmax_scale;

        // ---- Attention: batched norm + Q/KV projections (row-parallel, no cross-row dependency) ----
        norm_gpu_rows(
            &self.kernels,
            &self.weights,
            &self.stream,
            hidden_size,
            norm_eps,
            &self.layer_names[li].attn_norm,
            "__no_bias__",
            0,
            0,
            t,
            &self.hidden,
            &mut self.h_norm,
        )?;

        if !meta_q_lora {
            linear_gpu_rows(
                &self.kernels,
                &self.weights,
                &self.stream,
                &self.layer_names[li].attn_q,
                None,
                0,
                0,
                t,
                &self.h_norm,
                &mut self.q_buf,
            )?;
        } else {
            linear_gpu_rows(
                &self.kernels,
                &self.weights,
                &self.stream,
                &self.layer_names[li].attn_q_a,
                None,
                0,
                0,
                t,
                &self.h_norm,
                &mut self.qa_buf,
            )?;
            norm_gpu_rows(
                &self.kernels,
                &self.weights,
                &self.stream,
                q_lora_rank,
                norm_eps,
                &self.layer_names[li].attn_q_a_norm,
                "__no_bias__",
                0,
                0,
                t,
                &self.qa_buf,
                &mut self.qa_norm_buf,
            )?;
            linear_gpu_rows(
                &self.kernels,
                &self.weights,
                &self.stream,
                &self.layer_names[li].attn_q_b,
                None,
                0,
                0,
                t,
                &self.qa_norm_buf,
                &mut self.q_buf,
            )?;
        }

        linear_gpu_rows(
            &self.kernels,
            &self.weights,
            &self.stream,
            &self.layer_names[li].attn_kv_a_mqa,
            None,
            0,
            0,
            t,
            &self.h_norm,
            &mut self.kva_buf,
        )?;
        // c_kv = first kv_lora dims of each row; the two buffers have
        // different row strides (kva_buf: kv_lora + qk_rope, ckv_buf:
        // kv_lora), so this is a strided sub-range copy per row rather
        // than a single whole-buffer memcpy or kernel launch — layout
        // bookkeeping, not one of the linear/norm/add/activation stages
        // this task batches.
        for row in 0..t {
            let src_off = row * (kv_lora + qk_rope);
            let dst_off = row * kv_lora;
            self.stream
                .memcpy_dtod(
                    &self.kva_buf.slice(src_off..src_off + kv_lora),
                    &mut self.ckv_buf.slice_mut(dst_off..dst_off + kv_lora),
                )
                .map_err(|e| BackendError::OperationFailed(format!("ckv slice: {e}")))?;
        }
        norm_gpu_rows(
            &self.kernels,
            &self.weights,
            &self.stream,
            kv_lora,
            norm_eps,
            &self.layer_names[li].attn_kv_a_norm,
            "__no_bias__",
            0,
            0,
            t,
            &self.ckv_buf,
            &mut self.ckv_norm_buf,
        )?;
        linear_gpu_rows(
            &self.kernels,
            &self.weights,
            &self.stream,
            &self.layer_names[li].attn_kv_b,
            None,
            0,
            0,
            t,
            &self.ckv_norm_buf,
            &mut self.kvb_buf,
        )?;

        // ---- Attention: batched DSA select ----
        //
        // GLM-5.2 phase 6d, Task 4: the three-role dispatch is unchanged,
        // but the `Computes` arm is now ONE call covering every row —
        // `dsa_select_rows` batches the indexer's launches and, more to
        // the point, coalesces T score downloads into one, since each
        // download drains the CUDA stream. The other two roles are pure
        // host bookkeeping and stay a per-row loop.
        match self.dsa_layer_role(layer_idx) {
            DsaLayerRole::Computes => {
                self.dsa_select_rows(layer_idx, start_pos, carried_selection)?;
            }
            DsaLayerRole::ClearsCarried => carried_selection.fill(None),
            DsaLayerRole::ReusesCarried => {
                // Leaves `carried_selection` exactly as it stands; the
                // only work is telling the diagnostics counter apart from
                // a dense layer, which the logits cannot.
                #[cfg(any(test, debug_assertions, feature = "diagnostics"))]
                {
                    for carried in carried_selection.iter() {
                        if carried.is_some() {
                            crate::model::DSA_SELECTION_REUSE_COUNT
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            }
        }

        // ---- Attention: batched rope-write ----
        //
        // GLM-5.2 phase 6d, Task 3: unlike DSA selection above and
        // attend below, rope-write has no cross-row branching — every
        // row rotates its own q_pe/k_pe and writes its own cache slot at
        // its own `position`, with no ordering constraint between rows
        // (see the Task 3 brief). So this is ONE launch across all `t`
        // rows, with each row's causal position coming from
        // `positions_buf` (a device array, not a scalar base — see that
        // field's doc comment for the failure mode this avoids).
        mla_rope_write_gpu_rows(
            &self.kernels,
            &self.stream,
            &mut self.q_buf,
            &self.kva_buf,
            &self.kvb_buf,
            &mut self.k_caches[li],
            &mut self.v_caches[li],
            &self.inv_freq,
            meta_mscale,
            &self.positions_buf,
            heads,
            qk_nope,
            qk_rope,
            v_head,
            self.max_seq,
            kv_lora,
            0,
            t,
        )?;

        // ---- Attention: batched dense/sparse attend ----
        //
        // Every row's key/value is in the cache now, so this only
        // dispatches attention. `mla_attn_rows` (dense) and
        // `mla_attn_sparse_rows` (sparse) are different kernels, so one
        // launch cannot mix dense and sparse rows; instead, rows are
        // grouped into maximal contiguous runs sharing the same
        // dense-vs-sparse branch and each run gets ONE launch — not one
        // launch per row as before Task 3. In practice there is at most
        // one dense run followed by one sparse run per layer (a DSA-off
        // model clears every row, giving one all-dense run; a DSA-on
        // model's `seq_len <= top_k` dense fallback is monotonic in
        // `position`), but the grouping loop below does not assume
        // that — it groups by whatever `carried_selection` actually
        // says, so a hypothetical non-monotonic mix still gets correct
        // (if less efficient) per-run batching rather than silently
        // misattending.
        //
        // Only reachable when at least one row actually computed/carried
        // a selection this layer — a DSA-on model still pays this upload
        // on every dense layer otherwise (M-3: gating on `self.dsa.
        // is_some()` alone is not enough, since `dsa` being `Some` says
        // nothing about whether THIS layer's rows are sparse). This is
        // also what makes "entries for dense rows are never read"
        // (`sel_lens_buf`'s field doc) structurally true rather than
        // true only by inspection of the run-scan below.
        let any_sparse = carried_selection.iter().any(Option::is_some);
        if any_sparse {
            // Fixed-size, stack-allocated (M-2): a fresh `Vec` here would
            // be a heap allocation per layer, ~90 times per token at
            // GLM-5.2 depth — the same hot-path-allocations rule this
            // file already follows for `hidden_size`/`heads`/etc. above.
            let mut sel_lens_host = [0i32; MAX_BATCH_ROWS];
            for (row, sel) in carried_selection.iter().enumerate() {
                sel_lens_host[row] = sel.unwrap_or(0) as i32;
            }
            self.stream
                .memcpy_htod(&sel_lens_host[..t], &mut self.sel_lens_buf.slice_mut(0..t))
                .map_err(|e| BackendError::OperationFailed(format!("sel_lens upload: {e}")))?;
        }

        // Hoisted out of the run-scan loop (M-4): `self.dsa.is_some()` is
        // loop-invariant, so re-evaluating it every inner iteration was
        // pointless work, not a correctness issue.
        let dsa_on = self.dsa.is_some();
        let mut row = 0;
        while row < t {
            let is_sparse = carried_selection[row].is_some() && dsa_on;
            let mut run_len = 1;
            while row + run_len < t
                && (carried_selection[row + run_len].is_some() && dsa_on) == is_sparse
            {
                run_len += 1;
            }

            // Matching on the pair keeps the "a selection implies DSA
            // state" invariant unrepresentable rather than asserted: no
            // `dsa` borrow, no sparse launch.
            match (is_sparse, self.dsa.as_ref()) {
                (true, Some(dsa)) => {
                    mla_attn_sparse_gpu_rows(
                        &self.kernels,
                        &self.stream,
                        &self.q_buf,
                        &self.k_caches[li],
                        &self.v_caches[li],
                        &mut self.scores_scratch,
                        &mut self.attn_out,
                        &dsa.sel,
                        &self.sel_lens_buf,
                        meta_softmax_scale,
                        heads,
                        qk_head,
                        v_head,
                        self.max_seq,
                        row,
                        run_len,
                    )?;
                }
                _ => {
                    mla_attn_gpu_rows(
                        &self.kernels,
                        &self.stream,
                        &self.q_buf,
                        &self.k_caches[li],
                        &self.v_caches[li],
                        &mut self.scores_scratch,
                        &mut self.attn_out,
                        &self.positions_buf,
                        meta_softmax_scale,
                        heads,
                        qk_head,
                        v_head,
                        self.max_seq,
                        row,
                        run_len,
                    )?;
                }
            }

            row += run_len;
        }

        // ---- Attention: batched output projection + residual add ----
        linear_gpu_rows(
            &self.kernels,
            &self.weights,
            &self.stream,
            &self.layer_names[li].attn_output,
            None,
            0,
            0,
            t,
            &self.attn_out,
            &mut self.proj_buf,
        )?;
        add_gpu_rows(
            &self.kernels,
            &self.stream,
            hidden_size,
            0,
            t,
            &self.hidden,
            &self.proj_buf,
            &mut self.hidden_alt,
        )?;
        std::mem::swap(&mut self.hidden, &mut self.hidden_alt);

        // ---- FFN ----
        norm_gpu_rows(
            &self.kernels,
            &self.weights,
            &self.stream,
            hidden_size,
            norm_eps,
            &self.layer_names[li].ffn_norm,
            "__no_bias__",
            0,
            0,
            t,
            &self.hidden,
            &mut self.h_norm,
        )?;

        if !meta_is_moe {
            // Dense FFN has no cross-row dependency (same weights for
            // every row): batch all T rows through swiglu in one call
            // each, same as the projection stages above.
            swiglu_ffn(
                &self.kernels,
                &self.weights,
                &self.stream,
                &self.h_norm,
                &mut self.ffn_gate,
                &mut self.ffn_up,
                &mut self.ffn_act,
                &mut self.ffn_down,
                &self.layer_names[li].ffn_gate,
                &self.layer_names[li].ffn_up,
                &self.layer_names[li].ffn_down,
                intermediate_size,
                RowSpan {
                    in_row: 0,
                    out_row: 0,
                    n_rows: t,
                },
            )?;
            self.stream
                .memcpy_dtod(&self.ffn_down, &mut self.ffn_accum)
                .map_err(|e| BackendError::OperationFailed(format!("ffn copy: {e}")))?;
        } else {
            // MoE routing differs per row, so expert application stays a
            // per-(row, position) loop reading row `r`'s slice of the
            // T-wide `h_norm` and accumulating into row `r`'s slice of
            // `ffn_accum`. What IS shared across rows is the streamed
            // FETCH — see the union below.
            self.stream
                .memset_zeros(&mut self.ffn_accum)
                .map_err(|e| BackendError::OperationFailed(format!("zero: {e}")))?;

            let e_inter = expert_intermediate_size;

            // ONE download for the whole batch's routing decision, not one
            // per row. `clone_dtoh` is a stream synchronisation, not just a
            // transfer: it drains every kernel queued for this layer before
            // returning. GLM-5.2 has ~75 MoE layers, so a per-row download
            // costs `75 * T` full pipeline drains per call — the same
            // argument Task 4 applied to the DSA score download, over 3.5x
            // as many layers. The rows' normed hidden states are contiguous
            // (row `r` at `r * hidden_size`), so one copy covers them all
            // and each row reads back its own disjoint slice.
            let h_all = self
                .stream
                .clone_dtoh(&self.h_norm.slice(0..t * hidden_size))
                .map_err(|e| BackendError::OperationFailed(format!("route dl: {e}")))?;
            // `select_experts` itself is unchanged and still runs once per
            // row over that row's own slice — routing stays host-side and
            // shared with the CPU path by design.
            let routes: Vec<(Vec<usize>, Vec<f32>)> = {
                // `self.block`, not `self.model.layers()[layer_idx]`: at
                // `layer_idx == num_layers` this body is running the MTP
                // draft block, which is not in `layers()` and would panic
                // on the index.
                let DeepSeekFfn::Moe(moe) = &self.block(layer_idx)?.ffn else {
                    return Err(BackendError::OperationFailed(format!(
                        "block {layer_idx}: layer meta says MoE but the block is dense"
                    )));
                };
                (0..t)
                    .map(|row| {
                        let off = row * hidden_size;
                        moe.select_experts(&h_all[off..off + hidden_size])
                            .map_err(|e| BackendError::OperationFailed(format!("route: {e}")))
                    })
                    .collect::<BackendResult<Vec<_>>>()?
            };

            if let Some(store) = self.expert_store.clone() {
                // Phase 7: a draft-block fetch (set by `draft_head_step`)
                // warms the cache without earning routing heat. Captured as a
                // local `Copy` bool up front so the mutable `self` borrows in
                // the loop below don't conflict with reading the flag.
                let speculative = self.drafting;
                // Streamed path (spec §3): source each selected expert's
                // bytes from the RAM store (NVMe → page cache → RAM),
                // upload-on-miss into the VRAM cache, resolve swiglu from
                // the cached VRAM handle.
                //
                // The fetch is UNIONED across the batch's rows: two rows of
                // an MTP verify (or of a prefill chunk) routing to the same
                // expert used to pull it twice, and at prefill widths that
                // dominates. Union dedup is a fetch-order and fetch-count
                // change ONLY — see the slot-fill note below for why it
                // cannot move the math.
                // Reused scratch, put back after the reduce below (an error
                // return just leaves a fresh empty one for the next call).
                let mut scratch = std::mem::take(&mut self.moe_scratch);
                let StreamedMoeScratch {
                    seen,
                    union,
                    filled_slots,
                    to_fetch,
                    vram_hits,
                } = &mut scratch;
                seen.clear();
                union.clear();
                for (idx, _) in routes.iter() {
                    if idx.len() > top_k {
                        return Err(BackendError::OperationFailed(format!(
                            "routing returned {} experts, above top_k {top_k}",
                            idx.len()
                        )));
                    }
                    for &e in idx {
                        if seen.insert(e) {
                            union.push(e);
                        }
                    }
                }

                // The oracle for the dedup itself — `StoreStats::hits +
                // misses` is only conditionally able to see it. See
                // `MOE_UNION_EXPERT_TOTAL`.
                #[cfg(any(debug_assertions, feature = "diagnostics"))]
                MOE_UNION_EXPERT_TOTAL.fetch_add(union.len(), std::sync::atomic::Ordering::Relaxed);

                // Which `(row, position)` slots the fetch actually
                // filled. The CPU reference errors on a `None` slot
                // (`model::moe::reduce_routed_slots`) because a slot the
                // union failed to cover must never reduce as a silent
                // zero; on the GPU the slots are raw device memory with no
                // `None` to check, so the same invariant needs its own
                // witness. Unreachable by construction — `union` is built
                // from exactly these `(row, position)` pairs — which is
                // why it is only asserted in debug builds.
                filled_slots.clear();
                filled_slots.resize(t * top_k, false);

                // VRAM-resident experts first. They need nothing from the
                // RAM store: going through `get_many` for them (as this loop
                // used to, for the whole union) re-read from disk any expert
                // the RAM LRU had evicted while it stayed resident in VRAM.
                // Each handle is used immediately — before the next upload,
                // whose eviction could free it. Their routing heat is still
                // recorded, since the VRAM hot-pinning tier and the other
                // learning features are fed from the store's heat map.
                to_fetch.clear();
                vram_hits.clear();
                for &e in union.iter() {
                    match self.vram_cache.lookup((layer_idx, e)) {
                        Some(handle) => {
                            self.apply_streamed_expert(
                                &routes,
                                e,
                                &handle,
                                e_inter,
                                top_k,
                                filled_slots,
                            )?;
                            vram_hits.push(e);
                        }
                        None => to_fetch.push(e),
                    }
                }
                store.record_routed(layer_idx, vram_hits, speculative);

                // The rest stream from the RAM store in budget-sized chunks,
                // each chunk's `Arc`s dropped before the next fetch, exactly
                // as the CPU reference `model::moe::fill_union_expert_slots`
                // does. Holding the whole union alive would defeat
                // `chunk_union_by_budget`, which packs against the LRU tier's
                // HEADROOM precisely because externally-referenced victims
                // cannot be reclaimed (`store.rs`'s `chunk_union_by_budget`
                // comment).
                //
                // `get_many_each` hands each expert over on THIS thread as
                // soon as it is available — RAM-resident ones at once,
                // missing ones as their reads land — so its upload and
                // kernels are queued while the remaining reads are still in
                // flight, instead of after the whole chunk has been read.
                for chunk in store.chunk_union_by_budget(layer_idx, to_fetch) {
                    store
                        .get_many_each(layer_idx, &chunk, speculative, &mut |pos, c| {
                            let e = chunk[pos];
                            let handle = {
                                let mut uploader = match self.upload_ring.as_mut() {
                                    Some(ring) => {
                                        super::vram_uploader::GpuExpertUploader::with_ring(
                                            &mut self.weights,
                                            ring,
                                        )
                                    }
                                    None => super::vram_uploader::GpuExpertUploader::new(
                                        &mut self.weights,
                                    ),
                                };
                                self.vram_cache
                                    .get_or_upload((layer_idx, e), &c.expert, &mut uploader)
                                    .map_err(|e| format!("vram cache: {e}"))?
                            };
                            self.apply_streamed_expert(
                                &routes,
                                e,
                                &handle,
                                e_inter,
                                top_k,
                                filled_slots,
                            )
                            .map_err(|e| e.to_string())
                        })
                        .map_err(|e| {
                            BackendError::OperationFailed(format!("stream get_many: {e}"))
                        })?;
                    // The chunk's `Arc`s dropped with `get_many_each`'s
                    // return value, before the next chunk's fetch.
                }

                // Reduce each row's slots in ITS OWN selection order with
                // ITS OWN gate weights. Both come from `routes[row]`, so a
                // row can never pick up another row's weights.
                for (row, (idx, w)) in routes.iter().enumerate() {
                    for (position, (_id, &we)) in idx.iter().zip(w.iter()).enumerate() {
                        let slot = row * top_k + position;
                        debug_assert!(
                            filled_slots[slot],
                            "layer {layer_idx}: expert slot {slot} (row {row}, \
                             position {position}) was never written by the union \
                             fetch; reducing it would fold stale device memory \
                             into row {row}'s FFN output"
                        );
                        self.scale_add_slot(we, row, slot, hidden_size)?;
                    }
                }
                self.moe_scratch = scratch;
            } else {
                // Resident path (streaming off): nothing is fetched, so
                // there is nothing to dedup. Straight per-row, per-position
                // accumulation, unchanged.
                for (row, (idx, w)) in routes.iter().enumerate() {
                    for (&e, &we) in idx.iter().zip(w.iter()) {
                        swiglu_ffn(
                            &self.kernels,
                            &self.weights,
                            &self.stream,
                            &self.h_norm,
                            &mut self.ffn_gate,
                            &mut self.ffn_up,
                            &mut self.ffn_act,
                            &mut self.ffn_down,
                            &self.layer_names[li].expert_gate[e],
                            &self.layer_names[li].expert_up[e],
                            &self.layer_names[li].expert_down[e],
                            e_inter,
                            RowSpan {
                                in_row: row,
                                out_row: row,
                                n_rows: 1,
                            },
                        )?;
                        self.scale_add(we, row, hidden_size)?;
                    }
                }
            }

            // Shared expert last, per row — same position in each row's
            // accumulation order as before (after that row's routed
            // experts). Rows accumulate into disjoint `ffn_accum` slices,
            // so hoisting this out of the routed loop cannot change any
            // row's sum.
            if n_shared_experts > 0 {
                let shexp_inter = n_shared_experts * e_inter;
                for row in 0..t {
                    swiglu_ffn(
                        &self.kernels,
                        &self.weights,
                        &self.stream,
                        &self.h_norm,
                        &mut self.ffn_gate,
                        &mut self.ffn_up,
                        &mut self.ffn_act,
                        &mut self.ffn_down,
                        &self.layer_names[li].ffn_gate_shexp,
                        &self.layer_names[li].ffn_up_shexp,
                        &self.layer_names[li].ffn_down_shexp,
                        shexp_inter,
                        RowSpan {
                            in_row: row,
                            out_row: row,
                            n_rows: 1,
                        },
                    )?;
                    self.scale_add(1.0, row, hidden_size)?;
                }
            }
        }

        add_gpu_rows(
            &self.kernels,
            &self.stream,
            hidden_size,
            0,
            t,
            &self.hidden,
            &self.ffn_accum,
            &mut self.hidden_alt,
        )?;
        std::mem::swap(&mut self.hidden, &mut self.hidden_alt);
        Ok(())
    }

    /// Batched multi-token entry point on the fused CUDA path.
    ///
    /// GLM-5.2 phase 6d, Task 2: the linear/norm/add/activation stages below
    /// are computed once per layer across all `T` input rows via the
    /// `*_rows` helpers in `gpu_only.rs` (row `i` of every T-wide scratch
    /// buffer lives at offset `i * dim`, row-major by row — see the
    /// `MAX_BATCH_ROWS` scratch fields on [`DeepSeekGpuInference`]).
    ///
    /// Task 3 batches rope-write and dense/sparse attend the same way (one
    /// launch per layer for rope-write; one launch per contiguous
    /// dense/sparse run for attend — see the attention block below for why
    /// attend can't always be exactly one launch). DSA selection and MoE
    /// routing/FFN stay per-row loops — they have cross-row semantics
    /// (per-row top-k selection, expert union) that Tasks 4 and 5 own; this
    /// task only widens what they read from and write into.
    ///
    /// [`crate::model::FORWARD_BATCH_PASS_COUNT`] advances by exactly 1 per
    /// call, matching the contract stated on
    /// [`crate::model::speculative::SpeculativeBackend::forward_batch`]: "a
    /// correct batching implementation increments it once per call; a
    /// loop-based implementation would increment once per token." The CPU
    /// path already honors this (`fetch_add(1)` in
    /// `crate::model::deepseek`). The counter distinguishes a batched
    /// implementation from a loop-based one — it does not count kernel
    /// launches, and no correct implementation can reach exactly one launch
    /// per forward anyway: DSA selection and MoE routing/FFN are per-row
    /// loops with cross-row semantics (per-row top-k selection, expert
    /// union) that Tasks 4 and 5 own, and nothing in the trait's contract
    /// counts those loops as separate passes. See
    /// `gpu_batched_pass_count_advances_once_per_call` in
    /// `tests/glm_dsa_gpu.rs`.
    /// Refresh the VRAM cache's pinned tier from the RAM store's routing heat
    /// (spec §3); the same step `process_tokens` performs inline. No-op when
    /// experts are resident.
    fn mark_hot_experts(&mut self) {
        if let Some(store) = self.expert_store.as_ref() {
            let hot: Vec<(usize, usize)> = store
                .heat_snapshot()
                .into_iter()
                .take(256)
                .map(|(key, _heat)| key)
                .collect();
            self.vram_cache.mark_hot(&hot);
        }
    }

    /// Pipeline-shard entry point for ONE batch of at most
    /// [`MAX_BATCH_ROWS`] rows: run this engine's blocks over `t =
    /// hidden.len() / hidden_size` rows of hidden state (row `r` at absolute
    /// position `start_pos + r`) and return the rows after the last block,
    /// pre-`output_norm`. This is [`Self::process_tokens`] minus the
    /// embedding lookup at the front and the head at the back, which is
    /// exactly what a shard in the middle of a pipeline is: the coordinator
    /// embeds, each shard runs its range, the coordinator applies the head.
    ///
    /// `carried_in` and the returned selections are the DSA positions a
    /// `Full` indexer layer selected and the following `Shared` layers reuse,
    /// in the same host-side per-row form the CPU shard path carries over the
    /// wire (`ForwardRequest::row_selections`). When a stage boundary falls
    /// between a `Full` and a `Shared` layer the selection must travel with
    /// the hidden state or the receiving stage attends over nothing, so
    /// `carried_in[r] = Some(positions)` means row `r` starts this range with
    /// that selection in force, and the returned `Some(positions)` at `r` is
    /// the selection in force for that row after the last block. A dense
    /// engine (`dsa_top_k == None`) ignores incoming selections and returns
    /// `None` for every row, mirroring the CPU path under `--dsa off`.
    ///
    /// `carried_in` must have one entry per row: the count is the wire's, and
    /// a shorter slice would silently drop a row's selection (that row would
    /// attend densely and the pipeline would produce a different, wrong
    /// answer with no error anywhere).
    ///
    /// The KV and DSA indexer key caches used are whichever ones the engine
    /// currently holds; a shard serving several sequences swaps a sequence's
    /// own set in first -- see [`Self::process_hidden_in`], which is what the
    /// shard actually calls.
    ///
    /// Same kernels in the same order as `process_tokens`, so a range over
    /// the whole stack — or any chain of ranges — reproduces the full model's
    /// hidden state bit for bit (see `tests/glm_dsa_gpu.rs`,
    /// `gpu_layer_range_*`).
    pub fn process_hidden_rows(
        &mut self,
        hidden: &[f32],
        start_pos: usize,
        carried_in: &[Option<Vec<u32>>],
    ) -> BackendResult<HiddenRows> {
        let hidden_size = self.cfg.hidden_size;
        let t = hidden_batch_rows(
            "process_hidden_rows",
            hidden,
            hidden_size,
            Some(carried_in.len()),
        )?;
        if t == 0 || t > MAX_BATCH_ROWS {
            return Err(BackendError::OperationFailed(format!(
                "process_hidden_rows: {t} rows is outside 1..={MAX_BATCH_ROWS}"
            )));
        }
        if start_pos + t > self.max_seq {
            return Err(BackendError::OperationFailed(format!(
                "context length exceeded: {start_pos} + {t} > {}",
                self.max_seq
            )));
        }
        // A cache set handed to a sequence (`take_sequence_cache`) leaves the
        // engine with no per-block buffers of its own; entering here would
        // index empty vectors. Refused rather than left to panic, and never
        // reachable through `process_hidden_in`, which swaps a set back in.
        if self.caches_detached {
            return Err(BackendError::OperationFailed(
                "this engine's KV caches are held by a per-sequence GpuSequenceCache; \
                 enter through process_hidden_in"
                    .into(),
            ));
        }
        #[cfg(any(test, debug_assertions, feature = "diagnostics"))]
        crate::model::FORWARD_BATCH_PASS_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        self.mark_hot_experts();
        let dims = LayerDims::from_config(&self.cfg);

        self.stream
            .memcpy_htod(hidden, &mut self.hidden.slice_mut(0..t * hidden_size))
            .map_err(|e| BackendError::OperationFailed(format!("hidden upload: {e}")))?;
        let positions_host: Vec<i32> = (0..t).map(|row| (start_pos + row) as i32).collect();
        self.stream
            .memcpy_htod(&positions_host, &mut self.positions_buf.slice_mut(0..t))
            .map_err(|e| BackendError::OperationFailed(format!("positions upload: {e}")))?;

        let mut carried_selection: Vec<Option<usize>> = vec![None; t];
        let max_seq = self.max_seq;
        if let Some(dsa) = self.dsa.as_mut() {
            for (row, sel) in carried_in.iter().enumerate() {
                let Some(sel) = sel.as_deref() else { continue };
                if sel.len() > max_seq {
                    return Err(BackendError::OperationFailed(format!(
                        "process_hidden_rows: row {row}'s carried selection of {} positions \
                         exceeds max_seq {max_seq}",
                        sel.len()
                    )));
                }
                // Row `row`'s slice of `dsa.sel`, exactly where
                // `dsa_select_rows` would have written it had the `Full`
                // layer been ours.
                let host: Vec<i32> = sel.iter().map(|&p| p as i32).collect();
                let base = row * max_seq;
                self.stream
                    .memcpy_htod(&host, &mut dsa.sel.slice_mut(base..base + host.len()))
                    .map_err(|e| {
                        BackendError::OperationFailed(format!("carried sel upload: {e}"))
                    })?;
                carried_selection[row] = Some(host.len());
            }
        }

        let first = self.blocks.first_layer();
        let count = self.blocks.main_layers().len();
        for layer_idx in first..first + count {
            self.run_layer(layer_idx, dims, start_pos, &mut carried_selection)?;
        }
        self.pos = start_pos + t;

        let out = self
            .stream
            .clone_dtoh(&self.hidden.slice(0..t * hidden_size))
            .map_err(|e| BackendError::OperationFailed(format!("hidden dl: {e}")))?;
        let mut carried_out: Vec<Option<Vec<u32>>> = vec![None; t];
        if let Some(dsa) = self.dsa.as_ref() {
            for (row, len) in carried_selection.iter().enumerate() {
                let Some(n) = *len else { continue };
                let base = row * max_seq;
                let mut host = vec![0i32; n];
                self.stream
                    .memcpy_dtoh(&dsa.sel.slice(base..base + n), &mut host)
                    .map_err(|e| BackendError::OperationFailed(format!("carried sel dl: {e}")))?;
                carried_out[row] = Some(host.into_iter().map(|p| p as u32).collect());
            }
        }
        Ok((out, carried_out))
    }

    /// Single-selection form of [`Self::process_hidden_rows`]: `carried_in`
    /// describes one token, so it is only meaningful for a one-row call, and
    /// the returned selection is row 0's — `None` for a multi-row batch,
    /// where "the" selection does not exist.
    ///
    /// `pub` for the layer-range parity tests (`tests/glm_dsa_gpu.rs`,
    /// `gpu_layer_range_*`), which are its only consumers: they chain ranges
    /// a single token at a time and compare against a whole-stack run, and
    /// the one-selection-in/one-selection-out shape is what makes that
    /// chaining readable. The shard does NOT come through here — it holds
    /// per-sequence caches and sends whole `[T, hidden]` blocks, so it enters
    /// at [`Self::process_hidden_in`].
    pub fn process_hidden(
        &mut self,
        hidden: &[f32],
        start_pos: usize,
        carried_in: Option<&[u32]>,
    ) -> BackendResult<(Vec<f32>, Option<Vec<u32>>)> {
        let hidden_size = self.cfg.hidden_size;
        let t = hidden_batch_rows("process_hidden", hidden, hidden_size, None)?;
        if carried_in.is_some() && t != 1 {
            return Err(BackendError::OperationFailed(format!(
                "process_hidden: a carried DSA selection describes one token, but {t} rows \
                 were given"
            )));
        }
        let mut carried: Vec<Option<Vec<u32>>> = vec![None; t.max(1)];
        if let (Some(sel), Some(slot)) = (carried_in, carried.first_mut()) {
            *slot = Some(sel.to_vec());
        }
        let (out, carried_out) = self.process_hidden_rows(hidden, start_pos, &carried[..t])?;
        let one = if t == 1 {
            carried_out.into_iter().next().flatten()
        } else {
            None
        };
        Ok((out, one))
    }

    /// The shard's entry point: run `hidden` (`[T, hidden_size]`, any `T`)
    /// against `cache`'s attention state rather than the engine's own.
    ///
    /// A shard holds one set of weights and, like every other shard path, one
    /// KV/DSA cache set PER SEQUENCE (`SequenceTable`). The kernels read the
    /// caches off `self`, so a sequence's set is swapped in for the duration
    /// of its forward and swapped straight back out — a `Vec<CudaSlice>` move,
    /// no device traffic — which is what lets several pipelined sequences
    /// share one engine without sharing a single position's keys.
    ///
    /// `T` is not capped: the coordinator sends a whole prompt as one
    /// `[T, hidden]` prefill, so rows are run in [`MAX_BATCH_ROWS`] chunks,
    /// the same chunking `GpuInference::prefill_tokens` applies to a
    /// single-node prefill. Chunk boundaries are invisible in the result:
    /// chunk `c` runs at `start_pos + c * MAX_BATCH_ROWS` against the KV every
    /// earlier chunk already wrote, which is the same causal order a single
    /// batch of `T` rows would have had.
    ///
    /// A forward that does not complete POISONS `cache` (see
    /// [`GpuSequenceCache::is_poisoned`]): chunk `c` is already in the KV
    /// when chunk `c + 1` fails, so the cache no longer matches the position
    /// it reports and no later forward on it can be trusted. This call
    /// refuses a poisoned cache outright; the shard turns that into an
    /// `aborted` and the sequence must restart at position 0.
    pub fn process_hidden_in(
        &mut self,
        cache: &mut GpuSequenceCache,
        hidden: &[f32],
        start_pos: usize,
        carried_in: &[Option<Vec<u32>>],
    ) -> BackendResult<HiddenRows> {
        cache.ensure_usable()?;
        // Poisoned up front rather than on the error path, so a PANIC inside
        // the forward — which unwinds straight through to the restore guard
        // below without running any of the code after this call — leaves the
        // cache refusing as well. Only a completed forward clears it.
        cache.poison();
        self.swap_sequence_cache(cache);
        // The restoring swap MUST run even if the forward panics. Without a
        // guard, a slice index or a cudarc assert inside
        // `process_hidden_chunked` unwinds past the second swap; the shard
        // survives (the forward runs under `spawn_blocking`, so the panic
        // becomes a `JoinError` the RPC turns into an error response) and is
        // left holding this sequence's live buffers with
        // `caches_detached == false`. The next new sequence would then be
        // handed them by `take_sequence_cache`, and this one would swap in
        // the now-empty Vecs and panic on every subsequent forward.
        struct RestoreOnDrop<'a> {
            engine: &'a mut DeepSeekGpuInference,
            cache: &'a mut GpuSequenceCache,
        }
        impl Drop for RestoreOnDrop<'_> {
            fn drop(&mut self) {
                self.engine.swap_sequence_cache(self.cache);
            }
        }
        let guard = RestoreOnDrop {
            engine: self,
            cache,
        };
        let result = guard
            .engine
            .process_hidden_chunked(hidden, start_pos, carried_in);
        if result.is_ok() {
            let hidden_size = guard.engine.cfg.hidden_size.max(1);
            guard.cache.commit(start_pos + hidden.len() / hidden_size);
        }
        result
    }

    /// [`Self::process_hidden_rows`] over an unbounded row count, in
    /// [`MAX_BATCH_ROWS`] chunks. Private because the cache swap in
    /// [`Self::process_hidden_in`] is not optional for a shard.
    fn process_hidden_chunked(
        &mut self,
        hidden: &[f32],
        start_pos: usize,
        carried_in: &[Option<Vec<u32>>],
    ) -> BackendResult<HiddenRows> {
        let hidden_size = self.cfg.hidden_size;
        let t = hidden_batch_rows(
            "process_hidden_chunked",
            hidden,
            hidden_size,
            Some(carried_in.len()),
        )?;
        if t <= MAX_BATCH_ROWS {
            return self.process_hidden_rows(hidden, start_pos, carried_in);
        }
        let mut out = Vec::with_capacity(hidden.len());
        let mut carried_out = Vec::with_capacity(t);
        for (chunk, sels) in hidden
            .chunks(MAX_BATCH_ROWS * hidden_size)
            .zip(carried_in.chunks(MAX_BATCH_ROWS))
        {
            let pos = start_pos + out.len() / hidden_size;
            let (rows, sel) = self.process_hidden_rows(chunk, pos, sels)?;
            out.extend_from_slice(&rows);
            carried_out.extend(sel);
        }
        Ok((out, carried_out))
    }

    /// Swap `cache`'s per-block K/V and DSA indexer key buffers with the
    /// engine's, in both directions (the same call swaps back). Moves
    /// `Vec<CudaSlice>` handles only; nothing is copied on the device.
    fn swap_sequence_cache(&mut self, cache: &mut GpuSequenceCache) {
        std::mem::swap(&mut self.k_caches, &mut cache.k_caches);
        std::mem::swap(&mut self.v_caches, &mut cache.v_caches);
        if let Some(dsa) = self.dsa.as_mut() {
            std::mem::swap(&mut dsa.key_caches, &mut cache.dsa_key_caches);
        }
        self.caches_detached = !self.caches_detached;
    }

    /// A per-sequence attention cache set for the pipeline-shard path.
    ///
    /// The FIRST call hands over the engine's OWN buffers, which the shard
    /// path never enters directly (`process_hidden_in` always swaps a
    /// sequence's set in), so a shard serving one sequence costs exactly the
    /// VRAM a single-node engine of the same shape does. Later calls
    /// allocate a fresh, zeroed set of the same per-block shapes; a shard
    /// therefore pays for the sequences actually in flight, not for
    /// `max_sequences` of them.
    pub fn take_sequence_cache(&mut self) -> BackendResult<GpuSequenceCache> {
        if !self.caches_detached {
            self.caches_detached = true;
            return Ok(GpuSequenceCache {
                k_caches: std::mem::take(&mut self.k_caches),
                v_caches: std::mem::take(&mut self.v_caches),
                dsa_key_caches: self
                    .dsa
                    .as_mut()
                    .map(|d| std::mem::take(&mut d.key_caches))
                    .unwrap_or_default(),
                seq_len: 0,
                poisoned: false,
            });
        }
        let cache = match self.alloc_sequence_cache() {
            Ok(cache) => cache,
            // The VRAM expert cache may have grown into the memory a new
            // sequence's caches need. Give its LRU tier back — its experts
            // are re-uploaded on demand — and retry once before failing the
            // sequence. Frees are stream-ordered (and staging-ring uploads
            // were allocated on the ring's copy stream), so wait for both
            // streams first, or the retry may not see the memory yet.
            // Only an allocation failure: any other error (e.g. a sticky
            // context error) is returned as is, without flushing the cache.
            Err(BackendError::AllocationFailed(_)) if self.expert_store.is_some() => {
                let mut uploader = super::vram_uploader::GpuExpertUploader::new(&mut self.weights);
                self.vram_cache.evict_all_lru(&mut uploader);
                if let Some(ring) = self.upload_ring.as_ref() {
                    ring.synchronize()?;
                }
                self.stream
                    .synchronize()
                    .map_err(|e| BackendError::OperationFailed(format!("sync: {e}")))?;
                self.alloc_sequence_cache()?
            }
            Err(e) => return Err(e),
        };
        // The default expert budget was sized for the caches that existed
        // when it was derived. Re-derive it now that another sequence's set
        // is resident, so the cache does not refill into memory that no
        // longer exists and then flush itself on every failed upload.
        // (Released sequences' memory is picked up at the next admission or
        // sequence start — nothing re-derives on release.) The pinned
        // sub-tier keeps its quarter of the budget, so a tight moment does
        // not shrink it for good.
        self.rederive_expert_vram_budget();
        Ok(cache)
    }

    /// Re-derive a default expert budget from the VRAM free now (counting
    /// what the cache holds as its own). A no-op without streaming, for an
    /// explicit budget, or while released. Waits for the compute stream and
    /// the staging ring's copy stream first: frees are stream-ordered and do
    /// not count as free until they have run.
    fn rederive_expert_vram_budget(&mut self) {
        if self.expert_store.is_none() {
            return;
        }
        let synced = self
            .upload_ring
            .as_ref()
            .map_or(Ok(()), |ring| ring.synchronize())
            .and_then(|()| {
                self.stream
                    .synchronize()
                    .map_err(|e| BackendError::OperationFailed(format!("sync: {e}")))
            });
        if let Err(e) = synced {
            tracing::warn!("sync before re-deriving the expert budget failed: {e}");
            return;
        }
        self.vram_cache
            .rederive_budget(super::vram_uploader::free_device_memory(
                self.stream.context(),
            ));
    }

    /// Test seam: the next per-sequence cache allocation fails as if VRAM
    /// were exhausted, exercising `take_sequence_cache`'s evict-and-retry.
    #[doc(hidden)]
    pub fn fail_next_sequence_cache_alloc(&mut self) {
        self.fail_next_sequence_cache_alloc = true;
    }

    /// Current byte budget of the streamed-expert VRAM cache.
    #[doc(hidden)]
    pub fn expert_vram_budget(&self) -> u64 {
        self.vram_cache.budget()
    }

    /// Current pinned sub-tier budget of the streamed-expert VRAM cache.
    #[doc(hidden)]
    pub fn expert_vram_pin_budget(&self) -> u64 {
        self.vram_cache.pin_budget()
    }

    /// Test seam: overwrite the current budget WITHOUT making it explicit,
    /// so the next sequence admission's re-derivation is observable.
    #[doc(hidden)]
    pub fn set_default_expert_vram_budget_for_test(&mut self, bytes: u64) {
        self.vram_cache.set_budgets(bytes, bytes / 4);
    }

    /// Allocate a fresh, zeroed K/V (+ DSA key) cache set for one sequence.
    fn alloc_sequence_cache(&mut self) -> BackendResult<GpuSequenceCache> {
        if std::mem::take(&mut self.fail_next_sequence_cache_alloc) {
            return Err(BackendError::AllocationFailed(
                "injected sequence-cache allocation failure (test seam)".into(),
            ));
        }
        let alloc = |n: usize| -> BackendResult<CudaSlice<f32>> {
            self.stream
                .alloc_zeros::<f32>(n.max(1))
                .map_err(|e| BackendError::AllocationFailed(format!("{e}")))
        };
        Ok(GpuSequenceCache {
            k_caches: self
                .cache_geometry
                .k
                .iter()
                .map(|&n| alloc(n))
                .collect::<BackendResult<Vec<_>>>()?,
            v_caches: self
                .cache_geometry
                .v
                .iter()
                .map(|&n| alloc(n))
                .collect::<BackendResult<Vec<_>>>()?,
            dsa_key_caches: self
                .cache_geometry
                .dsa_key
                .iter()
                .map(|n| match n {
                    Some(n) => alloc(*n).map(Some),
                    None => Ok(None),
                })
                .collect::<BackendResult<Vec<_>>>()?,
            seq_len: 0,
            poisoned: false,
        })
    }

    pub fn process_tokens(
        &mut self,
        tokens: &[u32],
        mask: RowMask,
    ) -> BackendResult<Vec<RowOutput>> {
        let t = tokens.len();
        if t == 0 {
            return Ok(Vec::new());
        }
        if t > MAX_BATCH_ROWS {
            return Err(BackendError::OperationFailed(format!(
                "process_tokens: {t} rows exceeds MAX_BATCH_ROWS ({MAX_BATCH_ROWS})"
            )));
        }
        let start_pos = self.pos;
        if start_pos + t > self.max_seq {
            return Err(BackendError::OperationFailed(format!(
                "context length exceeded: {start_pos} + {t} > {}",
                self.max_seq
            )));
        }

        #[cfg(any(test, debug_assertions, feature = "diagnostics"))]
        crate::model::FORWARD_BATCH_PASS_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        if let Some(store) = self.expert_store.as_ref() {
            // Designate the hottest experts (spec §3 heat-pin sub-tier) once
            // per batch call, not once per row per MoE layer: `heat_snapshot`
            // takes a mutex and fully sorts a multi-thousand-entry heat map,
            // so re-running it ~90 layers * T times per call (as a per-row,
            // per-layer placement would) is both a real cost and a behavior
            // change from the single-token path — it would re-snapshot the
            // heat map mid-token and shift eviction decisions relative to
            // what the loop-body baseline did. Take a bounded top slice —
            // heat_snapshot is already sorted hottest-first — so the mark
            // cost stays O(k), not O(all experts).
            //
            // The hot set is derived from the STORE's global heat map, not
            // from any row's routing, so it is inherently the union across
            // rows (indeed across the whole run so far) and Task 5's per-layer
            // union changes nothing here. This matters because a hot set
            // narrowed to, say, row 0's experts would still produce correct
            // output — the VRAM cache is transparent — while silently
            // degrading the eviction policy, which no oracle can catch.
            //
            // What Task 5's union DID change is how the heat map that feeds
            // this snapshot gets WEIGHTED. Heat is bumped inside the store
            // per `get_many` access, so before the union a duplicate expert
            // shared by T rows was accessed (and heated) T times per layer;
            // now it is fetched once and heated once. Duplicates therefore
            // cool relative to row-unique experts, and eviction ordering
            // shifts accordingly — most at prefill widths, where T=8
            // collapses eight accesses into one. This does not affect
            // output (the VRAM cache is transparent), only which experts
            // survive eviction.
            //
            // Left as-is deliberately. The honest correction is to bump heat
            // by the number of `(row, position)` pairs routing to each id,
            // which the store cannot express today — `get_many` takes ids,
            // not multiplicities — so fixing it is an `ExpertStore` API
            // change and belongs in its own ticket, not smuggled in behind
            // a batching refactor.
            let hot: Vec<(usize, usize)> = store
                .heat_snapshot()
                .into_iter()
                .take(256)
                .map(|(key, _heat)| key)
                .collect();
            self.vram_cache.mark_hot(&hot);
        }

        // Read the scalar config fields the forward needs into one `Copy`
        // bundle instead of cloning the whole `ModelConfig` every call
        // (AGENTS.md: hot paths avoid allocations). Read ONCE per call, not
        // once per layer, and passed by value into `run_layer`.
        let dims = LayerDims::from_config(&self.cfg);
        let hidden_size = dims.hidden_size;
        let norm_eps = dims.norm_eps;
        let num_layers = self.cfg.num_layers;

        // Embedding lookup on CPU (row copy) per row, uploaded into row `r`'s
        // slice of the T-wide `hidden` buffer.
        for (row, &token_id) in tokens.iter().enumerate() {
            let emb = self.blocks.embed(token_id)?;
            let off = row * hidden_size;
            self.stream
                .memcpy_htod(
                    emb.as_f32()?,
                    &mut self.hidden.slice_mut(off..off + hidden_size),
                )
                .map_err(|e| BackendError::OperationFailed(format!("embed upload: {e}")))?;
        }

        // Per-row absolute causal position, uploaded ONCE for the whole
        // call (not per layer): `position = start_pos + row` never changes
        // across layers, unlike the DSA selection below. Read by
        // `mla_rope_write_rows`/`mla_attn_rows` as a device array — see
        // `positions_buf`'s field doc for why this must not collapse into a
        // scalar base plus row.
        let positions_host: Vec<i32> = (0..t).map(|row| (start_pos + row) as i32).collect();
        self.stream
            .memcpy_htod(&positions_host, &mut self.positions_buf.slice_mut(0..t))
            .map_err(|e| BackendError::OperationFailed(format!("positions upload: {e}")))?;

        // The DSA selection LENGTH in force for each row, carried across
        // layers independently per row: `Full` layers overwrite a row's
        // entry, `Shared` layers attend over it. Each row is its own token
        // walking the same per-layer indexer/Shared rules the single-token
        // path applied.
        //
        // This local only tracks the length. The actual selected positions
        // live in the device-side `DsaGpu::sel` buffer, which — unlike this
        // local and unlike DSA's other scratch (`k`/`k_norm`/`q`/`w`/
        // `scores`) — is T-wide and DOES persist row `r`'s selection across
        // the gap between the `Computes` layer that writes it and a later
        // `Shared` layer that reads it back for that SAME row. Getting that
        // wrong (e.g. treating `sel` as if it held only the most recently
        // written row) makes row 0 attend over a different row's selected
        // positions — see `dsa_select_rows`'s doc comment and the
        // `gpu_batched_shared_layer_reuse_at_t2_matches_sequential` oracle.
        let mut carried_selection: Vec<Option<usize>> = vec![None; t];

        for layer_idx in 0..num_layers {
            self.run_layer(layer_idx, dims, start_pos, &mut carried_selection)?;
        }

        self.pos = start_pos + t;
        // (A `Range` engine never gets here: `blocks.embed` refused above.)

        // ---- Output: batched output_norm + logits over all T rows, then select per row ----
        let want_any_logits = (0..t).any(|r| mask.logits.wants(r, t));
        if want_any_logits {
            norm_gpu_rows(
                &self.kernels,
                &self.weights,
                &self.stream,
                hidden_size,
                norm_eps,
                "output_norm.weight",
                "__no_bias__",
                0,
                0,
                t,
                &self.hidden,
                &mut self.h_norm,
            )?;
            linear_gpu_rows(
                &self.kernels,
                &self.weights,
                &self.stream,
                "output.weight",
                None,
                0,
                0,
                t,
                &self.h_norm,
                &mut self.logits_buf,
            )?;
        }

        let vocab_size = self.cfg.vocab_size;
        let mut outputs = Vec::with_capacity(t);
        for row in 0..t {
            let want_logits = mask.logits.wants(row, t);
            let want_hidden = mask.hidden.wants(row, t);

            let logits = if want_logits {
                let off = row * vocab_size;
                Some(
                    self.stream
                        .clone_dtoh(&self.logits_buf.slice(off..off + vocab_size))
                        .map_err(|e| BackendError::OperationFailed(format!("logits dl: {e}")))?,
                )
            } else {
                None
            };
            let hidden = if want_hidden {
                let off = row * hidden_size;
                Some(
                    self.stream
                        .clone_dtoh(&self.hidden.slice(off..off + hidden_size))
                        .map_err(|e| {
                            BackendError::OperationFailed(format!("row hidden dl: {e}"))
                        })?,
                )
            } else {
                None
            };
            outputs.push(RowOutput { logits, hidden });
        }
        Ok(outputs)
    }

    /// `ffn_accum[row] += w * ffn_down[row]`.
    fn scale_add(&mut self, w: f32, row: usize, n: usize) -> BackendResult<()> {
        let off = row * n;
        let config = scale_add_config(n);
        crate::launch_kernel!(
            self.stream,
            self.kernels.scale_add_f32,
            config,
            &mut self.ffn_accum.slice_mut(off..off + n),
            &self.ffn_down.slice(off..off + n),
            &w,
            &(n as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("scale_add: {e}")))
    }

    /// Apply streamed routed expert `e` (resident on the device as
    /// `handle`) to EVERY `(row, position)` of `routes` that routes to it,
    /// writing each result into that pair's own indexed slot
    /// (`row * top_k + position`) rather than accumulating it as it arrives.
    /// Slot writes are indexed, so the order experts arrive in (VRAM hits
    /// first, then the RAM store's chunks in read-completion order) cannot
    /// reorder any row's reduce — that runs afterwards in selection order
    /// per row, bit-identically to a per-row loop. Marks each written slot
    /// in `filled`.
    fn apply_streamed_expert(
        &mut self,
        routes: &[(Vec<usize>, Vec<f32>)],
        e: usize,
        handle: &super::vram_uploader::ExpertVramNames,
        e_inter: usize,
        top_k: usize,
        filled: &mut [bool],
    ) -> BackendResult<()> {
        for (row, (idx, _w)) in routes.iter().enumerate() {
            for (position, &id) in idx.iter().enumerate() {
                if id != e {
                    continue;
                }
                let slot = row * top_k + position;
                filled[slot] = true;
                swiglu_ffn(
                    &self.kernels,
                    &self.weights,
                    &self.stream,
                    &self.h_norm,
                    &mut self.ffn_gate,
                    &mut self.ffn_up,
                    &mut self.ffn_act,
                    &mut self.expert_slots,
                    &handle.gate,
                    &handle.up,
                    &handle.down,
                    e_inter,
                    RowSpan {
                        in_row: row,
                        out_row: slot,
                        n_rows: 1,
                    },
                )?;
            }
        }
        Ok(())
    }

    /// `ffn_accum[row] += w * expert_slots[slot]`.
    ///
    /// The streamed MoE path's reduce (see [`Self::expert_slots`]): the
    /// destination row and the source slot are addressed independently so
    /// that a row's positions can be summed in ITS OWN selection order
    /// regardless of the chunk order the fetch happened to produce.
    fn scale_add_slot(&mut self, w: f32, row: usize, slot: usize, n: usize) -> BackendResult<()> {
        let dst = row * n;
        let src = slot * n;
        let config = scale_add_config(n);
        crate::launch_kernel!(
            self.stream,
            self.kernels.scale_add_f32,
            config,
            &mut self.ffn_accum.slice_mut(dst..dst + n),
            &self.expert_slots.slice(src..src + n),
            &w,
            &(n as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("scale_add slot: {e}")))
    }
}

/// Launch geometry shared by both `scale_add*` variants, so the two cannot
/// drift into launching the same kernel with different block sizes.
fn scale_add_config(n: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// gate/up/silu/mul/down into `ffn_down`, using the `ffn_gate/ffn_up/ffn_act`
/// scratch buffers (sized for the largest intermediate; kernels launch at the
/// actual `inter` size).
///
/// The row window a [`swiglu_ffn`] call reads and where its output lands.
///
/// These three were adjacent bare `usize` parameters on a 15-argument
/// function, so a streamed-MoE call site read `..., e_inter, row, row *
/// top_k + position, 1)` — three unlabelled integers in a row, any
/// transposition of which compiled silently and would have been caught only
/// by an end-to-end logits oracle. Naming them makes the call sites
/// self-describing (GLM-5.2 phase 6d, Task 5 fix round).
#[derive(Copy, Clone)]
struct RowSpan {
    /// First row of `h_norm` — and, since every caller keeps them
    /// row-aligned, of the gate/up/act scratch — to read. The batched
    /// dense-FFN call passes `in_row: 0, n_rows: t` to run all T rows in
    /// lockstep; the per-row MoE loop passes `in_row: row, n_rows: 1` to run
    /// exactly one row over its own slice of the (still T-wide) `h_norm`
    /// (GLM-5.2 phase 6d, Task 2).
    in_row: usize,
    /// First row of the FINAL (down-projection) destination to write,
    /// addressed separately because the streamed MoE path sends each
    /// expert's result to a per-`(row, position)` slot in a
    /// `top_k`-times-wider buffer rather than to row `in_row` of `ffn_down`
    /// (GLM-5.2 phase 6d, Task 5). Every other caller passes
    /// `out_row == in_row`, which is exactly the pre-Task-5 single-offset
    /// behaviour.
    out_row: usize,
    /// Number of consecutive rows processed in lockstep.
    n_rows: usize,
}

/// Free function taking the individual buffers (rather than `&mut self`) so the
/// caller can pass a weight name borrowed from `self.layer_names` alongside the
/// disjoint `&mut` scratch-buffer borrows without borrowing all of `self`.
#[allow(clippy::too_many_arguments)]
fn swiglu_ffn(
    kernels: &CudaKernels,
    weights: &GpuWeightStore,
    stream: &Arc<CudaStream>,
    h_norm: &CudaSlice<f32>,
    ffn_gate: &mut CudaSlice<f32>,
    ffn_up: &mut CudaSlice<f32>,
    ffn_act: &mut CudaSlice<f32>,
    ffn_down: &mut CudaSlice<f32>,
    gate_name: &str,
    up_name: &str,
    down_name: &str,
    inter: usize,
    span: RowSpan,
) -> BackendResult<()> {
    let RowSpan {
        in_row,
        out_row,
        n_rows,
    } = span;
    linear_gpu_rows(
        kernels, weights, stream, gate_name, None, in_row, in_row, n_rows, h_norm, ffn_gate,
    )?;
    linear_gpu_rows(
        kernels, weights, stream, up_name, None, in_row, in_row, n_rows, h_norm, ffn_up,
    )?;
    silu_gpu_rows(kernels, stream, inter, in_row, n_rows, ffn_gate)?;
    mul_gpu_rows(
        kernels, stream, inter, in_row, n_rows, ffn_gate, ffn_up, ffn_act,
    )?;
    linear_gpu_rows(
        kernels, weights, stream, down_name, None, in_row, out_row, n_rows, ffn_act, ffn_down,
    )?;
    Ok(())
}

/// One [`RowOutput`] as the `(logits, hidden)` pair
/// [`SpeculativeBackend`] deals in. Both must be present: the caller chose
/// the [`RowMask`], so a `None` here is a mask/consumer disagreement, not a
/// legitimately empty result, and returning a zero-length tensor instead
/// would hand the policy a plausible-looking lie.
fn row_output_to_tensors(row: RowOutput) -> ModelResult<(Tensor, Tensor)> {
    let logits = row.logits.ok_or_else(|| {
        ModelError::ConfigError(
            "MTP: process_tokens returned a row without logits despite RowSelect::All".into(),
        )
    })?;
    let hidden = row.hidden.ok_or_else(|| {
        ModelError::ConfigError(
            "MTP: process_tokens returned a row without a hidden state despite RowSelect::All"
                .into(),
        )
    })?;
    Ok((
        Tensor::from_f32(&logits, vec![logits.len()])?,
        Tensor::from_f32(&hidden, vec![hidden.len()])?,
    ))
}

/// The fused CUDA path's half of MTP speculative decoding. The draft/verify
/// ACCEPTANCE POLICY is not here and must not be duplicated here — it lives
/// exactly once, in [`crate::model::speculative::mtp_generate`], shared with
/// [`crate::model::deepseek::CpuMtpDriver`]. This impl supplies only the
/// primitives that policy asks for.
impl SpeculativeBackend for DeepSeekGpuInference {
    /// Prompt through Task 6's batched prefill, then ONE more
    /// `process_tokens` for the last position so its `(logits, hidden)` come
    /// back. The split is because prefill deliberately materializes nothing
    /// (`RowSelect::None`) — asking it for the last row's outputs would mean
    /// either a mask that varies by chunk or a logits/hidden download on
    /// every chunk of a long prompt.
    fn prefill(&mut self, tokens: &[u32]) -> ModelResult<(Tensor, Tensor)> {
        let (&last, prefix) = tokens
            .split_last()
            .ok_or_else(|| ModelError::ConfigError("empty prompt".into()))?;
        GpuInference::prefill_tokens(self, prefix).map_err(ModelError::Backend)?;
        let mask = RowMask {
            logits: RowSelect::Last,
            hidden: RowSelect::Last,
        };
        let row = self
            .process_tokens(&[last], mask)
            .map_err(ModelError::Backend)?
            .pop()
            .ok_or_else(|| {
                ModelError::ConfigError(
                    "MTP prefill: process_tokens(1 token) returned 0 rows".into(),
                )
            })?;
        row_output_to_tensors(row)
    }

    /// One `process_tokens` call for the whole batch, which is what makes
    /// `FORWARD_BATCH_PASS_COUNT` advance by exactly 1 per call rather than
    /// by `tokens.len()` — see the trait's own requirement and
    /// `gpu_batched_pass_count_advances_once_per_call`.
    ///
    /// `hidden: RowSelect::All`, not `Last`, even though `mtp_generate` only
    /// ever reads the LAST row's hidden state (`h2`, to draft the next
    /// speculation from) and discards `h1` unread. The trait returns a
    /// `(logits, hidden)` pair PER ROW, so every row has to carry a real
    /// hidden tensor: this backend has a `RowMask` that could express
    /// "logits for both rows, hidden for one" — which is precisely the
    /// follow-on the trait doc records — but the trait's signature cannot,
    /// and the alternatives are worse. A zero-length tensor for `h1` is a
    /// lie the type does not carry, and a signature redesign is a separate
    /// ticket. So both rows are materialized and the cost is one extra
    /// `hidden_size` D2H copy per verify step: measurable, not incorrect.
    fn forward_batch(&mut self, tokens: &[u32]) -> ModelResult<Vec<(Tensor, Tensor)>> {
        let mask = RowMask {
            logits: RowSelect::All,
            hidden: RowSelect::All,
        };
        self.process_tokens(tokens, mask)
            .map_err(ModelError::Backend)?
            .into_iter()
            .map(row_output_to_tensors)
            .collect()
    }

    fn draft(&mut self, hidden: &Tensor, token: u32) -> ModelResult<Tensor> {
        let logits = self
            .draft_head_step(hidden, token)
            .map_err(ModelError::Backend)?;
        Ok(Tensor::from_f32(&logits, vec![logits.len()])?)
    }

    /// Un-counting the positions is the whole rollback — but on this path
    /// that is a conclusion, not an inheritance. The trait doc warns that the
    /// CPU implementor's free correctness "is a fact about the CPU cache's
    /// layout, not a property every implementor gets automatically". So here
    /// is the property, per position-indexed buffer on the device: a
    /// rolled-back slot is always WRITTEN before it is READ, so no subsequent
    /// read can observe the rejected draft's leftovers and there is nothing
    /// to zero.
    ///
    /// Let `p` be `self.pos` after this returns. Every DENSE read below is
    /// bounded by a per-row causal position taken from `positions_buf`, which
    /// `process_tokens` re-uploads from scratch every call
    /// (`positions[row] = start_pos + row`, with `start_pos == p` on the next
    /// call) — never from persistent state, and never as a scalar base the
    /// kernels re-derive. The one SPARSE read, `mla_attn_sparse_rows`, is
    /// bounded instead by `sel_lens[row]` and the contents of `sel`; item 3
    /// supplies that argument separately rather than folding it into this
    /// one.
    ///
    /// 1. **`k_caches[l]` / `v_caches[l]`** (main MLA KV). Written by
    ///    `mla_rope_write_rows`, one launch covering ALL `t` rows, which
    ///    Task 3 deliberately hoisted ahead of every attend in the same layer
    ///    body. Read by `mla_attn_rows` over `t in 0..=positions[row]` and by
    ///    `mla_attn_sparse_rows` over the positions listed in `sel`. On the
    ///    next call row `r` writes slot `p + r` and then reads only
    ///    `0..=p + r`: slots below `p` were written by committed calls, slots
    ///    `p..=p + r` by this call's own hoisted rope-write. Slots above
    ///    `p + r` — which is where a rejected draft's row lives — are outside
    ///    every read bound.
    /// 2. **The per-`Full`-layer DSA indexer key cache**
    ///    (`DsaGpu::key_caches[l]`). Written by `dsa_select_rows`, again for
    ///    every row before ANY row is scored (same hoist, for the same
    ///    reason: row `r`'s candidate pool includes rows `< r` of this
    ///    batch). Read by `dsa_scores_rows`, whose thread for key `s` returns
    ///    immediately unless `s < positions[row] + 1`. Identical bound,
    ///    identical conclusion.
    /// 3. **`DsaGpu::sel`** (selected positions). This one is indexed by ROW,
    ///    not by position, so rolling `pos` back cannot strand anything in
    ///    it; what matters is that its CONTENTS are never read stale. A row's
    ///    `sel` slice is read by `mla_attn_sparse_rows` only when that row's
    ///    `carried_selection` entry is `Some`, and `carried_selection` is a
    ///    fresh host-side `vec![None; t]` per `process_tokens` call that only
    ///    a `Computes` layer sets — and a `Computes` layer writes every row's
    ///    `sel` slice in the same call, immediately before. So a read of
    ///    `sel` is unreachable without a write to it earlier in the same
    ///    call.
    /// 4. **The draft block's caches** (`k_caches[num_layers]`,
    ///    `v_caches[num_layers]`, `key_caches[num_layers]`). Same kernels,
    ///    same bounds, one row: `draft_head_step` writes `positions_buf[0] =
    ///    self.pos` and the block writes slot `self.pos` before reading
    ///    `0..=self.pos`. Note also that the draft's write position is
    ///    monotonically increasing across a run even WITH rollbacks — accept
    ///    moves `pos` by `+2`, reject by `+2` then `-1` — so the draft cache
    ///    never has a slot to strand in the first place. The write-before-read
    ///    bound is what makes it correct; the monotonicity is why it would be
    ///    correct even without it.
    ///
    ///    Corollary, and a CPU-PARITY fact rather than a rollback fact — do
    ///    not blur the two: because drafts land at `P`, `P+2`, `P+4` on a run
    ///    of accepts, the draft block's cache is SPARSE. Its attend covers
    ///    `0..=pos`, so it reads slots it never wrote; those hold zeros from
    ///    `alloc_zeros`, and a zero K/V row contributes a fixed, content-free
    ///    term rather than another position's leftovers. That matches what
    ///    the CPU driver does with its private `mtp_cache`, which is equally
    ///    sparse for the same reason (see `MtpHead::forward`'s cache
    ///    handling) — so the two backends draft from the same thing. It is
    ///    not an argument that rollback is safe; rollback safety is the
    ///    write-before-read bound above.
    ///
    /// Conclusion: no buffer needs explicit invalidation, and the reason is
    /// the write-before-read ordering above rather than anything about how
    /// the caches happen to be laid out. Do NOT "fix" this by memsetting
    /// caches on rollback — that would cost a `heads * max_seq`-sized clear
    /// per layer to restore a property the kernels' own causal bounds already
    /// guarantee.
    fn rollback(&mut self, n: usize) -> ModelResult<()> {
        if n > self.pos {
            return Err(ModelError::ConfigError(format!(
                "MTP rollback of {n} positions exceeds the current position {}",
                self.pos
            )));
        }
        self.pos -= n;
        Ok(())
    }

    fn positions_remaining(&self) -> usize {
        self.max_seq.saturating_sub(self.pos)
    }
}

impl GpuInference for DeepSeekGpuInference {
    fn forward(&mut self, token_id: u32) -> BackendResult<Vec<f32>> {
        let mask = RowMask {
            logits: RowSelect::Last,
            hidden: RowSelect::None,
        };
        let row = self
            .process_tokens(&[token_id], mask)?
            .pop()
            .expect("process_tokens returns one row per input token");
        Ok(row.logits.expect("RowSelect::Last must materialize logits"))
    }

    fn prefill_token(&mut self, token_id: u32) -> BackendResult<()> {
        let mask = RowMask {
            logits: RowSelect::None,
            hidden: RowSelect::None,
        };
        self.process_tokens(&[token_id], mask).map(|_| ())
    }

    fn prefill_tokens(&mut self, tokens: &[u32]) -> BackendResult<()> {
        let mask = RowMask {
            logits: RowSelect::None,
            hidden: RowSelect::None,
        };
        for chunk in tokens.chunks(MAX_BATCH_ROWS) {
            self.process_tokens(chunk, mask)?;
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.pos = 0;
        // A new sequence: size a default expert budget to the VRAM free now.
        self.rederive_expert_vram_budget();
    }

    fn position(&self) -> usize {
        self.pos
    }

    fn restore_device_caches(&mut self) -> BackendResult<()> {
        self.vram_cache.restore();
        // Frees are stream-ordered, possibly on another engine's streams
        // (e.g. the model this one replaced): wait for every stream in the
        // context, so the free-memory figure the budget is derived from
        // counts them.
        self.stream
            .context()
            .synchronize()
            .map_err(|e| BackendError::OperationFailed(format!("context sync: {e}")))?;
        self.rederive_expert_vram_budget();
        Ok(())
    }

    fn release_device_caches(&mut self) -> BackendResult<u64> {
        let before = self.vram_cache.stats().resident_bytes;
        let mut uploader = super::vram_uploader::GpuExpertUploader::new(&mut self.weights);
        self.vram_cache.release(&mut uploader);
        let freed = before.saturating_sub(self.vram_cache.stats().resident_bytes);
        if let Some(ring) = self.upload_ring.as_ref() {
            ring.synchronize()?;
        }
        self.stream
            .synchronize()
            .map_err(|e| BackendError::OperationFailed(format!("sync: {e}")))?;
        Ok(freed)
    }

    fn vram_cache_stats(&self) -> Option<crate::model::streaming::VramCacheStats> {
        Some(self.vram_cache_stats())
    }

    /// `Some` only with a loaded MTP head. Gating here rather than inside
    /// [`SpeculativeBackend::draft`] is what lets the engine print an honest
    /// "MTP unavailable, running plain decode" note instead of starting a
    /// speculative run that fails on its first draft.
    fn as_speculative(&mut self) -> Option<&mut dyn SpeculativeBackend> {
        if self.mtp.is_some() { Some(self) } else { None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIMS: (usize, usize, usize) = (4, 32, 16);

    fn dsa_layer() -> DsaLayerShape {
        DsaLayerShape {
            indexer_dims: Some(DIMS),
            uses_q_lora: true,
            k_norm_bias_named: true,
        }
    }

    fn plain_layer() -> DsaLayerShape {
        DsaLayerShape {
            indexer_dims: None,
            uses_q_lora: true,
            k_norm_bias_named: false,
        }
    }

    /// The happy path, and the anchor for the polarity check below: if the `!`
    /// in `if !layer.uses_q_lora` were ever dropped, this valid model would be
    /// rejected and this test would fail — which is the whole point of pairing
    /// it with `rejects_a_dsa_layer_off_the_q_lora_path`.
    #[test]
    fn accepts_uniform_dsa_layers_on_the_q_lora_path() {
        let layers = vec![dsa_layer(), dsa_layer(), plain_layer(), dsa_layer()];
        validate_dsa_supported(Some(512), &layers).expect("uniform Q-LoRA DSA must be accepted");
    }

    /// A model with no indexers at all is not a DSA model; validation must not
    /// impose the Q-LoRA requirement on it.
    #[test]
    fn accepts_a_model_without_indexers_even_without_q_lora() {
        let layers = vec![plain_layer(), plain_layer()];
        validate_dsa_supported(None, &layers).expect("no indexers means nothing to validate");
    }

    #[test]
    fn rejects_dsa_without_a_model_level_q_lora_rank() {
        let err = validate_dsa_supported(None, &[dsa_layer()])
            .expect_err("DSA without q_lora_rank must be rejected");
        assert!(
            format!("{err}").contains("q_lora_rank"),
            "error must name the missing config: {err}"
        );
    }

    /// The inverse of `accepts_uniform_dsa_layers_on_the_q_lora_path`. Together
    /// they pin the polarity of `uses_q_lora`: dropping the `!` flips both, so
    /// no single-character inversion can leave the suite green while silently
    /// accepting exactly the models the guard exists to reject.
    #[test]
    fn rejects_a_dsa_layer_off_the_q_lora_path() {
        let layers = vec![
            dsa_layer(),
            DsaLayerShape {
                indexer_dims: Some(DIMS),
                uses_q_lora: false,
                k_norm_bias_named: true,
            },
        ];
        let err = validate_dsa_supported(Some(512), &layers)
            .expect_err("an indexer on a direct-q_proj layer must be rejected");
        let msg = format!("{err}");
        assert!(msg.contains("layer 1"), "error must name the layer: {msg}");
        assert!(
            msg.contains("projects Q directly"),
            "error must explain the cause: {msg}"
        );
    }

    /// Each of the three dims independently, because the scratch is sized from
    /// the first indexer and a mismatch in any one of them undersizes a buffer.
    #[test]
    fn rejects_divergent_indexer_dims_on_a_later_layer() {
        let (h, d, r) = DIMS;
        for (what, dims) in [
            ("index_n_heads", (h + 1, d, r)),
            ("index_head_dim", (h, d * 2, r)),
            ("rope_dims", (h, d, r / 2)),
        ] {
            let layers = vec![
                dsa_layer(),
                DsaLayerShape {
                    indexer_dims: Some(dims),
                    uses_q_lora: true,
                    k_norm_bias_named: true,
                },
            ];
            let err = validate_dsa_supported(Some(512), &layers)
                .expect_err(&format!("divergent {what} must be rejected"));
            let msg = format!("{err}");
            assert!(
                msg.contains("layer 1") && msg.contains("indexer dims"),
                "error for divergent {what} must name the layer and the dims: {msg}"
            );
        }
    }

    /// A `rope_dims` wider than `index_head_dim` makes `dsa_rope`'s
    /// `(d_i - rope_dims)` offset negative, so the kernel writes *ahead* of the
    /// indexer key/query buffers — silent device memory corruption. Must be a
    /// hard error before any device state is allocated.
    #[test]
    fn rejects_rope_dims_wider_than_index_head_dim() {
        let (h, d, _) = DIMS;
        let layers = vec![DsaLayerShape {
            indexer_dims: Some((h, d, d + 1)),
            uses_q_lora: true,
            k_norm_bias_named: true,
        }];
        let err = validate_dsa_supported(Some(512), &layers)
            .expect_err("rope_dims > index_head_dim must be rejected");
        let msg = format!("{err}");
        assert!(msg.contains("layer 0"), "error must name the layer: {msg}");
        assert!(
            msg.contains("rope_dims") && msg.contains("index_head_dim"),
            "error must name both dims: {msg}"
        );

        // Caught on a *later* layer too, not just the one the geometry is
        // sampled from (a uniform-but-invalid model must not slip past by
        // matching `first_dims`).
        let bad = DsaLayerShape {
            indexer_dims: Some((h, d, d + 1)),
            uses_q_lora: true,
            k_norm_bias_named: true,
        };
        let err = validate_dsa_supported(Some(512), &[dsa_layer(), bad])
            .expect_err("a later layer's oversized rope_dims must be rejected");
        assert!(
            format!("{err}").contains("layer 1"),
            "error must name the offending layer: {err}"
        );
    }

    /// The boundary: `rope_dims == index_head_dim` rotates the whole vector
    /// (offset 0) and is legitimate — the guard must not be `>=`.
    #[test]
    fn accepts_rope_dims_equal_to_index_head_dim() {
        let (h, d, _) = DIMS;
        let layers = vec![DsaLayerShape {
            indexer_dims: Some((h, d, d)),
            uses_q_lora: true,
            k_norm_bias_named: true,
        }];
        validate_dsa_supported(Some(512), &layers)
            .expect("full-width rope (offset 0) must be accepted");
    }

    /// A range holding an indexer computes; the single-node case and any
    /// shard whose slice contains a `Full` layer.
    #[test]
    fn a_range_with_an_indexer_computes_selections() {
        assert_eq!(
            dsa_engine_mode(Some(2048), true, true),
            DsaMode::Computes(2048)
        );
    }

    /// The regression this pairing exists for. A shard whose slice fell
    /// entirely inside a run of `Shared` layers must still hold DSA state:
    /// with none, `dsa_layer_role` reads "no `dsa`" as "nothing is carried",
    /// `process_hidden_rows` never uploads `carried_in` and never builds
    /// `carried_out`, and the upstream selection is dropped — this stage AND
    /// every stage after it silently attend densely on a model the CPU path
    /// runs sparsely.
    #[test]
    fn a_range_without_an_indexer_inherits_the_upstream_selection() {
        assert_eq!(
            dsa_engine_mode(Some(2048), true, false),
            DsaMode::CarriedOnly(2048),
            "a Shared-only shard range must carry DSA state, not fall back to dense"
        );
    }

    /// `--dsa off` (and a zero top-k) is dense everywhere, indexers or not:
    /// there is no selection to inherit.
    #[test]
    fn dsa_off_is_off_on_every_range() {
        for range_has_indexer in [true, false] {
            assert_eq!(dsa_engine_mode(None, true, range_has_indexer), DsaMode::Off);
            assert_eq!(
                dsa_engine_mode(Some(0), true, range_has_indexer),
                DsaMode::Off
            );
        }
    }

    /// `--dsa-topk` on a model that carries no indexer config at all must not
    /// be read as "somebody upstream is selecting". Nothing selects on such a
    /// model, so `CarriedOnly` would allocate a selection buffer nothing ever
    /// writes and mark every layer as inheriting a selection that cannot
    /// exist.
    #[test]
    fn a_top_k_on_a_model_without_dsa_is_still_off() {
        assert_eq!(dsa_engine_mode(Some(2048), false, false), DsaMode::Off);
    }

    /// Every hidden-state entry point rejects the same two shapes, and the
    /// message must name the one the bad shape came in through — all four
    /// used to say `process_hidden:` regardless.
    #[test]
    fn a_shape_error_names_the_entry_point_it_came_in_through() {
        let err = hidden_batch_rows("process_hidden_chunked", &[0.0; 7], 4, None)
            .expect_err("7 values is not a whole number of 4-wide rows");
        let msg = format!("{err}");
        assert!(msg.contains("process_hidden_chunked"), "{msg}");
        assert!(msg.contains('7') && msg.contains('4'), "{msg}");

        let err = hidden_batch_rows("process_hidden_rows", &[0.0; 8], 4, Some(3))
            .expect_err("3 carried selections for 2 rows");
        let msg = format!("{err}");
        assert!(msg.contains("process_hidden_rows"), "{msg}");
        assert!(msg.contains('3') && msg.contains('2'), "{msg}");
    }

    /// `hidden_size == 0` divides by zero if it reaches the row arithmetic.
    #[test]
    fn a_zero_width_model_is_rejected_before_dividing_by_it() {
        hidden_batch_rows("process_hidden", &[0.0; 8], 0, None)
            .expect_err("a zero hidden_size must be rejected, not divided by");
    }

    #[test]
    fn the_row_count_and_carried_arity_agree_on_the_happy_path() {
        assert_eq!(
            hidden_batch_rows("process_hidden_rows", &[0.0; 12], 4, Some(3)).unwrap(),
            3
        );
        // The single-selection entry point skips the arity check: its
        // carried argument is one optional selection, not one per row.
        assert_eq!(
            hidden_batch_rows("process_hidden", &[0.0; 12], 4, None).unwrap(),
            3
        );
    }

    /// A cache with no device buffers: the poison state machine is pure host
    /// bookkeeping, so it is exercisable without a CUDA context.
    fn empty_cache() -> GpuSequenceCache {
        GpuSequenceCache {
            k_caches: Vec::new(),
            v_caches: Vec::new(),
            dsa_key_caches: Vec::new(),
            seq_len: 0,
            poisoned: false,
        }
    }

    /// A forward that did not complete leaves chunks `0..c` in the KV while
    /// `seq_len` still points before them. Retrying at the reported position
    /// would rewrite the early positions and leave the later ones holding
    /// the aborted attempt's keys — degraded output with no error. Every
    /// later forward must be refused instead.
    #[test]
    fn a_cache_refuses_every_forward_after_an_incomplete_one() {
        let mut cache = empty_cache();
        cache.commit(16);
        cache.ensure_usable().expect("a committed cache is usable");

        cache.poison();
        assert!(cache.is_poisoned());
        let err = cache
            .ensure_usable()
            .expect_err("a poisoned cache must refuse the next forward");
        let msg = format!("{err}");
        assert!(msg.contains("poisoned"), "{msg}");
        assert!(
            msg.contains("16"),
            "the message must say how far the KV was trusted: {msg}"
        );
        assert_eq!(
            cache.seq_len(),
            16,
            "poisoning must not move the reported position — the whole problem \
             is that the KV ran past it"
        );

        // Refusal is sticky: a second look does not clear it.
        cache
            .ensure_usable()
            .expect_err("poisoning is not consumed by being observed");
    }

    /// The recovery path: only a completed forward clears the poison, which
    /// is what a restart at position 0 gets by building a fresh cache — and
    /// what `process_hidden_in` does on the way out of a successful call.
    #[test]
    fn a_completed_forward_clears_the_poison() {
        let mut cache = empty_cache();
        cache.poison();
        cache.commit(32);
        assert!(!cache.is_poisoned());
        assert_eq!(cache.seq_len(), 32);
        cache.ensure_usable().expect("a committed cache is usable");
    }

    /// A fresh cache has written nothing and is trusted; `take_sequence_cache`
    /// must not hand back one that refuses its own first forward.
    #[test]
    fn a_fresh_cache_is_not_poisoned() {
        let cache = empty_cache();
        assert!(!cache.is_poisoned());
        assert_eq!(cache.seq_len(), 0);
        cache.ensure_usable().expect("a fresh cache is usable");
    }
}
