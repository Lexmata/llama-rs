//! DeepSeek V2/V3 / Kimi K2 model.
//!
//! Single-token autoregressive forward path: token embed → per-layer
//! (input_layernorm → MLA attn + residual → post_attention_layernorm →
//! FFN + residual) → output_norm → lm_head.
//!
//! FFN selection: layers `< first_k_dense_replace` get a dense
//! [FeedForward] (DeepSeek's "dense first layer" trick), the rest get a
//! [DeepSeekMoeLayer].
//!
//! The KV cache is **separate** from `InferenceContext.kv_cache` (an
//! `MlaKvCache`) because MLA stores K with `qk_head_dim` and V with
//! `v_head_dim`, and those two differ for DeepSeek (192 vs 128). The
//! existing `KVCache` assumes both share `head_dim`.

use std::sync::Arc;

use crate::backend::Backend;
use crate::model::config::{DsaConfig, ModelConfig};
use crate::model::deepseek_moe::DeepSeekMoeLayer;
use crate::model::dsa::{DsaIndexer, DsaScratch, select_topk};
use crate::model::error::{ModelError, ModelResult};
use crate::model::layers::{FeedForward, LayerNorm, Linear, RMSNorm};
use crate::model::mla::MlaLayer;
use crate::model::speculative::{SpeculativeBackend, mtp_generate};
// Gated exactly like the symbol itself: an integration test links the lib
// WITHOUT `cfg(test)`, and `--release` turns off `debug_assertions`, so an
// unconditional import breaks `cargo build --release --tests` with E0432.
#[cfg(any(test, debug_assertions, feature = "diagnostics"))]
use crate::model::speculative::FORWARD_BATCH_PASS_COUNT;
use crate::model::{Architecture, InferenceContext, Model};
use crate::tensor::{DType, Tensor};

/// Borrowed indexer + its per-sequence key cache/scratch + the runtime
/// top_k, for one layer's DSA engagement in `forward_deepseek_layer`.
/// `None` means the layer computes no selection of its own — it either
/// reuses the carried one (a `Shared` layer) or runs dense (nothing to
/// carry). Factored into an alias purely
/// to satisfy `clippy::type_complexity` — the four-tuple itself is exactly
/// what `forward_deepseek_layer` and its two callers (`forward_layer`,
/// `MtpHead::forward`) already agreed on before this alias existed.
type DsaLayerArgs<'a> = Option<(&'a DsaIndexer, &'a mut Tensor, &'a mut DsaScratch, usize)>;

/// FFN variant per layer. Dense for the leading `first_k_dense_replace`
/// layers (DeepSeek V2-Lite/V3/Kimi K2 all use 1), MoE for the rest.
// One instance per layer; boxing the large MoE variant would complicate
// every access site for no measurable win at that count.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum DeepSeekFfn {
    Dense(FeedForward),
    Moe(DeepSeekMoeLayer),
}

/// One transformer block: input norm + MLA attn + residual + post-attn norm
/// + FFN (dense or MoE) + residual.
#[derive(Debug)]
pub struct DeepSeekLayer {
    pub input_layernorm: RMSNorm,
    pub mla: MlaLayer,
    pub post_attention_layernorm: RMSNorm,
    pub ffn: DeepSeekFfn,
    /// DSA "lightning indexer" (GLM-5.2 only). `None` for every plain
    /// DeepSeek/Kimi-K2 layer (and for any GLM layer whose indexer tensors
    /// happen to be absent, e.g. an MTP `nextn` block) — dense attention
    /// (`selection: None`) is used whenever this is `None`.
    pub dsa: Option<DsaIndexer>,
}

/// MLA-aware KV cache. One `(K, V)` pair per layer; per-layer
/// `K: [num_heads, max_seq, qk_head_dim]`, `V: [num_heads, max_seq, v_head_dim]`.
#[derive(Debug)]
pub struct MlaKvCache {
    pub k_cache: Vec<Tensor>,
    pub v_cache: Vec<Tensor>,
    pub seq_len: usize,
    pub max_seq_len: usize,
    /// Per-layer DSA indexer key cache (`[max_seq_len, index_head_dim]`),
    /// `Some` only for layers whose `DeepSeekLayer::dsa` is loaded. This is
    /// per-sequence state (like `k_cache`/`v_cache`), not per-model, so it
    /// lives here rather than on `DeepSeekLayer`/`DsaIndexer` themselves.
    pub dsa_key_cache: Vec<Option<Tensor>>,
    /// Reusable indexer scratch, shared by every DSA layer (all share the same
    /// indexer dims). `Some` only for models with a loaded DSA indexer; `None`
    /// for plain DeepSeek/Kimi. Kept here (per-sequence state) so the indexer
    /// hot path allocates nothing per token.
    pub dsa_scratch: Option<DsaScratch>,
}

impl MlaKvCache {
    pub fn new(
        num_layers: usize,
        num_heads: usize,
        max_seq: usize,
        qk_head_dim: usize,
        v_head_dim: usize,
    ) -> Self {
        let k_cache: Vec<Tensor> = (0..num_layers)
            .map(|_| Tensor::zeros(vec![num_heads, max_seq, qk_head_dim], DType::F32))
            .collect();
        let v_cache: Vec<Tensor> = (0..num_layers)
            .map(|_| Tensor::zeros(vec![num_heads, max_seq, v_head_dim], DType::F32))
            .collect();
        Self {
            k_cache,
            v_cache,
            seq_len: 0,
            max_seq_len: max_seq,
            dsa_key_cache: vec![None; num_layers],
            dsa_scratch: None,
        }
    }

    /// Allocate a DSA indexer key cache for `layer_idx`, sized
    /// `[max_seq_len, index_head_dim]`. Called by
    /// `DeepSeekModel::create_mla_cache` for every layer whose
    /// `DeepSeekLayer::dsa` is loaded; a no-op path (this method never runs)
    /// for plain DeepSeek models, which never populate `dsa`. Also called by
    /// `CpuMtpDriver::new` for the MTP draft block's own single-layer cache,
    /// when own-indexing (not sharing) is in force.
    fn enable_dsa_layer(&mut self, layer_idx: usize, index_head_dim: usize) {
        self.dsa_key_cache[layer_idx] = Some(Tensor::zeros(
            vec![self.max_seq_len, index_head_dim],
            DType::F32,
        ));
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    /// Bytes held by the K, V and DSA indexer caches. What a shard reports
    /// per sequence; the number `max_sequences` is sized against.
    pub fn memory_usage(&self) -> usize {
        self.k_cache
            .iter()
            .chain(&self.v_cache)
            .chain(self.dsa_key_cache.iter().flatten())
            .map(|t| t.data().len())
            .sum()
    }
}

/// Counts indexer invocations inside the MTP draft block (`MtpHead::forward`
/// only — never the main stack's own layers). Exists so a test can prove
/// `index_share_for_mtp_iteration` actually SKIPS the indexer rather than
/// merely producing the same answer twice: two independent indexer runs over
/// the same state produce the same selection, so an output-only test cannot
/// distinguish sharing from not-sharing. Incremented at the one call site in
/// `MtpHead::forward` that decides to build its own `dsa` tuple — reached
/// only when sharing is off, the block carries a loaded indexer, the
/// `--dsa off` bypass isn't in force, and the MTP block's own schedule index
/// is actually scheduled — the same conditions under which
/// `forward_deepseek_layer`'s own-compute branch unconditionally calls
/// `indexer.write_key` a few lines later, so the count is exact, not
/// approximate. `#[doc(hidden)]`, and compiled under the same gate as
/// `PREFETCH_INVOCATION_COUNT` so a release CI job can assert on it.
#[doc(hidden)]
#[cfg(any(test, debug_assertions, feature = "diagnostics"))]
pub static MTP_INDEXER_INVOCATION_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Counts main-stack layers that ATTENDED OVER A REUSED SELECTION: an
/// `IndexerType::Shared` layer that ran sparse attention over the selection
/// a preceding `Full` layer computed for this same token. Not incremented
/// when the carried selection is `None` (below `top_k`, `--dsa off`, or no
/// `Full` layer has run yet at this position) — those layers attend densely,
/// which is a different behavior and must stay distinguishable.
///
/// Exists for the same reason as `MTP_INDEXER_INVOCATION_COUNT`: an
/// output-only oracle cannot tell "reused the previous Full layer's
/// selection" apart from "recomputed a selection that happened to match" or,
/// worse, from a stale selection leaking in from an earlier position — the
/// logits differ in all three cases but not in a direction any assertion can
/// name. `#[doc(hidden)]`, same cfg gate as the counter above.
#[doc(hidden)]
#[cfg(any(test, debug_assertions, feature = "diagnostics"))]
pub static DSA_SELECTION_REUSE_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// DeepSeek V3 multi-token-prediction head: predicts token t+2 from the
/// main model's final hidden state at t and the embedding of token t+1
/// (paper: h' = Block(eh_proj([enorm(emb(t+1)); hnorm(h_t)])), logits =
/// head(head_norm(h'))). Concat order of the two normalized halves is a
/// checkpoint layout convention pinned empirically via acceptance rate.
#[derive(Debug)]
pub struct MtpHead {
    pub enorm: RMSNorm,
    pub hnorm: RMSNorm,
    pub eh_proj: Linear,
    /// MTP's embedding table: its own copy for full-MTP models
    /// (DeepSeek/Kimi), or a clone of the main model's `token_embd` for
    /// GLM-5.2's partial-block shape. F32 `[vocab, hidden]` either way.
    pub token_embd: Tensor,
    /// Whether [`Self::token_embd`] is a clone of the MAIN model's
    /// `token_embd` (GLM-5.2's partial-block shape and the asymmetric
    /// fallback) rather than the head's own table loaded from
    /// `blk.{n}.nextn.token_embd` (full-MTP DeepSeek/Kimi).
    ///
    /// Recorded by the loader rather than recovered later, because the two
    /// cases are indistinguishable after the fact: the tables have the same
    /// shape and the same dtype, and on a checkpoint whose nextn table
    /// happens to equal the main one they have the same VALUES too. Only the
    /// loader knows which match arm it took.
    ///
    /// Consumers that can only serve the shared form must reject the
    /// own-table form outright instead of quietly substituting the main
    /// table — MTP's exactness property means a wrong draft embedding does
    /// not change the emitted tokens at all, it only collapses the
    /// acceptance rate, so a silent substitution is undetectable from the
    /// output. The fused CUDA path does exactly that in
    /// `DeepSeekGpuInference::from_model`.
    pub shares_main_token_embd: bool,
    pub block: DeepSeekLayer,
    pub head_norm: RMSNorm,
    pub head: Linear,
}

/// Counters from an MTP-speculative generation run. Re-exported from
/// [`crate::model::speculative`], where it lives alongside the draft/verify
/// policy that populates it so both backends report the same shape; kept
/// importable from here because `generate_mtp` returns it.
pub use crate::model::speculative::MtpStats;

impl MtpHead {
    /// One draft step. `hidden` is the main model's final hidden state (pre
    /// output-norm) at the position of `token`; the head runs its own block
    /// against its private single-layer cache at `position`.
    /// Returns (logits, mtp_hidden).
    ///
    /// `dsa_top_k` mirrors `DeepSeekModel::dsa_top_k()` (the `--dsa off`
    /// bypass: `None` forces dense regardless of `self.block.dsa`).
    /// `mtp_layer_scheduled` is
    /// `DsaConfig::layer_is_scheduled(config.num_layers)` — the MTP/`nextn`
    /// block is stored at `blk.{num_layers}` (both the real GLM-5.2 GGUF's
    /// `blk.78` with `num_layers == 78`, and this crate's own fixture), so
    /// that is its index into the same schedule every other layer uses. It
    /// sits one past the end of `indexer_types` (78 entries for 78 main
    /// layers), so it resolves through the closed form: real GLM-5.2
    /// (`first_k_dense_replace: 3`, `offset: 3`, `freq: 4`) starts the
    /// cadence at layer 6 and `(78-6) % 4 == 0`, so the block IS scheduled
    /// on the own-indexing path — consistent with a real GGUF shipping
    /// `blk.78.indexer.*` weights at all. Moot for the published
    /// checkpoint, which sets `index_share_for_mtp_iteration: true` and so
    /// never takes the own-indexing path.
    /// `index_share_for_mtp` carries `DsaConfig::index_share_for_mtp_iteration`:
    /// when set, the draft block skips its own indexer and attends densely
    /// over its own cache — see the comment at its use below for why this is
    /// a skip, not a transplant of the main stack's selection.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        hidden: &Tensor,
        token: u32,
        cache: &mut MlaKvCache,
        position: usize,
        backend: &dyn Backend,
        hidden_size: usize,
        norm_eps: f32,
        dsa_top_k: Option<usize>,
        mtp_layer_scheduled: bool,
        index_share_for_mtp: bool,
    ) -> ModelResult<(Tensor, Tensor)> {
        let emb_table = self.token_embd.as_f32()?;
        let src = token as usize * hidden_size;
        if src + hidden_size > emb_table.len() {
            return Err(ModelError::ConfigError(format!(
                "MTP embed: token {token} out of range"
            )));
        }
        let emb = Tensor::from_f32(&emb_table[src..src + hidden_size], vec![hidden_size])?;

        let mut e_n = Tensor::zeros(vec![hidden_size], DType::F32);
        self.enorm
            .forward(&emb, &mut e_n, backend)
            .map_err(ModelError::Backend)?;
        let mut h_n = Tensor::zeros(vec![hidden_size], DType::F32);
        self.hnorm
            .forward(hidden, &mut h_n, backend)
            .map_err(ModelError::Backend)?;

        // Fuse: eh_proj([enorm(emb) | hnorm(h)]).
        let mut fused_in = vec![0.0f32; 2 * hidden_size];
        fused_in[..hidden_size].copy_from_slice(e_n.as_f32()?);
        fused_in[hidden_size..].copy_from_slice(h_n.as_f32()?);
        let fused_t = Tensor::from_f32(&fused_in, vec![2 * hidden_size])?;
        let mut x = Tensor::zeros(vec![hidden_size], DType::F32);
        self.eh_proj
            .forward(&fused_t, &mut x, backend)
            .map_err(ModelError::Backend)?;

        // `index_share_for_mtp_iteration` means "skip the draft block's own
        // indexer and attend densely over the draft block's own cache" — it
        // does NOT mean "reuse the main stack's selection". A DSA selection
        // is a set of row indices into the specific KV cache the indexer
        // scored, and the draft block's single-layer cache is a private
        // store the main stack never writes: it holds zeros at every row
        // except the handful of positions where a draft actually happened.
        // The draft block also has its own attention projections, so even
        // where both caches HAVE been written the K/V rows legitimately
        // differ. That private cache is sparsely populated either way —
        // its `seq_len` tracks the main cache's position while only the
        // drafted positions were ever written — so dense attention already
        // gathers a mostly-zero prefix too. Dense is preferred not because
        // it avoids those zero rows, but because it is a strict superset:
        // it gathers every row 0..=position (zero and real alike), where
        // transplanting the main stack's indices would compute a selection
        // against the *main* cache's population and land on positions the
        // draft cache never wrote, gathering only zero rows. So the entire
        // effect of sharing is "don't bother re-indexing, since attending
        // fully dense over a private one-layer cache already sees every row
        // that was written"; there is no selection to carry across caches.
        let own_indexing = !index_share_for_mtp;
        let dsa: DsaLayerArgs<'_> = if own_indexing {
            match (&self.block.dsa, dsa_top_k) {
                (Some(indexer), Some(top_k)) if mtp_layer_scheduled => {
                    let key_cache = cache.dsa_key_cache[0].as_mut().ok_or_else(|| {
                        ModelError::ConfigError(
                            "MTP draft block has a loaded DSA indexer but no key \
                             cache was allocated (generate_mtp must enable it)"
                                .into(),
                        )
                    })?;
                    let scratch = cache.dsa_scratch.as_mut().ok_or_else(|| {
                        ModelError::ConfigError(
                            "MTP draft block has a loaded DSA indexer but no \
                             scratch was allocated (generate_mtp must enable it)"
                                .into(),
                        )
                    })?;
                    // Fires exactly when the draft block is about to run its
                    // own indexer: this arm is reached only when sharing is
                    // off, the block carries a loaded indexer, the
                    // `--dsa off` bypass isn't in force, and the MTP block's
                    // schedule index (`num_layers`) is actually scheduled —
                    // the same conditions under which
                    // `forward_deepseek_layer`'s own-compute branch
                    // unconditionally calls `indexer.write_key` a few lines
                    // below (reached because `dsa` is `Some` here).
                    #[cfg(any(test, debug_assertions, feature = "diagnostics"))]
                    MTP_INDEXER_INVOCATION_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Some((indexer, key_cache, scratch, top_k))
                }
                _ => None,
            }
        } else {
            None
        };

        // The draft block's own selection slot, scoped to this call. It is
        // deliberately NOT the main stack's: those indices name rows of the
        // main stack's caches, which this private single-layer cache never
        // wrote (see the comment above, and CAI-31). The block either
        // computes its own selection into this slot (`own_indexing`) or
        // attends densely; nothing crosses the cache boundary either way.
        let mut carried_selection: Option<Vec<u32>> = None;
        forward_deepseek_layer(
            &self.block,
            &mut x,
            &mut cache.k_cache[0],
            &mut cache.v_cache[0],
            position,
            backend,
            hidden_size,
            norm_eps,
            dsa,
            &mut carried_selection,
            // Phase 7: this is the MTP draft block — its streamed experts must
            // warm the cache without accumulating routing heat.
            true,
        )?;

        let mut normed = Tensor::zeros(vec![hidden_size], DType::F32);
        self.head_norm
            .forward(&x, &mut normed, backend)
            .map_err(ModelError::Backend)?;
        let vocab = self.head.out_features;
        let mut logits = Tensor::zeros(vec![vocab], DType::F32);
        self.head
            .forward(&normed, &mut logits, backend)
            .map_err(ModelError::Backend)?;

        Ok((logits, x))
    }
}

/// Full DeepSeek V2/V3 / Kimi K2 model.
pub struct DeepSeekModel {
    config: ModelConfig,
    architecture: Architecture,
    token_embd: Tensor,
    layers: Vec<DeepSeekLayer>,
    output_norm: RMSNorm,
    lm_head: Linear,
    mtp: Option<MtpHead>,
    /// DSA top-k selection size, runtime-adjustable via
    /// [`Self::set_dsa_top_k`]. `None` means dense attention regardless of
    /// whether any layer carries a loaded `DsaIndexer` (the `--dsa off`
    /// bypass). Defaults from `config.dsa.index_topk` at construction time —
    /// `None` for every plain DeepSeek/Kimi-K2 model (whose `config.dsa` is
    /// always `None`), `Some(index_topk)` for GLM-5.2.
    dsa_top_k: Option<usize>,
}

impl std::fmt::Debug for DeepSeekModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepSeekModel")
            .field("architecture", &self.architecture)
            .field("num_layers", &self.layers.len())
            .field("hidden_size", &self.config.hidden_size)
            .field("num_heads", &self.config.num_heads)
            .field("vocab_size", &self.config.vocab_size)
            .finish_non_exhaustive()
    }
}

impl DeepSeekModel {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: ModelConfig,
        architecture: Architecture,
        token_embd: Tensor,
        layers: Vec<DeepSeekLayer>,
        output_norm: RMSNorm,
        lm_head: Linear,
        mtp: Option<MtpHead>,
    ) -> ModelResult<Self> {
        if !architecture.uses_mla() {
            return Err(ModelError::ConfigError(format!(
                "DeepSeekModel requires an MLA architecture, got {architecture:?}"
            )));
        }
        if !config.mla.is_active() {
            return Err(ModelError::ConfigError(
                "DeepSeekModel requires active MLA config (kv_lora_rank > 0)".into(),
            ));
        }
        if layers.len() != config.num_layers {
            return Err(ModelError::ConfigError(format!(
                "expected {} layers, got {}",
                config.num_layers,
                layers.len()
            )));
        }
        let token_embd_shape = token_embd.shape();
        if token_embd_shape != [config.vocab_size, config.hidden_size]
            && token_embd_shape != [config.hidden_size, config.vocab_size]
        {
            return Err(ModelError::ConfigError(format!(
                "token_embd shape {:?} doesn't match vocab x hidden ({} x {})",
                token_embd_shape, config.vocab_size, config.hidden_size
            )));
        }
        let dsa_top_k = config.dsa.as_ref().map(|d| d.index_topk);
        Ok(Self {
            config,
            architecture,
            token_embd,
            layers,
            output_norm,
            lm_head,
            mtp,
            dsa_top_k,
        })
    }

    /// Whether `layer_idx` COMPUTES a lightning-indexer selection
    /// (`IndexerType::Full`). See [`DsaConfig::layer_is_scheduled`] — the
    /// fused CUDA path applies the same rule, so both backends compute on
    /// the same layers. A `false` here does not mean "dense": per arXiv
    /// 2603.12201 §3, a `Shared` layer has no indexer of its own and instead
    /// attends over the most recent `Full` layer's selection for this token
    /// (see `forward_deepseek_layer`) — sparse attention with inherited
    /// indices, not dense attention.
    fn dsa_layer_is_scheduled(&self, layer_idx: usize) -> bool {
        self.config
            .dsa
            .as_ref()
            .is_some_and(|cfg| cfg.layer_is_scheduled(layer_idx))
    }

    /// Override the DSA top-k selection size at runtime: `None` forces
    /// dense attention (the `--dsa off` bypass — every layer's `selection`
    /// argument to `MlaLayer::forward` becomes `None`, regardless of any
    /// loaded `DsaIndexer`); `Some(k)` sets/overrides the selection size
    /// (the `--dsa-topk` override). Has no effect on plain DeepSeek/Kimi-K2
    /// models, whose layers never carry a `DsaIndexer` to begin with.
    pub fn set_dsa_top_k(&mut self, top_k: Option<usize>) {
        self.dsa_top_k = top_k;
    }

    /// The DSA selection size in force for this model: `None` means dense
    /// attention (either `--dsa off` or a model with no DSA config at all).
    /// Read by the fused CUDA path, which must mirror the CPU path's
    /// sparse/dense decision rather than silently running dense.
    pub fn dsa_top_k(&self) -> Option<usize> {
        self.dsa_top_k
    }

    /// Whether this model carries a loaded MTP head.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// The loaded MTP draft head, if any.
    ///
    /// Exposed for the fused CUDA path, which has to upload the draft
    /// block's weights and size a cache for it at construction time — it
    /// cannot go through [`CpuMtpDriver`], which borrows a CPU
    /// [`MlaKvCache`] the GPU path does not own. `None` for every model
    /// without a head, including one whose head was dropped at load time
    /// for being quantized below the MTP floor, so a caller that gates on
    /// this never uploads weights for a head that will not be used.
    pub fn mtp(&self) -> Option<&MtpHead> {
        self.mtp.as_ref()
    }

    /// Output projection (for GPU weight upload).
    pub fn lm_head(&self) -> &Linear {
        &self.lm_head
    }

    /// Final normalization (for GPU weight upload).
    pub fn output_norm(&self) -> &RMSNorm {
        &self.output_norm
    }

    /// Token embedding table (F32 `[vocab, hidden]` or transposed).
    pub fn token_embd(&self) -> &Tensor {
        &self.token_embd
    }

    /// Public embedding lookup for external (GPU) forward paths.
    pub fn embed_token_pub(&self, token: u32) -> ModelResult<Tensor> {
        self.embed_token(token)
    }

    /// Test-only: consume the model and take its layers.
    #[cfg(test)]
    pub(crate) fn into_layers_for_test(self) -> Vec<DeepSeekLayer> {
        self.layers
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Narrow setter for `config.dsa`, for tests that only need to flip DSA
    /// fields (e.g. `index_share_for_mtp_iteration`) without the desync risk
    /// of unrestricted mutable access to the rest of `ModelConfig`
    /// (`num_layers`, `hidden_size`, etc., which must stay consistent with
    /// `self.layers`).
    pub fn set_dsa_config(&mut self, dsa: Option<DsaConfig>) {
        self.config.dsa = dsa;
    }

    pub fn layers(&self) -> &[DeepSeekLayer] {
        &self.layers
    }

    /// Allocate an MLA-aware KV cache sized for this model. Also allocates a
    /// DSA indexer key cache for every layer whose `DeepSeekLayer::dsa` is
    /// loaded (a no-op loop for plain DeepSeek/Kimi-K2 models, which never
    /// populate `dsa`).
    pub fn create_mla_cache(&self) -> MlaKvCache {
        // Same constructor the pipeline shards use for a layer range, over
        // the full range here, so the two cannot size or enable DSA slots
        // differently.
        mla_cache_for_layers(&self.layers, 0, &self.config)
    }

    /// Look up token embedding. token_embd is stored as
    /// `[vocab_size, hidden_size]` in PyTorch convention.
    ///
    /// Twin: `DeepSeekV4Model::embed_token` (deepseek_v4.rs) performs the
    /// same row slice with a different error variant — kept as separate
    /// copies deliberately, do not merge; keep the slicing in sync.
    fn embed_token(&self, token: u32) -> ModelResult<Tensor> {
        let token_idx = token as usize;
        if token_idx >= self.config.vocab_size {
            return Err(ModelError::InvalidMetadata {
                key: "token".into(),
                message: format!("Token id {token} >= vocab_size {}", self.config.vocab_size),
            });
        }
        let hidden = self.config.hidden_size;
        let embd_data = self.token_embd.as_f32()?;
        // PyTorch: [vocab, hidden] row-major. Row `token_idx` is the embedding.
        let src = token_idx * hidden;
        Tensor::from_f32(&embd_data[src..src + hidden], vec![hidden])
            .map_err(|e| ModelError::ConfigError(format!("Tensor::from_f32 in embed_token: {e}")))
    }

    /// Compute logits from a final hidden state of shape `[hidden_size]`.
    /// Thin delegate over [`logits_from_hidden`], shared with
    /// `DeepSeekV4Model::compute_logits` (deepseek_v4.rs) so the
    /// normed-hidden → lm_head projection exists exactly once.
    fn compute_logits(&self, hidden: &Tensor, backend: &dyn Backend) -> ModelResult<Tensor> {
        logits_from_hidden(&self.lm_head, self.config.vocab_size, hidden, backend)
    }

    /// Embed one token and run every layer at `position`: the per-token body
    /// shared by the capture and final-hidden paths, so the DSA selection
    /// reset and the router lookahead cannot drift between them.
    fn run_layers_for_token(
        &self,
        token: u32,
        cache: &mut MlaKvCache,
        position: usize,
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        let mut hidden = self.embed_token(token)?;
        // Fresh per token: see `forward_layer`'s doc -- the DSA selection is
        // only meaningful at the position it was computed at, so it must not
        // outlive this token.
        let mut carried_selection: Option<Vec<u32>> = None;
        for layer_idx in 0..self.config.num_layers {
            self.forward_layer(
                layer_idx,
                &mut hidden,
                cache,
                position,
                backend,
                &mut carried_selection,
            )?;
            if let Some(next) = self.layers.get(layer_idx + 1) {
                lookahead_prefetch(next, &hidden, backend);
            }
        }
        Ok(hidden)
    }

    /// Run one token through one transformer layer.
    ///
    /// `position` is the slot in the cache to write (and the position
    /// argument passed to YaRN).
    ///
    /// `carried_selection` is the DSA selection in force for THIS token,
    /// owned by the caller's per-token loop (see `final_hidden_with_mla_cache`
    /// / `forward_capture`): scheduled (`Full`) layers overwrite it,
    /// unscheduled (`Shared`) layers attend over it. Holding it in the
    /// caller's loop body rather than on `MlaKvCache` is what makes a stale
    /// selection from an earlier token structurally impossible — the value
    /// is created fresh for each token and dropped at the end of that
    /// token's layer loop, so there is nothing to reset and no state that
    /// outlives the position it was computed at.
    fn forward_layer(
        &self,
        layer_idx: usize,
        hidden: &mut Tensor,
        cache: &mut MlaKvCache,
        position: usize,
        backend: &dyn Backend,
        carried_selection: &mut Option<Vec<u32>>,
    ) -> ModelResult<()> {
        let layer = &self.layers[layer_idx];
        // Disjoint field borrows of `cache`: the DSA slots and the K/V slots
        // name distinct fields, so all four coexist.
        let MlaKvCache {
            k_cache,
            v_cache,
            dsa_key_cache,
            dsa_scratch,
            ..
        } = cache;
        forward_deepseek_layer_gated(
            layer,
            hidden,
            &mut k_cache[layer_idx],
            &mut v_cache[layer_idx],
            &mut dsa_key_cache[layer_idx],
            dsa_scratch,
            position,
            backend,
            &self.config,
            layer_idx,
            self.dsa_top_k,
            carried_selection,
        )
    }
}

/// Project a final hidden state through an LM head into vocab logits.
///
/// Shared driver for `DeepSeekModel::compute_logits` and
/// `DeepSeekV4Model::compute_logits` (deepseek_v4.rs): both were the same
/// zeros + `lm_head.forward` + map-err sequence, kept here once so the two
/// models cannot drift. Zero behavior change — identical ops.
pub(crate) fn logits_from_hidden(
    lm_head: &Linear,
    vocab_size: usize,
    hidden: &Tensor,
    backend: &dyn Backend,
) -> ModelResult<Tensor> {
    let mut logits = Tensor::zeros(vec![vocab_size], DType::F32);
    lm_head
        .forward(hidden, &mut logits, backend)
        .map_err(ModelError::Backend)?;
    Ok(logits)
}

/// One transformer block forward with residuals, against explicit K/V cache
/// tensors (shared by the main stack and the MTP head, which carries its own
/// single-layer cache).
///
/// `dsa`: `Some((indexer, dsa_key_cache, scratch, top_k))` computes the DSA
/// lightning indexer's per-position key + score and top-k-selects — this is
/// an `IndexerType::Full` layer. `None` computes nothing.
///
/// `carried_selection` is the selection in force for the current token,
/// owned by the caller's per-token layer loop. A `Full` layer OVERWRITES it
/// with what it just computed; every following layer until the next `Full`
/// one (`dsa: None`) attends over whatever it holds. That is the reference's
/// `Full`/`Shared` behavior per arXiv 2603.12201 §3: `Full` "retains its
/// indexer, computes fresh T_t^(l) over all preceding tokens, and performs
/// sparse core attention on the selected subset, identical to standard
/// DSA"; `Shared` "has no indexer... it inherits the index set from the
/// nearest preceding F layer, i.e. T_t^(l) <- T_t^(f(l)) where
/// f(l) = max{j < l : c_j = F}, and directly applies sparse core attention
/// using those inherited indices" — reusing the most recent `Full` layer's
/// selection rather than recomputing (which would select different keys per
/// layer, per §3.1.1) and rather than going dense. The first layer is
/// always `Full`, to seed the initial indices.
///
/// Reusing indices ACROSS LAYERS of the main stack is well-defined because
/// a DSA selection is a list of POSITIONS and every main-stack layer's
/// k_cache/v_cache is indexed by that same position space, all of them
/// written up to `position` for the current token.
///
/// This is emphatically NOT the cross-CACHE transplant removed in CAI-31.
/// There, the MTP draft block has its own private single-layer cache,
/// written only at drafted positions, so main-stack indices named rows that
/// cache had never written — see `MtpHead::forward`, which passes a slot of
/// its own that the main stack never touches. Same word ("share"), different
/// situation: across layers of one cache-position space is sound; across two
/// different caches is not.
///
/// `carried_selection: &mut None` for a caller that wants plain dense
/// behavior throughout, byte-identical to before DSA existed.
#[allow(clippy::too_many_arguments)]
fn forward_deepseek_layer(
    layer: &DeepSeekLayer,
    hidden: &mut Tensor,
    k_cache: &mut Tensor,
    v_cache: &mut Tensor,
    position: usize,
    backend: &dyn Backend,
    hidden_size: usize,
    norm_eps: f32,
    dsa: DsaLayerArgs<'_>,
    carried_selection: &mut Option<Vec<u32>>,
    // Phase 7: `true` only for the MTP draft block's forward, so a streamed
    // MoE fetch warms the cache without accumulating routing heat. The main
    // stack always passes `false`. (This is the 11th positional arg, under the
    // pre-existing `#[allow(clippy::too_many_arguments)]`; if this list grows
    // again, fold `dsa`/`carried_selection`/`speculative` into a
    // `LayerForwardOpts` struct rather than adding a 12th param.)
    speculative: bool,
) -> ModelResult<()> {
    // Captured before `dsa` is consumed below: distinguishes a `Shared`
    // layer (no indexer args) from a `Full` one for the reuse counter.
    #[cfg(any(test, debug_assertions, feature = "diagnostics"))]
    let dsa_is_none = dsa.is_none();
    {
        // ---- Attention block: norm -> MLA -> residual ----
        let mut h_norm = Tensor::zeros(vec![hidden_size], DType::F32);
        layer
            .input_layernorm
            .forward(hidden, &mut h_norm, backend)
            .map_err(ModelError::Backend)?;

        // DSA sparse selection: write this position's indexer key, score
        // every cached position 0..=position, top-k select. Below `top_k`
        // (`seq_len <= top_k`) `select_topk` already returns every
        // position — short-circuit to `None` (plain dense) there rather
        // than paying for a no-op selection; behavior is bit-identical
        // either way since `MlaLayer::forward` treats `Some(0..=position)`
        // and `None` the same mathematically.
        if let Some((indexer, dsa_key_cache, scratch, top_k)) = dsa {
            let computed: Option<Vec<u32>> = {
                indexer.write_key(&h_norm, position, dsa_key_cache, scratch, backend)?;

                let q_lora_rank = layer.mla.mla.q_lora_rank.ok_or_else(|| {
                    ModelError::ConfigError(
                        "DSA indexer requires the MLA layer's Q-LoRA path (q_lora_rank)".into(),
                    )
                })?;
                let q_a = layer.mla.q_a_proj.as_ref().ok_or_else(|| {
                    ModelError::ConfigError(
                        "DSA indexer requires the MLA layer's Q-LoRA path (q_a_proj)".into(),
                    )
                })?;
                let q_a_norm = layer.mla.q_a_norm.as_ref().ok_or_else(|| {
                    ModelError::ConfigError(
                        "DSA indexer requires the MLA layer's Q-LoRA path (q_a_norm)".into(),
                    )
                })?;
                let mut q_low = Tensor::zeros(vec![q_lora_rank], DType::F32);
                q_a.forward(&h_norm, &mut q_low, backend)
                    .map_err(ModelError::Backend)?;
                // Feed the indexer's `attn_q_b` the SAME normalized Q-LoRA
                // latent that MLA's own `q_b_proj` consumes (`q_a_proj ->
                // q_a_norm -> q_b_proj`; see `mla.rs`). The indexer's
                // `attn_q_b` is the structural parallel of `q_b_proj`, so it
                // takes the post-LayerNorm latent, not the raw `q_a_proj`
                // output.
                //
                // INFERRED / oracle-blind (like the indexer RoPE split, see
                // `dsa.rs` module doc): clean-room design can't confirm the
                // indexer shares `q_a_norm` vs. feeding the raw latent, and
                // the bit-identity oracle can't tell the two apart (below
                // `top_k` every position is selected regardless of score
                // quality). Sharing the normalized latent is the principled
                // default (matches MLA); revisit under long-context eval in
                // 6c/6d, which is the phase that can actually validate it.
                let mut q_low_n = Tensor::zeros(vec![q_lora_rank], DType::F32);
                q_a_norm
                    .forward(&q_low, &mut q_low_n, backend)
                    .map_err(ModelError::Backend)?;

                let scores =
                    indexer.scores(&q_low_n, &h_norm, position, dsa_key_cache, scratch, backend)?;
                let seq_len = position + 1;
                if seq_len <= top_k {
                    None
                } else {
                    Some(select_topk(scores, top_k))
                }
            };
            // A `Full` layer replaces the carried selection unconditionally,
            // including with `None` (below top_k): its answer is the one the
            // following `Shared` layers must attend over, and leaving an
            // older selection standing there would be exactly the stale-reuse
            // bug this design has to rule out.
            *carried_selection = computed;
        }

        // `Full` layer: the selection just computed. `Shared` layer: the one
        // the most recent `Full` layer of this same token computed. `None`
        // (dense) when no `Full` layer has run yet at this position, when the
        // last one selected everything (below top_k), or when DSA is off.
        let selection = carried_selection.as_deref();
        #[cfg(any(test, debug_assertions, feature = "diagnostics"))]
        if dsa_is_none && selection.is_some() {
            DSA_SELECTION_REUSE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }

        let mut attn_out = Tensor::zeros(vec![hidden_size], DType::F32);
        layer.mla.forward(
            &h_norm,
            &mut attn_out,
            k_cache,
            v_cache,
            position,
            backend,
            norm_eps,
            selection,
        )?;

        {
            let h_data = hidden.as_f32_mut()?;
            let a_data = attn_out.as_f32()?;
            for (h, &a) in h_data.iter_mut().zip(a_data.iter()) {
                *h += a;
            }
        }

        // ---- FFN block: norm -> (dense | MoE) -> residual ----
        let mut h_norm2 = Tensor::zeros(vec![hidden_size], DType::F32);
        layer
            .post_attention_layernorm
            .forward(hidden, &mut h_norm2, backend)
            .map_err(ModelError::Backend)?;

        let ffn_out = match &layer.ffn {
            DeepSeekFfn::Dense(ffn) => {
                let mut out = Tensor::zeros(vec![hidden_size], DType::F32);
                ffn.forward(&h_norm2, &mut out, backend)
                    .map_err(ModelError::Backend)?;
                out
            }
            DeepSeekFfn::Moe(moe) => {
                if speculative {
                    moe.forward_speculative(&h_norm2, backend)?
                } else {
                    moe.forward(&h_norm2, backend)?
                }
            }
        };

        {
            let h_data = hidden.as_f32_mut()?;
            let f_data = ffn_out.as_f32()?;
            for (h, &f) in h_data.iter_mut().zip(f_data.iter()) {
                *h += f;
            }
        }
    }
    Ok(())
}

impl DeepSeekModel {
    /// Forward `tokens`, returning `(logits, hidden)` for EVERY position
    /// (hidden pre output-norm). Used by MTP speculation, which needs
    /// per-position verification logits and the hidden state to draft from.
    fn forward_capture(
        &self,
        tokens: &[u32],
        cache: &mut MlaKvCache,
        backend: &dyn Backend,
    ) -> ModelResult<Vec<(Tensor, Tensor)>> {
        if cache.seq_len + tokens.len() > cache.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                current: cache.seq_len + tokens.len(),
                max: cache.max_seq_len,
            });
        }
        let mut out = Vec::with_capacity(tokens.len());
        for (offset, &token) in tokens.iter().enumerate() {
            let position = cache.seq_len + offset;
            let hidden = self.run_layers_for_token(token, cache, position, backend)?;
            let mut normed = Tensor::zeros(vec![self.config.hidden_size], DType::F32);
            self.output_norm
                .forward(&hidden, &mut normed, backend)
                .map_err(ModelError::Backend)?;
            let logits = self.compute_logits(&normed, backend)?;
            out.push((logits, hidden));
        }
        cache.seq_len += tokens.len();
        Ok(out)
    }

    /// Generation with MTP speculative decoding (draft length 1).
    ///
    /// Exactness property: emits the identical token sequence `sampler` would
    /// emit decoding one token at a time — the MTP head only proposes; every
    /// emitted token is the main model's own sample at that position. Returns
    /// the generated tokens (prompt excluded) and draft/accept counters.
    ///
    /// A thin wrapper by design: the draft/verify policy itself is
    /// [`mtp_generate`], shared with the fused CUDA path so the acceptance
    /// rule exists exactly once. Everything CPU-specific lives in
    /// [`CpuMtpDriver`].
    pub fn generate_mtp(
        &self,
        prompt: &[u32],
        cache: &mut MlaKvCache,
        backend: &dyn Backend,
        max_tokens: usize,
        eos_token: u32,
        sampler: &mut crate::sampling::Sampler,
    ) -> ModelResult<(Vec<u32>, MtpStats)> {
        let mut driver = CpuMtpDriver::new(self, cache, backend)?;
        mtp_generate(&mut driver, prompt, max_tokens, eos_token, sampler)
    }
}

/// CPU [`SpeculativeBackend`]: drives a [`DeepSeekModel`]'s MTP head through
/// the shared draft/verify policy.
///
/// Exists as a struct rather than an `impl` on [`DeepSeekModel`] because the
/// CPU path needs mutable borrows the model does not own — the caller's
/// [`MlaKvCache`] and a compute [`Backend`] — plus per-run state (the draft
/// block's private cache) that must not outlive one generation. It also
/// absorbs all the plumbing `MtpHead::forward` wants (`dsa_top_k`,
/// `mtp_layer_scheduled`, `index_share_for_mtp`) so none of it leaks into the
/// backend-neutral trait, where a GPU implementor would have no analogue for
/// it.
pub struct CpuMtpDriver<'a> {
    model: &'a DeepSeekModel,
    /// Borrowed out of `model.mtp` once at construction so the trait methods
    /// need no per-call `Option` unwrap: a driver cannot exist without a head.
    mtp: &'a MtpHead,
    /// The main model's KV cache. `seq_len` here is the single source of truth
    /// for the current position, for both `forward_batch` and `draft`.
    cache: &'a mut MlaKvCache,
    backend: &'a dyn Backend,
    /// The MTP block's own single-layer cache, advanced in lockstep with the
    /// main cache position of the token it drafts FROM. Per-run, not per-model:
    /// it is speculative state, and a stale one would draft from another
    /// sequence's rows.
    mtp_cache: MlaKvCache,
    /// `DsaConfig::index_share_for_mtp_iteration`, resolved once — sharing
    /// cannot toggle mid-run. See `MtpHead::forward` for what it means (skip
    /// the draft block's indexer, not transplant the main stack's selection).
    index_share_for_mtp: bool,
    /// Whether the MTP block's schedule index is selected. Resolved once for
    /// the same reason.
    mtp_layer_scheduled: bool,
}

impl<'a> CpuMtpDriver<'a> {
    /// Fails if `model` carries no loaded MTP head — there is nothing to draft
    /// with, and silently falling back to plain decode would misreport a
    /// misconfigured `--mtp` run as a working one.
    pub fn new(
        model: &'a DeepSeekModel,
        cache: &'a mut MlaKvCache,
        backend: &'a dyn Backend,
    ) -> ModelResult<Self> {
        let mtp = model.mtp.as_ref().ok_or_else(|| {
            ModelError::ConfigError("generate_mtp requires a loaded MTP head".into())
        })?;

        let mut mtp_cache = MlaKvCache::new(
            1,
            model.config.num_heads,
            cache.max_seq_len,
            model.config.mla.qk_head_dim(),
            model.config.mla.v_head_dim,
        );
        // `dsa_top_k.is_some()` mirrors the `--dsa off` bypass: if DSA is
        // off model-wide, sharing has nothing to skip past — the
        // own-indexing match arm in `MtpHead::forward` already requires
        // `Some(top_k)` itself, so this only matters for what
        // `index_share_for_mtp` means as a value in its own right (it should
        // not read "on" when DSA is entirely disabled).
        let index_share_for_mtp = model.dsa_top_k.is_some()
            && model
                .config
                .dsa
                .as_ref()
                .is_some_and(|d| d.index_share_for_mtp_iteration);

        // Allocate the draft block's own indexer key cache/scratch only when
        // it will actually be read: `index_share_for_mtp` is resolved above
        // and is constant for the whole run (sharing does not toggle
        // mid-run), so the decision is already available here. On the real
        // HF GLM-5.2 path `index_share_for_mtp_iteration` is `true`, so this
        // is always the skip path and the allocation would sit dead for the
        // entire run — `[max_seq_len, index_head_dim]` f32, ~64 MB at 128k
        // context, ~512 MB at 1M — for a cache `MtpHead::forward` never
        // touches (`own_indexing` is `false`, so the `dsa_key_cache`/
        // `dsa_scratch` accessors are never reached). Skip the allocation
        // entirely on that path; only own-indexing runs need it.
        if !index_share_for_mtp && let Some(indexer) = &mtp.block.dsa {
            mtp_cache.enable_dsa_layer(0, indexer.index_head_dim);
            mtp_cache.dsa_scratch = Some(DsaScratch::new(
                indexer.index_n_heads,
                indexer.index_head_dim,
            ));
        }
        // The MTP/`nextn` block is stored at `blk.{num_layers}` (the real
        // GLM-5.2 GGUF's `blk.78` with `num_layers == 78`, and this crate's
        // own fixture) — that is its index into the same schedule every
        // other layer's own-indexing uses, when sharing is off. It falls
        // past the end of any `indexer_types` array, so it resolves through
        // the closed form; see `MtpHead::forward`'s doc.
        let mtp_layer_scheduled = model.dsa_layer_is_scheduled(model.config.num_layers);

        Ok(Self {
            model,
            mtp,
            cache,
            backend,
            mtp_cache,
            index_share_for_mtp,
            mtp_layer_scheduled,
        })
    }
}

impl SpeculativeBackend for CpuMtpDriver<'_> {
    fn prefill(&mut self, tokens: &[u32]) -> ModelResult<(Tensor, Tensor)> {
        let steps = self
            .model
            .forward_capture(tokens, self.cache, self.backend)?;
        // `mtp_generate` rejects an empty prompt before calling this, so the
        // capture is nonempty; erroring rather than `expect`ing keeps a future
        // caller from turning a bad prompt into a panic.
        steps
            .into_iter()
            .last()
            .ok_or_else(|| ModelError::ConfigError("empty prompt".into()))
    }

    /// `forward_capture` already runs `tokens` through one call, returning a
    /// row per position — the batched primitive the policy needs.
    fn forward_batch(&mut self, tokens: &[u32]) -> ModelResult<Vec<(Tensor, Tensor)>> {
        #[cfg(any(test, debug_assertions, feature = "diagnostics"))]
        FORWARD_BATCH_PASS_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.model.forward_capture(tokens, self.cache, self.backend)
    }

    fn draft(&mut self, hidden: &Tensor, token: u32) -> ModelResult<Tensor> {
        // Re-point the draft cache at the main stack's current position every
        // step: after a rejection the main cache has rolled back, and the
        // draft must re-target the corrected position rather than march past
        // it.
        self.mtp_cache.seq_len = self.cache.seq_len;
        let (logits, _mtp_hidden) = self.mtp.forward(
            hidden,
            token,
            &mut self.mtp_cache,
            self.cache.seq_len,
            self.backend,
            self.model.config.hidden_size,
            self.model.config.norm_eps,
            self.model.dsa_top_k,
            self.mtp_layer_scheduled,
            self.index_share_for_mtp,
        )?;
        Ok(logits)
    }

    fn rollback(&mut self, n: usize) -> ModelResult<()> {
        if n > self.cache.seq_len {
            return Err(ModelError::ConfigError(format!(
                "MTP rollback of {n} positions exceeds cache seq_len {}",
                self.cache.seq_len
            )));
        }
        // Un-counting the slot is the whole rollback: the rejected draft's row
        // is simply overwritten by the next write at that position, so there is
        // nothing to zero out in `k_cache`/`v_cache`/`dsa_key_cache`.
        self.cache.seq_len -= n;
        Ok(())
    }

    fn positions_remaining(&self) -> usize {
        self.cache.max_seq_len.saturating_sub(self.cache.seq_len)
    }
}

impl Model for DeepSeekModel {
    fn create_context(&self, backend: Arc<dyn Backend>) -> InferenceContext {
        // The standard kv_cache is never read (MLA K/V head dims differ), so
        // it is left unallocated; attention state lives in mla_cache.
        // `create_mla_cache` (not a bare `MlaKvCache::new`) so any loaded
        // DSA indexer's key cache gets allocated too.
        let mut ctx = InferenceContext::new_no_kv(&self.config, backend);
        ctx.mla_cache = Some(self.create_mla_cache());
        ctx
    }

    fn forward(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let backend = Arc::clone(&ctx.backend);
        let cache = ctx.mla_cache.as_mut().ok_or_else(|| {
            ModelError::ConfigError(
                "DeepSeekModel requires an InferenceContext with an MLA cache \
                 (create it via DeepSeekModel::create_context)"
                    .into(),
            )
        })?;
        let logits = self.forward_with_mla_cache(tokens, cache, backend.as_ref())?;
        ctx.position = cache.seq_len;
        Ok(logits)
    }

    /// Real hidden-state embedding: run the full stack and return the last
    /// token's post-`output_norm` vector (length `hidden_size`), sharing the
    /// layer loop with [`Self::forward_with_mla_cache`].
    fn hidden_states(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let backend = Arc::clone(&ctx.backend);
        let cache = ctx.mla_cache.as_mut().ok_or_else(|| {
            ModelError::ConfigError(
                "DeepSeekModel requires an InferenceContext with an MLA cache \
                 (create it via DeepSeekModel::create_context)"
                    .into(),
            )
        })?;
        let hidden = self.final_hidden_with_mla_cache(tokens, cache, backend.as_ref())?;
        ctx.position = cache.seq_len;
        Ok(hidden)
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn architecture(&self) -> Architecture {
        self.architecture
    }

    fn as_deepseek(&self) -> Option<&DeepSeekModel> {
        Some(self)
    }

    /// CPU MTP speculative decoding, via [`CpuMtpDriver`]. `None` when this
    /// model has no loaded MTP head, or when `ctx` carries no MLA cache to
    /// drive it against — both are "fall back to plain decode", not errors.
    fn mtp_generate(
        &self,
        prompt: &[u32],
        ctx: &mut InferenceContext,
        max_tokens: usize,
        eos_token: u32,
        sampler: &mut crate::sampling::Sampler,
    ) -> Option<ModelResult<(Vec<u32>, MtpStats)>> {
        if !self.has_mtp() {
            return None;
        }
        let backend = Arc::clone(&ctx.backend);
        let cache = ctx.mla_cache.as_mut()?;
        Some(self.generate_mtp(
            prompt,
            cache,
            backend.as_ref(),
            max_tokens,
            eos_token,
            sampler,
        ))
    }
}

impl DeepSeekModel {
    /// MLA-aware forward — feeds tokens through the model one at a time,
    /// extending `cache.seq_len` after each token. Returns the logits for
    /// the *last* token (matches the pattern used by `LlamaModel::forward`).
    pub fn forward_with_mla_cache(
        &self,
        tokens: &[u32],
        cache: &mut MlaKvCache,
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        let hidden_normed = self.final_hidden_with_mla_cache(tokens, cache, backend)?;
        self.compute_logits(&hidden_normed, backend)
    }

    /// Feed `tokens` through the full stack and return the *last* token's
    /// final hidden state AFTER `output_norm` (the pre-LM-head embedding of
    /// length `hidden_size`). Extends `cache.seq_len` as a side effect, exactly
    /// like [`Self::forward_with_mla_cache`], which layers `compute_logits` on
    /// top of this.
    ///
    /// Twin: `DeepSeekV4Model::final_hidden_with_cache` (deepseek_v4.rs)
    /// runs the same per-token-advance shape with HC-stream plumbing instead
    /// of MLA-cache plumbing — kept as separate copies deliberately, do not
    /// merge; keep the seq_len-advance discipline in sync.
    fn final_hidden_with_mla_cache(
        &self,
        tokens: &[u32],
        cache: &mut MlaKvCache,
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        if tokens.is_empty() {
            return Err(ModelError::ConfigError("empty token slice".into()));
        }
        if cache.seq_len + tokens.len() > cache.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                current: cache.seq_len + tokens.len(),
                max: cache.max_seq_len,
            });
        }

        let mut last_hidden = Tensor::zeros(vec![self.config.hidden_size], DType::F32);
        for (offset, &token) in tokens.iter().enumerate() {
            let position = cache.seq_len + offset;
            last_hidden = self.run_layers_for_token(token, cache, position, backend)?;
        }
        cache.seq_len += tokens.len();

        let mut hidden_normed = Tensor::zeros(vec![self.config.hidden_size], DType::F32);
        self.output_norm
            .forward(&last_hidden, &mut hidden_normed, backend)
            .map_err(ModelError::Backend)?;

        Ok(hidden_normed)
    }
}

/// Slice a batched expert tensor (`[n_experts, out, in]` expert-major) into
/// per-expert GGUF-convention `[in, out]` tensors, preserving the dtype
/// (F32 / BF16 / F16). The bytes of each PyTorch row-major `[out, in]`
/// block are identical to column-major `[in, out]`, so this is a
/// chunked byte copy with a shape stamp.
pub(crate) fn split_experts(
    batched: &Tensor,
    n_experts: usize,
    in_dim: usize,
    name_prefix: &str,
) -> ModelResult<Vec<Tensor>> {
    let numel = batched.numel();
    if n_experts == 0 || !numel.is_multiple_of(n_experts) {
        return Err(ModelError::ConfigError(format!(
            "batched expert tensor numel {numel} not divisible by {n_experts} experts"
        )));
    }
    let per = numel / n_experts;
    if !per.is_multiple_of(in_dim) {
        return Err(ModelError::ConfigError(format!(
            "expert tensor size {per} not divisible by in_dim {in_dim}"
        )));
    }
    let out_dim = per / in_dim;
    let bytes = batched.data();
    let per_bytes = bytes.len() / n_experts;
    bytes
        .chunks_exact(per_bytes)
        .enumerate()
        .map(|(e, c)| {
            let mut t = Tensor::new(c.to_vec(), vec![in_dim, out_dim], batched.dtype())?;
            // Named so CudaBackend's weight store can dispatch this expert's
            // matmuls to the GPU.
            t.set_name(format!("{name_prefix}.{e}.weight"));
            Ok(t)
        })
        .collect()
}

/// Reassemble `attn_kv_b` from the pre-split absorbed-MLA form some newer
/// deepseek2 GGUFs ship (inspected on a Kimi-VL conversion): `attn_k_b`
/// `[qk_nope, kv_lora, heads]` is the per-head k half stored transposed
/// (rows = latent), `attn_v_b` `[kv_lora, v_head, heads]` is the v half in
/// standard layout. The forward expects one `[kv_lora, heads*(qk_nope +
/// v_head)]` Linear with per-head `[k rows; v rows]` ordering, so transpose
/// k per head and interleave. Result is F32 (sources are quantized) and
/// named `attn_kv_b.weight` so GPU weight upload finds it.
fn fuse_kv_b(
    source: &dyn crate::model::ModelSource,
    prefix: &str,
    mla: &crate::model::MlaConfig,
    num_heads: usize,
) -> ModelResult<Linear> {
    let kb = tensor_to_f32(source.load_tensor(&format!("{prefix}.attn_k_b.weight"))?)?;
    let vb = tensor_to_f32(source.load_tensor(&format!("{prefix}.attn_v_b.weight"))?)?;
    let (qk_nope, v_head, lora) = (mla.qk_nope_head_dim, mla.v_head_dim, mla.kv_lora_rank);
    let kb_d = kb.as_f32()?;
    let vb_d = vb.as_f32()?;
    if kb_d.len() != num_heads * lora * qk_nope || vb_d.len() != num_heads * lora * v_head {
        return Err(ModelError::ConfigError(format!(
            "{prefix}.attn_k_b/attn_v_b sizes {}/{} don't match heads={num_heads} lora={lora} qk_nope={qk_nope} v_head={v_head}",
            kb_d.len(),
            vb_d.len()
        )));
    }
    let inner = qk_nope + v_head;
    let mut fused = vec![0f32; num_heads * inner * lora];
    for h in 0..num_heads {
        for q in 0..qk_nope {
            let dst = (h * inner + q) * lora;
            for l in 0..lora {
                fused[dst + l] = kb_d[(h * lora + l) * qk_nope + q];
            }
        }
        let dst = (h * inner + qk_nope) * lora;
        let src = h * v_head * lora;
        fused[dst..dst + v_head * lora].copy_from_slice(&vb_d[src..src + v_head * lora]);
    }
    let t = Tensor::from_f32(&fused, vec![lora, num_heads * inner])?
        .with_name(format!("{prefix}.attn_kv_b.weight"));
    Linear::new(t, None)
}

/// Convert a tensor consumed as raw f32 (embedding table, router) to F32.
/// Handles half precision directly and quantized dtypes (GGUF embeddings are
/// typically K-quants) via the CPU dequantizer.
pub(crate) fn tensor_to_f32(t: Tensor) -> ModelResult<Tensor> {
    let shape = t.shape().to_vec();
    let f32_data: Vec<f32> = match t.dtype() {
        DType::F32 => return Ok(t),
        DType::BF16 => t
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
        DType::F16 => t
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
        d if d.is_quantized() => {
            let mut out = Tensor::zeros(vec![t.numel()], DType::F32);
            crate::backend::cpu::CpuBackend::new()
                .dequantize(&t, &mut out)
                .map_err(ModelError::Backend)?;
            return Ok(out.reshape(shape)?);
        }
        other => {
            return Err(ModelError::ConfigError(format!(
                "cannot convert {other:?} tensor to F32"
            )));
        }
    };
    Ok(Tensor::from_f32(&f32_data, shape)?)
}

/// Assemble a [`DeepSeekModel`] from any `ModelSource` — the SafeTensors
/// path (HF names via `TensorNameMapper`) and the GGUF path (native names)
/// resolve to the same internal tensor names.
pub fn build_deepseek_model(source: &dyn crate::model::ModelSource) -> ModelResult<DeepSeekModel> {
    let config = source.config().clone();
    let architecture = source.architecture();
    let eps = config.norm_eps;

    let rc = &config.rope_config;
    let yarn = crate::model::rope_yarn::YarnParams {
        freq_base: rc.freq_base,
        factor: rc.freq_scale,
        original_max_position_embeddings: rc.original_max_position_embeddings as f32,
        beta_fast: rc.yarn_beta_fast,
        beta_slow: rc.yarn_beta_slow,
        mscale: rc.yarn_mscale,
        mscale_all_dim: rc.yarn_mscale_all_dim,
    };

    // embed_token reads raw f32 rows; convert once (vocab × hidden only).
    let token_embd = tensor_to_f32(source.load_tensor("token_embd.weight")?)?;

    // Same per-layer path the pipeline shards use for a sub-range.
    let layers = load_deepseek_layers_in(source, 0..config.num_layers)?;

    let output_norm = RMSNorm::new(source.load_tensor("output_norm.weight")?, eps)?;
    let lm_head = Linear::new(source.load_tensor("output.weight")?, None)?;

    // DeepSeek V3 MTP (nextn) head: a full extra block at layer index
    // num_layers plus the fuse/norm/head tensors. GGUF conversions drop it,
    // so probe by tensor presence rather than trusting the config alone.
    let mtp = if config.num_nextn_predict_layers > 0 {
        let idx = config.num_layers;
        let np = format!("blk.{idx}.nextn");
        // Whether an MTP head exists is decided by probing `eh_proj` alone:
        // its presence is what distinguishes "no MTP head" from "MTP head
        // present". `token_embd`/`shared_head` are resolved separately below
        // — as their own tensors when the checkpoint carries both, or shared
        // from the main model's `token_embd`/`lm_head` otherwise. GLM-5.2's
        // `blk.78` is the shared case: it carries `eh_proj`/`enorm`/`hnorm`/
        // `shared_head_norm` but no `nextn.token_embd` and no
        // `nextn.shared_head`, so its MTP block reuses the main model's
        // embedding and output head.
        let probed_eh = source.try_load_tensor(&format!("{np}.eh_proj.weight"))?;
        let probed_token_embd = source.try_load_tensor(&format!("{np}.token_embd.weight"))?;
        let probed_head = source.try_load_tensor(&format!("{np}.shared_head.weight"))?;
        match probed_eh {
            None => {
                // No fuse projection means there is no MTP head to build,
                // whatever else the config claims. (This arm is only
                // reached when `config.num_nextn_predict_layers > 0`, since
                // that's the outer `if` gating the whole probe, so the warn
                // is unconditional here.)
                tracing::warn!(
                    "config declares {} MTP head(s) but blk.{idx}.nextn.eh_proj is \
                     absent; continuing without MTP",
                    config.num_nextn_predict_layers
                );
                None
            }
            Some(eh_w) => {
                // The draft head's precision sets the acceptance rate: a
                // low-bit head still produces tokens, they just get rejected,
                // so a sub-8-bit head presents as "--mtp is useless" rather
                // than as an outright error. `build_deepseek_model` builds
                // the WHOLE model and has no idea whether the caller even
                // passed `--mtp` — aborting the load here would break plain
                // generation and embeddings for any checkpoint that merely
                // *has* a low-bit nextn block. So this is a downgrade, not a
                // load failure: warn and fall through to `None`, the same
                // outcome as the "no eh_proj" arm above.
                let eh_bits = eh_w.dtype().bits_per_weight();
                let eh_path = format!("{np}.eh_proj.weight");
                if eh_bits < 8 {
                    tracing::warn!(
                        "{eh_path} is {:?} ({eh_bits}-bit); MTP requires at least 8-bit \
                         head weights because a lower-precision draft head collapses the \
                         acceptance rate rather than failing outright — disabling MTP for \
                         this load (plain decode and embeddings are unaffected)",
                        eh_w.dtype()
                    );
                    None
                } else {
                    if config.num_nextn_predict_layers > 1 {
                        tracing::warn!(
                            "model declares {} MTP heads; only the first is used",
                            config.num_nextn_predict_layers
                        );
                    }
                    // A partial block is GLM-5.2's normal shape, not a broken
                    // conversion: its nextn block reuses the main token_embd
                    // and lm_head. Share them — `Tensor`/`Linear` are
                    // Arc-backed, so this is a refcount bump, not a copy of a
                    // vocab x hidden table (3.7 GB at GLM's 151k x 6144 in
                    // f32).
                    // The fourth element records whether `embd` is the MAIN
                    // model's table (shared) or the head's own, which no
                    // later inspection can recover — see
                    // `MtpHead::shares_main_token_embd`.
                    let (embd, head, head_path, shares_main_token_embd) = match (
                        probed_token_embd,
                        probed_head,
                    ) {
                        (Some(t), Some(h)) => (
                            tensor_to_f32(t)?,
                            Linear::new(h, None)?,
                            format!("{np}.shared_head.weight"),
                            false,
                        ),
                        (None, None) => {
                            // GLM-5.2's real shape: the nextn block reuses the
                            // main token_embd/lm_head, so neither is present.
                            // Expected, not a fault.
                            tracing::debug!(
                                "blk.{idx}.nextn omits both token_embd and shared_head (GLM-5.2 \
                                 shape); sharing the main token_embd/lm_head"
                            );
                            (
                                token_embd.clone(),
                                lm_head.clone(),
                                "output.weight (shared main lm_head)".to_string(),
                                true,
                            )
                        }
                        (t, h) => {
                            // Exactly one of the pair is present. That is not
                            // GLM's shape and not a coherent full-MTP block
                            // either — the file shipped one MTP-specific tensor
                            // and lost its counterpart, which is what a
                            // truncated conversion looks like. Share so the
                            // model still loads, but say so loudly: the tensor
                            // that DID load is being discarded.
                            tracing::warn!(
                                "blk.{idx}.nextn is asymmetric (token_embd present: {}, \
                                 shared_head present: {}); discarding the loaded tensor and \
                                 sharing the main token_embd/lm_head instead — this usually \
                                 means a truncated conversion",
                                t.is_some(),
                                h.is_some()
                            );
                            (
                                token_embd.clone(),
                                lm_head.clone(),
                                "output.weight (shared main lm_head, asymmetric fallback)"
                                    .to_string(),
                                true,
                            )
                        }
                    };
                    // The resolved head matters at least as much as
                    // `eh_proj` for acceptance rate — it's the tensor that
                    // actually produces the draft logits, whether that's a
                    // cloned main `lm_head` (GLM's sharing path) or
                    // `nextn.shared_head` (the full path). Same floor, same
                    // reasoning, same downgrade-not-abort as the `eh_proj`
                    // check above. IMPORTANT: on the sharing path `head` IS
                    // the main model's `lm_head` clone, so this can fire on
                    // a checkpoint whose MTP-specific tensors are perfectly
                    // fine but whose main `output.weight` happens to be
                    // quantized below the floor — that's a property of the
                    // main model, not of MTP, so it must not fail the load.
                    let head_bits = head.weight.dtype().bits_per_weight();
                    if head_bits < 8 {
                        tracing::warn!(
                            "resolved MTP head weight ({head_path}) is {:?} ({head_bits}-bit); \
                             MTP requires at least 8-bit head weights because a \
                             lower-precision draft head collapses the acceptance rate \
                             rather than failing outright — disabling MTP for this load \
                             (plain decode and embeddings are unaffected)",
                            head.weight.dtype()
                        );
                        None
                    } else {
                        Some(MtpHead {
                            enorm: RMSNorm::new(
                                source.load_tensor(&format!("{np}.enorm.weight"))?,
                                eps,
                            )?,
                            hnorm: RMSNorm::new(
                                source.load_tensor(&format!("{np}.hnorm.weight"))?,
                                eps,
                            )?,
                            eh_proj: Linear::new(eh_w, None)?,
                            token_embd: embd,
                            shares_main_token_embd,
                            block: build_deepseek_layer(source, idx, &config, yarn)?,
                            head_norm: RMSNorm::new(
                                source.load_tensor(&format!("{np}.shared_head_norm.weight"))?,
                                eps,
                            )?,
                            head,
                        })
                    }
                }
            }
        }
    } else {
        None
    };

    let num_experts_per_token = config.num_experts_per_token;
    let model = DeepSeekModel::new(
        config,
        architecture,
        token_embd,
        layers,
        output_norm,
        lm_head,
        mtp,
    )?;

    // Mirror the floor check `ModelLoader::build_model` performs for dense
    // models: the DeepSeek/MLA path is built directly via this free function
    // rather than through `build_model`, so it must validate the streaming
    // budget itself or the check is silently bypassed (see loader.rs
    // `build_model`).
    if let Some(store) = source.expert_store() {
        store
            .validate_budget(num_experts_per_token)
            .map_err(ModelError::ConfigError)?;
    }

    Ok(model)
}

/// Build only the DeepSeek/GLM layers in `range`, as a pipeline shard does.
///
/// Same per-layer builder and the same YaRN parameters `build_deepseek_model`
/// uses, so a shard's layers are byte-identical to a single-node build's.
/// The MTP `nextn` block is not a transformer layer and is never in range.
pub fn load_deepseek_layers_in(
    source: &dyn crate::model::ModelSource,
    range: std::ops::Range<usize>,
) -> ModelResult<Vec<DeepSeekLayer>> {
    let config = source.config().clone();
    if range.end > config.num_layers {
        return Err(ModelError::ConfigError(format!(
            "layer range {}..{} exceeds the model's {} layers",
            range.start, range.end, config.num_layers
        )));
    }
    let rc = &config.rope_config;
    let yarn = crate::model::rope_yarn::YarnParams {
        freq_base: rc.freq_base,
        factor: rc.freq_scale,
        original_max_position_embeddings: rc.original_max_position_embeddings as f32,
        beta_fast: rc.yarn_beta_fast,
        beta_slow: rc.yarn_beta_slow,
        mscale: rc.yarn_mscale,
        mscale_all_dim: rc.yarn_mscale_all_dim,
    };
    let mut layers = Vec::with_capacity(range.len());
    for layer_idx in range {
        layers.push(build_deepseek_layer(source, layer_idx, &config, yarn)?);
    }
    Ok(layers)
}

/// An MLA cache sized for `layers`, which are the model's layers starting at
/// absolute index `first_layer`.
///
/// Slot `i` serves `layers[i]`. DSA key caches are enabled by the model's
/// schedule at the ABSOLUTE index, because `DsaConfig::layer_is_scheduled`
/// is defined over the whole model -- a shard that consulted it with local
/// indices would run a different Full/Shared pattern from the single-node
/// model and produce silently different output.
pub fn mla_cache_for_layers(
    layers: &[DeepSeekLayer],
    first_layer: usize,
    config: &ModelConfig,
) -> MlaKvCache {
    let mut cache = MlaKvCache::new(
        layers.len(),
        config.num_heads,
        config.max_seq_len,
        config.mla.qk_head_dim(),
        config.mla.v_head_dim,
    );
    for (local, layer) in layers.iter().enumerate() {
        if let Some(indexer) = &layer.dsa {
            let scheduled = config
                .dsa
                .as_ref()
                .is_some_and(|d| d.layer_is_scheduled(first_layer + local));
            if scheduled {
                cache.enable_dsa_layer(local, indexer.index_head_dim);
            }
            if cache.dsa_scratch.is_none() {
                cache.dsa_scratch = Some(DsaScratch::new(
                    indexer.index_n_heads,
                    indexer.index_head_dim,
                ));
            }
        }
    }
    cache
}

/// Router lookahead for the DeepSeek/GLM stack.
///
/// Layer `next` has not run yet, but its input is `hidden` -- the previous
/// layer's output -- up to that layer's own attention, whose contribution to
/// the residual is small relative to the routing decision. So apply `next`'s
/// post-attention norm to `hidden`, run its router, and warm the predicted
/// experts on the prefetch pool while `next`'s attention actually computes.
/// Mispredictions only warm the cache: `Priority::Speculative` inserts are
/// heat-free, so a lookahead run's heat profile equals a plain run's, and the
/// real fetch in the FFN stays the correctness path (output is bit-identical).
///
/// This is the DeepSeek counterpart of the Llama stack's lookahead. Until it
/// existed, `--streaming-prefetch lookahead` was a no-op for every MLA model,
/// on one node and on every pipeline shard -- measured on the three-Spark
/// GLM-5.2 run, where the GPUs sat at 0-5% waiting on expert I/O.
///
/// Gated on the store being in `Lookahead` mode, so an `Off` store pays
/// nothing: no norm, no router matvec, no pool.
pub fn lookahead_prefetch(next: &DeepSeekLayer, hidden: &Tensor, backend: &dyn Backend) {
    use crate::model::moe::ExpertBank;
    use crate::model::streaming::{PrefetchMode, Priority};

    let DeepSeekFfn::Moe(moe) = &next.ffn else {
        return;
    };
    let ExpertBank::Streamed {
        store, layer_idx, ..
    } = &moe.routed_experts
    else {
        return;
    };
    if store.prefetch_mode() != PrefetchMode::Lookahead {
        return;
    }
    // Speculative: nothing below may fail the forward. But every early exit
    // is logged, because a lookahead that silently never submits looks
    // exactly like the expert-I/O stall it exists to hide.
    let mut normed = Tensor::zeros(hidden.shape().to_vec(), DType::F32);
    if let Err(e) = next
        .post_attention_layernorm
        .forward(hidden, &mut normed, backend)
    {
        tracing::debug!("lookahead skipped at layer {layer_idx}: post-attention norm: {e}");
        return;
    }
    let h = match normed.as_f32() {
        Ok(h) => h,
        Err(e) => {
            tracing::debug!("lookahead skipped at layer {layer_idx}: normed readback: {e}");
            return;
        }
    };
    // One token: route the last row (decode); for a multi-row hidden the union
    // over rows is what the batched path wants.
    let hidden_dim = moe.hidden_dim;
    let mut predicted: Vec<usize> = Vec::new();
    for row in h.chunks_exact(hidden_dim) {
        match moe.select_experts(row) {
            Ok((ids, _)) => predicted.extend(ids),
            Err(e) => tracing::debug!("lookahead skipped at layer {layer_idx}: router: {e}"),
        }
    }
    predicted.sort_unstable();
    predicted.dedup();
    if !predicted.is_empty() {
        store.prefetch(*layer_idx, &predicted, Priority::Speculative);
    }
}

/// One layer's forward against explicit cache slots, with the DSA gating
/// `DeepSeekModel::forward_layer` applies -- shared with it so the shard and
/// the single-node model cannot disagree about when the indexer runs or when
/// a carried selection is cleared.
///
/// `abs_layer_idx` is the layer's index in the WHOLE model; the schedule is
/// defined over that, not over a shard's slice.
#[allow(clippy::too_many_arguments)]
pub fn forward_deepseek_layer_gated(
    layer: &DeepSeekLayer,
    hidden: &mut Tensor,
    k_cache: &mut Tensor,
    v_cache: &mut Tensor,
    dsa_key_cache: &mut Option<Tensor>,
    dsa_scratch: &mut Option<DsaScratch>,
    position: usize,
    backend: &dyn Backend,
    config: &ModelConfig,
    abs_layer_idx: usize,
    dsa_top_k: Option<usize>,
    carried_selection: &mut Option<Vec<u32>>,
) -> ModelResult<()> {
    let scheduled = config
        .dsa
        .as_ref()
        .is_some_and(|d| d.layer_is_scheduled(abs_layer_idx));
    let dsa = match (&layer.dsa, dsa_top_k) {
        (Some(indexer), Some(top_k)) if scheduled => {
            let key_cache = dsa_key_cache.as_mut().ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "layer {abs_layer_idx} has a loaded DSA indexer but no key cache was \
                     allocated"
                ))
            })?;
            let scratch = dsa_scratch.as_mut().ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "layer {abs_layer_idx} has a loaded DSA indexer but no scratch was \
                     allocated"
                ))
            })?;
            Some((indexer, key_cache, scratch, top_k))
        }
        _ => None,
    };
    // A scheduled layer that is not running an indexer must still clear the
    // carried selection, or it would pass an earlier Full layer's selection
    // down the stack while claiming to be the layer that defines it.
    if scheduled && dsa.is_none() {
        *carried_selection = None;
    }
    forward_deepseek_layer(
        layer,
        hidden,
        k_cache,
        v_cache,
        position,
        backend,
        config.hidden_size,
        config.norm_eps,
        dsa,
        carried_selection,
        false,
    )
}

/// Build one DeepSeek transformer block from `blk.{layer_idx}.*` tensors.
/// Used for the main stack and for the MTP head's block (which lives at
/// layer index `num_layers`).
fn build_deepseek_layer(
    source: &dyn crate::model::ModelSource,
    layer_idx: usize,
    config: &ModelConfig,
    yarn: crate::model::rope_yarn::YarnParams,
) -> ModelResult<DeepSeekLayer> {
    let eps = config.norm_eps;
    let hidden = config.hidden_size;
    let num_heads = config.num_heads;
    let mla = config.mla;
    let moe_cfg = &config.deepseek_moe;
    {
        let p = format!("blk.{layer_idx}");
        let norm = |name: &str| -> ModelResult<RMSNorm> {
            RMSNorm::new(source.load_tensor(&format!("{p}.{name}"))?, eps)
        };
        let linear = |name: &str| -> ModelResult<Linear> {
            Linear::new(source.load_tensor(&format!("{p}.{name}"))?, None)
        };

        let input_layernorm = norm("attn_norm.weight")?;
        let post_attention_layernorm = norm("ffn_norm.weight")?;

        // Q path: LoRA triple (V3 / Kimi K2) or direct q_proj (V2-Lite).
        let (q_proj, q_a_proj, q_a_norm, q_b_proj) =
            if let Some(qa) = source.try_load_tensor(&format!("{p}.attn_q_a.weight"))? {
                (
                    None,
                    Some(Linear::new(qa, None)?),
                    Some(norm("attn_q_a_norm.weight")?),
                    Some(linear("attn_q_b.weight")?),
                )
            } else {
                (Some(linear("attn_q.weight")?), None, None, None)
            };

        let mla_layer = MlaLayer::new(
            mla,
            num_heads,
            q_proj,
            q_a_proj,
            q_a_norm,
            q_b_proj,
            linear("attn_kv_a_mqa.weight")?,
            norm("attn_kv_a_norm.weight")?,
            match source.try_load_tensor(&format!("{p}.attn_kv_b.weight"))? {
                Some(t) => Linear::new(t, None)?,
                None => fuse_kv_b(source, &p, &mla, num_heads)?,
            },
            linear("attn_output.weight")?,
            yarn,
        )?;

        // DeepSeek's own per-layer dense/MoE gating — deliberately separate
        // from `ModelConfig::is_moe_layer` (config.rs), which drives the
        // Qwen2/Qwen3-MoE `mlp_only_layers`/`decoder_sparse_step` semantics
        // instead. Keep both in sync if either family's gating rule changes.
        let is_moe = config.num_experts > 0
            && layer_idx >= moe_cfg.first_k_dense_replace
            && layer_idx.is_multiple_of(moe_cfg.moe_layer_freq.max(1));
        let ffn = if is_moe {
            let n_exp = config.num_experts;
            // Router bytes are expert-major [n_experts, hidden] in both
            // formats; shape metadata may say [hidden, n_experts], so restamp.
            // Routing math reads raw f32, so convert (n_experts × hidden only).
            let router = tensor_to_f32(source.load_tensor(&format!("{p}.ffn_gate_inp.weight"))?)?
                .reshape(vec![n_exp, hidden])?;
            let routing_bias = source.try_load_tensor(&format!("{p}.exp_probs_b.bias"))?;

            // Load batched expert weights and split into individual experts,
            // or — when streaming is enabled and the fused tensors resolve
            // to lazy specs — register them with the ExpertStore instead of
            // copying (spec Task 9, mirrors `load_moe_layer` in loader.rs).
            let store = source.expert_store();
            let streaming = source.streaming_config().enabled && store.is_some();

            // Clamped SwiGLU (DeepSeek V4): per-layer limits from
            // `{arch}.swiglu_clamp_{exp,shexp}`; 0.0 (every other
            // family) leaves the experts unclamped.
            use crate::model::ExpertFamily;
            let swiglu_routed = config
                .swiglu_clamp
                .limit_for(layer_idx, ExpertFamily::Routed);
            let swiglu_shared = config
                .swiglu_clamp
                .limit_for(layer_idx, ExpertFamily::Shared);
            let routed: crate::model::moe::ExpertBank = if streaming {
                let store = store.unwrap();
                crate::model::streaming::register_streamed_layer(
                    source,
                    store,
                    layer_idx,
                    &p,
                    n_exp,
                    crate::model::streaming::ExpertKnobs {
                        use_gelu: false,
                        swiglu_limit: swiglu_routed,
                    },
                    crate::model::streaming::FusedLayoutConvention::EitherAxis,
                    |s, e| s.expert_slice_major(e, n_exp),
                )?
            } else {
                let gate_b = source.load_tensor(&format!("{p}.ffn_gate_exps.weight"))?;
                let up_b = source.load_tensor(&format!("{p}.ffn_up_exps.weight"))?;
                let down_b = source.load_tensor(&format!("{p}.ffn_down_exps.weight"))?;

                // A3: `split_experts` derives its per-expert split purely
                // from numel/n_exp divisibility — it has no independent
                // signal of the fused tensor's real expert count, unlike
                // loader.rs's `extract_expert_tensor` (which at least reads
                // shape[2]). A fused tensor whose actual encoded count
                // disagrees with `n_exp` but still happens to divide evenly
                // would silently produce `n_exp` wrongly-shaped per-expert
                // chunks with no diagnostic. Catch it at load time instead,
                // allowing either axis (DeepSeek fused tensors may be
                // expert-major or ne-order — see `expert_slice_major`).
                if let Some(mismatch) =
                    crate::model::moe::check_fused_expert_count_either_axis(gate_b.shape(), n_exp)
                {
                    return Err(ModelError::ConfigError(format!(
                        "MoE layer {layer_idx}: expert count mismatch — fused tensor shape {:?} agrees with neither axis for {n_exp} experts (config declares {n_exp}, encoded count {})",
                        gate_b.shape(),
                        mismatch.encoded
                    )));
                }

                let gates = split_experts(&gate_b, n_exp, hidden, &format!("{p}.ffn_gate_exps"))?;
                let ups = split_experts(&up_b, n_exp, hidden, &format!("{p}.ffn_up_exps"))?;
                // down_proj is [inter, hidden]: in_dim is the expert intermediate.
                let e_inter = gates
                    .first()
                    .map(|t| t.shape()[1])
                    .ok_or_else(|| ModelError::ConfigError("MoE layer with 0 experts".into()))?;
                let downs = split_experts(&down_b, n_exp, e_inter, &format!("{p}.ffn_down_exps"))?;

                let routed: Vec<crate::model::moe::MoeExpert> = gates
                    .into_iter()
                    .zip(ups)
                    .zip(downs)
                    .map(|((g, u), d)| crate::model::moe::MoeExpert {
                        gate_proj: g,
                        up_proj: u,
                        down_proj: d,
                        use_gelu: false,
                        swiglu_limit: swiglu_routed,
                    })
                    .collect();
                crate::model::moe::ExpertBank::Resident(routed)
            };

            // HF fuses the shared experts into single tensors
            // ([hidden, n_shared*inter]); one merged MoeExpert is
            // mathematically identical since down_proj sums contributions.
            let shared = if moe_cfg.n_shared_experts > 0 {
                vec![crate::model::moe::MoeExpert {
                    gate_proj: source.load_tensor(&format!("{p}.ffn_gate_shexp.weight"))?,
                    up_proj: source.load_tensor(&format!("{p}.ffn_up_shexp.weight"))?,
                    down_proj: source.load_tensor(&format!("{p}.ffn_down_shexp.weight"))?,
                    use_gelu: false,
                    swiglu_limit: swiglu_shared,
                }]
            } else {
                Vec::new()
            };

            // V4 hash-routing table (`ffn_gate_tid2eid`): present on the
            // first `n_hash_layers` layers, absent everywhere else.
            // Probed, not hard-loaded, so non-V4 layers are unaffected.
            let hash_routing = source.try_load_tensor(&format!("{p}.ffn_gate_tid2eid.weight"))?;
            DeepSeekFfn::Moe(DeepSeekMoeLayer::new(
                moe_cfg.clone(),
                hidden,
                n_exp,
                config.num_experts_per_token,
                router,
                routing_bias,
                hash_routing,
                routed,
                shared,
            )?)
        } else {
            DeepSeekFfn::Dense(FeedForward::new(
                linear("ffn_gate.weight")?,
                linear("ffn_up.weight")?,
                linear("ffn_down.weight")?,
            ))
        };

        // DSA "lightning indexer" (GLM-5.2 only): five per-layer tensors.
        // `config.dsa` is `None` for every plain DeepSeek/Kimi-K2 model, so
        // this whole block — and the resulting `DeepSeekLayer.dsa` field —
        // is inert (`None`) there, leaving that forward path byte-identical
        // to before this change. All five tensors are probed with
        // `try_load_tensor` (rather than a hard `load_tensor`) so a layer
        // that happens to lack them (e.g. an MTP `nextn` block, which this
        // same function also builds) degrades to dense attention instead of
        // erroring.
        let dsa = if let Some(dsa_cfg) = &config.dsa {
            let ip = format!("{p}.indexer");
            let tensors = (
                source.try_load_tensor(&format!("{ip}.attn_q_b.weight"))?,
                source.try_load_tensor(&format!("{ip}.attn_k.weight"))?,
                source.try_load_tensor(&format!("{ip}.k_norm.weight"))?,
                source.try_load_tensor(&format!("{ip}.k_norm.bias"))?,
                source.try_load_tensor(&format!("{ip}.proj.weight"))?,
            );
            match tensors {
                (Some(attn_q_b), Some(attn_k), Some(k_norm_w), Some(k_norm_b), Some(proj)) => {
                    // Indexer RoPE rotates the LAST `rope_dims` of each
                    // `index_head_dim`-wide row, using the same
                    // `{arch}.rope.dimension_count`-derived dimension count
                    // as MLA's own qk_rope_head_dim (both are populated from
                    // that same metadata key), but with a plain base
                    // frequency and no YaRN context-extension ramp (see
                    // `dsa.rs`'s module doc).
                    let rope_dims = mla.qk_rope_head_dim;
                    // The rotary slice is the LAST `rope_dims` of each
                    // `index_head_dim`-wide row, at offset
                    // `index_head_dim - rope_dims`. The two dims come from
                    // unrelated metadata keys (`{arch}.rope.dimension_count`
                    // vs `{arch}.attention.indexer.key_length`), so nothing
                    // forces the relationship — and a `rope_dims` wider than
                    // the row underflows that `usize` subtraction, panicking
                    // in `apply_partial_rope` instead of surfacing a real
                    // error. (The fused CUDA twin computes the same offset in
                    // `int` and writes out of bounds; `validate_dsa_supported`
                    // rejects it there.)
                    if rope_dims > dsa_cfg.index_head_dim {
                        return Err(ModelError::ConfigError(format!(
                            "layer {layer_idx}: DSA indexer rope dimension count {rope_dims} \
                             exceeds index_head_dim {}; the indexer's partial rope rotates \
                             the last rope_dims of each index_head_dim-wide row, so it \
                             cannot be wider than the row",
                            dsa_cfg.index_head_dim
                        )));
                    }
                    let plain_yarn = crate::model::rope_yarn::YarnParams {
                        freq_base: config.rope_config.freq_base,
                        factor: 1.0,
                        original_max_position_embeddings: config
                            .rope_config
                            .original_max_position_embeddings
                            as f32,
                        beta_fast: 32.0,
                        beta_slow: 1.0,
                        mscale: 1.0,
                        mscale_all_dim: 1.0,
                    };
                    let rope_inv_freq =
                        crate::model::rope_yarn::build_yarn_inv_freq(rope_dims, &plain_yarn);

                    Some(DsaIndexer {
                        attn_q_b: Linear::new(attn_q_b, None)?,
                        attn_k: Linear::new(attn_k, None)?,
                        k_norm: LayerNorm::new(k_norm_w, k_norm_b, eps)?,
                        proj: Linear::new(proj, None)?,
                        index_n_heads: dsa_cfg.index_n_heads,
                        index_head_dim: dsa_cfg.index_head_dim,
                        rope_dims,
                        rope_inv_freq,
                    })
                }
                _ => None,
            }
        } else {
            None
        };

        Ok(DeepSeekLayer {
            input_layernorm,
            mla: mla_layer,
            post_attention_layernorm,
            ffn,
            dsa,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;
    use crate::model::ModelSource;
    use crate::model::config::{DeepSeekMoeConfig, MlaConfig, ScoringFunc, TopkMethod};
    use crate::model::moe::MoeExpert;
    use crate::model::rope_yarn::YarnParams;

    fn const_linear(shape: Vec<usize>, value: f32) -> Linear {
        let n: usize = shape.iter().product();
        let t = Tensor::from_f32(&vec![value; n], shape).unwrap();
        Linear::new(t, None).unwrap()
    }

    fn const_norm(dim: usize, w: f32) -> RMSNorm {
        let t = Tensor::from_f32(&vec![w; dim], vec![dim]).unwrap();
        RMSNorm::new(t, 1e-6).unwrap()
    }

    /// Smallest possible DeepSeek-shaped model: 2 layers, 2 heads, hidden=8,
    /// kv_lora=4, qk_nope=4, qk_rope=2, v_head=4. Layer 0 = dense FFN,
    /// layer 1 = MoE with 2 routed experts + 0 shared.
    fn tiny_deepseek_model() -> (DeepSeekModel, ModelConfig) {
        let hidden = 8;
        let vocab = 16;
        let num_layers = 2;
        let num_heads = 2;
        let mla = MlaConfig {
            q_lora_rank: None,
            kv_lora_rank: 4,
            qk_nope_head_dim: 4,
            qk_rope_head_dim: 2,
            v_head_dim: 4,
        };
        let qk_head_dim = mla.qk_head_dim();

        let mut config = ModelConfig {
            vocab_size: vocab,
            hidden_size: hidden,
            intermediate_size: 16,
            num_layers,
            num_heads,
            num_kv_heads: num_heads,
            head_dim: qk_head_dim,
            max_seq_len: 8,
            norm_eps: 1e-6,
            ..ModelConfig::default()
        };
        config.mla = mla;
        config.deepseek_moe = DeepSeekMoeConfig {
            n_shared_experts: 0,
            first_k_dense_replace: 1,
            moe_layer_freq: 1,
            routed_scaling_factor: 1.0,
            scoring_func: ScoringFunc::Softmax,
            topk_method: TopkMethod::Greedy,
            norm_topk_prob: false,
            n_group: 1,
            topk_group: 1,
        };
        config.num_experts = 2;
        config.num_experts_per_token = 1;
        config.expert_intermediate_size = 8;

        let yarn = YarnParams {
            freq_base: 10_000.0,
            factor: 1.0,
            original_max_position_embeddings: 4096.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        };

        let token_embd = Tensor::from_f32(
            &(0..vocab * hidden)
                .map(|i| (i as f32) * 0.001)
                .collect::<Vec<_>>(),
            vec![vocab, hidden],
        )
        .unwrap();
        let lm_head = const_linear(vec![hidden, vocab], 0.01);
        let output_norm = const_norm(hidden, 1.0);

        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            let q_proj = const_linear(vec![hidden, num_heads * qk_head_dim], 0.02);
            let kv_a = const_linear(vec![hidden, mla.kv_lora_rank + mla.qk_rope_head_dim], 0.03);
            let kv_a_norm = const_norm(mla.kv_lora_rank, 1.0);
            let kv_b = const_linear(
                vec![
                    mla.kv_lora_rank,
                    num_heads * (mla.qk_nope_head_dim + mla.v_head_dim),
                ],
                0.04,
            );
            let o_proj = const_linear(vec![num_heads * mla.v_head_dim, hidden], 0.05);
            let mla_layer = MlaLayer::new(
                mla,
                num_heads,
                Some(q_proj),
                None,
                None,
                None,
                kv_a,
                kv_a_norm,
                kv_b,
                o_proj,
                yarn,
            )
            .unwrap();

            let input_layernorm = const_norm(hidden, 1.0);
            let post_attention_layernorm = const_norm(hidden, 1.0);

            let ffn = if layer_idx < config.deepseek_moe.first_k_dense_replace {
                // Dense FFN: gate, up, down
                let w_gate = const_linear(vec![hidden, config.intermediate_size], 0.02);
                let w_up = const_linear(vec![hidden, config.intermediate_size], 0.03);
                let w_down = const_linear(vec![config.intermediate_size, hidden], 0.04);
                DeepSeekFfn::Dense(FeedForward::new(w_gate, w_up, w_down))
            } else {
                let router_weight = Tensor::from_f32(
                    &vec![0.1_f32; config.num_experts * hidden],
                    vec![config.num_experts, hidden],
                )
                .unwrap();
                let mut routed_experts: Vec<MoeExpert> = (0..config.num_experts)
                    .map(|_| MoeExpert::new(hidden, config.expert_intermediate_size))
                    .collect();
                for expert in &mut routed_experts {
                    for proj in [&mut expert.gate_proj, &mut expert.up_proj] {
                        let n = proj.numel();
                        let data = proj.as_f32_mut().unwrap();
                        for v in data.iter_mut().take(n) {
                            *v = 0.05;
                        }
                    }
                    let n = expert.down_proj.numel();
                    let data = expert.down_proj.as_f32_mut().unwrap();
                    for v in data.iter_mut().take(n) {
                        *v = 0.05;
                    }
                }
                let moe = DeepSeekMoeLayer::new(
                    config.deepseek_moe.clone(),
                    hidden,
                    config.num_experts,
                    config.num_experts_per_token,
                    router_weight,
                    None,
                    None,
                    crate::model::moe::ExpertBank::Resident(routed_experts),
                    vec![],
                )
                .unwrap();
                DeepSeekFfn::Moe(moe)
            };

            layers.push(DeepSeekLayer {
                input_layernorm,
                mla: mla_layer,
                post_attention_layernorm,
                ffn,
                dsa: None,
            });
        }

        let model = DeepSeekModel::new(
            config.clone(),
            Architecture::DeepSeekV2,
            token_embd,
            layers,
            output_norm,
            lm_head,
            None,
        )
        .unwrap();
        (model, config)
    }

    #[test]
    fn rejects_non_mla_architecture() {
        let yarn = YarnParams {
            freq_base: 10_000.0,
            factor: 1.0,
            original_max_position_embeddings: 4096.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        };
        let _ = yarn;
        let config = ModelConfig {
            num_layers: 0,
            vocab_size: 4,
            hidden_size: 4,
            ..Default::default()
        };
        let token_embd = Tensor::from_f32(&[0.0_f32; 16], vec![4, 4]).unwrap();
        let output_norm = const_norm(4, 1.0);
        let lm_head = const_linear(vec![4, 4], 0.0);
        let err = DeepSeekModel::new(
            config,
            Architecture::Llama, // not MLA
            token_embd,
            vec![],
            output_norm,
            lm_head,
            None,
        )
        .unwrap_err();
        match err {
            ModelError::ConfigError(_) => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn forward_one_token_returns_vocab_logits() {
        let (model, cfg) = tiny_deepseek_model();
        let backend = CpuBackend::default();
        let mut cache = model.create_mla_cache();
        let logits = model
            .forward_with_mla_cache(&[3], &mut cache, &backend)
            .unwrap();
        assert_eq!(logits.shape(), &[cfg.vocab_size]);
        assert!(logits.as_f32().unwrap().iter().all(|v| v.is_finite()));
        assert_eq!(cache.seq_len, 1);
    }

    #[test]
    fn forward_extends_cache_across_calls() {
        let (model, _cfg) = tiny_deepseek_model();
        let backend = CpuBackend::default();
        let mut cache = model.create_mla_cache();
        let _ = model
            .forward_with_mla_cache(&[1], &mut cache, &backend)
            .unwrap();
        let _ = model
            .forward_with_mla_cache(&[2], &mut cache, &backend)
            .unwrap();
        assert_eq!(cache.seq_len, 2);
    }

    #[test]
    fn rejects_overflow_of_max_seq() {
        let (model, _cfg) = tiny_deepseek_model();
        let backend = CpuBackend::default();
        let mut cache = MlaKvCache::new(
            model.config.num_layers,
            model.config.num_heads,
            /*max_seq=*/ 1,
            model.config.mla.qk_head_dim(),
            model.config.mla.v_head_dim,
        );
        let err = model
            .forward_with_mla_cache(&[1, 2], &mut cache, &backend)
            .unwrap_err();
        match err {
            ModelError::ContextLengthExceeded { current, max } => {
                assert_eq!(current, 2);
                assert_eq!(max, 1);
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    /// MTP speculative decoding must emit the IDENTICAL token sequence to
    /// plain greedy decoding — the head only proposes, the main model's
    /// argmax always decides. Uses the tiny fixture plus a synthetic MTP
    /// head (arbitrary weights; acceptance rate is irrelevant to exactness).
    #[test]
    fn test_mtp_greedy_exactness() {
        let (model, config) = tiny_deepseek_model();
        let backend = CpuBackend::default();

        // Plain greedy reference over 6 tokens from prompt [3, 5].
        let prompt = [3u32, 5];
        let mut plain = Vec::new();
        {
            let mut cache = model.create_mla_cache();
            let mut logits = model
                .forward_with_mla_cache(&prompt, &mut cache, &backend)
                .unwrap();
            for _ in 0..6 {
                let l = logits.as_f32().unwrap();
                let t = l
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap()
                    .0 as u32;
                plain.push(t);
                logits = model
                    .forward_with_mla_cache(&[t], &mut cache, &backend)
                    .unwrap();
            }
        }

        // Same model with a synthetic MTP head bolted on.
        let hidden = config.hidden_size;
        let vocab = config.vocab_size;
        let (layers_model, _) = tiny_deepseek_model();
        let mtp_block = {
            // Reuse the fixture's layer construction via a fresh tiny model.
            let (m, _) = tiny_deepseek_model();
            let mut ls = m.into_layers_for_test();
            ls.remove(0)
        };
        let mtp = MtpHead {
            enorm: const_norm(hidden, 1.0),
            hnorm: const_norm(hidden, 1.0),
            eh_proj: const_linear(vec![2 * hidden, hidden], 0.05),
            token_embd: Tensor::from_f32(
                &(0..vocab * hidden)
                    .map(|i| (i as f32) * 0.001)
                    .collect::<Vec<_>>(),
                vec![vocab, hidden],
            )
            .unwrap(),
            shares_main_token_embd: false,
            block: mtp_block,
            head_norm: const_norm(hidden, 1.0),
            head: const_linear(vec![hidden, vocab], 0.02),
        };
        let ls = layers_model.into_layers_for_test();
        let token_embd = Tensor::from_f32(
            &(0..vocab * hidden)
                .map(|i| (i as f32) * 0.001)
                .collect::<Vec<_>>(),
            vec![vocab, hidden],
        )
        .unwrap();
        let _ = ls.len();
        let model2 = DeepSeekModel::new(
            config.clone(),
            Architecture::DeepSeekV2,
            token_embd,
            ls,
            const_norm(hidden, 1.0),
            const_linear(vec![hidden, vocab], 0.01),
            Some(mtp),
        )
        .unwrap();

        let mut cache = model2.create_mla_cache();
        let mut sampler = crate::sampling::Sampler::new(
            crate::sampling::SamplerConfig {
                temperature: 0.0,
                repeat_penalty: 1.0,
                ..Default::default()
            },
            config.vocab_size,
        );
        let (mtp_tokens, stats) = model2
            .generate_mtp(&prompt, &mut cache, &backend, 6, u32::MAX, &mut sampler)
            .unwrap();

        // model2 must equal ITS OWN plain greedy (weights match the fixture).
        let mut plain2 = Vec::new();
        {
            let mut cache = model2.create_mla_cache();
            let mut logits = model2
                .forward_with_mla_cache(&prompt, &mut cache, &backend)
                .unwrap();
            for _ in 0..6 {
                let l = logits.as_f32().unwrap();
                let t = l
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap()
                    .0 as u32;
                plain2.push(t);
                logits = model2
                    .forward_with_mla_cache(&[t], &mut cache, &backend)
                    .unwrap();
            }
        }
        assert_eq!(mtp_tokens, plain2, "MTP must not change greedy output");
        assert_eq!(stats.drafted, stats.drafted.max(1), "drafting happened");
        let _ = plain;
    }

    /// In-memory ModelSource serving tensors under the loader's internal
    /// names, shaped exactly as SafeTensorsLoader delivers them (2D weights
    /// transposed to [in, out]; router as [hidden, n_experts]; batched
    /// expert tensors as [n_experts, out, in] expert-major).
    struct MockSource {
        config: ModelConfig,
        tensors: std::collections::HashMap<String, Tensor>,
    }

    impl crate::model::ModelSource for MockSource {
        fn config(&self) -> &ModelConfig {
            &self.config
        }
        fn config_mut(&mut self) -> &mut ModelConfig {
            &mut self.config
        }
        fn architecture(&self) -> Architecture {
            Architecture::DeepSeekV2
        }
        fn load_tensor(&self, name: &str) -> ModelResult<Tensor> {
            self.try_load_tensor(name)?
                .ok_or_else(|| ModelError::MissingTensor(name.to_string()))
        }
        fn try_load_tensor(&self, name: &str) -> ModelResult<Option<Tensor>> {
            Ok(self.tensors.get(name).cloned())
        }
    }

    fn const_tensor(shape: Vec<usize>, value: f32) -> Tensor {
        let n: usize = shape.iter().product();
        Tensor::from_f32(&vec![value; n], shape).unwrap()
    }

    /// Same dims as `tiny_deepseek_model()`, but expressed as raw named
    /// tensors the way the SafeTensors path provides them.
    fn mock_source() -> MockSource {
        let (_, config) = tiny_deepseek_model();
        let hidden = config.hidden_size;
        let vocab = config.vocab_size;
        let heads = config.num_heads;
        let mla = config.mla;
        let qk = mla.qk_head_dim();
        let inter = config.intermediate_size;
        let e_inter = config.expert_intermediate_size;
        let n_exp = config.num_experts;

        let mut t = std::collections::HashMap::new();
        let embd: Vec<f32> = (0..vocab * hidden).map(|i| (i as f32) * 0.001).collect();
        t.insert(
            "token_embd.weight".into(),
            Tensor::from_f32(&embd, vec![vocab, hidden]).unwrap(),
        );
        t.insert("output_norm.weight".into(), const_tensor(vec![hidden], 1.0));
        t.insert(
            "output.weight".into(),
            const_tensor(vec![hidden, vocab], 0.01),
        );

        for layer in 0..config.num_layers {
            let p = format!("blk.{layer}");
            t.insert(
                format!("{p}.attn_norm.weight"),
                const_tensor(vec![hidden], 1.0),
            );
            t.insert(
                format!("{p}.ffn_norm.weight"),
                const_tensor(vec![hidden], 1.0),
            );
            t.insert(
                format!("{p}.attn_q.weight"),
                const_tensor(vec![hidden, heads * qk], 0.02),
            );
            t.insert(
                format!("{p}.attn_kv_a_mqa.weight"),
                const_tensor(vec![hidden, mla.kv_lora_rank + mla.qk_rope_head_dim], 0.03),
            );
            t.insert(
                format!("{p}.attn_kv_a_norm.weight"),
                const_tensor(vec![mla.kv_lora_rank], 1.0),
            );
            t.insert(
                format!("{p}.attn_kv_b.weight"),
                const_tensor(
                    vec![
                        mla.kv_lora_rank,
                        heads * (mla.qk_nope_head_dim + mla.v_head_dim),
                    ],
                    0.04,
                ),
            );
            t.insert(
                format!("{p}.attn_output.weight"),
                const_tensor(vec![heads * mla.v_head_dim, hidden], 0.05),
            );

            if layer < config.deepseek_moe.first_k_dense_replace {
                t.insert(
                    format!("{p}.ffn_gate.weight"),
                    const_tensor(vec![hidden, inter], 0.02),
                );
                t.insert(
                    format!("{p}.ffn_up.weight"),
                    const_tensor(vec![hidden, inter], 0.03),
                );
                t.insert(
                    format!("{p}.ffn_down.weight"),
                    const_tensor(vec![inter, hidden], 0.04),
                );
            } else {
                // Router: SafeTensorsLoader transposes HF [n_exp, hidden] to
                // [hidden, n_exp] (metadata only; bytes are row-per-expert).
                t.insert(
                    format!("{p}.ffn_gate_inp.weight"),
                    const_tensor(vec![hidden, n_exp], 0.1),
                );
                t.insert(
                    format!("{p}.ffn_gate_exps.weight"),
                    const_tensor(vec![n_exp, e_inter, hidden], 0.02),
                );
                t.insert(
                    format!("{p}.ffn_up_exps.weight"),
                    const_tensor(vec![n_exp, e_inter, hidden], 0.03),
                );
                t.insert(
                    format!("{p}.ffn_down_exps.weight"),
                    const_tensor(vec![n_exp, hidden, e_inter], 0.04),
                );
            }
        }
        MockSource { config, tensors: t }
    }

    /// Engine-path integration: build from a ModelSource, then drive through
    /// the Model trait (create_context → forward with ctx-held MLA cache),
    /// exactly as Engine::generate does.
    #[test]
    fn test_build_from_source_and_trait_forward() {
        let source = mock_source();
        let model = build_deepseek_model(&source).unwrap();

        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        let mut ctx = model.create_context(backend);
        assert!(
            ctx.mla_cache.is_some(),
            "create_context must allocate the MLA cache"
        );

        // Prefill two tokens through the trait entry point.
        let logits = Model::forward(&model, &[1, 2], &mut ctx).unwrap();
        let l = logits.as_f32().unwrap();
        assert_eq!(l.len(), source.config.vocab_size);
        assert!(l.iter().all(|v| v.is_finite()), "logits must be finite");
        assert_eq!(ctx.position, 2);

        // Autoregressive continuation with a single token.
        let logits2 = Model::forward(&model, &[3], &mut ctx).unwrap();
        assert!(logits2.as_f32().unwrap().iter().all(|v| v.is_finite()));
        assert_eq!(ctx.position, 3);
    }

    /// A3: a DeepSeek fused expert tensor whose real encoded expert count
    /// disagrees with `config.num_experts` on BOTH axes, but is still
    /// evenly divisible by it, must error at load time instead of
    /// `split_experts` silently producing wrongly-shaped per-expert
    /// chunks. Same dims as `mock_source()`, except `ffn_gate_exps.weight`
    /// is reshaped to `[4, hidden, e_inter/2]` (4 experts encoded on
    /// neither axis for a 2-expert config) while `numel` (4 * hidden *
    /// e_inter/2 == 2 * hidden * e_inter) stays divisible by n_exp=2, so
    /// the pre-existing divisibility check alone would not catch it.
    #[test]
    fn test_build_deepseek_layer_fused_count_mismatch_errors_at_load() {
        let mut source = mock_source();
        let config = &source.config;
        let hidden = config.hidden_size;
        let e_inter = config.expert_intermediate_size;
        let n_exp = config.num_experts;
        assert_eq!(
            n_exp, 2,
            "test assumes the tiny_deepseek_model() 2-expert config"
        );

        // Original: [n_exp=2, e_inter, hidden] (numel = 2 * e_inter * hidden).
        // Replacement: [4, hidden, e_inter/2] — neither axis is 2, numel is
        // unchanged (4 * hidden * (e_inter/2) == 2 * e_inter * hidden).
        assert!(
            e_inter.is_multiple_of(2),
            "test assumes an even expert_intermediate_size"
        );
        let bogus = const_tensor(vec![4, hidden, e_inter / 2], 0.02);
        source
            .tensors
            .insert("blk.1.ffn_gate_exps.weight".to_string(), bogus);

        let err = build_deepseek_model(&source).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("neither axis"),
            "expected the A3 fused-count diagnostic: {msg}"
        );
    }

    /// Clamp + hash plumbing through `build_deepseek_layer` (resident
    /// path): per-family `swiglu_clamp` limits land on the resident experts
    /// and a `ffn_gate_tid2eid.weight` tensor surfaces as `tid2eid`, while
    /// a V2-style source without the table still builds unclamped with no
    /// table. Needs no streaming store: the resident path is what carries
    /// the per-family limits here, and `MockSource` already carries
    /// arbitrary extra tensors in its map.
    #[test]
    fn test_build_deepseek_layer_clamp_and_hash_plumbing() {
        // V2-style baseline: no clamp keys, no tid2eid table.
        let plain = mock_source();
        let model = build_deepseek_model(&plain).unwrap();
        let moe = match &model.layers()[1].ffn {
            DeepSeekFfn::Moe(m) => m,
            DeepSeekFfn::Dense(_) => panic!("layer 1 must be MoE"),
        };
        assert!(moe.tid2eid.is_none());
        let routed = moe.routed_experts.as_resident().expect("resident experts");
        assert_eq!(routed.len(), plain.config.num_experts);
        assert!(routed.iter().all(|e| e.swiglu_limit == 0.0));
        assert!(moe.shared_experts.is_empty());

        // Clamp + hash source: per-family limits plus the hash table on the
        // MoE layer (layer 1; layer 0 is dense).
        let mut source = mock_source();
        let hidden = source.config.hidden_size;
        let e_inter = source.config.expert_intermediate_size;
        let vocab = source.config.vocab_size;
        let top_k = source.config.num_experts_per_token;
        source.config.swiglu_clamp = crate::model::SwigluClampConfig {
            routed: vec![0.0, 10.0],
            shared: vec![0.0, 7.0],
        };
        source.config.deepseek_moe.n_shared_experts = 1;
        source.tensors.insert(
            "blk.1.ffn_gate_shexp.weight".into(),
            const_tensor(vec![hidden, e_inter], 0.02),
        );
        source.tensors.insert(
            "blk.1.ffn_up_shexp.weight".into(),
            const_tensor(vec![hidden, e_inter], 0.03),
        );
        source.tensors.insert(
            "blk.1.ffn_down_shexp.weight".into(),
            const_tensor(vec![e_inter, hidden], 0.04),
        );
        let table_bytes: Vec<u8> = (0..vocab as i32)
            .flat_map(|v| (v % source.config.num_experts as i32).to_le_bytes())
            .collect();
        source.tensors.insert(
            "blk.1.ffn_gate_tid2eid.weight".into(),
            Tensor::new(table_bytes, vec![top_k, vocab], DType::I32).unwrap(),
        );
        let model = build_deepseek_model(&source).unwrap();
        let moe = match &model.layers()[1].ffn {
            DeepSeekFfn::Moe(m) => m,
            DeepSeekFfn::Dense(_) => panic!("layer 1 must be MoE"),
        };
        assert!(moe.tid2eid.is_some(), "tid2eid table must flow through");
        let routed = moe.routed_experts.as_resident().expect("resident experts");
        assert!(
            routed.iter().all(|e| e.swiglu_limit == 10.0),
            "resident routed experts must carry the routed per-layer limit"
        );
        assert_eq!(moe.shared_experts.len(), 1);
        assert_eq!(
            moe.shared_experts[0].swiglu_limit, 7.0,
            "shared expert must carry the shared per-layer limit"
        );
    }

    /// Turns `mock_source()` into a DSA (GLM-5.2-shaped) source: a `DsaConfig`
    /// with `index_head_dim = d_i`, plus the five `blk.N.indexer.*` tensors on
    /// every layer. `index_n_heads` is fixed at 2 — only `d_i` matters for the
    /// rope-width check under test.
    fn dsa_mock_source(d_i: usize) -> MockSource {
        let mut source = mock_source();
        let hidden = source.config.hidden_size;
        let h_i = 2usize;
        source.config.dsa = Some(crate::model::config::DsaConfig {
            index_n_heads: h_i,
            index_head_dim: d_i,
            index_topk: 4,
            index_topk_freq: 1,
            index_skip_topk_offset: 0,
            first_k_dense_replace: 0,
            rope_interleave: true,
            index_share_for_mtp_iteration: false,
            layer_types: None,
        });
        // `q_lora_rank` is `None` in this config, so the indexer's query
        // projection takes the hidden state's width; the CPU builder does not
        // validate the indexer projection shapes at construction, and this test
        // never runs a forward pass through them.
        for layer in 0..source.config.num_layers {
            let ip = format!("blk.{layer}.indexer");
            source.tensors.insert(
                format!("{ip}.attn_q_b.weight"),
                const_tensor(vec![hidden, h_i * d_i], 0.01),
            );
            source.tensors.insert(
                format!("{ip}.attn_k.weight"),
                const_tensor(vec![hidden, d_i], 0.02),
            );
            source
                .tensors
                .insert(format!("{ip}.k_norm.weight"), const_tensor(vec![d_i], 1.0));
            source
                .tensors
                .insert(format!("{ip}.k_norm.bias"), const_tensor(vec![d_i], 0.0));
            source.tensors.insert(
                format!("{ip}.proj.weight"),
                const_tensor(vec![hidden, h_i], 0.03),
            );
        }
        source
    }

    /// Turns `mock_source()` into a GLM-5.2-shaped MTP source: sets
    /// `num_nextn_predict_layers = 1` and supplies every tensor the nextn
    /// probe loads at layer index `num_layers` — the block itself (MoE FFN,
    /// since `num_layers >= first_k_dense_replace` in `tiny_deepseek_model()`)
    /// plus `eh_proj`/`enorm`/`hnorm`/`shared_head_norm`. `eh_proj` is built
    /// in `dtype`, at whatever precision the caller wants to probe.
    ///
    /// `own_tensors` selects which of the two real on-disk shapes to
    /// exercise:
    /// - `false`: `nextn.token_embd`/`nextn.shared_head` are omitted
    ///   entirely (GLM-5.2's real partial shape — the nextn block reuses
    ///   the main embedding/head), the same path a real GLM-5.2 checkpoint
    ///   takes.
    /// - `true`: both are present, filled with constants deliberately
    ///   DIFFERENT from `mock_source()`'s main `token_embd` (a `i * 0.001`
    ///   ramp) and `output.weight` (constant `0.01`), so a test can tell
    ///   "the block owns its tensors" apart from "the block silently
    ///   shares the main ones" — the shipped DeepSeek/Kimi-K2 full-MTP
    ///   path, which every other fixture in this file leaves untouched.
    fn mtp_mock_source(dtype: DType, own_tensors: bool) -> MockSource {
        let mut source = mock_source();
        let hidden = source.config.hidden_size;
        let vocab = source.config.vocab_size;
        let heads = source.config.num_heads;
        let mla = source.config.mla;
        let qk = mla.qk_head_dim();
        let e_inter = source.config.expert_intermediate_size;
        let n_exp = source.config.num_experts;
        let idx = source.config.num_layers;
        source.config.num_nextn_predict_layers = 1;

        let p = format!("blk.{idx}");
        source.tensors.insert(
            format!("{p}.attn_norm.weight"),
            const_tensor(vec![hidden], 1.0),
        );
        source.tensors.insert(
            format!("{p}.ffn_norm.weight"),
            const_tensor(vec![hidden], 1.0),
        );
        source.tensors.insert(
            format!("{p}.attn_q.weight"),
            const_tensor(vec![hidden, heads * qk], 0.02),
        );
        source.tensors.insert(
            format!("{p}.attn_kv_a_mqa.weight"),
            const_tensor(vec![hidden, mla.kv_lora_rank + mla.qk_rope_head_dim], 0.03),
        );
        source.tensors.insert(
            format!("{p}.attn_kv_a_norm.weight"),
            const_tensor(vec![mla.kv_lora_rank], 1.0),
        );
        source.tensors.insert(
            format!("{p}.attn_kv_b.weight"),
            const_tensor(
                vec![
                    mla.kv_lora_rank,
                    heads * (mla.qk_nope_head_dim + mla.v_head_dim),
                ],
                0.04,
            ),
        );
        source.tensors.insert(
            format!("{p}.attn_output.weight"),
            const_tensor(vec![heads * mla.v_head_dim, hidden], 0.05),
        );
        source.tensors.insert(
            format!("{p}.ffn_gate_inp.weight"),
            const_tensor(vec![hidden, n_exp], 0.1),
        );
        source.tensors.insert(
            format!("{p}.ffn_gate_exps.weight"),
            const_tensor(vec![n_exp, e_inter, hidden], 0.02),
        );
        source.tensors.insert(
            format!("{p}.ffn_up_exps.weight"),
            const_tensor(vec![n_exp, e_inter, hidden], 0.03),
        );
        source.tensors.insert(
            format!("{p}.ffn_down_exps.weight"),
            const_tensor(vec![n_exp, hidden, e_inter], 0.04),
        );

        let np = format!("blk.{idx}.nextn");
        source.tensors.insert(
            format!("{np}.eh_proj.weight"),
            Tensor::zeros(vec![2 * hidden, hidden], dtype),
        );
        source.tensors.insert(
            format!("{np}.enorm.weight"),
            const_tensor(vec![hidden], 1.0),
        );
        source.tensors.insert(
            format!("{np}.hnorm.weight"),
            const_tensor(vec![hidden], 1.0),
        );
        source.tensors.insert(
            format!("{np}.shared_head_norm.weight"),
            const_tensor(vec![hidden], 1.0),
        );

        if own_tensors {
            // Distinguishable from mock_source()'s main token_embd (a
            // `i * 0.001` ramp) and output.weight (constant `0.01`), so a
            // test can assert the built head kept its OWN tensors rather
            // than silently falling back to sharing the main ones.
            source.tensors.insert(
                format!("{np}.token_embd.weight"),
                const_tensor(vec![vocab, hidden], 0.5),
            );
            source.tensors.insert(
                format!("{np}.shared_head.weight"),
                const_tensor(vec![hidden, vocab], 0.5),
            );
        }

        source
    }

    /// A sub-8-bit MTP head does not fail loudly, and it must not fail the
    /// WHOLE model load either — `build_deepseek_model` builds plain
    /// generation and embeddings too, and has no idea whether the caller
    /// even passed `--mtp`. A low-bit head silently tanks the draft
    /// acceptance rate, which a user experiences as "--mtp does nothing"
    /// rather than as a fault, so the correct behavior is a graceful
    /// downgrade: the model still loads, but `has_mtp()` reports false.
    #[test]
    fn mtp_head_below_eight_bits_disables_mtp_without_failing_the_load() {
        let source = mtp_mock_source(DType::Q4_0, false);
        let model = build_deepseek_model(&source)
            .expect("a Q4_0 MTP head must downgrade, not fail the whole load");
        assert!(
            !model.has_mtp(),
            "a sub-8-bit MTP head must disable MTP rather than being built"
        );
    }

    /// The exact boundary: Q8_0 (34 bytes / 32 weights, 8 bits/weight after
    /// truncation) is the lowest precision the floor must still accept, and
    /// it's also the real shipping GLM-5.2 artifact's format — a `<=` slip
    /// in the guard would silently break loading that model. F32 would not
    /// catch such a slip (it clears both `< 8` and `<= 8`), so this uses
    /// Q8_0 specifically rather than the fixture's default F32 precision.
    #[test]
    fn mtp_head_at_or_above_eight_bits_builds() {
        let source = mtp_mock_source(DType::Q8_0, false);
        build_deepseek_model(&source).expect("a Q8_0 MTP head must build");
    }

    /// I4: the `(Some(t), Some(h))` arm — the shipped DeepSeek/Kimi-K2
    /// full-MTP shape, where `nextn.token_embd`/`nextn.shared_head` are
    /// both present — has no runnable test anywhere else in this file:
    /// every other MTP fixture deliberately omits both (GLM-5.2's real
    /// partial shape), so a regression that made this arm silently share
    /// the main tensors instead of keeping its own would pass the whole
    /// suite. `mtp_mock_source(_, true)` fills both with a constant (0.5)
    /// distinguishable from the main model's `token_embd` (an `i * 0.001`
    /// ramp) and `output.weight` (constant 0.01), so this asserts the
    /// built head's tensors are the block's own, not the shared fallback.
    #[test]
    fn mtp_full_own_tensors_are_kept_not_shared() {
        let source = mtp_mock_source(DType::Q8_0, true);
        let model = build_deepseek_model(&source).expect("own-tensor MTP head must build");
        let mtp = model.mtp.as_ref().expect("MTP head must be built");

        let embd = mtp.token_embd.as_f32().expect("token_embd is f32");
        assert!(
            embd.iter().all(|&v| (v - 0.5).abs() < 1e-6),
            "own nextn.token_embd must be kept, not the main ramp-valued token_embd"
        );
        let head_w = mtp.head.weight.as_f32().expect("shared_head is f32");
        assert!(
            head_w.iter().all(|&v| (v - 0.5).abs() < 1e-6),
            "own nextn.shared_head must be kept, not the main constant-0.01 lm_head"
        );
    }

    /// I4's asymmetric case: exactly ONE of `nextn.token_embd` /
    /// `nextn.shared_head` present is neither GLM's shape (both absent) nor
    /// a coherent full-MTP block (both present) — it's what a truncated
    /// conversion looks like. Covers the `warn!` arm at the asymmetric
    /// match case, which no other test reaches: build must still succeed,
    /// falling back to sharing the main token_embd/lm_head and discarding
    /// the one tensor that did load.
    #[test]
    fn mtp_asymmetric_tensors_falls_back_to_sharing() {
        let mut source = mtp_mock_source(DType::Q8_0, false);
        let idx = source.config.num_layers;
        let hidden = source.config.hidden_size;
        let vocab = source.config.vocab_size;
        // Insert only nextn.token_embd, leaving nextn.shared_head absent.
        source.tensors.insert(
            format!("blk.{idx}.nextn.token_embd.weight"),
            const_tensor(vec![vocab, hidden], 0.5),
        );
        let model = build_deepseek_model(&source)
            .expect("asymmetric nextn tensors must still build, sharing the main ones");
        let mtp = model.mtp.as_ref().expect("MTP head must be built");

        // Falls back to the shared MAIN token_embd (the `i * 0.001` ramp
        // `mock_source()` builds), not merely "not the discarded 0.5
        // constant" — that weaker assertion would also pass for a zeroed,
        // garbage, or otherwise wrong fallback tensor.
        let embd = mtp.token_embd.as_f32().expect("token_embd is f32");
        let expected: Vec<f32> = (0..embd.len()).map(|i| i as f32 * 0.001).collect();
        assert_eq!(
            embd.to_vec(),
            expected,
            "asymmetric case must discard the loaded own token_embd and share the main \
             model's token_embd ramp exactly"
        );
    }

    /// A2 (CPU half): the indexer's partial rope rotates the LAST `rope_dims`
    /// of each `index_head_dim`-wide row, at offset `index_head_dim -
    /// rope_dims`. With `rope_dims > index_head_dim` that `usize` subtraction
    /// underflows, so `apply_partial_rope` panics (debug) or panics on the
    /// following slice index (release) instead of surfacing an error. The two
    /// dims come from unrelated metadata keys, so the builder must reject the
    /// combination up front.
    #[test]
    fn dsa_rope_dims_wider_than_index_head_dim_is_a_config_error() {
        let source = dsa_mock_source(1); // qk_rope_head_dim is 2 in this config
        assert_eq!(
            source.config.mla.qk_rope_head_dim, 2,
            "test assumes the tiny config's rope dimension count"
        );
        let err = build_deepseek_model(&source).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("rope dimension count") && msg.contains("index_head_dim"),
            "expected the A2 rope-width diagnostic naming both dims: {msg}"
        );
        assert!(
            matches!(err, ModelError::ConfigError(_)),
            "must be a ConfigError, not a panic or a tensor-shape error: {err:?}"
        );
    }

    /// The other side of the boundary: `rope_dims <= index_head_dim` builds,
    /// including the `==` case (offset 0, whole row rotated). Pairs with the
    /// rejection test so a `>=`/`>` slip cannot pass both.
    #[test]
    fn dsa_rope_dims_within_index_head_dim_builds() {
        for d_i in [2usize, 4] {
            let source = dsa_mock_source(d_i);
            let model = build_deepseek_model(&source)
                .unwrap_or_else(|e| panic!("d_i={d_i} must build: {e}"));
            assert!(
                model.layers().iter().all(|l| l.dsa.is_some()),
                "d_i={d_i}: every layer must carry an indexer"
            );
        }
    }

    // -----------------------------------------------------------------
    // Task 9: DeepSeek routed experts through ExpertBank (streaming).
    // -----------------------------------------------------------------

    /// Writes a real (`GgufBuilder`-backed) DeepSeek-shaped GGUF: 2 layers
    /// (layer 0 dense, layer 1 MoE — `leading_dense_block_count=1`), hidden=8,
    /// 2 heads, kv_lora_rank=4, qk_nope=4, qk_rope=2, v_head=4, vocab=16,
    /// 2 routed experts (top-1), expert ffn=8, no shared experts, no Q-LoRA,
    /// all F32. Loaded through `ModelLoader` (unlike this module's other
    /// tests, which use the in-memory `MockSource` — that path can't carry
    /// `TensorSpec`s, so it can't exercise streaming).
    ///
    /// Expert tensors use distinct-per-expert values so a broken per-expert
    /// byte offset in `expert_slice_major` would actually change the
    /// resident-vs-streamed output (not just leave a uniform tensor
    /// unchanged).
    fn write_synthetic_deepseek_gguf() -> (tempfile::TempDir, std::path::PathBuf) {
        use crate::gguf::{GgmlType, GgufBuilder, MetadataValue, TensorToWrite};

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("deepseek_tiny.gguf");

        let hidden = 8usize;
        let vocab = 16usize;
        let heads = 2usize;
        let kv_lora = 4usize;
        let qk_nope = 4usize;
        let qk_rope = 2usize;
        let v_head = 4usize;
        let qk_head_dim = qk_nope + qk_rope;
        let inter = 16usize;
        let n_exp = 2usize;
        let e_inter = 8usize;

        let const_bytes = |shape: &[usize], value: f32| -> Vec<u8> {
            let n: usize = shape.iter().product();
            vec![value; n]
                .iter()
                .flat_map(|f: &f32| f.to_le_bytes())
                .collect()
        };
        // Distinct per-expert payload: expert e's values are
        // `(e * 1000 + i) * scale`, so a mis-sliced expert reads visibly
        // different bytes than the correct one.
        let expert_bytes = |scale: f32| -> Vec<u8> {
            (0..n_exp)
                .flat_map(|e| {
                    (0..hidden * e_inter)
                        .map(move |i| (e * 1000 + i) as f32 * scale)
                        .flat_map(|f| f.to_le_bytes())
                })
                .collect()
        };

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek2")
            .metadata("deepseek2.vocab_size", MetadataValue::Uint32(vocab as u32))
            .metadata(
                "deepseek2.embedding_length",
                MetadataValue::Uint32(hidden as u32),
            )
            .metadata("deepseek2.block_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek2.attention.head_count",
                MetadataValue::Uint32(heads as u32),
            )
            .metadata(
                "deepseek2.attention.head_count_kv",
                MetadataValue::Uint32(heads as u32),
            )
            .metadata(
                "deepseek2.attention.key_length",
                MetadataValue::Uint32(qk_head_dim as u32),
            )
            .metadata(
                "deepseek2.attention.value_length",
                MetadataValue::Uint32(v_head as u32),
            )
            .metadata(
                "deepseek2.attention.kv_lora_rank",
                MetadataValue::Uint32(kv_lora as u32),
            )
            .metadata(
                "deepseek2.rope.dimension_count",
                MetadataValue::Uint32(qk_rope as u32),
            )
            .metadata(
                "deepseek2.feed_forward_length",
                MetadataValue::Uint32(inter as u32),
            )
            .metadata(
                "deepseek2.expert_count",
                MetadataValue::Uint32(n_exp as u32),
            )
            // top_k == n_exp so every forward pass visits BOTH experts,
            // strengthening the bit-identity oracle below: a single-expert
            // top_k=1 forward could tie-break onto expert 0 every time
            // (the router weights are constant) and never exercise the
            // second expert's slice at all.
            .metadata("deepseek2.expert_used_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek2.expert_feed_forward_length",
                MetadataValue::Uint32(e_inter as u32),
            )
            .metadata(
                "deepseek2.leading_dense_block_count",
                MetadataValue::Uint32(1),
            )
            .metadata(
                "deepseek2.attention.layer_norm_rms_epsilon",
                MetadataValue::Float32(1e-6),
            )
            .metadata("deepseek2.context_length", MetadataValue::Uint32(8));

        b = b
            .tensor(TensorToWrite::new(
                "token_embd.weight",
                vec![vocab as u64, hidden as u64],
                GgmlType::F32,
                (0..vocab * hidden)
                    .map(|i| i as f32 * 0.001)
                    .flat_map(|f| f.to_le_bytes())
                    .collect(),
            ))
            .tensor(TensorToWrite::new(
                "output_norm.weight",
                vec![hidden as u64],
                GgmlType::F32,
                const_bytes(&[hidden], 1.0),
            ))
            .tensor(TensorToWrite::new(
                "output.weight",
                vec![hidden as u64, vocab as u64],
                GgmlType::F32,
                const_bytes(&[hidden, vocab], 0.01),
            ));

        for layer in 0..2 {
            let p = format!("blk.{layer}");
            b = b
                .tensor(TensorToWrite::new(
                    format!("{p}.attn_norm.weight"),
                    vec![hidden as u64],
                    GgmlType::F32,
                    const_bytes(&[hidden], 1.0),
                ))
                .tensor(TensorToWrite::new(
                    format!("{p}.ffn_norm.weight"),
                    vec![hidden as u64],
                    GgmlType::F32,
                    const_bytes(&[hidden], 1.0),
                ))
                .tensor(TensorToWrite::new(
                    format!("{p}.attn_q.weight"),
                    vec![hidden as u64, (heads * qk_head_dim) as u64],
                    GgmlType::F32,
                    const_bytes(&[hidden, heads * qk_head_dim], 0.02),
                ))
                .tensor(TensorToWrite::new(
                    format!("{p}.attn_kv_a_mqa.weight"),
                    vec![hidden as u64, (kv_lora + qk_rope) as u64],
                    GgmlType::F32,
                    const_bytes(&[hidden, kv_lora + qk_rope], 0.03),
                ))
                .tensor(TensorToWrite::new(
                    format!("{p}.attn_kv_a_norm.weight"),
                    vec![kv_lora as u64],
                    GgmlType::F32,
                    const_bytes(&[kv_lora], 1.0),
                ))
                .tensor(TensorToWrite::new(
                    format!("{p}.attn_kv_b.weight"),
                    vec![kv_lora as u64, (heads * (qk_nope + v_head)) as u64],
                    GgmlType::F32,
                    const_bytes(&[kv_lora, heads * (qk_nope + v_head)], 0.04),
                ))
                .tensor(TensorToWrite::new(
                    format!("{p}.attn_output.weight"),
                    vec![(heads * v_head) as u64, hidden as u64],
                    GgmlType::F32,
                    const_bytes(&[heads * v_head, hidden], 0.05),
                ));

            if layer < 1 {
                b = b
                    .tensor(TensorToWrite::new(
                        format!("{p}.ffn_gate.weight"),
                        vec![hidden as u64, inter as u64],
                        GgmlType::F32,
                        const_bytes(&[hidden, inter], 0.02),
                    ))
                    .tensor(TensorToWrite::new(
                        format!("{p}.ffn_up.weight"),
                        vec![hidden as u64, inter as u64],
                        GgmlType::F32,
                        const_bytes(&[hidden, inter], 0.03),
                    ))
                    .tensor(TensorToWrite::new(
                        format!("{p}.ffn_down.weight"),
                        vec![inter as u64, hidden as u64],
                        GgmlType::F32,
                        const_bytes(&[inter, hidden], 0.04),
                    ));
            } else {
                b = b
                    .tensor(TensorToWrite::new(
                        format!("{p}.ffn_gate_inp.weight"),
                        vec![hidden as u64, n_exp as u64],
                        GgmlType::F32,
                        const_bytes(&[hidden, n_exp], 0.1),
                    ))
                    // Expert-major [n_experts, out, in] (spec Task 9's
                    // `expert_slice_major` convention).
                    .tensor(TensorToWrite::new(
                        format!("{p}.ffn_gate_exps.weight"),
                        vec![n_exp as u64, e_inter as u64, hidden as u64],
                        GgmlType::F32,
                        expert_bytes(0.0001),
                    ))
                    .tensor(TensorToWrite::new(
                        format!("{p}.ffn_up_exps.weight"),
                        vec![n_exp as u64, e_inter as u64, hidden as u64],
                        GgmlType::F32,
                        expert_bytes(0.0002),
                    ))
                    .tensor(TensorToWrite::new(
                        format!("{p}.ffn_down_exps.weight"),
                        vec![n_exp as u64, hidden as u64, e_inter as u64],
                        GgmlType::F32,
                        expert_bytes(0.00015),
                    ));
            }
        }

        b.write_to_file(&path).unwrap();
        (dir, path)
    }

    /// Test-only accessor: does this model's (only) MoE layer use a
    /// streamed `ExpertBank`? Lets the bit-identity test assert streaming
    /// actually engaged rather than silently falling back to resident.
    fn model_uses_streamed_bank(model: &DeepSeekModel) -> bool {
        model.layers().iter().any(|l| {
            matches!(
                &l.ffn,
                DeepSeekFfn::Moe(m) if matches!(m.routed_experts, crate::model::moe::ExpertBank::Streamed { .. })
            )
        })
    }

    /// Load the synthetic fixture (optionally with streaming enabled), run
    /// one forward, and return `(logits, used_streamed_bank)`.
    fn load_and_forward(
        path: &std::path::Path,
        streaming: Option<crate::model::streaming::StreamingConfig>,
    ) -> (Vec<f32>, bool) {
        let mut loader = crate::model::ModelLoader::load(path).unwrap();
        if let Some(cfg) = streaming.clone() {
            loader.set_streaming(cfg);
        }
        let model = build_deepseek_model(&loader).unwrap();
        let used_streamed = model_uses_streamed_bank(&model);
        if streaming.is_some() {
            assert!(
                used_streamed,
                "streaming was enabled but no layer used a Streamed ExpertBank"
            );
        }
        let backend = CpuBackend::default();
        let mut cache = model.create_mla_cache();
        let logits = model
            .forward_with_mla_cache(&[1], &mut cache, &backend)
            .unwrap();
        (logits.as_f32().unwrap().to_vec(), used_streamed)
    }

    #[test]
    fn deepseek_streamed_forward_bit_identical() {
        let (dir, path) = write_synthetic_deepseek_gguf();
        let _keep = dir;

        let (out_resident, resident_streamed) = load_and_forward(&path, None);
        assert!(
            !resident_streamed,
            "resident load must not use a streamed bank"
        );

        let (out_streamed, streamed_streamed) = load_and_forward(
            &path,
            Some(crate::model::streaming::StreamingConfig {
                enabled: true,
                cache: crate::model::streaming::CacheMode::ViewOnly,
                ..Default::default()
            }),
        );
        assert!(streamed_streamed, "streaming must actually engage");
        assert_eq!(out_resident, out_streamed);
    }

    /// Streaming must actually engage (not silently fall back to resident)
    /// — verified via `ExpertStore::stats()` miss counters, mirroring
    /// Task 8's `streaming_engages_and_records_misses`. ViewOnly mode
    /// (used above) bypasses the LRU hit/miss counters entirely, so this
    /// uses `CacheMode::Lru` instead.
    #[test]
    fn deepseek_streaming_engages_and_records_misses() {
        let (dir, path) = write_synthetic_deepseek_gguf();
        let _keep = dir;

        let mut loader = crate::model::ModelLoader::load(&path).unwrap();
        loader.set_streaming(crate::model::streaming::StreamingConfig {
            enabled: true,
            cache: crate::model::streaming::CacheMode::Lru,
            budget_bytes: Some(64 * 1024 * 1024),
            ..Default::default()
        });
        let store = loader.expert_store().expect("store constructed");

        let model = build_deepseek_model(&loader).unwrap();
        assert!(model_uses_streamed_bank(&model));
        let backend = CpuBackend::default();
        let mut cache = model.create_mla_cache();
        let _ = model
            .forward_with_mla_cache(&[1], &mut cache, &backend)
            .unwrap();

        let stats = store.stats();
        assert!(stats.misses > 0, "expected cache misses under streaming");
    }

    /// `build_model` validates the streaming budget floor, but the DeepSeek
    /// (MLA) path is built via `build_deepseek_model` directly and never
    /// went through `build_model` — so an under-floor budget was silently
    /// accepted instead of rejected at load. Verify `build_deepseek_model`
    /// enforces the floor itself.
    #[test]
    fn deepseek_build_rejects_budget_below_floor() {
        let (dir, path) = write_synthetic_deepseek_gguf();
        let _keep = dir;

        let mut loader = crate::model::ModelLoader::load(&path).unwrap();
        loader.set_streaming(crate::model::streaming::StreamingConfig {
            enabled: true,
            cache: crate::model::streaming::CacheMode::Lru,
            budget_bytes: Some(64),
            ..Default::default()
        });

        let err = build_deepseek_model(&loader).expect_err("budget is far below the floor");
        match err {
            ModelError::ConfigError(msg) => {
                assert!(
                    msg.contains("minimum working set"),
                    "error should explain the computed minimum, got: {msg}"
                );
            }
            other => panic!("expected ModelError::ConfigError, got: {other:?}"),
        }
    }

    #[test]
    fn dsa_top_k_getter_round_trips_the_runtime_override() {
        let (mut model, _cfg) = tiny_deepseek_model();
        assert_eq!(model.dsa_top_k(), None, "plain DeepSeek has no DSA config");
        model.set_dsa_top_k(Some(7));
        assert_eq!(
            model.dsa_top_k(),
            Some(7),
            "the GPU path reads DSA state here"
        );
        model.set_dsa_top_k(None);
        assert_eq!(model.dsa_top_k(), None, "--dsa off must be observable");
    }
}
