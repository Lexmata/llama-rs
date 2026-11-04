//! Speculative decoding for faster inference
//!
//! Two modes are supported:
//! - **Explicit draft model**: A smaller model proposes tokens, the larger model verifies.
//! - **Self-speculative**: The same model is used, but the draft phase uses early-exit
//!   (only the first N layers) for faster proposal.
//!
//! Reference: "Fast Inference from Transformers via Speculative Decoding"
//! <https://arxiv.org/abs/2211.17192>

use crate::model::error::{ModelError, ModelResult};
use crate::model::{InferenceContext, Model};
use crate::sampling::Sampler;
use crate::tensor::Tensor;

/// Diagnostic counter: number of underlying model passes performed to satisfy
/// [`SpeculativeBackend::forward_batch`] calls. Incremented once per
/// `forward_batch` call, regardless of how many tokens that call processes
/// (the whole point of batching: one pass per call, not per token).
///
/// Used by a backend's test suite to assert that the batching obligation is
/// met: a loop-based implementation would increment once per token, a
/// correct batching implementation increments once per call. This counter
/// replaces the prose-only "must not loop" requirement with something
/// measurable.
///
/// Test-only: defined (and incremented) only under
/// `cfg(any(test, debug_assertions, feature = "diagnostics"))`, so a default
/// release build carries no dead public symbol. The `diagnostics` feature is
/// the escape hatch that lets a release-profile CI job run the test oracles
/// that assert on this counter.
#[doc(hidden)]
#[cfg(any(test, debug_assertions, feature = "diagnostics"))]
pub static FORWARD_BATCH_PASS_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Speculative decoding mode
#[derive(Debug, Clone, Default)]
pub enum SpeculativeMode {
    /// Use a separate, smaller draft model
    #[default]
    DraftModel,
    /// Self-speculative: same model with early exit at `draft_layers` layers
    SelfSpeculative {
        /// Number of layers to use during the draft phase.
        /// Fewer layers = faster draft but lower acceptance rate.
        draft_layers: usize,
    },
}

/// Speculative decoding configuration
#[derive(Debug, Clone)]
pub struct SpeculativeConfig {
    /// Number of tokens to speculate (K), at least 1.
    /// More tokens means more potential speedup but higher rejection rate.
    /// Sampling is decided entirely by the target sampler passed to the
    /// decoder; drafts are the draft model's argmax.
    pub num_speculative: usize,
    /// Speculative decoding mode
    pub mode: SpeculativeMode,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            num_speculative: 4,
            mode: SpeculativeMode::default(),
        }
    }
}

/// Statistics from speculative decoding
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct SpeculativeStats {
    /// Every committed token (each one the target sampler picked), including
    /// the `target_only_tokens`
    pub total_tokens: usize,
    /// Draft tokens that matched the target's pick and were kept
    pub accepted_tokens: usize,
    /// Draft tokens that did not match and were replaced by the target's pick
    pub rejected_tokens: usize,
    /// Number of speculative batches run (rounds that verified drafts)
    pub batches: usize,
    /// Of `total_tokens`, those decoded by the target alone after drafting
    /// stopped (the draft could not embed a committed token, or its context
    /// was full); not part of any batch
    pub target_only_tokens: usize,
}

impl SpeculativeStats {
    /// Fraction of verified draft tokens that were kept.
    pub fn acceptance_rate(&self) -> f32 {
        let drafted = self.accepted_tokens + self.rejected_tokens;
        if drafted > 0 {
            self.accepted_tokens as f32 / drafted as f32
        } else {
            0.0
        }
    }

    /// Get average accepted tokens per batch
    pub fn avg_accepted_per_batch(&self) -> f32 {
        if self.batches > 0 {
            self.accepted_tokens as f32 / self.batches as f32
        } else {
            0.0
        }
    }
}

/// Refuse an empty prompt or a context not holding `input_tokens` except
/// its last token, which the first round feeds.
fn require_positioned(
    ctx: &InferenceContext,
    input_tokens: &[u32],
    role: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let Some(expected) = input_tokens.len().checked_sub(1) else {
        return Err("speculative decoding needs at least one input token".into());
    };
    if ctx.position != expected {
        return Err(format!(
            "speculative decoding expects the {role} context to hold the prompt but its \
             last token (position {expected}), found position {}",
            ctx.position
        )
        .into());
    }
    Ok(())
}

/// Refuse a model that draft rollback cannot rewind. Rollback here moves
/// `ctx.position` and `ctx.kv_cache.seq_len` back, which undoes a forward
/// only when the generic host KV cache is the model's sole per-sequence
/// state ([`Model::supports_speculative_rollback`]).
fn require_rollback(model: &dyn Model, role: &str) -> Result<(), Box<dyn std::error::Error>> {
    if model.supports_speculative_rollback() {
        Ok(())
    } else {
        Err(format!(
            "speculative decoding cannot use the {role} ({:?}): its sequence state \
             (recurrent, MLA/V4, device or sharded KV) is not rewound by resetting \
             the context position",
            model.architecture()
        )
        .into())
    }
}

/// Speculative decoder combining draft and target models
pub struct SpeculativeDecoder {
    /// Configuration
    config: SpeculativeConfig,
    /// Statistics
    stats: SpeculativeStats,
}

impl SpeculativeDecoder {
    /// Create a new speculative decoder
    pub fn new(config: SpeculativeConfig) -> Self {
        Self {
            config,
            stats: SpeculativeStats::default(),
        }
    }

    /// Get current statistics
    pub fn stats(&self) -> &SpeculativeStats {
        &self.stats
    }

    /// Reset statistics
    pub fn reset_stats(&mut self) {
        self.stats = SpeculativeStats::default();
    }

    /// Generate tokens using speculative decoding
    ///
    /// # Arguments
    /// * `draft_model` - Smaller, faster draft model
    /// * `target_model` - Larger, more accurate target model
    /// * `draft_ctx` - Inference context for draft model
    /// * `target_ctx` - Inference context for target model
    /// * `target_sampler` - Sampler that decides every committed token
    /// * `input_tokens` - Initial input tokens
    /// * `max_tokens` - Maximum tokens to generate
    /// * `eos_token` - End of sequence token ID
    ///
    /// Each draft token is checked against the token `target_sampler` picks
    /// at that position from the target's logits, and kept only when they
    /// match; on a mismatch the target's pick is committed instead. Every
    /// committed token is therefore exactly what plain decoding with
    /// `target_sampler` would produce (greedy, top-k, top-p, penalties and
    /// all); the draft only decides how many positions one round covers.
    ///
    /// Both contexts must hold `input_tokens` except its last token
    /// (`position == input_tokens.len() - 1`): each round feeds the last
    /// committed token first. Generation stops after `max_tokens` new
    /// tokens or at the first committed `eos_token`. On `Ok`, the target
    /// context again holds the output except its last token, and so does the
    /// draft context unless drafting stopped (see below), so a later call can
    /// continue from it; after an `Err` their state is unspecified.
    ///
    /// The draft vocabulary may be smaller than the target's (same-tokenizer
    /// pairs pad their tables differently), but the prompt must lie inside
    /// it. Drafting stops when the target commits an id the draft cannot
    /// embed, or when the draft's context length is reached; the target then
    /// decodes the rest alone (up to its own context length, counted in
    /// [`SpeculativeStats::target_only_tokens`]) and the draft context is
    /// left where drafting stopped (at most at its own context limit).
    ///
    /// # Errors
    /// A model that does not [`Model::supports_speculative_rollback`], an
    /// empty prompt, contexts not positioned as above, or a failed forward.
    ///
    /// # Returns
    /// The input tokens followed by the generated ones.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        draft_model: &dyn Model,
        target_model: &dyn Model,
        draft_ctx: &mut InferenceContext,
        target_ctx: &mut InferenceContext,
        target_sampler: &mut Sampler,
        input_tokens: &[u32],
        max_tokens: usize,
        eos_token: u32,
    ) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        self.require_drafts()?;
        require_rollback(draft_model, "draft model")?;
        require_rollback(target_model, "target model")?;
        // Drafts are draft-vocabulary ids fed to the target, so each must be
        // a valid target id. Same-tokenizer pairs often pad the embedding
        // table differently (a smaller draft table is fine); a draft table
        // larger than the target's could produce ids the target cannot embed.
        if draft_model.vocab_size() > target_model.vocab_size() {
            return Err(format!(
                "speculative decoding needs every draft token id to be a target id: the \
                 draft model has {} tokens, the target only {}",
                draft_model.vocab_size(),
                target_model.vocab_size()
            )
            .into());
        }
        // The draft context must already hold the prompt (see
        // `require_positioned`), so a prompt the draft cannot embed is the
        // caller's error, refused here rather than half-handled. The bound is
        // `vocab_size()`, the same one the model's own embedding lookup
        // enforces (`LlamaModel::embed_rows` refuses ids past it).
        let draft_vocab = draft_model.vocab_size();
        if let Some(&bad) = input_tokens.iter().find(|&&t| (t as usize) >= draft_vocab) {
            return Err(format!(
                "speculative decoding: prompt token {bad} is outside the draft model's \
                 {draft_vocab}-token vocabulary"
            )
            .into());
        }
        require_positioned(draft_ctx, input_tokens, "draft")?;
        require_positioned(target_ctx, input_tokens, "target")?;
        let target_limit = target_model.config().max_seq_len;
        let draft_limit = draft_model.config().max_seq_len.min(target_limit);
        let mut output_tokens = input_tokens.to_vec();
        let mut generated = 0;
        // A committed token the draft cannot embed (a target-only id) ends
        // drafting: the rest is decoded by the target alone, which is still
        // exact and bounded only by the target's context.
        let mut draft_usable = true;

        while generated < max_tokens {
            // The draft's context ends drafting, not generation: the target
            // carries on alone up to its own limit.
            if draft_usable && output_tokens.len() >= draft_limit {
                draft_usable = false;
            }
            let context_limit = if draft_usable {
                draft_limit
            } else {
                target_limit
            };
            if output_tokens.len() >= context_limit {
                break;
            }
            // Invariant: at the top of a round both contexts hold every
            // committed token except the last, which the round feeds first.
            let draft_tokens = if draft_usable {
                self.draft_round(
                    &mut |token, ctx| draft_model.forward(&[token], ctx),
                    draft_ctx,
                    &output_tokens,
                    context_limit,
                    max_tokens - generated,
                    eos_token,
                    draft_vocab,
                )?
            } else {
                Vec::new()
            };
            let committed_from = output_tokens.len();

            let finished = self.verify_round(
                target_model,
                target_ctx,
                target_sampler,
                &mut output_tokens,
                &draft_tokens,
                max_tokens,
                &mut generated,
                eos_token,
            )?;

            // A target-only id ends drafting, and the draft context cannot
            // take it, so it is not resynced. Reaching the draft's context
            // limit is handled at the top of the next round: the resync below
            // still positions the draft (it can hold `len - 1` tokens).
            if draft_usable
                && output_tokens[committed_from..]
                    .iter()
                    .any(|&t| (t as usize) >= draft_vocab)
            {
                draft_usable = false;
            }

            // Restore the invariant (also for a caller continuing from the
            // returned output): the draft context holds every committed
            // token but the last. It consumed this round's first input and
            // the drafts before the last one, which agree with
            // `output_tokens` up to the first mismatch, so rewind past the
            // rejected drafts, or feed the committed tokens it has not seen
            // (the last draft when all were accepted).
            if draft_usable {
                let keep = output_tokens.len() - 1;
                // Drafting kept `len + drafts < draft_limit`, so `keep` fits.
                debug_assert!(keep <= draft_limit);
                if draft_ctx.position > keep {
                    draft_ctx.rewind_to(keep);
                } else if draft_ctx.position < keep {
                    draft_model.forward(&output_tokens[draft_ctx.position..keep], draft_ctx)?;
                }
            }
            if finished {
                break;
            }
        }

        Ok(output_tokens)
    }

    /// Generate tokens using self-speculative decoding with early-exit drafts.
    ///
    /// Uses the same model for both draft and verify. The draft phase runs an
    /// early-exit forward via [`Model::forward_partial`] — only the first
    /// `draft_layers` transformer blocks (then the LM head) — to propose tokens
    /// cheaply. Verification then runs the FULL model over the same positions
    /// and commits exactly the tokens `target_sampler` picks, as in
    /// [`Self::generate`], so the truncated draft only lowers the acceptance
    /// rate, never changes the output. Models whose [`Model::forward_partial`]
    /// falls back to the full forward (the trait default) degrade gracefully
    /// to draft == target (~100% acceptance, no speedup).
    ///
    /// `ctx` must hold `input_tokens` except its last token, and on `Ok` it
    /// is left holding the output except its last token (see
    /// [`Self::generate`]).
    ///
    /// # Errors
    /// A model that does not [`Model::supports_speculative_rollback`], an
    /// empty prompt, a context not positioned as above, or a failed forward.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_self_speculative(
        &mut self,
        model: &dyn Model,
        ctx: &mut InferenceContext,
        target_sampler: &mut Sampler,
        input_tokens: &[u32],
        max_tokens: usize,
        eos_token: u32,
        draft_layers: usize,
    ) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        self.require_drafts()?;
        require_rollback(model, "model")?;
        require_positioned(ctx, input_tokens, "model")?;
        let mut output_tokens = input_tokens.to_vec();
        let mut generated = 0;

        let draft_layers = draft_layers.min(model.config().num_layers);
        let context_limit = model.config().max_seq_len;

        while generated < max_tokens {
            // Draft with the early-exit forward, then roll the context back
            // so the full model re-runs the same positions, overwriting the
            // draft's partial KV writes.
            let saved_position = ctx.position;
            let draft_tokens = self.draft_round(
                &mut |token, ctx| model.forward_partial(&[token], ctx, draft_layers),
                ctx,
                &output_tokens,
                context_limit,
                max_tokens - generated,
                eos_token,
                model.vocab_size(),
            )?;
            if draft_tokens.is_empty() {
                break;
            }
            ctx.rewind_to(saved_position);

            let finished = self.verify_round(
                model,
                ctx,
                target_sampler,
                &mut output_tokens,
                &draft_tokens,
                max_tokens,
                &mut generated,
                eos_token,
            )?;
            if finished {
                break;
            }
        }

        Ok(output_tokens)
    }

    /// Refuse a configuration that drafts nothing (the loop would stop at
    /// once and return no tokens).
    fn require_drafts(&self) -> Result<(), Box<dyn std::error::Error>> {
        if self.config.num_speculative == 0 {
            return Err("speculative decoding needs num_speculative >= 1".into());
        }
        Ok(())
    }

    /// Propose up to `num_speculative` tokens (no more than `budget`, the
    /// tokens still to generate), feeding the last committed token first and
    /// each draft after it through `forward`. A draft is the draft model's
    /// argmax over its first `vocab` logits: no sampler state is touched for
    /// tokens that may be thrown away. Stops early at `context_limit` or on a
    /// drafted `eos_token`.
    #[allow(clippy::too_many_arguments)]
    fn draft_round(
        &self,
        forward: &mut dyn FnMut(u32, &mut InferenceContext) -> ModelResult<Tensor>,
        ctx: &mut InferenceContext,
        output_tokens: &[u32],
        context_limit: usize,
        budget: usize,
        eos_token: u32,
        vocab: usize,
    ) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        let k = self.config.num_speculative.min(budget);
        // `k` may be huge (an unbounded `num_speculative`); the context
        // limit below ends the round, so do not pre-allocate from it.
        let mut draft_tokens = Vec::new();
        for _ in 0..k {
            // The target later runs one position past the last draft, so
            // stop while that position is still inside the context.
            if output_tokens.len() + draft_tokens.len() >= context_limit {
                break;
            }
            let last_token = draft_tokens
                .last()
                .copied()
                .unwrap_or_else(|| *output_tokens.last().unwrap_or(&0));
            let logits = forward(last_token, ctx)?;
            // Only real vocabulary ids: an LM head padded past `vocab` could
            // otherwise propose an id no model can embed.
            let token = argmax_logit(&logits, vocab)?;
            draft_tokens.push(token);
            if token == eos_token {
                break;
            }
        }
        Ok(draft_tokens)
    }

    /// Verify `draft_tokens` with one batched `target` call
    /// ([`Model::forward_verify`]) over the last committed token and the
    /// drafts, giving the target's logits at each draft position and, when
    /// it can still be used, the bonus position after the last draft. Tokens
    /// are committed in order with the same rule `mtp_generate` uses:
    /// `sampler` picks from the target's logits, and the round continues only
    /// while that pick equals the draft (the target computes no logits past
    /// the first mismatch). The context is then rewound past the positions
    /// that were run but not committed.
    ///
    /// `ctx` must hold `output_tokens` except its last token; it is left
    /// holding the updated `output_tokens` except its last token. Returns
    /// whether a committed `eos_token` ended generation. An empty
    /// `draft_tokens` is a plain single target step; it always commits a
    /// token or fails, so a round can never make no progress.
    #[allow(clippy::too_many_arguments)]
    fn verify_round(
        &mut self,
        target: &dyn Model,
        ctx: &mut InferenceContext,
        sampler: &mut Sampler,
        output_tokens: &mut Vec<u32>,
        draft_tokens: &[u32],
        max_tokens: usize,
        generated: &mut usize,
        eos_token: u32,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        let budget = max_tokens.saturating_sub(*generated);
        if budget == 0 {
            return Err("verify_round called with no tokens left to generate".into());
        }
        let plain_step = draft_tokens.is_empty();
        // The bonus position (after the last draft) is only worth running
        // when the budget still has room for it and the last draft is not
        // EOS, which would end generation on a match.
        // With no drafts this is a plain target step: one row, the target's
        // own pick.
        let with_bonus = draft_tokens.len() < budget && draft_tokens.last() != Some(&eos_token);
        let fed = if with_bonus {
            draft_tokens.len()
        } else {
            draft_tokens.len() - 1
        };
        let mut inputs = Vec::with_capacity(fed + 1);
        inputs.push(*output_tokens.last().unwrap_or(&0));
        inputs.extend_from_slice(&draft_tokens[..fed]);

        let mut finished = false;
        let mut step = 0usize;
        // Counted here and folded into `self.stats` only once the verify
        // succeeded, so a failed round leaves the stats consistent.
        let (mut accepted, mut rejected) = (0usize, 0usize);
        let (len_before, generated_before) = (output_tokens.len(), *generated);
        let verified = target.forward_verify(&inputs, ctx, &mut |logits| {
            let i = step;
            step += 1;
            let token = sampler.sample(logits, output_tokens);
            output_tokens.push(token);
            *generated += 1;
            let matched = draft_tokens.get(i) == Some(&token);
            if matched {
                accepted += 1;
            } else if i < draft_tokens.len() {
                rejected += 1;
            }
            if token == eos_token {
                finished = true;
                return false;
            }
            matched && *generated < max_tokens
        });
        if let Err(e) = verified {
            // Undo this round's commits and positions, so the context is back
            // where the round started (holding the output but its last token).
            output_tokens.truncate(len_before);
            *generated = generated_before;
            ctx.rewind_to(len_before - 1);
            return Err(e.into());
        }
        // Every verify must commit at least the first position; a model that
        // returned without handing over logits would otherwise repeat the
        // same round forever.
        if step == 0 {
            return Err("forward_verify returned without producing any logits".into());
        }
        self.stats.total_tokens += step;
        self.stats.accepted_tokens += accepted;
        self.stats.rejected_tokens += rejected;
        if plain_step {
            self.stats.target_only_tokens += step;
        } else {
            self.stats.batches += 1;
        }
        // The call advanced `ctx` over at least every committed position;
        // keep only the committed tokens before the last.
        ctx.rewind_to(output_tokens.len() - 1);
        Ok(finished)
    }
}

// ============================================================================
// MTP (multi-token prediction) draft/verify policy — backend-agnostic.
//
// The acceptance rule is the one `SpeculativeDecoder::verify_round` also
// applies: a draft is accepted only when it equals the token the MAIN model
// itself sampled, so every emitted token comes from the main model's sampler
// -- this holds under sampling, not only greedy decoding. Both paths are
// tested for that exactness (`mtp_generate`'s tests below and
// `draft_context_tracks_the_committed_sequence`).
//
// This is deliberately separate from `SpeculativeDecoder` above: that drives
// a whole second *model* as the drafter, whereas MTP's drafter is a single
// extra block bolted onto the main model, sharing its embedding table and
// (on the CPU path) its final hidden state. The two share the verify rule
// and nothing else mechanical.
// ============================================================================

/// Counters from an MTP-speculative generation run.
#[derive(Debug, Clone, Copy, Default)]
pub struct MtpStats {
    /// Draft attempts. Incremented once per speculation, whether or not the
    /// draft was ultimately accepted.
    pub drafted: usize,
    /// Drafts the main model agreed with. Always `<= drafted`.
    pub accepted: usize,
    /// Wall-clock spent in the draft head (including picking the draft token
    /// out of its logits), and in main-model verification. The acceptance
    /// rate alone cannot answer whether MTP is a net win — a head with 90%
    /// acceptance still loses if drafting costs more than the pass it saves —
    /// so these make that measurable. Only the speculative verify pass counts
    /// toward `verify_time`: the prompt prefill and the non-speculative
    /// fall-back steps are main-model work MTP neither adds nor avoids.
    pub draft_time: std::time::Duration,
    pub verify_time: std::time::Duration,
}

/// The primitives the MTP draft/verify policy needs from a backend.
///
/// Every method is deliberately backend-neutral: no KV-cache type, no
/// per-layer DSA plumbing, no scheduling flags. An implementor resolves all
/// of that internally. The CPU implementor is
/// [`crate::model::deepseek::CpuMtpDriver`]; the fused CUDA path implements
/// the same trait, which is what guarantees both backends decode under one
/// acceptance rule rather than two that must be kept in agreement.
pub trait SpeculativeBackend {
    /// Consume the prompt, returning the last position's `(logits, hidden)`.
    /// `hidden` is whatever state [`Self::draft`] needs to draft from — the
    /// main model's final pre-output-norm hidden state on the CPU path — and
    /// the policy only ever hands it straight back, never inspects it.
    fn prefill(&mut self, tokens: &[u32]) -> ModelResult<(Tensor, Tensor)>;

    /// Run the main model over `tokens` as ONE batch, returning
    /// `(logits, hidden)` per row, in order, and advancing the backend by
    /// `tokens.len()` positions. MTP verify passes two tokens; the whole
    /// point is that this costs one pass, not `tokens.len()` passes.
    ///
    /// **Requirement on the implementor:** This method must execute exactly
    /// ONE underlying model pass regardless of `tokens.len()`. An implementor
    /// must not satisfy this by looping over single-token forward calls where
    /// its hardware can batch. This obligation is enforced by the counter
    /// [`FORWARD_BATCH_PASS_COUNT`]: a correct batching implementation
    /// increments it once per call; a loop-based implementation would
    /// increment once per token. A backend's test suite should assert that
    /// `FORWARD_BATCH_PASS_COUNT` advances by 1 per `forward_batch` call,
    /// not by `tokens.len()`.
    ///
    /// Known follow-on for a GPU implementor: this signature mandates that
    /// BOTH `logits` and `hidden` be materialized and copied back for every
    /// row, but the policy in `mtp_generate` only ever reads `hidden` off
    /// the LAST row (`h2`, to draft the next speculation from) — `h1`'s
    /// hidden state is discarded unread on the accept path. The design
    /// spec had a `RowMask` for exactly this: verify needs logits for both
    /// rows but hidden for only one. The trait cannot express that
    /// distinction without a signature change; a fused CUDA path pays a
    /// D2H copy of a hidden state per step that the policy never uses.
    /// Not changed now — the CPU path doesn't care, and a speculative
    /// signature redesign ahead of a concrete GPU need is worse than a
    /// documented limitation.
    fn forward_batch(&mut self, tokens: &[u32]) -> ModelResult<Vec<(Tensor, Tensor)>>;

    /// One draft step from the MTP head: predict the token after `token`,
    /// given the main model's `hidden` at `token`'s predecessor. Returns
    /// draft logits. Must not advance the position the next
    /// [`Self::forward_batch`] writes at — the draft head keeps its own
    /// bookkeeping.
    fn draft(&mut self, hidden: &Tensor, token: u32) -> ModelResult<Tensor>;

    /// Discard the last `n` speculative positions after a rejection.
    ///
    /// Requirement on the implementor: after this returns, those `n`
    /// positions must be unreachable to any subsequent read — the next
    /// speculation will write over the same slots without first zeroing or
    /// otherwise invalidating them. The CPU implementor satisfies this for
    /// free (its next `forward_batch`/`draft` overwrites the same cache row
    /// before anything reads it), but that is a fact about the CPU cache's
    /// layout, not a property every implementor gets automatically — a GPU
    /// implementor with different cache/read ordering must not inherit it
    /// uncritically.
    fn rollback(&mut self, n: usize) -> ModelResult<()>;

    /// Remaining room before the context is full, in positions. When this
    /// reaches `0`, [`mtp_generate`] stops cleanly and returns `Ok` with
    /// whatever has been generated so far, rather than attempting one more
    /// step and erroring out of context exhaustion mid-generation.
    fn positions_remaining(&self) -> usize;
}

/// Greedy-equivalent index of the largest logit — how a draft token is picked
/// out of the draft head's logits. Deliberately NOT the sampler: the draft is
/// only a proposal, and running the sampler here would consume its RNG state
/// on a token that may be thrown away, perturbing the verified stream.
///
/// Only the first `vocab` logits are considered (`0` = all of them), so an LM
/// head padded past the vocabulary cannot yield an id no model can embed.
pub(crate) fn argmax_logit(logits: &Tensor, vocab: usize) -> ModelResult<u32> {
    let d = logits.as_f32()?;
    let d = match vocab {
        0 => d,
        n => &d[..n.min(d.len())],
    };
    Ok(d.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0))
}

/// MTP speculative decoding with draft length 1, over any
/// [`SpeculativeBackend`].
///
/// Exactness property: emits the identical token sequence the same `sampler`
/// would emit decoding one token at a time. The MTP head only proposes; a
/// drafted token is emitted only after the MAIN model's own sample at that
/// position turns out to equal it, so draft quality moves
/// [`MtpStats::accepted`] and nothing else. Returns the generated tokens
/// (prompt excluded) and the draft/accept counters.
pub fn mtp_generate<B: SpeculativeBackend + ?Sized>(
    driver: &mut B,
    prompt: &[u32],
    max_tokens: usize,
    eos_token: u32,
    sampler: &mut Sampler,
) -> ModelResult<(Vec<u32>, MtpStats)> {
    if prompt.is_empty() {
        return Err(ModelError::ConfigError("empty prompt".into()));
    }
    // Context for the sampler's repetition penalty — must mirror the plain
    // decode path exactly or outputs diverge. Note it tracks every token the
    // main model committed to, prompt included, and a rejected draft is never
    // pushed here.
    let mut all_tokens = prompt.to_vec();
    let (last_logits, mut hidden) = driver.prefill(prompt)?;
    let mut next = sampler.sample(&last_logits, &all_tokens);

    let mut generated = Vec::new();
    let mut stats = MtpStats::default();

    while generated.len() < max_tokens {
        if next == eos_token {
            generated.push(next);
            break;
        }
        if driver.positions_remaining() == 0 {
            // Context is exhausted: there is no position left for even a
            // single plain step, let alone a two-position verify batch.
            // Stop cleanly with whatever has been generated so far, rather
            // than falling into the `< 2` branch below and having
            // `forward_batch(&[next])` reject with `ContextLengthExceeded`
            // — which would discard every token this run already produced.
            break;
        }
        if driver.positions_remaining() < 2 {
            // No room to speculate (verify needs two positions); finish with
            // plain single-token steps rather than failing the whole run.
            let steps = driver.forward_batch(&[next])?;
            generated.push(next);
            all_tokens.push(next);
            let (l, h) = steps.into_iter().last().ok_or_else(|| {
                ModelError::ConfigError("forward_batch(1 token) returned 0 rows, expected 1".into())
            })?;
            hidden = h;
            next = sampler.sample(&l, &all_tokens);
            continue;
        }

        // Draft t+2 from (hidden@next's predecessor, emb(next)).
        let draft_start = std::time::Instant::now();
        let draft_logits = driver.draft(&hidden, next)?;
        let draft = argmax_logit(&draft_logits, 0)?;
        stats.draft_time += draft_start.elapsed();
        stats.drafted += 1;

        // One main pass over [next, draft] verifies the draft.
        let verify_start = std::time::Instant::now();
        let steps = driver.forward_batch(&[next, draft])?;
        stats.verify_time += verify_start.elapsed();
        if steps.len() != 2 {
            return Err(ModelError::ConfigError(format!(
                "forward_batch(2 tokens) returned {} rows, expected 2",
                steps.len()
            )));
        }
        let mut it = steps.into_iter();
        let (l1, h1) = it.next().ok_or_else(|| {
            ModelError::ConfigError("forward_batch(2 tokens) yielded no first row".into())
        })?;
        let (l2, h2) = it.next().ok_or_else(|| {
            ModelError::ConfigError("forward_batch(2 tokens) yielded no second row".into())
        })?;

        generated.push(next);
        all_tokens.push(next);
        // THE acceptance rule. `verified` is the main model's own sample at
        // the position the draft was predicting; the draft is emitted only if
        // it agrees. Because the emitted token is `verified` either way, the
        // output stream is the main model's regardless of the draft.
        let verified = sampler.sample(&l1, &all_tokens);
        if verified == draft {
            stats.accepted += 1;
            all_tokens.push(draft);
            if generated.len() < max_tokens {
                generated.push(draft);
            }
            if draft == eos_token {
                break;
            }
            hidden = h2;
            next = sampler.sample(&l2, &all_tokens);
        } else {
            // Reject: drop the speculative slot. The draft's position is
            // freed, so the next iteration's draft naturally re-targets the
            // same (now-corrected) position and overwrites the row — no
            // invalidation needed. `verified` becomes the next token, so the
            // rejection costs a position, not a token.
            driver.rollback(1)?;
            hidden = h1;
            next = verified;
        }
    }

    Ok((generated, stats))
}

/// Counters from a V41 DSpark-speculative generation run.
///
/// Mirrors [`MtpStats`] field-for-field (including the timing split, for the
/// same reason: the acceptance rate alone cannot say whether speculation was
/// a net win). `drafted` counts proposed draft tokens — only tokens the
/// driver actually verifies, so a confidence-truncated tail is neither
/// drafted nor accepted.
#[derive(Debug, Clone, Copy, Default)]
pub struct DsparkStats {
    /// Draft tokens proposed (and verified). Always `>= accepted`.
    pub drafted: usize,
    /// Drafts the main model agreed with. Always `<= drafted`.
    pub accepted: usize,
    /// Wall-clock spent in the draft stack (including per-slot argmax picks),
    /// and in main-model verification. The prompt prefill and the
    /// non-speculative fall-back steps are main-model work speculation
    /// neither adds nor avoids, so they count toward neither.
    pub draft_time: std::time::Duration,
    pub verify_time: std::time::Duration,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelConfig;
    use crate::sampling::SamplerConfig;
    use crate::tensor::DType;

    /// A model whose sequence state rollback cannot rewind. Its forward must
    /// never run under speculation.
    struct DeviceKvModel(ModelConfig);
    impl Model for DeviceKvModel {
        fn forward(&self, _tokens: &[u32], _ctx: &mut InferenceContext) -> ModelResult<Tensor> {
            panic!("speculation must refuse before running a device-KV model");
        }
        fn config(&self) -> &ModelConfig {
            &self.0
        }
        fn architecture(&self) -> crate::model::Architecture {
            crate::model::Architecture::Llama
        }
    }

    /// A rewindable model with fixed logits: `favored` gets `high`, every
    /// other token 0. Its forward only advances the context, like a host
    /// KV cache would.
    struct FixedLogits {
        config: ModelConfig,
        favored: usize,
        high: f32,
        /// The token sequence this model's context holds, as a rewindable
        /// cache would: cut back to `ctx.position`, then extended.
        seen: std::sync::Mutex<Vec<u32>>,
    }
    impl FixedLogits {
        fn new(config: &ModelConfig, favored: usize, high: f32, prompt_prefix: &[u32]) -> Self {
            Self {
                config: config.clone(),
                favored,
                high,
                seen: std::sync::Mutex::new(prompt_prefix.to_vec()),
            }
        }
    }
    impl Model for FixedLogits {
        fn forward(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
            let mut seen = self.seen.lock().unwrap();
            seen.truncate(ctx.position);
            seen.extend_from_slice(tokens);
            ctx.position += tokens.len();
            ctx.kv_cache.seq_len = ctx.position;
            let mut logits = vec![0.0f32; self.config.vocab_size];
            logits[self.favored] = self.high;
            Ok(Tensor::from_f32(&logits, vec![self.config.vocab_size])?)
        }
        fn config(&self) -> &ModelConfig {
            &self.config
        }
        fn architecture(&self) -> crate::model::Architecture {
            crate::model::Architecture::Llama
        }
        fn supports_speculative_rollback(&self) -> bool {
            true
        }
    }

    /// After `generate`, the draft context holds every committed token but
    /// the last, whether drafts were all accepted or rejected each round.
    #[test]
    fn draft_context_tracks_the_committed_sequence() {
        let config = ModelConfig {
            max_seq_len: 256,
            vocab_size: 4,
            ..Default::default()
        };
        let backend: std::sync::Arc<dyn crate::backend::Backend> =
            std::sync::Arc::from(crate::backend::default_backend());
        // Identical target: every draft is accepted. Opposed target (the
        // draft's token nearly impossible): every first draft is rejected.
        for (target_favored, target_high) in [(1, 10.0), (2, 30.0)] {
            let prompt = [3u32, 0, 3];
            let prefix = &prompt[..prompt.len() - 1];
            let draft = FixedLogits::new(&config, 1, 10.0, prefix);
            let target = FixedLogits::new(&config, target_favored, target_high, prefix);
            let mut draft_ctx = InferenceContext::new_no_kv(&config, backend.clone());
            let mut target_ctx = InferenceContext::new_no_kv(&config, backend.clone());
            // Both contexts start holding the prompt but its last token.
            draft_ctx.position = prefix.len();
            target_ctx.position = prefix.len();
            let mut ts = Sampler::new(SamplerConfig::greedy(), 4);
            let mut dec = SpeculativeDecoder::new(SpeculativeConfig::default());
            let out = dec
                .generate(
                    &draft,
                    &target,
                    &mut draft_ctx,
                    &mut target_ctx,
                    &mut ts,
                    &prompt,
                    12,
                    u32::MAX,
                )
                .unwrap();
            assert_eq!(out.len(), prompt.len() + 12);
            // The output is exactly the target's own greedy decode, whatever
            // the draft proposed.
            assert!(
                out[prompt.len()..]
                    .iter()
                    .all(|&t| t as usize == target_favored),
                "target favours {target_favored}: {out:?}"
            );
            // Both contexts end holding exactly the output but its last
            // token: a rejected draft left in the draft context, or a draft
            // it never saw, would break this.
            for (name, model, ctx) in [
                ("draft", &draft, &draft_ctx),
                ("target", &target, &target_ctx),
            ] {
                let seen = model.seen.lock().unwrap();
                let held = &seen[..ctx.position];
                assert_eq!(
                    held,
                    &out[..out.len() - 1],
                    "target favours {target_favored}: {name} context drifted"
                );
            }
        }
    }

    /// A draft vocabulary smaller than the target's is accepted; once the
    /// target commits an id the draft cannot embed, the rest is decoded by
    /// the target alone (still exact). A larger draft vocabulary is refused.
    #[test]
    fn draft_vocabulary_may_be_smaller_but_not_larger() {
        let backend: std::sync::Arc<dyn crate::backend::Backend> =
            std::sync::Arc::from(crate::backend::default_backend());
        let small = ModelConfig {
            max_seq_len: 64,
            vocab_size: 3,
            ..Default::default()
        };
        let large = ModelConfig {
            max_seq_len: 64,
            vocab_size: 4,
            ..Default::default()
        };
        let prompt = [0u32, 1];
        let positioned = |config: &ModelConfig| {
            let mut ctx = InferenceContext::new_no_kv(config, backend.clone());
            ctx.position = prompt.len() - 1;
            ctx
        };
        // The target always picks 3, which the 3-token draft cannot embed.
        let draft = FixedLogits::new(&small, 1, 10.0, &prompt[..1]);
        let target = FixedLogits::new(&large, 3, 10.0, &prompt[..1]);
        let mut ts = Sampler::new(SamplerConfig::greedy(), 4);
        let mut dec = SpeculativeDecoder::new(SpeculativeConfig::default());
        let (mut d, mut t) = (positioned(&small), positioned(&large));
        let out = dec
            .generate(
                &draft,
                &target,
                &mut d,
                &mut t,
                &mut ts,
                &prompt,
                6,
                u32::MAX,
            )
            .unwrap();
        assert_eq!(out, [0, 1, 3, 3, 3, 3, 3, 3]);
        assert_eq!(t.position, out.len() - 1);
        // One speculative round, then target-only steps.
        assert_eq!(dec.stats().batches, 1);
        assert_eq!(dec.stats().target_only_tokens, 5);
        assert_eq!(dec.stats().total_tokens, 6);
        // The draft never saw the target-only id.
        assert!(draft.seen.lock().unwrap().iter().all(|&x| x < 3));

        let (mut d, mut t) = (positioned(&large), positioned(&small));
        let err = dec
            .generate(
                &target,
                &draft,
                &mut d,
                &mut t,
                &mut ts,
                &prompt,
                6,
                u32::MAX,
            )
            .unwrap_err();
        assert!(err.to_string().contains("draft token id"), "{err}");

        // A prompt the draft cannot embed is refused up front.
        let (mut d, mut t) = (positioned(&small), positioned(&large));
        let err = dec
            .generate(
                &draft,
                &target,
                &mut d,
                &mut t,
                &mut ts,
                &[3, 1],
                6,
                u32::MAX,
            )
            .unwrap_err();
        assert!(err.to_string().contains("prompt token 3"), "{err}");
    }

    /// Once drafting stops, the target decodes up to its own context length,
    /// not the (shorter) draft's.
    #[test]
    fn target_only_decoding_uses_the_target_context_limit() {
        let backend: std::sync::Arc<dyn crate::backend::Backend> =
            std::sync::Arc::from(crate::backend::default_backend());
        let small = ModelConfig {
            max_seq_len: 4,
            vocab_size: 3,
            ..Default::default()
        };
        let large = ModelConfig {
            max_seq_len: 64,
            vocab_size: 4,
            ..Default::default()
        };
        let prompt = [0u32, 1];
        let draft = FixedLogits::new(&small, 1, 10.0, &prompt[..1]);
        let target = FixedLogits::new(&large, 3, 10.0, &prompt[..1]);
        let mut d = InferenceContext::new_no_kv(&small, backend.clone());
        let mut t = InferenceContext::new_no_kv(&large, backend);
        d.position = 1;
        t.position = 1;
        let mut ts = Sampler::new(SamplerConfig::greedy(), 4);
        let mut dec = SpeculativeDecoder::new(SpeculativeConfig::default());
        let out = dec
            .generate(
                &draft,
                &target,
                &mut d,
                &mut t,
                &mut ts,
                &prompt,
                10,
                u32::MAX,
            )
            .unwrap();
        assert_eq!(out.len(), prompt.len() + 10, "{out:?}");

        // Same with every token inside the draft vocabulary: reaching the
        // draft's context ends drafting, not generation.
        let draft = FixedLogits::new(&small, 1, 10.0, &prompt[..1]);
        let target = FixedLogits::new(&large, 1, 10.0, &prompt[..1]);
        let backend: std::sync::Arc<dyn crate::backend::Backend> =
            std::sync::Arc::from(crate::backend::default_backend());
        let mut d = InferenceContext::new_no_kv(&small, backend.clone());
        let mut t = InferenceContext::new_no_kv(&large, backend);
        d.position = 1;
        t.position = 1;
        let mut dec = SpeculativeDecoder::new(SpeculativeConfig::default());
        let out = dec
            .generate(
                &draft,
                &target,
                &mut d,
                &mut t,
                &mut ts,
                &prompt,
                10,
                u32::MAX,
            )
            .unwrap();
        assert_eq!(out, [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
        assert!(dec.stats().target_only_tokens > 0);
    }

    /// Drafts never use logits past the model's vocabulary (a padded LM
    /// head).
    #[test]
    fn draft_argmax_ignores_padded_logits() {
        let logits = Tensor::from_f32(&[0.1, 0.9, 0.2, 5.0], vec![4]).unwrap();
        assert_eq!(argmax_logit(&logits, 3).unwrap(), 1);
        assert_eq!(argmax_logit(&logits, 8).unwrap(), 3);
        assert_eq!(argmax_logit(&logits, 0).unwrap(), 3);
    }

    /// A committed EOS ends generation on both paths: nothing (no bonus
    /// token, no further round) follows it.
    #[test]
    fn eos_stops_both_speculative_paths() {
        let config = ModelConfig {
            max_seq_len: 256,
            vocab_size: 4,
            ..Default::default()
        };
        let model = FixedLogits::new(&config, 1, 10.0, &[]);
        let backend: std::sync::Arc<dyn crate::backend::Backend> =
            std::sync::Arc::from(crate::backend::default_backend());
        let prompt = [3u32, 0];
        let eos = 1;
        let fresh = || {
            let mut ctx = InferenceContext::new_no_kv(&config, backend.clone());
            ctx.position = prompt.len() - 1;
            ctx
        };
        let mut ts = Sampler::new(SamplerConfig::greedy(), 4);
        let mut dec = SpeculativeDecoder::new(SpeculativeConfig::default());
        let (mut a, mut b) = (fresh(), fresh());
        let out = dec
            .generate(&model, &model, &mut a, &mut b, &mut ts, &prompt, 16, eos)
            .unwrap();
        assert_eq!(out, [3, 0, eos]);
        let mut c = fresh();
        let out = dec
            .generate_self_speculative(&model, &mut c, &mut ts, &prompt, 16, eos, 1)
            .unwrap();
        assert_eq!(out, [3, 0, eos]);
    }

    /// Contexts must hold the prompt but its last token; a fully prefilled
    /// context (or an empty prompt) is refused rather than misaligned.
    #[test]
    fn speculation_checks_the_context_position() {
        let config = ModelConfig {
            max_seq_len: 64,
            vocab_size: 4,
            ..Default::default()
        };
        let model = FixedLogits::new(&config, 1, 10.0, &[]);
        let backend: std::sync::Arc<dyn crate::backend::Backend> =
            std::sync::Arc::from(crate::backend::default_backend());
        let mut ctx = InferenceContext::new_no_kv(&config, backend);
        ctx.position = 3; // the whole 3-token prompt prefilled
        let mut ts = Sampler::new(SamplerConfig::greedy(), 4);
        let mut dec = SpeculativeDecoder::new(SpeculativeConfig::default());
        let err = dec
            .generate_self_speculative(&model, &mut ctx, &mut ts, &[1, 2, 3], 4, 0, 1)
            .unwrap_err();
        assert!(err.to_string().contains("position 2"), "{err}");
        let err = dec
            .generate_self_speculative(&model, &mut ctx, &mut ts, &[], 4, 0, 1)
            .unwrap_err();
        assert!(
            err.to_string().contains("at least one input token"),
            "{err}"
        );
    }

    #[test]
    fn speculation_refuses_models_whose_kv_it_cannot_rewind() {
        let model = DeviceKvModel(ModelConfig {
            max_seq_len: 64,
            vocab_size: 4,
            ..Default::default()
        });
        let backend: std::sync::Arc<dyn crate::backend::Backend> =
            std::sync::Arc::from(crate::backend::default_backend());
        let mut ctx = InferenceContext::new_no_kv(model.config(), backend.clone());
        let mut ctx2 = InferenceContext::new_no_kv(model.config(), backend);
        let mut s2 = Sampler::new(SamplerConfig::greedy(), 4);
        let mut dec = SpeculativeDecoder::new(SpeculativeConfig::default());
        let err = dec
            .generate_self_speculative(&model, &mut ctx, &mut s2, &[1], 4, 0, 1)
            .unwrap_err();
        assert!(err.to_string().contains("cannot use the model"), "{err}");
        let err = dec
            .generate(&model, &model, &mut ctx, &mut ctx2, &mut s2, &[1], 4, 0)
            .unwrap_err();
        assert!(err.to_string().contains("draft"), "{err}");
    }

    /// A minimal [`SpeculativeBackend`] whose only interesting behavior is
    /// a hard position ceiling — `forward_batch`/`prefill` refuse once
    /// `max_positions` would be exceeded, mirroring `forward_capture`'s
    /// `ContextLengthExceeded`. Everything else (logits, hidden) is a fixed
    /// dummy row over a 4-token vocab, since `mtp_generate`'s exhaustion
    /// path under test doesn't care what token gets sampled, only that the
    /// run ends `Ok` with whatever was generated so far.
    struct ExhaustingMockDriver {
        position: usize,
        max_positions: usize,
    }

    impl ExhaustingMockDriver {
        fn dummy_pair() -> (Tensor, Tensor) {
            (
                Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0], vec![4]).unwrap(),
                Tensor::zeros(vec![4], DType::F32),
            )
        }
    }

    impl SpeculativeBackend for ExhaustingMockDriver {
        fn prefill(&mut self, tokens: &[u32]) -> ModelResult<(Tensor, Tensor)> {
            self.position += tokens.len();
            Ok(Self::dummy_pair())
        }

        fn forward_batch(&mut self, tokens: &[u32]) -> ModelResult<Vec<(Tensor, Tensor)>> {
            if self.position + tokens.len() > self.max_positions {
                return Err(ModelError::ConfigError("ContextLengthExceeded".into()));
            }
            self.position += tokens.len();
            Ok((0..tokens.len()).map(|_| Self::dummy_pair()).collect())
        }

        fn draft(&mut self, _hidden: &Tensor, _token: u32) -> ModelResult<Tensor> {
            Ok(Tensor::from_f32(&[0.0, 1.0, 0.0, 0.0], vec![4]).unwrap())
        }

        fn rollback(&mut self, n: usize) -> ModelResult<()> {
            self.position = self.position.saturating_sub(n);
            Ok(())
        }

        fn positions_remaining(&self) -> usize {
            self.max_positions.saturating_sub(self.position)
        }
    }

    /// I3: exhausting the context mid-generation must return `Ok` with
    /// whatever tokens were produced so far, not `Err`. Before the fix,
    /// `positions_remaining() == 0` fell into the `< 2` single-step
    /// fallback, which called `forward_batch(&[next])` — one position past
    /// `max_positions` — discarding every token already generated behind an
    /// `Err`.
    #[test]
    fn mtp_generate_stops_cleanly_at_context_exhaustion() {
        // Prompt fills 2 of 3 positions; only 1 remains, so
        // `positions_remaining()` reaches 0 well before `max_tokens`.
        let mut driver = ExhaustingMockDriver {
            position: 0,
            max_positions: 3,
        };
        let prompt = [0u32, 0u32];
        let mut sampler = Sampler::new(SamplerConfig::greedy(), 4);

        let result = mtp_generate(&mut driver, &prompt, 50, u32::MAX, &mut sampler);

        let (tokens, _stats) = result
            .expect("context exhaustion must return Ok with tokens generated so far, not Err");
        assert!(
            !tokens.is_empty(),
            "at least the single remaining position's token must have been generated"
        );
    }

    #[test]
    fn test_speculative_config_default() {
        let config = SpeculativeConfig::default();
        assert_eq!(config.num_speculative, 4);
        assert!(matches!(config.mode, SpeculativeMode::DraftModel));
    }

    #[test]
    fn test_self_speculative_config() {
        let config = SpeculativeConfig {
            num_speculative: 3,
            mode: SpeculativeMode::SelfSpeculative { draft_layers: 8 },
        };
        match config.mode {
            SpeculativeMode::SelfSpeculative { draft_layers } => assert_eq!(draft_layers, 8),
            _ => panic!("Expected SelfSpeculative mode"),
        }
    }

    #[test]
    fn test_speculative_stats() {
        let stats = SpeculativeStats {
            total_tokens: 100,
            accepted_tokens: 75,
            rejected_tokens: 25,
            batches: 20,
            target_only_tokens: 0,
        };

        assert!((stats.acceptance_rate() - 0.75).abs() < 0.01);
        assert!((stats.avg_accepted_per_batch() - 3.75).abs() < 0.01);
    }

    #[test]
    fn test_speculative_decoder_creation() {
        let config = SpeculativeConfig {
            num_speculative: 6,
            mode: SpeculativeMode::DraftModel,
        };
        let decoder = SpeculativeDecoder::new(config);
        assert_eq!(decoder.stats().total_tokens, 0);
    }
}
