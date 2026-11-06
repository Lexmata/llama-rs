//! Token sampling strategies for text generation
//!
//! This module provides various sampling strategies for selecting the next token
//! during text generation, including temperature, top-k, top-p (nucleus), and more.

pub mod grammar;

use rand::prelude::*;
use rand::rngs::StdRng;

use crate::tensor::Tensor;

pub use grammar::{GbnfGrammar, Grammar, GrammarSampler, JsonGrammar, RegexGrammar};

/// Mirostat sampling configuration
#[derive(Debug, Clone, Copy)]
pub struct MirostatConfig {
    /// Target surprise value (tau) - higher = more random
    pub tau: f32,
    /// Learning rate (eta)
    pub eta: f32,
    /// Mirostat version (1 or 2)
    pub version: u8,
}

impl Default for MirostatConfig {
    fn default() -> Self {
        Self {
            tau: 5.0,
            eta: 0.1,
            version: 2,
        }
    }
}

/// Sampler configuration
#[derive(Debug, Clone)]
pub struct SamplerConfig {
    /// Temperature for softmax scaling (higher = more random)
    pub temperature: f32,
    /// Top-K: only consider the K most likely tokens
    pub top_k: usize,
    /// Top-P (nucleus): only consider tokens with cumulative probability <= p
    pub top_p: f32,
    /// Min-P: only consider tokens with probability >= min_p * max_prob
    pub min_p: f32,
    /// Typical-P sampling
    pub typical_p: f32,
    /// Repetition penalty
    pub repeat_penalty: f32,
    /// Window size for repetition penalty
    pub repeat_window: usize,
    /// Frequency penalty
    pub frequency_penalty: f32,
    /// Presence penalty
    pub presence_penalty: f32,
    /// Random seed (None for random)
    pub seed: Option<u64>,
    /// Mirostat sampling (overrides other sampling methods if set)
    pub mirostat: Option<MirostatConfig>,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            typical_p: 1.0,
            repeat_penalty: 1.1,
            repeat_window: 64,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: None,
            mirostat: None,
        }
    }
}

impl SamplerConfig {
    /// Whether sampling with this config is deterministic argmax
    /// (temperature 0, or top-k 1, with Mirostat off), as `Sampler::sample`
    /// treats it.
    pub fn is_greedy(&self) -> bool {
        self.mirostat.is_none() && (self.temperature == 0.0 || self.top_k == 1)
    }

    /// Create a greedy sampling config (always picks most likely token)
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            typical_p: 1.0,
            repeat_penalty: 1.0,
            repeat_window: 0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: None,
            mirostat: None,
        }
    }

    /// Create a creative sampling config
    pub fn creative() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0, // Disabled
            top_p: 0.9,
            min_p: 0.05,
            typical_p: 1.0,
            repeat_penalty: 1.2,
            repeat_window: 64,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: None,
            mirostat: None,
        }
    }

    /// Create a Mirostat v2 sampling config
    pub fn mirostat_v2(tau: f32, eta: f32) -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            typical_p: 1.0,
            repeat_penalty: 1.0,
            repeat_window: 0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: None,
            mirostat: Some(MirostatConfig {
                tau,
                eta,
                version: 2,
            }),
        }
    }
}

/// Token sampler for text generation
pub struct Sampler {
    config: SamplerConfig,
    rng: StdRng,
    /// Token frequency counts for repetition penalty
    token_counts: Vec<u32>,
    /// Mirostat mu (adaptive parameter)
    mirostat_mu: f32,
    /// Scratch for the repetition penalty: marks the ids already penalized
    /// this step (cleared again after), so each distinct id is penalized
    /// once without a per-step allocation.
    repeat_seen: Vec<bool>,
}

/// Index of the largest value, ignoring NaN (a NaN never wins, so one bad
/// logit cannot steer the pick). On a tie the FIRST maximum wins, matching
/// `torch.argmax` and the HF references parity tests compare against.
/// `None` for an empty slice or all-NaN input. The one argmax shared by greedy
/// sampling, speculative and MTP drafts, the bench loop and parity tests.
pub fn argmax(values: &[f32]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, &v) in values.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if best.is_none_or(|b| v > values[b]) {
            best = Some(i);
        }
    }
    best
}

/// The accepted frequency/presence penalty range (OpenAI's documented
/// [-2, 2]): every request path refuses a value outside it.
pub const PENALTY_RANGE: std::ops::RangeInclusive<f32> = -2.0..=2.0;

/// The one set of request sampling rules, shared by every path (the OpenAI
/// and Anthropic handlers, the cluster gateway and its worker): `temperature`
/// finite and >= 0 (0 = greedy), `top_p` finite and in (0, 1], the frequency
/// and presence penalties in [`PENALTY_RANGE`]. `Err` names the rule broken.
pub fn validate_sampling(
    temperature: f32,
    top_p: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
) -> Result<(), &'static str> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err("temperature must be finite and >= 0");
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err("top_p must be finite and in (0, 1]");
    }
    if !PENALTY_RANGE.contains(&frequency_penalty) || !PENALTY_RANGE.contains(&presence_penalty) {
        return Err("frequency_penalty and presence_penalty must be in [-2, 2]");
    }
    Ok(())
}

/// A penalized logit, kept finite: a huge penalty (or count) can overflow
/// the arithmetic to +/-inf or NaN, after the sampler's +inf and all-masked
/// checks have run, which would turn the softmax into NaN and the draw into a
/// fixed (possibly grammar-masked) id. Clamped to the finite range, a
/// penalized token stays a live candidate and a masked one stays masked.
fn penalized(logit: f32) -> f32 {
    if logit.is_nan() {
        f32::MIN
    } else {
        logit.clamp(f32::MIN, f32::MAX)
    }
}

/// One multinomial draw: the first candidate whose cumulative probability
/// passes `r` (uniform in `[0, 1)`). Float rounding can leave the final
/// cumulative sum just under `r`; the draw then falls back to the last
/// candidate with nonzero probability, never a masked (-inf, probability 0)
/// or padded id. `None` only when no candidate has any probability.
fn multinomial_draw(r: f32, candidates: impl Iterator<Item = (usize, f32)>) -> Option<usize> {
    let mut cumsum = 0.0f32;
    let mut last_live = None;
    for (i, p) in candidates {
        if p > 0.0 {
            last_live = Some(i);
        }
        cumsum += p;
        if r < cumsum {
            return Some(i);
        }
    }
    last_live
}

impl Sampler {
    /// Create a new sampler
    pub fn new(config: SamplerConfig, vocab_size: usize) -> Self {
        let rng = match config.seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_rng(&mut rand::rng()),
        };

        // Initialize mirostat mu based on tau
        let mirostat_mu = config
            .mirostat
            .as_ref()
            .map(|m| m.tau * 2.0)
            .unwrap_or(10.0);

        Self {
            config,
            rng,
            token_counts: vec![0; vocab_size],
            mirostat_mu,
            repeat_seen: Vec::new(),
        }
    }

    /// Reset the sampler state
    pub fn reset(&mut self) {
        self.token_counts.fill(0);
        // Reset mirostat mu
        if let Some(ref mirostat) = self.config.mirostat {
            self.mirostat_mu = mirostat.tau * 2.0;
        }
    }

    /// Sample next token from logits
    ///
    /// # Arguments
    /// * `logits` - Logits tensor `[vocab_size]`
    /// * `recent_tokens` - Recently generated tokens for repetition penalty
    ///
    /// # Returns
    /// Selected token ID
    pub fn sample(&mut self, logits: &Tensor, recent_tokens: &[u32]) -> u32 {
        let logits_data = logits.as_f32().expect("Logits must be F32");
        let vocab_size = logits_data.len();
        // Nothing to choose from (a degenerate head): token 0 rather than an
        // underflowing index, and say so. It is counted like any pick, so a
        // caller's `forget` stays balanced.
        if vocab_size == 0 {
            tracing::error!("Sampler::sample got an empty logits row; returning token 0");
            self.count_token(0);
            return 0;
        }

        // Debug: show top 5 tokens before sampling
        // let mut top5: Vec<(usize, f32)> = logits_data.iter().cloned().enumerate().collect();
        // top5.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        // eprintln!("Top 5 logits: {:?}", &top5[..5.min(top5.len())]);

        // Copy logits to work with, NaN-safe for every path (a NaN can never
        // be picked), noting +inf entries in the same pass.
        let mut first_inf = None;
        let mut inf_count = 0usize;
        // Whether any logit is usable (not NaN, not -inf), tracked in this
        // one pass rather than a second scan of the vocabulary.
        let mut any_live = false;
        let mut probs: Vec<f32> = logits_data
            .iter()
            .enumerate()
            .map(|(i, &l)| {
                if l.is_nan() {
                    f32::NEG_INFINITY
                } else {
                    if l == f32::INFINITY {
                        first_inf.get_or_insert(i);
                        inf_count += 1;
                    }
                    if l != f32::NEG_INFINITY {
                        any_live = true;
                    }
                    l
                }
            })
            .collect();
        // A +inf logit (fp16 overflow) outranks every finite one under any
        // temperature or penalty, and no transform can keep it finite (any
        // scale-up turns a clamped value back into +inf and the softmax into
        // NaN). So pick among the +inf entries directly: the first for
        // greedy, uniformly otherwise.
        if let Some(first) = first_inf {
            let token = if self.config.is_greedy() || inf_count == 1 {
                first
            } else {
                let nth = self.rng.random_range(0..inf_count);
                probs
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| **l == f32::INFINITY)
                    .nth(nth)
                    .map_or(first, |(i, _)| i)
            };
            if let Some(mirostat) = self.config.mirostat {
                // Keep the controller stepping: the pick had probability
                // 1/inf_count, so its surprise is log2(inf_count).
                self.step_mirostat(&mirostat, (inf_count as f32).log2());
            }
            self.count_token(token);
            return token as u32;
        }
        // A row with no usable logit at all (a degenerate model output, e.g.
        // all NaN) becomes uniform. A grammar-masked row never gets here:
        // the grammar callers stop on an empty mask, and a mask whose allowed
        // logits are all NaN/-inf makes them uniform itself
        // (`GrammarSampler::apply_mask_into`), so no forbidden id is drawn.
        if !any_live {
            probs.fill(0.0);
        }

        // Apply repetition penalty
        if self.config.repeat_penalty != 1.0 {
            self.apply_repetition_penalty(&mut probs, recent_tokens);
        }

        // Apply frequency and presence penalties
        if self.config.frequency_penalty != 0.0 || self.config.presence_penalty != 0.0 {
            self.apply_frequency_presence_penalty(&mut probs);
        }

        // Check if Mirostat is enabled
        if let Some(mirostat) = self.config.mirostat {
            return self.sample_mirostat(&mut probs, mirostat);
        }

        // A temperature so small that 1/T overflows is greedy in the limit
        // (and would turn the scaled softmax into NaN): treat it as greedy.
        let inv_temp = if self.config.temperature > 0.0 {
            1.0 / self.config.temperature
        } else {
            1.0
        };
        // Greedy decoding: argmax is invariant under temperature scaling and
        // softmax (both monotonic), so pick straight from the penalized logits
        // and skip those transforms entirely.
        if self.config.is_greedy() || !inv_temp.is_finite() {
            let token = argmax(&probs).unwrap_or(0);
            // Count it like every other path, so frequency/presence
            // penalties build up under greedy decoding too.
            self.count_token(token);
            return token as u32;
        }

        // Temperature and softmax together: the max is subtracted *before*
        // scaling, so every scaled value is <= 0 and a tiny temperature can
        // only push a logit toward -inf (probability 0), never overflow it
        // to +inf (which made the softmax NaN). Same distribution as scaling
        // first: softmax is shift-invariant.
        // A masked (-inf) logit is probability 0 before any scaling: an
        // infinite temperature (inv_temp 0) would otherwise make it
        // `-inf * 0 = NaN`. That limit is uniform over the live candidates.
        let max_logit = probs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for p in &mut probs {
            let shifted = *p - max_logit;
            *p = if shifted == f32::NEG_INFINITY {
                0.0
            } else {
                (shifted * inv_temp).exp()
            };
            sum += *p;
        }
        for p in &mut probs {
            *p /= sum;
        }

        // No rank-dependent filter is active, so the candidate set is the
        // whole vocabulary and its order is irrelevant to a multinomial draw.
        // Sample straight from `probs` rather than sorting every entry --
        // an unbounded `top_k` on a 150k vocabulary is an O(V log V) sort on
        // the per-token hot path, which is what the Anthropic endpoint asks
        // for when a client sends neither `top_k` nor `top_p`.
        let ranked_filter = (self.config.top_k > 0 && self.config.top_k < vocab_size)
            || self.config.min_p > 0.0
            || self.config.top_p < 1.0;
        if !ranked_filter {
            let r: f32 = self.rng.random::<f32>();
            let chosen =
                multinomial_draw(r, probs.iter().copied().enumerate()).unwrap_or(vocab_size - 1);
            self.count_token(chosen);
            return chosen as u32;
        }

        // Create sorted indices by probability. When top-k bounds the
        // candidate set, partition the k largest with select_nth_unstable
        // and fully sort only that prefix — downstream min-p/top-p filters
        // combined with the top-k truncation below never keep anything past
        // the first top_k entries, so the tail's order is irrelevant.
        let mut indices: Vec<usize> = (0..vocab_size).collect();
        let by_prob_desc = |a: &usize, b: &usize| {
            probs[*b]
                .partial_cmp(&probs[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
        };
        let top_k = self.config.top_k;
        if top_k > 0 && top_k < vocab_size {
            indices.select_nth_unstable_by(top_k - 1, by_prob_desc);
            indices[..top_k].sort_by(by_prob_desc);
        } else {
            indices.sort_by(by_prob_desc);
        }

        // Apply min-p filtering
        if self.config.min_p > 0.0 {
            let threshold = probs[indices[0]] * self.config.min_p;
            let cutoff = indices
                .iter()
                .position(|&i| probs[i] < threshold)
                .unwrap_or(vocab_size);
            // `cutoff == 0` means even the top token is below the threshold,
            // which makes the whole set ineligible. Keeping everything is the
            // deliberate choice there — truncating would leave nothing to
            // sample from. This guard reads like the top-p one below but is
            // NOT the same situation; see the comment there.
            if cutoff > 0 {
                indices.truncate(cutoff);
            }
        }

        // Apply top-k filtering
        if self.config.top_k > 0 && self.config.top_k < indices.len() {
            indices.truncate(self.config.top_k);
        }

        // Apply top-p (nucleus) filtering
        if self.config.top_p < 1.0 {
            let mut cumsum = 0.0f32;
            let cutoff = indices
                .iter()
                .position(|&i| {
                    cumsum += probs[i];
                    cumsum > self.config.top_p
                })
                .unwrap_or(indices.len());
            // Unconditional, unlike the min-p guard above. `cutoff == 0` here
            // means the single most likely token already carries more than
            // `top_p` of the mass, so the nucleus is exactly that one token —
            // the case top-p exists to handle. Gating on `cutoff > 0` skipped
            // truncation entirely there, leaving `top_k` candidates (40 by
            // default, the whole vocabulary when `top_k == 0`).
            indices.truncate((cutoff + 1).min(indices.len())); // include the token that crossed
        }

        // Renormalize probabilities over filtered tokens
        let filtered_sum: f32 = indices.iter().map(|&i| probs[i]).sum();
        for &i in &indices {
            probs[i] /= filtered_sum;
        }

        // Sample from filtered distribution
        let r: f32 = self.rng.random::<f32>();
        let token_id = multinomial_draw(r, indices.iter().map(|&i| (i, probs[i])))
            .unwrap_or(*indices.last().unwrap());
        self.count_token(token_id);
        token_id as u32
    }

    /// Mirostat v1's candidate count `k`, derived from the distribution's own
    /// Zipf slope (Basu et al., ICLR 2021).
    ///
    /// The paper estimates the Zipf exponent `s` by least-squares fitting
    /// `ln(p_i / p_{i+1})` against `ln((i+1) / i)` over the head of the sorted
    /// distribution, then solves for the truncation size that yields the
    /// target surprise `mu`:
    ///
    /// ```text
    /// eps = s - 1
    /// k   = (eps * 2^mu / (1 - N^-eps))^(1/s)
    /// ```
    ///
    /// `logits` must already hold normalized probabilities, and
    /// `sorted_indices` must index them in descending order.
    ///
    /// Falls back to the full vocabulary whenever the fit is degenerate — a
    /// flat or near-flat distribution gives `s <= 1`, where the closed form
    /// has no meaningful solution. Truncating on a bad fit would silently
    /// distort the distribution; keeping everything just costs the adaptive
    /// narrowing for that step, and `mu` still updates from the draw.
    fn mirostat_v1_candidates(&self, probs: &[f32], sorted_indices: &[usize]) -> usize {
        let vocab_size = probs.len();
        // The paper fits over the head of the distribution (m = 100); the tail
        // is where quantization noise and near-zero probabilities live.
        let m = 100.min(vocab_size.saturating_sub(1));
        let (mut num, mut den) = (0.0f32, 0.0f32);
        for i in 0..m {
            let (p_i, p_next) = (probs[sorted_indices[i]], probs[sorted_indices[i + 1]]);
            // A zero probability makes the log ratio infinite; the fit is over
            // by that rank anyway.
            if p_i <= 0.0 || p_next <= 0.0 {
                break;
            }
            let t = ((i + 2) as f32 / (i + 1) as f32).ln();
            let b = (p_i / p_next).ln();
            num += b * t;
            den += t * t;
        }
        if den <= 0.0 {
            return vocab_size;
        }
        let s = num / den;
        let eps = s - 1.0;
        // s <= 1 means the tail decays no faster than 1/rank, where the
        // closed form below diverges (and `1 - N^-eps` flips sign).
        if s <= 1.0 || eps <= 0.0 {
            return vocab_size;
        }
        let n = vocab_size as f32;
        let k = (eps * 2.0f32.powf(self.mirostat_mu) / (1.0 - n.powf(-eps))).powf(1.0 / s);
        if !k.is_finite() {
            return vocab_size;
        }
        (k.round() as usize).clamp(1, vocab_size)
    }

    /// Mirostat sampling algorithm
    ///
    /// Mirostat dynamically adjusts the sampling to target a specific "surprise" level.
    fn sample_mirostat(&mut self, logits: &mut [f32], config: MirostatConfig) -> u32 {
        let vocab_size = logits.len();

        // Convert logits to probabilities
        let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for p in logits.iter_mut() {
            *p = (*p - max_logit).exp();
            sum += *p;
        }
        for p in logits.iter_mut() {
            *p /= sum;
        }

        // Sort tokens by probability (descending)
        let mut sorted_indices: Vec<usize> = (0..vocab_size).collect();
        sorted_indices.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));

        let token_id = if config.version == 1 {
            // Mirostat v1 picks `k` from the distribution's own Zipf slope so
            // that sampling from the top `k` yields the target surprise `mu`
            // (Basu et al., "Mirostat: A Neural Text Decoding Algorithm that
            // Directly Controls Perplexity", ICLR 2021).
            //
            // This previously computed `k = 2^mu * vocab_size`, which cannot
            // truncate anything: `mu` is clamped to `[0, 20]`, so `2^mu >= 1`
            // and the product always saturates at `vocab_size`. v1 therefore
            // degenerated to plain multinomial sampling over the full
            // vocabulary and `mu` never influenced a single draw.
            let n = self.mirostat_v1_candidates(logits, &sorted_indices);

            // Truncate to top n candidates
            let candidates = &sorted_indices[..n];

            // Renormalize and sample
            let filtered_sum: f32 = candidates.iter().map(|&i| logits[i]).sum();
            let r: f32 = self.rng.random::<f32>() * filtered_sum;
            let mut cumsum = 0.0f32;
            let mut selected = candidates[0];
            for &i in candidates {
                cumsum += logits[i];
                if cumsum > r {
                    selected = i;
                    break;
                }
            }
            selected
        } else {
            // Mirostat v2: uses mu to truncate based on surprise
            // Find the truncation point where -log2(p) > mu
            let mu = self.mirostat_mu;

            let mut truncation_idx = vocab_size;
            for (rank, &i) in sorted_indices.iter().enumerate() {
                let surprise = -logits[i].log2();
                if surprise > mu {
                    truncation_idx = rank.max(1);
                    break;
                }
            }

            // Sample from truncated distribution
            let candidates = &sorted_indices[..truncation_idx];
            let filtered_sum: f32 = candidates.iter().map(|&i| logits[i]).sum();
            let r: f32 = self.rng.random::<f32>() * filtered_sum;
            let mut cumsum = 0.0f32;
            let mut selected = candidates[0];
            for &i in candidates {
                cumsum += logits[i];
                if cumsum > r {
                    selected = i;
                    break;
                }
            }
            selected
        };

        // Update mu based on the surprise of the selected token
        let selected_prob = logits[token_id];
        let surprise = -selected_prob.log2();
        self.step_mirostat(&config, surprise);

        self.count_token(token_id);
        token_id as u32
    }

    /// Apply repetition penalty to logits
    fn apply_repetition_penalty(&mut self, logits: &mut [f32], recent_tokens: &[u32]) {
        let window = if self.config.repeat_window > 0 {
            recent_tokens.len().min(self.config.repeat_window)
        } else {
            recent_tokens.len()
        };

        let start = recent_tokens.len().saturating_sub(window);
        let recent = &recent_tokens[start..];
        if self.repeat_seen.len() < logits.len() {
            self.repeat_seen.resize(logits.len(), false);
        }
        // Each distinct id in the window is penalized once, however often it
        // occurs (a token seen 20 times is scaled by the penalty, not by its
        // 20th power).
        for &token_id in recent {
            let idx = token_id as usize;
            if idx >= logits.len() || self.repeat_seen[idx] {
                continue;
            }
            self.repeat_seen[idx] = true;
            // Only a finite logit is penalized, and it stays finite (see
            // `penalized`): a masked -inf is never turned into NaN.
            if logits[idx].is_finite() {
                let l = logits[idx];
                logits[idx] = penalized(if l > 0.0 {
                    l / self.config.repeat_penalty
                } else {
                    l * self.config.repeat_penalty
                });
            }
        }
        // Clear only the marks this step set.
        for &token_id in recent {
            if let Some(seen) = self.repeat_seen.get_mut(token_id as usize) {
                *seen = false;
            }
        }
    }

    /// One Mirostat controller step: move `mu` toward the target surprise
    /// `tau` by `eta`, clamped to reasonable bounds. The only place the
    /// update rule lives.
    fn step_mirostat(&mut self, config: &MirostatConfig, surprise: f32) {
        self.mirostat_mu -= config.eta * (surprise - config.tau);
        self.mirostat_mu = self.mirostat_mu.clamp(0.0, 20.0);
    }

    /// Undo the frequency/presence count of a sampled token that was not
    /// committed to the sequence (an end-of-turn EOS the caller drops), so it
    /// does not carry a penalty into later turns. Only the count is undone:
    /// the RNG draw and any Mirostat `mu` update of that sample remain.
    pub fn forget(&mut self, token: u32) {
        if let Some(count) = self.token_counts.get_mut(token as usize) {
            *count = count.saturating_sub(1);
        }
    }

    /// Count a sampled token for the frequency/presence penalties. The
    /// counts grow to fit: logits may be wider than the `vocab_size` the
    /// sampler was built with (an LM head padded past metadata that is
    /// stale or defaulted), and every logit stays sampleable.
    fn count_token(&mut self, token: usize) {
        if token >= self.token_counts.len() {
            self.token_counts.resize(token + 1, 0);
        }
        self.token_counts[token] += 1;
    }

    /// Apply frequency and presence penalties
    fn apply_frequency_presence_penalty(&self, logits: &mut [f32]) {
        // Counts may cover more ids than these logits (a narrower head);
        // only penalise the ids present.
        for (logit, &count) in logits.iter_mut().zip(self.token_counts.iter()) {
            // A masked (-inf) logit stays masked; a finite one stays finite
            // (see `penalized`), whatever the penalty and count.
            if count > 0 && logit.is_finite() {
                // Frequency penalty scales with the count; presence is constant.
                *logit = penalized(
                    *logit
                        - self.config.frequency_penalty * count as f32
                        - self.config.presence_penalty,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A temperature tiny enough to overflow the scaled logits (or 1/T
    /// itself) never turns the softmax into NaN: the draw stays on the top
    /// logit, never the last (padded or masked) id.
    #[test]
    fn a_tiny_temperature_never_overflows_the_softmax() {
        for temperature in [1e-38f32, 1e-45] {
            let mut s = Sampler::new(
                SamplerConfig {
                    temperature,
                    top_k: 0,
                    top_p: 1.0,
                    ..Default::default()
                },
                4,
            );
            let logits = Tensor::from_f32(&[5.0, 9.0, 1.0, f32::NEG_INFINITY], vec![4]).unwrap();
            for _ in 0..8 {
                assert_eq!(s.sample(&logits, &[]), 1, "temperature {temperature}");
            }
        }
    }

    /// An infinite temperature samples uniformly over the live candidates:
    /// a masked (-inf) logit stays probability 0, never `-inf * 0 = NaN`.
    #[test]
    fn an_infinite_temperature_never_draws_a_masked_id() {
        let mut s = Sampler::new(
            SamplerConfig {
                temperature: f32::INFINITY,
                top_k: 0,
                top_p: 1.0,
                ..Default::default()
            },
            4,
        );
        let logits =
            Tensor::from_f32(&[1.0, f32::NEG_INFINITY, 2.0, f32::NEG_INFINITY], vec![4]).unwrap();
        for _ in 0..64 {
            let id = s.sample(&logits, &[]);
            assert!(id == 0 || id == 2, "drew masked id {id}");
        }
    }

    /// A huge penalty never overflows a logit to +/-inf or NaN: an allowed
    /// (finite) token stays a candidate and a masked (-inf) one stays masked.
    #[test]
    fn huge_penalties_keep_logits_finite_and_masks_intact() {
        let mut s = Sampler::new(
            SamplerConfig {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                frequency_penalty: -3e38,
                presence_penalty: 0.0,
                ..Default::default()
            },
            3,
        );
        s.count_token(0);
        s.count_token(0);
        s.count_token(2);
        let logits = Tensor::from_f32(&[1.0, 2.0, f32::NEG_INFINITY], vec![3]).unwrap();
        for _ in 0..16 {
            let id = s.sample(&logits, &[]);
            assert!(id != 2, "drew the masked id");
        }
    }

    /// The repetition penalty scales each distinct id in the window once,
    /// however many times it occurs there.
    #[test]
    fn repetition_penalty_applies_once_per_distinct_id() {
        let mut s = Sampler::new(
            SamplerConfig {
                repeat_penalty: 2.0,
                ..Default::default()
            },
            3,
        );
        let mut logits = vec![4.0f32, -4.0, 1.0];
        s.apply_repetition_penalty(&mut logits, &[0, 0, 0, 1, 1]);
        assert_eq!(logits, vec![2.0, -8.0, 1.0]);
        // The scratch marks are cleared for the next step.
        let mut again = vec![4.0f32, -4.0, 1.0];
        s.apply_repetition_penalty(&mut again, &[0]);
        assert_eq!(again, vec![2.0, -4.0, 1.0]);
    }

    /// A draw past the rounded total falls back to the last live candidate,
    /// never a zero-probability (masked or padded) id after it.
    #[test]
    fn multinomial_fallback_is_the_last_live_candidate() {
        let probs = [0.3f32, 0.69, 0.0, 0.0];
        assert_eq!(
            multinomial_draw(0.1, probs.iter().copied().enumerate()),
            Some(0)
        );
        assert_eq!(
            multinomial_draw(0.5, probs.iter().copied().enumerate()),
            Some(1)
        );
        // r beyond the cumulative sum (0.99): never id 2 or 3.
        assert_eq!(
            multinomial_draw(0.995, probs.iter().copied().enumerate()),
            Some(1)
        );
        assert_eq!(multinomial_draw(0.5, [(0, 0.0f32)].into_iter()), None);
    }

    /// Non-finite logits never panic or pick garbage on any path: NaN is
    /// never chosen, +inf wins, and a row with no usable logit is uniform.
    #[test]
    fn non_finite_logits_are_safe_on_every_path() {
        let nan_and_inf = Tensor::from_f32(&[0.5, f32::NAN, f32::INFINITY, 1.0], vec![4]).unwrap();
        let unusable = Tensor::from_f32(&[f32::NAN, f32::NEG_INFINITY, f32::NAN], vec![3]).unwrap();
        let configs = [
            SamplerConfig::greedy(),
            SamplerConfig::creative(),
            SamplerConfig {
                top_k: 0,
                top_p: 1.0,
                ..SamplerConfig::creative()
            },
            SamplerConfig::mirostat_v2(5.0, 0.1),
            SamplerConfig {
                temperature: 0.7,
                repeat_penalty: 0.9,
                ..SamplerConfig::creative()
            },
        ];
        for config in configs {
            let mut sampler = Sampler::new(config.clone(), 4);
            for _ in 0..10 {
                assert_eq!(sampler.sample(&nan_and_inf, &[]), 2, "{config:?}");
            }
            let mut sampler = Sampler::new(config.clone(), 3);
            for _ in 0..10 {
                assert!(sampler.sample(&unusable, &[]) < 3, "{config:?}");
            }
        }
    }

    /// `argmax` ignores NaN; `forget` undoes a count.
    #[test]
    fn argmax_ignores_nan_and_forget_undoes_a_count() {
        assert_eq!(argmax(&[1.0, f32::NAN, 0.5]), Some(0));
        assert_eq!(argmax(&[f32::NAN, 0.5, 2.0]), Some(2));
        assert_eq!(argmax(&[f32::NAN]), None);
        assert_eq!(argmax(&[3.0, 1.0, 3.0]), Some(0), "first maximum on a tie");
        assert_eq!(argmax(&[]), None);
        let logits = Tensor::from_f32(&[1.0, 0.9], vec![2]).unwrap();
        let mut greedy = Sampler::new(
            SamplerConfig {
                frequency_penalty: 0.5,
                ..SamplerConfig::greedy()
            },
            2,
        );
        assert_eq!(greedy.sample(&logits, &[]), 0);
        greedy.forget(0);
        assert_eq!(
            greedy.sample(&logits, &[]),
            0,
            "the forgotten pick carries no penalty"
        );
    }

    /// Greedy decoding counts its picks, so a frequency penalty moves it off
    /// a token it keeps choosing; an empty logits row yields token 0.
    #[test]
    fn greedy_counts_tokens_for_penalties_and_tolerates_empty_logits() {
        let logits = Tensor::from_f32(&[1.0, 0.9, 0.0], vec![3]).unwrap();
        let mut greedy = Sampler::new(
            SamplerConfig {
                frequency_penalty: 0.5,
                ..SamplerConfig::greedy()
            },
            3,
        );
        assert_eq!(greedy.sample(&logits, &[]), 0);
        // Token 0 is now penalised by 0.5, below token 1.
        assert_eq!(greedy.sample(&logits, &[]), 1);
        let empty = Tensor::from_f32(&[], vec![0]).unwrap();
        assert_eq!(greedy.sample(&empty, &[]), 0);
    }

    /// Logits wider than the sampler's `vocab_size` (padded head, stale
    /// metadata) stay sampleable and never index the counts out of bounds,
    /// and narrower logits never index the penalties out of bounds.
    #[test]
    fn logits_wider_or_narrower_than_the_vocabulary_are_safe() {
        let wide = Tensor::from_f32(&[0.1, 2.0, 0.3, 50.0, 60.0], vec![5]).unwrap();
        let mut greedy = Sampler::new(SamplerConfig::greedy(), 3);
        assert_eq!(greedy.sample(&wide, &[]), 4);
        let mut creative = Sampler::new(
            SamplerConfig {
                frequency_penalty: 0.5,
                presence_penalty: 0.5,
                ..SamplerConfig::creative()
            },
            3,
        );
        for _ in 0..20 {
            assert!(creative.sample(&wide, &[]) < 5);
        }
        let narrow = Tensor::from_f32(&[1.0, 0.5], vec![2]).unwrap();
        for _ in 0..5 {
            assert!(creative.sample(&narrow, &[]) < 2);
        }
        let mut empty = Sampler::new(SamplerConfig::creative(), 0);
        assert!(empty.sample(&wide, &[]) < 5);
    }

    #[test]
    fn test_default_config() {
        let config = SamplerConfig::default();
        assert_eq!(config.temperature, 0.8);
        assert_eq!(config.top_k, 40);
        assert!((config.top_p - 0.95).abs() < 0.001);
    }

    #[test]
    fn test_greedy_config() {
        let config = SamplerConfig::greedy();
        assert_eq!(config.temperature, 0.0);
        assert_eq!(config.top_k, 1);
    }

    #[test]
    fn test_greedy_sampling() {
        let config = SamplerConfig::greedy();
        let mut sampler = Sampler::new(config, 10);

        // Create logits where token 5 has highest probability
        let logits_data = vec![0.0, 0.1, 0.2, 0.3, 0.4, 1.0, 0.2, 0.1, 0.0, -0.1];
        let logits = Tensor::from_f32(&logits_data, vec![10]).unwrap();

        let token = sampler.sample(&logits, &[]);
        assert_eq!(token, 5);
    }

    #[test]
    fn test_sampler_reset() {
        let config = SamplerConfig::default();
        let mut sampler = Sampler::new(config, 10);

        sampler.token_counts[5] = 10;
        sampler.reset();

        assert_eq!(sampler.token_counts[5], 0);
    }

    /// Builds logits whose softmax is exactly `probs` (at temperature 1.0).
    fn logits_for(probs: &[f32]) -> Tensor {
        let data: Vec<f32> = probs.iter().map(|p| p.ln()).collect();
        let n = data.len();
        Tensor::from_f32(&data, vec![n]).unwrap()
    }

    fn nucleus_config(top_p: f32) -> SamplerConfig {
        SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p,
            min_p: 0.0,
            typical_p: 1.0,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: Some(0xC0FFEE),
            ..SamplerConfig::default()
        }
    }

    /// Regression: top-p used to be skipped entirely whenever the most likely
    /// token already carried more than `top_p` of the mass. `position()`
    /// returned `Some(0)`, the `cutoff > 0` guard failed, and nothing
    /// truncated — so the nucleus silently became the whole `top_k` candidate
    /// set (the entire vocabulary when `top_k == 0`). Here token 0 holds 0.6
    /// against a 0.5 threshold, so the nucleus is exactly {0} and every draw
    /// must be token 0; with the bug ~40% of draws came from the tail.
    #[test]
    fn test_top_p_truncates_when_top_token_exceeds_threshold() {
        let mut sampler = Sampler::new(nucleus_config(0.5), 5);
        let logits = logits_for(&[0.6, 0.1, 0.1, 0.1, 0.1]);
        for _ in 0..200 {
            assert_eq!(
                sampler.sample(&logits, &[]),
                0,
                "nucleus is {{0}} alone; no tail token may be sampled"
            );
        }
    }

    /// The token that crosses the threshold stays in — the nucleus is the
    /// smallest prefix whose cumulative mass is >= `top_p`, inclusive. With
    /// 0.45/0.35/... and `top_p = 0.5`, tokens 0 and 1 are eligible and
    /// nothing else is.
    #[test]
    fn test_top_p_includes_the_token_that_crosses_the_threshold() {
        let mut sampler = Sampler::new(nucleus_config(0.5), 4);
        let logits = logits_for(&[0.45, 0.35, 0.15, 0.05]);
        let mut seen = [false; 4];
        for _ in 0..500 {
            seen[sampler.sample(&logits, &[]) as usize] = true;
        }
        assert!(seen[0] && seen[1], "both nucleus tokens must be reachable");
        assert!(
            !seen[2] && !seen[3],
            "tokens outside the nucleus must never be sampled"
        );
    }

    /// `top_p >= 1.0` disables the filter: the whole distribution stays.
    #[test]
    fn test_top_p_disabled_keeps_the_tail_reachable() {
        let mut sampler = Sampler::new(nucleus_config(1.0), 4);
        let logits = logits_for(&[0.4, 0.3, 0.2, 0.1]);
        let mut seen = [false; 4];
        for _ in 0..500 {
            seen[sampler.sample(&logits, &[]) as usize] = true;
        }
        assert!(
            seen.iter().all(|&s| s),
            "top_p = 1.0 must not truncate anything"
        );
    }

    /// min-p keeps its `cutoff > 0` guard on purpose: if even the top token
    /// is below the threshold the whole set is ineligible, and keeping
    /// everything beats sampling from nothing. Threshold here is
    /// `0.4 * 1.0 == 0.4`, which only token 0 clears... but a `min_p` of 1.0
    /// puts the threshold at the top probability itself, so nothing is
    /// strictly below it and the set survives intact.
    #[test]
    fn test_min_p_keeps_everything_when_no_token_clears_the_threshold() {
        let mut config = nucleus_config(1.0);
        config.min_p = 1.0;
        let mut sampler = Sampler::new(config, 4);
        let logits = logits_for(&[0.4, 0.3, 0.2, 0.1]);
        // Must not panic (an empty candidate set would) and must stay in range.
        for _ in 0..100 {
            assert!(sampler.sample(&logits, &[]) < 4);
        }
    }

    fn mirostat_v1_config(tau: f32) -> SamplerConfig {
        SamplerConfig {
            seed: Some(0xBEEF),
            mirostat: Some(MirostatConfig {
                tau,
                eta: 0.1,
                version: 1,
            }),
            ..SamplerConfig::mirostat_v2(tau, 0.1)
        }
    }

    /// A steeply Zipf-shaped distribution: p_i proportional to 1/i^2, which
    /// gives the estimator a clean slope to fit.
    fn zipf_logits(n: usize) -> Tensor {
        let raw: Vec<f32> = (1..=n).map(|i| 1.0 / (i as f32).powi(2)).collect();
        let sum: f32 = raw.iter().sum();
        let data: Vec<f32> = raw.iter().map(|p| (p / sum).ln()).collect();
        Tensor::from_f32(&data, vec![n]).unwrap()
    }

    /// Regression: v1 computed `k = 2^mu * vocab_size`, and since `mu` is
    /// clamped to `[0, 20]` that product always saturated at `vocab_size`.
    /// v1 therefore never truncated and was indistinguishable from plain
    /// multinomial sampling over the whole vocabulary. With a low target
    /// surprise the nucleus must now be a small head of the distribution, so
    /// the deep tail is unreachable.
    #[test]
    fn test_mirostat_v1_truncates_instead_of_sampling_the_whole_vocabulary() {
        let mut sampler = Sampler::new(mirostat_v1_config(1.0), 64);
        let logits = zipf_logits(64);
        let mut max_seen = 0usize;
        for _ in 0..300 {
            max_seen = max_seen.max(sampler.sample(&logits, &[]) as usize);
        }
        assert!(
            max_seen < 63,
            "v1 must truncate; the full vocabulary was reachable (max token {max_seen})"
        );
    }

    /// The candidate count tracks the target surprise: a larger `tau` admits
    /// more of the distribution than a small one.
    #[test]
    fn test_mirostat_v1_candidate_count_grows_with_tau() {
        let probs: Vec<f32> = {
            let raw: Vec<f32> = (1..=256).map(|i| 1.0 / (i as f32).powi(2)).collect();
            let sum: f32 = raw.iter().sum();
            raw.iter().map(|p| p / sum).collect()
        };
        let sorted: Vec<usize> = (0..probs.len()).collect();

        let tight = Sampler::new(mirostat_v1_config(1.0), probs.len());
        let loose = Sampler::new(mirostat_v1_config(8.0), probs.len());

        let k_tight = tight.mirostat_v1_candidates(&probs, &sorted);
        let k_loose = loose.mirostat_v1_candidates(&probs, &sorted);

        assert!(
            k_tight < k_loose,
            "a higher target surprise must admit more candidates ({k_tight} vs {k_loose})"
        );
        assert!(k_tight >= 1, "k must never be zero");
    }

    /// A flat distribution has no Zipf slope to fit (`s <= 1`), where the
    /// closed form diverges. That must fall back to the full vocabulary
    /// rather than producing a garbage `k` or panicking.
    #[test]
    fn test_mirostat_v1_flat_distribution_falls_back_to_full_vocabulary() {
        let probs = vec![0.125f32; 8];
        let sorted: Vec<usize> = (0..8).collect();
        let sampler = Sampler::new(mirostat_v1_config(3.0), 8);
        assert_eq!(sampler.mirostat_v1_candidates(&probs, &sorted), 8);
    }

    /// `mu` is the adaptive part: it must move in response to draws, or the
    /// controller is not controlling anything.
    #[test]
    fn test_mirostat_v1_mu_adapts_across_draws() {
        let mut sampler = Sampler::new(mirostat_v1_config(1.0), 64);
        let logits = zipf_logits(64);
        let initial_mu = sampler.mirostat_mu;
        for _ in 0..20 {
            sampler.sample(&logits, &[]);
        }
        assert!(
            (sampler.mirostat_mu - initial_mu).abs() > f32::EPSILON,
            "mu must adapt from its {initial_mu} initialization"
        );
    }
}
