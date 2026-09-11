//! Manifold-Constrained Hyper-Connections (mHC), the residual mechanism
//! GLM-5.3-Flash uses in place of a plain sum.
//!
//! Derived from "mHC: Manifold-Constrained Hyper-Connections"
//! (arXiv:2512.24880) and verified against the checkpoint's own weights.
//!
//! # The mechanism
//!
//! The residual is not one vector but `n` parallel streams,
//! `x_l` of shape `[n, C]`. Each layer reads a single `C`-vector out of
//! them, runs the ordinary attention or FFN on it, and writes the result
//! back — with all three of those mappings produced per token from the
//! streams themselves:
//!
//! ```text
//! x_{l+1} = Hres @ x_l + Hpost^T * F(Hpre @ x_l)
//! ```
//!
//! `Hpre` is `[1, n]` (which streams the layer reads), `Hpost` is `[1, n]`
//! (which streams it writes), and `Hres` is `[n, n]` (how the streams mix
//! with each other). What makes it *manifold-constrained* is that `Hres`
//! is projected onto the doubly stochastic matrices — the Birkhoff
//! polytope — by Sinkhorn-Knopp normalization. Doubly stochastic matrices
//! have spectral norm at most 1 and are closed under multiplication, so
//! the composition of every layer's mixer stays non-expansive however deep
//! the stack gets. That is the whole point: plain hyper-connections
//! amplify or attenuate the residual unboundedly with depth.
//!
//! That guarantee is **asymptotic in the Sinkhorn iteration count**, and
//! this module says so rather than pretending otherwise. Sinkhorn-Knopp
//! alternates column and row normalization; the paper's Eq (9) is
//! `M_t = T_r(T_c(M_{t-1}))`, so the last operation at any finite `iters`
//! is a row normalization and the ROWS come out exact while the COLUMNS
//! carry the whole convergence error. Mean preservation across streams —
//! `mean(Mx) = (1/n) * sum_k x[k] * colsum[k]` — is a column property, so
//! at a finite `iters` the stream mean is preserved only to the columns'
//! residual deviation from 1, not exactly.
//!
//! The loop order is not ours to choose: it is the order the reference
//! implementation trains with, and reversing it to make our invariant
//! exact would put us a parity difference away from the checkpoint's own
//! numbers. `sinkhorn_preserves_the_stream_mean_to_its_convergence_error`
//! therefore bounds the mean error by the observed column deviation and
//! checks that both shrink with more iterations, rather than asserting an
//! exactness the iteration does not promise.
//!
//! # Coefficient computation
//!
//! All three mappings come from ONE fused projection (the paper's
//! Eq (10)-(19), which is also how the checkpoint stores them):
//!
//! ```text
//! xflat  = vec(x_l)                                    [n*C]
//! r      = ||xflat||_2 / sqrt(n*C)     (RMSNorm, folded into a divide)
//! raw    = proj @ xflat                                [n^2 + 2n]
//! scaled = (1/r) * [a_pre*raw_pre, a_post*raw_post, a_res*raw_res] + base
//! Hpre   = sigmoid(scaled_pre)
//! Hpost  = 2 * sigmoid(scaled_post)
//! Hres   = SinkhornKnopp(scaled_res)
//! ```
//!
//! # Row layout of the fused projection
//!
//! The paper's equations list the three mappings in the order
//! `[pre, post, res]` but do not pin that to a storage layout, and reading
//! the blocks in the wrong order would corrupt every layer while still
//! producing finite, plausible-looking activations. So the layout was
//! measured rather than assumed.
//!
//! Hyper-Connections initialize `Hres` to the identity (the paper's
//! Table 1 caption). Reshaping the LAST `n^2` bias rows of
//! `GLM-5.3-Flash-NVFP4` gives a matrix whose per-row argmax is the
//! diagonal in **90 of 90** mHC blocks across all 45 layers; doing the
//! same with the FIRST `n^2` rows gives that in **0 of 90**. The residual
//! mixer is therefore the trailing block, which is exactly where the
//! paper's own ordering puts it, and [`MhcRows`] encodes that split.
//!
//! Which of the two leading `n`-vectors is `pre` and which is `post`
//! follows the same published ordering, and is the one part of this layout
//! not independently measured — the two differ only in a per-stream read
//! weight versus write weight, both `[n]`, so no shape or initialization
//! signature separates them. It is pinned by end-to-end parity, not here.
//!
//! # Reachability
//!
//! This module is `pub(crate)` and, outside its own tests, currently
//! unreached: the Glm5Next forward path that will drive [`MhcBlock`] is the
//! following phase of the work, and [`crate::model::Architecture::Glm5Next`]
//! is refused at load until that lands. Keeping the mechanism out of the
//! crate's public API is deliberate — an unfinished operator should not be
//! something a downstream caller can bind to — and the `dead_code` allow
//! below is the cost of that until the consumer exists. Both come off in the
//! same change that promotes the module back to `pub`.

// See "Reachability" above: crate-private plus no non-test caller yet.
#![allow(dead_code)]

use crate::model::config::MhcConfig;
use crate::model::error::{ModelError, ModelResult};
use crate::tensor::Tensor;

/// Where each mapping lives inside the fused `[n^2 + 2n]` row block.
///
/// A named type rather than three bare offsets so the split is stated
/// once; every reader goes through [`MhcRows::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MhcRows {
    /// Streams, `n`.
    pub mult: usize,
}

impl MhcRows {
    /// Row layout for `mult` streams.
    pub const fn new(mult: usize) -> Self {
        Self { mult }
    }

    /// Total rows: `n` for `pre`, `n` for `post`, `n^2` for `res`.
    ///
    /// Saturating, never wrapping. `n` is `hc_mult` straight out of a
    /// checkpoint's `config.json`, and a wrapped `n^2 + 2n` produces a
    /// SMALL total that a deliberately shaped `hc_*_fn` could match — the
    /// shape assertion in [`MhcBlock::new`] would then pass and every row
    /// slice taken afterwards would index past the buffer. Saturating gives
    /// a total no tensor can match, so the assertion fails instead; use
    /// [`MhcRows::checked_total`] where the caller wants to say why.
    pub const fn total(&self) -> usize {
        self.mult
            .saturating_mul(self.mult)
            .saturating_add(self.mult.saturating_mul(2))
    }

    /// [`MhcRows::total`] when `n^2 + 2n` fits a `usize`, `None` when it
    /// does not.
    pub const fn checked_total(&self) -> Option<usize> {
        match (self.mult.checked_mul(self.mult), self.mult.checked_mul(2)) {
            (Some(square), Some(two_n)) => square.checked_add(two_n),
            _ => None,
        }
    }

    /// Row range of the input mapping `Hpre`.
    pub const fn pre(&self) -> std::ops::Range<usize> {
        0..self.mult
    }

    /// Row range of the output mapping `Hpost`.
    pub const fn post(&self) -> std::ops::Range<usize> {
        self.mult..self.mult.saturating_mul(2)
    }

    /// Row range of the residual mixer `Hres`, row-major `[n, n]`.
    pub const fn res(&self) -> std::ops::Range<usize> {
        self.mult.saturating_mul(2)..self.total()
    }
}

/// The three per-token mappings, already constrained.
#[derive(Debug, Clone, PartialEq)]
pub struct MhcCoefficients {
    /// Read weights, one per stream. In `[0, 1]`.
    pub pre: Vec<f32>,
    /// Write weights, one per stream. In `[0, 2]`.
    pub post: Vec<f32>,
    /// Doubly stochastic stream mixer, row-major `[n, n]`.
    pub res: Vec<f32>,
}

/// One layer's mHC block: attention and FFN each own one.
#[derive(Debug, Clone)]
pub struct MhcBlock {
    /// Fused dynamic projection, stored `[n^2 + 2n, n * hidden]` — the
    /// PyTorch `Linear` convention, output features first.
    proj: Tensor,
    /// Static per-row biases, `[n^2 + 2n]`.
    base: Vec<f32>,
    /// Learnable gates on the dynamic term: `[pre, post, res]`.
    scale: [f32; 3],
    rows: MhcRows,
    config: MhcConfig,
    hidden_size: usize,
}

impl MhcBlock {
    /// Build a block from the checkpoint's three tensors.
    ///
    /// Shapes are checked against `config.mult` and `hidden_size` rather
    /// than trusted: a transposed or mis-sliced fused projection still
    /// multiplies without erroring and yields activations that look
    /// reasonable, so the shape check is the only place the mistake is
    /// catchable.
    pub fn new(
        proj: Tensor,
        base: &Tensor,
        scale: &Tensor,
        config: MhcConfig,
        hidden_size: usize,
    ) -> ModelResult<Self> {
        if config.mult == 0 {
            return Err(ModelError::ConfigError(
                "mHC needs at least one residual stream, got hc_mult = 0".into(),
            ));
        }
        if hidden_size == 0 {
            return Err(ModelError::ConfigError(
                "mHC needs a non-zero hidden size".into(),
            ));
        }
        let rows = MhcRows::new(config.mult);
        // Both products are checkpoint-controlled. Wrapping either one
        // yields a small expected shape that a crafted tensor can satisfy,
        // after which the row slices in `coefficients` run off the end of
        // the buffer — so the overflow is refused here by name rather than
        // left to saturate into an unexplained shape mismatch.
        let total = rows.checked_total().ok_or_else(|| {
            ModelError::ConfigError(format!(
                "mHC `hc_mult` is {}: the fused projection would need \
                 n^2 + 2n rows, which does not fit a usize",
                config.mult
            ))
        })?;
        let expected_cols = config.mult.checked_mul(hidden_size).ok_or_else(|| {
            ModelError::ConfigError(format!(
                "mHC `hc_mult` {} times hidden size {hidden_size} does not \
                 fit a usize",
                config.mult
            ))
        })?;

        if proj.shape() != [total, expected_cols] {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc_*_fn".into(),
                expected: vec![total, expected_cols],
                got: proj.shape().to_vec(),
            });
        }
        if base.numel() != total {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc_*_base".into(),
                expected: vec![total],
                got: base.shape().to_vec(),
            });
        }
        if scale.numel() != 3 {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc_*_scale".into(),
                expected: vec![3],
                got: scale.shape().to_vec(),
            });
        }

        let base_f32 = base
            .as_f32()
            .map_err(|e| ModelError::ConfigError(format!("hc_*_base must be f32: {e}")))?;
        let scale_f32 = scale
            .as_f32()
            .map_err(|e| ModelError::ConfigError(format!("hc_*_scale must be f32: {e}")))?;

        Ok(Self {
            proj,
            base: base_f32.to_vec(),
            scale: [scale_f32[0], scale_f32[1], scale_f32[2]],
            rows,
            config,
            hidden_size,
        })
    }

    /// Streams this block mixes.
    pub const fn mult(&self) -> usize {
        self.config.mult
    }

    /// Width of one stream.
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Row layout of the fused projection.
    pub const fn rows(&self) -> MhcRows {
        self.rows
    }

    /// Compute the three mappings for one token's residual streams.
    ///
    /// `streams` is `[n * hidden]`, stream-major: stream `i` occupies
    /// `streams[i * hidden .. (i + 1) * hidden]`.
    pub fn coefficients(&self, streams: &[f32]) -> ModelResult<MhcCoefficients> {
        self.check_streams(streams, "coefficients")?;
        let n = self.config.mult;
        // `n` and `hidden_size` are checkpoint-controlled; a wrapped
        // `n * hidden` would slice the projection rows out of bounds below.
        let flat_len = n.checked_mul(self.hidden_size).ok_or_else(|| {
            ModelError::ConfigError(format!(
                "mHC coefficients: {n} streams of {} (n * hidden) does not fit a usize",
                self.hidden_size
            ))
        })?;

        // RMSNorm over the whole flattened residual, kept as a single
        // divide (the paper's Eq (15)-(16)) rather than a normalized copy:
        // the projection is linear, so scaling its input by 1/r is the same
        // as scaling its output, and this way the [n*C] vector is never
        // duplicated.
        let sum_sq: f32 = streams.iter().map(|v| v * v).sum();
        let r = (sum_sq / flat_len as f32).sqrt();
        // An all-zero residual has no direction to report. Every dynamic
        // term is zero there anyway, so fall back to 1 and let the static
        // biases stand rather than dividing by zero.
        let inv_r = if r > 0.0 && r.is_finite() {
            1.0 / r
        } else {
            1.0
        };

        let proj = self
            .proj
            .as_f32()
            .map_err(|e| ModelError::ConfigError(format!("hc_*_fn must be f32: {e}")))?;

        let total = self.rows.total();
        let mut scaled = Vec::with_capacity(total);
        for row in 0..total {
            let weights = &proj[row * flat_len..(row + 1) * flat_len];
            let dot: f32 = weights.iter().zip(streams).map(|(w, x)| w * x).sum::<f32>();
            let alpha = if self.rows.pre().contains(&row) {
                self.scale[0]
            } else if self.rows.post().contains(&row) {
                self.scale[1]
            } else {
                self.scale[2]
            };
            scaled.push(alpha * dot * inv_r + self.base[row]);
        }

        let pre = scaled[self.rows.pre()]
            .iter()
            .map(|v| sigmoid(*v))
            .collect();
        // The output mapping is 2*sigmoid, not sigmoid: its identity-like
        // initialization is a weight of 1, which sigmoid alone cannot reach.
        let post = scaled[self.rows.post()]
            .iter()
            .map(|v| 2.0 * sigmoid(*v))
            .collect();
        let res = sinkhorn_knopp(
            &scaled[self.rows.res()],
            n,
            self.config.sinkhorn_iters,
            self.config.eps,
        );

        Ok(MhcCoefficients { pre, post, res })
    }

    /// Check that `streams` really is `[n * hidden]`.
    ///
    /// Every stream-taking method slices `streams[i * c ..]` for each of the
    /// `n` streams, so a short buffer is a panic and a long one silently
    /// ignores its tail. `label` names the method for the message.
    fn check_streams(&self, streams: &[f32], label: &str) -> ModelResult<()> {
        let n = self.config.mult;
        // Checkpoint-controlled product: wrapping it would turn the length
        // comparison below into a pass on a short buffer and slice OOB in
        // the caller, so the overflow is refused by name instead.
        let flat_len = n.checked_mul(self.hidden_size).ok_or_else(|| {
            ModelError::ConfigError(format!(
                "mHC {label}: {n} streams of {} (n * hidden) does not fit a usize, got {} elements",
                self.hidden_size,
                streams.len()
            ))
        })?;
        if streams.len() != flat_len {
            return Err(ModelError::ConfigError(format!(
                "mHC {label} expected {flat_len} residual elements ({n} \
                 streams of {}), got {}",
                self.hidden_size,
                streams.len()
            )));
        }
        Ok(())
    }

    /// The `C`-vector the layer runs on: `Hpre @ x_l`.
    pub fn read(&self, streams: &[f32], coeffs: &MhcCoefficients) -> ModelResult<Vec<f32>> {
        self.check_streams(streams, "read")?;
        let c = self.hidden_size;
        let mut input = vec![0f32; c];
        for (i, &w) in coeffs.pre.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let stream = &streams[i * c..(i + 1) * c];
            for (dst, src) in input.iter_mut().zip(stream) {
                *dst += w * src;
            }
        }
        Ok(input)
    }

    /// The next layer's residual: `Hres @ x_l + Hpost^T * layer_out`.
    ///
    /// Written into a fresh buffer rather than in place because every
    /// output stream reads every input stream — mixing in place would feed
    /// already-updated streams back into the mix.
    pub fn write(
        &self,
        streams: &[f32],
        layer_out: &[f32],
        coeffs: &MhcCoefficients,
    ) -> ModelResult<Vec<f32>> {
        self.check_streams(streams, "write")?;
        let c = self.hidden_size;
        let n = self.config.mult;
        if layer_out.len() != c {
            return Err(ModelError::ConfigError(format!(
                "mHC expected a {c}-element layer output, got {}",
                layer_out.len()
            )));
        }
        let flat_len = n.checked_mul(c).ok_or_else(|| {
            ModelError::ConfigError(format!(
                "mHC write: {n} streams of {c} (n * hidden) does not fit a usize"
            ))
        })?;
        let mut next = vec![0f32; flat_len];
        for i in 0..n {
            let dst = &mut next[i * c..(i + 1) * c];
            for k in 0..n {
                let w = coeffs.res[i * n + k];
                if w == 0.0 {
                    continue;
                }
                let src = &streams[k * c..(k + 1) * c];
                for (d, s) in dst.iter_mut().zip(src) {
                    *d += w * s;
                }
            }
            let w = coeffs.post[i];
            if w != 0.0 {
                for (d, o) in dst.iter_mut().zip(layer_out) {
                    *d += w * o;
                }
            }
        }
        Ok(next)
    }

    /// Expand a single `[hidden]` embedding into `[n * hidden]` streams.
    ///
    /// Every stream starts as a copy of the embedding, which is what makes
    /// the identity-initialized mixer a no-op at step zero.
    pub fn expand(&self, embedding: &[f32]) -> Vec<f32> {
        embedding.repeat(self.config.mult)
    }

    /// Collapse `[n * hidden]` streams back to `[hidden]` for the LM head,
    /// by averaging. A doubly stochastic mixer preserves the mean across
    /// streams — to the Sinkhorn iteration's column error, see the module
    /// header — so the average is the quantity the constraint protects.
    pub fn collapse(&self, streams: &[f32]) -> ModelResult<Vec<f32>> {
        self.check_streams(streams, "collapse")?;
        let c = self.hidden_size;
        let n = self.config.mult;
        let mut out = vec![0f32; c];
        for i in 0..n {
            for (dst, src) in out.iter_mut().zip(&streams[i * c..(i + 1) * c]) {
                *dst += src;
            }
        }
        let inv = 1.0 / n as f32;
        for v in &mut out {
            *v *= inv;
        }
        Ok(out)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The final collapse from `[n * hidden]` streams to one `[hidden]` vector
/// for the LM head (DeepSeek-V4 `Transformer.hc_head`, GLM's head twin).
///
/// Unlike [`MhcBlock::collapse`] (a plain mean), the head is a learned
/// per-stream weighted sum: `w = sigmoid(scale * (proj @ x)/r + base) +
/// eps`, `y = sum_i w_i * stream_i`, with the same flattened-RMS `r` the
/// blocks fold into their projection. `eps` plays both epsilon roles the
/// reference gives two names (`norm_eps` inside the rsqrt, `hc_eps` on the
/// weight floor); the checkpoint carries 1e-6 for both, so one value
/// serves.
#[derive(Debug, Clone)]
pub struct MhcHead {
    /// Head projection, `[mult, mult * hidden]` (the checkpoint's
    /// `hc_head_fn`, output features first).
    proj: Tensor,
    /// Static per-stream biases, `[mult]`.
    base: Vec<f32>,
    /// Learnable gate on the dynamic term (scalar).
    scale: f32,
    /// Floor added to every stream weight.
    eps: f32,
    mult: usize,
    hidden_size: usize,
}

impl MhcHead {
    /// Build from the checkpoint's three head tensors. Shapes are checked
    /// rather than trusted, for the same reason as [`MhcBlock::new`]: a
    /// transposed projection multiplies without erroring and yields
    /// reasonable-looking garbage.
    pub fn new(
        proj: Tensor,
        base: &Tensor,
        scale: &Tensor,
        mult: usize,
        hidden_size: usize,
        eps: f32,
    ) -> ModelResult<Self> {
        if mult == 0 || hidden_size == 0 {
            return Err(ModelError::ConfigError(format!(
                "mHC head needs nonzero mult and hidden size, got {mult} and {hidden_size}"
            )));
        }
        let flat_len = mult.checked_mul(hidden_size).ok_or_else(|| {
            ModelError::ConfigError(format!(
                "mHC head mult {mult} times hidden size {hidden_size} does not fit a usize"
            ))
        })?;
        if proj.shape() != [mult, flat_len] {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc_head_fn".into(),
                expected: vec![mult, flat_len],
                got: proj.shape().to_vec(),
            });
        }
        if base.numel() != mult {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc_head_base".into(),
                expected: vec![mult],
                got: base.shape().to_vec(),
            });
        }
        if scale.numel() != 1 {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc_head_scale".into(),
                expected: vec![1],
                got: scale.shape().to_vec(),
            });
        }
        let base_f32 = base
            .as_f32()
            .map_err(|e| ModelError::ConfigError(format!("hc_head_base must be f32: {e}")))?;
        let scale_f32 = scale
            .as_f32()
            .map_err(|e| ModelError::ConfigError(format!("hc_head_scale must be f32: {e}")))?;
        if !eps.is_finite() || eps < 0.0 {
            return Err(ModelError::ConfigError(format!(
                "mHC head eps {eps} is not finite non-negative"
            )));
        }
        Ok(Self {
            proj,
            base: base_f32.to_vec(),
            scale: scale_f32[0],
            eps,
            mult,
            hidden_size,
        })
    }

    /// Collapse `[mult * hidden]` streams to one `[hidden]` vector.
    pub fn forward(&self, streams: &[f32]) -> ModelResult<Vec<f32>> {
        // Checkpoint-controlled product: a wrapped length would slice the
        // projection rows and streams out of bounds below.
        let flat_len = self.mult.checked_mul(self.hidden_size).ok_or_else(|| {
            ModelError::ConfigError(format!(
                "mHC head: {} streams of {} (n * hidden) does not fit a usize, got {} elements",
                self.mult,
                self.hidden_size,
                streams.len()
            ))
        })?;
        if streams.len() != flat_len {
            return Err(ModelError::ConfigError(format!(
                "mHC head expected {flat_len} residual elements ({} streams of {}), got {}",
                self.mult,
                self.hidden_size,
                streams.len()
            )));
        }
        let sum_sq: f32 = streams.iter().map(|v| v * v).sum();
        let r = ((sum_sq / flat_len as f32) + self.eps).sqrt();
        let inv_r = if r > 0.0 && r.is_finite() {
            1.0 / r
        } else {
            1.0
        };
        let proj = self
            .proj
            .as_f32()
            .map_err(|e| ModelError::ConfigError(format!("hc_head_fn must be f32: {e}")))?;
        let c = self.hidden_size;
        let mut out = vec![0f32; c];
        for i in 0..self.mult {
            let row = &proj[i * flat_len..(i + 1) * flat_len];
            let dot: f32 = row.iter().zip(streams).map(|(w, x)| w * x).sum::<f32>();
            let w = sigmoid(self.scale * dot * inv_r + self.base[i]) + self.eps;
            if w == 0.0 {
                continue;
            }
            let stream = &streams[i * c..(i + 1) * c];
            for (dst, src) in out.iter_mut().zip(stream) {
                *dst += w * src;
            }
        }
        Ok(out)
    }
}

/// Project a raw `[n, n]` score matrix onto the doubly stochastic
/// matrices, per the paper's Eq (9).
///
/// `M0 = exp(scores)`, then alternate column and row normalization for
/// `iters` rounds. The exponent is taken relative to the global maximum:
/// a uniform shift is a single positive scalar factor on the whole matrix,
/// which the first normalization divides straight back out, so the result
/// is unchanged while `exp` can no longer overflow on a large score.
///
/// The shift is GLOBAL, so a row whose scores all sit more than ~104 below
/// the global maximum underflows `exp` to exactly zero in f32. Flooring
/// such a sum at `eps` and dividing does not rescue it — `0.0 * (1/eps)` is
/// still zero — and the result is a matrix with an all-zero row, which is
/// not stochastic at all and silently annihilates one residual stream. So a
/// row or column whose sum does not clear the floor is replaced by the
/// uniform `1/n` instead of scaled: it is the maximum-entropy answer for a
/// line that carries no recoverable information, and it keeps the matrix on
/// the polytope the whole mechanism is defined by.
///
/// `eps` is that floor. Returned row-major.
pub fn sinkhorn_knopp(scores: &[f32], n: usize, iters: usize, eps: f32) -> Vec<f32> {
    debug_assert_eq!(scores.len(), n * n);
    if n == 0 {
        return Vec::new();
    }
    // n == 1 degenerates to the scalar 1 — the plain residual connection,
    // which the paper notes is the point of the constraint.
    if n == 1 {
        return vec![1.0];
    }

    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let shift = if max.is_finite() { max } else { 0.0 };
    let mut m: Vec<f32> = scores.iter().map(|s| (s - shift).exp()).collect();

    let floor = if eps > 0.0 { eps } else { f32::MIN_POSITIVE };
    let uniform = 1.0 / n as f32;

    // A NaN is invisible to the `sum > floor` tests below: NaN compares
    // false, so a NaN row takes the same uniform fallback an underflowed row
    // takes, and the function returns a matrix that passes every
    // doubly-stochastic check while the input that produced it was garbage.
    // The two mean opposite things -- underflow is the expected consequence
    // of a confident routing score, NaN means the projection feeding this
    // diverged -- so they must not share a silent path.
    //
    // Warned once per process, not per call: this runs per layer per token,
    // and a diverged model would otherwise emit a record per invocation.
    if m.iter().any(|v| !v.is_finite()) {
        use std::sync::atomic::{AtomicBool, Ordering};
        static WARNED: AtomicBool = AtomicBool::new(false);
        if WARNED
            .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            tracing::warn!(
                "mHC: the Sinkhorn input contains non-finite scores; routing \
                 uniformly for this block. The hyper-connection projection \
                 upstream has diverged or the checkpoint's mHC weights are \
                 damaged -- the residual stream is not being mixed as trained. \
                 (Warned once.)"
            );
        }
        return vec![uniform; n * n];
    }
    for _ in 0..iters {
        // Columns first, then rows, per Eq (9)'s `T_r(T_c(.))`. The order
        // is the reference implementation's and is deliberately not
        // swapped: see the module header on what that costs and why.
        for col in 0..n {
            let sum: f32 = (0..n).map(|row| m[row * n + col]).sum();
            if sum > floor {
                let inv = 1.0 / sum;
                for row in 0..n {
                    m[row * n + col] *= inv;
                }
            } else {
                for row in 0..n {
                    m[row * n + col] = uniform;
                }
            }
        }
        for row in 0..n {
            let base = row * n;
            let sum: f32 = m[base..base + n].iter().sum();
            if sum > floor {
                let inv = 1.0 / sum;
                for v in &mut m[base..base + n] {
                    *v *= inv;
                }
            } else {
                m[base..base + n].fill(uniform);
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(mult: usize) -> MhcConfig {
        MhcConfig {
            mult,
            sinkhorn_iters: 20,
            eps: 1e-6,
        }
    }

    /// A block whose fused projection is given explicitly, `[rows, n*C]`
    /// row-major.
    ///
    /// The dynamic half of the mechanism — the matmul, the row indexing
    /// that decides which of `pre`/`post`/`res` a row feeds, the RMSNorm
    /// reciprocal and the per-block `alpha` — is only exercised when the
    /// projection is non-zero. With an all-zero one every dot product is
    /// zero and all four of those could be deleted with every test still
    /// passing, which is why they get their own fixtures below.
    fn block_with_proj(
        mult: usize,
        hidden: usize,
        proj: Vec<f32>,
        base: Vec<f32>,
        scale: [f32; 3],
    ) -> MhcBlock {
        block_with_proj_iters(mult, hidden, proj, base, scale, 20)
    }

    fn block_with_proj_iters(
        mult: usize,
        hidden: usize,
        proj: Vec<f32>,
        base: Vec<f32>,
        scale: [f32; 3],
        sinkhorn_iters: usize,
    ) -> MhcBlock {
        let rows = MhcRows::new(mult).total();
        let cols = mult * hidden;
        assert_eq!(proj.len(), rows * cols, "fixture projection is [rows, n*C]");
        let proj = Tensor::from_f32(&proj, vec![rows, cols]).unwrap();
        let base = Tensor::from_f32(&base, vec![rows]).unwrap();
        let scale = Tensor::from_f32(&scale, vec![3]).unwrap();
        let config = MhcConfig {
            sinkhorn_iters,
            ..cfg(mult)
        };
        MhcBlock::new(proj, &base, &scale, config, hidden).unwrap()
    }

    fn block(mult: usize, hidden: usize, base: Vec<f32>, scale: [f32; 3]) -> MhcBlock {
        let rows = MhcRows::new(mult).total();
        block_with_proj(mult, hidden, vec![0f32; rows * mult * hidden], base, scale)
    }

    /// Deliberately non-arithmetic stream values.
    ///
    /// An arithmetic progression is a degenerate input for a 2x2 Sinkhorn:
    /// `s00 + s11 == s01 + s10` makes the projection exactly uniform, and a
    /// test asserting against a uniform matrix cannot tell the residual
    /// block apart from any other. This sequence has no such symmetry.
    fn varied_streams(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| ((i * i + 3 * i) % 13) as f32 * 0.29 - 1.7)
            .collect()
    }

    /// One-hot projection: row `r` selects input element `r`, so
    /// `raw[r] == streams[r]` and the mapping from a row to the coefficient
    /// it lands in is directly observable. Requires `rows <= n * hidden`.
    fn one_hot_proj(mult: usize, hidden: usize) -> Vec<f32> {
        let rows = MhcRows::new(mult).total();
        let cols = mult * hidden;
        assert!(rows <= cols, "one row per selected input element");
        let mut p = vec![0f32; rows * cols];
        for r in 0..rows {
            p[r * cols + r] = 1.0;
        }
        p
    }

    /// Bias vector shaped like the checkpoint's: identity-ish residual
    /// mixer in the trailing n^2 rows.
    ///
    /// The `pre` and `post` biases are deliberately ASYMMETRIC. Zeros there
    /// would give `Hpre = sigmoid(0) = 0.5` and `Hpost = 2*sigmoid(0) = 1`,
    /// and both of those sit inside every range assertion in this file — so
    /// swapping [`MhcRows::pre`] with [`MhcRows::post`], or applying
    /// `sigmoid` where `2*sigmoid` belongs, would change nothing any test
    /// can see. `+2.0` and `-1.0` make the two mappings tell themselves
    /// apart: `Hpre = sigmoid(2) = 0.8808`, `Hpost = 2*sigmoid(-1) = 0.5379`.
    fn identity_base(mult: usize) -> Vec<f32> {
        let rows = MhcRows::new(mult);
        let mut b = vec![0f32; rows.total()];
        b[rows.pre()].fill(IDENTITY_PRE_BIAS);
        b[rows.post()].fill(IDENTITY_POST_BIAS);
        for (i, v) in b[rows.res()].iter_mut().enumerate() {
            *v = if i / mult == i % mult { 0.0 } else { -8.0 };
        }
        b
    }

    const IDENTITY_PRE_BIAS: f32 = 2.0;
    const IDENTITY_POST_BIAS: f32 = -1.0;

    /// `identity_base` with the `post` bias put back to 0, where
    /// `2*sigmoid(0)` is exactly the weight of 1 that makes an
    /// identity-initialized mHC step a plain residual add.
    fn plain_residual_base(mult: usize) -> Vec<f32> {
        let rows = MhcRows::new(mult);
        let mut b = identity_base(mult);
        b[rows.post()].fill(0.0);
        b
    }

    // ---------------- row layout ----------------

    #[test]
    fn row_layout_splits_pre_post_then_res() {
        let rows = MhcRows::new(4);
        assert_eq!(rows.total(), 24);
        assert_eq!(rows.pre(), 0..4);
        assert_eq!(rows.post(), 4..8);
        // Measured against GLM-5.3-Flash: the residual mixer is the
        // TRAILING n^2 rows (identity argmax in 90/90 mHC blocks there,
        // 0/90 for the leading n^2).
        assert_eq!(rows.res(), 8..24);
        assert_eq!(rows.res().len(), 16);
    }

    #[test]
    fn row_ranges_tile_the_block_without_gaps_or_overlap() {
        for mult in 1..=6 {
            let rows = MhcRows::new(mult);
            assert_eq!(rows.pre().end, rows.post().start);
            assert_eq!(rows.post().end, rows.res().start);
            assert_eq!(rows.res().end, rows.total());
            assert_eq!(rows.res().len(), mult * mult);
        }
    }

    // ---------------- Sinkhorn ----------------

    fn assert_doubly_stochastic(m: &[f32], n: usize, tol: f32) {
        for row in 0..n {
            let sum: f32 = m[row * n..(row + 1) * n].iter().sum();
            assert!((sum - 1.0).abs() < tol, "row {row} sums to {sum}");
        }
        for col in 0..n {
            let sum: f32 = (0..n).map(|r| m[r * n + col]).sum();
            assert!((sum - 1.0).abs() < tol, "column {col} sums to {sum}");
        }
        assert!(m.iter().all(|v| *v >= 0.0), "entries must be non-negative");
    }

    #[test]
    fn sinkhorn_yields_a_doubly_stochastic_matrix() {
        let scores: Vec<f32> = (0..16).map(|i| (i as f32) * 0.37 - 3.0).collect();
        let m = sinkhorn_knopp(&scores, 4, 20, 1e-6);
        assert_doubly_stochastic(&m, 4, 1e-4);
    }

    #[test]
    fn sinkhorn_of_a_constant_matrix_is_uniform() {
        let m = sinkhorn_knopp(&[0.5f32; 9], 3, 20, 1e-6);
        for v in &m {
            assert!((v - 1.0 / 3.0).abs() < 1e-6, "{m:?}");
        }
    }

    #[test]
    fn sinkhorn_at_one_stream_is_the_plain_residual() {
        // n = 1 degenerates to the scalar 1, i.e. x_{l+1} = x_l + F(x_l).
        assert_eq!(sinkhorn_knopp(&[42.0], 1, 20, 1e-6), vec![1.0]);
        assert_eq!(sinkhorn_knopp(&[-42.0], 1, 20, 1e-6), vec![1.0]);
    }

    #[test]
    fn sinkhorn_survives_scores_that_would_overflow_exp() {
        // exp(200) is +inf in f32. The global-max shift is what keeps this
        // finite; without it every entry becomes inf/NaN.
        let scores = [200.0f32, 195.0, 190.0, 205.0];
        let m = sinkhorn_knopp(&scores, 2, 20, 1e-6);
        assert!(m.iter().all(|v| v.is_finite()), "{m:?}");
        assert_doubly_stochastic(&m, 2, 1e-4);
    }

    #[test]
    fn sinkhorn_survives_very_negative_scores() {
        let scores = [-300.0f32, -305.0, -310.0, -295.0];
        let m = sinkhorn_knopp(&scores, 2, 20, 1e-6);
        assert!(m.iter().all(|v| v.is_finite()), "{m:?}");
        assert_doubly_stochastic(&m, 2, 1e-4);
    }

    /// The `exp` shift is GLOBAL, so a row whose scores all sit more than
    /// ~104 below the global maximum underflows to exactly zero in f32.
    /// Flooring that sum at `eps` does not rescue it — `0.0 * (1/eps)` is
    /// still zero — and the row stays all-zero, which annihilates one
    /// residual stream while every other row still sums to 1. The uniform
    /// fallback is what keeps the result on the polytope.
    #[test]
    fn a_row_that_underflows_exp_falls_back_to_uniform_rather_than_zero() {
        // exp(-200) and exp(-210) are both 0 in f32 once shifted by the
        // global max of 0, so row 1 sums to exactly nothing.
        let scores = [0.0f32, -1.0, -200.0, -210.0];
        let raw: Vec<f32> = scores[2..].iter().map(|s| (s - 0.0f32).exp()).collect();
        assert_eq!(raw, vec![0.0, 0.0], "the fixture must really underflow");

        let m = sinkhorn_knopp(&scores, 2, 20, 1e-6);
        assert!(m.iter().all(|v| v.is_finite()), "{m:?}");
        assert_doubly_stochastic(&m, 2, 1e-4);
        let row1: f32 = m[2..4].iter().sum();
        assert!(
            (row1 - 1.0).abs() < 1e-4,
            "an underflowed row must still be stochastic, got {row1} in {m:?}"
        );
    }

    /// NaN and underflow must not share a path. Both make `sum > floor`
    /// false, so before the entry check a NaN score produced a matrix that
    /// satisfied every doubly-stochastic assertion below -- the corruption
    /// was undetectable from the output. Deleting the non-finite check makes
    /// this fail on the NaN that survives into the result.
    #[test]
    fn a_non_finite_score_routes_uniformly_instead_of_propagating_nan() {
        // `-inf` is deliberately NOT in this list: `exp(-inf)` is `0.0`,
        // which is finite and is the ordinary encoding of "never route
        // here". Only NaN and `+inf` survive the exp as non-finite, and only
        // those two mean the upstream projection is broken.
        for bad in [f32::NAN, f32::INFINITY] {
            // One poisoned entry in an otherwise ordinary 3x3.
            let mut scores: Vec<f32> = (0..9).map(|i| i as f32 * 0.25).collect();
            scores[4] = bad;

            let m = sinkhorn_knopp(&scores, 3, 20, 1e-6);
            assert!(
                m.iter().all(|v| v.is_finite()),
                "a {bad} score propagated into the result: {m:?}"
            );
            assert_doubly_stochastic(&m, 3, 1e-4);
            // Uniform specifically, not merely doubly stochastic: the point
            // is that a corrupt input falls back to "mix everything evenly"
            // rather than to some arbitrary surviving routing.
            assert!(
                m.iter().all(|v| (v - 1.0 / 3.0).abs() < 1e-6),
                "a corrupt input must route uniformly, got {m:?}"
            );
        }
    }

    /// The guard must not fire on ordinary inputs -- including the
    /// underflowing one above, whose zeros are finite. A check written as
    /// `is_normal` rather than `is_finite` would swallow that row here.
    #[test]
    fn the_non_finite_guard_leaves_ordinary_and_underflowing_inputs_alone() {
        // 3x3, not 2x2: with one row forced uniform a 2x2 doubly stochastic
        // matrix is uniform everywhere (the column sums leave no freedom), so
        // it could not tell "guard fired" from "correctly underflowed".
        let underflowing = [
            0.0f32, 1.0, 2.0, //
            0.5, 0.0, 1.0, //
            -200.0, -210.0, -205.0,
        ];
        let raw: f32 = underflowing[6..].iter().map(|s| (s - 2.0f32).exp()).sum();
        assert_eq!(raw, 0.0, "the fixture's last row must really underflow");

        let m = sinkhorn_knopp(&underflowing, 3, 20, 1e-6);
        assert!(m.iter().all(|v| v.is_finite()), "{m:?}");
        assert_doubly_stochastic(&m, 3, 1e-4);
        assert!(
            m.iter().any(|v| (v - 1.0 / 3.0).abs() > 1e-3),
            "the guard swallowed a merely-underflowing input: {m:?}"
        );
    }

    #[test]
    fn sinkhorn_is_invariant_to_a_uniform_shift() {
        let a: Vec<f32> = (0..9).map(|i| i as f32 * 0.25).collect();
        let b: Vec<f32> = a.iter().map(|v| v + 7.5).collect();
        let ma = sinkhorn_knopp(&a, 3, 20, 1e-6);
        let mb = sinkhorn_knopp(&b, 3, 20, 1e-6);
        for (x, y) in ma.iter().zip(&mb) {
            assert!((x - y).abs() < 1e-6, "{ma:?} vs {mb:?}");
        }
    }

    #[test]
    fn sinkhorn_keeps_an_identity_like_matrix_near_identity() {
        // The checkpoint's initialization: 0 on the diagonal, -8 off it.
        let n = 4;
        let scores: Vec<f32> = (0..n * n)
            .map(|i| if i / n == i % n { 0.0 } else { -8.0 })
            .collect();
        let m = sinkhorn_knopp(&scores, n, 20, 1e-6);
        assert_doubly_stochastic(&m, n, 1e-4);
        for i in 0..n {
            assert!(
                m[i * n + i] > 0.99,
                "diagonal {i} should dominate: {:?}",
                &m[i * n..(i + 1) * n]
            );
        }
    }

    #[test]
    fn sinkhorn_preserves_the_stream_mean_to_its_convergence_error() {
        // The property the constraint exists for: a doubly stochastic mix
        // preserves the mean across streams, so the residual can neither
        // explode nor vanish through depth.
        //
        // It is preserved only as well as the matrix is COLUMN stochastic:
        //   mean(Mx) = (1/n) * sum_k x[k] * colsum[k]
        // and the paper's iteration (Eq 9) normalizes columns then rows, so
        // the rows come out exact and the columns carry the residual error.
        // Asserting exact preservation would be asserting something
        // Sinkhorn-Knopp does not promise at a finite iteration count, so
        // this pins the error against the column deviation that causes it,
        // and checks that more iterations shrink both.
        let n = 4;
        let scores: Vec<f32> = (0..n * n).map(|i| ((i * 13) % 7) as f32 - 3.0).collect();
        let x: Vec<f32> = vec![2.0, -1.0, 0.5, 4.0];
        let before: f32 = x.iter().sum::<f32>() / n as f32;

        let mean_error = |iters: usize| -> (f32, f32) {
            let m = sinkhorn_knopp(&scores, n, iters, 1e-6);
            let after: f32 = (0..n)
                .map(|i| (0..n).map(|k| m[i * n + k] * x[k]).sum::<f32>())
                .sum::<f32>()
                / n as f32;
            let worst_col = (0..n)
                .map(|c| ((0..n).map(|r| m[r * n + c]).sum::<f32>() - 1.0).abs())
                .fold(0f32, f32::max);
            ((before - after).abs(), worst_col)
        };

        let (err_30, col_30) = mean_error(30);
        let (err_200, col_200) = mean_error(200);

        // The mean error is bounded by the worst column deviation scaled by
        // the inputs — it is that deviation showing through, not drift.
        let bound = col_30 * x.iter().map(|v| v.abs()).sum::<f32>() / n as f32;
        assert!(
            err_30 <= bound + 1e-6,
            "mean error {err_30} exceeds the column-deviation bound {bound}"
        );
        // And it really is convergence error: iterating further shrinks it.
        assert!(
            col_200 < col_30 && err_200 <= err_30,
            "more iterations must converge: col {col_30} -> {col_200}, \
             mean err {err_30} -> {err_200}"
        );
        assert!(err_200 < 1e-4, "converged mean error still {err_200}");
    }

    #[test]
    fn sinkhorn_zero_iterations_still_returns_a_finite_matrix() {
        // Degenerate but must not produce NaN: the config layer refuses
        // `hc_sinkhorn_iters: 0`, so this only guards the pure function.
        let m = sinkhorn_knopp(&[1.0, 2.0, 3.0, 4.0], 2, 0, 1e-6);
        assert!(m.iter().all(|v| v.is_finite()), "{m:?}");
    }

    // ---------------- construction ----------------

    #[test]
    fn a_transposed_fused_projection_is_refused() {
        let (mult, hidden) = (4, 8);
        let rows = MhcRows::new(mult).total();
        // [n*C, rows] instead of [rows, n*C]: same element count, so only
        // the shape check catches it.
        let proj =
            Tensor::from_f32(&vec![0f32; rows * mult * hidden], vec![mult * hidden, rows]).unwrap();
        let base = Tensor::from_f32(&vec![0f32; rows], vec![rows]).unwrap();
        let scale = Tensor::from_f32(&[1.0, 1.0, 1.0], vec![3]).unwrap();
        let err = MhcBlock::new(proj, &base, &scale, cfg(mult), hidden).unwrap_err();
        assert!(
            err.to_string().contains("hc_*_fn"),
            "the error must name the tensor: {err}"
        );
    }

    #[test]
    fn a_bias_of_the_wrong_length_is_refused() {
        let (mult, hidden) = (4, 8);
        let rows = MhcRows::new(mult).total();
        let proj =
            Tensor::from_f32(&vec![0f32; rows * mult * hidden], vec![rows, mult * hidden]).unwrap();
        // 16 rather than 24: the leading-n^2 misreading this layout was
        // measured against.
        let base = Tensor::from_f32(&[0f32; 16], vec![16]).unwrap();
        let scale = Tensor::from_f32(&[1.0, 1.0, 1.0], vec![3]).unwrap();
        let err = MhcBlock::new(proj, &base, &scale, cfg(mult), hidden).unwrap_err();
        assert!(err.to_string().contains("hc_*_base"), "{err}");
    }

    /// `hc_mult` and `hidden_size` come out of a checkpoint, and both of
    /// the products the shape check is built from can wrap. A wrapped
    /// `n^2 + 2n` is a SMALL number, which a deliberately shaped `hc_*_fn`
    /// can match — after which every row slice in `coefficients` reads past
    /// the end of the buffer. Both are refused by name instead.
    #[test]
    fn a_row_geometry_that_overflows_usize_is_refused() {
        let huge = usize::MAX / 3;
        assert_eq!(MhcRows::new(huge).checked_total(), None);
        assert_eq!(
            MhcRows::new(huge).total(),
            usize::MAX,
            "total() must saturate, never wrap"
        );

        let tiny = || {
            (
                Tensor::from_f32(&[0.0], vec![1, 1]).unwrap(),
                Tensor::from_f32(&[0.0], vec![1]).unwrap(),
                Tensor::from_f32(&[1.0, 1.0, 1.0], vec![3]).unwrap(),
            )
        };
        // n^2 + 2n overflows.
        let (proj, base, scale) = tiny();
        let err = MhcBlock::new(proj, &base, &scale, cfg(huge), 8)
            .unwrap_err()
            .to_string();
        assert!(err.contains("hc_mult") && err.contains("usize"), "{err}");

        // n^2 + 2n is fine, but n * hidden overflows.
        let (proj, base, scale) = tiny();
        let err = MhcBlock::new(proj, &base, &scale, cfg(4), usize::MAX / 2)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("hidden size") && err.contains("usize"),
            "{err}"
        );
    }

    #[test]
    fn zero_streams_is_refused() {
        let proj = Tensor::from_f32(&[0.0], vec![1, 1]).unwrap();
        let base = Tensor::from_f32(&[0.0], vec![1]).unwrap();
        let scale = Tensor::from_f32(&[1.0, 1.0, 1.0], vec![3]).unwrap();
        assert!(MhcBlock::new(proj, &base, &scale, cfg(0), 4).is_err());
    }

    // ---------------- coefficients and forward ----------------

    #[test]
    fn coefficients_are_in_range_and_doubly_stochastic() {
        let (mult, hidden) = (4, 6);
        let b = block(mult, hidden, identity_base(mult), [0.1, 0.1, 0.1]);
        let streams: Vec<f32> = (0..mult * hidden).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let c = b.coefficients(&streams).unwrap();
        assert_eq!(c.pre.len(), mult);
        assert_eq!(c.post.len(), mult);
        assert_eq!(c.res.len(), mult * mult);
        assert!(c.pre.iter().all(|v| (0.0..=1.0).contains(v)), "{:?}", c.pre);
        // Hpost is 2*sigmoid, so its range is [0, 2] — a weight of 1 has to
        // be reachable.
        assert!(
            c.post.iter().all(|v| (0.0..=2.0).contains(v)),
            "{:?}",
            c.post
        );
        assert_doubly_stochastic(&c.res, mult, 1e-4);
    }

    /// Ranges alone cannot tell `pre` from `post`: both `0.5` and `1.0` are
    /// inside `[0,1]` and `[0,2]` respectively, so a symmetric fixture
    /// passes whether or not the two row ranges are swapped and whether or
    /// not `post` gets its factor of 2. `identity_base` is asymmetric for
    /// exactly that reason, and here the two concrete numbers it implies
    /// are asserted.
    #[test]
    fn pre_and_post_take_their_own_biases_and_their_own_nonlinearities() {
        let (mult, hidden) = (4, 6);
        // A zero projection makes every dynamic term vanish, so the
        // coefficients are the biases pushed through their nonlinearities
        // and nothing else — which is what pins the numbers.
        let b = block(mult, hidden, identity_base(mult), [1.0, 1.0, 1.0]);
        let streams: Vec<f32> = (0..mult * hidden).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let c = b.coefficients(&streams).unwrap();
        // sigmoid(+2) — NOT 2*sigmoid(+2) = 1.7616, and not sigmoid(-1).
        for v in &c.pre {
            assert!((v - 0.880_797).abs() < 1e-5, "Hpre = sigmoid(2): {v}");
        }
        // 2*sigmoid(-1) — NOT sigmoid(-1) = 0.2689, and not sigmoid(+2).
        for v in &c.post {
            assert!((v - 0.537_885).abs() < 1e-5, "Hpost = 2*sigmoid(-1): {v}");
        }
    }

    /// The fused matmul, the row indexing that decides which coefficient a
    /// row feeds, and the RMSNorm reciprocal are all invisible when `proj`
    /// is zero — replacing the dot product with `0.0` leaves such a test
    /// suite entirely green. A one-hot projection makes row `r` read input
    /// element `r`, so each coefficient can be predicted from ITS OWN row
    /// range: a `pre`/`res` (or `pre`/`post`) swap moves the numbers.
    #[test]
    fn each_coefficient_reads_its_own_rows_of_the_fused_projection() {
        // rows = 4 + 2*2 = 8 <= n*C = 16, so every row gets its own element.
        let (mult, hidden) = (2, 8);
        let rows = MhcRows::new(mult);
        let base = vec![0f32; rows.total()];
        let scale = [1.0f32, 1.0, 1.0];
        let b = block_with_proj(mult, hidden, one_hot_proj(mult, hidden), base, scale);

        let streams = varied_streams(mult * hidden);
        let c = b.coefficients(&streams).unwrap();

        let flat_len = (mult * hidden) as f32;
        let sum_sq: f32 = streams.iter().map(|v| v * v).sum();
        let inv_r = 1.0 / (sum_sq / flat_len).sqrt();
        let scaled: Vec<f32> = (0..rows.total()).map(|r| streams[r] * inv_r).collect();

        for (i, r) in rows.pre().enumerate() {
            let want = sigmoid(scaled[r]);
            assert!(
                (c.pre[i] - want).abs() < 1e-5,
                "Hpre[{i}] must come from row {r}: {} vs {want}",
                c.pre[i]
            );
        }
        for (i, r) in rows.post().enumerate() {
            let want = 2.0 * sigmoid(scaled[r]);
            assert!(
                (c.post[i] - want).abs() < 1e-5,
                "Hpost[{i}] must come from row {r}: {} vs {want}",
                c.post[i]
            );
        }
        let res_scores: Vec<f32> = rows.res().map(|r| scaled[r]).collect();
        let want_res = sinkhorn_knopp(&res_scores, mult, 20, 1e-6);
        for (i, (got, want)) in c.res.iter().zip(&want_res).enumerate() {
            assert!(
                (got - want).abs() < 1e-5,
                "Hres[{i}] must come from the trailing n^2 rows: {got} vs {want}"
            );
        }
        // And the fixture really does distinguish the row ranges: if the
        // pre and res blocks produced the same numbers, the assertions
        // above would hold under a swap too.
        assert!(
            (c.pre[0] - want_res[0]).abs() > 1e-3,
            "the fixture must separate the pre and res row ranges"
        );
    }

    /// `raw` is scaled by `1/r`, the reciprocal RMS of the flattened
    /// residual, so the coefficients depend only on the DIRECTION of the
    /// streams and not their magnitude. Dropping `inv_r` (or replacing it
    /// with a constant) would break exactly this and nothing else a
    /// zero-projection test can see.
    #[test]
    fn the_rmsnorm_reciprocal_makes_the_coefficients_scale_invariant() {
        let (mult, hidden) = (2, 8);
        let rows = MhcRows::new(mult).total();
        let b = block_with_proj(
            mult,
            hidden,
            one_hot_proj(mult, hidden),
            vec![0f32; rows],
            [1.0, 1.0, 1.0],
        );
        let streams = varied_streams(mult * hidden);
        let doubled: Vec<f32> = streams.iter().map(|v| v * 2.0).collect();

        let a = b.coefficients(&streams).unwrap();
        let d = b.coefficients(&doubled).unwrap();
        for (x, y) in a.pre.iter().zip(&d.pre) {
            assert!(
                (x - y).abs() < 1e-5,
                "Hpre must be scale-invariant: {x} vs {y}"
            );
        }
        for (x, y) in a.post.iter().zip(&d.post) {
            assert!(
                (x - y).abs() < 1e-5,
                "Hpost must be scale-invariant: {x} vs {y}"
            );
        }
        for (x, y) in a.res.iter().zip(&d.res) {
            assert!(
                (x - y).abs() < 1e-5,
                "Hres must be scale-invariant: {x} vs {y}"
            );
        }
        // The dynamic term has to actually be doing something, or the
        // invariance above is the trivial kind.
        assert!(
            a.pre.iter().any(|v| (v - 0.5).abs() > 1e-3),
            "the fixture must move the coefficients off their biases: {:?}",
            a.pre
        );
    }

    /// `scale` is `[alpha_pre, alpha_post, alpha_res]`, one gate per row
    /// block. Selecting the wrong element for a row — or using one gate for
    /// all three — is invisible while the three gates are equal, so this
    /// zeroes two of them and checks only the third mapping moves.
    #[test]
    fn each_row_block_uses_its_own_alpha_gate() {
        let (mult, hidden) = (2, 8);
        let base = identity_base(mult);
        let proj = one_hot_proj(mult, hidden);
        let streams = varied_streams(mult * hidden);

        // alpha_pre = 1, alpha_post = alpha_res = 0.
        let gated = block_with_proj(mult, hidden, proj.clone(), base.clone(), [1.0, 0.0, 0.0]);
        let c = gated.coefficients(&streams).unwrap();

        // post and res are bias-only, exactly as if the projection were zero.
        let bias_only = block(mult, hidden, base.clone(), [0.0, 0.0, 0.0]);
        let reference = bias_only.coefficients(&streams).unwrap();
        for (i, (got, want)) in c.post.iter().zip(&reference.post).enumerate() {
            assert!(
                (got - want).abs() < 1e-6,
                "alpha_post = 0 must leave Hpost[{i}] on its bias: {got} vs {want}"
            );
        }
        for (i, (got, want)) in c.res.iter().zip(&reference.res).enumerate() {
            assert!(
                (got - want).abs() < 1e-6,
                "alpha_res = 0 must leave Hres[{i}] on its bias: {got} vs {want}"
            );
        }
        // ...while pre, whose gate is open, does not stay on its bias.
        assert!(
            c.pre
                .iter()
                .zip(&reference.pre)
                .any(|(got, want)| (got - want).abs() > 1e-3),
            "alpha_pre = 1 must move Hpre off its bias: {:?} vs {:?}",
            c.pre,
            reference.pre
        );
    }

    #[test]
    fn a_zero_residual_does_not_divide_by_zero() {
        let (mult, hidden) = (4, 6);
        let b = block(mult, hidden, identity_base(mult), [1.0, 1.0, 1.0]);
        let c = b.coefficients(&vec![0f32; mult * hidden]).unwrap();
        assert!(c.pre.iter().all(|v| v.is_finite()));
        assert!(c.post.iter().all(|v| v.is_finite()));
        assert!(c.res.iter().all(|v| v.is_finite()));
        assert_doubly_stochastic(&c.res, mult, 1e-4);
    }

    #[test]
    fn a_residual_of_the_wrong_width_is_refused() {
        let b = block(4, 6, identity_base(4), [1.0, 1.0, 1.0]);
        let err = b.coefficients(&[0.0; 10]).unwrap_err().to_string();
        assert!(err.contains("24") || err.contains("residual"), "{err}");
    }

    #[test]
    fn read_is_the_pre_weighted_sum_of_streams() {
        let (mult, hidden) = (3, 4);
        let b = block(
            mult,
            hidden,
            vec![0f32; MhcRows::new(mult).total()],
            [0.0; 3],
        );
        let streams: Vec<f32> = (0..mult * hidden).map(|i| i as f32).collect();
        let coeffs = MhcCoefficients {
            pre: vec![1.0, 0.0, 0.5],
            post: vec![0.0; mult],
            res: vec![0.0; mult * mult],
        };
        let got = b.read(&streams, &coeffs).unwrap();
        // stream0 = [0,1,2,3], stream2 = [8,9,10,11]
        assert_eq!(got, vec![4.0, 5.5, 7.0, 8.5]);
    }

    /// `read`, `write` and `collapse` all slice `streams[i * C ..]` once per
    /// stream, so a residual of the wrong width is a panic on a short buffer
    /// and a silently ignored tail on a long one. Only `coefficients` used
    /// to check; all four must.
    #[test]
    fn every_stream_taking_method_checks_the_residual_width() {
        let (mult, hidden) = (3, 4);
        let b = block(mult, hidden, identity_base(mult), [0.0; 3]);
        let coeffs = MhcCoefficients {
            pre: vec![0.0; mult],
            post: vec![0.0; mult],
            res: vec![0.0; mult * mult],
        };
        let short = vec![0f32; mult * hidden - 1];
        let long = vec![0f32; mult * hidden + 1];
        for bad in [short, long] {
            for err in [
                b.coefficients(&bad).unwrap_err(),
                b.read(&bad, &coeffs).unwrap_err(),
                b.write(&bad, &vec![0.0; hidden], &coeffs).unwrap_err(),
                b.collapse(&bad).unwrap_err(),
            ] {
                let msg = err.to_string();
                assert!(
                    msg.contains("12") && msg.contains(&bad.len().to_string()),
                    "the refusal must name expected and actual: {msg}"
                );
            }
        }
    }

    #[test]
    fn write_with_an_identity_mixer_and_no_output_leaves_streams_untouched() {
        let (mult, hidden) = (3, 4);
        let b = block(
            mult,
            hidden,
            vec![0f32; MhcRows::new(mult).total()],
            [0.0; 3],
        );
        let streams: Vec<f32> = (0..mult * hidden).map(|i| i as f32).collect();
        let mut res = vec![0f32; mult * mult];
        for i in 0..mult {
            res[i * mult + i] = 1.0;
        }
        let coeffs = MhcCoefficients {
            pre: vec![0.0; mult],
            post: vec![0.0; mult],
            res,
        };
        assert_eq!(
            b.write(&streams, &vec![9.0; hidden], &coeffs).unwrap(),
            streams
        );
    }

    #[test]
    fn write_mixes_from_the_original_streams_not_the_updated_ones() {
        // A swap mixer: stream 0 must end up as the OLD stream 1 and vice
        // versa. Mixing in place would give both streams the same values.
        let (mult, hidden) = (2, 3);
        let b = block(
            mult,
            hidden,
            vec![0f32; MhcRows::new(mult).total()],
            [0.0; 3],
        );
        let streams = vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0];
        let coeffs = MhcCoefficients {
            pre: vec![0.0; mult],
            post: vec![0.0; mult],
            res: vec![0.0, 1.0, 1.0, 0.0],
        };
        let got = b.write(&streams, &vec![0.0; hidden], &coeffs).unwrap();
        assert_eq!(got, vec![10.0, 20.0, 30.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn write_adds_the_layer_output_scaled_per_stream() {
        let (mult, hidden) = (2, 3);
        let b = block(
            mult,
            hidden,
            vec![0f32; MhcRows::new(mult).total()],
            [0.0; 3],
        );
        let streams = vec![0.0; mult * hidden];
        let coeffs = MhcCoefficients {
            pre: vec![0.0; mult],
            post: vec![1.0, 0.25],
            res: vec![0.0; mult * mult],
        };
        let got = b.write(&streams, &[4.0, 8.0, 12.0], &coeffs).unwrap();
        assert_eq!(got, vec![4.0, 8.0, 12.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn write_rejects_a_layer_output_of_the_wrong_width() {
        let b = block(2, 3, vec![0f32; MhcRows::new(2).total()], [0.0; 3]);
        let coeffs = MhcCoefficients {
            pre: vec![0.0; 2],
            post: vec![0.0; 2],
            res: vec![0.0; 4],
        };
        assert!(b.write(&[0.0; 6], &[1.0, 2.0], &coeffs).is_err());
    }

    #[test]
    fn expand_then_collapse_is_the_identity() {
        let b = block(4, 5, identity_base(4), [0.0; 3]);
        let embedding = vec![1.0, -2.0, 3.5, 0.0, 7.25];
        let streams = b.expand(&embedding);
        assert_eq!(streams.len(), 4 * 5);
        assert_eq!(b.collapse(&streams).unwrap(), embedding);
    }

    #[test]
    fn collapse_averages_the_streams() {
        let b = block(2, 3, identity_base(2), [0.0; 3]);
        let streams = vec![0.0, 2.0, 4.0, 10.0, 20.0, 30.0];
        assert_eq!(b.collapse(&streams).unwrap(), vec![5.0, 11.0, 17.0]);
    }

    #[test]
    fn a_full_step_with_identity_init_reduces_to_a_plain_residual() {
        // With Hres = I and Hpost = 1, mHC must degenerate to
        // x + F(x) on every stream — the property that makes an
        // identity-initialized model equivalent to a plain residual net.
        //
        // Hpost = 1 is the COMPUTED coefficient here, not one assigned over
        // the top of it: `plain_residual_base` sets the post bias to 0 and
        // `2*sigmoid(0)` is exactly 1. Overwriting `coeffs.post` instead
        // would have made the test pass under a broken `post` row range or
        // a missing factor of 2.
        let (mult, hidden) = (4, 3);
        let b = block(mult, hidden, plain_residual_base(mult), [0.0; 3]);
        let embedding = vec![1.0, 2.0, 3.0];
        let streams = b.expand(&embedding);
        let coeffs = b.coefficients(&streams).unwrap();
        for v in &coeffs.post {
            assert!(
                (v - 1.0).abs() < 1e-6,
                "identity init must give Hpost = 2*sigmoid(0) = 1: {v}"
            );
        }
        let layer_out = vec![0.5, -1.0, 2.0];
        let next = b.write(&streams, &layer_out, &coeffs).unwrap();
        let collapsed = b.collapse(&next).unwrap();
        for (i, v) in collapsed.iter().enumerate() {
            let expected = embedding[i] + layer_out[i];
            assert!(
                (v - expected).abs() < 1e-3,
                "channel {i}: {v} vs {expected}"
            );
        }
    }

    #[test]
    fn depth_does_not_amplify_the_stream_mean() {
        // Compose many layers with data-dependent mixers and no layer
        // output: the mean across streams must not run away. This is the
        // stability claim the manifold constraint is for.
        //
        // The projection is NON-ZERO on purpose. With a zero one the
        // coefficients are a constant function of the streams, the same
        // matrix comes back all 64 iterations, and the test would pass just
        // as well if `sinkhorn_knopp` returned the identity — which is not
        // the claim. That the mixer really varies is asserted below.
        //
        // What is asserted is NOT exact mean preservation. As the module
        // header says, Eq (9) leaves the rows exact and the columns
        // carrying the convergence error, and mean preservation is a column
        // property — so 64 composed layers accumulate 64 column errors.
        // The claim that separates a doubly stochastic mixer from an
        // unconstrained one is that this stays a small bounded offset
        // rather than compounding, and that it is convergence error:
        // running the same 64 layers with a better-converged Sinkhorn must
        // shrink it several-fold.
        let (mult, hidden) = (4, 4);
        let rows = MhcRows::new(mult).total();
        let cols = mult * hidden;
        // Row r reads element (r * 5) % (n*C): a spread-out, non-symmetric
        // read so successive states produce visibly different mixers.
        let mut proj = vec![0f32; rows * cols];
        for r in 0..rows {
            proj[r * cols + (r * 5) % cols] = 0.6;
        }
        let mean_of = |s: &[f32]| -> Vec<f32> {
            (0..hidden)
                .map(|j| (0..mult).map(|i| s[i * hidden + j]).sum::<f32>() / mult as f32)
                .collect()
        };
        let start: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.3 - 2.0).collect();
        let before = mean_of(&start);

        // Worst per-channel drift after 64 layers, plus the mixer at
        // iteration 0 and iteration 32 so the data-dependence is visible.
        let run = |iters: usize| -> (f32, Vec<f32>, Vec<f32>) {
            let b = block_with_proj_iters(
                mult,
                hidden,
                proj.clone(),
                identity_base(mult),
                [0.5, 0.5, 0.5],
                iters,
            );
            let mut streams = start.clone();
            let (mut first_res, mut mid_res) = (Vec::new(), Vec::new());
            for step in 0..64 {
                let c = b.coefficients(&streams).unwrap();
                if step == 0 {
                    first_res = c.res.clone();
                } else if step == 32 {
                    mid_res = c.res.clone();
                }
                streams = b.write(&streams, &vec![0.0; hidden], &c).unwrap();
                assert!(streams.iter().all(|v| v.is_finite()));
            }
            let drift = before
                .iter()
                .zip(&mean_of(&streams))
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            (drift, first_res, mid_res)
        };

        let (drift_20, first_res, mid_res) = run(20);
        let (drift_400, _, _) = run(400);

        assert_ne!(
            first_res, mid_res,
            "the mixer must be data-dependent, or this proves nothing about \
             composing DIFFERENT doubly stochastic matrices"
        );
        // Bounded, not compounding: 64 layers of an UNCONSTRAINED mixer with
        // these coefficients would leave the mean nowhere near its start.
        assert!(
            drift_20 < 0.05,
            "64 layers must not run the stream mean away: drift {drift_20}"
        );
        // ...and it is convergence error, not instability of the mechanism:
        // a better-converged Sinkhorn shrinks it several-fold. It does not
        // go to zero, and the assertion does not ask it to — the mixer is a
        // function of the streams, so changing `iters` changes the
        // trajectory as well as the per-step error, and the two runs are
        // eventually comparing different states rather than the same state
        // at two accuracies.
        assert!(
            drift_400 * 2.0 < drift_20,
            "a better-converged Sinkhorn must shrink the drift: \
             {drift_20} -> {drift_400}"
        );
    }

    // ---------------- the measurement the layout rests on ----------------

    /// Re-runs the 90/90 row-layout measurement quoted in this module's
    /// header against the real checkpoint.
    ///
    /// `row_layout_splits_pre_post_then_res` only restates the conclusion —
    /// it would pass just as happily if the measurement had come out the
    /// other way. This is the measurement itself: for every mHC block in
    /// the model, reshape the LEADING `n^2` bias rows and the TRAILING
    /// `n^2` bias rows as `[n, n]` and count how many of the two give a
    /// per-row argmax on the diagonal, which is what an identity-
    /// initialized `Hres` looks like. The trailing block must win 90/0.
    ///
    /// Gated because the checkpoint is hundreds of gigabytes and lives only
    /// on the Spark nodes:
    ///
    /// ```text
    /// GLM5_NEXT_MODEL_PATH=~/models/GLM-5.3-Flash-NVFP4 \
    ///     cargo test --lib -- --ignored real_checkpoint_mhc_row_layout
    /// ```
    // `#[ignore]`, not an early `return`: returning early reports "ok", so
    // a CI run without the checkpoint would show this verification as
    // passing when it never executed.
    #[test]
    #[ignore = "needs GLM5_NEXT_MODEL_PATH pointing at a GLM-5.3-Flash checkpoint"]
    fn real_checkpoint_mhc_row_layout() {
        use crate::safetensors::{SafeTensorsDtype, ShardedSafeTensors};

        let dir = std::env::var("GLM5_NEXT_MODEL_PATH")
            .expect("GLM5_NEXT_MODEL_PATH must be set to run this test");
        let files =
            ShardedSafeTensors::open(std::path::Path::new(&dir)).expect("open the checkpoint");

        // `hc_*_base` is the static bias, one per mHC block; every layer has
        // an attention block and an FFN block.
        let base_of = |name: &str| -> Vec<f32> {
            let info = files
                .tensor_info(name)
                .unwrap_or_else(|| panic!("{name} missing from the checkpoint"));
            assert_eq!(
                info.dtype,
                SafeTensorsDtype::F32,
                "{name} is stored as {:?}; this measurement reads it as f32",
                info.dtype
            );
            let bytes = files.tensor_data(name).expect("bias payload");
            let (words, rest) = bytes.as_chunks::<4>();
            assert!(rest.is_empty(), "{name} is not a whole number of f32");
            words.iter().copied().map(f32::from_le_bytes).collect()
        };

        // How many rows of an [n, n] block put their argmax on the diagonal.
        let diagonal_rows = |block: &[f32], n: usize| -> usize {
            (0..n)
                .filter(|&r| {
                    let row = &block[r * n..(r + 1) * n];
                    let argmax = row
                        .iter()
                        .enumerate()
                        .fold((0usize, f32::NEG_INFINITY), |best, (c, v)| {
                            if *v > best.1 { (c, *v) } else { best }
                        })
                        .0;
                    argmax == r
                })
                .count()
        };

        let (mut leading_identity, mut trailing_identity, mut blocks) = (0usize, 0usize, 0usize);
        let mut layer = 0usize;
        loop {
            let probe = format!("model.language_model.layers.{layer}.hc_attn_base");
            if files.tensor_info(&probe).is_none() {
                break;
            }
            for kind in ["attn", "ffn"] {
                let base = base_of(&format!(
                    "model.language_model.layers.{layer}.hc_{kind}_base"
                ));
                // Recover n from n^2 + 2n = len, i.e. n = sqrt(len + 1) - 1.
                let n = ((base.len() + 1) as f64).sqrt().round() as usize - 1;
                let rows = MhcRows::new(n);
                assert_eq!(
                    rows.total(),
                    base.len(),
                    "layer {layer} {kind}: {} rows is not n^2 + 2n for any n",
                    base.len()
                );
                let square = n * n;
                if diagonal_rows(&base[..square], n) == n {
                    leading_identity += 1;
                }
                if diagonal_rows(&base[base.len() - square..], n) == n {
                    trailing_identity += 1;
                }
                // The trailing block is what `MhcRows::res` actually slices.
                assert_eq!(rows.res(), (base.len() - square)..base.len());
                blocks += 1;
            }
            layer += 1;
        }

        eprintln!(
            "mHC row layout over {blocks} blocks in {layer} layers: \
             leading n^2 identity {leading_identity}/{blocks}, \
             trailing n^2 identity {trailing_identity}/{blocks}"
        );
        assert!(blocks > 0, "found no hc_*_base tensors under {dir}");
        assert_eq!(
            trailing_identity, blocks,
            "the residual mixer must be the TRAILING n^2 rows in every block"
        );
        assert_eq!(
            leading_identity, 0,
            "the leading n^2 rows must NOT look like an identity mixer, or \
             the measurement does not discriminate between the two layouts"
        );
    }

    /// The head is a sigmoid-weighted collapse, not a mean: with a
    /// selecting projection the output is the per-stream sigmoid weights
    /// times the streams, plus the eps floor. Hand-computed (r =
    /// sqrt(7.5 + 1e-6), w0 = sigmoid(1/r) + eps, w1 = sigmoid(4/r) +
    /// eps), so a plain-mean implementation fails far outside tolerance.
    #[test]
    fn head_collapses_with_sigmoid_weights_not_a_mean() {
        let streams = vec![1.0f32, 2.0, 3.0, 4.0];
        // Row 0 selects streams[0] (= 1), row 1 selects streams[3] (= 4).
        let proj = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], vec![2, 4]).unwrap();
        let base = Tensor::from_f32(&[0.0, 0.0], vec![2]).unwrap();
        let scale = Tensor::from_f32(&[1.0], vec![1]).unwrap();
        let head = MhcHead::new(proj, &base, &scale, 2, 2, 1e-6).unwrap();
        let got = head.forward(&streams).unwrap();
        let r = (7.5f32 + 1e-6).sqrt();
        let w0 = 1.0 / (1.0 + (-1.0 / r).exp()) + 1e-6;
        let w1 = 1.0 / (1.0 + (-4.0 / r).exp()) + 1e-6;
        let want = [w0 * 1.0 + w1 * 3.0, w0 * 2.0 + w1 * 4.0];
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!((g - w).abs() < 1e-5, "dim {i}: got {g}, want {w}");
        }
        // A mean would give [2.0, 3.0]; the weighted head must differ.
        assert!((got[0] - 2.0).abs() > 0.5);
    }

    /// Head constructor rejects misshapen tensors loudly: a transposed
    /// projection, a short base, a non-scalar scale, and a zero mult.
    #[test]
    fn head_rejects_bad_geometry() {
        let proj = Tensor::from_f32(&[0.0; 8], vec![2, 4]).unwrap();
        let base = Tensor::from_f32(&[0.0, 0.0], vec![2]).unwrap();
        let scale = Tensor::from_f32(&[1.0], vec![1]).unwrap();
        assert!(MhcHead::new(proj.clone(), &base, &scale, 2, 2, 1e-6).is_ok());
        // Transposed projection [4, 2].
        let t = Tensor::from_f32(&[0.0; 8], vec![4, 2]).unwrap();
        assert!(MhcHead::new(t, &base, &scale, 2, 2, 1e-6).is_err());
        // Short base.
        let b1 = Tensor::from_f32(&[0.0], vec![1]).unwrap();
        assert!(MhcHead::new(proj.clone(), &b1, &scale, 2, 2, 1e-6).is_err());
        // Non-scalar scale.
        let s3 = Tensor::from_f32(&[1.0, 1.0, 1.0], vec![3]).unwrap();
        assert!(MhcHead::new(proj.clone(), &base, &s3, 2, 2, 1e-6).is_err());
        // Zero mult / non-finite or negative eps.
        assert!(MhcHead::new(proj.clone(), &base, &scale, 0, 2, 1e-6).is_err());
        assert!(MhcHead::new(proj.clone(), &base, &scale, 2, 2, f32::NAN).is_err());
        let err = MhcHead::new(proj.clone(), &base, &scale, 2, 2, -1.0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("eps"), "{err}");
        // Non-F32 tensors are rejected by name, not by shape: every shape
        // below is the correct geometry, so only the dtype check can fire.
        // The projection dtype is read lazily in `forward`, so a Q8_0
        // projection builds fine and fails on the collapse instead.
        let proj_q8 = Tensor::zeros(vec![2, 4], crate::tensor::DType::Q8_0);
        let head_q8 = MhcHead::new(proj_q8, &base, &scale, 2, 2, 1e-6).unwrap();
        let err = head_q8
            .forward(&[1.0, 2.0, 3.0, 4.0])
            .unwrap_err()
            .to_string();
        assert!(err.contains("hc_head_fn must be f32"), "{err}");
        let base_f16 = Tensor::zeros(vec![2], crate::tensor::DType::F16);
        let err = MhcHead::new(proj.clone(), &base_f16, &scale, 2, 2, 1e-6)
            .unwrap_err()
            .to_string();
        assert!(err.contains("hc_head_base must be f32"), "{err}");
        let scale_f16 = Tensor::zeros(vec![1], crate::tensor::DType::F16);
        let err = MhcHead::new(proj.clone(), &base, &scale_f16, 2, 2, 1e-6)
            .unwrap_err()
            .to_string();
        assert!(err.contains("hc_head_scale must be f32"), "{err}");
        // Wrong-width streams.
        let head = MhcHead::new(proj.clone(), &base, &scale, 2, 2, 1e-6).unwrap();
        assert!(head.forward(&[1.0, 2.0, 3.0]).is_err());
    }
}
