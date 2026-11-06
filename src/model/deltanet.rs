//! Gated DeltaNet (linear attention with delta rule) for Qwen3Next recurrent layers.
//!
//! Implements the autoregressive path of the delta rule used by the
//! Qwen3Next/Qwen3.8 Gated DeltaNet layers.
//!
//! The state update per value head:
//!   S_t = S_{t-1} * exp(gate) + beta * (v - S_{t-1}^T @ k) ⊗ k^T
//!   output = S_t @ q
//!
//! Where gate = softplus(alpha + dt_bias) * ssm_a (negative → decay).

use crate::backend::Backend;
use crate::tensor::{DType, Tensor};

use super::error::ModelResult;
use super::layers::{Linear, RMSNorm};
use super::mamba::{MambaConfig, MambaState};

/// Configuration for a DeltaNet layer, derived from GGUF SSM metadata.
#[derive(Debug, Clone)]
pub struct DeltaNetConfig {
    pub d_inner: usize,
    pub d_state: usize,
    pub num_v_heads: usize,
    pub num_k_heads: usize,
    pub head_v_dim: usize,
    pub head_k_dim: usize,
    pub conv_kernel: usize,
    pub qkv_dim: usize,
    /// Output-gate activation. Qwen3Next/Qwen3.5 use silu; Qwen3.8
    /// (qwen4exp) uses sigmoid.
    pub gate_activation: DeltaNetGateActivation,
    /// Epsilon for the per-head L2 normalization of Q and K inside the GDN
    /// layer. Every architecture uses [`DEFAULT_NORM_EPS`]: the reference's
    /// delta-rule kernels L2-normalize with a hard-coded `eps=1e-6`, not the
    /// model's `layer_norm_rms_epsilon` (that epsilon only scales the
    /// post-recurrence gated output norm, `ssm_norm`).
    ///
    /// [`DEFAULT_NORM_EPS`]: DeltaNetConfig::DEFAULT_NORM_EPS
    pub norm_eps: f32,
}

impl DeltaNetConfig {
    /// The GDN Q/K L2 epsilon, matching the reference delta-rule kernels'
    /// hard-coded `1e-6`.
    pub const DEFAULT_NORM_EPS: f32 = 1e-6;
}

/// Output-gate activation for the gated DeltaNet.
///
/// [`Silu`](DeltaNetGateActivation::Silu) preserves the Qwen3Next/Qwen3.5
/// behaviour and is the [`Default`]; [`Sigmoid`](DeltaNetGateActivation::Sigmoid)
/// is qwen4exp-specific.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeltaNetGateActivation {
    #[default]
    Silu,
    Sigmoid,
}

/// Beta/alpha projection: combined or separate (Qwen3.5 uses separate tensors).
// One instance per DeltaNet layer; the ~240-byte variant size gap is irrelevant
// at that count and boxing would complicate every access site.
#[allow(clippy::large_enum_variant)]
pub enum BetaAlphaProjection {
    /// Combined beta+alpha projection (Qwen3Next DeltaNet): [hidden_size, 2 * num_v_heads]
    Combined(Linear),
    /// Separate beta and alpha projections (Qwen3.5): each [hidden_size, num_v_heads]
    Separate { beta: Linear, alpha: Linear },
}

/// Gated DeltaNet layer for recurrent (non-attention) layers.
pub struct DeltaNetLayer {
    pub config: DeltaNetConfig,
    /// Combined QKV projection [hidden_size, qkv_dim]
    pub attn_qkv: Linear,
    /// Output gate projection [hidden_size, d_inner]
    pub attn_gate: Linear,
    /// Beta + Alpha projection (combined or separate)
    pub ssm_ba: BetaAlphaProjection,
    /// 1D convolution kernel [conv_kernel, qkv_dim]
    pub ssm_conv1d_weight: Tensor,
    /// Decay multiplier per value head `[num_v_heads]` (negative values → state decays)
    pub ssm_a: Tensor,
    /// Decay bias per value head `[num_v_heads]`
    pub ssm_dt_bias: Tensor,
    /// Per-head output RMS normalization `[head_v_dim]`
    pub ssm_norm: RMSNorm,
    /// Output projection [d_inner, hidden_size]
    pub ssm_out: Linear,
}

impl std::fmt::Debug for DeltaNetLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeltaNetLayer")
            .field("config", &self.config)
            .finish()
    }
}

/// Per-layer recurrent state for DeltaNet.
#[derive(Debug, Clone)]
pub struct DeltaNetState {
    /// Convolution ring buffer: last (kernel_size - 1) QKV vectors.
    /// Layout: [(kernel_size - 1), qkv_dim] stored as [(kernel_size-1) * qkv_dim]
    pub conv_state: Vec<f32>,
    /// SSM state matrices: one [head_v_dim, head_k_dim] per value head.
    /// Flat: [num_v_heads * head_v_dim * head_k_dim]
    pub ssm_state: Vec<f32>,
}

/// Per-layer recurrent state: either DeltaNet (Qwen3Next) or Mamba.
#[derive(Debug, Clone)]
pub enum RecurrentLayerState {
    DeltaNet(DeltaNetState),
    Mamba(MambaState),
    Mamba2(super::mamba2::Mamba2State),
}

impl RecurrentLayerState {
    pub fn reset(&mut self) {
        match self {
            Self::DeltaNet(ds) => {
                ds.conv_state.fill(0.0);
                ds.ssm_state.fill(0.0);
            }
            Self::Mamba(ms) => ms.reset(),
            Self::Mamba2(ms) => ms.reset(),
        }
    }
}

/// Configuration for recurrent layers (DeltaNet or Mamba).
#[derive(Debug, Clone)]
pub enum RecurrentConfig {
    DeltaNet(DeltaNetConfig),
    Mamba(MambaConfig),
    Mamba2(super::mamba2::Mamba2Config),
}

impl RecurrentConfig {
    /// `(conv_state, ssm_state)` f32 lengths of one recurrent layer's state.
    pub fn layer_state_lens(&self) -> (usize, usize) {
        match self {
            Self::DeltaNet(c) => (
                c.conv_kernel.saturating_sub(1) * c.qkv_dim,
                c.num_v_heads * c.head_v_dim * c.head_k_dim,
            ),
            Self::Mamba(c) => (
                c.conv_kernel.saturating_sub(1) * c.d_inner,
                c.d_inner * c.d_state,
            ),
            Self::Mamba2(c) => (
                c.conv_kernel.saturating_sub(1) * c.conv_channels(),
                c.n_heads * c.head_dim * c.d_state,
            ),
        }
    }

    /// Bytes of one recurrent layer's state (both buffers, f32).
    pub fn layer_state_bytes(&self) -> u64 {
        let (conv, ssm) = self.layer_state_lens();
        (conv + ssm) as u64 * 4
    }
}

/// Recurrent state for all layers (Qwen3Next DeltaNet or Mamba).
#[derive(Debug, Clone)]
pub struct RecurrentState {
    pub states: Vec<Option<RecurrentLayerState>>,
}

impl RecurrentState {
    pub fn new(num_layers: usize, is_recurrent: &[bool], config: &RecurrentConfig) -> Self {
        let states = (0..num_layers)
            .map(|i| {
                if i < is_recurrent.len() && is_recurrent[i] {
                    Some(match config {
                        RecurrentConfig::DeltaNet(_) => {
                            let (conv_len, ssm_len) = config.layer_state_lens();
                            RecurrentLayerState::DeltaNet(DeltaNetState {
                                conv_state: vec![0.0; conv_len],
                                ssm_state: vec![0.0; ssm_len],
                            })
                        }
                        RecurrentConfig::Mamba(c) => RecurrentLayerState::Mamba(MambaState::new(c)),
                        RecurrentConfig::Mamba2(c) => {
                            RecurrentLayerState::Mamba2(super::mamba2::Mamba2State::new(c))
                        }
                    })
                } else {
                    None
                }
            })
            .collect();
        Self { states }
    }

    pub fn reset(&mut self) {
        for s in self.states.iter_mut().flatten() {
            s.reset();
        }
    }
}

impl DeltaNetLayer {
    /// Forward pass for a single token (autoregressive decode).
    ///
    /// x: `[hidden_size]`
    /// state: mutable DeltaNetState for this layer
    /// Returns: `[hidden_size]`
    pub fn forward(
        &self,
        x: &Tensor,
        state: &mut DeltaNetState,
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        let cfg = &self.config;
        let hidden_size = x.shape().last().copied().unwrap_or(0);

        // 1. Project to QKV space and gate (z)
        let mut qkv = Tensor::zeros(vec![cfg.qkv_dim], DType::F32);
        self.attn_qkv.forward(x, &mut qkv, backend)?;

        let mut z_raw = Tensor::zeros(vec![cfg.d_inner], DType::F32);
        self.attn_gate.forward(x, &mut z_raw, backend)?;

        // 2. Project to beta/alpha
        let qkv_data = qkv.as_f32()?.to_vec();

        let mut beta = vec![0.0f32; cfg.num_v_heads];
        let mut alpha = vec![0.0f32; cfg.num_v_heads];

        match &self.ssm_ba {
            BetaAlphaProjection::Combined(ba_proj) => {
                // Combined ssm_ba projection (Qwen3Next): output is
                // [beta_0..beta_{V-1}, alpha_0..alpha_{V-1}] in flat v-head
                // order, consumed per value head below. It is unrelated to the
                // Q/K head expansion (HF repeats K heads per value head with
                // `v / kv_ratio`).
                let mut ba_raw = Tensor::zeros(vec![cfg.num_v_heads * 2], DType::F32);
                ba_proj.forward(x, &mut ba_raw, backend)?;
                let ba_data = ba_raw.as_f32()?;

                for vh in 0..cfg.num_v_heads {
                    beta[vh] = sigmoid(ba_data[vh]);
                    alpha[vh] = ba_data[cfg.num_v_heads + vh];
                }
            }
            BetaAlphaProjection::Separate {
                beta: beta_proj,
                alpha: alpha_proj,
            } => {
                let mut beta_raw = Tensor::zeros(vec![cfg.num_v_heads], DType::F32);
                let mut alpha_raw = Tensor::zeros(vec![cfg.num_v_heads], DType::F32);
                beta_proj.forward(x, &mut beta_raw, backend)?;
                alpha_proj.forward(x, &mut alpha_raw, backend)?;
                let beta_data = beta_raw.as_f32()?;
                let alpha_data = alpha_raw.as_f32()?;
                for h in 0..cfg.num_v_heads {
                    beta[h] = sigmoid(beta_data[h]);
                    alpha[h] = alpha_data[h];
                }
            }
        }

        // 3. Compute gate (decay): gate = softplus(alpha + dt_bias) * ssm_a
        let ssm_a_data = self.ssm_a.as_f32()?;
        let dt_bias_data = self.ssm_dt_bias.as_f32()?;
        let mut gate = vec![0.0f32; cfg.num_v_heads];
        for h in 0..cfg.num_v_heads {
            gate[h] = softplus(alpha[h] + dt_bias_data[h]) * ssm_a_data[h];
        }

        // 4. Causal 1D convolution on QKV
        let conv_out = self.apply_conv1d(&qkv_data, state)?;

        // 5. Apply SiLU to the convolution output
        let mut conv_silu: Vec<f32> = conv_out.iter().map(|&x| silu(x)).collect();

        // 6. Split into Q, K, V and apply L2 normalization
        let q_dim = cfg.num_k_heads * cfg.head_k_dim;
        let k_dim = cfg.num_k_heads * cfg.head_k_dim;

        let (q_raw, rest) = conv_silu.split_at_mut(q_dim);
        let (k_raw, v_raw) = rest.split_at_mut(k_dim);

        let l2_eps = cfg.norm_eps;

        // L2-normalize Q and K per head
        for h in 0..cfg.num_k_heads {
            let offset = h * cfg.head_k_dim;
            l2_normalize_inplace(&mut q_raw[offset..offset + cfg.head_k_dim], l2_eps);
            l2_normalize_inplace(&mut k_raw[offset..offset + cfg.head_k_dim], l2_eps);
        }

        // Scale Q by 1/sqrt(head_k_dim) for the delta rule retrieval.
        let q_scale = 1.0 / (cfg.head_k_dim as f32).sqrt();
        for q in q_raw.iter_mut() {
            *q *= q_scale;
        }

        // 7. Repeat Q and K if num_k_heads != num_v_heads. The reference
        // repeats each key head `kv_ratio` times in place:
        // `query.repeat_interleave(num_v_heads // num_k_heads, dim=2)`
        // (HF `Qwen4ExpTextGatedDeltaNet.forward`; the identical line is in
        // `Qwen3NextGatedDeltaNet`). Expanded v-head `v` therefore maps to
        // k-head `v / kv_ratio`, giving the interleaved layout
        // [h0,h0,h0,h1,h1,h1,...], not a tiled [h0..hN,h0..hN,...].
        let q_expanded: Vec<f32>;
        let k_expanded: Vec<f32>;
        let kv_ratio = cfg.num_v_heads / cfg.num_k_heads.max(1);
        if cfg.num_k_heads != cfg.num_v_heads {
            q_expanded = repeat_interleave(q_raw, cfg.num_k_heads, cfg.head_k_dim, kv_ratio);
            k_expanded = repeat_interleave(k_raw, cfg.num_k_heads, cfg.head_k_dim, kv_ratio);
        } else {
            q_expanded = q_raw.to_vec();
            k_expanded = k_raw.to_vec();
        }

        // 8. Delta rule update per value head
        let mut output = vec![0.0f32; cfg.d_inner];

        for vh in 0..cfg.num_v_heads {
            let s_offset = vh * cfg.head_v_dim * cfg.head_k_dim;
            let v_offset = vh * cfg.head_v_dim;
            let q_offset = vh * cfg.head_k_dim;
            let k_offset = vh * cfg.head_k_dim;
            let o_offset = vh * cfg.head_v_dim;

            let s = &mut state.ssm_state[s_offset..s_offset + cfg.head_v_dim * cfg.head_k_dim];

            // Decay state: s = s * exp(gate[vh])
            let decay = gate[vh].exp().min(1e10);
            for x in s.iter_mut() {
                *x *= decay;
            }

            // sk = s^T @ k  → [head_v_dim]
            let mut sk = vec![0.0f32; cfg.head_v_dim];
            #[allow(clippy::needless_range_loop)]
            for vi in 0..cfg.head_v_dim {
                let row_start = vi * cfg.head_k_dim;
                let mut dot = 0.0f32;
                for ki in 0..cfg.head_k_dim {
                    dot += s[row_start + ki] * k_expanded[k_offset + ki];
                }
                sk[vi] = dot;
            }

            // delta = (v - sk) * beta[vh]  → [head_v_dim]
            let b = beta[vh];
            let mut delta = vec![0.0f32; cfg.head_v_dim];
            #[allow(clippy::needless_range_loop)]
            for vi in 0..cfg.head_v_dim {
                delta[vi] = (v_raw[v_offset + vi] - sk[vi]) * b;
            }

            // State update: s += delta @ k^T  → outer product
            #[allow(clippy::needless_range_loop)]
            for vi in 0..cfg.head_v_dim {
                let row_start = vi * cfg.head_k_dim;
                for ki in 0..cfg.head_k_dim {
                    s[row_start + ki] += delta[vi] * k_expanded[k_offset + ki];
                }
            }

            // Output: o = s @ q  → [head_v_dim]
            for vi in 0..cfg.head_v_dim {
                let row_start = vi * cfg.head_k_dim;
                let mut dot = 0.0f32;
                for ki in 0..cfg.head_k_dim {
                    dot += s[row_start + ki] * q_expanded[q_offset + ki];
                }
                output[o_offset + vi] = dot;
            }
        }

        // 9. Gated normalization: per-head rms_norm(output) * gate(z)
        //
        // The norm weight has shape [head_v_dim] and is applied identically
        // within each value head. The z gate (from attn_gate projection) has
        // shape [d_inner] and modulates each output element.
        let norm_w = self.ssm_norm.weight.as_f32()?;
        let norm_eps = self.ssm_norm.eps;
        let z_data = z_raw.as_f32()?;

        for vh in 0..cfg.num_v_heads {
            let offset = vh * cfg.head_v_dim;
            let ss: f32 = output[offset..offset + cfg.head_v_dim]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                / cfg.head_v_dim as f32;
            let rms_inv = 1.0 / (ss + norm_eps).sqrt();
            for d in 0..cfg.head_v_dim {
                let normed = output[offset + d] * rms_inv * norm_w[d];
                output[offset + d] =
                    normed * gate_activation(cfg.gate_activation, z_data[offset + d]);
            }
        }

        // 10. Output projection
        let output_tensor = Tensor::from_f32(&output, vec![cfg.d_inner])?;
        let mut result = Tensor::zeros(vec![hidden_size], DType::F32);
        self.ssm_out.forward(&output_tensor, &mut result, backend)?;

        Ok(result)
    }

    /// Apply 1D causal depthwise convolution using the ring buffer state.
    ///
    /// State holds the last (kernel_size - 1) inputs. The convolution uses
    /// the state positions for kernel taps 0..ks-2, and the current input qkv
    /// for the final tap (ks-1). The state is updated AFTER the convolution.
    ///
    /// Conv weight layout: [kernel_size, channels] → data[ch * kernel_size + ki]
    fn apply_conv1d(&self, qkv: &[f32], state: &mut DeltaNetState) -> ModelResult<Vec<f32>> {
        let cfg = &self.config;
        let channels = cfg.qkv_dim;
        let ks = cfg.conv_kernel;
        let buf_len = ks - 1;

        let conv_w = self.ssm_conv1d_weight.as_f32()?;

        // Depthwise 1D convolution: out[ch] = sum_k(input[k][ch] * weight[ch][k])
        // State holds positions [t-(ks-1), ..., t-1], current qkv is position t
        let mut out = vec![0.0f32; channels];

        for ch in 0..channels {
            let mut sum = 0.0f32;
            for ki in 0..buf_len {
                sum += state.conv_state[ki * channels + ch] * conv_w[ch * ks + ki];
            }
            sum += qkv[ch] * conv_w[ch * ks + (ks - 1)];
            out[ch] = sum;
        }

        // Update state: shift left and append current qkv
        if buf_len > 1 {
            state
                .conv_state
                .copy_within(channels..buf_len * channels, 0);
        }
        let last_start = (buf_len - 1) * channels;
        state.conv_state[last_start..last_start + channels].copy_from_slice(qkv);

        Ok(out)
    }
}

/// Expand Q/K heads for GQA as `torch.repeat_interleave(repeat, dim=head)`:
/// each of `num_heads` rows is repeated `repeat` times consecutively, so
/// `[h0, h1]` with `repeat = 3` flattens to `[h0,h0,h0,h1,h1,h1]`.
///
/// The reference applies `repeat_interleave` to the `[.., num_k_heads,
/// head_dim]` query/key in `Qwen4ExpTextGatedDeltaNet.forward` (and in
/// `Qwen3NextGatedDeltaNet`), so expanded v-head `v` reads k-head
/// `v / repeat`.
fn repeat_interleave(data: &[f32], num_heads: usize, head_dim: usize, repeat: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; num_heads * repeat * head_dim];
    for h in 0..num_heads {
        for r in 0..repeat {
            let dst = (h * repeat + r) * head_dim;
            out[dst..dst + head_dim].copy_from_slice(&data[h * head_dim..(h + 1) * head_dim]);
        }
    }
    out
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn gate_activation(kind: DeltaNetGateActivation, x: f32) -> f32 {
    match kind {
        DeltaNetGateActivation::Silu => silu(x),
        DeltaNetGateActivation::Sigmoid => sigmoid(x),
    }
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn l2_normalize_inplace(v: &mut [f32], eps: f32) {
    let sum_sq: f32 = v.iter().map(|x| x * x).sum();
    let norm = (sum_sq + eps).sqrt();
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// Test-only constructor: a [`DeltaNetConfig`] whose gate activation is the
/// enum default, so the default-behaviour test does not hard-code the variant.
#[cfg(test)]
impl DeltaNetConfig {
    fn default_for_test() -> Self {
        Self {
            d_inner: 0,
            d_state: 0,
            num_v_heads: 0,
            num_k_heads: 0,
            head_v_dim: 0,
            head_k_dim: 0,
            conv_kernel: 0,
            qkv_dim: 0,
            gate_activation: DeltaNetGateActivation::default(),
            norm_eps: Self::DEFAULT_NORM_EPS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_state_lens_match_mamba_allocations() {
        let mamba = MambaConfig {
            d_inner: 12,
            d_state: 5,
            dt_rank: 3,
            conv_kernel: 4,
        };
        let state = MambaState::new(&mamba);
        let rc = RecurrentConfig::Mamba(mamba);
        assert_eq!(
            rc.layer_state_lens(),
            (state.conv_state.len(), state.ssm_state.len())
        );
        let mamba2 = super::super::mamba2::Mamba2Config {
            d_inner: 16,
            d_state: 4,
            n_heads: 4,
            head_dim: 4,
            n_groups: 2,
            conv_kernel: 4,
        };
        let state = super::super::mamba2::Mamba2State::new(&mamba2);
        let rc = RecurrentConfig::Mamba2(mamba2);
        assert_eq!(
            rc.layer_state_lens(),
            (state.conv_state.len(), state.ssm_state.len())
        );
        assert_eq!(
            rc.layer_state_bytes(),
            4 * (state.conv_state.len() + state.ssm_state.len()) as u64
        );
    }

    #[test]
    fn delta_net_gate_activation_silu_is_the_default() {
        assert_eq!(
            DeltaNetConfig::default_for_test().gate_activation,
            DeltaNetGateActivation::Silu
        );
    }

    /// Qwen3Next/Qwen3.5 keep the pre-existing hardcoded GDN L2 epsilon
    /// (`1e-6`); only Qwen4Exp swaps in the model's `layer_norm_rms_epsilon`.
    #[test]
    fn delta_net_norm_epsilon_defaults_to_1e_6() {
        assert_eq!(DeltaNetConfig::DEFAULT_NORM_EPS, 1e-6);
        assert_eq!(
            DeltaNetConfig::default_for_test().norm_eps,
            DeltaNetConfig::DEFAULT_NORM_EPS
        );
    }

    #[test]
    fn sigmoid_gate_differs_from_silu() {
        // silu(2) = 2/(1+e^-2) ≈ 1.7616; sigmoid(2) ≈ 0.8808
        let s = gate_activation(DeltaNetGateActivation::Silu, 2.0);
        let g = gate_activation(DeltaNetGateActivation::Sigmoid, 2.0);
        assert!((s - 1.7616).abs() < 1e-3, "silu got {s}");
        assert!((g - 0.8808).abs() < 1e-3, "sigmoid got {g}");
        assert!((s - g).abs() > 0.5, "the two gates must not coincide");
    }

    #[test]
    fn test_silu() {
        assert!((silu(0.0) - 0.0).abs() < 1e-6);
        assert!((silu(1.0) - 0.7310586).abs() < 1e-4);
    }

    #[test]
    fn test_sigmoid() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_softplus() {
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-3);
        assert!((softplus(25.0) - 25.0).abs() < 1e-6);
    }

    #[test]
    fn test_l2_normalize() {
        let mut v = vec![3.0, 4.0];
        l2_normalize_inplace(&mut v, 1e-6);
        assert!((v[0] - 0.6).abs() < 1e-4);
        assert!((v[1] - 0.8).abs() < 1e-4);
    }

    /// The expansion must match the reference's `repeat_interleave`, not a
    /// tiled repeat: for `[h0, h1]` (2 k-heads) and `kv_ratio = 3` the
    /// expected flat stream is HF
    /// `torch.tensor([[[[1,2],[3,4]]]]).repeat_interleave(3, dim=2)`
    /// = `[1,2, 1,2, 1,2, 3,4, 3,4, 3,4]` (v-head `v` reads k-head `v / 3`).
    #[test]
    fn test_repeat_interleave_matches_hf() {
        let data = vec![1.0, 2.0, 3.0, 4.0]; // 2 heads, dim=2
        let out = repeat_interleave(&data, 2, 2, 3); // 3x → 6 heads
        assert_eq!(
            out,
            vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0]
        );
    }
}
