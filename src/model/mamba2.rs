//! Mamba2 state space duality (SSD) layer.
//!
//! Implements the Mamba2 architecture ("Transformers are SSMs: Generalized Models
//! and Efficient Algorithms Through Structured State Space Duality"). Distinct from
//! Mamba v1 (`mamba.rs`): per-head scalar decay A, grouped B/C, dt taken directly
//! from the input projection (no dt_rank), and a gated RMSNorm before out_proj.
//!
//! Flow per token:
//! 1. in_proj: hidden -> [z (d_inner), x (d_inner), B (g*d_state), C (g*d_state), dt (n_heads)]
//! 2. Causal 1D convolution + SiLU over the x‖B‖C channels
//! 3. `dt[h]` = softplus(`dt_raw[h]` + `dt_bias[h]`)
//! 4. Per-head scan: state = exp(dt*A)*state + dt*x*B; y = C·state + D*x
//! 5. Gated norm: y = rmsnorm(y * silu(z))
//! 6. out_proj: d_inner -> hidden
//!
//! Tensor conventions (pinned by GGUF inspection of mamba2-2.7b and whiff-mamba2-50M,
//! see docs/superpowers/specs/2026-07-02-mamba2-support-design.md appendix):
//! `ssm_a` and `ssm_d` are per-head scalars `[n_heads]`; `ssm_a` is stored negative
//! (ready to use: decay = exp(dt * A)). `ssm.time_step_rank` metadata = n_heads.

use crate::backend::Backend;
use crate::tensor::{DType, Tensor};

use super::error::ModelResult;
use super::layers::{Linear, RMSNorm};

/// Configuration for a Mamba2 layer.
#[derive(Debug, Clone)]
pub struct Mamba2Config {
    pub d_inner: usize,
    pub d_state: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub n_groups: usize,
    pub conv_kernel: usize,
}

impl Mamba2Config {
    /// Channels passing through the causal conv: x (d_inner) + B and C (n_groups*d_state each).
    pub fn conv_channels(&self) -> usize {
        self.d_inner + 2 * self.n_groups * self.d_state
    }
}

/// Per-layer recurrent state for Mamba2.
#[derive(Debug, Clone)]
pub struct Mamba2State {
    /// Convolution ring buffer: last (kernel_size - 1) vectors of size conv_channels.
    pub conv_state: Vec<f32>,
    /// SSM state: [n_heads * head_dim * d_state], layout s[(h*head_dim + p)*d_state + n]
    pub ssm_state: Vec<f32>,
}

impl Mamba2State {
    pub fn new(config: &Mamba2Config) -> Self {
        Self {
            conv_state: vec![0.0; (config.conv_kernel - 1) * config.conv_channels()],
            ssm_state: vec![0.0; config.n_heads * config.head_dim * config.d_state],
        }
    }

    pub fn reset(&mut self) {
        self.conv_state.fill(0.0);
        self.ssm_state.fill(0.0);
    }
}

/// Mamba2 SSD layer.
pub struct Mamba2Layer {
    /// Input projection [hidden, d_inner*2 + 2*n_groups*d_state + n_heads]
    /// producing [z, x, B, C, dt].
    pub ssm_in: Linear,
    /// 1D convolution kernel [conv_kernel, conv_channels]
    pub ssm_conv1d_weight: Tensor,
    /// Optional conv bias `[conv_channels]`
    pub ssm_conv1d_bias: Option<Tensor>,
    /// dt bias `[n_heads]`
    pub ssm_dt_bias: Tensor,
    /// Per-head decay `[n_heads]`, stored negative (decay = exp(dt * A))
    pub ssm_a: Tensor,
    /// Per-head skip connection `[n_heads]`
    pub ssm_d: Option<Tensor>,
    /// Gated output norm over d_inner
    pub ssm_norm: RMSNorm,
    /// Output projection [d_inner, hidden]
    pub ssm_out: Linear,
    pub config: Mamba2Config,
}

impl std::fmt::Debug for Mamba2Layer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mamba2Layer")
            .field("config", &self.config)
            .finish()
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

impl Mamba2Layer {
    /// Forward pass for a single token (autoregressive decode).
    ///
    /// x: `[hidden_size]`
    /// state: mutable Mamba2State for this layer
    /// Returns: `[hidden_size]`
    pub fn forward(
        &self,
        x: &Tensor,
        state: &mut Mamba2State,
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        let cfg = &self.config;
        let hidden_size = x.shape().last().copied().unwrap_or(0);
        let d_inner = cfg.d_inner;
        let d_state = cfg.d_state;
        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim;
        let group_size = n_heads / cfg.n_groups;
        let bc_len = cfg.n_groups * d_state;
        let conv_ch = cfg.conv_channels();

        // 1. Input projection: [hidden] -> [z, x, B, C, dt]
        let proj_len = 2 * d_inner + 2 * bc_len + n_heads;
        let mut in_proj = Tensor::zeros(vec![proj_len], DType::F32);
        self.ssm_in.forward(x, &mut in_proj, backend)?;
        let in_data = in_proj.as_f32()?;

        let z = &in_data[0..d_inner];
        let xbc_raw = &in_data[d_inner..d_inner + conv_ch];
        let dt_raw = &in_data[d_inner + conv_ch..proj_len];

        // 2. Causal conv + SiLU over x‖B‖C
        let xbc = self.apply_conv1d_silu(xbc_raw, state)?;
        let (x_ssm, b, c) = (
            &xbc[0..d_inner],
            &xbc[d_inner..d_inner + bc_len],
            &xbc[d_inner + bc_len..conv_ch],
        );

        // 3. dt[h] = softplus(dt_raw[h] + dt_bias[h])
        let dt_bias = self.ssm_dt_bias.as_f32()?;
        let dt: Vec<f32> = dt_raw
            .iter()
            .zip(dt_bias.iter())
            .map(|(&r, &bi)| softplus(r + bi))
            .collect();

        // 4. Per-head scan
        let a_data = self.ssm_a.as_f32()?;
        let d_data = self
            .ssm_d
            .as_ref()
            .map(|t| t.as_f32())
            .transpose()?
            .unwrap_or(&[]);

        let mut y = vec![0.0f32; d_inner];
        for h in 0..n_heads {
            let g = h / group_size;
            let decay = (dt[h] * a_data[h]).exp();
            for p in 0..head_dim {
                let xi = x_ssm[h * head_dim + p];
                let s_base = (h * head_dim + p) * d_state;
                let mut acc = 0.0f32;
                for n in 0..d_state {
                    let s = &mut state.ssm_state[s_base + n];
                    *s = decay * *s + dt[h] * b[g * d_state + n] * xi;
                    acc += c[g * d_state + n] * *s;
                }
                if !d_data.is_empty() {
                    acc += d_data[h] * xi;
                }
                y[h * head_dim + p] = acc;
            }
        }

        // 5. Gated norm: rmsnorm(y * silu(z)) with PER-GROUP statistics.
        // The GGUF stores ssm_norm as [d_inner/g, g]; each group of
        // d_inner/n_groups channels is normalized independently (matches the
        // grouped weight layout; groups are contiguous channel ranges since
        // heads within a group are contiguous).
        for (yi, &zi) in y.iter_mut().zip(z.iter()) {
            *yi *= silu(zi);
        }
        let norm_w = self.ssm_norm.weight.as_f32()?;
        let eps = self.ssm_norm.eps;
        let norm_group = d_inner / cfg.n_groups;
        for gi in 0..cfg.n_groups {
            let seg = &mut y[gi * norm_group..(gi + 1) * norm_group];
            let ss: f32 = seg.iter().map(|&v| v * v).sum();
            let inv_rms = 1.0 / (ss / norm_group as f32 + eps).sqrt();
            for (k, v) in seg.iter_mut().enumerate() {
                *v *= inv_rms * norm_w[gi * norm_group + k];
            }
        }
        let y_normed = Tensor::from_f32(&y, vec![d_inner])?;

        // 6. Output projection
        let mut result = Tensor::zeros(vec![hidden_size], DType::F32);
        self.ssm_out.forward(&y_normed, &mut result, backend)?;

        Ok(result)
    }

    /// Depthwise causal conv1d + SiLU over the x‖B‖C channels, updating the ring buffer.
    fn apply_conv1d_silu(&self, xbc: &[f32], state: &mut Mamba2State) -> ModelResult<Vec<f32>> {
        let conv_ch = self.config.conv_channels();
        let ks = self.config.conv_kernel;
        let buf_len = ks - 1;

        let conv_w = self.ssm_conv1d_weight.as_f32()?;
        let conv_b = self
            .ssm_conv1d_bias
            .as_ref()
            .map(|t| t.as_f32())
            .transpose()?
            .unwrap_or(&[]);

        // GGUF weight layout: ne[0]=kernel_size, ne[1]=conv_channels -> conv_w[ch * ks + ki]
        let mut out = vec![0.0f32; conv_ch];
        for ch in 0..conv_ch {
            let mut sum = 0.0f32;
            for ki in 0..buf_len {
                sum += state.conv_state[ki * conv_ch + ch] * conv_w[ch * ks + ki];
            }
            sum += xbc[ch] * conv_w[ch * ks + (ks - 1)];
            sum += conv_b.get(ch).copied().unwrap_or(0.0);
            out[ch] = silu(sum);
        }

        // Shift ring buffer and append the raw (pre-conv) input
        if buf_len > 1 {
            state.conv_state.copy_within(conv_ch..buf_len * conv_ch, 0);
        }
        let last_start = (buf_len - 1) * conv_ch;
        state.conv_state[last_start..last_start + conv_ch].copy_from_slice(xbc);

        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;
    use crate::model::layers::{Linear, RMSNorm};
    use crate::tensor::Tensor;

    /// Tiny config: hidden=4, d_inner=4, n_heads=2, head_dim=2, d_state=2,
    /// n_groups=1, conv_kernel=2. Conv channels = 4 + 2*1*2 = 8, in_proj out = 14.
    fn test_config() -> Mamba2Config {
        Mamba2Config {
            d_inner: 4,
            d_state: 2,
            n_heads: 2,
            head_dim: 2,
            n_groups: 1,
            conv_kernel: 2,
        }
    }

    fn test_layer() -> Mamba2Layer {
        let cfg = test_config();

        // in_proj [in=4, out=14], vec_mat layout W[i,j] = data[i + j*in].
        // Input e0 selects "row 0" (token 1), e1 selects "row 1" (token 2).
        // Projection order: [z(4), x(4), B(2), C(2), dt(2)].
        let t1: [f32; 14] = [
            1.0, -0.5, 2.0, 0.3, // z
            0.4, -0.2, 0.8, 1.2, // x
            0.5, -0.3, // B
            0.7, 0.2, // C
            0.1, -0.4, // dt
        ];
        let t2: [f32; 14] = [
            -0.2, 0.6, 0.1, -1.0, // z
            1.0, 0.3, -0.5, 0.7, // x
            -0.1, 0.8, // B
            0.4, -0.6, // C
            0.5, 0.0, // dt
        ];
        let mut in_w = vec![0.0f32; 4 * 14];
        for j in 0..14 {
            in_w[j * 4] = t1[j];
            in_w[1 + j * 4] = t2[j];
        }
        let ssm_in = Linear::new(Tensor::from_f32(&in_w, vec![4, 14]).unwrap(), None).unwrap();

        // Conv weight [ks=2, ch=8], data[ch*ks + ki]; ki=0 -> previous token, ki=1 -> current.
        let mut conv_w = vec![0.0f32; 2 * 8];
        for ch in 0..8 {
            conv_w[ch * 2] = 0.2 + 0.05 * ch as f32;
            conv_w[ch * 2 + 1] = 1.0 - 0.03 * ch as f32;
        }
        let conv_bias: Vec<f32> = (0..8).map(|ch| 0.01 * ch as f32).collect();

        // out_proj [in=4, out=4]: W[i,j] = 0.1 + 0.5*(i==j)
        let mut out_w = vec![0.0f32; 16];
        for i in 0..4 {
            for j in 0..4 {
                out_w[i + j * 4] = 0.1 + if i == j { 0.5 } else { 0.0 };
            }
        }
        let ssm_out = Linear::new(Tensor::from_f32(&out_w, vec![4, 4]).unwrap(), None).unwrap();

        Mamba2Layer {
            ssm_in,
            ssm_conv1d_weight: Tensor::from_f32(&conv_w, vec![2, 8]).unwrap(),
            ssm_conv1d_bias: Some(Tensor::from_f32(&conv_bias, vec![8]).unwrap()),
            ssm_dt_bias: Tensor::from_f32(&[0.15, -0.1], vec![2]).unwrap(),
            ssm_a: Tensor::from_f32(&[-1.0, -0.5], vec![2]).unwrap(),
            ssm_d: Some(Tensor::from_f32(&[0.3, 0.7], vec![2]).unwrap()),
            ssm_norm: RMSNorm::new(
                Tensor::from_f32(&[1.1, 0.9, 1.0, 1.2], vec![4]).unwrap(),
                1e-5,
            )
            .unwrap(),
            ssm_out,
            config: cfg,
        }
    }

    /// Two-token forward against values computed independently from the paper math
    /// (scratch reference implementation). Token 1 exercises the zero-state path;
    /// token 2 exercises the conv ring buffer and recurrent state decay.
    #[test]
    fn test_mamba2_forward_two_tokens_hand_computed() {
        let backend = CpuBackend::new();
        let layer = test_layer();
        let mut state = Mamba2State::new(&layer.config);

        let x1 = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0], vec![4]).unwrap();
        let out1 = layer.forward(&x1, &mut state, &backend).unwrap();
        let got1 = out1.as_f32().unwrap();
        let expected1 = [0.362380f32, 0.264224, 1.239668, 0.441440];
        for (i, (&g, &e)) in got1.iter().zip(expected1.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-4,
                "token1 out[{i}]: got {g}, expected {e}"
            );
        }

        let x2 = Tensor::from_f32(&[0.0, 1.0, 0.0, 0.0], vec![4]).unwrap();
        let out2 = layer.forward(&x2, &mut state, &backend).unwrap();
        let got2 = out2.as_f32().unwrap();
        let expected2 = [-0.398993f32, -0.174303, -0.264116, -1.436431];
        for (i, (&g, &e)) in got2.iter().zip(expected2.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-4,
                "token2 out[{i}]: got {g}, expected {e}"
            );
        }
    }

    /// Multi-group (n_groups=2) forward: exercises grouped B/C selection in
    /// the scan AND per-group RMS statistics in the gated norm (real g>1
    /// checkpoints like Codestral Mamba store ssm_norm as [d_inner/g, g]).
    /// Reference values from the independent scratch implementation.
    #[test]
    fn test_mamba2_forward_two_groups_hand_computed() {
        let cfg = Mamba2Config {
            d_inner: 4,
            d_state: 2,
            n_heads: 2,
            head_dim: 2,
            n_groups: 2,
            conv_kernel: 2,
        };
        let conv_ch = cfg.conv_channels(); // 12
        let proj_len = 2 * cfg.d_inner + 2 * cfg.n_groups * cfg.d_state + cfg.n_heads; // 18

        // [z(4), x(4), B(2 groups * 2), C(2*2), dt(2)]
        let t1: [f32; 18] = [
            1.0, -0.5, 2.0, 0.3, // z
            0.4, -0.2, 0.8, 1.2, // x
            0.5, -0.3, 0.2, 0.9, // B (g0, g1)
            0.7, 0.2, -0.4, 0.6, // C (g0, g1)
            0.1, -0.4, // dt
        ];
        let t2: [f32; 18] = [
            -0.2, 0.6, 0.1, -1.0, // z
            1.0, 0.3, -0.5, 0.7, // x
            -0.1, 0.8, 0.4, -0.7, // B
            0.4, -0.6, 0.8, 0.1, // C
            0.5, 0.0, // dt
        ];
        let mut in_w = vec![0.0f32; 4 * proj_len];
        for j in 0..proj_len {
            in_w[j * 4] = t1[j];
            in_w[1 + j * 4] = t2[j];
        }

        let mut conv_w = vec![0.0f32; 2 * conv_ch];
        for ch in 0..conv_ch {
            conv_w[ch * 2] = 0.2 + 0.05 * ch as f32;
            conv_w[ch * 2 + 1] = 1.0 - 0.03 * ch as f32;
        }
        let conv_bias: Vec<f32> = (0..conv_ch).map(|ch| 0.01 * ch as f32).collect();

        let mut out_w = vec![0.0f32; 16];
        for i in 0..4 {
            for j in 0..4 {
                out_w[i + j * 4] = 0.1 + if i == j { 0.5 } else { 0.0 };
            }
        }

        let layer = Mamba2Layer {
            ssm_in: Linear::new(Tensor::from_f32(&in_w, vec![4, proj_len]).unwrap(), None).unwrap(),
            ssm_conv1d_weight: Tensor::from_f32(&conv_w, vec![2, conv_ch]).unwrap(),
            ssm_conv1d_bias: Some(Tensor::from_f32(&conv_bias, vec![conv_ch]).unwrap()),
            ssm_dt_bias: Tensor::from_f32(&[0.15, -0.1], vec![2]).unwrap(),
            ssm_a: Tensor::from_f32(&[-1.0, -0.5], vec![2]).unwrap(),
            ssm_d: Some(Tensor::from_f32(&[0.3, 0.7], vec![2]).unwrap()),
            ssm_norm: RMSNorm::new(
                Tensor::from_f32(&[1.1, 0.9, 1.0, 1.2], vec![4]).unwrap(),
                1e-5,
            )
            .unwrap(),
            ssm_out: Linear::new(Tensor::from_f32(&out_w, vec![4, 4]).unwrap(), None).unwrap(),
            config: cfg.clone(),
        };
        let backend = CpuBackend::new();
        let mut state = Mamba2State::new(&cfg);

        let x1 = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0], vec![4]).unwrap();
        let got1 = layer.forward(&x1, &mut state, &backend).unwrap();
        let expected1 = [1.105014f32, 0.388986, 1.030558, 0.463455];
        for (i, (&g, &e)) in got1
            .as_f32()
            .unwrap()
            .iter()
            .zip(expected1.iter())
            .enumerate()
        {
            assert!(
                (g - e).abs() < 1e-4,
                "g2 token1 out[{i}]: got {g}, expected {e}"
            );
        }

        let x2 = Tensor::from_f32(&[0.0, 1.0, 0.0, 0.0], vec![4]).unwrap();
        let got2 = layer.forward(&x2, &mut state, &backend).unwrap();
        let expected2 = [-0.874329f32, 0.112278, -0.235927, -1.079029];
        for (i, (&g, &e)) in got2
            .as_f32()
            .unwrap()
            .iter()
            .zip(expected2.iter())
            .enumerate()
        {
            assert!(
                (g - e).abs() < 1e-4,
                "g2 token2 out[{i}]: got {g}, expected {e}"
            );
        }
    }

    #[test]
    fn test_mamba2_state_sizes_and_reset() {
        let cfg = test_config();
        let mut state = Mamba2State::new(&cfg);
        // conv ring buffer: (ks-1) * (d_inner + 2*g*d_state) = 1 * 8
        assert_eq!(state.conv_state.len(), 8);
        // ssm state: n_heads * head_dim * d_state = 2*2*2
        assert_eq!(state.ssm_state.len(), 8);

        state.conv_state[3] = 1.5;
        state.ssm_state[7] = -2.0;
        state.reset();
        assert!(state.conv_state.iter().all(|&v| v == 0.0));
        assert!(state.ssm_state.iter().all(|&v| v == 0.0));
    }
}
