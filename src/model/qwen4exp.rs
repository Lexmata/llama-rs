//! Qwen3.8-Flash-Next (`qwen4exp`) gated-residual (hyper-connection) mixing.
//!
//! The residual is not one `[n_embd, T]` stream but a widened
//! `[n_embd, hc, T]` block of `hc` parallel streams. Where a plain
//! transformer applies `x + block(x)` through a norm, `qwen4exp` reads a
//! single `[n_embd, T]` vector out of the streams with a low-rank silu gate
//! and writes the sub-block output back with a per-stream scatter weight.
//!
//! This is **not** DeepSeek-V4's mHC ([`crate::model::mhc`]). The two share
//! only the `[n_embd, hc, T]` residual layout; V4 projects onto the
//! doubly-stochastic manifold with Sinkhorn iterations, whereas `qwen4exp`
//! uses a rank-`hc_low_rank` silu gate and collapses the streams by their
//! **mean**. Upstream deliberately rejected sharing the two implementations.
//!
//! # Read (`mix`)
//!
//! ```text
//! xn    = group_rms_norm(x, gamma)       # reduce over n_embd per stream,
//!                                        # then scale stream c by gamma[:, c]
//! flat  = xn.reshape([hc * n_embd, T])   # stream-major: row = c*n_embd + e
//! lo    = down(flat)                     # [hc_low_rank, T]
//! lo    = silu(lo / hc)                  # oracle scales before silu
//! gate  = up(lo)                         # [hc * n_embd, T]
//! mixed = mean_c(xn * sigmoid(gate))     # [n_embd, T]
//! inj   = inject(flat)                   # [hc, T]
//! ```
//!
//! The norm is "grouped": each stream is RMS-normalized over its own
//! `n_embd` axis, then the `[n_embd, hc]` gamma scales every stream. The
//! converter folds the learned `1 + w` into the stored gamma, so the weight
//! is applied as given.
//!
//! # Write (`hc_combine`)
//!
//! ```text
//! w   = 2 * sigmoid(inj / hc)            # [hc, T], centred on 1
//! out = x + block_out * w                # w broadcast over n_embd
//! ```
//!
//! `2 * sigmoid` centres the scatter weights on one, so a zero injection is
//! a plain residual add. Every stream adds the same `[n_embd, T]` block
//! output, scaled by its own weight.
//!
//! # Tensor layout
//!
//! Shapes are Rust row-major with the token axis last:
//! `x`/`out` are `[n_embd, hc, T]`, `block_out`/`mixed` are
//! `[n_embd, T]`, `inj` is `[hc, T]`. The projection weight shapes follow
//! the GGUF convention `[in_features, out_features]`, so `down` is
//! `[hc * n_embd, hc_low_rank]`, `up` is `[hc_low_rank, hc * n_embd]`, and
//! `inject` is `[hc * n_embd, hc]`. A `[n_embd, hc]` gamma is a loaded
//! weight, so it keeps GGUF column-major order: gamma(e, c) is at raw index
//! `e + c * n_embd`, the same stream-major index as `flat[c * n_embd + e]`.
//!
//! Transcribed from upstream llama.cpp's `llama-model-qwen4exp`
//! `build_hc_mix` / `build_hc_combine`.

use crate::backend::Backend;
use crate::gguf::GgufFile;
use crate::model::error::{ModelError, ModelResult};
use crate::model::layers::{Linear, RMSNorm};
use crate::tensor::{DType, Tensor};
use std::sync::Arc;

/// One hyper-connection read/write module: the `hc_*_{norm,down,up,inject}`
/// projection set upstream attaches before a token mixer or before the MoE.
///
/// The head mixer is stored the same way but has no `inject` projection; its
/// `mix` output is the model's final norm (there is no separate output norm).
#[derive(Debug)]
pub struct HcBlock {
    /// Grouped RMS norm. `weight` is the `[n_embd, hc]` gamma flattened to
    /// `[n_embd * hc]` in GGUF column-major order (gamma(e, c) at
    /// `c * n_embd + e`); `hidden_size` is `n_embd` because the reduction is
    /// per stream, not across the flattened block.
    pub norm: RMSNorm,
    /// `[hc * n_embd, hc_low_rank]`, GGUF `[in, out]`.
    pub down: Linear,
    /// `[hc_low_rank, hc * n_embd]`, GGUF `[in, out]`.
    pub up: Linear,
    /// `[hc * n_embd, hc]` when the module writes back; `None` for the head
    /// mixer, which only produces the normed output.
    pub inject: Option<Linear>,
}

impl HcBlock {
    /// Assemble a block from its stored weights.
    ///
    /// `norm_weight` is the `[n_embd, hc]` gamma in any of F32/F16/BF16
    /// (half and bf16 are decoded to F32; a quantized gamma is refused). The
    /// projections keep their native dtype — [`Linear::forward`] dispatches
    /// to the quantized kernel as needed. The shapes are cross-checked so a
    /// transposed `down`/`up` fails at load rather than producing plausible
    /// garbage.
    pub fn new(
        norm_weight: Tensor,
        eps: f32,
        down: Linear,
        up: Linear,
        inject: Option<Linear>,
    ) -> ModelResult<Self> {
        let norm_weight = norm_weight_to_f32(&norm_weight, "hc norm weight")?;
        if norm_weight.ndim() != 2 {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc norm weight".into(),
                expected: vec![0, 0],
                got: norm_weight.shape().to_vec(),
            });
        }
        let n_embd = norm_weight.shape()[0];
        let hc = norm_weight.shape()[1];
        let hc_dim = n_embd.checked_mul(hc).ok_or_else(|| {
            ModelError::ConfigError("hc norm weight: n_embd * hc overflows usize".into())
        })?;

        if down.in_features != hc_dim {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc down weight".into(),
                expected: vec![hc_dim, down.out_features],
                got: down.weight.shape().to_vec(),
            });
        }
        if up.out_features != hc_dim {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc up weight".into(),
                expected: vec![up.in_features, hc_dim],
                got: up.weight.shape().to_vec(),
            });
        }
        if up.in_features != down.out_features {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc up weight".into(),
                expected: vec![down.out_features, hc_dim],
                got: up.weight.shape().to_vec(),
            });
        }
        if let Some(ref inj) = inject
            && (inj.in_features != hc_dim || inj.out_features != hc)
        {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc inject weight".into(),
                expected: vec![hc_dim, hc],
                got: inj.weight.shape().to_vec(),
            });
        }

        Ok(Self {
            // `RMSNorm::new` rejects a 2D weight and would set `hidden_size`
            // to the flattened length; the grouped application needs the
            // `[n_embd, hc]` gamma flattened to `[hc_dim]` with
            // `hidden_size = n_embd`. `reshape` only relabels the loaded
            // bytes, so the gamma keeps the loader's GGUF column-major order
            // (gamma(e, c) at `c * n_embd + e`).
            norm: RMSNorm {
                weight: norm_weight.reshape(vec![hc_dim])?,
                eps,
                hidden_size: n_embd,
            },
            down,
            up,
            inject,
        })
    }

    /// Read a single `[n_embd, T]` vector out of the `[n_embd, hc, T]`
    /// residual `x`, returning `(mixed, inject)` of shapes `[n_embd, T]` and
    /// `[hc, T]`.
    ///
    /// `hc` must equal `x.shape()[1]`. When the block has no inject
    /// projection the returned injection is all zeros, which makes
    /// [`hc_combine`] a plain residual add.
    pub fn mix(
        &self,
        residual: &Tensor,
        hc: usize,
        backend: &dyn Backend,
    ) -> ModelResult<(Tensor, Tensor)> {
        let shape = residual.shape();
        if shape.len() != 3 || shape[1] != hc {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc residual".into(),
                expected: vec![0, hc, 0],
                got: shape.to_vec(),
            });
        }
        if hc == 0 {
            return Err(ModelError::ConfigError(
                "hc residual: hc must be nonzero".into(),
            ));
        }
        let n_embd = shape[0];
        let n_tokens = shape[2];
        let hc_dim = n_embd
            .checked_mul(hc)
            .ok_or_else(|| ModelError::ConfigError("hc residual: n_embd * hc overflows".into()))?;
        if self.norm.hidden_size != n_embd {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc norm weight".into(),
                expected: vec![n_embd, hc],
                got: vec![self.norm.hidden_size],
            });
        }

        let res = residual.as_f32()?;
        let gamma = self.norm.weight.as_f32()?;
        if gamma.len() != hc_dim {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc norm weight".into(),
                expected: vec![n_embd, hc],
                got: self.norm.weight.shape().to_vec(),
            });
        }

        let mut mixed = Tensor::zeros(vec![n_embd, n_tokens], DType::F32);
        let mut inject_out = Tensor::zeros(vec![hc, n_tokens], DType::F32);

        // Reused across tokens so the per-token path does not allocate.
        let mut flat = Tensor::zeros(vec![hc_dim], DType::F32);
        let mut lo = Tensor::zeros(vec![self.down.out_features], DType::F32);
        let mut gate = Tensor::zeros(vec![self.up.out_features], DType::F32);
        let mut inj = Tensor::zeros(vec![hc], DType::F32);
        let mut xn = vec![0.0f32; hc_dim];

        let eps = self.norm.eps;
        let inv_hc = 1.0 / hc as f32;

        {
            let mixed_data = mixed.as_f32_mut()?;
            let inject_data = inject_out.as_f32_mut()?;

            for token in 0..n_tokens {
                // Grouped RMSNorm + gamma in the stream-major order the
                // projections expect: flat[c * n_embd + e]. The gamma is a
                // loaded `[n_embd, hc]` weight in GGUF column-major order, so
                // gamma(e, c) is at raw index `e + c * n_embd`, i.e. the same
                // `c * n_embd + e` index.
                for c in 0..hc {
                    let mut sum_sq = 0.0f32;
                    for e in 0..n_embd {
                        let v = res[(e * hc + c) * n_tokens + token];
                        sum_sq += v * v;
                    }
                    let inv_rms = 1.0 / (sum_sq / n_embd as f32 + eps).sqrt();
                    for e in 0..n_embd {
                        let v = res[(e * hc + c) * n_tokens + token];
                        xn[c * n_embd + e] = v * inv_rms * gamma[c * n_embd + e];
                    }
                }
                flat.as_f32_mut()?.copy_from_slice(&xn);

                self.down.forward(&flat, &mut lo, backend)?;
                {
                    let lo_data = lo.as_f32_mut()?;
                    for v in lo_data.iter_mut() {
                        // The oracle scales before the activation:
                        // silu(lo / hc) = (lo/hc) * sigmoid(lo/hc).
                        let s = *v * inv_hc;
                        *v = s / (1.0 + (-s).exp());
                    }
                }
                self.up.forward(&lo, &mut gate, backend)?;

                let gate_data = gate.as_f32()?;
                for e in 0..n_embd {
                    let mut acc = 0.0f32;
                    for c in 0..hc {
                        let g = gate_data[c * n_embd + e];
                        acc += xn[c * n_embd + e] * (1.0 / (1.0 + (-g).exp()));
                    }
                    mixed_data[e * n_tokens + token] = acc * inv_hc;
                }

                match &self.inject {
                    Some(inject_proj) => {
                        inject_proj.forward(&flat, &mut inj, backend)?;
                        let inj_data = inj.as_f32()?;
                        for c in 0..hc {
                            inject_data[c * n_tokens + token] = inj_data[c];
                        }
                    }
                    None => {
                        for c in 0..hc {
                            inject_data[c * n_tokens + token] = 0.0;
                        }
                    }
                }
            }
        }

        Ok((mixed, inject_out))
    }
}

/// Write a sub-block output back into the `[n_embd, hc, T]` residual.
///
/// `block_out` is `[n_embd, T]` and `inject` is `[hc, T]`. The scatter weight
/// `2 * sigmoid(inject / hc)` is broadcast over `n_embd`, so a zero injection
/// reduces to `residual + block_out`.
pub fn hc_combine(
    residual: &Tensor,
    block_out: &Tensor,
    inject: &Tensor,
    hc: usize,
    _backend: &dyn Backend,
) -> ModelResult<Tensor> {
    let shape = residual.shape();
    if shape.len() != 3 || shape[1] != hc {
        return Err(ModelError::TensorShapeMismatch {
            name: "hc residual".into(),
            expected: vec![0, hc, 0],
            got: shape.to_vec(),
        });
    }
    if hc == 0 {
        return Err(ModelError::ConfigError(
            "hc residual: hc must be nonzero".into(),
        ));
    }
    let n_embd = shape[0];
    let n_tokens = shape[2];
    if block_out.shape() != [n_embd, n_tokens] {
        return Err(ModelError::TensorShapeMismatch {
            name: "hc block output".into(),
            expected: vec![n_embd, n_tokens],
            got: block_out.shape().to_vec(),
        });
    }
    if inject.shape() != [hc, n_tokens] {
        return Err(ModelError::TensorShapeMismatch {
            name: "hc inject".into(),
            expected: vec![hc, n_tokens],
            got: inject.shape().to_vec(),
        });
    }

    let res = residual.as_f32()?;
    let block = block_out.as_f32()?;
    let inj = inject.as_f32()?;
    let mut out = Tensor::zeros(vec![n_embd, hc, n_tokens], DType::F32);
    let out_data = out.as_f32_mut()?;

    let inv_hc = 1.0 / hc as f32;
    for c in 0..hc {
        for token in 0..n_tokens {
            // 2 * sigmoid(inject / hc): centred on one, so a zero injection
            // is a plain residual add.
            let w = 2.0 / (1.0 + (-inj[c * n_tokens + token] * inv_hc).exp());
            for e in 0..n_embd {
                let idx = (e * hc + c) * n_tokens + token;
                out_data[idx] = res[idx] + block[e * n_tokens + token] * w;
            }
        }
    }

    Ok(out)
}

/// Decode a stored gamma/kernel to F32. F32 passes through; F16/BF16 are
/// decoded via the same helpers the safetensors loader uses. `name` labels
/// the dtype-mismatch error.
fn norm_weight_to_f32(t: &Tensor, name: &str) -> ModelResult<Tensor> {
    match t.dtype() {
        DType::F32 => Ok(t.clone()),
        DType::F16 | DType::BF16 => {
            use crate::safetensors::reader::{bf16_to_f32, f16_to_f32};
            let raw = t.data();
            let vals = if t.dtype() == DType::F16 {
                f16_to_f32(raw)
            } else {
                bf16_to_f32(raw)
            };
            Ok(Tensor::from_f32(&vals, t.shape().to_vec())?)
        }
        other => Err(ModelError::TensorDTypeMismatch {
            name: name.into(),
            expected: DType::F32,
            got: other,
        }),
    }
}

// ---------------------------------------------------------------------------
// PLE (per-layer embedding / n-gram) lookup and injection
// ---------------------------------------------------------------------------

/// Row-addressed slice of the model's shared PLE embedding table
/// (`per_layer_token_embd`).
///
/// The table holds one `row_width`-long row per hash bucket across every
/// head; the hash picks `n_heads` rows per token and concatenates them. It
/// is large and read by row, so it stays memory-mapped: [`from_gguf`] keeps
/// the `Arc<GgufFile>` alive and [`gather`] decodes only the requested rows.
/// It must never be uploaded to a backend or copied whole into RAM.
///
/// [`from_gguf`]: PleTable::from_gguf
/// [`gather`]: PleTable::gather
#[derive(Debug)]
pub struct PleTable {
    rows: usize,
    row_width: usize,
    dtype: DType,
    storage: PleStorage,
}

#[derive(Debug)]
enum PleStorage {
    /// Owned bytes: tests, and sources without a retained mapping.
    Owned(Vec<u8>),
    /// A byte range of a retained GGUF mapping; `file` keeps the map alive.
    Mapped {
        file: Arc<GgufFile>,
        shard: usize,
        offset: u64,
        len: usize,
    },
}

impl PleStorage {
    fn bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Owned(v) => Some(v),
            Self::Mapped {
                file,
                shard,
                offset,
                len,
            } => file.tensor_slice(*shard, *offset, *len),
        }
    }
}

impl PleTable {
    /// Wrap owned row bytes. `row_width` is the per-row element count; the
    /// byte length must hold a whole number of rows. F32/F16/BF16 only.
    pub fn from_bytes(bytes: Vec<u8>, row_width: usize, dtype: DType) -> ModelResult<Self> {
        if row_width == 0 {
            return Err(ModelError::ConfigError(
                "PLE table row_width must be nonzero".into(),
            ));
        }
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(ModelError::TensorDTypeMismatch {
                name: "per_layer_token_embd".into(),
                expected: DType::F32,
                got: dtype,
            });
        }
        let row_bytes = dtype.size_for_elements(row_width);
        if row_bytes == 0 || !bytes.len().is_multiple_of(row_bytes) {
            return Err(ModelError::TensorShapeMismatch {
                name: "per_layer_token_embd".into(),
                expected: vec![row_width, 0],
                got: vec![row_width, bytes.len() / row_bytes.max(1)],
            });
        }
        Ok(Self {
            rows: bytes.len() / row_bytes,
            row_width,
            dtype,
            storage: PleStorage::Owned(bytes),
        })
    }

    /// Borrow `per_layer_token_embd` from a retained GGUF mapping (no bytes
    /// copied). GGUF stores it `[row_width, rows]` with `ne0` first.
    pub fn from_gguf(file: Arc<GgufFile>, name: &str) -> ModelResult<Self> {
        let (resolved, info) = file
            .data
            .get_tensor_resolved(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        let resolved = resolved.to_string();
        let dims: Vec<usize> = info.dims.iter().map(|&d| d as usize).collect();
        let (shard, offset, len) = (info.shard as usize, info.offset, info.data_size());
        let dtype = DType::from(info.dtype);
        if dims.len() != 2 {
            return Err(ModelError::TensorShapeMismatch {
                name: resolved,
                expected: vec![0, 0],
                got: dims,
            });
        }
        let (row_width, rows) = (dims[0], dims[1]);
        if row_width == 0 || rows == 0 {
            return Err(ModelError::ConfigError(format!(
                "PLE table {resolved} has a zero dimension {row_width}x{rows}"
            )));
        }
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(ModelError::TensorDTypeMismatch {
                name: resolved,
                expected: DType::F32,
                got: dtype,
            });
        }
        Ok(Self {
            rows,
            row_width,
            dtype,
            storage: PleStorage::Mapped {
                file,
                shard,
                offset,
                len,
            },
        })
    }

    /// Number of rows in the table.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Elements per row (`embedding_length_per_layer_input`).
    pub fn row_width(&self) -> usize {
        self.row_width
    }

    /// Decode `row_indices` into `out`, row-major: row `i` lands at
    /// `out[i * row_width..(i + 1) * row_width]`. F16/BF16 are converted to
    /// F32 on read. An index past the last row is an error, not a panic.
    pub fn gather(&self, row_indices: &[u32], out: &mut [f32]) -> ModelResult<()> {
        let expect = row_indices
            .len()
            .checked_mul(self.row_width)
            .ok_or_else(|| ModelError::ConfigError("PLE gather size overflows usize".into()))?;
        if out.len() != expect {
            return Err(ModelError::TensorShapeMismatch {
                name: "PLE gather output".into(),
                expected: vec![expect],
                got: vec![out.len()],
            });
        }
        let bytes = self
            .storage
            .bytes()
            .ok_or_else(|| ModelError::ConfigError("PLE table mapping is unavailable".into()))?;
        let row_bytes = self.dtype.size_for_elements(self.row_width);
        for (i, &row) in row_indices.iter().enumerate() {
            let row = row as usize;
            if row >= self.rows {
                return Err(ModelError::ConfigError(format!(
                    "PLE table row {row} out of range ({} rows)",
                    self.rows
                )));
            }
            let start = row * row_bytes;
            let src = bytes
                .get(start..start + row_bytes)
                .ok_or_else(|| ModelError::ConfigError("PLE table row is truncated".into()))?;
            let dst = &mut out[i * self.row_width..(i + 1) * self.row_width];
            decode_ple_row(src, self.dtype, dst)?;
        }
        Ok(())
    }
}

/// Decode one stored row into `dst` (F32/F16/BF16). Reads via
/// `from_le_bytes`, so an unaligned mmap offset is fine.
fn decode_ple_row(src: &[u8], dtype: DType, dst: &mut [f32]) -> ModelResult<()> {
    match dtype {
        DType::F32 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                *d = f32::from_le_bytes(*c);
            }
        }
        DType::F16 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = half::f16::from_le_bytes(*c).to_f32();
            }
        }
        DType::BF16 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = half::bf16::from_le_bytes(*c).to_f32();
            }
        }
        other => {
            return Err(ModelError::TensorDTypeMismatch {
                name: "per_layer_token_embd".into(),
                expected: DType::F32,
                got: other,
            });
        }
    }
    Ok(())
}

/// The PLE n-gram hash constants, host-side because ggml has no int64 and no
/// xor (`qwen4exp.cpp:1041-1043`).
#[derive(Debug, Clone)]
pub struct PleHashGeometry {
    /// N-gram length; the hash walks `n = 2..=ngram_size`.
    pub ngram_size: usize,
    /// Heads hashed per n-gram.
    pub heads_per_ngram: usize,
    /// Multiplier per context position (length `ngram_size`).
    pub layer_multipliers: Vec<u64>,
    /// Row offset per head.
    pub head_offsets: Vec<u32>,
    /// Row count per head; the hash takes `mixed % head_vocab_sizes[h]`.
    pub head_vocab_sizes: Vec<u32>,
    /// Token id that truncates the window.
    pub eos_token_id: u32,
}

impl PleHashGeometry {
    /// `(ngram_size - 1) * heads_per_ngram` rows per token.
    pub fn n_heads(&self) -> usize {
        self.ngram_size
            .saturating_sub(1)
            .saturating_mul(self.heads_per_ngram)
    }

    /// Build the geometry from a parsed [`Qwen4ExpConfig`]. The parse step
    /// already validated the lengths and bounds; this only re-labels them.
    ///
    /// [`Qwen4ExpConfig`]: crate::model::config::Qwen4ExpConfig
    pub fn from_config(cfg: &crate::model::config::Qwen4ExpConfig) -> Self {
        Self {
            ngram_size: cfg.ple_ngram_size,
            heads_per_ngram: cfg.ple_heads_per_ngram,
            layer_multipliers: cfg.ple_layer_multipliers.clone(),
            head_offsets: cfg.ple_head_offsets.clone(),
            head_vocab_sizes: cfg.ple_head_vocab_sizes.clone(),
            eos_token_id: cfg.ple_eos_token_id,
        }
    }

    /// Row index per head for one position.
    ///
    /// `window[0]` is the token itself and `window[s]` is `s` positions back;
    /// a short window is EOS-padded, and the first EOS truncates every later
    /// slot to EOS (`qwen4exp.cpp:1101-1127`). Then
    /// `mixed_n = t0*m0 ^ ... ^ t_{n-1}*m_{n-1}` (recomputed per `n`, so the
    /// bigram is the trigram's first two terms) and
    /// `row_h = mixed % vocab[h] + offset[h]`.
    pub fn row_indices(&self, window: &[u32]) -> ModelResult<Vec<u32>> {
        let n = self.ngram_size;
        let n_heads = self.n_heads();
        if n < 2 || self.heads_per_ngram == 0 {
            return Err(ModelError::ConfigError(
                "PLE hash geometry has no n-gram heads".into(),
            ));
        }
        if self.layer_multipliers.len() < n {
            return Err(ModelError::ConfigError(format!(
                "PLE layer_multipliers has {} entries for an n-gram of {n}",
                self.layer_multipliers.len()
            )));
        }
        // Only the first `n_heads` entries are read; upstream accepts an
        // array longer than the head count and ignores the tail.
        if self.head_offsets.len() < n_heads || self.head_vocab_sizes.len() < n_heads {
            return Err(ModelError::ConfigError(format!(
                "PLE head arrays must have at least {n_heads} entries"
            )));
        }
        if self.head_vocab_sizes[..n_heads].contains(&0) {
            return Err(ModelError::ConfigError(
                "PLE head vocab size must be nonzero".into(),
            ));
        }

        let eos = self.eos_token_id;
        let mut ctx = vec![0u32; n];
        ctx[0] = window.first().copied().unwrap_or(eos);
        let mut cut = false;
        for (s, slot) in ctx.iter_mut().enumerate().take(n).skip(1) {
            let t = window.get(s).copied().unwrap_or(eos);
            cut = cut || t == eos;
            *slot = if cut { eos } else { t };
        }

        let mut rows = vec![0u32; n_heads];
        for nn in 2..=n {
            let mut mixed = (ctx[0] as u64).wrapping_mul(self.layer_multipliers[0]);
            for (j, &t) in ctx.iter().enumerate().take(nn).skip(1) {
                mixed ^= (t as u64).wrapping_mul(self.layer_multipliers[j]);
            }
            let base = (nn - 2) * self.heads_per_ngram;
            for g in 0..self.heads_per_ngram {
                let h = base + g;
                rows[h] =
                    (mixed % u64::from(self.head_vocab_sizes[h])) as u32 + self.head_offsets[h];
            }
        }
        Ok(rows)
    }
}

/// Grouped RMSNorm over a flat `[hc * n_embd]` vector whose stream `c`
/// occupies `c * n_embd..(c + 1) * n_embd`, the order the projections emit.
/// `gamma` is the `[n_embd, hc]` weight flattened GGUF column-major
/// (`gamma(e, c)` at `c * n_embd + e`), so it indexes the same stream-major
/// slot as `x`.
fn grouped_norm(x: &[f32], gamma: &[f32], n_embd: usize, hc: usize, eps: f32, out: &mut [f32]) {
    for c in 0..hc {
        let base = c * n_embd;
        let mut sum_sq = 0.0f32;
        for e in 0..n_embd {
            let v = x[base + e];
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq / n_embd as f32 + eps).sqrt();
        for e in 0..n_embd {
            out[base + e] = x[base + e] * inv_rms * gamma[base + e];
        }
    }
}

/// Depthwise causal conv, dilated by the n-gram size, as a sum of shifted
/// copies (`qwen4exp.cpp:1249-1290`).
///
/// `normalized` and `out` are `[tokens, channels]`; `history` is
/// `[channels, hist]` (`hist = (kernel - 1) * dilation` positions, oldest
/// first) and `taps` is the raw GGUF `[kernel, channels]` kernel with
/// `ne0 = kernel` fastest, i.e. `taps[ch * kernel + k]`. The history is the
/// front of the padded signal, so
/// `out[ch, t] = sum_k taps[ch, k] * full[ch, k * dilation + t]`.
fn depthwise_conv_dilated(
    normalized: &[f32],
    history: &[f32],
    channels: usize,
    kernel: usize,
    dilation: usize,
    taps: &[f32],
    out: &mut [f32],
) -> ModelResult<()> {
    if channels == 0 || kernel == 0 {
        return Err(ModelError::ConfigError(
            "PLE conv requires nonzero channels and kernel".into(),
        ));
    }
    if !normalized.len().is_multiple_of(channels) || out.len() != normalized.len() {
        return Err(ModelError::TensorShapeMismatch {
            name: "PLE conv".into(),
            expected: vec![normalized.len()],
            got: vec![out.len()],
        });
    }
    if taps.len() != kernel * channels {
        return Err(ModelError::ConfigError(format!(
            "PLE conv kernel has {} taps, expected {}",
            taps.len(),
            kernel * channels
        )));
    }
    let hist = (kernel - 1) * dilation;
    if history.len() != hist * channels {
        return Err(ModelError::ConfigError(format!(
            "PLE conv history has {} values, expected {}",
            history.len(),
            hist * channels
        )));
    }
    let tokens = normalized.len() / channels;
    for t in 0..tokens {
        for ch in 0..channels {
            let mut acc = 0.0f32;
            for k in 0..kernel {
                let i = k * dilation + t;
                let v = if i < hist {
                    history[ch * hist + i]
                } else {
                    normalized[(i - hist) * channels + ch]
                };
                acc += taps[ch * kernel + k] * v;
            }
            out[t * channels + ch] = acc;
        }
    }
    Ok(())
}

/// One PLE module: the `ple_key`/`ple_value` projections, the three grouped
/// `[n_embd, hc]` norms and the depthwise `ple_conv1d` kernel that fuse the
/// gathered n-gram rows into the widened residual (`qwen4exp.cpp:1209-1296`).
#[derive(Debug)]
pub struct PleLayer {
    /// `[n_embd, hc * n_embd]`, gathers the concatenated rows to `hc * n_embd`.
    pub key: Linear,
    /// `[n_embd, n_embd]`, the value broadcast over the streams.
    pub value: Linear,
    /// `[n_embd, hc]` gamma for the gathered key (flattened).
    pub norm_key: RMSNorm,
    /// `[n_embd, hc]` gamma for the residual query (flattened).
    pub norm_query: RMSNorm,
    /// `[n_embd, hc]` gamma before the conv (flattened).
    pub norm_conv: RMSNorm,
    /// `[kernel, hc * n_embd]` depthwise conv kernel, decoded to F32.
    pub conv1d: Tensor,
    n_embd: usize,
    hc: usize,
    kernel: usize,
}

impl PleLayer {
    /// Assemble the module from its stored weights. The three gammas are
    /// `[n_embd, hc]` in any of F32/F16/BF16 (stored GGUF column-major, as in
    /// [`HcBlock`]); a quantized gamma is refused. Shapes are cross-checked
    /// so a transposed weight fails at load, not on the first forward.
    pub fn new(
        key: Linear,
        value: Linear,
        norm_key: Tensor,
        norm_query: Tensor,
        norm_conv: Tensor,
        conv1d: Tensor,
        eps: f32,
    ) -> ModelResult<Self> {
        let (norm_key, n_embd, hc) = grouped_gamma(&norm_key, "ple_norm_key", eps)?;
        let (norm_query, nq, hq) = grouped_gamma(&norm_query, "ple_norm_query", eps)?;
        let (norm_conv, nc, hc_c) = grouped_gamma(&norm_conv, "ple_norm_conv", eps)?;
        if nq != n_embd || nc != n_embd || hq != hc || hc_c != hc {
            return Err(ModelError::TensorShapeMismatch {
                name: "ple norm gamma".into(),
                expected: vec![n_embd, hc],
                got: vec![nq, hq],
            });
        }
        let hc_dim = n_embd.checked_mul(hc).ok_or_else(|| {
            ModelError::ConfigError("PLE layer: n_embd * hc overflows usize".into())
        })?;
        if key.in_features != n_embd || key.out_features != hc_dim {
            return Err(ModelError::TensorShapeMismatch {
                name: "ple_key weight".into(),
                expected: vec![n_embd, hc_dim],
                got: key.weight.shape().to_vec(),
            });
        }
        if value.in_features != n_embd || value.out_features != n_embd {
            return Err(ModelError::TensorShapeMismatch {
                name: "ple_value weight".into(),
                expected: vec![n_embd, n_embd],
                got: value.weight.shape().to_vec(),
            });
        }
        let conv1d = norm_weight_to_f32(&conv1d, "ple_conv1d")?;
        if conv1d.ndim() != 2 || conv1d.shape()[0] == 0 || conv1d.shape()[1] != hc_dim {
            return Err(ModelError::TensorShapeMismatch {
                name: "ple_conv1d weight".into(),
                expected: vec![0, hc_dim],
                got: conv1d.shape().to_vec(),
            });
        }
        let kernel = conv1d.shape()[0];
        Ok(Self {
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
            n_embd,
            hc,
            kernel,
        })
    }

    /// Inject the gathered PLE rows into `res_hc` (`[n_embd, hc, T]`) and
    /// return the widened residual.
    ///
    /// `row_indices` is `n_heads * T`, token-major (`token t`'s rows at
    /// `t * n_heads..(t + 1) * n_heads`); `head_dim = n_embd / n_heads` is
    /// `table.row_width()` and the concatenated rows fill `n_embd`.
    /// `conv_history` is the previous tokens' normalized signal laid out
    /// `[hc * n_embd, hist]` channel-major (`ch * hist + p`, oldest first)
    /// with `hist = (kernel - 1) * dilation`; pass an empty slice for a
    /// sequence's first chunk. `dilation` is the n-gram size.
    pub fn forward(
        &self,
        table: &PleTable,
        row_indices: &[u32],
        res_hc: &Tensor,
        conv_history: &[f32],
        dilation: usize,
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        let shape = res_hc.shape();
        if shape.len() != 3 || shape[1] != self.hc || shape[0] != self.n_embd {
            return Err(ModelError::TensorShapeMismatch {
                name: "ple residual".into(),
                expected: vec![self.n_embd, self.hc, 0],
                got: shape.to_vec(),
            });
        }
        let n_tokens = shape[2];
        let (n_embd, hc) = (self.n_embd, self.hc);
        let hc_dim = n_embd * hc;
        let head_dim = table.row_width();
        if head_dim == 0 || !n_embd.is_multiple_of(head_dim) {
            return Err(ModelError::TensorShapeMismatch {
                name: "PLE table row width".into(),
                expected: vec![n_embd],
                got: vec![head_dim],
            });
        }
        let n_heads = n_embd / head_dim;
        let want_rows = n_heads.checked_mul(n_tokens).ok_or_else(|| {
            ModelError::ConfigError("PLE forward: n_heads * T overflows usize".into())
        })?;
        if row_indices.len() != want_rows {
            return Err(ModelError::TensorShapeMismatch {
                name: "PLE row indices".into(),
                expected: vec![want_rows],
                got: vec![row_indices.len()],
            });
        }

        let res = res_hc.as_f32()?;
        let gamma_key = self.norm_key.weight.as_f32()?;
        let gamma_query = self.norm_query.weight.as_f32()?;
        let gamma_conv = self.norm_conv.weight.as_f32()?;
        let taps = self.conv1d.as_f32()?;
        let eps = self.norm_key.eps;

        let mut emb = Tensor::zeros(vec![n_embd], DType::F32);
        let mut key = Tensor::zeros(vec![hc_dim], DType::F32);
        let mut value = Tensor::zeros(vec![n_embd], DType::F32);

        // Reused per token; the two `*_seq` buffers keep each token's signal
        // for the cross-token conv and the final add.
        let mut gathered = vec![0.0f32; n_embd];
        let mut hidden_c = vec![0.0f32; hc_dim];
        let mut key_n = vec![0.0f32; hc_dim];
        let mut query_n = vec![0.0f32; hc_dim];
        let mut gated = vec![0.0f32; hc_dim];
        let mut gate = vec![0.0f32; hc];
        let mut gated_seq = vec![0.0f32; hc_dim * n_tokens];
        let mut normalized_seq = vec![0.0f32; hc_dim * n_tokens];
        let mut conv_seq = vec![0.0f32; hc_dim * n_tokens];
        let inv_sqrt_n = 1.0 / (n_embd as f32).sqrt();

        for t in 0..n_tokens {
            table.gather(&row_indices[t * n_heads..(t + 1) * n_heads], &mut gathered)?;
            emb.as_f32_mut()?.copy_from_slice(&gathered);
            self.key.forward(&emb, &mut key, backend)?;
            self.value.forward(&emb, &mut value, backend)?;

            // Query the residual stream by (e, c) at our row-major
            // [n_embd, hc, T] slot (e * hc + c) * T + t; repack to the
            // stream-major order grouped_norm expects.
            for c in 0..hc {
                for e in 0..n_embd {
                    hidden_c[c * n_embd + e] = res[(e * hc + c) * n_tokens + t];
                }
            }
            grouped_norm(key.as_f32()?, gamma_key, n_embd, hc, eps, &mut key_n);
            grouped_norm(&hidden_c, gamma_query, n_embd, hc, eps, &mut query_n);

            // Per-stream dot product, scaled; signed square root before the
            // sigmoid (`qwen4exp.cpp:1229-1234`).
            for (c, g) in gate.iter_mut().enumerate() {
                let mut s = 0.0f32;
                for e in 0..n_embd {
                    s += key_n[c * n_embd + e] * query_n[c * n_embd + e];
                }
                s *= inv_sqrt_n;
                let mag = s.abs().max(1e-6).sqrt();
                let signed = if s.is_sign_negative() { -mag } else { mag };
                *g = 1.0 / (1.0 + (-signed).exp());
            }

            let v = value.as_f32()?;
            for c in 0..hc {
                for e in 0..n_embd {
                    gated[c * n_embd + e] = v[e] * gate[c];
                }
            }
            gated_seq[t * hc_dim..(t + 1) * hc_dim].copy_from_slice(&gated);
            grouped_norm(
                &gated,
                gamma_conv,
                n_embd,
                hc,
                eps,
                &mut normalized_seq[t * hc_dim..(t + 1) * hc_dim],
            );
        }

        depthwise_conv_dilated(
            &normalized_seq,
            conv_history,
            hc_dim,
            self.kernel,
            dilation,
            taps,
            &mut conv_seq,
        )?;

        let mut out = Tensor::zeros(vec![n_embd, hc, n_tokens], DType::F32);
        let out_data = out.as_f32_mut()?;
        for t in 0..n_tokens {
            for c in 0..hc {
                for e in 0..n_embd {
                    let idx = (e * hc + c) * n_tokens + t;
                    let ch = e + c * n_embd;
                    let x = conv_seq[t * hc_dim + ch];
                    out_data[idx] = res[idx] + gated_seq[t * hc_dim + ch] + x / (1.0 + (-x).exp());
                }
            }
        }
        Ok(out)
    }
}

/// Decode a `[n_embd, hc]` gamma and store it flattened for
/// [`grouped_norm`], matching [`HcBlock`]: GGUF column-major, `hidden_size`
/// is `n_embd`. Returns `(norm, n_embd, hc)`.
fn grouped_gamma(t: &Tensor, name: &str, eps: f32) -> ModelResult<(RMSNorm, usize, usize)> {
    let w = norm_weight_to_f32(t, name)?;
    if w.ndim() != 2 {
        return Err(ModelError::TensorShapeMismatch {
            name: name.into(),
            expected: vec![0, 0],
            got: t.shape().to_vec(),
        });
    }
    let n_embd = w.shape()[0];
    let hc = w.shape()[1];
    let len = n_embd
        .checked_mul(hc)
        .ok_or_else(|| ModelError::ConfigError(format!("{name}: n_embd * hc overflows")))?;
    Ok((
        RMSNorm {
            weight: w.reshape(vec![len])?,
            eps,
            hidden_size: n_embd,
        },
        n_embd,
        hc,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::default_backend;

    fn t(data: &[f32], shape: &[usize]) -> Tensor {
        Tensor::from_f32(data, shape.to_vec()).unwrap()
    }

    fn linear(weight: &[f32], in_f: usize, out_f: usize, bias: Option<&[f32]>) -> Linear {
        let w = t(weight, &[in_f, out_f]);
        let b = bias.map(|b| t(b, &[out_f]));
        Linear::new(w, b).unwrap()
    }

    fn gamma_ones(n_embd: usize, hc: usize) -> Tensor {
        t(&vec![1.0; n_embd * hc], &[n_embd, hc])
    }

    /// Build a block whose gate is a constant: `down` is zero and `up` is a
    /// zero matrix plus `bias`, so `gate = bias` regardless of the input.
    fn block_constant_gate(n_embd: usize, hc: usize, hc_lr: usize, gate: f32) -> HcBlock {
        let hc_dim = n_embd * hc;
        let down = linear(&vec![0.0; hc_dim * hc_lr], hc_dim, hc_lr, None);
        let up = linear(
            &vec![0.0; hc_lr * hc_dim],
            hc_lr,
            hc_dim,
            Some(&vec![gate; hc_dim]),
        );
        HcBlock::new(gamma_ones(n_embd, hc), 0.0, down, up, None).unwrap()
    }

    fn assert_close(actual: f32, expected: f32, what: &str) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "{what}: expected {expected}, got {actual}"
        );
    }

    #[test]
    fn mix_mean_collapses_the_streams() {
        // n_embd = 2, hc = 2, one token. Each stream has unit RMS and
        // gamma = 1, so xn is the raw residual: stream 0 = [1, 1],
        // stream 1 = [2, -2] -> xn = [1, -1]. A zero gate makes
        // sigmoid(gate) = 0.5 for every element.
        let backend = default_backend();
        let block = block_constant_gate(2, 2, 2, 0.0);
        // [n_embd, hc, T] row-major, (e, c) pairs: (0,0)=1, (0,1)=2,
        // (1,0)=1, (1,1)=-2.
        let residual = t(&[1.0, 2.0, 1.0, -2.0], &[2, 2, 1]);

        let (mixed, inject) = block.mix(&residual, 2, backend.as_ref()).unwrap();

        assert_eq!(mixed.shape(), &[2, 1]);
        assert_eq!(inject.shape(), &[2, 1]);
        // e = 0: 0.5 * (1 + 1) / 2 = 0.5. e = 1: 0.5 * (1 - 1) / 2 = 0.
        let m = mixed.as_f32().unwrap();
        assert_close(m[0], 0.5, "mixed[0]");
        assert_close(m[1], 0.0, "mixed[1]");
        // Not a sum (would be 1.0) and not a max (would be 0.5 at e = 1).
        assert!(
            (m[0] - 1.0).abs() > 0.4,
            "the collapse must average the streams, not sum them"
        );
        assert!(
            (m[1] - 0.5).abs() > 0.4,
            "the collapse must average the streams, not take the max"
        );
        // No inject projection means a zero injection -> a plain add later.
        assert_eq!(inject.as_f32().unwrap(), &[0.0, 0.0]);
    }

    #[test]
    fn mix_gate_is_sigmoid_not_silu() {
        // Same residual as above; a constant gate of 2 gives
        // sigmoid(2) = 0.880797. silu(2) = 2 * sigmoid(2) = 1.761594, so the
        // assertion below fails if the gate is implemented as silu.
        let backend = default_backend();
        let block = block_constant_gate(2, 2, 2, 2.0);
        let residual = t(&[1.0, 2.0, 1.0, -2.0], &[2, 2, 1]);

        let (mixed, _) = block.mix(&residual, 2, backend.as_ref()).unwrap();

        let sig = 1.0 / (1.0 + (-2.0f32).exp());
        let silu = 2.0 * sig;
        let m = mixed.as_f32().unwrap();
        assert_close(m[0], sig, "mixed[0] uses sigmoid(gate)");
        assert_close(m[1], 0.0, "mixed[1]");
        assert!(
            (m[0] - silu).abs() > 0.5,
            "gate must be sigmoid, not silu: sigmoid(2)={sig}, silu(2)={silu}, got {}",
            m[0]
        );
    }

    #[test]
    fn mix_bottleneck_is_silu_of_lo_over_hc() {
        // n_embd = 2, hc = 2, hc_low_rank = 1, one token, gamma = 1, eps = 0.
        // Both streams are [1, 1] (unit RMS), so xn = [1, 1, 1, 1] in the
        // stream-major order the projections use. `down = [1, 1, 1, 1]`
        // gives lo = 4, so the gate is driven by silu(4 / 2) = silu(2).
        // `up = [1, 0, 0, 0]` routes that single value into stream 0 / e = 0.
        let backend = default_backend();
        let hc_dim = 4;
        let down = linear(&[1.0; 4], hc_dim, 1, None);
        let up = linear(&[1.0, 0.0, 0.0, 0.0], 1, hc_dim, None);
        let block = HcBlock::new(gamma_ones(2, 2), 0.0, down, up, None).unwrap();
        let residual = t(&[1.0, 1.0, 1.0, 1.0], &[2, 2, 1]);

        let (mixed, _) = block.mix(&residual, 2, backend.as_ref()).unwrap();

        // Oracle: gate = up(silu(down(xn) / hc)) = up(silu(4 / 2)) = up(silu(2)).
        // With up = [1, 0, 0, 0] only stream 0 / e = 0 is gated:
        //   mixed[0] = 0.5 * (1 * sigmoid(silu(2)) + 1 * sigmoid(0))
        //            = 0.5 * (0.853409... + 0.5) = 0.6767046.
        // mixed[1] = 0.5 * (1 * sigmoid(0) + 1 * sigmoid(0)) = 0.5.
        let m = mixed.as_f32().unwrap();
        assert_close(
            m[0],
            0.676_704_6,
            "mixed[0] pinned to the hand-computed silu(lo / hc) value",
        );
        assert_close(m[1], 0.5, "mixed[1]");
        // The brief's paraphrase (silu(lo) / hc) would give 0.688_484 instead;
        // this test is not vacuous against that transcription.
        assert!(
            (m[0] - 0.688_484).abs() > 1e-3,
            "gate must use silu(lo / hc), the oracle's order"
        );
    }

    #[test]
    fn mix_gamma_uses_gguf_column_major_index() {
        // n_embd = 3 != hc = 2. A loaded `[n_embd, hc]` weight is GGUF
        // column-major (loader copies raw bytes, vec_mat indexes `i + j*k`),
        // so gamma(e, c) lives at raw index e + c * n_embd. The raw bytes
        // here are [1, 2, 3, 4, 5, 6], i.e.
        //   gamma(:, 0) = [1, 2, 3], gamma(:, 1) = [4, 5, 6].
        // Row-major `e * hc + c` indexing would instead pair (1, 2), (3, 4),
        // (5, 6) and give mixed = [0.75, 1.75, 2.75], not [1.25, 1.75, 2.25].
        let backend = default_backend();
        let gamma = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
        let down = linear(&[0.0; 6], 6, 1, None); // lo = 0
        let up = linear(&[0.0; 6], 1, 6, Some(&[0.0; 6])); // gate = 0
        let block = HcBlock::new(gamma, 0.0, down, up, None).unwrap();
        // Both streams are [1, 1, 1]: unit RMS, so xn = gamma elementwise.
        let residual = t(&[1.0; 6], &[3, 2, 1]);

        let (mixed, _) = block.mix(&residual, 2, backend.as_ref()).unwrap();

        let m = mixed.as_f32().unwrap();
        // sigmoid(0) = 0.5; mean over two streams => 0.25 * (gamma(e,0)+gamma(e,1)).
        assert_close(m[0], 0.25 * (1.0 + 4.0), "mixed[0]");
        assert_close(m[1], 0.25 * (2.0 + 5.0), "mixed[1]");
        assert_close(m[2], 0.25 * (3.0 + 6.0), "mixed[2]");
    }

    #[test]
    fn mix_inject_projection_is_written_back_per_stream() {
        // n_embd = 3 != hc = 2. Unit gamma and unit-RMS streams make the
        // projection input the all-ones [hc * n_embd] vector, so the
        // returned injection is just the column sums of the inject weight.
        // The weight is a loaded `[hc * n_embd, hc]` tensor in GGUF
        // column-major order: column c is contiguous, so
        //   inject[:, 0] = [1, 2, 3, 4, 5, 6],
        //   inject[:, 1] = [10, 20, 30, 40, 50, 60].
        let backend = default_backend();
        let down = linear(&[0.0; 6], 6, 1, None);
        let up = linear(&[0.0; 6], 1, 6, Some(&[0.0; 6]));
        let inject = linear(
            &[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0,
            ],
            6,
            2,
            None,
        );
        let block = HcBlock::new(gamma_ones(3, 2), 0.0, down, up, Some(inject)).unwrap();
        let residual = t(&[1.0; 6], &[3, 2, 1]);

        let (mixed, injection) = block.mix(&residual, 2, backend.as_ref()).unwrap();

        assert_eq!(mixed.shape(), &[3, 1]);
        assert_eq!(injection.shape(), &[2, 1]);
        let inj = injection.as_f32().unwrap();
        assert_close(inj[0], 21.0, "stream 0 injection");
        assert_close(inj[1], 210.0, "stream 1 injection");
    }

    #[test]
    fn combine_zero_injection_is_a_plain_residual_add() {
        // w = 2 * sigmoid(0) = 1, so out = residual + block_out broadcast.
        let backend = default_backend();
        let residual = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2, 1]);
        let block_out = t(&[10.0, 20.0], &[2, 1]);
        let inject = t(&[0.0, 0.0], &[2, 1]);

        let out = hc_combine(&residual, &block_out, &inject, 2, backend.as_ref()).unwrap();

        assert_eq!(out.shape(), &[2, 2, 1]);
        let o = out.as_f32().unwrap();
        // e = 0: stream 0 = 1 + 10, stream 1 = 2 + 10.
        // e = 1: stream 0 = 3 + 20, stream 1 = 4 + 20.
        assert_eq!(o, &[11.0, 12.0, 23.0, 24.0]);
    }

    #[test]
    fn combine_scales_each_stream_by_two_sigmoid_of_inject_over_hc() {
        // hc = 2, inject = [2, -2] -> w = [2*sigmoid(1), 2*sigmoid(-1)].
        // The whole point of the 2*sigmoid is that it is centred on one.
        let backend = default_backend();
        let residual = t(&[0.0, 0.0, 0.0, 0.0], &[2, 2, 1]);
        let block_out = t(&[1.0, 1.0], &[2, 1]);
        let inject = t(&[2.0, -2.0], &[2, 1]);

        let out = hc_combine(&residual, &block_out, &inject, 2, backend.as_ref()).unwrap();

        let w0 = 2.0 / (1.0 + (-1.0f32).exp());
        let w1 = 2.0 / (1.0 + (1.0f32).exp());
        let o = out.as_f32().unwrap();
        assert_close(o[0], w0, "stream 0, e = 0");
        assert_close(o[1], w1, "stream 1, e = 0");
        assert_close(o[2], w0, "stream 0, e = 1");
        assert_close(o[3], w1, "stream 1, e = 1");
        // Centred on one: a zero inject would give w = 1, not 0 or 2.
        assert!((w0 - 1.0).abs() > 0.4);
    }

    // ------------------------------------------------------------------
    // PLE n-gram lookup
    // ------------------------------------------------------------------

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// `[current, predecessor]` with two heads: head 0 owns rows `[0, 2)`,
    /// head 1 owns rows `[10, 13)`, so the two heads disagree about which
    /// row a given hash lands on.
    fn geom_two_heads() -> PleHashGeometry {
        PleHashGeometry {
            ngram_size: 2,
            heads_per_ngram: 2,
            layer_multipliers: vec![1, 1],
            head_offsets: vec![0, 10],
            head_vocab_sizes: vec![2, 3],
            eos_token_id: 99,
        }
    }

    #[test]
    fn ple_table_gathers_selected_rows() {
        // 4 rows of width 2, each row a distinct constant.
        let bytes = f32_bytes(&[1., 2., 3., 4., 5., 6., 7., 8.]);
        let table = PleTable::from_bytes(bytes, 2, DType::F32).unwrap();
        assert_eq!(table.rows(), 4);
        assert_eq!(table.row_width(), 2);

        let mut out = [0.0f32; 4];
        table.gather(&[2, 0], &mut out).unwrap();
        assert_eq!(out, [5., 6., 1., 2.]);
        // Requesting the rows in a different order must not re-sort them.
        table.gather(&[1, 3], &mut out).unwrap();
        assert_eq!(out, [3., 4., 7., 8.]);
    }

    #[test]
    fn ple_table_gather_decodes_bf16_on_read() {
        use half::bf16;
        let vals = [1.5f32, -2.25, 3.0, 4.0];
        let bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect();
        let table = PleTable::from_bytes(bytes, 2, DType::BF16).unwrap();

        let mut out = [0.0f32; 2];
        table.gather(&[1], &mut out).unwrap();
        assert_eq!(out, [3.0, 4.0]);
    }

    #[test]
    fn ple_table_rejects_out_of_range_row() {
        let table = PleTable::from_bytes(f32_bytes(&[1., 2.]), 2, DType::F32).unwrap();
        let mut out = [0.0f32; 2];
        assert!(
            table.gather(&[1], &mut out).is_err(),
            "row 1 of a 1-row table must be refused"
        );
    }

    #[test]
    fn ple_hash_uses_each_heads_own_row_count() {
        let g = geom_two_heads();
        assert_eq!(g.n_heads(), 2);
        // window [current, predecessor] = [1, 2] -> mixed = 1 ^ 2 = 3.
        // head 0: 3 % 2 + 0 = 1; head 1: 3 % 3 + 10 = 10.
        // Reusing head 0's modulus for head 1 would give 3 % 2 + 10 = 11.
        assert_eq!(g.row_indices(&[1, 2]).unwrap(), vec![1, 10]);
    }

    #[test]
    fn ple_hash_cuts_the_window_at_eos_and_treats_missing_as_eos() {
        let g = geom_two_heads();
        // An EOS predecessor is replaced by EOS and cuts everything after.
        // mixed = 1 ^ 99 = 98 -> head 0: 98 % 2 + 0 = 0, head 1: 98 % 3 + 10 = 12.
        assert_eq!(g.row_indices(&[1, 99]).unwrap(), vec![0, 12]);
        // A missing predecessor (before the sequence start) reads as EOS, so
        // a short window matches an explicit EOS in the same slot.
        assert_eq!(g.row_indices(&[1]).unwrap(), vec![0, 12]);
    }

    #[test]
    fn ple_hash_prefix_uses_one_multiplier_per_ngram_step() {
        let g = PleHashGeometry {
            ngram_size: 3,
            heads_per_ngram: 1,
            layer_multipliers: vec![1, 2, 3],
            head_offsets: vec![0, 5],
            head_vocab_sizes: vec![3, 7],
            eos_token_id: 99,
        };
        // window [1, 1, 1]:
        //   bigram mixed = 1*1 ^ 1*2 = 3     -> head 0 = 3 % 3 + 0 = 0.
        //   trigram mixed = 3 ^ 1*3 = 0      -> head 1 = 0 % 7 + 5 = 5.
        // A loop that restarted the roll per n would disagree on head 1.
        assert_eq!(g.row_indices(&[1, 1, 1]).unwrap(), vec![0, 5]);
    }

    #[test]
    fn ple_geometry_from_config_maps_every_field() {
        use crate::model::config::Qwen4ExpConfig;
        let cfg = Qwen4ExpConfig {
            ple_ngram_size: 2,
            ple_heads_per_ngram: 2,
            ple_layer_multipliers: vec![1, 1],
            ple_head_offsets: vec![0, 10],
            ple_head_vocab_sizes: vec![2, 3],
            ple_eos_token_id: 99,
            ..Default::default()
        };
        let g = PleHashGeometry::from_config(&cfg);
        assert_eq!(g.n_heads(), 2);
        // Same window as `ple_hash_uses_each_heads_own_row_count`.
        assert_eq!(g.row_indices(&[1, 2]).unwrap(), vec![1, 10]);
    }

    #[test]
    fn ple_hash_drops_spare_trailing_entries() {
        // Arrays longer than the hash reads still work: only the first
        // `ngram_size` multipliers and `n_heads` head entries participate.
        let g = PleHashGeometry {
            ngram_size: 2,
            heads_per_ngram: 2,
            layer_multipliers: vec![1, 1, 123],
            head_offsets: vec![0, 10, 77],
            head_vocab_sizes: vec![2, 3, 55],
            eos_token_id: 99,
        };
        assert_eq!(g.row_indices(&[1, 2]).unwrap(), vec![1, 10]);

        // A zero in the ignored tail is fine; a zero in the used prefix is
        // still refused.
        let mut tail_zero = g.clone();
        tail_zero.head_vocab_sizes = vec![2, 3, 0];
        assert!(tail_zero.row_indices(&[1, 2]).is_ok());

        let mut prefix_zero = g;
        prefix_zero.head_vocab_sizes = vec![2, 0, 55];
        assert!(prefix_zero.row_indices(&[1, 2]).is_err());
    }

    // ------------------------------------------------------------------
    // PLE injection
    // ------------------------------------------------------------------

    /// A PLE layer with all-ones gammas and no bias, so a test only has to
    /// reason about the projections and the conv taps.
    fn ple_layer_ones_gamma(
        n_embd: usize,
        hc: usize,
        kernel: usize,
        key_w: &[f32],
        value_w: &[f32],
        conv_w: &[f32],
    ) -> PleLayer {
        let gamma = || t(&vec![1.0; n_embd * hc], &[n_embd, hc]);
        PleLayer::new(
            linear(key_w, n_embd, hc * n_embd, None),
            linear(value_w, n_embd, n_embd, None),
            gamma(),
            gamma(),
            gamma(),
            t(conv_w, &[kernel, hc * n_embd]),
            0.0,
        )
        .unwrap()
    }

    #[test]
    fn ple_forward_injects_gated_value_and_conv_into_every_stream() {
        let backend = default_backend();
        // n_embd = 3 != hc = 2, one head of width 3. `key` copies the
        // gathered row into both streams, `value` passes it through, and the
        // kernel-1 conv applies a distinct tap per channel.
        let key_w = [
            1., 0., 0., 0., 1., 0., 0., 0., 1., // stream 0: identity
            1., 0., 0., 0., 1., 0., 0., 0., 1., // stream 1: identity
        ];
        let value_w = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        let conv_w = [1., 2., 3., 4., 5., 6.];
        let layer = ple_layer_ones_gamma(3, 2, 1, &key_w, &value_w, &conv_w);

        let table = PleTable::from_bytes(f32_bytes(&[1., 2., 3.]), 3, DType::F32).unwrap();
        // hidden stream 0 = [1,1,1], stream 1 = [2,2,2], layout (e*hc+c).
        let res = t(&[1., 2., 1., 2., 1., 2.], &[3, 2, 1]);

        let out = layer
            .forward(&table, &[0], &res, &[], 1, backend.as_ref())
            .unwrap();

        assert_eq!(out.shape(), &[3, 2, 1]);
        let o = out.as_f32().unwrap();
        // Hand-computed from the oracle:
        //   key_n = [1,2,3]/rms = [0.46291, 0.92582, 1.38873] per stream
        //   s = dot(key_n, query_n)/sqrt(3) = 1.603567, gate = sigmoid(sqrt(|s|)) = 0.780112
        //   gated = value * gate, norm_conv = gated/rms, conv = silu(tap * norm)
        let expected = [2.064202, 4.380521, 4.160633, 8.144566, 7.442891, 12.670713];
        for (i, want) in expected.iter().enumerate() {
            assert!(
                (o[i] - want).abs() < 1e-4,
                "out[{i}]: expected {want}, got {}",
                o[i]
            );
        }
        // Every stream is touched: a zero/gated-into-one-stream bug leaves
        // the stream-1 entries equal to the hidden value.
        assert!((o[1] - 2.0).abs() > 0.5, "stream 1 must be injected");
        assert!((o[5] - 2.0).abs() > 0.5, "stream 1 must be injected");
    }

    #[test]
    fn ple_grouped_norm_reads_gamma_in_gguf_column_major_order() {
        // n_embd = 3 != hc = 2. Both streams are constant (unit RMS after
        // normalization), so out = gamma broadcast, stream by stream.
        // Column-major storage means gamma(:, 0) = [1,2,3] and
        // gamma(:, 1) = [4,5,6]; a row-major `e * hc + c` read would pair
        // them as [1,3,5] and [2,4,6].
        let x = [1., 1., 1., 2., 2., 2.];
        let gamma = [1., 2., 3., 4., 5., 6.];
        let mut out = [0.0f32; 6];

        grouped_norm(&x, &gamma, 3, 2, 0.0, &mut out);

        assert_eq!(out, [1., 2., 3., 4., 5., 6.]);
        assert_ne!(
            out,
            [1., 3., 5., 2., 4., 6.],
            "must not read gamma row-major"
        );
    }

    #[test]
    fn ple_depthwise_conv_reads_history_and_skips_by_dilation() {
        // channels = 2, kernel = 2, dilation = 2 => history holds 2 positions.
        let history = [1.0, 2.0, 3.0, 4.0]; // ch 0: [1, 2]; ch 1: [3, 4]
        let normalized = [5.0, 6.0, 7.0, 8.0]; // t0: (ch0, ch1); t1: (ch0, ch1)
        let taps = [1.0, 2.0, 10.0, 20.0]; // ch 0: (k0, k1); ch 1: (k0, k1)
        let mut out = [0.0f32; 4];

        depthwise_conv_dilated(&normalized, &history, 2, 2, 2, &taps, &mut out).unwrap();

        // out[ch, t] = sum_k taps[ch, k] * full[ch, k*dilation + t], with the
        // history prepended to the chunk. At t = 0 the k=0 tap must read
        // history, not the first chunk value.
        assert_eq!(out, [11.0, 150.0, 16.0, 200.0]);
    }

    #[test]
    fn ple_depthwise_conv_rejects_short_history() {
        let normalized = [1.0, 2.0];
        let short = [0.0f32; 2]; // needs (2-1)*2*2 = 4
        let taps = [1.0, 1.0, 1.0, 1.0];
        let mut out = [0.0f32; 2];
        assert!(depthwise_conv_dilated(&normalized, &short, 2, 2, 2, &taps, &mut out).is_err());
    }
}
