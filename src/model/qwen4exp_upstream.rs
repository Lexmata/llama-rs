//! Read the published `qwen4exp` GGUF layout (Qwen4-35B-A3B and friends) as
//! the canonical layout the qwen4exp builder consumes.
//!
//! The published GGUFs for the first open Qwen4 checkpoint (e.g.
//! `ggml-org/Qwen4-35B-A3B-GGUF`) differ from the layout our own converter
//! emits (`tests/fixtures/qwen4exp/hf_reference/make_hf_gguf.py`) in two ways,
//! both established by comparing the GGUF bytes against the HF SafeTensors
//! (`Qwen/Qwen4-35B-A3B`, layer 0; the BF16 tensors match bit-for-bit):
//!
//! 1. **Fused projections.** Three pairs of weights are concatenated along the
//!    output axis, first part first:
//!    * `hc_{attn,ffn}_down_inject` = `[down (hc_low_rank rows); inject (hc rows)]`
//!    * `attn_qkv_gate`             = `[q; k; v; z]` (`in_proj_qkv` then `in_proj_z`)
//!    * `ssm_beta_alpha`            = `[beta; alpha]` (`in_proj_b` then `in_proj_a`)
//! 2. **Tiled value heads.** Every gated-DeltaNet tensor indexed by value head
//!    stores its heads tiled over the key heads instead of grouped per key
//!    head: slot `p` holds HF value head `R * (p % NK) + p / NK`, where `NK` is
//!    the key-head count and `R = NV / NK`. That covers the v and z rows of
//!    `attn_qkv_gate`, both halves of `ssm_beta_alpha`, `ssm_a`, `ssm_dt.bias`,
//!    the v channels of `ssm_conv1d` and the input columns of `ssm_out`.
//!
//! [`UpstreamLayoutSource`] wraps any [`ModelSource`] and, only for a layer
//! whose file actually carries the fused tensors, answers the canonical names
//! (`hc_*_down`, `hc_*_inject`, `attn_qkv`, `attn_gate`, `ssm_beta`,
//! `ssm_alpha`, ...) with the split, HF-ordered tensors. Every forward
//! (CPU, per-op CUDA, the fused engine, pipeline shards) then sees exactly the
//! layout the HF reference oracle pins. A file in our own layout passes
//! through untouched.
//!
//! Quantized rows are moved as whole byte runs, so the reorder adds no
//! rounding. The one exception is `ssm_out`, whose head reorder permutes
//! *columns*: when a quant block straddles a head boundary the tensor is
//! dequantized to F32 first (a warning names the layer).

use std::sync::Arc;

use crate::gguf::GgufFile;
use crate::model::Architecture;
use crate::model::config::ModelConfig;
use crate::model::error::{ModelError, ModelResult};
use crate::model::loader::ModelSource;
use crate::model::streaming::{ExpertProj, ExpertStore, StreamingConfig, TensorSpec};
use crate::tensor::Tensor;

/// Gated-DeltaNet head geometry, from the config's `ssm.*` keys.
#[derive(Debug, Clone, Copy)]
struct GdnGeometry {
    num_k_heads: usize,
    num_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
}

impl GdnGeometry {
    fn from_config(cfg: &ModelConfig) -> ModelResult<Self> {
        let num_k_heads = cfg.ssm_n_group;
        let num_v_heads = cfg.ssm_dt_rank;
        if num_k_heads == 0 || num_v_heads == 0 || !num_v_heads.is_multiple_of(num_k_heads) {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp upstream layout: ssm.time_step_rank {num_v_heads} must be a nonzero \
                 multiple of ssm.group_count {num_k_heads}"
            )));
        }
        if cfg.ssm_d_inner == 0 || !cfg.ssm_d_inner.is_multiple_of(num_v_heads) {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp upstream layout: ssm.inner_size {} is not a multiple of {num_v_heads} \
                 value heads",
                cfg.ssm_d_inner
            )));
        }
        Ok(Self {
            num_k_heads,
            num_v_heads,
            head_k_dim: cfg.ssm_d_state,
            head_v_dim: cfg.ssm_d_inner / num_v_heads,
        })
    }

    fn key_dim(&self) -> usize {
        self.num_k_heads * self.head_k_dim
    }

    fn d_inner(&self) -> usize {
        self.num_v_heads * self.head_v_dim
    }

    fn qkv_dim(&self) -> usize {
        2 * self.key_dim() + self.d_inner()
    }

    /// `src[h]` is the stored (tiled) slot holding HF value head `h`.
    ///
    /// Stored slot `p = r * NK + k` holds HF head `h = R * k + r`, so HF head
    /// `h` is read from slot `(h % R) * NK + h / R`.
    fn untile(&self) -> Vec<usize> {
        let r = self.num_v_heads / self.num_k_heads;
        (0..self.num_v_heads)
            .map(|h| (h % r) * self.num_k_heads + h / r)
            .collect()
    }
}

/// Reorder `src.len()` consecutive groups of `group_bytes` bytes starting at
/// byte `offset` of every `stride`-byte record of `data`: output group `g`
/// takes input group `src[g]`. Bytes outside the groups are kept.
fn permute_groups(
    data: &[u8],
    stride: usize,
    offset: usize,
    group_bytes: usize,
    src: &[usize],
) -> Vec<u8> {
    let mut out = data.to_vec();
    for (rec_out, rec_in) in out.chunks_exact_mut(stride).zip(data.chunks_exact(stride)) {
        for (g, &s) in src.iter().enumerate() {
            let dst = offset + g * group_bytes;
            let from = offset + s * group_bytes;
            rec_out[dst..dst + group_bytes].copy_from_slice(&rec_in[from..from + group_bytes]);
        }
    }
    out
}

/// Bytes of one row (the GGUF `ne0` axis, `shape[0]`) of `t`.
fn row_bytes(t: &Tensor) -> usize {
    t.dtype().size_for_elements(t.shape()[0])
}

/// Rows `start..start + count` of a 2-D GGUF tensor (`shape = [ne0, ne1]`),
/// as their own tensor. Row slicing never splits a quant block.
fn slice_rows(t: &Tensor, start: usize, count: usize, name: &str) -> ModelResult<Tensor> {
    let shape = t.shape();
    if shape.len() != 2 || start + count > shape[1] {
        return Err(ModelError::TensorShapeMismatch {
            name: name.into(),
            expected: vec![shape.first().copied().unwrap_or(0), start + count],
            got: shape.to_vec(),
        });
    }
    let rb = row_bytes(t);
    let bytes = t.data()[start * rb..(start + count) * rb].to_vec();
    Ok(Tensor::new(bytes, vec![shape[0], count], t.dtype())?.with_name(name.to_string()))
}

/// Reorder the value-head row groups (`head_rows` rows each) that start at
/// row `first_row` of a 2-D tensor into HF order.
fn untile_rows(
    t: Tensor,
    first_row: usize,
    head_rows: usize,
    src: &[usize],
) -> ModelResult<Tensor> {
    let rb = row_bytes(&t);
    let group = head_rows * rb;
    let total = t.data().len();
    if first_row * rb + src.len() * group > total {
        return Err(ModelError::TensorShapeMismatch {
            name: t.name().unwrap_or("gdn tensor").to_string(),
            expected: vec![t.shape()[0], first_row + src.len() * head_rows],
            got: t.shape().to_vec(),
        });
    }
    let data = permute_groups(t.data(), total, first_row * rb, group, src);
    let name = t.name().map(str::to_string);
    let out = Tensor::new(data, t.shape().to_vec(), t.dtype())?;
    Ok(match name {
        Some(n) => out.with_name(n),
        None => out,
    })
}

/// Wraps a [`ModelSource`] so a published-layout qwen4exp GGUF reads as the
/// canonical layout. See the module docs.
pub(crate) struct UpstreamLayoutSource<'a> {
    inner: &'a dyn ModelSource,
    config: ModelConfig,
}

impl<'a> UpstreamLayoutSource<'a> {
    pub(crate) fn new(inner: &'a dyn ModelSource) -> Self {
        Self {
            inner,
            config: inner.config().clone(),
        }
    }

    fn geometry(&self) -> ModelResult<GdnGeometry> {
        GdnGeometry::from_config(&self.config)
    }

    /// The tensor this source synthesizes for `name`, `Ok(None)` when `name`
    /// is not one it translates (the caller then delegates).
    fn translate(&self, name: &str) -> ModelResult<Option<Tensor>> {
        let Some((layer, suffix)) = split_block_name(name) else {
            return Ok(None);
        };
        if let Some(t) = self.translate_hc(layer, suffix)? {
            return Ok(Some(t));
        }
        let fused = format!("blk.{layer}.attn_qkv_gate.weight");
        if !self.inner.has_tensor(&fused)? {
            return Ok(None);
        }
        let g = self.geometry()?;
        let src = g.untile();
        let t = match suffix {
            "attn_qkv.weight" => {
                let w = self.inner.load_tensor(&fused)?;
                let qkv = slice_rows(&w, 0, g.qkv_dim(), name)?;
                untile_rows(qkv, 2 * g.key_dim(), g.head_v_dim, &src)?
            }
            "attn_gate.weight" => {
                let w = self.inner.load_tensor(&fused)?;
                let z = slice_rows(&w, g.qkv_dim(), g.d_inner(), name)?;
                untile_rows(z, 0, g.head_v_dim, &src)?
            }
            "ssm_beta.weight" | "ssm_alpha.weight" => {
                let w = self
                    .inner
                    .load_tensor(&format!("blk.{layer}.ssm_beta_alpha.weight"))?;
                let start = if suffix == "ssm_beta.weight" {
                    0
                } else {
                    g.num_v_heads
                };
                let half = slice_rows(&w, start, g.num_v_heads, name)?;
                untile_rows(half, 0, 1, &src)?
            }
            "ssm_a" | "ssm_dt.bias" => {
                let t = self.inner.load_tensor(name)?;
                if t.numel() != g.num_v_heads || t.dtype().is_quantized() {
                    return Err(ModelError::TensorShapeMismatch {
                        name: name.into(),
                        expected: vec![g.num_v_heads],
                        got: t.shape().to_vec(),
                    });
                }
                let elem = t.dtype().size_for_elements(1);
                let data = permute_groups(t.data(), t.data().len(), 0, elem, &src);
                Tensor::new(data, t.shape().to_vec(), t.dtype())?.with_name(name.to_string())
            }
            "ssm_conv1d.weight" => {
                // `[kernel, qkv_dim]`: one row per channel; the v channels
                // follow the q and k channels.
                let t = self.inner.load_tensor(name)?;
                if t.shape().len() != 2 || t.shape()[1] != g.qkv_dim() {
                    return Err(ModelError::TensorShapeMismatch {
                        name: name.into(),
                        expected: vec![t.shape().first().copied().unwrap_or(0), g.qkv_dim()],
                        got: t.shape().to_vec(),
                    });
                }
                untile_rows(t, 2 * g.key_dim(), g.head_v_dim, &src)?
            }
            "ssm_out.weight" => self.untile_out_columns(name, layer, &g, &src)?,
            _ => return Ok(None),
        };
        Ok(Some(t))
    }

    /// `hc_{attn,ffn}_{down,inject}.weight` from a fused `*_down_inject`.
    fn translate_hc(&self, layer: usize, suffix: &str) -> ModelResult<Option<Tensor>> {
        let (tag, is_down) = match suffix {
            "hc_attn_down.weight" => ("hc_attn", true),
            "hc_attn_inject.weight" => ("hc_attn", false),
            "hc_ffn_down.weight" => ("hc_ffn", true),
            "hc_ffn_inject.weight" => ("hc_ffn", false),
            _ => return Ok(None),
        };
        let own = format!("blk.{layer}.{suffix}");
        if self.inner.has_tensor(&own)? {
            return Ok(None);
        }
        let fused_name = format!("blk.{layer}.{tag}_down_inject.weight");
        let Some(fused) = self.inner.try_load_tensor(&fused_name)? else {
            return Ok(None);
        };
        let qe = self
            .config
            .qwen4exp
            .as_ref()
            .ok_or_else(|| ModelError::MissingMetadata("qwen4exp config".into()))?;
        let (low_rank, hc) = (qe.hc_low_rank, qe.hc_count);
        if fused.shape().len() != 2 || fused.shape()[1] != low_rank + hc {
            return Err(ModelError::TensorShapeMismatch {
                name: fused_name,
                expected: vec![fused.shape().first().copied().unwrap_or(0), low_rank + hc],
                got: fused.shape().to_vec(),
            });
        }
        let t = if is_down {
            slice_rows(&fused, 0, low_rank, &own)?
        } else {
            slice_rows(&fused, low_rank, hc, &own)?
        };
        Ok(Some(t))
    }

    /// `ssm_out` (`[d_inner, n_embd]`, one row per output) with its input
    /// columns (value heads) put back in HF order.
    fn untile_out_columns(
        &self,
        name: &str,
        layer: usize,
        g: &GdnGeometry,
        src: &[usize],
    ) -> ModelResult<Tensor> {
        let mut t = self.inner.load_tensor(name)?;
        if t.shape().len() != 2 || t.shape()[0] != g.d_inner() {
            return Err(ModelError::TensorShapeMismatch {
                name: name.into(),
                expected: vec![g.d_inner(), t.shape().get(1).copied().unwrap_or(0)],
                got: t.shape().to_vec(),
            });
        }
        let block = t.dtype().block_size().max(1);
        if !g.head_v_dim.is_multiple_of(block) {
            tracing::warn!(
                layer,
                dtype = ?t.dtype(),
                "qwen4exp: ssm_out quant blocks straddle value heads; dequantizing to F32 \
                 to restore the HF head order"
            );
            t = crate::model::deepseek::tensor_to_f32(t)?;
        }
        let group = t.dtype().size_for_elements(g.head_v_dim);
        let data = permute_groups(t.data(), row_bytes(&t), 0, group, src);
        Ok(Tensor::new(data, t.shape().to_vec(), t.dtype())?.with_name(name.to_string()))
    }
}

/// `blk.{layer}.{suffix}` -> `(layer, suffix)`.
fn split_block_name(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer, suffix) = rest.split_once('.')?;
    Some((layer.parse().ok()?, suffix))
}

impl ModelSource for UpstreamLayoutSource<'_> {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn config_mut(&mut self) -> &mut ModelConfig {
        &mut self.config
    }

    fn architecture(&self) -> Architecture {
        self.inner.architecture()
    }

    fn load_tensor(&self, name: &str) -> ModelResult<Tensor> {
        match self.translate(name)? {
            Some(t) => Ok(t),
            None => self.inner.load_tensor(name),
        }
    }

    fn try_load_tensor(&self, name: &str) -> ModelResult<Option<Tensor>> {
        match self.translate(name)? {
            Some(t) => Ok(Some(t)),
            None => self.inner.try_load_tensor(name),
        }
    }

    fn has_tensor(&self, name: &str) -> ModelResult<bool> {
        if self.inner.has_tensor(name)? {
            return Ok(true);
        }
        Ok(self.translate(name)?.is_some())
    }

    fn streaming_config(&self) -> &StreamingConfig {
        self.inner.streaming_config()
    }

    fn expert_store(&self) -> Option<Arc<ExpertStore>> {
        self.inner.expert_store()
    }

    fn try_tensor_spec(&self, name: &str) -> Option<TensorSpec> {
        // A lazy spec would point at the stored (fused / tiled) bytes, so a
        // name this source rewrites must not hand one out.
        match self.translate(name) {
            Ok(None) => self.inner.try_tensor_spec(name),
            _ => None,
        }
    }

    fn try_per_expert_spec(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        proj: ExpertProj,
    ) -> Option<TensorSpec> {
        self.inner.try_per_expert_spec(layer_idx, expert_idx, proj)
    }

    fn gguf(&self) -> Option<Arc<GgufFile>> {
        self.inner.gguf()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::DType;

    #[test]
    fn untile_inverts_the_published_head_order() {
        // NK = 2 key heads, NV = 4 value heads (R = 2): stored slots hold HF
        // heads [0, 2, 1, 3] (slot p holds R * (p % NK) + p / NK).
        let g = GdnGeometry {
            num_k_heads: 2,
            num_v_heads: 4,
            head_k_dim: 1,
            head_v_dim: 1,
        };
        let stored_holds: Vec<usize> = (0..4).map(|p| 2 * (p % 2) + p / 2).collect();
        assert_eq!(stored_holds, vec![0, 2, 1, 3]);
        let src = g.untile();
        let restored: Vec<usize> = src.iter().map(|&s| stored_holds[s]).collect();
        assert_eq!(restored, vec![0, 1, 2, 3]);
    }

    #[test]
    fn untile_matches_the_real_checkpoint_order() {
        // Qwen4-35B-A3B: 16 key heads, 32 value heads. The stored order of
        // `ssm_beta` rows read off the real GGUF is b0 b2 .. b30 b1 b3 .. b31.
        let g = GdnGeometry {
            num_k_heads: 16,
            num_v_heads: 32,
            head_k_dim: 128,
            head_v_dim: 128,
        };
        let stored_holds: Vec<usize> = (0..16)
            .map(|i| 2 * i)
            .chain((0..16).map(|i| 2 * i + 1))
            .collect();
        let restored: Vec<usize> = g.untile().iter().map(|&s| stored_holds[s]).collect();
        assert_eq!(restored, (0..32).collect::<Vec<_>>());
    }

    #[test]
    fn permute_groups_keeps_bytes_outside_the_groups() {
        // Two 6-byte records: 2 fixed bytes then two 2-byte groups swapped.
        let data = [9, 9, 1, 1, 2, 2, 8, 8, 3, 3, 4, 4];
        let out = permute_groups(&data, 6, 2, 2, &[1, 0]);
        assert_eq!(out, vec![9, 9, 2, 2, 1, 1, 8, 8, 4, 4, 3, 3]);
    }

    #[test]
    fn slice_rows_takes_whole_quant_rows() {
        // Q8_0 rows of 32 elements are 34 bytes each.
        let rows: Vec<u8> = (0..3u8).flat_map(|r| std::iter::repeat_n(r, 34)).collect();
        let t = Tensor::new(rows, vec![32, 3], DType::Q8_0).unwrap();
        let s = slice_rows(&t, 1, 2, "x").unwrap();
        assert_eq!(s.shape(), &[32, 2]);
        assert!(s.data()[..34].iter().all(|&b| b == 1));
        assert!(s.data()[34..].iter().all(|&b| b == 2));
    }

    #[test]
    fn block_names_parse() {
        assert_eq!(split_block_name("blk.12.ssm_a"), Some((12, "ssm_a")));
        assert_eq!(
            split_block_name("blk.3.attn_qkv.weight"),
            Some((3, "attn_qkv.weight"))
        );
        assert_eq!(split_block_name("output.weight"), None);
    }
}
