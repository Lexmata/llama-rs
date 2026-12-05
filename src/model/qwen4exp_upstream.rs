//! Read the published `qwen4exp` GGUF layout (Qwen4-35B-A3B and friends) as
//! the canonical layout the qwen4exp builder consumes.
//!
//! The published GGUFs for the first open Qwen4 checkpoint (e.g.
//! `ggml-org/Qwen4-35B-A3B-GGUF`) differ from the layout our own converter
//! emits (`tests/fixtures/qwen4exp/hf_reference/make_hf_gguf.py`) in two ways.
//! Both were read off the files by comparing the GGUF bytes against the HF
//! SafeTensors (`Qwen/Qwen4-35B-A3B`, layer 0), and both are pinned in-crate by
//! `published_layout_matches_the_hf_reference`, which rewrites the tiny HF
//! fixture into this layout and runs the HF-parity oracle on it:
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
//! *columns*: when a quant block straddles a head boundary (a 256-element
//! K-quant over 128-wide heads) the tensor is dequantized to F32 first. That
//! is exact but larger (~4x a 4-bit weight); the published Q4_K_M stores
//! `ssm_out` as Q8_0, whose 32-element blocks never straddle. The forward
//! cannot instead consume the tiled order by reordering key heads alone, since
//! tiled slots `p` and `p + NK` share a key head while the forward pairs each
//! key head with `R` consecutive value heads.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::gguf::GgufFile;
use crate::model::Architecture;
use crate::model::config::ModelConfig;
use crate::model::error::{ModelError, ModelResult};
use crate::model::loader::ModelSource;
use crate::model::streaming::{ExpertProj, ExpertStore, StreamingConfig, TensorSpec};
use crate::tensor::{DType, Tensor};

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
    let mut out = Vec::with_capacity(data.len());
    for rec in data.chunks_exact(stride) {
        let end = offset + src.len() * group_bytes;
        out.extend_from_slice(&rec[..offset]);
        for &s in src {
            out.extend_from_slice(&rec[offset + s * group_bytes..offset + (s + 1) * group_bytes]);
        }
        out.extend_from_slice(&rec[end..]);
    }
    out
}

/// A stored tensor's raw bytes, GGUF shape (`[ne0, ne1, ..]`) and dtype,
/// borrowed from the mapping when the source has one.
struct Stored<'b> {
    bytes: &'b [u8],
    shape: &'b [usize],
    dtype: DType,
}

impl Stored<'_> {
    /// Bytes of one row (the `ne0` axis).
    fn row_bytes(&self) -> usize {
        self.dtype.size_for_elements(self.shape[0])
    }

    /// A fused tensor must be 2-D with exactly `rows` rows (`ne1`); anything
    /// else would split into the wrong weights.
    fn expect_rows(&self, rows: usize, name: &str) -> ModelResult<()> {
        if self.shape.len() != 2 || self.shape[1] != rows {
            return Err(ModelError::TensorShapeMismatch {
                name: name.into(),
                expected: vec![self.shape.first().copied().unwrap_or(0), rows],
                got: self.shape.to_vec(),
            });
        }
        Ok(())
    }

    /// Rows `start..start + count` as their own tensor, with the value-head
    /// row groups (`head_rows` rows each, `first_row` rows into the slice) put
    /// in HF order; `src` empty means no reorder. One copy of the kept rows;
    /// row slicing never splits a quant block. The result is named `name`.
    fn rows(
        &self,
        start: usize,
        count: usize,
        first_row: usize,
        head_rows: usize,
        src: &[usize],
        name: &str,
    ) -> ModelResult<Tensor> {
        if self.shape.len() != 2
            || start + count > self.shape[1]
            || first_row + src.len() * head_rows > count
        {
            return Err(ModelError::TensorShapeMismatch {
                name: name.into(),
                expected: vec![self.shape.first().copied().unwrap_or(0), start + count],
                got: self.shape.to_vec(),
            });
        }
        let rb = self.row_bytes();
        let slice = &self.bytes[start * rb..(start + count) * rb];
        let mut out = slice.to_vec();
        let group = head_rows * rb;
        let base = first_row * rb;
        for (g, &s) in src.iter().enumerate() {
            let (dst, from) = (base + g * group, base + s * group);
            out[dst..dst + group].copy_from_slice(&slice[from..from + group]);
        }
        Ok(Tensor::new(out, vec![self.shape[0], count], self.dtype)?.with_name(name.to_string()))
    }
}

/// A canonical name the adapter may synthesize, by its `blk.{layer}.` suffix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Canonical {
    /// `hc_{tag}_down.weight` / `hc_{tag}_inject.weight` (`tag` = attn | ffn).
    Hc {
        attn: bool,
        down: bool,
    },
    Qkv,
    Gate,
    Beta,
    Alpha,
    /// `ssm_a` / `ssm_dt.bias`: one element per value head.
    PerHead,
    Conv,
    Out,
}

impl Canonical {
    /// Pure name match; no I/O.
    fn of(suffix: &str) -> Option<Self> {
        Some(match suffix {
            "hc_attn_down.weight" => Self::Hc {
                attn: true,
                down: true,
            },
            "hc_attn_inject.weight" => Self::Hc {
                attn: true,
                down: false,
            },
            "hc_ffn_down.weight" => Self::Hc {
                attn: false,
                down: true,
            },
            "hc_ffn_inject.weight" => Self::Hc {
                attn: false,
                down: false,
            },
            "attn_qkv.weight" => Self::Qkv,
            "attn_gate.weight" => Self::Gate,
            "ssm_beta.weight" => Self::Beta,
            "ssm_alpha.weight" => Self::Alpha,
            "ssm_a" | "ssm_dt.bias" => Self::PerHead,
            "ssm_conv1d.weight" => Self::Conv,
            "ssm_out.weight" => Self::Out,
            _ => return None,
        })
    }
}

/// Wraps a [`ModelSource`] so a published-layout qwen4exp GGUF reads as the
/// canonical layout. See the module docs.
pub(crate) struct UpstreamLayoutSource<'a> {
    inner: &'a dyn ModelSource,
    config: ModelConfig,
    /// Set once the F32 `ssm_out` fallback has been reported, so a model whose
    /// every GDN layer takes it warns once rather than per layer.
    warned_out_f32: AtomicBool,
}

impl<'a> UpstreamLayoutSource<'a> {
    /// Wrap `inner`, splitting with the geometry in `config` -- the same
    /// config the caller builds the layers from, so the split and the builder
    /// cannot disagree. Owned only because `config_mut` must hand out `&mut`.
    pub(crate) fn new(inner: &'a dyn ModelSource, config: &ModelConfig) -> Self {
        Self {
            inner,
            config: config.clone(),
            warned_out_f32: AtomicBool::new(false),
        }
    }

    /// Run `f` on `name`'s stored bytes. A GGUF source lends its mapping (the
    /// GGUF loader's `load_tensor` is a raw copy of exactly these bytes, so
    /// the view is identical and the fused tensors are not copied whole just
    /// to keep part of them); any other source loads the tensor.
    fn with_stored<R>(
        &self,
        name: &str,
        f: impl FnOnce(&Stored<'_>) -> ModelResult<R>,
    ) -> ModelResult<R> {
        if let Some(file) = self.inner.gguf()
            && let Some((resolved, info)) = file.data.get_tensor_resolved(name)
            && let Some(bytes) = file.tensor_data(resolved)
        {
            let shape: Vec<usize> = info.dims.iter().map(|&d| d as usize).collect();
            return f(&Stored {
                bytes,
                shape: &shape,
                dtype: DType::from(info.dtype),
            });
        }
        let t = self.inner.load_tensor(name)?;
        f(&Stored {
            bytes: t.data(),
            shape: t.shape(),
            dtype: t.dtype(),
        })
    }

    /// The name this source rewrites `name` from, or `None` if it is passed
    /// through. Header lookups only: no tensor data is read.
    fn rewrite_of(&self, name: &str) -> ModelResult<Option<(usize, Canonical)>> {
        let Some((layer, suffix)) = split_block_name(name) else {
            return Ok(None);
        };
        let Some(kind) = Canonical::of(suffix) else {
            return Ok(None);
        };
        let stored = self.inner.has_tensor(name)?;
        let marker = format!("blk.{layer}.attn_qkv_gate.weight");
        let rewritten = match kind {
            // Synthesized from a fused tensor: only when the canonical name is
            // not itself stored (our own layout) and the fused one is.
            Canonical::Hc { attn, .. } => {
                !stored && self.inner.has_tensor(&hc_fused_name(layer, attn))?
            }
            Canonical::Qkv | Canonical::Gate => !stored && self.inner.has_tensor(&marker)?,
            Canonical::Beta | Canonical::Alpha => {
                !stored
                    && self.inner.has_tensor(&marker)?
                    && self
                        .inner
                        .has_tensor(&format!("blk.{layer}.ssm_beta_alpha.weight"))?
            }
            // Stored under the same name, only reordered: the tensor must
            // exist, and the fused qkv/z marks the layer's heads as tiled.
            Canonical::PerHead | Canonical::Conv | Canonical::Out => {
                stored && self.inner.has_tensor(&marker)?
            }
        };
        Ok(rewritten.then_some((layer, kind)))
    }

    /// The tensor this source synthesizes for `name`, `Ok(None)` when `name`
    /// is passed through (the caller then delegates).
    fn translate(&self, name: &str) -> ModelResult<Option<Tensor>> {
        let Some((layer, kind)) = self.rewrite_of(name)? else {
            return Ok(None);
        };
        if let Canonical::Hc { attn, down } = kind {
            return self.split_hc(layer, attn, down, name).map(Some);
        }
        let g = GdnGeometry::from_config(&self.config)?;
        let src = g.untile();
        let fused_name = format!("blk.{layer}.attn_qkv_gate.weight");
        let t = match kind {
            Canonical::Qkv | Canonical::Gate => self.with_stored(&fused_name, |w| {
                w.expect_rows(g.qkv_dim() + g.d_inner(), &fused_name)?;
                if kind == Canonical::Qkv {
                    w.rows(0, g.qkv_dim(), 2 * g.key_dim(), g.head_v_dim, &src, name)
                } else {
                    w.rows(g.qkv_dim(), g.d_inner(), 0, g.head_v_dim, &src, name)
                }
            })?,
            Canonical::Beta | Canonical::Alpha => {
                let ba_name = format!("blk.{layer}.ssm_beta_alpha.weight");
                self.with_stored(&ba_name, |w| {
                    w.expect_rows(2 * g.num_v_heads, &ba_name)?;
                    let start = if kind == Canonical::Beta {
                        0
                    } else {
                        g.num_v_heads
                    };
                    w.rows(start, g.num_v_heads, 0, 1, &src, name)
                })?
            }
            Canonical::PerHead => {
                let t = self.inner.load_tensor(name)?;
                if t.dtype().is_quantized() {
                    return Err(ModelError::ConfigError(format!(
                        "{name} is block-quantized ({:?}); a per-head vector must be F32, F16 \
                         or BF16 to reorder its heads",
                        t.dtype()
                    )));
                }
                if t.numel() != g.num_v_heads {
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
            Canonical::Conv => self.with_stored(name, |t| {
                // `[kernel, qkv_dim]`: one row per channel; the v channels
                // follow the q and k channels.
                t.expect_rows(g.qkv_dim(), name)?;
                t.rows(0, g.qkv_dim(), 2 * g.key_dim(), g.head_v_dim, &src, name)
            })?,
            Canonical::Out => self.untile_out_columns(name, layer, &g, &src)?,
            Canonical::Hc { .. } => unreachable!("handled above"),
        };
        Ok(Some(t))
    }

    /// `hc_{attn,ffn}_{down,inject}.weight` from a fused `*_down_inject`.
    fn split_hc(&self, layer: usize, attn: bool, down: bool, name: &str) -> ModelResult<Tensor> {
        let fused_name = hc_fused_name(layer, attn);
        let qe = self
            .config
            .qwen4exp
            .as_ref()
            .ok_or_else(|| ModelError::MissingMetadata("qwen4exp config".into()))?;
        let (low_rank, hc) = (qe.hc_low_rank, qe.hc_count);
        self.with_stored(&fused_name, |fused| {
            fused.expect_rows(low_rank + hc, &fused_name)?;
            if down {
                fused.rows(0, low_rank, 0, 0, &[], name)
            } else {
                fused.rows(low_rank, hc, 0, 0, &[], name)
            }
        })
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
        self.with_stored(name, |t| {
            if t.shape.len() != 2 || t.shape[0] != g.d_inner() {
                return Err(ModelError::TensorShapeMismatch {
                    name: name.into(),
                    expected: vec![g.d_inner(), t.shape.get(1).copied().unwrap_or(0)],
                    got: t.shape.to_vec(),
                });
            }
            let block = t.dtype.block_size().max(1);
            if g.head_v_dim.is_multiple_of(block) {
                // Whole blocks per head: reorder the stored bytes in one copy.
                let group = t.dtype.size_for_elements(g.head_v_dim);
                let data = permute_groups(t.bytes, t.row_bytes(), 0, group, src);
                return Ok(
                    Tensor::new(data, t.shape.to_vec(), t.dtype)?.with_name(name.to_string())
                );
            }
            if !self.warned_out_f32.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    first_layer = layer,
                    dtype = ?t.dtype,
                    head_v_dim = g.head_v_dim,
                    "qwen4exp: ssm_out quant blocks straddle value heads; dequantizing every \
                     such ssm_out to F32 to restore the HF head order (exact, but ~4x the \
                     memory of a 4-bit weight)"
                );
            }
            let owned = Tensor::new(t.bytes.to_vec(), t.shape.to_vec(), t.dtype)?;
            let f = crate::model::deepseek::tensor_to_f32(owned)?;
            let group = f.dtype().size_for_elements(g.head_v_dim);
            let stride = f.dtype().size_for_elements(f.shape()[0]);
            let data = permute_groups(f.data(), stride, 0, group, src);
            Ok(Tensor::new(data, f.shape().to_vec(), f.dtype())?.with_name(name.to_string()))
        })
    }
}

fn hc_fused_name(layer: usize, attn: bool) -> String {
    let tag = if attn { "hc_attn" } else { "hc_ffn" };
    format!("blk.{layer}.{tag}_down_inject.weight")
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
        Ok(self.rewrite_of(name)?.is_some())
    }

    fn streaming_config(&self) -> &StreamingConfig {
        self.inner.streaming_config()
    }

    fn expert_store(&self) -> Option<Arc<ExpertStore>> {
        self.inner.expert_store()
    }

    fn try_tensor_spec(&self, name: &str) -> Option<TensorSpec> {
        // A lazy spec would point at the stored (fused / tiled) bytes, so a
        // name this source rewrites must not hand one out. A header lookup
        // that cannot answer is treated the same way: no lazy handle.
        match self.rewrite_of(name) {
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

/// Rewrite a canonical-layout qwen4exp GGUF (all-F32, like the tiny HF
/// fixture) into the published layout: fuse the three projection pairs and
/// tile every per-value-head tensor. Test-only: it is the inverse of
/// [`UpstreamLayoutSource`] and lets the HF-parity oracle run on the published
/// layout.
#[cfg(test)]
pub(crate) fn write_published_layout(src: &std::path::Path, dst: &std::path::Path) {
    use crate::gguf::{GgmlType, GgufWriter, TensorToWrite};
    use std::collections::HashMap;

    let file = GgufFile::open(src).expect("open canonical fixture");
    let u32_of = |k: &str| match file.data.metadata.get(k) {
        Some(crate::gguf::MetadataValue::Uint32(v)) => *v as usize,
        other => panic!("{k}: {other:?}"),
    };
    let (nk, nv) = (
        u32_of("qwen4exp.ssm.group_count"),
        u32_of("qwen4exp.ssm.time_step_rank"),
    );
    let (d_state, d_inner) = (
        u32_of("qwen4exp.ssm.state_size"),
        u32_of("qwen4exp.ssm.inner_size"),
    );
    let (hv, r) = (d_inner / nv, nv / nk);
    let key_dim = nk * d_state;
    // Stored slot p holds HF head R * (p % NK) + p / NK.
    let held: Vec<usize> = (0..nv).map(|p| r * (p % nk) + p / nk).collect();

    let mut f32_of: HashMap<String, (Vec<u64>, Vec<f32>)> = HashMap::new();
    for info in &file.data.tensors {
        assert_eq!(info.dtype, GgmlType::F32, "{} must be F32", info.name);
        let bytes = file.tensor_data(&info.name).expect("tensor bytes");
        let vals = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        f32_of.insert(info.name.clone(), (info.dims.clone(), vals));
    }
    // Rows (ne1) of width ne0, groups of `group` rows from `first`, tiled.
    let tile_rows = |v: &[f32], ne0: usize, first: usize, group: usize| -> Vec<f32> {
        let mut out = v.to_vec();
        for (p, &h) in held.iter().enumerate() {
            let (d, s) = ((first + p * group) * ne0, (first + h * group) * ne0);
            out[d..d + group * ne0].copy_from_slice(&v[s..s + group * ne0]);
        }
        out
    };

    let mut out: Vec<TensorToWrite> = Vec::new();
    let mut names: Vec<&String> = f32_of.keys().collect();
    names.sort();
    let put = |out: &mut Vec<TensorToWrite>, name: String, dims: Vec<u64>, v: &[f32]| {
        let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        out.push(TensorToWrite::new(name, dims, GgmlType::F32, bytes));
    };
    for name in names {
        let (dims, v) = &f32_of[name];
        let ne0 = dims[0] as usize;
        let Some((layer, suffix)) = split_block_name(name) else {
            put(&mut out, name.clone(), dims.clone(), v);
            continue;
        };
        let p = format!("blk.{layer}");
        match suffix {
            "hc_attn_down.weight" | "hc_ffn_down.weight" => {
                let tag = &suffix[..suffix.len() - "_down.weight".len()];
                let (idims, inj) = &f32_of[&format!("{p}.{tag}_inject.weight")];
                let fused: Vec<f32> = v.iter().chain(inj).copied().collect();
                let rows = dims[1] + idims[1];
                put(
                    &mut out,
                    format!("{p}.{tag}_down_inject.weight"),
                    vec![dims[0], rows],
                    &fused,
                );
            }
            "attn_qkv.weight" => {
                let (gdims, z) = &f32_of[&format!("{p}.attn_gate.weight")];
                let mut fused = tile_rows(v, ne0, 2 * key_dim, hv);
                fused.extend(tile_rows(z, ne0, 0, hv));
                put(
                    &mut out,
                    format!("{p}.attn_qkv_gate.weight"),
                    vec![dims[0], dims[1] + gdims[1]],
                    &fused,
                );
            }
            "ssm_beta.weight" => {
                let (_, a) = &f32_of[&format!("{p}.ssm_alpha.weight")];
                let mut fused = tile_rows(v, ne0, 0, 1);
                fused.extend(tile_rows(a, ne0, 0, 1));
                put(
                    &mut out,
                    format!("{p}.ssm_beta_alpha.weight"),
                    vec![dims[0], 2 * nv as u64],
                    &fused,
                );
            }
            "ssm_a" | "ssm_dt.bias" => {
                put(&mut out, name.clone(), dims.clone(), &tile_rows(v, 1, 0, 1));
            }
            "ssm_conv1d.weight" => {
                put(
                    &mut out,
                    name.clone(),
                    dims.clone(),
                    &tile_rows(v, ne0, 2 * key_dim, hv),
                );
            }
            "ssm_out.weight" => {
                // Columns: tile the head groups inside every row.
                let mut t = v.clone();
                for (row_out, row_in) in t.chunks_exact_mut(ne0).zip(v.chunks_exact(ne0)) {
                    for (pp, &h) in held.iter().enumerate() {
                        row_out[pp * hv..(pp + 1) * hv]
                            .copy_from_slice(&row_in[h * hv..(h + 1) * hv]);
                    }
                }
                put(&mut out, name.clone(), dims.clone(), &t);
            }
            "hc_attn_inject.weight"
            | "hc_ffn_inject.weight"
            | "attn_gate.weight"
            | "ssm_alpha.weight" => {}
            _ => put(&mut out, name.clone(), dims.clone(), v),
        }
    }

    let mut w = GgufWriter::create(dst).expect("create published fixture");
    for (k, v) in &file.data.metadata {
        w.add_metadata(k.clone(), v.clone());
    }
    for t in out {
        w.add_tensor(t);
    }
    w.write().expect("write published fixture");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::config::Qwen4ExpConfig;
    use std::collections::HashMap;

    struct MockSource {
        tensors: HashMap<String, Tensor>,
        config: ModelConfig,
    }

    impl ModelSource for MockSource {
        fn config(&self) -> &ModelConfig {
            &self.config
        }
        fn config_mut(&mut self) -> &mut ModelConfig {
            &mut self.config
        }
        fn architecture(&self) -> Architecture {
            Architecture::Qwen4Exp
        }
        fn load_tensor(&self, name: &str) -> ModelResult<Tensor> {
            self.tensors
                .get(name)
                .cloned()
                .ok_or_else(|| ModelError::MissingTensor(name.to_string()))
        }
        fn try_load_tensor(&self, name: &str) -> ModelResult<Option<Tensor>> {
            Ok(self.tensors.get(name).cloned())
        }
        fn has_tensor(&self, name: &str) -> ModelResult<bool> {
            Ok(self.tensors.contains_key(name))
        }
    }

    /// 2 key heads, 4 value heads (R = 2), `head_v_dim` 64 so a 256-wide
    /// K-quant row straddles heads while a 32-wide Q8_0 block does not.
    fn config() -> ModelConfig {
        ModelConfig {
            ssm_n_group: 2,
            ssm_dt_rank: 4,
            ssm_d_state: 64,
            ssm_d_inner: 256,
            qwen4exp: Some(Qwen4ExpConfig {
                hc_count: 4,
                hc_low_rank: 8,
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    /// `ssm_out` `[d_inner = 256, rows]` whose columns hold the head index of
    /// the published slot they came from: column block `p` holds `held[p]`.
    fn tiled_out(rows: usize) -> (Vec<f32>, Vec<f32>) {
        let held = [0usize, 2, 1, 3];
        let mut canonical = Vec::new();
        let mut stored = Vec::new();
        for row in 0..rows {
            for h in 0..4 {
                canonical.extend((0..64).map(|i| (row * 1000 + h * 100 + i) as f32 * 0.01));
            }
            for &h in &held {
                stored.extend((0..64).map(|i| (row * 1000 + h * 100 + i) as f32 * 0.01));
            }
        }
        (canonical, stored)
    }

    fn source(out: Tensor) -> MockSource {
        let mut tensors = HashMap::new();
        tensors.insert("blk.0.ssm_out.weight".to_string(), out);
        // Only the presence of the fused qkv/z marks the layer as published.
        let g = GdnGeometry::from_config(&config()).unwrap();
        let rows = g.qkv_dim() + g.d_inner();
        tensors.insert(
            "blk.0.attn_qkv_gate.weight".to_string(),
            Tensor::from_f32(&vec![0.0; 32 * rows], vec![32, rows]).unwrap(),
        );
        MockSource {
            tensors,
            config: config(),
        }
    }

    #[test]
    fn untile_inverts_the_real_checkpoint_order() {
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

    /// Q8_0 blocks (32) divide `head_v_dim` (64): the columns are reordered
    /// as whole blocks and the weight stays Q8_0.
    #[test]
    fn ssm_out_block_aligned_quant_stays_quantized() {
        use crate::tensor::quant::{dequantize_q8_0, quantize_q8_0};
        let (_, stored) = tiled_out(2);
        let blocks: Vec<_> = stored
            .as_chunks::<32>()
            .0
            .iter()
            .map(quantize_q8_0)
            .collect();
        let bytes = bytemuck::cast_slice(&blocks).to_vec();
        let src = source(Tensor::new(bytes, vec![256, 2], DType::Q8_0).unwrap());
        let up = UpstreamLayoutSource::new(&src, &src.config);
        let t = up.load_tensor("blk.0.ssm_out.weight").unwrap();
        assert_eq!(t.dtype(), DType::Q8_0);
        // Decode and compare against the stored blocks moved into HF order.
        let held = [0usize, 2, 1, 3];
        let got: &[crate::tensor::quant::BlockQ8_0] = bytemuck::cast_slice(t.data());
        let mut a = [0.0f32; 32];
        let mut b = [0.0f32; 32];
        for row in 0..2 {
            for h in 0..4 {
                let slot = held.iter().position(|&x| x == h).unwrap();
                for j in 0..2 {
                    dequantize_q8_0(&got[row * 8 + h * 2 + j], &mut a);
                    dequantize_q8_0(&blocks[row * 8 + slot * 2 + j], &mut b);
                    assert_eq!(a, b, "row {row} head {h} block {j}");
                }
            }
        }
    }

    /// A 256-element K-quant block straddles 64-wide heads: the weight is
    /// decoded to F32 (exactly the stored values) and then reordered.
    #[test]
    fn ssm_out_straddling_quant_falls_back_to_f32() {
        use crate::tensor::quant::{dequantize_q8_k, quantize_q8_k};
        let (_, stored) = tiled_out(1);
        let block = quantize_q8_k(&stored.as_chunks::<256>().0[0]);
        let mut decoded = [0.0f32; 256];
        dequantize_q8_k(&block, &mut decoded);
        let bytes = bytemuck::bytes_of(&block).to_vec();
        let src = source(Tensor::new(bytes, vec![256, 1], DType::Q8K).unwrap());
        let up = UpstreamLayoutSource::new(&src, &src.config);
        let t = up.load_tensor("blk.0.ssm_out.weight").unwrap();
        assert_eq!(t.dtype(), DType::F32);
        let held = [0usize, 2, 1, 3];
        let got = t.as_f32().unwrap();
        for h in 0..4 {
            let slot = held.iter().position(|&x| x == h).unwrap();
            assert_eq!(
                &got[h * 64..(h + 1) * 64],
                &decoded[slot * 64..(slot + 1) * 64]
            );
        }
    }

    /// Names outside a published layer, and layers in our own layout, pass
    /// through; `has_tensor` and `try_tensor_spec` answer from headers.
    #[test]
    fn own_layout_passes_through() {
        let mut tensors = HashMap::new();
        let w = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        tensors.insert("blk.0.hc_attn_down.weight".to_string(), w.clone());
        tensors.insert("blk.0.ssm_a".to_string(), w.clone());
        let src = MockSource {
            tensors,
            config: config(),
        };
        let up = UpstreamLayoutSource::new(&src, &src.config);
        assert_eq!(
            up.load_tensor("blk.0.hc_attn_down.weight").unwrap().data(),
            w.data()
        );
        assert_eq!(up.load_tensor("blk.0.ssm_a").unwrap().data(), w.data());
        assert!(!up.has_tensor("blk.0.attn_qkv.weight").unwrap());
        assert!(
            up.try_load_tensor("blk.1.ffn_up_exps.weight")
                .unwrap()
                .is_none()
        );
    }

    /// In a published layer, a tensor the file does not carry is absent (not
    /// an error), and a projection stored unfused passes through: every name
    /// is checked against its own source, not just the layer's qkv/z marker.
    #[test]
    fn published_layer_reports_absent_and_unfused_tensors_faithfully() {
        let mut src = source(Tensor::from_f32(&vec![0.0; 256], vec![256, 1]).unwrap());
        let beta = Tensor::from_f32(&vec![0.5; 32 * 4], vec![32, 4]).unwrap();
        src.tensors
            .insert("blk.0.ssm_beta.weight".to_string(), beta.clone());
        let up = UpstreamLayoutSource::new(&src, &src.config);
        // Not stored: absent through every entry point.
        assert!(!up.has_tensor("blk.0.ssm_a").unwrap());
        assert!(up.try_load_tensor("blk.0.ssm_a").unwrap().is_none());
        // Stored unfused (no `ssm_beta_alpha`): served as stored.
        assert!(up.has_tensor("blk.0.ssm_beta.weight").unwrap());
        assert_eq!(
            up.load_tensor("blk.0.ssm_beta.weight").unwrap().data(),
            beta.data()
        );
        // The reordered `ssm_out` is not handed out as a lazy spec.
        assert!(up.try_tensor_spec("blk.0.ssm_out.weight").is_none());
    }

    /// A fused tensor whose row count disagrees with the config is refused,
    /// not split into the wrong weights.
    #[test]
    fn fused_tensor_with_wrong_row_count_is_refused() {
        let mut tensors = HashMap::new();
        tensors.insert(
            "blk.0.attn_qkv_gate.weight".to_string(),
            Tensor::from_f32(&vec![0.0; 32 * 7], vec![32, 7]).unwrap(),
        );
        tensors.insert(
            "blk.0.hc_ffn_down_inject.weight".to_string(),
            Tensor::from_f32(&vec![0.0; 32 * 11], vec![32, 11]).unwrap(),
        );
        let src = MockSource {
            tensors,
            config: config(),
        };
        let up = UpstreamLayoutSource::new(&src, &src.config);
        assert!(up.load_tensor("blk.0.attn_qkv.weight").is_err());
        assert!(up.load_tensor("blk.0.hc_ffn_down.weight").is_err());
        // `has_tensor` reports the rewrite without reading (or validating) data.
        assert!(up.has_tensor("blk.0.attn_gate.weight").unwrap());
    }

    #[test]
    fn permute_groups_keeps_bytes_outside_the_groups() {
        // Two 6-byte records: 2 fixed bytes then two 2-byte groups swapped.
        let data = [9, 9, 1, 1, 2, 2, 8, 8, 3, 3, 4, 4];
        let out = permute_groups(&data, 6, 2, 2, &[1, 0]);
        assert_eq!(out, vec![9, 9, 2, 2, 1, 1, 8, 8, 4, 4, 3, 3]);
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
