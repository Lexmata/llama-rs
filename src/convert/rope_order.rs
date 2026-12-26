//! Q/K row order for RoPE when converting a HuggingFace checkpoint to GGUF.
//!
//! The SafeTensors path rotates HF weights with the pairing transformers
//! uses for the family (`HfConfig::to_model_config`: half-split for most,
//! interleaved for a few). The GGUF loader instead picks a pairing per
//! architecture (`gguf_rope_type`): interleaved (`Normal`) for the LLaMA
//! family, whose GGUF files store each head's rotated dims interleaved. When
//! the two disagree, the converter must permute the rotated slice of every
//! Q/K head -- the projection rows, their biases and the per-head QK-norm
//! gammas -- into the order the GGUF loader will rotate, or the converted
//! file decodes with RoPE applied to the wrong pairs from position 1 on.

use crate::gguf::GgufError;
use crate::model::{Architecture, ModelSource, RopeType};
use crate::safetensors::SafeTensorsLoader;

/// How the converter must reorder the rotated dims of each Q/K head, if at
/// all, for `loader`'s checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RopeReorder {
    /// HF and GGUF pair the same dims.
    None,
    /// HF half-split `(i, i + r/2)` -> GGUF interleaved `(2i, 2i + 1)`.
    HalfSplitToInterleaved,
    /// HF interleaved -> GGUF half-split.
    InterleavedToHalfSplit,
}

/// Geometry and direction of the reorder for one checkpoint.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RopeReorderPlan {
    pub reorder: RopeReorder,
    head_dim: usize,
    rope_dims: usize,
    num_heads: usize,
    num_kv_heads: usize,
}

impl RopeReorderPlan {
    /// Decide the reorder for `loader`'s checkpoint.
    ///
    /// The MLA families (DeepSeek, Kimi, GLM-5.2) and Qwen4Exp carry their
    /// own RoPE handling and their GGUF loaders do not read the generic
    /// pairing, so they are never reordered here.
    pub(crate) fn for_loader(loader: &SafeTensorsLoader) -> Self {
        let config = loader.config();
        let arch = loader.architecture();
        // `Unknown` has no GGUF pairing of its own to convert towards.
        let own_rope = arch.uses_mla()
            || config.mla.kv_lora_rank > 0
            || matches!(arch, Architecture::Qwen4Exp | Architecture::Unknown);
        let hf = config.rope_config.rope_type;
        let gguf = crate::model::gguf_rope_type(arch);
        let reorder = match (own_rope, hf, gguf) {
            (true, _, _) => RopeReorder::None,
            (_, RopeType::NeoX, RopeType::Normal) => RopeReorder::HalfSplitToInterleaved,
            (_, RopeType::Normal, RopeType::NeoX) => RopeReorder::InterleavedToHalfSplit,
            _ => RopeReorder::None,
        };
        let head_dim = config.head_dim;
        let rope_dims = match config.rope_config.n_dims {
            0 => head_dim,
            n => n.min(head_dim),
        };
        Self {
            reorder,
            head_dim,
            rope_dims,
            num_heads: config.num_heads,
            num_kv_heads: config.num_kv_heads,
        }
    }

    /// Reorder `data` (the tensor `name` as the converter will write it:
    /// row-major `[out, in]` for a projection, one value per output for a
    /// bias, one head's gammas for a QK norm) in place.
    ///
    /// A fused QKV projection cannot be reordered without knowing its split,
    /// so it is refused rather than written in the wrong order.
    pub(crate) fn apply(
        &self,
        name: &str,
        shape: &[usize],
        data: &mut [f32],
    ) -> Result<(), GgufError> {
        if self.reorder == RopeReorder::None {
            return Ok(());
        }
        if name.ends_with(".attn_qkv.weight") || name.ends_with(".attn_qkv.bias") {
            return Err(GgufError::InvalidData(format!(
                "{name}: a fused QKV projection cannot be reordered for this \
                 architecture's GGUF RoPE pairing; converting it would rotate the \
                 wrong dims"
            )));
        }
        let rotated = [
            ".attn_q.weight",
            ".attn_k.weight",
            ".attn_q.bias",
            ".attn_k.bias",
            ".attn_q_norm.weight",
            ".attn_k_norm.weight",
        ];
        if !rotated.iter().any(|s| name.ends_with(s)) {
            return Ok(());
        }
        let (rows, row_len) = match shape {
            // Internal 2-D shape is [in, out]; the bytes are row-major
            // [out, in], so a row is one output feature.
            [inn, out] => (*out, *inn),
            [n] => (*n, 1),
            other => {
                return Err(GgufError::InvalidData(format!(
                    "{name}: unexpected shape {other:?} for a RoPE-rotated tensor"
                )));
            }
        };
        // A projection or bias must be exactly its heads (a packed q + gate
        // `attn_q` would otherwise have its gate rows permuted too); a QK-norm
        // gamma is one head.
        let expected_rows = if name.ends_with("_norm.weight") {
            // One head's gammas, or (OLMo2 / MiniMax-M2) every head's.
            let all_heads = if name.contains(".attn_q_norm.") {
                self.num_heads * self.head_dim
            } else {
                self.num_kv_heads * self.head_dim
            };
            if rows == all_heads {
                all_heads
            } else {
                self.head_dim
            }
        } else if name.contains(".attn_q.") {
            self.num_heads * self.head_dim
        } else {
            self.num_kv_heads * self.head_dim
        };
        if rows != expected_rows {
            return Err(GgufError::InvalidData(format!(
                "{name}: {rows} rows, expected {expected_rows} ({} heads of {}); refusing \
                 to reorder a layout it does not understand",
                if name.contains(".attn_q.") {
                    self.num_heads
                } else {
                    self.num_kv_heads
                },
                self.head_dim
            )));
        }
        if self.head_dim == 0
            || !rows.is_multiple_of(self.head_dim)
            || !self.rope_dims.is_multiple_of(2)
            || rows.checked_mul(row_len) != Some(data.len())
        {
            return Err(GgufError::InvalidData(format!(
                "{name}: {rows} rows of {row_len} do not split into heads of {} \
                 (rotated {})",
                self.head_dim, self.rope_dims
            )));
        }
        let order = self.source_order();
        let mut head = vec![0.0f32; self.rope_dims * row_len];
        for h in 0..rows / self.head_dim {
            let base = h * self.head_dim * row_len;
            head.copy_from_slice(&data[base..base + self.rope_dims * row_len]);
            for (dst, &src) in order.iter().enumerate() {
                data[base + dst * row_len..base + (dst + 1) * row_len]
                    .copy_from_slice(&head[src * row_len..(src + 1) * row_len]);
            }
        }
        Ok(())
    }

    /// `order[dst]` = the source row (within one head's rotated slice) that
    /// lands at `dst`.
    fn source_order(&self) -> Vec<usize> {
        let half = self.rope_dims / 2;
        (0..self.rope_dims)
            .map(|dst| match self.reorder {
                RopeReorder::HalfSplitToInterleaved => {
                    if dst.is_multiple_of(2) {
                        dst / 2
                    } else {
                        half + dst / 2
                    }
                }
                RopeReorder::InterleavedToHalfSplit => {
                    if dst < half {
                        2 * dst
                    } else {
                        2 * (dst - half) + 1
                    }
                }
                RopeReorder::None => dst,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two query heads and two KV heads of `head_dim`.
    fn plan(reorder: RopeReorder, head_dim: usize, rope_dims: usize) -> RopeReorderPlan {
        RopeReorderPlan {
            reorder,
            head_dim,
            rope_dims,
            num_heads: 2,
            num_kv_heads: 2,
        }
    }

    /// With 8 rotated dims the two directions are different permutations
    /// (at 4 both are `[0, 2, 1, 3]`), so a swapped direction fails here.
    #[test]
    fn eight_rotated_dims_pin_each_direction() {
        let src: Vec<f32> = (0..16).map(|v| v as f32).collect();
        let mut to_inter = src.clone();
        plan(RopeReorder::HalfSplitToInterleaved, 8, 8)
            .apply("blk.0.attn_k.bias", &[16], &mut to_inter)
            .unwrap();
        assert_eq!(
            &to_inter[..8],
            &[0., 4., 1., 5., 2., 6., 3., 7.],
            "half-split pair (i, i + 4) must land on (2i, 2i + 1)"
        );
        let mut to_half = src.clone();
        plan(RopeReorder::InterleavedToHalfSplit, 8, 8)
            .apply("blk.0.attn_k.bias", &[16], &mut to_half)
            .unwrap();
        assert_eq!(
            &to_half[..8],
            &[0., 2., 4., 6., 1., 3., 5., 7.],
            "interleaved pair (2i, 2i + 1) must land on (i, i + 4)"
        );
    }

    /// A packed q + gate `attn_q` (twice the query rows) is refused rather
    /// than having its gate rows permuted.
    #[test]
    fn refuses_unexpected_row_counts() {
        let p = plan(RopeReorder::HalfSplitToInterleaved, 4, 4);
        let mut data = vec![0.0f32; 16];
        assert!(p.apply("blk.0.attn_q.bias", &[16], &mut data).is_err());
    }

    /// Half-split pair `(i, i + r/2)` must land on interleaved `(2i, 2i+1)`;
    /// pass-through dims past `rope_dims` stay put; every head is reordered.
    #[test]
    fn half_split_rows_become_interleaved_per_head() {
        let p = plan(RopeReorder::HalfSplitToInterleaved, 6, 4);
        // Two heads of 6 rows, one column: values are the source row index.
        let mut data: Vec<f32> = (0..12).map(|v| v as f32).collect();
        p.apply("blk.0.attn_q.bias", &[12], &mut data).unwrap();
        assert_eq!(data, vec![0., 2., 1., 3., 4., 5., 6., 8., 7., 9., 10., 11.]);
    }

    /// The two directions are inverses, and a multi-column row moves whole.
    #[test]
    fn reorders_round_trip_and_move_whole_rows() {
        let fwd = plan(RopeReorder::HalfSplitToInterleaved, 4, 4);
        let back = plan(RopeReorder::InterleavedToHalfSplit, 4, 4);
        let original: Vec<f32> = (0..8 * 3).map(|v| v as f32).collect();
        let mut data = original.clone();
        // Internal shape [in = 3, out = 8]: 8 rows of 3.
        fwd.apply("blk.1.attn_k.weight", &[3, 8], &mut data)
            .unwrap();
        assert_eq!(&data[3..6], &original[6..9], "row 1 <- source row 2");
        back.apply("blk.1.attn_k.weight", &[3, 8], &mut data)
            .unwrap();
        assert_eq!(data, original);
    }

    #[test]
    fn leaves_other_tensors_and_refuses_fused_qkv() {
        let p = plan(RopeReorder::HalfSplitToInterleaved, 4, 4);
        let mut data = vec![1.0, 2.0, 3.0, 4.0];
        p.apply("blk.0.attn_v.weight", &[1, 4], &mut data).unwrap();
        assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0]);
        assert!(
            p.apply("blk.0.attn_qkv.weight", &[1, 4], &mut data)
                .is_err()
        );
    }
}
