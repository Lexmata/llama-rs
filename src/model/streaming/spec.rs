//! Lazy tensor handles for weight streaming (spec §1).

use crate::tensor::DType;

/// Location of one tensor's bytes inside a (possibly multi-shard) weight
/// file. Resolved against the retained mmap by `WeightSource`.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorSpec {
    /// Shard index into `GgufFile::mmaps`.
    pub shard: usize,
    /// Byte offset relative to the shard's tensor-data section
    /// (same convention as `TensorInfo::offset`).
    pub offset: u64,
    /// Total byte length of the tensor.
    pub len: usize,
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// GGUF tensor name (kept for GPU weight-store dispatch and errors).
    pub name: String,
}

/// Which of an expert's three projections a per-expert spec addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertProj {
    Gate,
    Up,
    Down,
}

/// Lazy handles for one routed expert's three projections.
#[derive(Debug, Clone)]
pub struct ExpertSpec {
    pub gate: TensorSpec,
    pub up: TensorSpec,
    pub down: TensorSpec,
    pub use_gelu: bool,
}

impl TensorSpec {
    /// Sub-spec addressing one expert inside a fused 3D `[ne0, ne1, n_expert]`
    /// tensor. Byte math must stay identical to `extract_expert_tensor`
    /// (loader.rs) — the bit-identity oracle depends on it.
    pub fn expert_slice(&self, expert_idx: usize) -> Result<TensorSpec, String> {
        if self.shape.len() != 3 {
            return Err(format!(
                "expected 3D fused expert tensor for {}, got {:?}",
                self.name, self.shape
            ));
        }
        let (ne0, ne1, n_expert) = (self.shape[0], self.shape[1], self.shape[2]);
        if expert_idx >= n_expert {
            return Err(format!(
                "expert index {expert_idx} out of bounds ({n_expert}) for {}",
                self.name
            ));
        }
        let expert_numel = ne0
            .checked_mul(ne1)
            .ok_or_else(|| format!("tensor dimension overflow for {}", self.name))?;
        let bytes_per_expert = if self.dtype.is_quantized() {
            let bs = self.dtype.block_size();
            if !expert_numel.is_multiple_of(bs) {
                return Err(format!(
                    "expert numel {expert_numel} not block-aligned ({bs}) for {}",
                    self.name
                ));
            }
            (expert_numel / bs)
                .checked_mul(self.dtype.block_bytes())
                .ok_or_else(|| format!("tensor dimension overflow for {}", self.name))?
        } else {
            // size_for_elements does div_ceil/mul internally; guard the
            // block count multiply the same way it would to avoid a silent
            // wrap on crafted (near-usize::MAX) element counts.
            let bs = self.dtype.block_size();
            let n_blocks = expert_numel.div_ceil(bs);
            n_blocks
                .checked_mul(self.dtype.block_bytes())
                .ok_or_else(|| format!("tensor dimension overflow for {}", self.name))?
        };
        let byte_offset = expert_idx
            .checked_mul(bytes_per_expert)
            .and_then(|v| u64::try_from(v).ok())
            .ok_or_else(|| format!("tensor dimension overflow for {}", self.name))?;
        let offset = self
            .offset
            .checked_add(byte_offset)
            .ok_or_else(|| format!("tensor dimension overflow for {}", self.name))?;
        Ok(TensorSpec {
            shard: self.shard,
            offset,
            len: bytes_per_expert,
            dtype: self.dtype,
            shape: vec![ne0, ne1],
            name: format!("{}.expert.{}", self.name, expert_idx),
        })
    }

    /// Sub-spec addressing one expert inside a DeepSeek-style fused expert
    /// tensor. The byte math mirrors `split_experts` in `model::deepseek`
    /// exactly (`per_bytes = bytes.len() / n_experts`, contiguous per-expert
    /// chunks — including its divisibility error), so the bit-identity
    /// oracle holds regardless of dtype/block alignment.
    ///
    /// Accepts either shape-metadata convention for the fused tensor —
    /// experts are the slowest-varying dimension in both, so the byte
    /// layout is identical and only the stamped per-expert `[in, out]`
    /// shape differs:
    /// - expert-major `[n_experts, out, in]` (our synthetic fixtures), or
    /// - GGUF ne-order `[in, out, n_experts]` (real converted GGUFs, which
    ///   store dims fastest-first; inspected on DeepSeek V2-Lite where
    ///   `ffn_gate_exps.weight` reads `[2048, 1408, 64]`).
    pub fn expert_slice_major(
        &self,
        expert_idx: usize,
        n_experts: usize,
    ) -> Result<TensorSpec, String> {
        if self.shape.len() != 3 {
            return Err(format!(
                "expected fused 3D expert tensor for {}, got {:?}",
                self.name, self.shape
            ));
        }
        // Disambiguation note: if shape[0] == shape[2] == n_experts the two
        // conventions stamp the same [in, out], so picking either is safe.
        let (out_dim, in_dim) = if self.shape[0] == n_experts {
            // Expert-major [n_experts, out, in].
            (self.shape[1], self.shape[2])
        } else if self.shape[2] == n_experts {
            // GGUF ne-order [in, out, n_experts].
            (self.shape[1], self.shape[0])
        } else {
            return Err(format!(
                "expected fused expert tensor with n_experts={n_experts} as first or last dim for {}, got {:?}",
                self.name, self.shape
            ));
        };
        if expert_idx >= n_experts {
            return Err(format!(
                "expert index {expert_idx} out of bounds ({n_experts}) for {}",
                self.name
            ));
        }
        if n_experts == 0 || !self.len.is_multiple_of(n_experts) {
            return Err(format!(
                "batched expert tensor length {} not divisible by {n_experts} experts for {}",
                self.len, self.name
            ));
        }
        let per_bytes = self.len / n_experts;
        // Pin the stamped [in_dim, out_dim] shape to the actual per-expert
        // byte length so a crafted GGUF can't decorrelate shape metadata
        // from the real data layout.
        let numel = in_dim
            .checked_mul(out_dim)
            .ok_or_else(|| format!("tensor dimension overflow for {}", self.name))?;
        if self.dtype.is_quantized() {
            let bs = self.dtype.block_size();
            if !numel.is_multiple_of(bs) {
                return Err(format!(
                    "per-expert numel {numel} not block-aligned ({bs}) for {}",
                    self.name
                ));
            }
            let expected = (numel / bs)
                .checked_mul(self.dtype.block_bytes())
                .ok_or_else(|| format!("tensor dimension overflow for {}", self.name))?;
            if expected != per_bytes {
                return Err(format!(
                    "declared shape [{in_dim}, {out_dim}] implies {expected} bytes per expert but tensor data implies {per_bytes} for {}",
                    self.name
                ));
            }
        } else {
            let expected = self.dtype.size_for_elements(numel);
            if expected != per_bytes {
                return Err(format!(
                    "declared shape [{in_dim}, {out_dim}] implies {expected} bytes per expert but tensor data implies {per_bytes} for {}",
                    self.name
                ));
            }
        }
        let byte_offset = expert_idx
            .checked_mul(per_bytes)
            .and_then(|v| u64::try_from(v).ok())
            .ok_or_else(|| format!("tensor dimension overflow for {}", self.name))?;
        let offset = self
            .offset
            .checked_add(byte_offset)
            .ok_or_else(|| format!("tensor dimension overflow for {}", self.name))?;
        Ok(TensorSpec {
            shard: self.shard,
            offset,
            len: per_bytes,
            dtype: self.dtype,
            shape: vec![in_dim, out_dim],
            name: format!("{}.expert.{}", self.name, expert_idx),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fused_spec(ne0: usize, ne1: usize, n_expert: usize, dtype: DType) -> TensorSpec {
        let numel = ne0 * ne1 * n_expert;
        TensorSpec {
            shard: 0,
            offset: 1024, // non-zero to catch offset math bugs
            len: dtype.size_for_elements(numel),
            dtype,
            shape: vec![ne0, ne1, n_expert],
            name: "blk.0.ffn_gate_exps.weight".into(),
        }
    }

    #[test]
    fn expert_slice_f32_offsets() {
        let spec = fused_spec(8, 4, 3, DType::F32);
        let e1 = spec.expert_slice(1).unwrap();
        let per_expert = DType::F32.size_for_elements(8 * 4);
        assert_eq!(e1.offset, 1024 + per_expert as u64);
        assert_eq!(e1.len, per_expert);
        assert_eq!(e1.shape, vec![8, 4]);
        assert_eq!(e1.name, "blk.0.ffn_gate_exps.weight.expert.1");
    }

    #[test]
    fn expert_slice_quantized_offsets() {
        // Q8_0: block_size 32, block_bytes 34.
        let spec = fused_spec(64, 2, 4, DType::Q8_0);
        let e3 = spec.expert_slice(3).unwrap();
        let blocks = (64 * 2) / DType::Q8_0.block_size();
        let per_expert = blocks * DType::Q8_0.block_bytes();
        assert_eq!(e3.offset, 1024 + (3 * per_expert) as u64);
        assert_eq!(e3.len, per_expert);
    }

    #[test]
    fn expert_slice_rejects_bad_input() {
        let spec = fused_spec(8, 4, 3, DType::F32);
        assert!(spec.expert_slice(3).is_err()); // index out of bounds
        let mut bad = spec.clone();
        bad.shape = vec![8, 12]; // not 3D
        assert!(bad.expert_slice(0).is_err());
    }

    /// DeepSeek-style expert-major fused spec: shape `[n_experts, out, in]`.
    fn expert_major_spec(n_experts: usize, out: usize, in_: usize, dtype: DType) -> TensorSpec {
        let numel = n_experts * out * in_;
        TensorSpec {
            shard: 0,
            offset: 2048, // non-zero to catch offset math bugs
            len: dtype.size_for_elements(numel),
            dtype,
            shape: vec![n_experts, out, in_],
            name: "blk.0.ffn_gate_exps.weight".into(),
        }
    }

    #[test]
    fn expert_slice_major_equal_chunk_offsets() {
        let spec = expert_major_spec(4, 8, 4, DType::F32);
        let per_bytes = spec.len / 4;
        let e2 = spec.expert_slice_major(2, 4).unwrap();
        assert_eq!(e2.offset, 2048 + (2 * per_bytes) as u64);
        assert_eq!(e2.len, per_bytes);
        assert_eq!(e2.shape, vec![4, 8]); // [in, out]
        assert_eq!(e2.name, "blk.0.ffn_gate_exps.weight.expert.2");
    }

    #[test]
    fn expert_slice_major_rejects_bad_input() {
        let spec = expert_major_spec(4, 8, 4, DType::F32);
        assert!(spec.expert_slice_major(4, 4).is_err()); // index out of bounds

        let mut bad_shape = spec.clone();
        bad_shape.shape = vec![8, 4]; // not 3D
        assert!(bad_shape.expert_slice_major(0, 4).is_err());

        let mut mismatched = spec.clone();
        mismatched.shape = vec![3, 8, 5]; // n_experts in neither first nor last dim
        assert!(mismatched.expert_slice_major(0, 4).is_err());

        let mut bad_len = spec.clone();
        bad_len.len += 1; // no longer divisible by n_experts
        assert!(bad_len.expert_slice_major(0, 4).is_err());
    }

    /// Real converted GGUFs store fused expert dims in ne-order (fastest
    /// dim first): `[in, out, n_experts]`. Byte math must match the
    /// expert-major case exactly; only the shape source differs.
    #[test]
    fn expert_slice_major_gguf_ne_order() {
        let n_experts = 4;
        let (in_, out) = (16, 8);
        let numel = n_experts * out * in_;
        let spec = TensorSpec {
            shard: 0,
            offset: 2048,
            len: DType::F32.size_for_elements(numel),
            dtype: DType::F32,
            shape: vec![in_, out, n_experts], // ne-order, experts last
            name: "blk.0.ffn_gate_exps.weight".into(),
        };
        let per_bytes = spec.len / n_experts;
        let e2 = spec.expert_slice_major(2, n_experts).unwrap();
        assert_eq!(e2.offset, 2048 + (2 * per_bytes) as u64);
        assert_eq!(e2.len, per_bytes);
        assert_eq!(e2.shape, vec![in_, out]); // [in, out], same as expert-major
        assert_eq!(e2.name, "blk.0.ffn_gate_exps.weight.expert.2");
    }

    /// A crafted GGUF can stamp arbitrary dims; near-usize::MAX dims must be
    /// rejected with an `Err`, never panic (checked_mul on the ne0*ne1
    /// product and downstream byte math).
    #[test]
    fn expert_slice_overflow_dims_no_panic() {
        let spec = TensorSpec {
            shard: 0,
            offset: 0,
            len: usize::MAX,
            dtype: DType::F32,
            shape: vec![usize::MAX / 2, 4, 3],
            name: "blk.0.ffn_gate_exps.weight".into(),
        };
        let result = std::panic::catch_unwind(|| spec.expert_slice(0));
        assert!(
            result.is_ok(),
            "expert_slice must not panic on overflow-prone dims"
        );
        assert!(
            result.unwrap().is_err(),
            "expert_slice must return Err on overflow"
        );
    }

    /// If the declared per-expert shape doesn't match the byte length the
    /// fused tensor actually carries (a crafted/corrupt GGUF stamping
    /// mismatched shape vs. data), `expert_slice_major` must reject it by
    /// name rather than silently slicing the wrong number of bytes.
    #[test]
    fn expert_slice_major_rejects_shape_length_mismatch() {
        // len implies 4 bytes/element * 4 * 8 = 128 bytes per expert (n_experts=4),
        // but shape claims in=4, out=100 -> mismatched expected byte count.
        let spec = TensorSpec {
            shard: 0,
            offset: 0,
            len: 4 * 8 * 4 * 4, // n_experts * out * in_ * 4 bytes (F32) = 512
            dtype: DType::F32,
            shape: vec![4, 100, 4], // n_experts=4 first, out=100, in=4 (bogus out)
            name: "blk.0.ffn_gate_exps.weight".into(),
        };
        let err = spec.expert_slice_major(0, 4).unwrap_err();
        assert!(
            err.contains("blk.0.ffn_gate_exps.weight"),
            "error must name the tensor: {err}"
        );
    }

    /// Ambiguous square case: shape `[N, X, N]` with `n_experts == N` — both
    /// the expert-major and ne-order branch-selection rules agree because
    /// `shape[0] == shape[2] == n_experts`. Byte math must still be the
    /// deterministic equal-chunk division, and the stamped shape must pass
    /// the shape<->length cross-check (locks the branch-agreement claim).
    #[test]
    fn expert_slice_major_ambiguous_square_case() {
        let n_experts = 4;
        let spec = expert_major_spec(n_experts, 8, n_experts, DType::F32); // shape [4, 8, 4]
        assert_eq!(spec.shape, vec![4, 8, 4]);
        let per_bytes = spec.len / n_experts;
        let e1 = spec.expert_slice_major(1, n_experts).unwrap();
        assert_eq!(e1.offset, spec.offset + per_bytes as u64);
        assert_eq!(e1.len, per_bytes);
        assert_eq!(e1.shape, vec![n_experts, 8]); // [in, out] under either convention
        assert_eq!(e1.name, "blk.0.ffn_gate_exps.weight.expert.1");
    }
}
