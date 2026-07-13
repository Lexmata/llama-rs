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
        let expert_numel = ne0 * ne1;
        let bytes_per_expert = if self.dtype.is_quantized() {
            let bs = self.dtype.block_size();
            if !expert_numel.is_multiple_of(bs) {
                return Err(format!(
                    "expert numel {expert_numel} not block-aligned ({bs}) for {}",
                    self.name
                ));
            }
            (expert_numel / bs) * self.dtype.block_bytes()
        } else {
            self.dtype.size_for_elements(expert_numel)
        };
        Ok(TensorSpec {
            shard: self.shard,
            offset: self.offset + (expert_idx * bytes_per_expert) as u64,
            len: bytes_per_expert,
            dtype: self.dtype,
            shape: vec![ne0, ne1],
            name: format!("{}.expert.{}", self.name, expert_idx),
        })
    }

    /// Sub-spec addressing one expert inside a DeepSeek-style expert-major
    /// fused tensor `[n_experts, out, in]` (see `split_experts`'s doc
    /// comment in `model::deepseek` and the byte math it uses:
    /// `per_bytes = bytes.len() / n_experts`, contiguous per-expert chunks —
    /// mirrored here exactly, including its divisibility error, so the
    /// bit-identity oracle holds regardless of dtype/block alignment).
    pub fn expert_slice_major(
        &self,
        expert_idx: usize,
        n_experts: usize,
    ) -> Result<TensorSpec, String> {
        if self.shape.len() != 3 || self.shape[0] != n_experts {
            return Err(format!(
                "expected expert-major 3D tensor [n_experts={n_experts}, out, in] for {}, got {:?}",
                self.name, self.shape
            ));
        }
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
        let (out_dim, in_dim) = (self.shape[1], self.shape[2]);
        Ok(TensorSpec {
            shard: self.shard,
            offset: self.offset + (expert_idx * per_bytes) as u64,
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
        mismatched.shape = vec![3, 8, 4]; // shape[0] != n_experts
        assert!(mismatched.expert_slice_major(0, 4).is_err());

        let mut bad_len = spec.clone();
        bad_len.len += 1; // no longer divisible by n_experts
        assert!(bad_len.expert_slice_major(0, 4).is_err());
    }
}
