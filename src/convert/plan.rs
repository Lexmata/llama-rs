//! Deciding, before a single byte of weight data is fetched, what the output
//! will look like.
//!
//! The converter cannot discover the output shape as it goes. A split GGUF
//! bakes `split.tensors.count` and the `-of-NNNNN` suffix into its FIRST
//! shard, and the reader validates both, so the total tensor count and the
//! shard partition must be known before shard 1 is written. The source's
//! `model.safetensors.index.json` maps tensor names to input shards but
//! carries no shapes, so the only place the sizes exist is each shard's own
//! SafeTensors header -- which is why [`HfClient::download_range`] exists.
//!
//! The pure planning logic here is deliberately separated from the fetching:
//! given a list of source tensors it is a total function with no I/O, which
//! is what makes the partition testable without a network or a 756 GB
//! checkout.

use crate::gguf::{GgmlType, GgufError};

/// One tensor as the source checkpoint describes it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SourceTensor {
    /// HuggingFace tensor name.
    pub name: String,
    /// SafeTensors dtype string, e.g. `F8_E4M3`, `BF16`.
    pub dtype: String,
    /// Shape as stored, i.e. PyTorch `[out, in]` for a 2-D weight.
    pub shape: Vec<usize>,
    /// Input shard this tensor lives in.
    pub shard: String,
}

impl SourceTensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// One tensor as it will be written.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PlannedTensor {
    pub source: SourceTensor,
    /// Quantization actually chosen, after the overrides and fallbacks.
    pub target: GgmlType,
    /// Bytes this tensor will occupy in the output.
    pub bytes: u64,
    /// Zero-based output shard.
    pub out_shard: usize,
}

/// The whole conversion, decided up front.
#[derive(Debug, Clone)]
pub(crate) struct ConversionPlan {
    pub tensors: Vec<PlannedTensor>,
    /// Number of output shards; the `-of-NNNNN` in every filename.
    pub shard_count: usize,
}

impl ConversionPlan {
    /// Tensors belonging to output shard `i`, in write order.
    pub fn shard(&self, i: usize) -> impl Iterator<Item = &PlannedTensor> {
        self.tensors.iter().filter(move |t| t.out_shard == i)
    }

    /// For each output shard, the input shard its tensors came from.
    ///
    /// Only meaningful for a plan built by [`plan_by_input_shard`], where the
    /// two are one-to-one. It exists because that function CLOSES GAPS: an
    /// input shard contributing no mappable tensors is skipped, after which
    /// output shard numbers no longer match physical shard positions. A
    /// driver that iterates the shard list with `enumerate()` and uses that
    /// index as the output shard number will, after the first gap, write
    /// empty shards and silently drop a whole shard's tensors.
    ///
    /// Returning the mapping rather than expecting callers to recompute it is
    /// deliberate: recomputing means duplicating the gap logic, and the two
    /// copies then have to stay in agreement forever.
    pub fn input_shard_for_output(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::with_capacity(self.shard_count);
        for i in 0..self.shard_count {
            if let Some(t) = self.tensors.iter().find(|t| t.out_shard == i) {
                out.push(t.source.shard.clone());
            }
        }
        out
    }
}

/// Choose the quantization for one tensor.
///
/// The spec's rule is "default Q4_K, with the MTP head and router weights
/// forced to Q8_0". Three further cases are forced by the format rather than
/// by preference:
///
/// * **1-D norms/biases, scalars, and rank > 3 stay F32.** 1-D tensors are a
///   rounding error of the file's size and are consumed as raw f32 slices; the
///   block quantizers have no rank-4 layout.
/// * **The contiguous axis (`ne0`) must be a whole number of blocks.** GGML
///   writes quantized blocks along `ne0`, so a tensor whose weight rows are not
///   block-aligned (a `[640, 2560]` down projection under Q4_K's 256) steps down
///   to Q8_0 or F32 rather than producing a file no reader loads. Rank-3 routed
///   expert stacks are quantized like any other weight when `ne0` aligns.
/// * **A tensor whose element count is not a multiple of the target's block
///   size falls back** to Q8_0, then F32. K-quants need 256-element blocks
///   and the encoder refuses a partial one; aborting a multi-hour conversion
///   over a single odd-shaped tensor is the wrong trade.
/// * **Routers and the MTP head are forced to Q8_0** (except in a BF16/F16
///   matching-precision run, where the source dtype wins) because they are tiny
///   and disproportionately sensitive -- the streaming spec records that an
///   int4 MTP head measured ~0% draft acceptance, which makes speculative
///   decoding worse than useless.
pub(crate) fn resolve_target_type(name: &str, shape: &[usize], default: GgmlType) -> GgmlType {
    // 1-D tensors are norms and biases: a rounding error of the file's size,
    // consumed as raw f32 slices, so they always stay F32.
    if shape.len() == 1 {
        return GgmlType::F32;
    }
    // A scalar (rank 0) has no contiguous axis to align a block to.
    if shape.is_empty() {
        return GgmlType::F32;
    }
    // Block quantizers write blocks along the contiguous axis (ne0), whose
    // length a block must not straddle. Rank above 3 is not a weight layout
    // they handle at all. A 3-D routed-expert stack IS quantizable -- the
    // released MoE GGUFs are -- but only when ne0 is a whole number of
    // blocks, so the fit test below additionally requires `ne0 % bs == 0`
    // for rank 3. (The former blanket "higher rank stays F32" left the
    // experts -- the bulk of a MoE checkpoint -- unquantized, so no
    // CPU-runnable export of such a model could be produced.) An unquantized
    // run (F32, F16, BF16) may carry any rank up to 3, so a bf16 export
    // covers its experts instead of doubling them to F32.
    if shape.len() > 3 {
        return GgmlType::F32;
    }

    let numel: usize = shape.iter().product();
    let forced_high_precision = name.contains("nextn")
        || name.contains("mtp")
        || name.contains(".gate.")          // MoE router
        || name.ends_with(".gate.weight")
        || name.contains("e_score_correction");

    // A bf16/f16 run is a matching-precision export: every 2-D weight should
    // carry the source dtype, so the Q8_0 router/MTP override is suppressed.
    let wanted = if forced_high_precision && !matches!(default, GgmlType::BF16 | GgmlType::F16) {
        GgmlType::Q8_0
    } else {
        default
    };

    for candidate in [wanted, GgmlType::Q8_0, GgmlType::F32] {
        let bs = candidate.block_size();
        // `numel` alone is not the constraint: a [640, 2560] down projection
        // has an element count divisible by Q4_K's 256 while its rows
        // (ne0 = 640) are not, and the resulting file is unloadable. Require
        // the row alignment at every rank.
        if numel.is_multiple_of(bs) && shape[0].is_multiple_of(bs) {
            return candidate;
        }
    }
    GgmlType::F32
}

/// Bytes a tensor of `numel` elements occupies once quantized to `ty`.
fn quantized_bytes(numel: usize, ty: GgmlType) -> Result<u64, GgufError> {
    let bs = ty.block_size();
    if !numel.is_multiple_of(bs) {
        return Err(GgufError::InvalidData(format!(
            "element count {numel} is not a multiple of {ty:?}'s block size {bs}"
        )));
    }
    Ok((numel / bs) as u64 * ty.type_size() as u64)
}

/// Decide target types, sizes and the output-shard partition.
///
/// `max_shard_bytes` of `None` writes a single shard. Tensor ORDER is
/// preserved exactly as given: the caller supplies them in input-shard
/// order, and that ordering is what makes delete-as-you-go safe -- an output
/// shard must never need a tensor from an input shard already released.
pub(crate) fn plan_output_shards(
    tensors: Vec<SourceTensor>,
    default: GgmlType,
    max_shard_bytes: Option<u64>,
) -> Result<ConversionPlan, GgufError> {
    if tensors.is_empty() {
        return Err(GgufError::InvalidData(
            "checkpoint declares no tensors".to_string(),
        ));
    }

    let mut planned = Vec::with_capacity(tensors.len());
    let mut shard = 0usize;
    let mut shard_bytes = 0u64;

    for source in tensors {
        let target = resolve_target_type(&source.name, &source.shape, default);
        let bytes = quantized_bytes(source.numel(), target)?;

        // Roll to the next shard when this tensor would overflow the current
        // one -- but never emit an empty shard, so a single tensor larger
        // than the cap gets a shard of its own rather than an empty
        // predecessor.
        if let Some(cap) = max_shard_bytes
            && shard_bytes > 0
            && shard_bytes + bytes > cap
        {
            shard += 1;
            shard_bytes = 0;
        }
        shard_bytes += bytes;
        planned.push(PlannedTensor {
            source,
            target,
            bytes,
            out_shard: shard,
        });
    }

    Ok(ConversionPlan {
        shard_count: shard + 1,
        tensors: planned,
    })
}

/// Partition the output by INPUT shard: output shard *i* holds exactly the
/// tensors that came from input shard *i*.
///
/// This is what makes streaming possible. The byte-cap partition
/// ([`plan_output_shards`]) can put one output shard's tensors across several
/// input shards, which means every input shard has to be resident before any
/// output shard can be finished. Aligning the two lets the converter hold one
/// input shard at a time: fetch it, write the matching output shard, drop it.
///
/// The cost is that output shard sizes follow the source's, so
/// `--max-shard-size` does not apply. HuggingFace shards are already sized
/// for this (~5 GB), so in practice the partition is a reasonable one.
///
/// `shard_order` fixes the output numbering; tensors are emitted in that
/// order regardless of how they arrive.
pub(crate) fn plan_by_input_shard(
    tensors: Vec<SourceTensor>,
    shard_order: &[String],
    default: GgmlType,
) -> Result<ConversionPlan, GgufError> {
    if tensors.is_empty() {
        return Err(GgufError::InvalidData(
            "checkpoint declares no tensors".to_string(),
        ));
    }

    let index_of = |shard: &str| -> Result<usize, GgufError> {
        shard_order.iter().position(|s| s == shard).ok_or_else(|| {
            GgufError::InvalidData(format!(
                "tensor references input shard {shard}, which is not in the \
                     shard list -- the header scan and the file listing disagree"
            ))
        })
    };

    let mut planned = Vec::with_capacity(tensors.len());
    for source in tensors {
        let out_shard = index_of(&source.shard)?;
        // This path's `SourceTensor.shape` is source order (PyTorch `[out, in]`
        // for a 2-D weight, from the SafeTensors header), while
        // `resolve_target_type` keys on the GGUF contiguous axis. Reverse into
        // GGUF order so both planners pick the same quantizer for a tensor.
        let mut gguf_shape = source.shape.clone();
        gguf_shape.reverse();
        let target = resolve_target_type(&source.name, &gguf_shape, default);
        let bytes = quantized_bytes(source.numel(), target)?;
        planned.push(PlannedTensor {
            source,
            target,
            bytes,
            out_shard,
        });
    }
    // Emit in output-shard order so the writer walks them sequentially.
    planned.sort_by(|a, b| {
        a.out_shard
            .cmp(&b.out_shard)
            .then_with(|| a.source.name.cmp(&b.source.name))
    });

    // An input shard with no convertible tensors would leave an empty output
    // shard, which the reader rejects. Renumber to close the gap.
    let mut seen: Vec<usize> = planned.iter().map(|p| p.out_shard).collect();
    seen.dedup();
    for p in planned.iter_mut() {
        p.out_shard = seen.iter().position(|s| *s == p.out_shard).unwrap();
    }

    Ok(ConversionPlan {
        shard_count: seen.len(),
        tensors: planned,
    })
}

/// Parse a SafeTensors header into [`SourceTensor`]s.
///
/// `header_json` is the JSON blob that follows the 8-byte length prefix. The
/// `__metadata__` key is not a tensor and is skipped.
pub(crate) fn parse_safetensors_header(
    header_json: &[u8],
    shard: &str,
) -> Result<Vec<SourceTensor>, GgufError> {
    let value: serde_json::Value = serde_json::from_slice(header_json)
        .map_err(|e| GgufError::InvalidData(format!("{shard}: malformed header: {e}")))?;
    let obj = value
        .as_object()
        .ok_or_else(|| GgufError::InvalidData(format!("{shard}: header is not a JSON object")))?;

    let mut out = Vec::new();
    for (name, spec) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = spec
            .get("dtype")
            .and_then(|d| d.as_str())
            .ok_or_else(|| GgufError::InvalidData(format!("{shard}: {name} has no dtype")))?
            .to_string();
        let shape = spec
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or_else(|| GgufError::InvalidData(format!("{shard}: {name} has no shape")))?
            .iter()
            .map(|v| {
                v.as_u64().map(|n| n as usize).ok_or_else(|| {
                    GgufError::InvalidData(format!("{shard}: {name} has a non-integer dim"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        out.push(SourceTensor {
            name: name.clone(),
            dtype,
            shape,
            shard: shard.to_string(),
        });
    }

    // JSON object order is not guaranteed, and the output partition depends
    // on tensor order, so sort by name for a reproducible plan.
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

/// Byte range of a SafeTensors header, given the first 8 bytes of the file.
///
/// Returns the inclusive range to request for the JSON blob itself.
pub(crate) fn header_range(prefix: &[u8]) -> Result<(u64, u64), GgufError> {
    if prefix.len() < 8 {
        return Err(GgufError::InvalidData(
            "file too small to contain a SafeTensors header length".to_string(),
        ));
    }
    let len = u64::from_le_bytes(prefix[0..8].try_into().unwrap());
    if len == 0 {
        return Err(GgufError::InvalidData(
            "SafeTensors header length is zero".to_string(),
        ));
    }
    // A header is metadata; a multi-gigabyte one means a corrupt or hostile
    // file, and blindly honouring it would buffer that much into memory.
    const MAX_HEADER: u64 = 256 * 1024 * 1024;
    if len > MAX_HEADER {
        return Err(GgufError::InvalidData(format!(
            "SafeTensors header claims {len} bytes, above the {MAX_HEADER} sanity cap"
        )));
    }
    Ok((8, 8 + len - 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(name: &str, shape: &[usize], shard: &str) -> SourceTensor {
        SourceTensor {
            name: name.to_string(),
            dtype: "F8_E4M3".to_string(),
            shape: shape.to_vec(),
            shard: shard.to_string(),
        }
    }

    #[test]
    fn one_dimensional_tensors_stay_f32() {
        // Norms and biases are 1-D and tiny; quantizing them buys nothing.
        assert_eq!(
            resolve_target_type(
                "model.layers.0.input_layernorm.weight",
                &[512],
                GgmlType::Q4K
            ),
            GgmlType::F32
        );
    }

    #[test]
    fn routers_and_mtp_are_forced_to_q8() {
        // The streaming spec records that an int4 MTP head measured ~0%
        // draft acceptance, which makes speculative decoding a net loss.
        for name in [
            "model.layers.3.mlp.gate.weight",
            "model.layers.78.nextn.eh_proj.weight",
            "model.layers.3.mlp.e_score_correction_bias.weight",
        ] {
            assert_eq!(
                resolve_target_type(name, &[256, 256], GgmlType::Q4K),
                GgmlType::Q8_0,
                "{name} must not be low-bit"
            );
        }
    }

    /// A bf16 export is a matching-precision file, so the 3-D routed-expert
    /// tensors (the bulk of a MoE checkpoint) must carry bf16 rather than
    /// falling back to F32, while 1-D norms stay F32 and the Q8_0 router
    /// override is suppressed.
    #[test]
    fn bf16_export_covers_3d_experts_and_suppresses_the_router_override() {
        // 3-D expert: [hidden, ffn, experts].
        assert_eq!(
            resolve_target_type("blk.0.ffn_down_exps.weight", &[16, 6, 3], GgmlType::BF16),
            GgmlType::BF16
        );
        // Under the quantized default the same tensor stays F32 -- not
        // because rank 3 is barred, but because ne0 = 16 is not a whole
        // number of blocks, so a block would straddle a row. A block-aligned
        // expert stack IS quantized; see `quantized_exports_cover_block_aligned_3d_experts`.
        assert_eq!(
            resolve_target_type("blk.0.ffn_down_exps.weight", &[16, 6, 3], GgmlType::Q4K),
            GgmlType::F32
        );
        // Router is no longer forced to Q8_0 under a bf16 export.
        assert_eq!(
            resolve_target_type("blk.0.mlp.gate.weight", &[256, 16], GgmlType::BF16),
            GgmlType::BF16
        );
        // 1-D norm stays F32.
        assert_eq!(
            resolve_target_type("blk.0.hc_attn_norm.weight", &[48], GgmlType::BF16),
            GgmlType::F32
        );
    }

    #[test]
    fn quantized_exports_cover_block_aligned_3d_experts() {
        // ne0 = 2560 is a multiple of every block size in use, so the stack
        // takes the default.
        assert_eq!(
            resolve_target_type(
                "blk.0.ffn_gate_exps.weight",
                &[2560, 640, 160],
                GgmlType::Q4K
            ),
            GgmlType::Q4K
        );
        // ne0 = 640 is a multiple of Q8_0's 32 but not Q4_K's 256, so it
        // steps down one tier rather than to F32.
        assert_eq!(
            resolve_target_type(
                "blk.0.ffn_down_exps.weight",
                &[640, 2560, 160],
                GgmlType::Q4K
            ),
            GgmlType::Q8_0
        );
        // ne0 = 16 cannot be block-aligned, so the stack stays F32.
        assert_eq!(
            resolve_target_type(
                "blk.0.ffn_down_exps.weight",
                &[16, 2560, 160],
                GgmlType::Q4K
            ),
            GgmlType::F32
        );
        // A 2-D tensor is bound by the same rule: ne0 = 640 is not a
        // multiple of Q4_K's 256 even though the element count is, so it
        // steps down to Q8_0 rather than writing a block across two rows.
        assert_eq!(
            resolve_target_type(
                "blk.0.shared_expert.down_proj.weight",
                &[640, 2560],
                GgmlType::Q4K
            ),
            GgmlType::Q8_0
        );
        // Rank 4 is never quantized.
        assert_eq!(
            resolve_target_type("w", &[256, 256, 4, 2], GgmlType::Q8_0),
            GgmlType::F32
        );
    }

    /// A rank-0 tensor has no contiguous axis to align a block to, so it must
    /// fall back to F32 rather than index `shape[0]` out of bounds.
    #[test]
    fn a_scalar_shape_stays_f32() {
        assert_eq!(resolve_target_type("w", &[], GgmlType::Q4K), GgmlType::F32);
        assert_eq!(resolve_target_type("w", &[], GgmlType::Q8_0), GgmlType::F32);
    }

    /// A tensor whose element count is not a multiple of the target's block
    /// size must degrade, not abort. K-quants need 256-element blocks, and
    /// failing a multi-hour conversion over one odd-shaped tensor is the
    /// wrong trade.
    #[test]
    fn a_non_divisible_tensor_falls_back_instead_of_failing() {
        // 32 * 3 = 96: a multiple of Q8_0's block (32) but not Q4_K's (256),
        // so it steps down one tier rather than all the way to F32.
        assert_eq!(
            resolve_target_type("w", &[32, 3], GgmlType::Q4K),
            GgmlType::Q8_0
        );
        // 7 * 7 = 49: not a multiple of either, so F32.
        assert_eq!(
            resolve_target_type("w", &[7, 7], GgmlType::Q4K),
            GgmlType::F32
        );
        // The default is honoured when it fits.
        assert_eq!(
            resolve_target_type("w", &[256, 4], GgmlType::Q4K),
            GgmlType::Q4K
        );
    }

    #[test]
    fn a_single_shard_plan_counts_every_tensor() {
        let plan = plan_output_shards(
            vec![t("a", &[256, 4], "s1"), t("b", &[256, 4], "s1")],
            GgmlType::Q4K,
            None,
        )
        .unwrap();
        assert_eq!(plan.shard_count, 1);
        assert_eq!(plan.tensors.len(), 2);
        assert_eq!(plan.shard(0).count(), 2);
    }

    /// The partition is what `split.tensors.count` and `-of-NNNNN` are
    /// derived from, and both are baked into shard 1 and validated on read.
    #[test]
    fn tensors_are_partitioned_by_the_byte_cap() {
        // Each 256x4 Q4_K tensor is (1024/256)*144 = 576 bytes.
        let one = 576u64;
        let plan = plan_output_shards(
            vec![
                t("a", &[256, 4], "s1"),
                t("b", &[256, 4], "s1"),
                t("c", &[256, 4], "s1"),
            ],
            GgmlType::Q4K,
            Some(one * 2),
        )
        .unwrap();
        assert_eq!(plan.shard_count, 2, "three tensors, two per shard");
        assert_eq!(plan.shard(0).count(), 2);
        assert_eq!(plan.shard(1).count(), 1);
        assert_eq!(plan.tensors.iter().map(|t| t.bytes).sum::<u64>(), one * 3);
    }

    /// A tensor larger than the cap must get its own shard, not an empty
    /// predecessor -- an empty shard fails the reader's own validation.
    #[test]
    fn an_oversized_tensor_does_not_emit_an_empty_shard() {
        let plan =
            plan_output_shards(vec![t("big", &[256, 64], "s1")], GgmlType::Q4K, Some(8)).unwrap();
        assert_eq!(plan.shard_count, 1);
        assert_eq!(plan.shard(0).count(), 1);
    }

    /// Delete-as-you-go is only safe if no output shard needs a tensor from
    /// an input shard already released. Since the planner preserves input
    /// order, output shards must reference input shards monotonically.
    #[test]
    fn output_shards_never_reach_back_to_a_released_input_shard() {
        let plan = plan_output_shards(
            vec![
                t("a", &[256, 4], "in-1"),
                t("b", &[256, 4], "in-1"),
                t("c", &[256, 4], "in-2"),
                t("d", &[256, 4], "in-2"),
            ],
            GgmlType::Q4K,
            Some(576 * 3),
        )
        .unwrap();

        // For each output shard, the set of input shards it draws from must
        // not include one that an EARLIER output shard already finished with
        // and moved past.
        let mut highest_seen = String::new();
        for pt in &plan.tensors {
            assert!(
                pt.source.shard >= highest_seen,
                "output shard {} reaches back to input shard {} after {}",
                pt.out_shard,
                pt.source.shard,
                highest_seen
            );
            highest_seen = pt.source.shard.clone();
        }
    }

    #[test]
    fn an_empty_checkpoint_is_refused() {
        assert!(plan_output_shards(vec![], GgmlType::Q4K, None).is_err());
    }

    #[test]
    fn header_range_reads_the_length_prefix() {
        let mut prefix = 1234u64.to_le_bytes().to_vec();
        prefix.extend_from_slice(b"{}");
        assert_eq!(header_range(&prefix).unwrap(), (8, 8 + 1234 - 1));
    }

    /// A hostile or corrupt file can claim a multi-gigabyte header; honouring
    /// it would buffer that much into memory before anything else checks.
    #[test]
    fn an_absurd_header_length_is_refused() {
        let huge = (1u64 << 40).to_le_bytes().to_vec();
        assert!(header_range(&huge).is_err());
        assert!(header_range(&0u64.to_le_bytes()).is_err());
        assert!(header_range(&[0u8; 4]).is_err());
    }

    #[test]
    fn a_header_parses_into_source_tensors() {
        let json = br#"{
            "__metadata__": {"format": "pt"},
            "model.b.weight": {"dtype": "F8_E4M3", "shape": [4, 8], "data_offsets": [32, 64]},
            "model.a.weight": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]}
        }"#;
        let got = parse_safetensors_header(json, "shard-1").unwrap();
        assert_eq!(got.len(), 2, "__metadata__ must not become a tensor");
        // Sorted by name for a reproducible partition, since JSON object
        // order is not guaranteed.
        assert_eq!(got[0].name, "model.a.weight");
        assert_eq!(got[0].dtype, "BF16");
        assert_eq!(got[0].shape, vec![2, 3]);
        assert_eq!(got[1].name, "model.b.weight");
        assert_eq!(got[1].shard, "shard-1");
    }

    /// Both planners must choose the same quantizer for the same tensor. The
    /// streaming planner gets source-order shapes (`[out, in]` from the
    /// SafeTensors header) and reverses them into GGUF order; without that
    /// reversal a `[2560, 640]` down projection checks `out` instead of `ne0`
    /// and picks a quantizer whose blocks straddle its rows.
    #[test]
    fn both_planners_agree_on_a_rectangular_weight() {
        let src = |shape: Vec<usize>| SourceTensor {
            name: "blk.0.ffn_down_exps.weight".into(),
            dtype: "F32".into(),
            shape,
            shard: "s0".into(),
        };
        let streamed = plan_by_input_shard(
            vec![src(vec![2560, 640])],
            &["s0".to_string()],
            GgmlType::Q4K,
        )
        .unwrap();
        let local = plan_output_shards(vec![src(vec![640, 2560])], GgmlType::Q4K, None).unwrap();
        assert_eq!(streamed.tensors[0].target, GgmlType::Q8_0);
        assert_eq!(local.tensors[0].target, streamed.tensors[0].target);
    }

    #[test]
    fn a_malformed_header_is_refused_not_guessed() {
        assert!(parse_safetensors_header(b"not json", "s").is_err());
        assert!(parse_safetensors_header(br#"{"w":{"shape":[1]}}"#, "s").is_err());
        assert!(parse_safetensors_header(br#"{"w":{"dtype":"BF16"}}"#, "s").is_err());
        assert!(parse_safetensors_header(br#"{"w":{"dtype":"BF16","shape":[-1]}}"#, "s").is_err());
    }

    /// An input shard whose tensors are all unmappable leaves a hole in the
    /// output numbering. The plan closes that hole so `shard_count` matches
    /// the tensors it holds -- but the streaming loop indexes by PHYSICAL
    /// shard position, so after a hole the two numbering schemes disagree and
    /// a whole shard's tensors are written nowhere.
    ///
    /// This pins the plan side of that contract: the mapping from physical
    /// index to output shard has to be recoverable, not just internally
    /// consistent.
    #[test]
    fn a_shard_contributing_nothing_is_reported_not_silently_renumbered() {
        let order = vec!["s0".to_string(), "s1".to_string(), "s2".to_string()];
        // s1 contributes nothing -- every one of its tensors was unmappable
        // and dropped before planning.
        let tensors = vec![
            SourceTensor {
                name: "a".into(),
                dtype: "BF16".into(),
                shape: vec![256, 4],
                shard: "s0".into(),
            },
            SourceTensor {
                name: "b".into(),
                dtype: "BF16".into(),
                shape: vec![256, 4],
                shard: "s2".into(),
            },
        ];
        let plan = plan_by_input_shard(tensors, &order, GgmlType::Q4K).unwrap();

        assert_eq!(plan.shard_count, 2, "an empty shard must not be written");

        // The caller must be able to learn WHICH physical shards produced
        // output, or it cannot drive the loop correctly.
        let mapping = plan.input_shard_for_output();
        assert_eq!(
            mapping,
            vec!["s0".to_string(), "s2".to_string()],
            "output shard i must name the input shard it came from"
        );
        assert_eq!(plan.shard(0).count(), 1);
        assert_eq!(plan.shard(1).count(), 1);
        assert_eq!(plan.shard(1).next().unwrap().source.name, "b");
    }
}
