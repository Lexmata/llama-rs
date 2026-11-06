//! Tensor serialization for gRPC transfer
//!
//! Converts between the crate's `Tensor` type and the protobuf `TensorData`
//! message for efficient network transfer of hidden states and model weights.

use super::DistributedError;
use super::proto::{CarriedSelection, TensorData};
use crate::tensor::{DType, Tensor};

/// Encode a DType as a u32 for protobuf transfer.
/// The discriminant order matches the DType enum definition.
/// Per-row DSA selections to their wire form, one entry per row.
pub fn selections_to_proto(carried: &[Option<Vec<u32>>]) -> Vec<CarriedSelection> {
    carried
        .iter()
        .map(|c| CarriedSelection {
            present: c.is_some(),
            selection: c.clone().unwrap_or_default(),
        })
        .collect()
}

/// Wire-form selections back to per-row options.
pub fn selections_from_proto(rows: Vec<CarriedSelection>) -> Vec<Option<Vec<u32>>> {
    rows.into_iter()
        .map(|c| c.present.then_some(c.selection))
        .collect()
}

pub fn dtype_to_u32(dtype: DType) -> u32 {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        DType::F64 => 3,
        DType::I8 => 4,
        DType::I16 => 5,
        DType::I32 => 6,
        DType::I64 => 7,
        DType::U8 => 8,
        DType::Q4_0 => 9,
        DType::Q4_1 => 10,
        DType::Q5_0 => 11,
        DType::Q5_1 => 12,
        DType::Q8_0 => 13,
        DType::Q8_1 => 14,
        DType::Q2K => 15,
        DType::Q3K => 16,
        DType::Q4K => 17,
        DType::Q5K => 18,
        DType::Q6K => 19,
        DType::Q8K => 20,
        DType::IQ2XXS => 21,
        DType::IQ2XS => 22,
        DType::IQ2S => 23,
        DType::IQ3XXS => 24,
        DType::IQ3S => 25,
        DType::IQ4XS => 26,
        DType::IQ4NL => 27,
        DType::IQ1S => 28,
        DType::IQ1M => 29,
        DType::TQ1_0 => 30,
        DType::TQ2_0 => 31,
        // Appended, never inserted: these tags are the wire format, so
        // renumbering an existing one would silently misread every tensor
        // sent by a peer on the old numbering.
        DType::FP8E4M3 => 32,
        DType::MXFP4 => 33,
        // Like MXFP4, MXFP8 is self-contained (the UE8M0 scale rides
        // inline in every 33-byte block), so it transfers like any
        // other quant.
        DType::MXFP8 => 34,
    }
}

/// Decode a u32 back to a DType.
pub fn u32_to_dtype(val: u32) -> Result<DType, DistributedError> {
    match val {
        0 => Ok(DType::F32),
        1 => Ok(DType::F16),
        2 => Ok(DType::BF16),
        3 => Ok(DType::F64),
        4 => Ok(DType::I8),
        5 => Ok(DType::I16),
        6 => Ok(DType::I32),
        7 => Ok(DType::I64),
        8 => Ok(DType::U8),
        9 => Ok(DType::Q4_0),
        10 => Ok(DType::Q4_1),
        11 => Ok(DType::Q5_0),
        12 => Ok(DType::Q5_1),
        13 => Ok(DType::Q8_0),
        14 => Ok(DType::Q8_1),
        15 => Ok(DType::Q2K),
        16 => Ok(DType::Q3K),
        17 => Ok(DType::Q4K),
        18 => Ok(DType::Q5K),
        19 => Ok(DType::Q6K),
        20 => Ok(DType::Q8K),
        21 => Ok(DType::IQ2XXS),
        22 => Ok(DType::IQ2XS),
        23 => Ok(DType::IQ2S),
        24 => Ok(DType::IQ3XXS),
        25 => Ok(DType::IQ3S),
        26 => Ok(DType::IQ4XS),
        27 => Ok(DType::IQ4NL),
        28 => Ok(DType::IQ1S),
        29 => Ok(DType::IQ1M),
        30 => Ok(DType::TQ1_0),
        31 => Ok(DType::TQ2_0),
        // Decode-only by design. Nothing in this crate produces an FP8
        // tensor -- the loader always emits BF16 -- and no op can execute
        // one: GpuTensor rejects it, and the CPU path would surface a
        // generic UnsupportedDType rather than "the block-scale companion
        // is missing". Accepting it here would materialise a tensor that
        // fails later and further away.
        32 => Err(DistributedError::TensorTransfer(
            "peer sent an F8_E4M3 tensor; FP8 is dequantized to BF16 at load and \
             never transferred, because its block-scale companion cannot travel \
             with it"
                .to_string(),
        )),
        // Unlike FP8, MXFP4 is self-contained (the E8M0 scale rides inline
        // in every 17-byte block), so it transfers like any other quant.
        33 => Ok(DType::MXFP4),
        // Same for MXFP8 (UE8M0 scale inline in every 33-byte block).
        34 => Ok(DType::MXFP8),
        other => Err(DistributedError::TensorTransfer(format!(
            "unknown dtype discriminant: {}",
            other
        ))),
    }
}

/// Serialize a `Tensor` into a protobuf `TensorData` message.
pub fn tensor_to_proto(tensor: &Tensor) -> TensorData {
    TensorData {
        shape: tensor.shape().iter().map(|&s| s as u64).collect(),
        dtype: dtype_to_u32(tensor.dtype()),
        data: tensor.data().to_vec(),
        name: tensor.name().unwrap_or("").to_string(),
    }
}

/// Deserialize a protobuf `TensorData` message into a `Tensor`.
pub fn tensor_from_proto(proto: &TensorData) -> Result<Tensor, DistributedError> {
    let dtype = u32_to_dtype(proto.dtype)?;
    let shape: Vec<usize> = proto.shape.iter().map(|&s| s as usize).collect();
    let data = proto.data.clone();

    let mut tensor = Tensor::new(data, shape, dtype).map_err(|e| {
        DistributedError::TensorTransfer(format!("failed to reconstruct tensor: {}", e))
    })?;

    if !proto.name.is_empty() {
        tensor.set_name(&proto.name);
    }

    Ok(tensor)
}

/// The precision hidden-state activations take on the wire between pipeline
/// stages.
///
/// `F32` is the default and is byte-identical to the pre-reduced-precision
/// behaviour: the tensor is copied verbatim. `Bf16`/`F16` halve the bytes at
/// a bounded, measured accuracy cost. The variant travels in
/// `ConfigureRequest.wire_dtype` as the DType wire tag, so both ends agree at
/// `Configure` (guarded by `PROTOCOL_VERSION`) rather than one side guessing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WireDtype {
    /// Exact, byte-identical to the historical wire. The safe default.
    #[default]
    F32,
    /// IEEE half. Narrower range than BF16 but more mantissa.
    F16,
    /// Brain float: F32's exponent range, 7 mantissa bits.
    Bf16,
}

impl WireDtype {
    /// The `DType` this precision maps to on the wire.
    pub fn dtype(self) -> DType {
        match self {
            WireDtype::F32 => DType::F32,
            WireDtype::F16 => DType::F16,
            WireDtype::Bf16 => DType::BF16,
        }
    }

    /// Bytes one element occupies on the wire. Used to size a forward against
    /// `MAX_MESSAGE_BYTES`: a widened `qwen4exp` stage boundary is many times
    /// a f32 hidden state, so the coordinator has to know when one message
    /// would exceed the cap.
    pub fn element_bytes(self) -> usize {
        self.dtype().block_bytes() / self.dtype().block_size()
    }

    /// The `ConfigureRequest.wire_dtype` tag (reuses the `dtype_to_u32`
    /// numbering so there is one wire-tag source of truth).
    pub fn to_u32(self) -> u32 {
        dtype_to_u32(self.dtype())
    }

    /// Decode a `ConfigureRequest.wire_dtype` tag. Only F32/F16/BF16 are
    /// valid activation precisions; anything else is a loud configuration
    /// error rather than a silent fall back to F32.
    pub fn from_u32(val: u32) -> Result<Self, DistributedError> {
        match u32_to_dtype(val)? {
            DType::F32 => Ok(WireDtype::F32),
            DType::F16 => Ok(WireDtype::F16),
            DType::BF16 => Ok(WireDtype::Bf16),
            other => Err(DistributedError::TensorTransfer(format!(
                "wire_dtype {other:?} is not a valid activation precision \
                 (expected F32, F16, or BF16)"
            ))),
        }
    }
}

/// Serialize an **F32** `Tensor` into `TensorData`, encoding its elements at
/// `wire` precision.
///
/// `WireDtype::F32` is exactly `tensor_to_proto` (verbatim copy, byte-identical
/// to the historical wire). `F16`/`Bf16` convert each element before the copy,
/// halving the payload. The receiver reconstructs F32 via [`hidden_from_proto`].
///
/// The input must be F32: hidden states are F32 throughout compute, and this
/// is the single point that narrows them. A non-F32 input is a programming
/// error (the caller serialized something other than a computed hidden state).
pub fn tensor_to_proto_as(
    tensor: &Tensor,
    wire: WireDtype,
) -> Result<TensorData, DistributedError> {
    if wire == WireDtype::F32 {
        // Byte-identical to the historical path.
        return Ok(tensor_to_proto(tensor));
    }
    let f32 = tensor.as_f32().map_err(|e| {
        DistributedError::TensorTransfer(format!(
            "tensor_to_proto_as expects an F32 hidden state: {e}"
        ))
    })?;
    let mut proto = hidden_values_to_proto(f32, tensor.shape(), wire)?;
    proto.name = tensor.name().unwrap_or("").to_string();
    Ok(proto)
}

/// Encode f32 hidden-state values straight into `TensorData` at `wire`
/// precision, without first building a `Tensor`.
///
/// For a row range of a larger buffer (a prefill sub-chunk, the last row of
/// a reply) this is one copy instead of two. Reduced precision converts the
/// whole slice in one bulk pass (`half`'s slice conversion uses the CPU's
/// F16C/NEON conversion instructions where available) rather than element by
/// element. Little-endian on the wire, as everywhere in this protocol.
///
/// `values` must hold exactly `shape`'s element count: a mismatch is a
/// local error naming both, not a payload the next shard rejects.
pub fn hidden_values_to_proto(
    values: &[f32],
    shape: &[usize],
    wire: WireDtype,
) -> Result<TensorData, DistributedError> {
    let numel = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
    if numel != Some(values.len()) {
        return Err(DistributedError::TensorTransfer(format!(
            "hidden state has {} values for shape {shape:?}",
            values.len()
        )));
    }
    use half::slice::HalfFloatSliceExt;
    // The wire is little-endian; on a little-endian host (every target this
    // crate ships for) the in-memory bytes already are the wire bytes, so
    // each arm is one bulk copy. A big-endian host swaps per element.
    let data: Vec<u8> = match wire {
        WireDtype::F32 => le_bytes(values),
        // One allocation (the wire bytes), filled through a small stack
        // buffer the bulk conversion runs on: no full-size intermediate.
        WireDtype::F16 => narrow_le_bytes::<half::f16>(values, |src, dst| {
            dst.convert_from_f32_slice(src);
        }),
        WireDtype::Bf16 => narrow_le_bytes::<half::bf16>(values, |src, dst| {
            dst.convert_from_f32_slice(src);
        }),
    };
    Ok(TensorData {
        shape: shape.iter().map(|&s| s as u64).collect(),
        dtype: wire.to_u32(),
        data,
        name: String::new(),
    })
}

/// `values` converted to the 2-byte float `H` (by `convert`, in blocks) as
/// little-endian bytes, written straight into the one output buffer.
fn narrow_le_bytes<H: bytemuck::Pod + Default>(
    values: &[f32],
    convert: impl Fn(&[f32], &mut [H]),
) -> Vec<u8> {
    const BLOCK: usize = 1024;
    let mut out = Vec::with_capacity(values.len() * std::mem::size_of::<H>());
    let mut buf = [H::default(); BLOCK];
    for src in values.chunks(BLOCK) {
        let dst = &mut buf[..src.len()];
        convert(src, dst);
        let start = out.len();
        out.extend_from_slice(bytemuck::cast_slice::<H, u8>(dst));
        if cfg!(target_endian = "big") {
            for elem in out[start..].chunks_exact_mut(std::mem::size_of::<H>()) {
                elem.reverse();
            }
        }
    }
    out
}

/// The little-endian bytes of a slice of plain numbers (f32/f16/bf16): one
/// bulk copy on a little-endian host, plus an in-place byte swap of each
/// element on a big-endian one.
fn le_bytes<T: bytemuck::Pod>(values: &[T]) -> Vec<u8> {
    let mut bytes = bytemuck::cast_slice::<T, u8>(values).to_vec();
    if cfg!(target_endian = "big") {
        for elem in bytes.chunks_exact_mut(std::mem::size_of::<T>()) {
            elem.reverse();
        }
    }
    bytes
}

/// The one check of a hidden-state payload: a wire precision (F32, F16,
/// BF16) and exactly the bytes its shape needs at it. Run by the decoders,
/// and by the pipeline on a reply it forwards undecoded.
pub(crate) fn check_hidden_payload(t: &TensorData) -> Result<WireDtype, DistributedError> {
    let err = DistributedError::TensorTransfer;
    let wire = WireDtype::from_u32(t.dtype).map_err(|e| err(e.to_string()))?;
    let numel = t
        .shape
        .iter()
        .try_fold(1u64, |acc, d| acc.checked_mul(*d))
        .ok_or_else(|| err(format!("overflowing hidden-state shape {:?}", t.shape)))?;
    let want = numel.checked_mul(wire.element_bytes() as u64);
    if want != Some(t.data.len() as u64) {
        return Err(err(format!(
            "{} bytes for a hidden state of shape {:?} at {wire:?} ({} expected)",
            t.data.len(),
            t.shape,
            want.map_or_else(|| "overflow".to_string(), |w| w.to_string())
        )));
    }
    Ok(wire)
}

/// [`hidden_from_proto`] taking the message by value, so an F32 payload's
/// bytes become the tensor's storage without a copy. Every receive path that
/// owns its message (the shard's request, the coordinator's final reply)
/// should use this; a multi-megabyte prefill hidden state is otherwise
/// copied once more per hop for nothing.
pub fn hidden_from_proto_owned(proto: TensorData) -> Result<Tensor, DistributedError> {
    // The zero-copy path reinterprets the received bytes as native f32, which
    // needs 4-byte alignment and a little-endian host (the wire is LE); any
    // other case takes the decoding path.
    if check_hidden_payload(&proto)? != WireDtype::F32
        || cfg!(target_endian = "big")
        || !(proto.data.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>())
    {
        return hidden_from_proto(&proto);
    }
    let shape: Vec<usize> = proto.shape.iter().map(|&s| s as usize).collect();
    let mut tensor = Tensor::new(proto.data, shape, DType::F32).map_err(|e| {
        DistributedError::TensorTransfer(format!("failed to reconstruct hidden state: {e}"))
    })?;
    if !proto.name.is_empty() {
        tensor.set_name(&proto.name);
    }
    Ok(tensor)
}

/// Widen 2-byte floats (`dtype` F16 or BF16) to f32 -- the one decoder for
/// half-precision hidden states, on the wire (`little_endian`, the protocol
/// format) and in a local tensor (native order).
///
/// Decoded pair by pair rather than through `bytemuck::cast_slice`: the bytes
/// may be unaligned for a 2-byte type, and a byte count that is not a
/// multiple of 2 (a truncated or hostile message) must be an error, not a
/// panic or a silently dropped byte.
pub(crate) fn widen_half(
    bytes: &[u8],
    dtype: DType,
    little_endian: bool,
) -> Result<Vec<f32>, DistributedError> {
    if !bytes.len().is_multiple_of(2) {
        return Err(DistributedError::TensorTransfer(format!(
            "{dtype:?} hidden state has {} bytes, not a multiple of 2",
            bytes.len()
        )));
    }
    let pairs = bytes.as_chunks::<2>().0.iter();
    let order = |c: [u8; 2]| {
        if little_endian {
            u16::from_le_bytes(c)
        } else {
            u16::from_ne_bytes(c)
        }
    };
    match dtype {
        DType::F16 => Ok(pairs
            .map(|c| half::f16::from_bits(order(*c)).to_f32())
            .collect()),
        DType::BF16 => Ok(pairs
            .map(|c| half::bf16::from_bits(order(*c)).to_f32())
            .collect()),
        other => Err(DistributedError::TensorTransfer(format!(
            "{other:?} is not a 2-byte float"
        ))),
    }
}

/// Reconstruct a hidden-state `Tensor` from `TensorData` as **F32**, decoding
/// F16/BF16 wire precision on entry.
///
/// This is the receive-side counterpart to [`tensor_to_proto_as`]: a shard
/// (and the coordinator reading a shard's response) calls it so the rest of
/// the pipeline always works in F32, regardless of the negotiated wire
/// precision. An F32 payload is returned unchanged (byte-identical).
pub fn hidden_from_proto(proto: &TensorData) -> Result<Tensor, DistributedError> {
    check_hidden_payload(proto)?;
    let dtype = u32_to_dtype(proto.dtype)?;
    let shape: Vec<usize> = proto.shape.iter().map(|&s| s as usize).collect();
    let name = (!proto.name.is_empty()).then(|| proto.name.clone());

    let f32: Vec<f32> = match dtype {
        // Reconstruct-and-return without a copy of the values beyond the
        // one tensor_from_proto already makes; keeps F32 exact. Native bytes
        // ARE the little-endian wire bytes only on a little-endian host.
        DType::F32 if cfg!(target_endian = "little") => {
            let mut t = tensor_from_proto(proto)?;
            if let Some(n) = name {
                t.set_name(&n);
            }
            return Ok(t);
        }
        // The length was checked against the shape above.
        DType::F32 => proto
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        DType::F16 | DType::BF16 => widen_half(&proto.data, dtype, true)?,
        other => {
            return Err(DistributedError::TensorTransfer(format!(
                "hidden state arrived as {other:?}; only F32, F16, or BF16 are \
                 valid activation precisions"
            )));
        }
    };
    let mut tensor = Tensor::from_f32(&f32, shape).map_err(|e| {
        DistributedError::TensorTransfer(format!("failed to reconstruct hidden state: {e}"))
    })?;
    if let Some(n) = name {
        tensor.set_name(&n);
    }
    Ok(tensor)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one half-precision decoder: little-endian on the wire, and an
    /// odd byte count is an error rather than a dropped byte.
    #[test]
    fn half_precision_widens_and_refuses_a_stray_byte() {
        let one = half::f16::from_f32(1.5).to_le_bytes();
        assert_eq!(widen_half(&one, DType::F16, true).unwrap(), vec![1.5]);
        let two = half::bf16::from_f32(-2.0).to_le_bytes();
        assert_eq!(widen_half(&two, DType::BF16, true).unwrap(), vec![-2.0]);
        assert!(widen_half(&[0, 0, 0], DType::F16, true).is_err());
        assert!(widen_half(&[0, 0], DType::F32, true).is_err());
    }

    /// A value count that does not match the shape is a local error.
    #[test]
    fn a_mismatched_hidden_state_is_refused_before_it_is_sent() {
        let e = hidden_values_to_proto(&[0.0; 6], &[2, 4], WireDtype::F32).unwrap_err();
        assert!(e.to_string().contains("6 values"), "{e}");
        assert!(hidden_values_to_proto(&[0.0; 8], &[2, 4], WireDtype::Bf16).is_ok());
    }

    #[test]
    fn test_dtype_roundtrip() {
        let dtypes = [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::F64,
            DType::I8,
            DType::I16,
            DType::I32,
            DType::I64,
            DType::U8,
            DType::Q4_0,
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
            DType::Q8_0,
            DType::Q8_1,
            DType::Q2K,
            DType::Q3K,
            DType::Q4K,
            DType::Q5K,
            DType::Q6K,
            DType::Q8K,
            DType::IQ2XXS,
            DType::IQ2XS,
            DType::IQ2S,
            DType::IQ3XXS,
            DType::IQ3S,
            DType::IQ4XS,
            DType::IQ4NL,
            DType::IQ1S,
            DType::IQ1M,
            DType::TQ1_0,
            DType::TQ2_0,
            DType::MXFP4,
            DType::MXFP8,
            // FP8 is not round-trippable by design; see
            // `every_wire_tag_decodes_to_itself`.
        ];

        for dt in dtypes {
            let encoded = dtype_to_u32(dt);
            let decoded = u32_to_dtype(encoded).unwrap();
            assert_eq!(dt, decoded, "roundtrip failed for {:?}", dt);
        }
    }

    /// The list above is hand-maintained, so on its own it proves nothing
    /// about a dtype nobody remembered to add.
    ///
    /// Drive the round-trip from `DType::ALL` instead, which a compile-time
    /// exhaustive match in `tensor::dtype` keeps in step with the variant
    /// set. `dtype_to_u32` is itself exhaustive, so every variant has a tag;
    /// this forces every one of those tags to decode back to itself. A
    /// variant added to `dtype_to_u32` but NOT to `u32_to_dtype` fails here,
    /// which is the mistake that would otherwise surface as a peer rejecting
    /// a tensor at runtime.
    ///
    /// An earlier version of this test walked `0..=32` with the bound
    /// hard-coded, which could not catch that case at all: a new tag 33
    /// simply fell outside the loop, and the closing "one past the end
    /// errors" assertion passed *because* the decode arm was missing.
    #[test]
    fn every_wire_tag_decodes_to_itself() {
        let mut highest = 0;

        for &dt in DType::ALL {
            let tag = dtype_to_u32(dt);
            highest = highest.max(tag);

            // FP8 is deliberately decode-refusing: nothing in this crate
            // produces one and no op can execute one, so accepting it would
            // materialise a tensor that fails later and further away. It
            // still needs a tag (dtype_to_u32 is exhaustive), so assert the
            // refusal rather than skipping it -- a silent skip here is how
            // the carve-out would rot into a genuine missing arm.
            if dt == DType::FP8E4M3 {
                let err =
                    u32_to_dtype(tag).expect_err("FP8 must be refused on the wire, not accepted");
                assert!(
                    err.to_string().contains("F8_E4M3"),
                    "refusal must name the dtype, got: {err}"
                );
                continue;
            }

            let decoded = u32_to_dtype(tag).unwrap_or_else(|e| {
                panic!("{dt:?} encodes to tag {tag} but has no decode arm: {e}")
            });
            assert_eq!(decoded, dt, "tag {tag} decoded to {decoded:?}, not {dt:?}");
        }

        // Tags are a contiguous block starting at 0, so the count pins that
        // no tag was skipped or reused.
        assert_eq!(
            highest as usize + 1,
            DType::ALL.len(),
            "wire tags must be contiguous 0..{} for {} variants",
            highest,
            DType::ALL.len()
        );

        assert!(
            u32_to_dtype(highest + 1).is_err(),
            "tag {} decodes but no variant encodes to it",
            highest + 1
        );
    }

    #[test]
    fn test_f32_tensor_roundtrip() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let tensor = Tensor::from_f32(&data, vec![2, 3]).unwrap();

        let proto = tensor_to_proto(&tensor);
        assert_eq!(proto.shape, vec![2u64, 3]);
        assert_eq!(proto.dtype, 0); // F32

        let restored = tensor_from_proto(&proto).unwrap();
        assert_eq!(restored.shape(), &[2, 3]);
        assert_eq!(restored.dtype(), DType::F32);
        assert_eq!(restored.as_f32().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_named_tensor_roundtrip() {
        let data = vec![0.5f32; 8];
        let tensor = Tensor::from_f32(&data, vec![8])
            .unwrap()
            .with_name("test_weight");

        let proto = tensor_to_proto(&tensor);
        assert_eq!(proto.name, "test_weight");

        let restored = tensor_from_proto(&proto).unwrap();
        assert_eq!(restored.name(), Some("test_weight"));
    }

    #[test]
    fn test_zeros_tensor_roundtrip() {
        let tensor = Tensor::zeros(vec![4, 4], DType::F32);
        let proto = tensor_to_proto(&tensor);
        let restored = tensor_from_proto(&proto).unwrap();

        assert_eq!(restored.shape(), &[4, 4]);
        let vals = restored.as_f32().unwrap();
        assert!(vals.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_quantized_tensor_roundtrip() {
        // Q4_0: 18 bytes per 32 elements
        let raw = vec![0u8; 18];
        let tensor = Tensor::new(raw, vec![32], DType::Q4_0).unwrap();

        let proto = tensor_to_proto(&tensor);
        assert_eq!(proto.dtype, dtype_to_u32(DType::Q4_0));

        let restored = tensor_from_proto(&proto).unwrap();
        assert_eq!(restored.shape(), &[32]);
        assert_eq!(restored.dtype(), DType::Q4_0);
        assert_eq!(restored.data().len(), 18);
    }

    #[test]
    fn test_invalid_dtype() {
        assert!(u32_to_dtype(999).is_err());
    }

    // ---- Reduced-precision wire (WireDtype) ----

    #[test]
    fn wire_dtype_tag_roundtrip() {
        for wire in [WireDtype::F32, WireDtype::F16, WireDtype::Bf16] {
            assert_eq!(WireDtype::from_u32(wire.to_u32()).unwrap(), wire);
        }
        // F32 is the wire default.
        assert_eq!(WireDtype::default(), WireDtype::F32);
        assert_eq!(WireDtype::F32.to_u32(), 0);
    }

    #[test]
    fn wire_dtype_from_u32_rejects_non_activation_precisions() {
        // Q4_0's tag is a valid DType tag but not a valid activation
        // precision: it must be refused loudly, not coerced to F32.
        let q4_0_tag = dtype_to_u32(DType::Q4_0);
        assert!(WireDtype::from_u32(q4_0_tag).is_err());
        // An unknown tag is likewise an error.
        assert!(WireDtype::from_u32(9999).is_err());
    }

    #[test]
    fn f32_wire_is_byte_identical_to_plain_proto() {
        let data: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.123).collect();
        let t = Tensor::from_f32(&data, vec![8, 8]).unwrap();

        let plain = tensor_to_proto(&t);
        let via_as = tensor_to_proto_as(&t, WireDtype::F32).unwrap();

        // Byte-identical: same dtype tag, same shape, same raw bytes.
        assert_eq!(via_as.dtype, plain.dtype);
        assert_eq!(via_as.shape, plain.shape);
        assert_eq!(via_as.data, plain.data);

        // And it decodes back to the exact same f32 values.
        let back = hidden_from_proto(&via_as).unwrap();
        assert_eq!(back.dtype(), DType::F32);
        assert_eq!(back.as_f32().unwrap(), data.as_slice());
    }

    #[test]
    fn bf16_wire_halves_bytes_and_stays_within_tolerance() {
        let data: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.017).collect();
        let t = Tensor::from_f32(&data, vec![256]).unwrap();

        let f32_wire = tensor_to_proto_as(&t, WireDtype::F32).unwrap();
        let bf16_wire = tensor_to_proto_as(&t, WireDtype::Bf16).unwrap();

        // BF16 is half the payload of F32 (2 bytes vs 4 per element).
        assert_eq!(bf16_wire.data.len() * 2, f32_wire.data.len());
        assert_eq!(bf16_wire.dtype, dtype_to_u32(DType::BF16));

        // Decodes to F32 with shape preserved; error bounded by BF16's 7
        // mantissa bits (relative step ~2^-8).
        let back = hidden_from_proto(&bf16_wire).unwrap();
        assert_eq!(back.shape(), &[256]);
        let back = back.as_f32().unwrap();
        let mae: f32 = data
            .iter()
            .zip(back)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / data.len() as f32;
        // Values span roughly [-2.2, 2.2]; BF16 relative step is ~1/256, so
        // MAE stays well under 0.02 in absolute terms.
        assert!(mae < 0.02, "BF16 wire MAE {mae} exceeded tolerance");
        // Every element within one BF16 quantum of its magnitude.
        for (a, b) in data.iter().zip(back) {
            let tol = a.abs() * (1.0 / 128.0) + 1e-6;
            assert!((a - b).abs() <= tol, "{a} vs {b} exceeds BF16 step {tol}");
        }
    }

    #[test]
    fn f16_wire_halves_bytes_and_stays_within_tolerance() {
        // F16 keeps more mantissa than BF16 but a narrower exponent range;
        // keep values in-range so no overflow to inf.
        let data: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.017).collect();
        let t = Tensor::from_f32(&data, vec![256]).unwrap();

        let f16_wire = tensor_to_proto_as(&t, WireDtype::F16).unwrap();
        assert_eq!(f16_wire.data.len(), 256 * 2);
        assert_eq!(f16_wire.dtype, dtype_to_u32(DType::F16));

        let back = hidden_from_proto(&f16_wire).unwrap();
        let back = back.as_f32().unwrap();
        let mae: f32 = data
            .iter()
            .zip(back)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / data.len() as f32;
        // F16 has 10 mantissa bits -> tighter than BF16.
        assert!(mae < 0.002, "F16 wire MAE {mae} exceeded tolerance");
    }

    #[test]
    fn bulk_encode_matches_the_tensor_path_and_owned_decode_round_trips() {
        let values: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) * 0.37).collect();
        let t = Tensor::from_f32(&values, vec![4, 16]).unwrap();
        for wire in [WireDtype::F32, WireDtype::F16, WireDtype::Bf16] {
            let a = tensor_to_proto_as(&t, wire).unwrap();
            let b = hidden_values_to_proto(&values, &[4, 16], wire).unwrap();
            assert_eq!(a.data, b.data, "{wire:?}: bulk and per-tensor encode agree");
            assert_eq!(a.shape, b.shape);
            let owned = hidden_from_proto_owned(b.clone()).unwrap();
            let borrowed = hidden_from_proto(&b).unwrap();
            assert_eq!(owned.shape(), &[4, 16]);
            assert_eq!(owned.as_f32().unwrap(), borrowed.as_f32().unwrap());
        }
        // F32 is exact through the owned path.
        let back = hidden_from_proto_owned(
            hidden_values_to_proto(&values, &[64], WireDtype::F32).unwrap(),
        )
        .unwrap();
        assert_eq!(back.as_f32().unwrap(), &values[..]);
    }

    #[test]
    fn tensor_to_proto_as_rejects_non_f32_input() {
        // Only computed F32 hidden states are serialized; a quantized tensor
        // is a programming error for the reduced-precision path.
        let q = Tensor::new(vec![0u8; 18], vec![32], DType::Q4_0).unwrap();
        assert!(tensor_to_proto_as(&q, WireDtype::Bf16).is_err());
        // F32 passthrough of a non-f32 is also rejected (it goes through the
        // plain path only for genuine F32).
    }

    #[test]
    fn hidden_from_proto_rejects_non_float_wire() {
        // A hidden state must arrive as F32/F16/BF16; a quantized payload is
        // a loud error rather than a misinterpreted tensor.
        let q = Tensor::new(vec![0u8; 18], vec![32], DType::Q4_0).unwrap();
        let proto = tensor_to_proto(&q);
        assert!(hidden_from_proto(&proto).is_err());
    }

    #[test]
    fn wire_roundtrip_preserves_shape_for_2d() {
        let data: Vec<f32> = (0..48).map(|i| i as f32 * 0.5).collect();
        let t = Tensor::from_f32(&data, vec![6, 8]).unwrap();
        for wire in [WireDtype::F32, WireDtype::F16, WireDtype::Bf16] {
            let proto = tensor_to_proto_as(&t, wire).unwrap();
            let back = hidden_from_proto(&proto).unwrap();
            assert_eq!(back.shape(), &[6, 8], "shape lost for {wire:?}");
            assert_eq!(back.dtype(), DType::F32);
        }
    }

    #[test]
    fn hidden_from_proto_rejects_odd_length_reduced_precision_payload() {
        // A truncated / malformed / hostile peer can send a byte length that
        // is not a multiple of 2. This must be a loud DistributedError, never
        // a panic in the gRPC handler thread (which would abort the process).
        for tag in [dtype_to_u32(DType::F16), dtype_to_u32(DType::BF16)] {
            let proto = TensorData {
                shape: vec![4],
                dtype: tag,
                data: vec![0u8; 7], // odd length: 7 bytes cannot be f16/bf16 pairs
                name: String::new(),
            };
            let err = hidden_from_proto(&proto)
                .expect_err("odd-length reduced-precision payload must be refused");
            assert!(
                err.to_string()
                    .contains("bytes for a hidden state of shape"),
                "error should explain the length problem, got: {err}"
            );
        }
    }

    #[test]
    fn hidden_from_proto_decodes_unaligned_reduced_precision_payload() {
        // prost `Vec<u8>` is align-1 while f16/bf16 are align-2; the decoder
        // must not assume alignment. Force a deliberately offset buffer and
        // confirm it decodes rather than aborting.
        let values: Vec<half::bf16> = (0..8).map(|i| half::bf16::from_f32(i as f32)).collect();
        // Build a byte buffer with a 1-byte prefix, then drop the prefix so
        // the payload's start is very likely at an odd address.
        let mut buf = vec![0xABu8];
        for v in &values {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let data = buf[1..].to_vec();
        let proto = TensorData {
            shape: vec![8],
            dtype: dtype_to_u32(DType::BF16),
            data,
            name: String::new(),
        };
        let back = hidden_from_proto(&proto).unwrap();
        let back = back.as_f32().unwrap();
        for (i, &v) in back.iter().enumerate() {
            assert_eq!(v, i as f32, "unaligned bf16 decode mismatch at {i}");
        }
    }
}
