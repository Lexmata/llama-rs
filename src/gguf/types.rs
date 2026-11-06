//! GGUF parsed data types

use super::constants::GgmlType;
use std::collections::HashMap;

/// Metadata value variants
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(MetadataArray),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

/// Array of metadata values
#[derive(Debug, Clone, PartialEq)]
pub struct MetadataArray {
    pub values: Vec<MetadataValue>,
}

/// Information about a tensor in the GGUF file
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub n_dims: u32,
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    pub offset: u64,
    /// Index into the owning `GgufFile`'s internal shard list. `0` for an
    /// ordinary single-file GGUF.
    pub shard: u32,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }

    pub fn data_size(&self) -> usize {
        let n_elements = self.n_elements() as usize;
        let block_size = self.dtype.block_size();
        let type_size = self.dtype.type_size();
        (n_elements / block_size) * type_size
    }
}

/// Parsed GGUF header information
#[derive(Debug)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
}

/// Complete parsed GGUF file
#[derive(Debug)]
pub struct GgufData {
    pub header: GgufHeader,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: u64,
}

impl GgufData {
    pub fn get_string(&self, key: &str) -> Option<&str> {
        match self.metadata.get(key)? {
            MetadataValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn get_u16(&self, key: &str) -> Option<u16> {
        match self.metadata.get(key)? {
            MetadataValue::Uint16(v) => Some(*v),
            _ => None,
        }
    }

    /// An integer value of any width or signedness (writers differ on
    /// the type they store an enum-like key as).
    pub fn get_integer(&self, key: &str) -> Option<i64> {
        match self.metadata.get(key)? {
            MetadataValue::Uint8(v) => Some(i64::from(*v)),
            MetadataValue::Int8(v) => Some(i64::from(*v)),
            MetadataValue::Uint16(v) => Some(i64::from(*v)),
            MetadataValue::Int16(v) => Some(i64::from(*v)),
            MetadataValue::Uint32(v) => Some(i64::from(*v)),
            MetadataValue::Int32(v) => Some(i64::from(*v)),
            MetadataValue::Uint64(v) => i64::try_from(*v).ok(),
            MetadataValue::Int64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        match self.metadata.get(key)? {
            MetadataValue::Uint32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        match self.metadata.get(key)? {
            MetadataValue::Uint64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        match self.metadata.get(key)? {
            MetadataValue::Float32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.metadata.get(key)? {
            MetadataValue::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn get_tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Resolve a tensor by canonical (bare) name, also accepting the
    /// `.weight` suffix. The V4.1 reader's canonical names are
    /// bare (`blk.0.attn_q_a`) against the apetersson pack, while some
    /// V4.1 GGUFs store `blk.0.attn_q_a.weight`; both
    /// must load. When both forms resolve to distinct tensors the bare
    /// name takes precedence (a warning is logged). Returns the resolved
    /// name and its info.
    ///
    /// Removal condition: drop the `.weight` fallback once every supported
    /// pack stores canonical bare names.
    pub fn get_tensor_resolved(&self, name: &str) -> Option<(&str, &TensorInfo)> {
        let bare = self.get_tensor(name);
        let suffixed = self.get_tensor(&format!("{name}.weight"));
        if let (Some(b), Some(s)) = (bare, suffixed) {
            tracing::warn!(
                bare = %b.name,
                suffixed = %s.name,
                "both bare and .weight tensors exist; preferring the bare name"
            );
        }
        if let Some(t) = bare {
            return Some((t.name.as_str(), t));
        }
        suffixed.map(|t| (t.name.as_str(), t))
    }

    /// Duplicate every `<from>.<suffix>` metadata key under
    /// `<to>.<suffix>`, so a packer using the V4.1 key namespace
    /// (`deepseek41.*`) is readable by the V4 reader (`deepseek4.*`).
    /// Existing `<to>` keys win; a conflicting existing value logs a
    /// warning. Returns the number of keys added.
    ///
    /// Removal condition: delete once V4.1 packs emit the `deepseek4.*`
    /// namespace natively.
    pub fn alias_key_prefix(&mut self, from: &str, to: &str) -> usize {
        let from_dot = format!("{from}.");
        let to_dot = format!("{to}.");
        let additions: Vec<(String, MetadataValue)> = self
            .metadata
            .iter()
            .filter_map(|(k, v)| {
                let suffix = k.strip_prefix(&from_dot)?;
                let new_key = format!("{to_dot}{suffix}");
                match self.metadata.get(&new_key) {
                    None => Some((new_key, v.clone())),
                    Some(existing) if existing != v => {
                        tracing::warn!(
                            key = %new_key,
                            from = %from,
                            to = %to,
                            "alias key conflict: existing target value differs; keeping existing"
                        );
                        None
                    }
                    Some(_) => None,
                }
            })
            .collect();
        let n = additions.len();
        for (k, v) in additions {
            self.metadata.insert(k, v);
        }
        n
    }

    /// Shared scalar-or-array skeleton for the `*_array` getters: a scalar
    /// that `f` accepts wraps to a single-element vector, an array maps
    /// element-wise (bailing to `None` on the first rejection), and
    /// anything else yields `None`.
    fn get_scalar_array<T>(
        &self,
        key: &str,
        f: impl Fn(&MetadataValue) -> Option<T>,
    ) -> Option<Vec<T>> {
        match self.metadata.get(key)? {
            MetadataValue::Array(arr) => {
                let mut out = Vec::with_capacity(arr.values.len());
                for v in &arr.values {
                    out.push(f(v)?);
                }
                Some(out)
            }
            v => Some(vec![f(v)?]),
        }
    }

    /// Read a metadata value as a list of `u32`.
    ///
    /// Handles both a UINT32 array (per-layer values such as Gemma 4's
    /// `head_count_kv`, which is `[8, 8, 8, 8, 8, 1, ...]`) and a scalar UINT32
    /// (returned as a single-element vector). Returns `None` if the key is
    /// absent or holds a non-integer value. Scalar position accepts
    /// UINT32 only (no `as`-truncation of wider ints: a scalar Uint64 is
    /// a wrong-typed key, not a value); array elements keep the historic
    /// Uint64/Int32 coercions.
    pub fn get_u32_array(&self, key: &str) -> Option<Vec<u32>> {
        match self.metadata.get(key)? {
            MetadataValue::Uint32(v) => Some(vec![*v]),
            MetadataValue::Array(arr) => {
                let mut out = Vec::with_capacity(arr.values.len());
                for v in &arr.values {
                    match v {
                        MetadataValue::Uint32(x) => out.push(*x),
                        MetadataValue::Uint64(x) => out.push(*x as u32),
                        MetadataValue::Int32(x) => out.push(*x as u32),
                        _ => return None,
                    }
                }
                Some(out)
            }
            _ => None,
        }
    }

    /// Read a metadata value as a list of `u64`.
    ///
    /// Like [`get_u32_array`](Self::get_u32_array) but widening instead of
    /// truncating: a UINT32 array widens element-wise and is returned as
    /// `u64`. PLE stores its per-head row ranges as uint64 and validates
    /// them against `INT32_MAX` before narrowing, so the truncating `u32`
    /// getter cannot be used
    /// there. Returns `None` if the key is absent or holds a non-integer
    /// value.
    pub fn get_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        match self.metadata.get(key)? {
            MetadataValue::Uint32(v) => Some(vec![u64::from(*v)]),
            MetadataValue::Uint64(v) => Some(vec![*v]),
            MetadataValue::Array(arr) => {
                let mut out = Vec::with_capacity(arr.values.len());
                for v in &arr.values {
                    match v {
                        MetadataValue::Uint32(x) => out.push(u64::from(*x)),
                        MetadataValue::Uint64(x) => out.push(*x),
                        _ => return None,
                    }
                }
                Some(out)
            }
            _ => None,
        }
    }

    /// Read a scalar float metadata value, tolerating the string form.
    ///
    /// Unsloth's DeepSeek-V4-Flash GGUF stores several float keys
    /// (`rope.freq_base`, `expert_weights_scale`,
    /// `attention.compress_rope_freq_base`, `hyper_connection.epsilon`,
    /// `attention.layer_norm_rms_epsilon`) as strings ("160000.0") rather
    /// than F32. Returns `None` when the key is absent, holds a
    /// non-float/non-string value, or holds an unparseable string.
    pub fn get_f32_lossy(&self, key: &str) -> Option<f32> {
        match self.metadata.get(key)? {
            MetadataValue::Float32(v) => Some(*v),
            MetadataValue::String(s) => s.parse::<f32>().ok(),
            _ => None,
        }
    }

    /// Read a metadata value as a list of `f32`.
    ///
    /// Handles both an F32 array (per-layer values such as DeepSeek V4's
    /// `swiglu_clamp_exp`, one entry per layer) and a scalar F32
    /// (returned as a single-element vector). Returns `None` if the key is
    /// absent or holds a non-float value. No `with_capacity`: the array
    /// length comes straight from the file, so reserve nothing up front.
    pub fn get_f32_array(&self, key: &str) -> Option<Vec<f32>> {
        self.get_scalar_array(key, |v| match v {
            MetadataValue::Float32(x) => Some(*x),
            _ => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data_with(key: &str, value: MetadataValue) -> GgufData {
        let mut metadata = HashMap::new();
        metadata.insert(key.to_string(), value);
        GgufData {
            header: GgufHeader {
                version: 3,
                tensor_count: 0,
                metadata_kv_count: 1,
            },
            metadata,
            tensors: vec![],
            data_offset: 0,
        }
    }

    fn data_with_tensor(name: &str) -> GgufData {
        let mut d = data_with("x", MetadataValue::Uint32(0));
        d.tensors.push(TensorInfo {
            name: name.to_string(),
            n_dims: 1,
            dims: vec![4],
            dtype: GgmlType::F32,
            offset: 0,
            shard: 0,
        });
        d
    }

    /// The V4.1 reader's canonical names are bare, while some GGUFs store
    /// `*.weight`; resolution must find both.
    #[test]
    fn get_tensor_resolved_accepts_bare_and_weight_suffix() {
        let bare = data_with_tensor("blk.0.attn_q_a");
        assert_eq!(
            bare.get_tensor_resolved("blk.0.attn_q_a").map(|(n, _)| n),
            Some("blk.0.attn_q_a")
        );

        let suffixed = data_with_tensor("blk.0.attn_q_a.weight");
        assert_eq!(
            suffixed
                .get_tensor_resolved("blk.0.attn_q_a")
                .map(|(n, _)| n),
            Some("blk.0.attn_q_a.weight")
        );
        assert!(suffixed.get_tensor_resolved("blk.0.attn_kv").is_none());
    }

    /// The `deepseek41` namespace must be mirrored under `deepseek4` so
    /// the V4 parsers read V4.1 GGUFs; existing target keys win.
    #[test]
    fn alias_key_prefix_mirrors_only_absent_keys() {
        let mut d = data_with("deepseek41.block_count", MetadataValue::Uint32(40));
        d.metadata.insert(
            "deepseek4.embedding_length".to_string(),
            MetadataValue::Uint32(1),
        );
        d.metadata.insert(
            "deepseek41.embedding_length".to_string(),
            MetadataValue::Uint32(5120),
        );
        let n = d.alias_key_prefix("deepseek41", "deepseek4");

        assert_eq!(n, 1, "only the absent key is added");
        assert_eq!(d.get_u32("deepseek4.block_count"), Some(40));
        assert_eq!(
            d.get_u32("deepseek4.embedding_length"),
            Some(1),
            "existing target key is not overwritten"
        );
    }

    #[test]
    fn test_get_u32_array_reads_per_layer_array() {
        // Gemma 4 stores `head_count_kv` as a per-layer UINT32 array (e.g. 8 for
        // sliding layers, 1 for global). The scalar getter returns None for it,
        // so a dedicated array getter is required.
        let arr = MetadataValue::Array(MetadataArray {
            values: vec![
                MetadataValue::Uint32(8),
                MetadataValue::Uint32(8),
                MetadataValue::Uint32(1),
            ],
        });
        let d = data_with("gemma4.attention.head_count_kv", arr);

        assert_eq!(
            d.get_u32_array("gemma4.attention.head_count_kv"),
            Some(vec![8, 8, 1])
        );
        // The scalar getter must not silently misread an array.
        assert_eq!(d.get_u32("gemma4.attention.head_count_kv"), None);
        assert_eq!(d.get_u32_array("missing"), None);
    }

    #[test]
    fn test_get_u32_array_wraps_scalar() {
        let d = data_with("k", MetadataValue::Uint32(7));
        assert_eq!(d.get_u32_array("k"), Some(vec![7]));
        // Scalar position is UINT32-only: wider ints do not coerce (a
        // scalar Uint64 is a wrong-typed key, not a value).
        let w = data_with("k", MetadataValue::Uint64(7));
        assert_eq!(w.get_u32_array("k"), None);
    }

    /// PLE stores its head ranges as uint64, and the parser validates them
    /// before narrowing. A widening getter keeps that order possible; the u32
    /// getter would truncate first.
    #[test]
    fn test_get_u64_array_widens_without_truncation() {
        let arr = MetadataValue::Array(MetadataArray {
            values: vec![
                MetadataValue::Uint64(0),
                MetadataValue::Uint64((i32::MAX as u64) + 5),
            ],
        });
        let d = data_with("qwen4exp.ple.head_offsets", arr);
        assert_eq!(
            d.get_u64_array("qwen4exp.ple.head_offsets"),
            Some(vec![0, (i32::MAX as u64) + 5])
        );
        // A uint32 array widens too, so a narrower writer still loads.
        let u32s = data_with(
            "k",
            MetadataValue::Array(MetadataArray {
                values: vec![MetadataValue::Uint32(3), MetadataValue::Uint32(4)],
            }),
        );
        assert_eq!(u32s.get_u64_array("k"), Some(vec![3, 4]));
        // A scalar Uint64 wraps; wrong types and mixed arrays fail.
        assert_eq!(
            data_with("k", MetadataValue::Uint64(9)).get_u64_array("k"),
            Some(vec![9])
        );
        assert_eq!(
            data_with("k", MetadataValue::String("x".into())).get_u64_array("k"),
            None
        );
        let mixed = MetadataValue::Array(MetadataArray {
            values: vec![MetadataValue::Uint64(1), MetadataValue::Float32(2.0)],
        });
        assert_eq!(data_with("k", mixed).get_u64_array("k"), None);
        assert_eq!(d.get_u64_array("missing"), None);
    }

    #[test]
    fn test_get_f32_array_reads_per_layer_array() {
        // DeepSeek V4 stores `swiglu_clamp_exp` as a per-layer F32 array
        // (one entry per layer). The scalar getter returns None for it, so
        // a dedicated array getter is required.
        let arr = MetadataValue::Array(MetadataArray {
            values: vec![MetadataValue::Float32(10.0), MetadataValue::Float32(10.0)],
        });
        let d = data_with("deepseek4.swiglu_clamp_exp", arr);

        assert_eq!(
            d.get_f32_array("deepseek4.swiglu_clamp_exp"),
            Some(vec![10.0, 10.0])
        );
        // A scalar F32 wraps to a single-element vector.
        let s = data_with("k", MetadataValue::Float32(1.5));
        assert_eq!(s.get_f32_array("k"), Some(vec![1.5]));
        // Wrong-typed entries fail rather than coerce.
        let bad = MetadataValue::Array(MetadataArray {
            values: vec![MetadataValue::Uint32(10)],
        });
        let d2 = data_with("k", bad);
        assert_eq!(d2.get_f32_array("k"), None);
        assert_eq!(d.get_f32_array("missing"), None);
        // Scalar wrong types fail; mixed arrays fail on the first
        // non-float; empty arrays yield empty (callers decide whether
        // empty is valid — the clamp parser rejects it).
        let su = data_with("k", MetadataValue::Uint32(10));
        assert_eq!(su.get_f32_array("k"), None);
        let mixed = MetadataValue::Array(MetadataArray {
            values: vec![MetadataValue::Float32(1.0), MetadataValue::Uint32(2)],
        });
        assert_eq!(data_with("k", mixed).get_f32_array("k"), None);
        let empty = MetadataValue::Array(MetadataArray { values: vec![] });
        assert_eq!(data_with("k", empty).get_f32_array("k"), Some(vec![]));
    }

    #[test]
    fn test_get_u16_reads_uint16() {
        let d = data_with("split.count", MetadataValue::Uint16(5));
        assert_eq!(d.get_u16("split.count"), Some(5));
        assert_eq!(d.get_u16("missing"), None);
        // Wrong variant must not be silently coerced.
        let d2 = data_with("split.count", MetadataValue::Uint32(5));
        assert_eq!(d2.get_u16("split.count"), None);
    }

    #[test]
    fn test_get_f32_lossy_reads_float_and_string() {
        // Native F32 passes through.
        let d = data_with("k", MetadataValue::Float32(1.5));
        assert_eq!(d.get_f32_lossy("k"), Some(1.5));
        // Unsloth string form ("160000.0") parses.
        let s = data_with(
            "deepseek4.attention.compress_rope_freq_base",
            MetadataValue::String("160000.0".to_string()),
        );
        assert_eq!(
            s.get_f32_lossy("deepseek4.attention.compress_rope_freq_base"),
            Some(160000.0)
        );
        // Unparseable strings and wrong types yield None, never a default.
        let bad = data_with("k", MetadataValue::String("abc".to_string()));
        assert_eq!(bad.get_f32_lossy("k"), None);
        let u = data_with("k", MetadataValue::Uint32(3));
        assert_eq!(u.get_f32_lossy("k"), None);
        assert_eq!(d.get_f32_lossy("missing"), None);
    }
}
