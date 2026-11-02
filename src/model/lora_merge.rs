//! Load-time merge of PEFT LoRA adapters into base weights.
//!
//! [`PeftLora`] reads a PEFT adapter directory (`adapter_config.json` plus
//! `adapter_model.safetensors`) and [`LoraMergedSource`] wraps any
//! [`ModelSource`], folding `scale * B @ A` into each targeted weight as it is
//! loaded. Rounding follows PEFT's `merge_and_unload` on a half-precision
//! base with an f32 adapter: the delta stays in f32 and is added to the
//! widened base weight, rounding once (`W = round(f32(W) + scale * B @ A)`).
//! This was verified against PEFT 0.21.2 on the Qwen3.5 fixture; rounding the
//! delta to bf16 first gives a measurably different model.
//!
//! Internal 2-D `Linear.weight` tensors are shaped `[in, out]` but carry the
//! HF `[out, in]` row-major bytes unchanged, so element `(o, i)` of the delta
//! lands at byte index `o * in + i`.

use std::collections::HashMap;
use std::path::Path;

use half::{bf16, f16};

use crate::safetensors::reader::{bf16_to_f32, f16_to_f32};
use crate::safetensors::{SafeTensorsDtype, SafeTensorsFile, hf_to_internal};
use crate::tensor::{DType, Tensor};

use super::Architecture;
use super::config::ModelConfig;
use super::error::{ModelError, ModelResult};
use super::loader::ModelSource;

const KEY_PREFIX: &str = "base_model.model.";

/// One adapter pair: `A` is `[r, in]`, `B` is `[out, r]`, both row-major f32.
struct LoraPair {
    a: Vec<f32>,
    b: Vec<f32>,
    r: usize,
    in_dim: usize,
    out_dim: usize,
}

/// A parsed PEFT LoRA adapter, keyed by internal tensor name.
pub struct PeftLora {
    pairs: HashMap<String, LoraPair>,
    scale: f32,
}

fn cfg_err(msg: impl Into<String>) -> ModelError {
    ModelError::ConfigError(format!("lora: {}", msg.into()))
}

fn read_f32(data: &[u8], dtype: SafeTensorsDtype, key: &str) -> ModelResult<Vec<f32>> {
    match dtype {
        SafeTensorsDtype::F32 => Ok(data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        SafeTensorsDtype::BF16 => Ok(bf16_to_f32(data)),
        SafeTensorsDtype::F16 => Ok(f16_to_f32(data)),
        other => Err(cfg_err(format!(
            "adapter tensor {key} has unsupported dtype {other:?}"
        ))),
    }
}

impl PeftLora {
    /// Load an adapter directory for a model of the given architecture.
    ///
    /// Rejects DoRA, rsLoRA, per-module rank/alpha patterns, adapter biases,
    /// and any adapter key that does not map to an internal tensor.
    pub fn load(adapter_dir: &Path, architecture: Architecture) -> ModelResult<Self> {
        let cfg_path = adapter_dir.join("adapter_config.json");
        let cfg_text = std::fs::read_to_string(&cfg_path)?;
        let cfg: serde_json::Value = serde_json::from_str(&cfg_text)
            .map_err(|e| cfg_err(format!("invalid adapter_config.json: {e}")))?;

        if cfg
            .get("use_dora")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            return Err(cfg_err("use_dora is not supported"));
        }
        if cfg
            .get("use_rslora")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            return Err(cfg_err("use_rslora is not supported"));
        }
        for field in ["rank_pattern", "alpha_pattern"] {
            let non_empty = match cfg.get(field) {
                None | Some(serde_json::Value::Null) => false,
                Some(serde_json::Value::Object(m)) => !m.is_empty(),
                Some(_) => true,
            };
            if non_empty {
                return Err(cfg_err(format!("{field} is not supported")));
            }
        }
        if let Some(bias) = cfg.get("bias").and_then(|v| v.as_str())
            && bias != "none"
        {
            return Err(cfg_err(format!("bias \"{bias}\" is not supported")));
        }
        let r = cfg
            .get("r")
            .and_then(|v| v.as_u64())
            .filter(|r| *r > 0)
            .ok_or_else(|| cfg_err("adapter_config.json is missing a positive `r`"))?
            as usize;
        let alpha = cfg
            .get("lora_alpha")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| cfg_err("adapter_config.json is missing `lora_alpha`"))?;
        let scale = (alpha / r as f64) as f32;

        let st = SafeTensorsFile::open(adapter_dir.join("adapter_model.safetensors"))
            .map_err(|e| cfg_err(format!("cannot open adapter_model.safetensors: {e}")))?;

        let mut a_raw: HashMap<String, (Vec<f32>, Vec<usize>)> = HashMap::new();
        let mut b_raw: HashMap<String, (Vec<f32>, Vec<usize>)> = HashMap::new();
        let mut names: Vec<&str> = st.tensor_names().collect();
        names.sort_unstable();
        for key in names {
            let (is_a, hf_name) = parse_key(key)?;
            let internal = hf_to_internal(&hf_name, architecture).ok_or_else(|| {
                cfg_err(format!(
                    "adapter key {key} (base tensor {hf_name}) maps to no internal tensor"
                ))
            })?;
            let info = st
                .tensor_info(key)
                .ok_or_else(|| cfg_err(format!("adapter tensor {key} has no header entry")))?;
            let data = st
                .tensor_data(key)
                .ok_or_else(|| cfg_err(format!("adapter tensor {key} data is out of bounds")))?;
            if info.shape.len() != 2 {
                return Err(cfg_err(format!(
                    "adapter tensor {key} must be 2-D, got {:?}",
                    info.shape
                )));
            }
            let values = read_f32(data, info.dtype, key)?;
            let slot = if is_a { &mut a_raw } else { &mut b_raw };
            if slot
                .insert(internal, (values, info.shape.clone()))
                .is_some()
            {
                return Err(cfg_err(format!("duplicate adapter entry for {key}")));
            }
        }

        let mut pairs = HashMap::new();
        for (name, (a, a_shape)) in a_raw {
            let (b, b_shape) = b_raw
                .remove(&name)
                .ok_or_else(|| cfg_err(format!("{name}: lora_A has no matching lora_B")))?;
            if a_shape[0] != r || b_shape[1] != r {
                return Err(cfg_err(format!(
                    "{name}: rank mismatch, config r={r}, A {a_shape:?}, B {b_shape:?} \
                     (rank_pattern is not supported)"
                )));
            }
            pairs.insert(
                name,
                LoraPair {
                    a,
                    b,
                    r,
                    in_dim: a_shape[1],
                    out_dim: b_shape[0],
                },
            );
        }
        if let Some(name) = b_raw.keys().next() {
            return Err(cfg_err(format!("{name}: lora_B has no matching lora_A")));
        }

        Ok(Self { pairs, scale })
    }

    /// Number of target tensors this adapter merges into.
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// True when the adapter targets no tensors.
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// `lora_alpha / r`.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Whether the adapter targets this internal tensor name.
    pub fn targets(&self, internal_name: &str) -> bool {
        self.pairs.contains_key(internal_name)
    }

    /// Internal names of every targeted tensor.
    pub fn target_names(&self) -> impl Iterator<Item = &str> {
        self.pairs.keys().map(String::as_str)
    }

    /// Merge the adapter into `base` if `name` is targeted; otherwise return
    /// `base` unchanged.
    fn merge(&self, name: &str, base: Tensor) -> ModelResult<Tensor> {
        match self.pairs.get(name) {
            Some(pair) => merge_pair(name, base, pair, self.scale),
            None => Ok(base),
        }
    }
}

/// Split `base_model.model.<hf>.lora_{A,B}.weight` into (is_a, `<hf>.weight`).
fn parse_key(key: &str) -> ModelResult<(bool, String)> {
    let rest = key
        .strip_prefix(KEY_PREFIX)
        .ok_or_else(|| cfg_err(format!("adapter key {key} lacks the {KEY_PREFIX} prefix")))?;
    let (module, is_a) = if let Some(m) = rest.strip_suffix(".lora_A.weight") {
        (m, true)
    } else if let Some(m) = rest.strip_suffix(".lora_B.weight") {
        (m, false)
    } else {
        return Err(cfg_err(format!(
            "adapter key {key} is not a lora_A/lora_B weight"
        )));
    };
    Ok((is_a, format!("{module}.weight")))
}

fn merge_pair(name: &str, base: Tensor, pair: &LoraPair, scale: f32) -> ModelResult<Tensor> {
    // Internal shape is [in, out]; the bytes are HF [out, in] row-major.
    let expected = vec![pair.in_dim, pair.out_dim];
    if base.shape() != expected.as_slice() {
        return Err(ModelError::TensorShapeMismatch {
            name: name.to_string(),
            expected,
            got: base.shape().to_vec(),
        });
    }
    let dtype = base.dtype();
    let shape = base.shape().to_vec();
    let LoraPair {
        a,
        b,
        r,
        in_dim,
        out_dim,
    } = pair;

    // delta[o * in + i] = scale * sum_k B[o,k] * A[k,i]
    let mut delta = vec![0f32; in_dim * out_dim];
    for o in 0..*out_dim {
        let row = &mut delta[o * in_dim..(o + 1) * in_dim];
        for k in 0..*r {
            let bk = b[o * r + k];
            let a_row = &a[k * in_dim..(k + 1) * in_dim];
            for (d, av) in row.iter_mut().zip(a_row) {
                *d += bk * av;
            }
        }
    }

    let data = base.data();
    let mut out = Vec::with_capacity(data.len());
    match dtype {
        DType::BF16 => {
            for (c, d) in data.as_chunks::<2>().0.iter().zip(&delta) {
                let w = bf16::from_le_bytes(*c).to_f32();
                let dl = scale * d;
                out.extend_from_slice(&bf16::from_f32(w + dl).to_le_bytes());
            }
        }
        DType::F16 => {
            for (c, d) in data.as_chunks::<2>().0.iter().zip(&delta) {
                let w = f16::from_le_bytes(*c).to_f32();
                let dl = scale * d;
                out.extend_from_slice(&f16::from_f32(w + dl).to_le_bytes());
            }
        }
        DType::F32 => {
            for (c, d) in data.as_chunks::<4>().0.iter().zip(&delta) {
                let w = f32::from_le_bytes(*c);
                out.extend_from_slice(&(w + scale * d).to_le_bytes());
            }
        }
        other => {
            return Err(cfg_err(format!(
                "{name}: cannot merge into base dtype {other:?}"
            )));
        }
    }
    if out.len() != data.len() {
        return Err(cfg_err(format!(
            "{name}: base tensor byte length is ragged"
        )));
    }
    let mut merged = Tensor::new(out, shape, dtype)?;
    merged.set_name(name);
    Ok(merged)
}

/// A [`ModelSource`] that merges a [`PeftLora`] into every targeted tensor
/// served by `inner`.
pub struct LoraMergedSource<'a> {
    pub inner: &'a dyn ModelSource,
    pub lora: &'a PeftLora,
    // `config_mut` needs an owned config: `inner` is only borrowed shared.
    config: ModelConfig,
}

impl<'a> LoraMergedSource<'a> {
    /// Wrap `inner`, verifying every adapter target exists in it.
    pub fn new(inner: &'a dyn ModelSource, lora: &'a PeftLora) -> ModelResult<Self> {
        for name in lora.target_names() {
            if inner.try_load_tensor(name)?.is_none() {
                return Err(ModelError::MissingTensor(format!(
                    "adapter targets {name}, which the base model does not have"
                )));
            }
        }
        Ok(Self {
            inner,
            lora,
            config: inner.config().clone(),
        })
    }
}

impl ModelSource for LoraMergedSource<'_> {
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
        let base = self.inner.load_tensor(name)?;
        self.lora.merge(name, base)
    }

    fn try_load_tensor(&self, name: &str) -> ModelResult<Option<Tensor>> {
        match self.inner.try_load_tensor(name)? {
            Some(base) => Ok(Some(self.lora.merge(name, base)?)),
            None => Ok(None),
        }
    }

    fn streaming_config(&self) -> &super::streaming::StreamingConfig {
        self.inner.streaming_config()
    }

    fn expert_store(&self) -> Option<std::sync::Arc<super::streaming::ExpertStore>> {
        self.inner.expert_store()
    }

    fn try_tensor_spec(&self, name: &str) -> Option<super::streaming::TensorSpec> {
        // A lazy spec would bypass the merge; refuse it for targeted tensors.
        if self.lora.targets(name) {
            return None;
        }
        self.inner.try_tensor_spec(name)
    }

    fn try_per_expert_spec(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        proj: super::streaming::ExpertProj,
    ) -> Option<super::streaming::TensorSpec> {
        self.inner.try_per_expert_spec(layer_idx, expert_idx, proj)
    }

    fn gguf(&self) -> Option<std::sync::Arc<crate::gguf::GgufFile>> {
        self.inner.gguf()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::reader::write_test_safetensors;

    fn bf(v: f32) -> [u8; 2] {
        bf16::from_f32(v).to_le_bytes()
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn write_adapter(dir: &Path, config: &str, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
        let owned: Vec<(&str, Vec<usize>, SafeTensorsDtype, Vec<u8>)> = tensors
            .iter()
            .map(|(n, s, v)| (*n, s.clone(), SafeTensorsDtype::F32, f32_bytes(v)))
            .collect();
        write_test_safetensors(dir, &owned);
        std::fs::rename(
            dir.join("model.safetensors"),
            dir.join("adapter_model.safetensors"),
        )
        .unwrap();
        std::fs::write(dir.join("adapter_config.json"), config).unwrap();
    }

    const Q_A: &str = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight";
    const Q_B: &str = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight";

    fn cfg(extra: &str) -> String {
        format!(r#"{{"r":1,"lora_alpha":2,"bias":"none"{extra}}}"#)
    }

    fn simple_adapter(dir: &Path, extra: &str) {
        write_adapter(
            dir,
            &cfg(extra),
            &[
                (Q_A, vec![1, 3], vec![0.5, -1.25, 2.0]),
                (Q_B, vec![2, 1], vec![0.75, -0.3]),
            ],
        );
    }

    struct Mock {
        config: ModelConfig,
        w: Tensor,
    }

    impl ModelSource for Mock {
        fn config(&self) -> &ModelConfig {
            &self.config
        }
        fn config_mut(&mut self) -> &mut ModelConfig {
            &mut self.config
        }
        fn architecture(&self) -> Architecture {
            Architecture::Qwen35
        }
        fn load_tensor(&self, name: &str) -> ModelResult<Tensor> {
            self.try_load_tensor(name)?
                .ok_or_else(|| ModelError::MissingTensor(name.to_string()))
        }
        fn try_load_tensor(&self, name: &str) -> ModelResult<Option<Tensor>> {
            if name == "blk.0.attn_q.weight" {
                Ok(Some(self.w.clone()))
            } else {
                Ok(None)
            }
        }
    }

    #[test]
    fn merge_matches_peft_bf16_rounding() {
        let dir = tempfile::tempdir().unwrap();
        simple_adapter(dir.path(), "");
        let lora = PeftLora::load(dir.path(), Architecture::Qwen35).unwrap();
        assert_eq!(lora.len(), 1);
        assert_eq!(lora.scale(), 2.0);

        // HF [out=2, in=3] bytes, internal shape [in=3, out=2].
        let w = [0.1f32, -0.2, 0.3, 0.4, -0.5, 0.6];
        let bytes: Vec<u8> = w.iter().flat_map(|v| bf(*v)).collect();
        let base = Tensor::new(bytes, vec![3, 2], DType::BF16).unwrap();
        let src = Mock {
            config: ModelConfig::default(),
            w: base,
        };
        let merged_src = LoraMergedSource::new(&src, &lora).unwrap();
        let got = merged_src.load_tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(got.shape(), &[3, 2]);
        assert_eq!(got.dtype(), DType::BF16);
        let got = bf16_to_f32(got.data());

        let a = [0.5f32, -1.25, 2.0];
        let b = [0.75f32, -0.3];
        for o in 0..2 {
            for i in 0..3 {
                let w0 = bf16::from_f32(w[o * 3 + i]).to_f32();
                // PEFT adds the f32 delta to the widened bf16 weight, rounding once.
                let delta = 2.0 * (b[o] * a[i]);
                let want = bf16::from_f32(w0 + delta).to_f32();
                assert_eq!(got[o * 3 + i], want, "element ({o},{i})");
            }
        }
        // Untargeted tensors pass through; missing ones stay None.
        assert!(
            merged_src
                .try_load_tensor("blk.0.attn_k.weight")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn load_rejects_dora_rslora_and_patterns() {
        for (extra, field) in [
            (r#","use_dora":true"#, "use_dora"),
            (r#","use_rslora":true"#, "use_rslora"),
            (r#","rank_pattern":{"q_proj":2}"#, "rank_pattern"),
            (r#","alpha_pattern":{"q_proj":2}"#, "alpha_pattern"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            simple_adapter(dir.path(), extra);
            let err = PeftLora::load(dir.path(), Architecture::Qwen35)
                .err()
                .unwrap_or_else(|| panic!("{field} must be rejected"));
            assert!(err.to_string().contains(field), "{err}");
        }
    }

    #[test]
    fn unknown_target_name_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        write_adapter(
            dir.path(),
            &cfg(""),
            &[
                (
                    "base_model.model.model.layers.0.bogus_proj.lora_A.weight",
                    vec![1, 3],
                    vec![1.0; 3],
                ),
                (
                    "base_model.model.model.layers.0.bogus_proj.lora_B.weight",
                    vec![2, 1],
                    vec![1.0; 2],
                ),
            ],
        );
        assert!(PeftLora::load(dir.path(), Architecture::Qwen35).is_err());
    }
}
