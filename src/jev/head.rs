//! The 24-slot decision head: a linear projection of the final hidden state
//! with per-kind temperature calibration.

use std::path::Path;

use serde_json::Value;

use super::JevError;
use super::prompt::Kind;
use crate::safetensors::SafeTensorsDtype;
use crate::safetensors::reader::SafeTensorsFile;

/// Total number of verbalizer slots.
pub const NUM_SLOTS: usize = 24;

/// Number of score levels the head was trained on (the score slot range
/// `[2, 2 + SCORE_LEVELS)`); prompts, the head readout and the answer
/// mapping all use this one value.
pub const SCORE_LEVELS: usize = 6;

/// Slots of the noul range `[0, NOUL_SLOTS)` (no / yes).
const NOUL_SLOTS: usize = 2;
/// First score slot.
const SCORE_START: usize = NOUL_SLOTS;
/// First choice slot, right after the score range.
const CHOICE_START: usize = SCORE_START + SCORE_LEVELS;
const _: () = assert!(
    NUM_SLOTS - CHOICE_START == super::protocol::MAX_CHOICE_OPTIONS,
    "the choice slot range must hold exactly MAX_CHOICE_OPTIONS options"
);

/// First slot of a kind's range (noul `[0,2)`, score `[2,8)`, choice `[8,24)`
/// with the trained 6 score levels; all derived from [`SCORE_LEVELS`]).
pub fn slot_start(kind: Kind) -> usize {
    match kind {
        Kind::Noul => 0,
        Kind::Choice => CHOICE_START,
        Kind::Score => SCORE_START,
    }
}

/// Per-kind calibration temperatures.
#[derive(Clone, Copy, Debug)]
pub struct KindTemperatures {
    /// Temperature for noul questions.
    pub noul: f32,
    /// Temperature for choice questions.
    pub choice: f32,
    /// Temperature for score questions.
    pub score: f32,
}

impl KindTemperatures {
    fn get(&self, kind: Kind) -> f32 {
        match kind {
            Kind::Noul => self.noul,
            Kind::Choice => self.choice,
            Kind::Score => self.score,
        }
    }
}

/// Linear decision head over the final-norm hidden state.
#[derive(Clone, Debug)]
pub struct DecisionHead {
    weight: Vec<f32>,
    bias: Vec<f32>,
    hidden: usize,
    temps: KindTemperatures,
}

fn load_err(msg: impl Into<String>) -> JevError {
    JevError::Load(msg.into())
}

fn read_json(path: &Path) -> Result<Value, JevError> {
    let bytes = std::fs::read(path).map_err(|e| load_err(format!("{}: {e}", path.display())))?;
    serde_json::from_slice(&bytes).map_err(|e| load_err(format!("{}: {e}", path.display())))
}

fn f32_tensor(file: &SafeTensorsFile, name: &str, shape: &[usize]) -> Result<Vec<f32>, JevError> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| load_err(format!("head.safetensors: missing tensor {name}")))?;
    if info.shape != shape {
        return Err(load_err(format!(
            "head.safetensors: {name} has shape {:?}, expected {shape:?}",
            info.shape
        )));
    }
    if info.dtype != SafeTensorsDtype::F32 {
        return Err(load_err(format!(
            "head.safetensors: {name} has dtype {:?}, expected F32",
            info.dtype
        )));
    }
    let data = file
        .tensor_data(name)
        .ok_or_else(|| load_err(format!("head.safetensors: missing data for {name}")))?;
    if data.len() != shape.iter().product::<usize>() * 4 {
        return Err(load_err(format!(
            "head.safetensors: {name} is not F32 of the expected size"
        )));
    }
    Ok(data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn check_range(slots: &Value, kind: &str, want: [u64; 2]) -> Result<(), JevError> {
    let got = slots
        .pointer(&format!("/ranges/{kind}"))
        .and_then(Value::as_array)
        .map(|a| a.iter().map(Value::as_u64).collect::<Vec<_>>());
    if got != Some(vec![Some(want[0]), Some(want[1])]) {
        return Err(load_err(format!(
            "judge_config.json: slots.ranges.{kind} must be {want:?}"
        )));
    }
    Ok(())
}

/// The slot verbalizers this runtime's head layout assigns: `false`/`true`
/// (noul), `0`..`5` (score), `A`..`P` (choice).
fn expected_verbalizers() -> Vec<String> {
    ["false", "true"]
        .into_iter()
        .map(str::to_string)
        .chain((0..CHOICE_START - SCORE_START).map(|n| n.to_string()))
        .chain((0..NUM_SLOTS - CHOICE_START).map(|n| char::from(b'A' + n as u8).to_string()))
        .collect()
}

/// The `judge_config.json` fields that change the math or the file layout
/// must say what this runtime implements, or the load is refused (never a
/// silently different model): no logit softcap, an unmerged adapter in
/// `adapter/`, and the slot verbalizers of [`expected_verbalizers`]. An
/// absent or null field means the default this runtime implements.
fn check_layout(cfg: &Value, slots: &Value) -> Result<(), JevError> {
    match cfg.get("softcap") {
        None | Some(Value::Null) => {}
        Some(other) => {
            return Err(load_err(format!(
                "judge_config.json: softcap {other} is not supported (only null)"
            )));
        }
    }
    match cfg.get("weights_mode") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) if s == "unmerged" => {}
        Some(other) => {
            return Err(load_err(format!(
                "judge_config.json: weights_mode {other} is not supported (only \"unmerged\": \
                 the adapter is merged at load)"
            )));
        }
    }
    match cfg.get("adapter_subfolder") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) if s == "adapter" => {}
        Some(other) => {
            return Err(load_err(format!(
                "judge_config.json: adapter_subfolder {other} is not supported (only \"adapter\")"
            )));
        }
    }
    if let Some(v) = slots.get("verbalizers").filter(|v| !v.is_null()) {
        let got: Option<Vec<String>> = v
            .as_array()
            .and_then(|a| a.iter().map(|x| x.as_str().map(str::to_string)).collect());
        if got.as_ref() != Some(&expected_verbalizers()) {
            return Err(load_err(format!(
                "judge_config.json: slots.verbalizers must be {:?}",
                expected_verbalizers()
            )));
        }
    }
    Ok(())
}

impl DecisionHead {
    /// Load `head.safetensors`, `calibration.json` and `judge_config.json` from `dir`.
    pub fn load(dir: &Path) -> Result<Self, JevError> {
        let cfg = read_json(&dir.join("judge_config.json"))?;
        let slots = cfg
            .get("slots")
            .ok_or_else(|| load_err("judge_config.json: missing slots"))?;
        if slots.get("num_slots").and_then(Value::as_u64) != Some(NUM_SLOTS as u64) {
            return Err(load_err(format!(
                "judge_config.json: slots.num_slots must be {NUM_SLOTS}"
            )));
        }
        check_range(slots, "noul", [0, NOUL_SLOTS as u64])?;
        check_range(slots, "score", [SCORE_START as u64, CHOICE_START as u64])?;
        check_range(slots, "choice", [CHOICE_START as u64, NUM_SLOTS as u64])?;
        if slots.get("template_version").and_then(Value::as_str) != Some("bare-v1") {
            return Err(load_err(
                "judge_config.json: slots.template_version must be \"bare-v1\"",
            ));
        }
        check_layout(&cfg, slots)?;
        let hidden = cfg
            .get("hidden_size")
            .and_then(Value::as_u64)
            .ok_or_else(|| load_err("judge_config.json: missing hidden_size"))?
            as usize;

        let file = SafeTensorsFile::open(dir.join("head.safetensors"))
            .map_err(|e| load_err(format!("head.safetensors: {e}")))?;
        let w_shape = file
            .tensor_info("proj.weight")
            .map(|i| i.shape.clone())
            .ok_or_else(|| load_err("head.safetensors: missing tensor proj.weight"))?;
        if w_shape != [NUM_SLOTS, hidden] {
            return Err(load_err(format!(
                "judge_config.json: hidden_size {hidden} does not match proj.weight shape {w_shape:?}"
            )));
        }
        let weight = f32_tensor(&file, "proj.weight", &[NUM_SLOTS, hidden])?;
        let bias = f32_tensor(&file, "proj.bias", &[NUM_SLOTS])?;

        let cal = read_json(&dir.join("calibration.json"))?;
        let temp = |k: &str| -> Result<f32, JevError> {
            let t = cal
                .pointer(&format!("/per_kind/{k}"))
                .and_then(Value::as_f64)
                .ok_or_else(|| load_err(format!("calibration.json: missing per_kind.{k}")))?;
            // Checked as the f32 the head divides by: a tiny positive f64
            // that rounds to 0 (or overflows) is refused at load, not turned
            // into inf/NaN probabilities on every request.
            let t32 = t as f32;
            if !(t32.is_finite() && t32 > 0.0) {
                return Err(load_err(format!(
                    "calibration.json: per_kind.{k} must be positive"
                )));
            }
            Ok(t32)
        };
        let temps = KindTemperatures {
            noul: temp("noul")?,
            choice: temp("choice")?,
            score: temp("score")?,
        };
        Self::from_parts(weight, bias, hidden, temps)
    }

    /// Build a head from raw parts (`weight` is `[24 * hidden]` row-major).
    ///
    /// Fails with `JevError::Load` if the buffer sizes do not match.
    pub fn from_parts(
        weight: Vec<f32>,
        bias: Vec<f32>,
        hidden: usize,
        temps: KindTemperatures,
    ) -> Result<Self, JevError> {
        if weight.len() != NUM_SLOTS * hidden {
            return Err(load_err(format!(
                "head weight has {} elements, expected {NUM_SLOTS} * {hidden}",
                weight.len()
            )));
        }
        if bias.len() != NUM_SLOTS {
            return Err(load_err(format!(
                "head bias has {} elements, expected {NUM_SLOTS}",
                bias.len()
            )));
        }
        Ok(Self {
            weight,
            bias,
            hidden,
            temps,
        })
    }

    /// Hidden size the head expects.
    pub fn hidden_size(&self) -> usize {
        self.hidden
    }

    /// Softmax over the first `n_options` slots of `kind`, temperature-scaled.
    ///
    /// Returns an empty vector if `hidden` has the wrong length or the slot
    /// range would exceed 24 slots.
    pub fn probabilities(&self, kind: Kind, hidden: &[f32], n_options: usize) -> Vec<f64> {
        let start = slot_start(kind);
        if hidden.len() != self.hidden || n_options == 0 || start + n_options > NUM_SLOTS {
            return Vec::new();
        }
        let t = f64::from(self.temps.get(kind));
        let z: Vec<f64> = (start..start + n_options)
            .map(|s| {
                let row = &self.weight[s * self.hidden..(s + 1) * self.hidden];
                let dot: f64 = row
                    .iter()
                    .zip(hidden)
                    .map(|(&w, &h)| f64::from(w) * f64::from(h))
                    .sum();
                (dot + f64::from(self.bias[s])) / t
            })
            .collect();
        let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = z.iter().map(|&v| (v - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        exps.into_iter().map(|e| e / sum).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen35/hf_reference")
    }

    fn reference() -> Value {
        read_json(&fixture().join("reference.json")).unwrap()
    }

    fn vec_f64(v: &Value) -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    }

    #[test]
    fn head_matches_hf_reference_probs() {
        let head = DecisionHead::load(&fixture()).unwrap();
        let r = reference();
        let h: Vec<f32> = vec_f64(&r["merged_last_hidden"])
            .iter()
            .map(|&x| x as f32)
            .collect();
        assert_eq!(head.hidden_size(), h.len());
        for (kind, key, n) in [
            (Kind::Noul, "noul", 2),
            (Kind::Score, "score", 6),
            (Kind::Choice, "choice4", 4),
        ] {
            let want = vec_f64(&r["probs"][key]);
            let got = head.probabilities(kind, &h, n);
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-5, "{key}: {g} vs {w}");
            }
        }
    }

    /// Copy the fixture into a temp dir with a modified judge_config.
    fn load_modified(tag: &str, edit: impl Fn(&mut Value)) -> Result<DecisionHead, JevError> {
        let dir = std::env::temp_dir().join(format!("jev-head-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["head.safetensors", "calibration.json"] {
            std::fs::copy(fixture().join(f), dir.join(f)).unwrap();
        }
        let mut cfg = read_json(&fixture().join("judge_config.json")).unwrap();
        edit(&mut cfg);
        std::fs::write(dir.join("judge_config.json"), cfg.to_string()).unwrap();
        let res = DecisionHead::load(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        res
    }

    /// A null layout field (a Python exporter's unset field) means the
    /// default, like an absent one, for every such field alike.
    #[test]
    fn head_load_treats_null_layout_fields_as_defaults() {
        let head = load_modified("nulls", |c| {
            c["softcap"] = Value::Null;
            c["weights_mode"] = Value::Null;
            c["adapter_subfolder"] = Value::Null;
            c["slots"]["verbalizers"] = Value::Null;
        });
        assert!(head.is_ok(), "{:?}", head.err());
    }

    #[test]
    fn head_load_rejects_bad_judge_config() {
        type Case = (&'static str, &'static str, Box<dyn Fn(&mut Value)>);
        let cases: Vec<Case> = vec![
            (
                "num_slots",
                "num_slots",
                Box::new(|c| c["slots"]["num_slots"] = 23.into()),
            ),
            (
                "ranges",
                "ranges.score",
                Box::new(|c| c["slots"]["ranges"]["score"] = serde_json::json!([2, 7])),
            ),
            (
                "tv",
                "template_version",
                Box::new(|c| c["slots"]["template_version"] = "bare-v2".into()),
            ),
            (
                "hs",
                "hidden_size",
                Box::new(|c| c["hidden_size"] = 65.into()),
            ),
            (
                "softcap",
                "softcap",
                Box::new(|c| c["softcap"] = 30.0.into()),
            ),
            (
                "wm",
                "weights_mode",
                Box::new(|c| c["weights_mode"] = "merged".into()),
            ),
            (
                "sub",
                "adapter_subfolder",
                Box::new(|c| c["adapter_subfolder"] = "lora".into()),
            ),
            (
                "verb",
                "verbalizers",
                Box::new(|c| c["slots"]["verbalizers"][8] = "Z".into()),
            ),
        ];
        for (tag, field, edit) in cases {
            let err = load_modified(tag, edit).expect_err(tag);
            assert!(err.to_string().contains(field), "{tag}: {err}");
        }
    }

    #[test]
    fn from_parts_rejects_bad_sizes() {
        let t = KindTemperatures {
            noul: 1.0,
            choice: 1.0,
            score: 1.0,
        };
        assert!(DecisionHead::from_parts(vec![0.0; 24 * 4 - 1], vec![0.0; 24], 4, t).is_err());
        assert!(DecisionHead::from_parts(vec![0.0; 24 * 4], vec![0.0; 23], 4, t).is_err());
        assert!(DecisionHead::from_parts(vec![0.0; 24 * 4], vec![0.0; 24], 4, t).is_ok());
    }

    #[test]
    fn probabilities_wrong_hidden_len_is_empty() {
        let t = KindTemperatures {
            noul: 1.0,
            choice: 1.0,
            score: 1.0,
        };
        let head = DecisionHead::from_parts(vec![0.0; 24 * 4], vec![0.0; 24], 4, t).unwrap();
        assert!(head.probabilities(Kind::Noul, &[0.0; 3], 2).is_empty());
        assert_eq!(head.probabilities(Kind::Noul, &[0.0; 4], 2).len(), 2);
    }

    #[test]
    fn probabilities_bad_option_counts_are_empty() {
        let t = KindTemperatures {
            noul: 1.0,
            choice: 1.0,
            score: 1.0,
        };
        let head = DecisionHead::from_parts(vec![0.0; 24 * 4], vec![0.0; 24], 4, t).unwrap();
        let h = [0.0f32; 4];
        assert!(head.probabilities(Kind::Choice, &h, 0).is_empty());
        // Choice slots are [8, 24): 16 fit, 17 run past slot 23.
        assert_eq!(head.probabilities(Kind::Choice, &h, 16).len(), 16);
        assert!(head.probabilities(Kind::Choice, &h, 17).is_empty());
        assert!(head.probabilities(Kind::Score, &h, 23).is_empty());
    }

    /// Copy the fixture's head files into a temp dir, letting `edit` change
    /// calibration.json; `edit` returning false leaves the file out.
    fn load_with_calibration(edit: impl Fn(&mut Value) -> bool) -> Result<DecisionHead, JevError> {
        let dir = tempfile::tempdir().unwrap();
        for f in ["head.safetensors", "judge_config.json"] {
            std::fs::copy(fixture().join(f), dir.path().join(f)).unwrap();
        }
        let mut cal = read_json(&fixture().join("calibration.json")).unwrap();
        if edit(&mut cal) {
            std::fs::write(dir.path().join("calibration.json"), cal.to_string()).unwrap();
        }
        DecisionHead::load(dir.path())
    }

    #[test]
    fn non_f32_head_tensor_is_load_error() {
        // Rewrite one tensor's dtype in the header to I32: same 4-byte width,
        // so only the dtype check can catch it.
        let dir = tempfile::tempdir().unwrap();
        for f in ["calibration.json", "judge_config.json"] {
            std::fs::copy(fixture().join(f), dir.path().join(f)).unwrap();
        }
        let mut bytes = std::fs::read(fixture().join("head.safetensors")).unwrap();
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header = &mut bytes[8..8 + header_len];
        let at = header
            .windows(5)
            .position(|w| w == b"\"F32\"")
            .expect("fixture head has an F32 tensor");
        header[at + 1] = b'I';
        std::fs::write(dir.path().join("head.safetensors"), bytes).unwrap();
        let err = DecisionHead::load(dir.path()).expect_err("I32 head tensor");
        assert!(err.to_string().contains("expected F32"), "{err}");
    }

    #[test]
    fn missing_calibration_is_load_error() {
        let err = load_with_calibration(|_| false).expect_err("no calibration");
        assert!(err.to_string().contains("calibration.json"), "{err}");
    }

    #[test]
    fn non_positive_temperature_is_load_error() {
        for (kind, bad) in [
            ("noul", serde_json::json!(0.0)),
            ("choice", serde_json::json!(-1.5)),
            ("score", serde_json::json!("hot")),
        ] {
            let err = load_with_calibration(|c| {
                c["per_kind"][kind] = bad.clone();
                true
            })
            .expect_err(kind);
            let msg = err.to_string();
            assert!(
                msg.contains("calibration.json") && msg.contains(kind),
                "{kind}: {msg}"
            );
        }
    }
}
