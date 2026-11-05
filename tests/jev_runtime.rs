//! `JevRuntime` end-to-end on the tiny Qwen3.5 + PEFT + head fixture (CPU).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use llama_rs::Tokenizer;
use llama_rs::backend::cpu::CpuBackend;
use llama_rs::jev::head::DecisionHead;
use llama_rs::jev::prompt::{Kind, encode_prompt, render_question, render_state};
use llama_rs::jev::protocol::{SystemOneRequest, parse_request};
use llama_rs::jev::runtime::{JevLoadOptions, JevRuntime, model_id_for};
use llama_rs::model::lora_merge::{LoraMergedSource, PeftLora};
use llama_rs::model::{Model, ModelSource, build_llama_model};
use llama_rs::safetensors::{SafeTensorsDtype, SafeTensorsFile, SafeTensorsLoader};
use serde_json::{Value, json};

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen35/hf_reference")
}

fn request(body: Value) -> SystemOneRequest {
    parse_request(body.to_string().as_bytes()).expect("valid request")
}

fn opts() -> JevLoadOptions {
    JevLoadOptions::default()
}

/// Reference last hidden state, computed outside the runtime.
fn reference_hidden(tokens: &[u32]) -> Vec<f32> {
    let dir = fixture();
    let loader = SafeTensorsLoader::load(&dir).unwrap();
    let lora = PeftLora::load(&dir.join("adapter"), loader.architecture()).unwrap();
    let merged = LoraMergedSource::new(&loader, &lora).unwrap();
    let model = build_llama_model(&merged).unwrap();
    let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
    let h = model.hidden_states(tokens, &mut ctx).unwrap();
    h.as_f32().unwrap().to_vec()
}

#[test]
fn decide_noul_on_fixture() {
    let req = request(json!({
        "state": "Customer says the parcel arrived damaged and wants their money back.",
        "questions": {"refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"}}
    }));
    let mut rt = JevRuntime::load_dir(&fixture(), &opts()).expect("load fixture");
    assert_eq!(rt.model_id(), "hf_reference-local");
    let resp = rt.decide(&req).expect("decide");

    let tok = Tokenizer::from_hf_json(fixture().join("tokenizer.json")).unwrap();
    let rq = render_question(&req.questions["refund"]);
    let tokens = encode_prompt(&tok, "refund", &rq, &render_state(&req)).unwrap();
    let head = DecisionHead::load(&fixture()).unwrap();
    let probs = head.probabilities(Kind::Noul, &reference_hidden(&tokens), 2);
    assert_eq!(probs.len(), 2);

    let got = serde_json::to_value(&resp.answers["refund"]).unwrap();
    assert_eq!(got["type"], "noul");
    let noul = got["noul"].as_f64().unwrap();
    assert!(
        (noul - probs[1]).abs() < 1e-9,
        "runtime noul {noul} != reference {}",
        probs[1]
    );
    assert_eq!(resp.usage.input_tokens, tokens.len() as u64);
    assert_eq!(resp.usage.output_tokens, 0);
    assert_eq!(resp.model, "hf_reference-local");
    assert!(resp.id.starts_with("systemone-"));
    assert_eq!(resp.id.len(), "systemone-".len() + 24);
    assert!(
        resp.id["systemone-".len()..]
            .chars()
            .all(|c| c.is_ascii_hexdigit())
    );
    assert!(resp.created > 1_700_000_000);
}

#[test]
fn decide_is_repeatable() {
    let req = request(json!({
        "state": {"order": 42, "note": "box crushed, item broken"},
        "questions": {
            "refund": {"type": "noul", "instructions": "Is a refund requested?"},
            "action": {"type": "choice", "instructions": "What should we do?",
                       "criteria": {"refund": "Give money back", "replace": null, "ignore": null}},
            "severity": {"type": "score", "instructions": "How severe is it?",
                         "criteria": ["low", "medium", "high"]}
        }
    }));
    let mut rt = JevRuntime::load_dir(&fixture(), &opts()).expect("load fixture");
    let strip = |mut v: Value| {
        let o = v.as_object_mut().unwrap();
        o.remove("id");
        o.remove("created");
        v
    };
    let a = rt.decide(&req).expect("first decide");
    let b = rt.decide(&req).expect("second decide");
    assert_ne!(a.id, b.id);
    let (ja, jb) = (strip(a.to_json()), strip(b.to_json()));
    assert_eq!(ja, jb);
    assert_eq!(ja["answers"]["refund"]["type"], "noul");
    assert_eq!(ja["answers"]["action"]["type"], "choice");
    assert_eq!(ja["answers"]["severity"]["type"], "score");
    assert_eq!(
        ja["answers"]["action"]["probabilities"]
            .as_object()
            .unwrap()
            .len(),
        3
    );
    assert_eq!(
        ja["answers"]["severity"]["probabilities"]
            .as_object()
            .unwrap()
            .len(),
        3
    );
}

/// Copy the fixture into a fresh temp dir.
fn copy_fixture() -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    let src = fixture();
    std::fs::create_dir_all(tmp.path().join("adapter")).unwrap();
    for entry in std::fs::read_dir(&src).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), tmp.path().join(entry.file_name())).unwrap();
        }
    }
    for f in ["adapter_config.json", "adapter_model.safetensors"] {
        std::fs::copy(
            src.join("adapter").join(f),
            tmp.path().join("adapter").join(f),
        )
        .unwrap();
    }
    tmp
}

fn load_err(dir: &Path) -> String {
    load_err_with(dir, &opts())
}

fn load_err_with(dir: &Path, o: &JevLoadOptions) -> String {
    match JevRuntime::load_dir(dir, o) {
        Ok(_) => panic!("load_dir unexpectedly succeeded"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn load_dir_missing_head_names_file() {
    for rel in ["head.safetensors", "adapter/adapter_model.safetensors"] {
        let tmp = copy_fixture();
        std::fs::remove_file(tmp.path().join(rel)).unwrap();
        let msg = load_err(tmp.path());
        assert!(msg.contains(rel), "error for missing {rel} was: {msg}");
    }
}

fn dtype_name(d: SafeTensorsDtype) -> &'static str {
    match d {
        SafeTensorsDtype::F32 => "F32",
        SafeTensorsDtype::F16 => "F16",
        SafeTensorsDtype::BF16 => "BF16",
        other => panic!("unexpected dtype {other:?}"),
    }
}

/// Rewrite a SafeTensors file, letting `edit` replace any tensor's shape and bytes.
fn rewrite_st(path: &Path, edit: impl Fn(&str, &mut Vec<usize>, &mut Vec<u8>)) {
    let file = SafeTensorsFile::open(path).unwrap();
    let mut names: Vec<String> = file.tensor_names().map(str::to_string).collect();
    names.sort();
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for name in &names {
        let info = file.tensor_info(name).unwrap();
        let mut shape = info.shape.clone();
        let mut bytes = file.tensor_data(name).unwrap().to_vec();
        edit(name, &mut shape, &mut bytes);
        let start = data.len();
        data.extend_from_slice(&bytes);
        header.insert(
            name.clone(),
            json!({"dtype": dtype_name(info.dtype), "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    drop(file);
    let h = Value::Object(header).to_string().into_bytes();
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

#[test]
fn adapter_hidden_size_mismatch_is_load_error() {
    let tmp = copy_fixture();
    // Halve the input dim of every lora_A so it no longer matches hidden_size.
    rewrite_st(
        &tmp.path().join("adapter/adapter_model.safetensors"),
        |name, shape, bytes| {
            if name.contains("lora_A") {
                let elem = bytes.len() / (shape[0] * shape[1]);
                let half = shape[1] / 2;
                let mut out = Vec::with_capacity(shape[0] * half * elem);
                for row in 0..shape[0] {
                    let s = row * shape[1] * elem;
                    out.extend_from_slice(&bytes[s..s + half * elem]);
                }
                shape[1] = half;
                *bytes = out;
            }
        },
    );
    let msg = load_err(tmp.path());
    assert!(
        msg.starts_with("load error") && msg.contains("shape mismatch"),
        "unexpected error: {msg}"
    );
}

#[test]
fn head_hidden_size_mismatch_is_load_error() {
    let tmp = copy_fixture();
    let hidden = 64usize;
    rewrite_st(
        &tmp.path().join("head.safetensors"),
        |name, shape, bytes| {
            if name == "proj.weight" {
                let elem = bytes.len() / (shape[0] * shape[1]);
                let half = hidden / 2;
                let mut out = Vec::new();
                for row in 0..shape[0] {
                    let s = row * shape[1] * elem;
                    out.extend_from_slice(&bytes[s..s + half * elem]);
                }
                shape[1] = half;
                *bytes = out;
            }
        },
    );
    let cfg_path = tmp.path().join("judge_config.json");
    let mut cfg: Value =
        serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
    cfg["hidden_size"] = json!(hidden / 2);
    std::fs::write(&cfg_path, cfg.to_string()).unwrap();
    let msg = load_err(tmp.path());
    assert!(msg.contains("hidden_size"), "unexpected error: {msg}");
}

#[test]
fn model_id_for_repo_and_dir() {
    assert_eq!(model_id_for("autotrust/JEV-9B"), "jev-9b-local");
    assert_eq!(model_id_for("/x/My-Model"), "my-model-local");
    assert_eq!(model_id_for("/x/My-Model/"), "my-model-local");
    // A bare relative `.`/`..` names no checkpoint (the loader canonicalizes
    // a directory before naming it).
    assert_eq!(model_id_for("."), "jev-local");
    assert_eq!(model_id_for("./"), "jev-local");
    assert_eq!(model_id_for(".."), "jev-local");
}

#[test]
fn resolve_source_existing_dir_is_returned() {
    let dir = fixture();
    let got = JevRuntime::resolve_source(dir.to_str().unwrap()).unwrap();
    assert_eq!(got, dir);
}

#[test]
fn max_seq_len_below_prompt_cap_is_load_error() {
    let o = JevLoadOptions {
        max_seq_len: 512,
        ..JevLoadOptions::default()
    };
    let msg = load_err_with(&fixture(), &o);
    assert!(
        msg.starts_with("load error") && msg.contains("512"),
        "unexpected error: {msg}"
    );
}

#[cfg(not(feature = "cuda"))]
#[test]
fn use_gpu_without_cuda_feature_is_load_error() {
    let o = JevLoadOptions {
        use_gpu: true,
        ..JevLoadOptions::default()
    };
    let err = load_err_with(&fixture(), &o);
    assert!(err.contains("cuda"), "{err}");
}

#[cfg(feature = "cuda")]
#[test]
fn use_gpu_decides_like_cpu() {
    let req = request(json!({
        "state": "Customer says the parcel arrived damaged and wants their money back.",
        "questions": {
            "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
            "severity": {"type": "score", "instructions": "How severe is it?",
                         "criteria": ["low", "medium", "high"]}
        }
    }));
    let gpu_opts = JevLoadOptions {
        use_gpu: true,
        ..JevLoadOptions::default()
    };
    let mut gpu = JevRuntime::load_dir(&fixture(), &gpu_opts).expect("load fixture on GPU");
    let mut cpu = JevRuntime::load_dir(&fixture(), &opts()).expect("load fixture on CPU");
    let g = gpu.decide(&req).expect("GPU decide").to_json();
    let c = cpu.decide(&req).expect("CPU decide").to_json();
    let gn = g["answers"]["refund"]["noul"].as_f64().unwrap();
    let cn = c["answers"]["refund"]["noul"].as_f64().unwrap();
    assert!((gn - cn).abs() < 1e-4, "GPU noul {gn} vs CPU {cn}");
    let gs = g["answers"]["severity"]["probabilities"]
        .as_object()
        .unwrap();
    let cs = c["answers"]["severity"]["probabilities"]
        .as_object()
        .unwrap();
    assert_eq!(gs.len(), cs.len());
    for (k, v) in gs {
        let (a, b) = (v.as_f64().unwrap(), cs[k].as_f64().unwrap());
        assert!((a - b).abs() < 1e-4, "severity {k}: GPU {a} vs CPU {b}");
    }
}

#[test]
#[ignore = "needs JEV_9B_DIR and LLAMA_RS_JEV_CPU=1"]
fn real_model_golden_noul_cpu() {
    let Ok(dir) = std::env::var("JEV_9B_DIR") else {
        return;
    };
    if std::env::var("LLAMA_RS_JEV_CPU").as_deref() != Ok("1") {
        return;
    }
    let req = request(json!({
        "state": "Customer says the parcel arrived damaged and wants their money back.",
        "questions": {"refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"}}
    }));
    let mut rt = JevRuntime::load_dir(Path::new(&dir), &opts()).expect("load JEV-9B");
    let resp = rt.decide(&req).expect("decide");
    let noul = serde_json::to_value(&resp.answers["refund"]).unwrap()["noul"]
        .as_f64()
        .unwrap();
    assert!((noul - 0.991).abs() <= 0.02, "noul {noul}");
}
