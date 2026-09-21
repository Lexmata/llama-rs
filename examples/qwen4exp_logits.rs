//! Dump the top-k next-token logits for a prompt, for real-checkpoint parity
//! against the HuggingFace reference. Usage:
//!   llama-rs-logits <model.gguf> <tok_id> [tok_id ...]

use std::sync::Arc;

use llama_rs::Model;
use llama_rs::model::ModelLoader;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: {} <model.gguf> <tok_id> [tok_id ...]", args[0]);
        std::process::exit(2);
    }
    let path = &args[1];
    let tokens: Vec<u32> = args[2..]
        .iter()
        .map(|s| s.parse::<u32>().expect("token id"))
        .collect();

    let loader = ModelLoader::load(path).expect("load model");
    let model = llama_rs::model::qwen4exp::build_qwen4exp_model(&loader).expect("build model");
    let backend: Arc<dyn llama_rs::Backend> = Arc::new(llama_rs::backend::cpu::CpuBackend::new());
    let mut ctx = model.create_context(backend);

    let logits = model.forward(&tokens, &mut ctx).expect("forward");
    let data = logits.as_f32().expect("f32 logits");

    let mut idx: Vec<usize> = (0..data.len()).collect();
    idx.sort_by(|&a, &b| data[b].partial_cmp(&data[a]).unwrap());

    for &i in idx.iter().take(20) {
        println!("{}\t{:.6}", i, data[i]);
    }
}
