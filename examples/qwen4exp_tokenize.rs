//! Print the token ids the port's tokenizer produces for a string, the BOS
//! policy, and the byte-level mode. Usage: llama-rs-tokenize <model.gguf> <text>

use llama_rs::gguf::GgufFile;
use llama_rs::tokenizer::Tokenizer;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: {} <model.gguf> <text>", args[0]);
        std::process::exit(2);
    }
    let gguf = GgufFile::open(std::path::Path::new(&args[1])).expect("open gguf");
    let tok = Tokenizer::from_gguf(&gguf).expect("build tokenizer");
    println!("byte_level      = {}", tok.is_byte_level_bpe());
    println!("default_add_bos = {}", tok.default_add_bos());
    let ids = tok.encode(&args[2], false).expect("encode");
    println!("no bos  : {:?}", ids);
    println!("decode  : {:?}", tok.decode(&ids).expect("decode"));
}
