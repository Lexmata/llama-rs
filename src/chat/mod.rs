//! Chat-format plumbing shared by API front-ends.
//!
//! Two halves:
//!
//! - [`render`] turns a conversation into the model's prompt string by
//!   evaluating the Jinja `tokenizer.chat_template` shipped in the GGUF, so
//!   system prompts, tools, tool calls and tool results land in whatever
//!   layout the model was trained on.
//! - [`tool_parser`] does the reverse for the model's *output*: it spots the
//!   family-specific tool-call markup (`<tool_call>…</tool_call>`, Kimi and
//!   DeepSeek section tokens), `<think>` blocks and stop sequences as text
//!   streams out, and yields structured [`tool_parser::ParserEvent`]s.
//!
//! Conversations are passed around in the HuggingFace / OpenAI message shape
//! as plain `serde_json::Value`s, because that is the shape every chat
//! template expects:
//!
//! ```json
//! {"role": "system", "content": "…"}
//! {"role": "user", "content": "…"}
//! {"role": "assistant", "content": "…",
//!  "tool_calls": [{"id": "…", "type": "function",
//!                  "function": {"name": "…", "arguments": {…}}}]}
//! {"role": "tool", "tool_call_id": "…", "content": "…"}
//! ```
//!
//! and tools as `{"type": "function", "function": {"name", "description",
//! "parameters"}}`.

pub mod legacy;
pub mod render;
pub mod tool_parser;

pub use render::{PromptRenderer, RenderError, RenderOptions};
pub use tool_parser::{ParserEvent, ToolCallParser, ToolFormat};

use crate::gguf::GgufFile;
use crate::tokenizer::Tokenizer;

/// Role-switch marker strings that models emit as *control tokens* to end
/// their turn. Control tokens decode to the empty string, so generation has
/// to stop on the token id, not on the text.
const END_OF_TURN_MARKERS: &[&str] = &[
    "<|user|>",
    "<|observation|>",
    "<|im_end|>",
    "<|im_start|>",
    "<|im_user|>",
    "<|end|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<|end▁of▁sentence|>",
    "<|endoftext|>",
    "</s>",
];

/// Every token id that should terminate generation for this model: the GGUF's
/// `eos`, `eot` and `eom` ids plus any vocabulary entry that spells one of the
/// well-known end-of-turn markers.
pub fn end_of_generation_ids(gguf: &GgufFile, tokenizer: &Tokenizer) -> Vec<u32> {
    let mut ids = vec![tokenizer.special_tokens.eos_token_id];
    for key in ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
        if let Some(id) = gguf.data.get_u32(key) {
            ids.push(id);
        }
    }
    for marker in END_OF_TURN_MARKERS {
        if let Some(id) = tokenizer.get_token_id(marker) {
            ids.push(id);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Everything the server needs from a GGUF to speak the model's chat dialect.
pub struct ChatSetup {
    /// `None` when the GGUF carries no `tokenizer.chat_template`.
    pub renderer: Option<std::sync::Arc<PromptRenderer>>,
    pub tool_format: ToolFormat,
    pub eog_ids: Vec<u32>,
    /// `tokenizer.ggml.add_bos_token`: whether prompts get a BOS prepended.
    /// Defaults to "yes" only when the GGUF names a BOS token at all.
    pub add_bos: bool,
}

impl ChatSetup {
    /// A template that fails to compile is logged and treated as absent so
    /// the legacy hard-coded formats still serve the model.
    pub fn from_gguf(gguf: &GgufFile, tokenizer: &Tokenizer) -> Self {
        let template = gguf.data.get_string("tokenizer.chat_template");
        let renderer = match PromptRenderer::from_gguf(gguf) {
            Some(Ok(r)) => Some(std::sync::Arc::new(r)),
            Some(Err(e)) => {
                tracing::warn!("chat template does not compile, falling back: {e}");
                None
            }
            None => None,
        };
        let add_bos = gguf
            .data
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or_else(|| gguf.data.get_u32("tokenizer.ggml.bos_token_id").is_some());
        Self {
            renderer,
            tool_format: ToolFormat::detect(template.unwrap_or("")),
            eog_ids: end_of_generation_ids(gguf, tokenizer),
            add_bos,
        }
    }
}
