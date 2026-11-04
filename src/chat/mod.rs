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

pub use render::{PromptRenderer, RenderError, RenderOptions, SpecialTokenText};
pub use tool_parser::{ParserEvent, ToolCallParser, ToolFormat};

use crate::gguf::GgufFile;
use crate::tokenizer::Tokenizer;

/// Role-switch marker strings that models emit as *control tokens* to end
/// their turn. Control tokens decode to the empty string, so generation has
/// to stop on the token id, not on the text.
const END_OF_TURN_MARKERS: &[&str] = &[
    // ChatML and friends
    "<|im_end|>",
    "<|im_start|>",
    "<|im_user|>",
    "<|endoftext|>",
    // GLM
    "<|user|>",
    "<|observation|>",
    // Llama 3.x
    "<|eot_id|>",
    "<|eom_id|>",
    "<|end_of_text|>",
    // Gemma
    "<end_of_turn>",
    // DeepSeek / Kimi. The vertical bars are U+FF5C FULLWIDTH VERTICAL LINE
    // and the underscores U+2581, exactly as they appear in the vocabulary;
    // the ASCII lookalikes never match.
    "<｜end▁of▁sentence｜>",
    "<｜tool▁calls▁end｜>",
    // Phi-3 and older
    "<|end|>",
    "</s>",
];

/// Strip one trailing end-of-turn marker (and the whitespace after it) from a
/// rendered prompt. Used to reopen the final assistant turn for a prefill:
/// chat templates always close it, so the marker has to come back off.
pub fn strip_trailing_end_of_turn(prompt: &str) -> &str {
    let trimmed = prompt.trim_end();
    for marker in END_OF_TURN_MARKERS {
        if let Some(rest) = trimmed.strip_suffix(marker) {
            return rest;
        }
    }
    prompt
}

/// Every token id that should terminate generation for this model: the GGUF's
/// `eos`, `eot` and `eom` ids plus any vocabulary entry that spells one of the
/// well-known end-of-turn markers.
pub fn end_of_generation_ids(gguf: &GgufFile, tokenizer: &Tokenizer) -> Vec<u32> {
    // Only real ids: a model without an EOS contributes nothing (never the
    // `NO_TOKEN` sentinel).
    let mut ids = tokenizer.eos_ids();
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
    /// Without the key, [`Tokenizer::default_add_bos`] decides (as in `Engine`).
    pub add_bos: bool,
}

impl ChatSetup {
    /// A template that fails to compile is logged and treated as absent so
    /// the legacy hard-coded formats still serve the model.
    pub fn from_gguf(gguf: &GgufFile, tokenizer: &Tokenizer) -> Self {
        let template = gguf.data.get_string("tokenizer.chat_template");
        let renderer = match template.map(|src| PromptRenderer::new(src.to_string())) {
            Some(Ok(r)) => Some(std::sync::Arc::new(r)),
            Some(Err(e)) => {
                tracing::warn!("chat template does not compile, falling back: {e}");
                None
            }
            None => None,
        };
        // Only a template we will actually render can dictate the tool-call
        // markup to expect. If it did not compile the prompt comes from
        // `legacy`, which asks for bare JSON -- that is `Generic`.
        let tool_format = match (&renderer, template) {
            (Some(_), Some(src)) => ToolFormat::detect(src),
            _ => ToolFormat::Generic,
        };
        let add_bos = gguf
            .data
            .get_bool("tokenizer.ggml.add_bos_token")
            // The same fallback the engine uses, so the chat/Anthropic path
            // and `Engine` agree on BOS for a file without the key.
            .unwrap_or_else(|| tokenizer.default_add_bos());
        Self {
            renderer,
            tool_format,
            eog_ids: end_of_generation_ids(gguf, tokenizer),
            add_bos,
        }
    }
}
