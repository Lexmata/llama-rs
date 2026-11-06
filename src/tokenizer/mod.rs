//! Tokenizer implementations for text encoding/decoding
//!
//! This module provides tokenizer implementations loaded from GGUF metadata.
//! Supports BPE (Byte Pair Encoding) and SentencePiece tokenizers.

mod control;
pub mod tiktoken;

/// The fixed client-facing text for input the tokenizer cannot encode: the
/// one refusal every API surface answers with (the tokenizer's own error
/// detail is logged, never returned).
pub const NOT_TOKENIZABLE: &str = "the prompt could not be tokenized";

use control::ControlTokens;

use std::collections::HashMap;

use unicode_normalization::UnicodeNormalization;

use crate::gguf::{GgufFile, MetadataValue};

/// Tokenizer type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerType {
    /// Byte Pair Encoding
    BPE,
    /// TikToken rank-BPE over raw bytes (Moonshot Kimi / Moonlight)
    TikToken,
    /// SentencePiece (Unigram)
    SentencePiece,
    /// WordPiece
    WordPiece,
    /// Unknown type
    Unknown,
}

impl TokenizerType {
    /// Parse tokenizer type from GGUF metadata
    pub fn from_gguf_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "llama" | "bpe" => Self::BPE,
            "gpt2" => Self::BPE,
            "sentencepiece" | "spm" => Self::SentencePiece,
            "wordpiece" | "bert" => Self::WordPiece,
            _ => Self::Unknown,
        }
    }
}

/// Token type classification
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TokenType {
    /// Normal token
    #[default]
    Normal,
    /// Control token (special)
    Control,
    /// Added token that is not a control token (HF `added_tokens` with
    /// `special: false`, e.g. `<think>`, `<tool_call>`). Matched whole during
    /// encoding like a control token, but rendered as text when decoding.
    UserDefined,
    /// Byte fallback token
    Byte,
    /// Unknown token
    Unknown,
}

/// Text normalizer applied before tokenization (from HuggingFace tokenizer.json)
#[derive(Debug, Clone)]
pub enum Normalizer {
    NFC,
    NFKC,
    NFD,
    NFKD,
    Lowercase,
    Strip { left: bool, right: bool },
    Prepend(String),
    Replace { pattern: String, content: String },
    StripAccents,
    Sequence(Vec<Normalizer>),
}

impl Normalizer {
    /// `prefix`: whether a `Prepend` applies -- false only for text that
    /// continues an earlier piece of the same prompt (see
    /// [`Tokenizer::encode_continuation`]).
    fn apply(&self, text: &str, prefix: bool) -> String {
        match self {
            Self::NFC => text.nfc().collect(),
            Self::NFKC => text.nfkc().collect(),
            Self::NFD => text.nfd().collect(),
            Self::NFKD => text.nfkd().collect(),
            Self::Lowercase => text.to_lowercase(),
            Self::Strip { left, right } => {
                let s = if *left { text.trim_start() } else { text };
                if *right {
                    s.trim_end().to_string()
                } else {
                    s.to_string()
                }
            }
            Self::Prepend(p) if prefix => format!("{p}{text}"),
            Self::Prepend(_) => text.to_string(),
            Self::Replace { pattern, content } => text.replace(pattern.as_str(), content.as_str()),
            Self::StripAccents => text
                .nfkd()
                .filter(|c| !unicode_normalization::char::is_combining_mark(*c))
                .collect(),
            Self::Sequence(normalizers) => {
                let mut result = text.to_string();
                for n in normalizers {
                    result = n.apply(&result, prefix);
                }
                result
            }
        }
    }
}

/// Pre-tokenizer splits text into segments before model encoding
#[derive(Debug, Clone)]
pub enum PreTokenizer {
    /// GPT-2 style byte-level splitting
    ByteLevel { add_prefix_space: bool },
    /// Split on whitespace boundaries
    Whitespace,
    /// SentencePiece metaspace handling
    Metaspace {
        replacement: char,
        add_prefix_space: bool,
    },
    /// Split around punctuation characters
    Punctuation,
    /// Split digits
    Digits { individual_digits: bool },
    /// Chain multiple pre-tokenizers
    Sequence(Vec<PreTokenizer>),
}

impl PreTokenizer {
    /// `prefix`: whether `add_prefix_space` applies -- false only for text
    /// that continues an earlier piece of the same prompt (see
    /// [`Tokenizer::encode_continuation`]).
    fn apply(&self, text: &str, prefix: bool) -> Vec<String> {
        match self {
            Self::ByteLevel { add_prefix_space } => {
                let text = if *add_prefix_space && prefix && !text.starts_with(' ') {
                    format!(" {}", text)
                } else {
                    text.to_string()
                };
                let mut tokens = Vec::new();
                let mut current = String::new();
                for ch in text.chars() {
                    if ch == ' ' && !current.is_empty() {
                        tokens.push(std::mem::take(&mut current));
                    }
                    current.push(ch);
                }
                if !current.is_empty() {
                    tokens.push(current);
                }
                tokens
            }
            Self::Whitespace => text.split_whitespace().map(|s| s.to_string()).collect(),
            Self::Metaspace {
                replacement,
                add_prefix_space,
            } => {
                let text = if *add_prefix_space && prefix && !text.starts_with(' ') {
                    format!(" {}", text)
                } else {
                    text.to_string()
                };
                text.split(' ')
                    .enumerate()
                    .map(|(i, s)| {
                        if i == 0 && s.is_empty() {
                            replacement.to_string()
                        } else if i > 0 {
                            format!("{}{}", replacement, s)
                        } else {
                            s.to_string()
                        }
                    })
                    .filter(|s| !s.is_empty())
                    .collect()
            }
            Self::Punctuation => {
                let mut result = Vec::new();
                let mut current = String::new();
                for ch in text.chars() {
                    if ch.is_ascii_punctuation() {
                        if !current.is_empty() {
                            result.push(std::mem::take(&mut current));
                        }
                        result.push(ch.to_string());
                    } else {
                        current.push(ch);
                    }
                }
                if !current.is_empty() {
                    result.push(current);
                }
                result
            }
            Self::Digits { individual_digits } => {
                if !*individual_digits {
                    return vec![text.to_string()];
                }
                let mut result = Vec::new();
                let mut current = String::new();
                for ch in text.chars() {
                    if ch.is_ascii_digit() {
                        if !current.is_empty() {
                            result.push(std::mem::take(&mut current));
                        }
                        result.push(ch.to_string());
                    } else {
                        current.push(ch);
                    }
                }
                if !current.is_empty() {
                    result.push(current);
                }
                result
            }
            Self::Sequence(pre_tokenizers) => {
                let mut segments = vec![text.to_string()];
                for pt in pre_tokenizers {
                    let mut next = Vec::new();
                    // Only the text's own start continues an earlier
                    // piece; a later split starts its own word as before.
                    for (i, seg) in segments.iter().enumerate() {
                        next.extend(pt.apply(seg, prefix || i > 0));
                    }
                    segments = next;
                }
                segments
            }
        }
    }
}

/// Element in a template processing sequence
#[derive(Debug, Clone)]
pub enum TemplateElement {
    SpecialToken { id: String, token_id: u32 },
    Sequence { type_id: u32 },
}

/// Post-processor adds special tokens after encoding
#[derive(Debug, Clone)]
pub enum PostProcessor {
    TemplateProcessing {
        single: Vec<TemplateElement>,
        pair: Vec<TemplateElement>,
    },
    ByteLevel {
        trim_offsets: bool,
    },
}

/// Stored in a [`SpecialTokens`] id field when the model defines no such
/// token (for example a tiktoken config without `bos_token`). Never a real
/// token id; read the fields through [`SpecialTokens::bos`] /
/// [`SpecialTokens::eos`] rather than comparing against it.
pub const NO_TOKEN: u32 = u32::MAX;

/// Special token IDs
#[derive(Debug, Clone)]
pub struct SpecialTokens {
    /// Beginning of sequence token
    pub bos_token_id: u32,
    /// End of sequence token
    pub eos_token_id: u32,
    /// Padding token (optional)
    pub pad_token_id: Option<u32>,
    /// Unknown token (optional)
    pub unk_token_id: Option<u32>,
}

impl SpecialTokens {
    /// The BOS id, or `None` when the model defines none.
    pub fn bos(&self) -> Option<u32> {
        (self.bos_token_id != NO_TOKEN).then_some(self.bos_token_id)
    }

    /// The EOS id, or `None` when the model defines none.
    pub fn eos(&self) -> Option<u32> {
        (self.eos_token_id != NO_TOKEN).then_some(self.eos_token_id)
    }

    /// A real token id to seed an empty sequence with: BOS when defined,
    /// else 0. Never [`NO_TOKEN`], so it is always safe to forward.
    pub fn seed_token(&self) -> u32 {
        self.bos().unwrap_or(0)
    }
}

/// A token's contribution to decoded text (see `Tokenizer::raw_piece`),
/// borrowed from the vocabulary.
enum RawPiece<'a> {
    /// A byte-fallback byte (joins pending bytes into characters).
    Byte(u8),
    /// A GPT-2 byte-level piece: each char is one byte (joins pending bytes).
    ByteLevel(&'a str),
    /// SentencePiece text (`▁` is a space); ends any pending bytes.
    Text(&'a str),
}

/// The longest key of `token_to_id`, in chars (at least 1).
fn longest_piece_chars(token_to_id: &HashMap<String, u32>) -> usize {
    token_to_id
        .keys()
        .map(|k| k.chars().count())
        .max()
        .unwrap_or(1)
        .max(1)
}

/// One cached grammar vocabulary, built once (concurrent first callers wait).
type GrammarVocabCell =
    std::sync::Arc<std::sync::OnceLock<std::sync::Arc<crate::sampling::grammar::GrammarVocab>>>;

/// What a cached grammar vocabulary depends on besides the vocabulary: the
/// logit count and the special-token ids (which ids decode to nothing).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GrammarVocabKey {
    vocab_size: usize,
    specials: (u32, u32, Option<u32>, Option<u32>),
}

/// Conventional BOS markers, tried in order when a tokenizer names no BOS.
const CONVENTIONAL_BOS: &[&str] = &["<s>", "<|begin_of_text|>"];
/// Conventional EOS markers, tried in order when a tokenizer names no EOS.
const CONVENTIONAL_EOS: &[&str] = &["</s>", "<|end_of_text|>", "<|endoftext|>"];

/// The id of the first conventional marker present in the vocabulary.
fn conventional_special(token_to_id: &HashMap<String, u32>, names: &[&str]) -> Option<u32> {
    names.iter().find_map(|n| token_to_id.get(*n).copied())
}

impl Default for SpecialTokens {
    fn default() -> Self {
        Self {
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: None,
            unk_token_id: Some(0),
        }
    }
}

/// Tokenizer error
#[derive(thiserror::Error, Debug)]
pub enum TokenizerError {
    #[error("Missing tokenizer data in GGUF: {0}")]
    MissingData(String),

    #[error("Invalid token: {0}")]
    InvalidToken(String),

    #[error("Encoding error: {0}")]
    EncodingError(String),
}

pub type TokenizerResult<T> = Result<T, TokenizerError>;

/// Drain every complete character from `buf`: valid UTF-8 is returned as
/// is, each invalid byte sequence becomes one U+FFFD (as lossy decoding
/// would), and only a genuinely incomplete trailing sequence (the start of a
/// 2-4 byte character, at most 3 bytes) is left in `buf` for the next call,
/// so invalid bytes never hold back the valid text after them.
fn flush_valid_utf8_into(buf: &mut Vec<u8>, out: &mut String) {
    let mut keep = 0;
    let mut chunks = buf.utf8_chunks().peekable();
    while let Some(chunk) = chunks.next() {
        out.push_str(chunk.valid());
        let invalid = chunk.invalid();
        if invalid.is_empty() {
            continue;
        }
        let incomplete_tail = chunks.peek().is_none()
            && std::str::from_utf8(invalid).is_err_and(|e| e.error_len().is_none());
        if incomplete_tail {
            keep = invalid.len();
        } else {
            out.push('\u{FFFD}');
        }
    }
    let drained = buf.len() - keep;
    buf.drain(..drained);
}

/// [`flush_valid_utf8_into`] returning the text.
#[cfg(test)]
fn flush_valid_utf8(buf: &mut Vec<u8>) -> String {
    let mut out = String::new();
    flush_valid_utf8_into(buf, &mut out);
    out
}

/// Drain all of `buf` at a text boundary (a special token, or a whole-text
/// SentencePiece piece): complete characters as is, and any unfinished or
/// invalid bytes as U+FFFD, so they are not emitted after later text.
fn drain_utf8_lossy_into(buf: &mut Vec<u8>, out: &mut String) {
    if !buf.is_empty() {
        out.push_str(&String::from_utf8_lossy(buf));
        buf.clear();
    }
}

/// [`drain_utf8_lossy_into`] returning the text.
#[cfg(test)]
fn drain_utf8_lossy(buf: &mut Vec<u8>) -> String {
    let mut out = String::new();
    drain_utf8_lossy_into(buf, &mut out);
    out
}

/// Build both directions of the GPT-2 byte ↔ unicode mapping.
///
/// GPT-2 BPE maps every byte (0-255) to a printable Unicode character so that
/// token strings are always valid Unicode. Printable ASCII and certain Latin-1
/// bytes map to themselves; the remaining 68 bytes map to U+0100..U+0143.
fn build_gpt2_mappings() -> (HashMap<char, u8>, [char; 256]) {
    let mut byte_to_unicode = ['\0'; 256];

    let mut direct: Vec<u8> = Vec::new();
    direct.extend(33u8..=126);
    direct.extend(161u8..=172);
    direct.extend(174u8..=255);

    for &b in &direct {
        byte_to_unicode[b as usize] = char::from(b);
    }

    let mut n: u32 = 0;
    for b in 0u16..=255 {
        if !direct.contains(&(b as u8)) {
            byte_to_unicode[b as usize] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }

    let unicode_to_byte: HashMap<char, u8> = byte_to_unicode
        .iter()
        .enumerate()
        .map(|(b, &c)| (c, b as u8))
        .collect();

    (unicode_to_byte, byte_to_unicode)
}

/// A segment of text that has been split around special/control tokens.
#[derive(Debug, Clone, PartialEq)]
enum TextSegment<'a> {
    /// Regular text to be encoded with BPE/SentencePiece (borrowed from the
    /// input, never copied)
    Text(&'a str),
    /// A control/special token that maps directly to a token ID
    SpecialToken(u32),
}

/// Tokenizer loaded from GGUF metadata or HuggingFace tokenizer.json
#[derive(Debug)]
pub struct Tokenizer {
    /// Token vocabulary (token string -> token id)
    token_to_id: HashMap<String, u32>,
    /// Reverse vocabulary (token id -> token string)
    id_to_token: Vec<String>,
    /// Token scores (log probabilities for Unigram models)
    scores: Vec<f32>,
    /// Merge pairs for BPE with priority (lower = merge first)
    /// Maps (token1_id, token2_id) -> (merged_token_id, priority)
    merges: HashMap<(u32, u32), (u32, usize)>,
    /// Special tokens
    pub special_tokens: SpecialTokens,
    /// Tokenizer type
    pub tokenizer_type: TokenizerType,
    /// Vocabulary size
    pub vocab_size: usize,
    /// Token types (for distinguishing normal, control, byte tokens)
    token_types: Vec<TokenType>,
    /// GPT-2 unicode-to-byte reverse mapping (only for GPT-2 tokenizers)
    gpt2_unicode_to_byte: Option<HashMap<char, u8>>,
    /// GPT-2 byte-to-unicode forward mapping for encoding (only for GPT-2 tokenizers)
    gpt2_byte_to_unicode: Option<[char; 256]>,
    /// HF normalizer pipeline component
    normalizer: Option<Normalizer>,
    /// HF pre-tokenizer pipeline component
    pre_tokenizer: Option<PreTokenizer>,
    /// The GGUF `tokenizer.ggml.pre` family name when present. It selects the
    /// byte-level pre-tokenization pattern, because the families differ: Qwen
    /// splits digit runs one at a time (`\p{N}`), DeepSeek groups up to three
    /// (`\p{N}{1,3}`), and GPT-2/StarCoder group a run (`\p{N}+`).
    byte_level_pre: Option<String>,
    /// HF post-processor pipeline component
    post_processor: Option<PostProcessor>,
    /// WordPiece continuation prefix (default "##")
    wordpiece_prefix: String,
    /// TikToken vocabulary (only for tiktoken.model tokenizers); when set,
    /// encode/decode route through it entirely.
    tiktoken: Option<tiktoken::TikTokenVocab>,
    /// Control/added token strings, indexed for longest-match splitting
    control_token_strings: ControlTokens,
    /// End-of-generation ids beyond [`SpecialTokens::eos`] (e.g. the
    /// end-of-turn ids a `generation_config.json` array lists); see
    /// [`Tokenizer::is_eos`].
    extra_eos_ids: Vec<u32>,
    /// BOS/EOS ids that are ordinary vocab pieces (a fallback `<s>`/`</s>`
    /// or a config-named piece the tokenizer never declared special): they
    /// decode as their text, because `encode` can produce them from text.
    plain_special_ids: Vec<u32>,
    /// The model's own BOS policy when its files state one
    /// (`tokenizer_config.json` / GGUF `add_bos_token`); see
    /// [`Tokenizer::default_add_bos`].
    add_bos_hint: Option<bool>,
    /// The decoded grammar vocabularies, one per [`GrammarVocabKey`], each
    /// built once on first use (see [`Tokenizer::grammar_vocab`]). It lives
    /// and dies with the tokenizer, so a hot-swap replaces it too.
    grammar_vocab_cache: std::sync::Mutex<HashMap<GrammarVocabKey, GrammarVocabCell>>,
    /// The longest vocabulary piece, in chars (computed when the vocabulary
    /// is built): the greedy SentencePiece matcher never tries a longer
    /// substring.
    max_piece_chars: usize,
    /// Whether the GGUF explicitly defined a BOS token ID
    pub has_explicit_bos: bool,
    /// Whether to add a space prefix before BPE encoding (default: true for SentencePiece)
    pub add_space_prefix: bool,
}

#[cfg(test)]
impl Tokenizer {
    /// An empty tokenizer for tests to fill in with `..`.
    pub(crate) fn empty_for_test() -> Self {
        Self {
            token_to_id: HashMap::new(),
            id_to_token: Vec::new(),
            scores: Vec::new(),
            merges: HashMap::new(),
            special_tokens: SpecialTokens::default(),
            tokenizer_type: TokenizerType::SentencePiece,
            vocab_size: 0,
            token_types: Vec::new(),
            gpt2_unicode_to_byte: None,
            gpt2_byte_to_unicode: None,
            normalizer: None,
            pre_tokenizer: None,
            post_processor: None,
            wordpiece_prefix: "##".to_string(),
            tiktoken: None,
            control_token_strings: ControlTokens::default(),
            extra_eos_ids: Vec::new(),
            plain_special_ids: Vec::new(),
            add_bos_hint: None,
            grammar_vocab_cache: std::sync::Mutex::new(HashMap::new()),
            max_piece_chars: 1,
            has_explicit_bos: false,
            add_space_prefix: false,
            byte_level_pre: None,
        }
    }

    /// A SentencePiece-flavoured tokenizer over `vocab` with the given types,
    /// for tests in other modules that cannot name the private fields.
    pub(crate) fn for_test(vocab: &[&str], token_types: Vec<TokenType>) -> Self {
        debug_assert_eq!(vocab.len(), token_types.len());
        Self {
            token_to_id: vocab
                .iter()
                .enumerate()
                .map(|(i, t)| (t.to_string(), i as u32))
                .collect(),
            id_to_token: vocab.iter().map(|t| t.to_string()).collect(),
            token_types,
            vocab_size: vocab.len(),
            max_piece_chars: longest_piece_chars(
                &vocab.iter().map(|t| (t.to_string(), 0)).collect(),
            ),
            ..Self::empty_for_test()
        }
    }
}

impl Tokenizer {
    /// Load tokenizer from GGUF file
    pub fn from_gguf(gguf: &GgufFile) -> TokenizerResult<Self> {
        // Get tokenizer type
        let model_str = gguf
            .data
            .get_string("tokenizer.ggml.model")
            .unwrap_or("bpe");
        let tokenizer_type = TokenizerType::from_gguf_str(model_str);

        // GPT-2 style tokenizers use byte-level BPE with a unicode mapping
        let uses_gpt2_bytes = model_str == "gpt2"
            || gguf.data.get_string("tokenizer.ggml.pre").is_some_and(|p| {
                matches!(
                    p,
                    "qwen2"
                        | "qwen3"
                        | "qwen35"
                        | "qwen4exp"
                        | "qwen4_exp"
                        | "gpt-2"
                        | "gpt2"
                        | "starcoder"
                        | "deepseek-llm"
                        | "deepseek-coder"
                )
            });

        // Load vocabulary
        let tokens = Self::load_tokens(gguf)?;
        let vocab_size = tokens.len();

        // Build token mappings
        let mut token_to_id = HashMap::with_capacity(vocab_size);
        let mut id_to_token = Vec::with_capacity(vocab_size);

        for (id, token) in tokens.into_iter().enumerate() {
            token_to_id.insert(token.clone(), id as u32);
            id_to_token.push(token);
        }

        // Load scores if available
        let scores = Self::load_scores(gguf, vocab_size);

        // Load token types
        let token_types = Self::load_token_types(gguf, vocab_size);

        // Load merges for BPE
        let merges = Self::load_merges(gguf, &token_to_id);

        // Load special tokens
        let special_tokens = Self::load_special_tokens(gguf, &token_to_id, &token_types);
        // A BOS/EOS the file types as an ordinary piece decodes as its text
        // (see `plain_special_ids`). Without a token_type array the types
        // are unknown, and the markers keep decoding as specials.
        let plain_special_ids: Vec<u32> =
            if gguf.data.metadata.contains_key("tokenizer.ggml.token_type") {
                [special_tokens.bos(), special_tokens.eos()]
                    .into_iter()
                    .flatten()
                    .filter(|&id| token_types.get(id as usize) == Some(&TokenType::Normal))
                    .collect()
            } else {
                Vec::new()
            };

        let (gpt2_unicode_to_byte, gpt2_byte_to_unicode) = if uses_gpt2_bytes {
            let (u2b, b2u) = build_gpt2_mappings();
            (Some(u2b), Some(b2u))
        } else {
            (None, None)
        };

        // A BOS the file names, or a legacy LLaMA file's `<s>` marker (the
        // only fallback the GGUF loader takes), is the model's real BOS.
        let has_explicit_bos = special_tokens.bos().is_some();
        let add_bos_hint = gguf.data.get_bool("tokenizer.ggml.add_bos_token");
        // The SentencePiece dummy-space prefix; a WordPiece (BERT) model has
        // none (a leading space would encode as `[UNK]`).
        let add_space_prefix = gguf
            .data
            .get_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(tokenizer_type != TokenizerType::WordPiece);

        let control_token_strings = ControlTokens::new(
            token_types
                .iter()
                .enumerate()
                .filter(|(_, tt)| matches!(tt, TokenType::Control | TokenType::UserDefined))
                .map(|(id, _)| (id_to_token[id].clone(), id as u32))
                .collect(),
        );

        let max_piece_chars = longest_piece_chars(&token_to_id);
        Ok(Self {
            token_to_id,
            id_to_token,
            scores,
            merges,
            special_tokens,
            tokenizer_type,
            vocab_size,
            token_types,
            gpt2_unicode_to_byte,
            gpt2_byte_to_unicode,
            normalizer: None,
            pre_tokenizer: None,
            post_processor: Self::gguf_wordpiece_template(gguf, tokenizer_type),
            tiktoken: None,
            wordpiece_prefix: "##".to_string(),
            control_token_strings,
            extra_eos_ids: Vec::new(),
            plain_special_ids,
            add_bos_hint,
            grammar_vocab_cache: std::sync::Mutex::new(HashMap::new()),
            max_piece_chars,
            has_explicit_bos,
            add_space_prefix,
            byte_level_pre: gguf
                .data
                .get_string("tokenizer.ggml.pre")
                .map(str::to_string),
        })
    }

    /// Whether this tokenizer is a GPT-2 style byte-level BPE (the `gpt2`,
    /// `qwen2`, `deepseek-llm`/`deepseek-coder` and StarCoder pre-tokenizer
    /// families). These have no implicit BOS prefix.
    pub fn is_byte_level_bpe(&self) -> bool {
        self.gpt2_unicode_to_byte.is_some()
    }

    /// Whether prompts get the BOS prepended — the one policy the GGUF and
    /// HF engines, the chat/Anthropic path and GGUF export all use. In
    /// order: no BOS means no; the model's own stated `add_bos_token`
    /// (`tokenizer_config.json`, or the GGUF key) wins; a post-processor
    /// template that starts with the BOS (Llama-3's `<|begin_of_text|> $A`)
    /// means yes; a SentencePiece/WordPiece/tiktoken model prepends a BOS it
    /// names (a legacy LLaMA GGUF's `<s>` counts); a byte-level BPE model
    /// prepends only in the Llama-3 pre-tokenizer family (`llama-bpe`),
    /// whose converted files often omit the key.
    pub fn default_add_bos(&self) -> bool {
        let Some(bos) = self.special_tokens.bos() else {
            return false;
        };
        if let Some(stated) = self.add_bos_hint {
            return stated;
        }
        let template_prepends_bos = match &self.post_processor {
            Some(PostProcessor::TemplateProcessing { single, .. }) => matches!(
                single.first(),
                Some(TemplateElement::SpecialToken { token_id, .. }) if *token_id == bos
            ),
            _ => false,
        };
        if template_prepends_bos {
            return true;
        }
        if !self.is_byte_level_bpe() {
            return self.has_explicit_bos;
        }
        matches!(
            self.byte_level_pre.as_deref(),
            Some("llama-bpe" | "llama3" | "llama-v3")
        )
    }

    /// Load tokens from GGUF
    fn load_tokens(gguf: &GgufFile) -> TokenizerResult<Vec<String>> {
        let tokens_value = gguf
            .data
            .metadata
            .get("tokenizer.ggml.tokens")
            .ok_or_else(|| TokenizerError::MissingData("tokenizer.ggml.tokens".into()))?;

        match tokens_value {
            MetadataValue::Array(arr) => {
                let mut tokens = Vec::with_capacity(arr.values.len());
                for value in &arr.values {
                    match value {
                        MetadataValue::String(s) => tokens.push(s.clone()),
                        _ => {
                            return Err(TokenizerError::MissingData(
                                "Expected string tokens".into(),
                            ));
                        }
                    }
                }
                Ok(tokens)
            }
            _ => Err(TokenizerError::MissingData("Expected token array".into())),
        }
    }

    /// Load token scores from GGUF
    fn load_scores(gguf: &GgufFile, vocab_size: usize) -> Vec<f32> {
        let scores_value = gguf.data.metadata.get("tokenizer.ggml.scores");

        match scores_value {
            Some(MetadataValue::Array(arr)) => {
                let mut scores = Vec::with_capacity(arr.values.len());
                for value in &arr.values {
                    match value {
                        MetadataValue::Float32(f) => scores.push(*f),
                        _ => scores.push(0.0),
                    }
                }
                scores
            }
            _ => vec![0.0; vocab_size],
        }
    }

    /// Load token types from GGUF
    fn load_token_types(gguf: &GgufFile, vocab_size: usize) -> Vec<TokenType> {
        let types_value = gguf.data.metadata.get("tokenizer.ggml.token_type");

        match types_value {
            Some(MetadataValue::Array(arr)) => {
                let mut types = Vec::with_capacity(arr.values.len());
                for value in &arr.values {
                    let token_type = match value {
                        MetadataValue::Int32(t) => match *t {
                            1 => TokenType::Normal,
                            2 => TokenType::Unknown,
                            3 => TokenType::Control,
                            4 => TokenType::UserDefined,
                            6 => TokenType::Byte,
                            _ => TokenType::Normal,
                        },
                        _ => TokenType::Normal,
                    };
                    types.push(token_type);
                }
                types
            }
            _ => vec![TokenType::Normal; vocab_size],
        }
    }

    /// Load BPE merges from GGUF with priority ordering
    fn load_merges(
        gguf: &GgufFile,
        token_to_id: &HashMap<String, u32>,
    ) -> HashMap<(u32, u32), (u32, usize)> {
        let mut merges = HashMap::new();

        let merges_value = gguf.data.metadata.get("tokenizer.ggml.merges");

        if let Some(MetadataValue::Array(arr)) = merges_value {
            for (priority, value) in arr.values.iter().enumerate() {
                if let MetadataValue::String(merge_str) = value {
                    // Parse merge: "token1 token2"
                    let parts: Vec<&str> = merge_str.split(' ').collect();
                    if parts.len() == 2
                        && let (Some(&id1), Some(&id2)) =
                            (token_to_id.get(parts[0]), token_to_id.get(parts[1]))
                    {
                        // The merged result is typically the concatenation
                        let merged = format!("{}{}", parts[0], parts[1]);
                        if let Some(&merged_id) = token_to_id.get(&merged) {
                            merges.insert((id1, id2), (merged_id, priority));
                        }
                    }
                }
            }
        }

        merges
    }

    /// The `[CLS] $A [SEP]` template a WordPiece (BERT) GGUF implies through
    /// its `tokenizer.ggml.cls_token_id` / `tokenizer.ggml.seperator_token_id`
    /// keys (the GGUF spec's spelling), so a GGUF embedding model wraps its
    /// input exactly as its `tokenizer.json` would. Other tokenizers carry
    /// no template in GGUF.
    fn gguf_wordpiece_template(
        gguf: &GgufFile,
        tokenizer_type: TokenizerType,
    ) -> Option<PostProcessor> {
        if tokenizer_type != TokenizerType::WordPiece {
            return None;
        }
        let cls = gguf.data.get_u32("tokenizer.ggml.cls_token_id")?;
        let sep = gguf.data.get_u32("tokenizer.ggml.seperator_token_id")?;
        let special = |name: &str, token_id: u32| TemplateElement::SpecialToken {
            id: name.to_string(),
            token_id,
        };
        Some(PostProcessor::TemplateProcessing {
            single: vec![
                special("[CLS]", cls),
                TemplateElement::Sequence { type_id: 0 },
                special("[SEP]", sep),
            ],
            pair: vec![
                special("[CLS]", cls),
                TemplateElement::Sequence { type_id: 0 },
                special("[SEP]", sep),
                TemplateElement::Sequence { type_id: 1 },
                special("[SEP]", sep),
            ],
        })
    }

    /// Load special tokens from GGUF. A missing id key means the model has
    /// none ([`NO_TOKEN`]) — never a bare id 1/2, which is an ordinary piece
    /// in byte-level vocabs. The one exception is a legacy LLaMA
    /// SentencePiece file (`tokenizer.ggml.model == "llama"`) that omits the
    /// key: its control-typed `<s>`/`</s>` are the markers. llama-rs's own
    /// export never writes `"llama"` (it writes `"sentencepiece"`) and omits
    /// a key exactly when the model has no such token, so an exported model
    /// round-trips without gaining a BOS/EOS.
    fn load_special_tokens(
        gguf: &GgufFile,
        token_to_id: &HashMap<String, u32>,
        token_types: &[TokenType],
    ) -> SpecialTokens {
        let legacy_llama = gguf.data.get_string("tokenizer.ggml.model") == Some("llama");
        // Without a token_type array every token loads as Normal, so the
        // control-type requirement cannot be checked; a legacy file then
        // takes its markers by content alone.
        let has_types = gguf.data.metadata.contains_key("tokenizer.ggml.token_type");
        let control_marker = |names: &[&str]| {
            if !legacy_llama {
                return None;
            }
            conventional_special(token_to_id, names).filter(|&id| {
                !has_types || matches!(token_types.get(id as usize), Some(TokenType::Control))
            })
        };
        SpecialTokens {
            bos_token_id: gguf
                .data
                .get_u32("tokenizer.ggml.bos_token_id")
                .or_else(|| control_marker(CONVENTIONAL_BOS))
                .unwrap_or(NO_TOKEN),
            eos_token_id: gguf
                .data
                .get_u32("tokenizer.ggml.eos_token_id")
                .or_else(|| control_marker(CONVENTIONAL_EOS))
                .unwrap_or(NO_TOKEN),
            pad_token_id: gguf.data.get_u32("tokenizer.ggml.padding_token_id"),
            unk_token_id: gguf.data.get_u32("tokenizer.ggml.unknown_token_id"),
        }
    }

    /// Split text around control/special token strings.
    ///
    /// Scans `text` for any control token literal (e.g. `<|im_start|>`) and
    /// splits it into alternating Text / SpecialToken segments. Uses greedy
    /// longest-match so longer control tokens take priority.
    fn split_with_special_tokens<'a>(&self, text: &'a str) -> Vec<TextSegment<'a>> {
        if self.control_token_strings.is_empty() {
            return vec![TextSegment::Text(text)];
        }

        // One left-to-right pass: at each byte the trie walks only as far as
        // the text matches a control string and yields the longest one, so
        // the split is linear in the text (times the longest control
        // string), never a rescan of the rest of the text per match.
        let bytes = text.as_bytes();
        let mut segments = Vec::new();
        let mut text_start = 0;
        let mut i = 0;
        while i < bytes.len() {
            match self.control_token_strings.longest_prefix(&bytes[i..]) {
                // A control string is valid UTF-8 starting with a
                // non-continuation byte, so `i` is a char boundary.
                Some((len, tok_id)) => {
                    if i > text_start {
                        segments.push(TextSegment::Text(&text[text_start..i]));
                    }
                    segments.push(TextSegment::SpecialToken(tok_id));
                    i += len;
                    text_start = i;
                }
                None => i += 1,
            }
        }
        if text_start < bytes.len() {
            segments.push(TextSegment::Text(&text[text_start..]));
        }

        segments
    }

    /// Encode a plain text segment (no special tokens) using the appropriate algorithm.
    /// `space_prefix` is the SentencePiece "dummy prefix". It applies to the
    /// first text segment only: an added/control token inside the text splits
    /// the string, but the prefix belongs to the start of the whole prompt,
    /// not to each fragment (HuggingFace's `prepend_scheme = "first"`).
    ///
    /// `hf_prefix` gates a HuggingFace normalizer's `Prepend` and a
    /// pre-tokenizer's `add_prefix_space`, which HF applies to every piece
    /// between added tokens: false only for the first piece of a
    /// continuation, which carries on text already encoded.
    fn encode_text_segment(
        &self,
        text: &str,
        space_prefix: bool,
        hf_prefix: bool,
    ) -> TokenizerResult<Vec<u32>> {
        if text.is_empty() {
            return Ok(vec![]);
        }
        if self.normalizer.is_some() || self.pre_tokenizer.is_some() {
            let normalized = match &self.normalizer {
                Some(n) => n.apply(text, hf_prefix),
                None => text.to_string(),
            };
            let pre_tokens = match &self.pre_tokenizer {
                Some(pt) => pt.apply(&normalized, hf_prefix),
                None => vec![normalized],
            };
            let mut tokens = Vec::new();
            for pre_token in &pre_tokens {
                if pre_token.is_empty() {
                    continue;
                }
                match self.tokenizer_type {
                    TokenizerType::SentencePiece => {
                        tokens.extend(self.encode_unigram(pre_token)?);
                    }
                    TokenizerType::WordPiece => {
                        tokens.extend(self.encode_wordpiece(pre_token)?);
                    }
                    _ => {
                        tokens.extend(self.encode_bpe_pretokenized(pre_token)?);
                    }
                }
            }
            Ok(tokens)
        } else if !self.merges.is_empty() {
            self.encode_bpe(text, space_prefix)
        } else {
            self.encode_sentencepiece(text, space_prefix)
        }
    }

    /// Encode text to token IDs: the model's BOS (if it has one) when
    /// `add_bos`, then the text. No post-processor template is applied —
    /// a template may append specials (`<s> $A </s>`), and a generation
    /// prompt that ended in EOS would stop before its first token. Callers
    /// that want HuggingFace's full `add_special_tokens` wrapping (an
    /// embedding model's `[CLS] $A [SEP]`) use [`Self::encode_with_template`].
    pub fn encode(&self, text: &str, add_bos: bool) -> TokenizerResult<Vec<u32>> {
        let mut tokens = Vec::new();
        // Only a BOS the model defines; never the "no BOS" marker.
        if add_bos && let Some(bos) = self.special_tokens.bos() {
            tokens.push(bos);
        }
        self.encode_body(text, self.add_space_prefix, false, &mut tokens)?;
        Ok(tokens)
    }

    /// Whether a `TemplateProcessing` post-processor is configured (see
    /// [`Self::encode_with_template`]).
    pub fn has_post_processor_template(&self) -> bool {
        self.tiktoken.is_none()
            && matches!(
                self.post_processor,
                Some(PostProcessor::TemplateProcessing { .. })
            )
    }

    /// Encode `text` as HuggingFace does with `add_special_tokens=True`: a
    /// `TemplateProcessing` post-processor's single-sequence template wraps
    /// the text (e.g. `[CLS] $A [SEP]` for BERT-style embedding models).
    /// Without a template this is `encode(text, true)`.
    pub fn encode_with_template(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        if !self.has_post_processor_template() {
            return self.encode(text, true);
        }
        let body = self.encode(text, false)?;
        Ok(self.wrap_with_template(&body))
    }

    /// Special tokens the post-processor template adds around one sequence
    /// (0 without a template).
    pub fn template_overhead(&self) -> usize {
        match self.post_processor {
            Some(PostProcessor::TemplateProcessing { ref single, .. })
                if self.tiktoken.is_none() =>
            {
                single
                    .iter()
                    .filter(|e| matches!(e, TemplateElement::SpecialToken { .. }))
                    .count()
            }
            _ => 0,
        }
    }

    /// Wrap already-encoded `body` in the post-processor template (`body`
    /// unchanged without one), so a caller can truncate the body first and
    /// keep the template's specials, as HuggingFace does.
    pub fn wrap_with_template(&self, body: &[u32]) -> Vec<u32> {
        let single = match self.post_processor {
            Some(PostProcessor::TemplateProcessing { ref single, .. })
                if self.tiktoken.is_none() =>
            {
                single
            }
            _ => return body.to_vec(),
        };
        let mut processed = Vec::with_capacity(body.len() + single.len());
        for elem in single {
            match elem {
                TemplateElement::SpecialToken { token_id, .. } => {
                    processed.push(*token_id);
                }
                TemplateElement::Sequence { .. } => {
                    processed.extend(body);
                }
            }
        }
        processed
    }

    /// Encode `text` as a continuation of earlier text: like
    /// `encode(text, false)`, but without the SentencePiece dummy-space
    /// prefix, which belongs only at the very start of a sequence. Pieces
    /// of one prompt encoded as `encode(first, false)` followed by
    /// `encode_continuation(rest)` therefore get the prefix exactly once.
    pub fn encode_continuation(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        let mut tokens = Vec::new();
        self.encode_body(text, false, true, &mut tokens)?;
        Ok(tokens)
    }

    /// The text of `text` (no BOS, no template), appended to `tokens`:
    /// tiktoken's own encoder, or the segment encoder with `space_prefix`.
    /// `continuation` marks text that carries on an earlier piece of the
    /// same prompt: its first piece takes no HF prefix either.
    fn encode_body(
        &self,
        text: &str,
        space_prefix: bool,
        continuation: bool,
        tokens: &mut Vec<u32>,
    ) -> TokenizerResult<()> {
        if let Some(ref tt) = self.tiktoken {
            tokens.extend(tt.encode_with_specials(text)?);
            return Ok(());
        }
        self.encode_segments(text, space_prefix, continuation, tokens)
    }

    /// Text and control-token segments of `text`, appended to `tokens`.
    /// `space_prefix` applies the SentencePiece dummy space to the first
    /// text segment only.
    fn encode_segments(
        &self,
        text: &str,
        space_prefix: bool,
        continuation: bool,
        tokens: &mut Vec<u32>,
    ) -> TokenizerResult<()> {
        let segments = self.split_with_special_tokens(text);
        let mut first_text = true;
        for (i, segment) in segments.into_iter().enumerate() {
            match segment {
                TextSegment::Text(t) => {
                    // Only a piece at byte 0 of a continuation carries on
                    // earlier text; one after a control token starts a new
                    // piece, which HF prefixes as in the whole-text encode.
                    tokens.extend(self.encode_text_segment(
                        t,
                        space_prefix && first_text,
                        !(continuation && i == 0),
                    )?);
                    first_text = false;
                }
                TextSegment::SpecialToken(id) => {
                    tokens.push(id);
                }
            }
        }
        Ok(())
    }

    /// SentencePiece encoding using greedy longest-match algorithm
    fn encode_sentencepiece(&self, text: &str, space_prefix: bool) -> TokenizerResult<Vec<u32>> {
        let mut result = Vec::new();

        // Add space prefix for LLaMA-style tokenizers (when configured)
        let text_with_prefix = if space_prefix {
            format!(" {}", text)
        } else {
            text.to_string()
        };
        let chars: Vec<char> = text_with_prefix.chars().collect();
        let mut pos = 0;
        // No piece is longer than this, so no longer substring is tried: the
        // match is linear in the text (times the longest piece), not
        // quadratic in a long word.
        let max_piece = self.max_piece_chars;
        let mut substr = String::new();
        let mut spm_str = String::new();
        let mut dropped_chars = 0usize;

        while pos < chars.len() {
            let mut best_len = 0;
            let mut best_id = None;

            // Try to find the longest matching token starting at current position
            // Try lengths from longest to shortest for efficiency
            let last = chars.len().min(pos + max_piece);
            // The longest candidate is refilled once per position (into two
            // buffers reused across the whole text), with and without the
            // SentencePiece space marker, then shrunk one char at a time.
            substr.clear();
            substr.extend(&chars[pos..last]);
            spm_str.clear();
            spm_str.extend(
                chars[pos..last]
                    .iter()
                    .map(|&c| if c == ' ' { '▁' } else { c }),
            );
            for end in (pos + 1..=last).rev() {
                // Try with SentencePiece space marker
                if let Some(&id) = self.token_to_id.get(&spm_str) {
                    best_len = end - pos;
                    best_id = Some(id);
                    break; // Found longest match
                }

                // Try original string
                if let Some(&id) = self.token_to_id.get(&substr) {
                    best_len = end - pos;
                    best_id = Some(id);
                    break; // Found longest match
                }
                substr.pop();
                spm_str.pop();
            }

            if let Some(id) = best_id {
                result.push(id);
                pos += best_len;
            } else {
                // Fallback: try single character with byte fallback
                let ch = chars[pos];
                let ch_str = ch.to_string();

                // Try as SentencePiece space
                if ch == ' '
                    && let Some(&id) = self.token_to_id.get("▁")
                {
                    result.push(id);
                    pos += 1;
                    continue;
                }

                // Try as regular character
                if let Some(&id) = self.token_to_id.get(&ch_str) {
                    result.push(id);
                    pos += 1;
                    continue;
                }

                // Byte-level fallback: every UTF-8 byte as its `<0xNN>` piece.
                // A character whose bytes are not all covered is one unk
                // token (as SentencePiece maps an unknown character), or,
                // with no unk either, is skipped like an unk-less HF
                // vocabulary: counted and logged below, never silently.
                let start = result.len();
                let mut all_bytes = true;
                for byte in ch_str.as_bytes() {
                    let byte_token = format!("<0x{:02X}>", byte);
                    if let Some(&id) = self.token_to_id.get(&byte_token) {
                        result.push(id);
                    } else {
                        all_bytes = false;
                        break;
                    }
                }
                if !all_bytes {
                    result.truncate(start);
                    if let Some(unk_id) = self.special_tokens.unk_token_id {
                        result.push(unk_id);
                    } else {
                        dropped_chars += 1;
                    }
                }
                pos += 1;
            }
        }

        if dropped_chars > 0 {
            tracing::warn!(
                dropped_chars,
                "characters with no vocabulary piece, byte fallback or unk token were skipped"
            );
        }
        Ok(result)
    }

    /// BPE encoding algorithm
    fn encode_bpe(&self, text: &str, space_prefix: bool) -> TokenizerResult<Vec<u32>> {
        if self.gpt2_byte_to_unicode.is_some() {
            return self.encode_bpe_gpt2(text);
        }

        let mut result = Vec::new();

        let text_with_prefix = if space_prefix && !text.starts_with(' ') && !text.is_empty() {
            format!(" {}", text)
        } else {
            text.to_string()
        };

        for segment in self.split_into_segments(&text_with_prefix) {
            if segment.is_empty() {
                continue;
            }

            if let Some(&id) = self.token_to_id.get(&segment) {
                result.push(id);
                continue;
            }

            let mut tokens = self.text_to_initial_tokens(&segment)?;
            self.apply_bpe_merges(&mut tokens);
            result.extend(tokens);
        }

        Ok(result)
    }

    /// GPT-2 byte-level BPE encoding.
    ///
    /// Converts input bytes through the GPT-2 byte→unicode mapping, splits
    /// into pretokenized segments, and applies BPE merges on each.
    fn encode_bpe_gpt2(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        let b2u = self.gpt2_byte_to_unicode.as_ref().unwrap();
        let mut result = Vec::new();

        for segment in self.gpt2_pretokenize(text)? {
            if segment.is_empty() {
                continue;
            }

            let mapped: String = segment
                .as_bytes()
                .iter()
                .map(|&b| b2u[b as usize])
                .collect();

            if let Some(&id) = self.token_to_id.get(&mapped) {
                result.push(id);
                continue;
            }

            let mut tokens: Vec<u32> = Vec::with_capacity(mapped.len());
            for ch in mapped.chars() {
                let ch_str = ch.to_string();
                if let Some(&id) = self.token_to_id.get(&ch_str) {
                    tokens.push(id);
                } else if let Some(unk_id) = self.special_tokens.unk_token_id {
                    tokens.push(unk_id);
                }
            }

            self.apply_bpe_merges(&mut tokens);
            result.extend(tokens);
        }

        Ok(result)
    }

    /// GPT-2/Qwen byte-level pre-tokenization: the split HuggingFace's
    /// `ByteLevel` pre-tokenizer performs before the byte<->unicode mapping.
    ///
    /// The pattern is the GPT-4-style one Qwen (and DeepSeek, StarCoder)
    /// declare in `tokenizer.json`, not the word/digit heuristic this used to
    /// approximate. The difference is observable: that heuristic split `"(n"`
    /// into `"("` and `"n"` and `"):"` into `")"` and `":"`, so
    /// `def fibonacci(n):` tokenized to six ids where the reference gives
    /// four, and generating from a raw prompt then diverged from a forward
    /// over the reference ids.
    fn gpt2_pretokenize(&self, text: &str) -> TokenizerResult<Vec<String>> {
        use fancy_regex::Regex;
        use std::sync::OnceLock;

        // Qwen's `Split` pattern (from its `tokenizer.json`): contractions,
        // an optional leading non-letter before a letter run, single-digit
        // `\p{N}`, a punctuation run, and whitespace.
        const QWEN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        // DeepSeek's `Split` groups up to three digits.
        const DEEPSEEK: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        // GPT-2/StarCoder group a whole digit run and attach spaces to
        // words. Their reference regex is case-sensitive, so no `(?i:)`.
        const GPT2: &str =
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

        let pattern = match self.byte_level_pre.as_deref() {
            // DeepSeek and LLaMA-3 both group up to three digits.
            Some(p) if p.starts_with("deepseek") || p.starts_with("llama") => DEEPSEEK,
            Some("gpt-2" | "gpt2" | "starcoder") => GPT2,
            // Qwen (and any unnamed family): Qwen dominates this crate's
            // byte-level checkpoints, and this is the pattern the model
            // declares, so it is the safe default.
            _ => QWEN,
        };

        static QWEN_RE: OnceLock<Regex> = OnceLock::new();
        static DEEPSEEK_RE: OnceLock<Regex> = OnceLock::new();
        static GPT2_RE: OnceLock<Regex> = OnceLock::new();
        let re = match pattern {
            DEEPSEEK => {
                DEEPSEEK_RE.get_or_init(|| Regex::new(pattern).expect("deepseek pre-tokenizer"))
            }
            GPT2 => GPT2_RE.get_or_init(|| Regex::new(pattern).expect("gpt2 pre-tokenizer")),
            _ => QWEN_RE.get_or_init(|| Regex::new(pattern).expect("qwen pre-tokenizer")),
        };

        let mut chunks = Vec::new();
        let mut last = 0usize;
        for m in re.find_iter(text) {
            let m =
                m.map_err(|e| TokenizerError::EncodingError(format!("pre-tokenizer regex: {e}")))?;
            if m.start() > last {
                // The alternation covers every character class, so a gap
                // should not occur; keep an unmatched span rather than drop
                // it, so a surprising input cannot silently lose text.
                chunks.push(text[last..m.start()].to_string());
            }
            chunks.push(m.as_str().to_string());
            last = m.end();
        }
        if last < text.len() {
            chunks.push(text[last..].to_string());
        }
        Ok(chunks)
    }

    /// Apply BPE merges iteratively until no more merges are possible.
    /// Apply BPE merges: repeatedly merge the adjacent pair with the lowest
    /// merge priority, the leftmost among equals, until none applies.
    ///
    /// O(n log n) in the symbol count: a min-heap of candidate pairs over a
    /// linked list of symbols, with stale candidates (a side already merged
    /// away or changed) skipped when popped. A single long pre-token (one
    /// 100k-letter "word") stays fast; the naive rescan-and-remove loop was
    /// quadratic.
    fn apply_bpe_merges(&self, tokens: &mut Vec<u32>) {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;

        let n = tokens.len();
        if n < 2 {
            return;
        }
        let mut next: Vec<usize> = (1..=n).collect(); // n = end
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect(); // usize::MAX = none
        let mut alive = vec![true; n];
        // (priority, left position, left id, right id): the heap pops the
        // lowest priority, then the leftmost position.
        let mut heap: BinaryHeap<Reverse<(usize, usize, u32, u32)>> = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<Reverse<(usize, usize, u32, u32)>>,
                    tokens: &[u32],
                    left: usize,
                    right: usize| {
            if let Some(&(_, priority)) = self.merges.get(&(tokens[left], tokens[right])) {
                heap.push(Reverse((priority, left, tokens[left], tokens[right])));
            }
        };
        for i in 0..n - 1 {
            push(&mut heap, tokens, i, i + 1);
        }
        while let Some(Reverse((_, left, left_id, right_id))) = heap.pop() {
            let right = next[left];
            // Stale: a side was merged away, or the pair has since changed.
            if !alive[left] || right >= n || tokens[left] != left_id || tokens[right] != right_id {
                continue;
            }
            let Some(&(merged, _)) = self.merges.get(&(left_id, right_id)) else {
                continue;
            };
            tokens[left] = merged;
            alive[right] = false;
            let after = next[right];
            next[left] = after;
            if after < n {
                prev[after] = left;
            }
            let before = prev[left];
            if before != usize::MAX {
                push(&mut heap, tokens, before, left);
            }
            if after < n {
                push(&mut heap, tokens, left, after);
            }
        }
        let mut out = Vec::with_capacity(n);
        let mut i = 0;
        while i < n {
            out.push(tokens[i]);
            i = next[i];
        }
        *tokens = out;
    }

    /// The reference merge loop (rescan and remove), kept to check
    /// [`Self::apply_bpe_merges`] against.
    #[cfg(test)]
    fn apply_bpe_merges_reference(&self, tokens: &mut Vec<u32>) {
        loop {
            if tokens.len() < 2 {
                break;
            }
            let mut best_merge: Option<(usize, u32, usize)> = None;
            for i in 0..tokens.len() - 1 {
                let pair = (tokens[i], tokens[i + 1]);
                if let Some(&(merged_id, priority)) = self.merges.get(&pair)
                    && (best_merge.is_none() || priority < best_merge.unwrap().2)
                {
                    best_merge = Some((i, merged_id, priority));
                }
            }
            match best_merge {
                Some((pos, merged_id, _)) => {
                    tokens[pos] = merged_id;
                    tokens.remove(pos + 1);
                }
                None => break,
            }
        }
    }

    /// Split text into segments for non-GPT-2 BPE processing
    /// Split text into segments for SentencePiece-style BPE.
    ///
    /// Spaces are prepended to the FOLLOWING word (not appended to the
    /// preceding one), matching the SentencePiece convention where "▁"
    /// marks the start of a new word.
    fn split_into_segments(&self, text: &str) -> Vec<String> {
        let mut segments = Vec::new();
        let mut current = String::new();

        for ch in text.chars() {
            // When we hit a space/whitespace: if there's accumulated text,
            // push it as a segment. Then start a new segment with the space.
            if ch.is_whitespace() {
                if !current.is_empty() {
                    segments.push(current.clone());
                    current.clear();
                }
                current.push(ch);
            } else if ch.is_ascii_punctuation() {
                // Punctuation: flush current, push punctuation as its own segment
                if !current.is_empty() {
                    segments.push(current.clone());
                    current.clear();
                }
                segments.push(ch.to_string());
            } else {
                current.push(ch);
            }
        }

        if !current.is_empty() {
            segments.push(current);
        }

        segments
    }

    /// Convert text segment to initial token sequence (non-GPT-2 path)
    fn text_to_initial_tokens(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        let mut tokens = Vec::new();

        for ch in text.chars() {
            let ch_str = ch.to_string();

            if let Some(&id) = self.token_to_id.get(&ch_str) {
                tokens.push(id);
                continue;
            }

            if ch == ' '
                && let Some(&id) = self.token_to_id.get("▁")
            {
                tokens.push(id);
                continue;
            }

            for byte in ch_str.as_bytes() {
                let byte_token = format!("<0x{:02X}>", byte);
                if let Some(&id) = self.token_to_id.get(&byte_token) {
                    tokens.push(id);
                } else if let Some(unk_id) = self.special_tokens.unk_token_id {
                    tokens.push(unk_id);
                }
            }
        }

        Ok(tokens)
    }

    /// Unigram encoding using Viterbi algorithm (for HuggingFace Unigram models)
    fn encode_unigram(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        if text.is_empty() {
            return Ok(vec![]);
        }

        let char_boundaries: Vec<usize> = text
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(text.len()))
            .collect();
        let n = char_boundaries.len() - 1;

        const NEG_INF: f64 = -1e18;
        let mut best_score = vec![NEG_INF; n + 1];
        let mut best_path: Vec<Option<(u32, usize)>> = vec![None; n + 1];
        best_score[0] = 0.0;

        let max_token_chars = 128;

        for end in 1..=n {
            let end_byte = char_boundaries[end];
            let min_start = end.saturating_sub(max_token_chars);

            for start in (min_start..end).rev() {
                if best_score[start] <= NEG_INF {
                    continue;
                }
                let start_byte = char_boundaries[start];
                let substr = &text[start_byte..end_byte];

                if let Some(&id) = self.token_to_id.get(substr) {
                    let score = *self.scores.get(id as usize).unwrap_or(&0.0) as f64;
                    let candidate = best_score[start] + score;
                    if candidate > best_score[end] {
                        best_score[end] = candidate;
                        best_path[end] = Some((id, start));
                    }
                }
            }

            // Single-char byte fallback if no token found
            if best_path[end].is_none() && best_score[end - 1] > NEG_INF {
                let start_byte = char_boundaries[end - 1];
                let end_byte_val = char_boundaries[end];
                let ch_str = &text[start_byte..end_byte_val];

                if let Some(&id) = self.token_to_id.get(ch_str) {
                    let score = *self.scores.get(id as usize).unwrap_or(&-10.0) as f64;
                    best_score[end] = best_score[end - 1] + score;
                    best_path[end] = Some((id, end - 1));
                } else {
                    // Try byte-level fallback tokens
                    for byte in ch_str.as_bytes() {
                        let byte_token = format!("<0x{:02X}>", byte);
                        if let Some(&id) = self.token_to_id.get(&byte_token) {
                            let score = *self.scores.get(id as usize).unwrap_or(&-10.0) as f64;
                            let candidate = best_score[end - 1] + score;
                            if candidate > best_score[end] {
                                best_score[end] = candidate;
                                best_path[end] = Some((id, end - 1));
                            }
                        }
                    }
                }
            }
        }

        if best_score[n] <= NEG_INF {
            return self.encode_unigram_fallback(text);
        }

        let mut result = Vec::new();
        let mut pos = n;
        while pos > 0 {
            if let Some((token_id, start)) = best_path[pos] {
                result.push(token_id);
                pos = start;
            } else {
                break;
            }
        }
        result.reverse();
        Ok(result)
    }

    /// Fallback for Unigram when Viterbi cannot find a complete path
    fn encode_unigram_fallback(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        let mut result = Vec::new();
        for ch in text.chars() {
            let ch_str = ch.to_string();
            if let Some(&id) = self.token_to_id.get(&ch_str) {
                result.push(id);
            } else {
                for byte in ch_str.as_bytes() {
                    let byte_token = format!("<0x{:02X}>", byte);
                    if let Some(&id) = self.token_to_id.get(&byte_token) {
                        result.push(id);
                    } else if let Some(unk_id) = self.special_tokens.unk_token_id {
                        result.push(unk_id);
                    }
                }
            }
        }
        Ok(result)
    }

    /// WordPiece encoding using greedy longest-match with continuation prefix
    fn encode_wordpiece(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        if text.is_empty() {
            return Ok(vec![]);
        }

        let mut result = Vec::new();
        let chars: Vec<char> = text.chars().collect();

        // WordPiece operates on whitespace-split words
        let words: Vec<String> = text.split_whitespace().map(|s| s.to_string()).collect();
        let words = if words.is_empty() {
            vec![text.to_string()]
        } else {
            words
        };

        for word in &words {
            let word_chars: Vec<char> = word.chars().collect();
            if word_chars.len() > 200 {
                if let Some(unk_id) = self.special_tokens.unk_token_id {
                    result.push(unk_id);
                }
                continue;
            }

            let mut start = 0;
            let mut is_first_subword = true;

            while start < word_chars.len() {
                let mut end = word_chars.len();
                let mut found = false;

                while start < end {
                    let substr: String = word_chars[start..end].iter().collect();
                    let candidate = if is_first_subword {
                        substr.clone()
                    } else {
                        format!("{}{}", self.wordpiece_prefix, substr)
                    };

                    if let Some(&id) = self.token_to_id.get(&candidate) {
                        result.push(id);
                        found = true;
                        break;
                    }
                    end -= 1;
                }

                if !found {
                    if let Some(unk_id) = self.special_tokens.unk_token_id {
                        result.push(unk_id);
                    }
                    break;
                }

                start = end;
                is_first_subword = false;
            }
        }

        let _ = chars; // suppress unused warning from pre-existing binding
        Ok(result)
    }

    /// BPE encoding for a pre-tokenized segment (no further splitting)
    fn encode_bpe_pretokenized(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        // Byte-level BPE vocabularies store the GPT-2 byte→unicode form
        // ("Ġcapital", not " capital"). Map the raw piece first or every
        // space-carrying token misses the vocab and falls apart into
        // character tokens (observed against deepseek-v2-lite).
        if let Some(b2u) = self.gpt2_byte_to_unicode.as_ref() {
            let mapped: String = text.as_bytes().iter().map(|&b| b2u[b as usize]).collect();
            if let Some(&id) = self.token_to_id.get(&mapped) {
                return Ok(vec![id]);
            }
            let mut tokens = self.text_to_initial_tokens(&mapped)?;
            self.apply_bpe_merges(&mut tokens);
            return Ok(tokens);
        }

        if let Some(&id) = self.token_to_id.get(text) {
            return Ok(vec![id]);
        }

        let mut tokens = self.text_to_initial_tokens(text)?;
        self.apply_bpe_merges(&mut tokens);
        Ok(tokens)
    }

    /// Decode token IDs to text
    pub fn decode(&self, tokens: &[u32]) -> TokenizerResult<String> {
        // The streaming decoder folded over the tokens, then finished: one
        // rule (every tokenizer family) for byte fallback, special tokens,
        // unused ids and text boundaries, so a batch decode is exactly the
        // concatenation a stream would produce.
        let mut pending = Vec::new();
        let mut text = String::new();
        for &token_id in tokens {
            self.decode_token_streaming_into(token_id, &mut pending, &mut text)?;
        }
        drain_utf8_lossy_into(&mut pending, &mut text);
        Ok(text)
    }

    /// Decode a single token to string
    pub fn decode_token(&self, token_id: u32) -> TokenizerResult<String> {
        self.decode(&[token_id])
    }

    /// Decode a single token in streaming mode, handling incomplete UTF-8 sequences.
    ///
    /// For GPT-2 byte-level tokenizers, multi-byte UTF-8 characters (like emoji)
    /// may be split across multiple tokens. This method accumulates raw bytes in
    /// `pending` and returns text once complete UTF-8 code points are formed.
    /// A special/control token or a whole-text SentencePiece piece ends any
    /// byte sequence before it, so unfinished bytes there come out as U+FFFD
    /// (never after later text); invalid bytes become U+FFFD immediately.
    /// Finish a stream by decoding what is left in `pending` lossily.
    pub fn decode_token_streaming(
        &self,
        token_id: u32,
        pending: &mut Vec<u8>,
    ) -> TokenizerResult<String> {
        let mut out = String::new();
        self.decode_token_streaming_into(token_id, pending, &mut out)?;
        Ok(out)
    }

    /// End a [`Self::decode_token_streaming`] stream: whatever bytes are
    /// still pending (an unfinished UTF-8 character when generation stopped
    /// mid-character) come out lossily as U+FFFD, never dropped.
    pub fn finish_streaming(&self, pending: &mut Vec<u8>) -> String {
        let mut out = String::new();
        drain_utf8_lossy_into(pending, &mut out);
        out
    }

    /// [`Self::decode_token_streaming`] appending to `out` in place.
    pub fn decode_token_streaming_into(
        &self,
        token_id: u32,
        pending: &mut Vec<u8>,
        out: &mut String,
    ) -> TokenizerResult<()> {
        if let Some(ref tt) = self.tiktoken {
            return tt.decode_token_into(token_id, pending, out);
        }
        if self.decodes_as_special(token_id) {
            // A special token ends any byte sequence before it: finish the
            // pending bytes here, never joined with bytes that follow it.
            drain_utf8_lossy_into(pending, out);
            return Ok(());
        }

        match self.raw_piece(token_id) {
            None => Err(TokenizerError::InvalidToken(format!(
                "Unknown token ID: {}",
                token_id
            ))),
            // Bytes join any pending ones into characters (written straight
            // into the caller's buffer: no per-token allocation).
            Some(piece @ (RawPiece::Byte(_) | RawPiece::ByteLevel(_))) => {
                self.append_raw_bytes(&piece, pending);
                flush_valid_utf8_into(pending, out);
                Ok(())
            }
            // SentencePiece: a text piece ends any byte sequence before it, so
            // finish the pending bytes first and keep the model's order.
            Some(RawPiece::Text(text)) => {
                drain_utf8_lossy_into(pending, out);
                out.extend(text.chars().map(|c| if c == '\u{2581}' { ' ' } else { c }));
                Ok(())
            }
        }
    }

    /// What a (non-special, non-tiktoken) token contributes to the decoded
    /// text: raw bytes that join neighbours into characters (a `<0xNN>`
    /// byte-fallback piece, a GPT-2 byte-level piece), or a SentencePiece
    /// text piece (`▁` as a space) that ends any pending bytes. `None` for an
    /// id past the vocabulary. The one byte rule the streaming decode and the
    /// grammar's raw bytes share.
    fn raw_piece(&self, id: u32) -> Option<RawPiece<'_>> {
        let token_str = self.id_to_token.get(id as usize)?;
        if token_str.starts_with("<0x")
            && token_str.ends_with('>')
            && token_str.len() == 6
            && let Ok(byte) = u8::from_str_radix(&token_str[3..5], 16)
        {
            return Some(RawPiece::Byte(byte));
        }
        if self.gpt2_unicode_to_byte.is_some() {
            return Some(RawPiece::ByteLevel(token_str));
        }
        Some(RawPiece::Text(token_str))
    }

    /// Append the raw bytes of a byte piece to `bytes`: the byte itself, or
    /// each GPT-2 byte-level char mapped to its byte.
    fn append_raw_bytes(&self, piece: &RawPiece<'_>, bytes: &mut Vec<u8>) {
        match piece {
            RawPiece::Byte(b) => bytes.push(*b),
            RawPiece::ByteLevel(s) => {
                let u2b = self.gpt2_unicode_to_byte.as_ref();
                for ch in s.chars() {
                    match u2b.and_then(|m| m.get(&ch)) {
                        Some(&b) => bytes.push(b),
                        None => {
                            let mut buf = [0u8; 4];
                            bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
            }
            RawPiece::Text(s) => {
                for ch in s.chars() {
                    let c = if ch == '\u{2581}' { ' ' } else { ch };
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
    }

    /// Whether `id` ends generation: the EOS or one of the extra
    /// end-of-generation ids. Never true for [`NO_TOKEN`].
    pub fn is_eos(&self, id: u32) -> bool {
        id != NO_TOKEN
            && (id == self.special_tokens.eos_token_id || self.extra_eos_ids.contains(&id))
    }

    /// Every end-of-generation id: the EOS (when the model has one) then
    /// the extra ids — the set [`Self::is_eos`] tests against.
    pub fn eos_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self.special_tokens.eos().into_iter().collect();
        ids.extend_from_slice(&self.extra_eos_ids);
        ids
    }

    /// End-of-generation ids beyond the EOS.
    pub fn extra_eos_ids(&self) -> &[u32] {
        &self.extra_eos_ids
    }

    /// Set the end-of-generation ids beyond the EOS (the EOS itself,
    /// [`NO_TOKEN`] and ids outside the vocabulary are dropped, duplicates
    /// removed). Token types are left alone: generation stops before an
    /// end id is rendered, and re-typing an ordinary piece as control would
    /// make user text containing it encode as the end id.
    pub fn set_extra_eos_ids(&mut self, ids: impl IntoIterator<Item = u32>) {
        let eos = self.special_tokens.eos_token_id;
        let mut extra: Vec<u32> = Vec::new();
        for id in ids {
            if id != NO_TOKEN
                && id != eos
                && (id as usize) < self.vocab_size
                && !extra.contains(&id)
            {
                extra.push(id);
            }
        }
        self.extra_eos_ids = extra;
        self.clear_grammar_vocab_cache();
    }

    /// Record `id` (just named BOS/EOS) as a plain special when it is an
    /// ordinary vocab piece.
    pub(crate) fn note_plain_special(&mut self, id: u32) {
        if self.get_token_type(id) == TokenType::Normal && !self.plain_special_ids.contains(&id) {
            self.plain_special_ids.push(id);
            self.clear_grammar_vocab_cache();
        }
    }

    /// Get token string by ID
    pub fn get_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(id as usize).map(|s| s.as_str())
    }

    /// The decoded grammar vocabulary for a model with `vocab_size` logits:
    /// the decoded piece of every tokenizer id (special and control ids empty, a partial-UTF-8 piece with its raw bytes), and an empty piece
    /// (never admissible) for a padded id past the tokenizer. The one
    /// builder and cache both `Engine` and the OpenAI server use, so their
    /// grammar masks cannot drift. The first call is CPU work proportional
    /// to the vocabulary; later calls share the cached `Arc`.
    pub(crate) fn grammar_vocab(
        &self,
        vocab_size: usize,
    ) -> std::sync::Arc<crate::sampling::grammar::GrammarVocab> {
        // One build per key; concurrent first callers for a key wait for
        // that one build (the map lock is held only to fetch the cell).
        let cell = self.grammar_vocab_cell(vocab_size);
        std::sync::Arc::clone(cell.get_or_init(|| self.build_grammar_vocab(vocab_size)))
    }

    /// [`Self::grammar_vocab`] if it is already built, without blocking:
    /// the fast path for a caller on an async runtime.
    #[cfg(feature = "server")]
    pub(crate) fn cached_grammar_vocab(
        &self,
        vocab_size: usize,
    ) -> Option<std::sync::Arc<crate::sampling::grammar::GrammarVocab>> {
        self.grammar_vocab_cell(vocab_size).get().cloned()
    }

    /// The cache cell for `vocab_size` under the current special tokens
    /// (they decide which ids decode to nothing), so a change to them can
    /// never be served a stale vocabulary.
    fn grammar_vocab_cell(&self, vocab_size: usize) -> GrammarVocabCell {
        let st = &self.special_tokens;
        let key = GrammarVocabKey {
            vocab_size,
            specials: (
                st.bos_token_id,
                st.eos_token_id,
                st.pad_token_id,
                st.unk_token_id,
            ),
        };
        let mut cache = self
            .grammar_vocab_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::sync::Arc::clone(cache.entry(key).or_default())
    }

    /// Drop every cached grammar vocabulary (a mutation changed how pieces
    /// decode).
    fn clear_grammar_vocab_cache(&mut self) {
        self.grammar_vocab_cache
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    fn build_grammar_vocab(
        &self,
        vocab_size: usize,
    ) -> std::sync::Arc<crate::sampling::grammar::GrammarVocab> {
        let mut partial = HashMap::new();
        let pieces: Vec<String> = (0..vocab_size as u32)
            .map(|id| {
                let Some(raw) = self.token_raw_bytes(id) else {
                    return String::new();
                };
                match std::str::from_utf8(&raw) {
                    Ok(text) => text.to_string(),
                    // Only part of a UTF-8 character (a byte-fallback byte, a
                    // byte-level fragment, continuation bytes included): the
                    // grammar masks and records it through these bytes, as
                    // the character they complete.
                    Err(_) => {
                        let piece = String::from_utf8_lossy(&raw).into_owned();
                        partial.insert(id, raw.into_boxed_slice());
                        piece
                    }
                }
            })
            .collect();
        std::sync::Arc::new(crate::sampling::grammar::GrammarVocab {
            pieces: pieces.into(),
            partial: std::sync::Arc::new(partial),
        })
    }

    /// The raw bytes token `id` contributes to the decoded text, exactly
    /// what the streaming decode appends (before UTF-8 assembly), or `None`
    /// for an id that contributes no text (special, control, absent, past
    /// the tokenizer). The one source of a grammar's byte-level view.
    fn token_raw_bytes(&self, id: u32) -> Option<Vec<u8>> {
        if (id as usize) >= self.vocab_size || self.decodes_as_special(id) {
            return None;
        }
        if let Some(ref tt) = self.tiktoken {
            return tt.bytes_of(id).map(<[u8]>::to_vec);
        }
        // The decoder's own rule (`raw_piece`), never a second copy of it.
        let mut bytes = Vec::new();
        self.append_raw_bytes(&self.raw_piece(id)?, &mut bytes);
        (!bytes.is_empty()).then_some(bytes)
    }

    /// Get token ID by string
    pub fn get_token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Get token type
    pub fn get_token_type(&self, id: u32) -> TokenType {
        self.token_types
            .get(id as usize)
            .copied()
            .unwrap_or(TokenType::Normal)
    }

    /// Whether `id` decodes to no text at all (a special or control token):
    /// what a caller re-injecting marker text keys on.
    #[cfg(feature = "server")]
    pub(crate) fn decodes_silently(&self, id: u32) -> bool {
        self.decodes_as_special(id)
    }

    /// Whether decoding drops `id`'s text: a control token, or a special
    /// token that is not one of [`Self::plain_special_ids`] (an ordinary
    /// piece named BOS/EOS decodes as text, so text round-trips). A tiktoken
    /// vocabulary decodes by its own rule (silent only for its registered
    /// specials, whatever the GGUF token types say), so it answers by that
    /// rule: this predicate always agrees with what the decoder emits.
    fn decodes_as_special(&self, id: u32) -> bool {
        if let Some(ref tt) = self.tiktoken {
            return tt.id_to_special.contains_key(&id);
        }
        self.get_token_type(id) == TokenType::Control
            || (self.is_special_token(id) && !self.plain_special_ids.contains(&id))
    }

    /// Check if a token is a special token
    pub fn is_special_token(&self, id: u32) -> bool {
        id == self.special_tokens.bos_token_id
            || id == self.special_tokens.eos_token_id
            || self.special_tokens.pad_token_id == Some(id)
            || self.special_tokens.unk_token_id == Some(id)
            || self
                .tiktoken
                .as_ref()
                .is_some_and(|tt| tt.id_to_special.contains_key(&id))
    }

    /// Load tokenizer from a HuggingFace `tokenizer.json` file
    ///
    /// This parses the JSON format used by HuggingFace tokenizers (the `tokenizers` library).
    /// Supports BPE models which cover LLaMA, Mistral, Qwen, and most modern LLMs.
    pub fn from_hf_json(path: impl AsRef<std::path::Path>) -> TokenizerResult<Self> {
        let path = path.as_ref();
        let data = std::fs::read_to_string(path)
            .map_err(|e| TokenizerError::MissingData(format!("{}: {}", path.display(), e)))?;

        let mut tok = Self::from_hf_json_str(&data)?;

        // tokenizer_config.json is the authoritative source for BOS/EOS —
        // added_tokens content heuristics can't cover arbitrary marker names
        // (DeepSeek uses <｜begin▁of▁sentence｜> / <｜end▁of▁sentence｜>,
        // which left the defaults bos=1/eos=2 in place: generation never
        // stopped at the real EOS and then failed to decode it).
        if let Some(dir) = path.parent() {
            let config_path = dir.join("tokenizer_config.json");
            if let Ok(config_str) = std::fs::read_to_string(&config_path)
                && let Ok(config) = serde_json::from_str::<serde_json::Value>(&config_str)
            {
                // Fields are either a plain string or an AddedToken object
                // with a "content" key.
                let token_content = |v: &serde_json::Value| -> Option<String> {
                    v.as_str()
                        .map(str::to_string)
                        .or_else(|| v.get("content")?.as_str().map(str::to_string))
                };
                if let Some(stated) = config.get("add_bos_token").and_then(|v| v.as_bool()) {
                    tok.add_bos_hint = Some(stated);
                }
                match config.get("bos_token") {
                    // `"bos_token": null`: the model has no BOS.
                    Some(serde_json::Value::Null) => {
                        tok.special_tokens.bos_token_id = NO_TOKEN;
                        tok.has_explicit_bos = false;
                    }
                    Some(v) => {
                        let name = token_content(v);
                        match name
                            .as_deref()
                            .and_then(|b| tok.token_to_id.get(b).copied())
                        {
                            Some(id) => {
                                tok.special_tokens.bos_token_id = id;
                                tok.has_explicit_bos = true;
                                tok.note_plain_special(id);
                            }
                            None => tracing::warn!(
                                "tokenizer_config.json bos_token {name:?} is not in the vocabulary; \
                                 keeping BOS {:?}",
                                tok.special_tokens.bos()
                            ),
                        }
                    }
                    None => {}
                }
                match config.get("eos_token") {
                    Some(serde_json::Value::Null) => {
                        tok.special_tokens.eos_token_id = NO_TOKEN;
                    }
                    Some(v) => {
                        let name = token_content(v);
                        match name
                            .as_deref()
                            .and_then(|e| tok.token_to_id.get(e).copied())
                        {
                            Some(id) => {
                                tok.special_tokens.eos_token_id = id;
                                tok.note_plain_special(id);
                            }
                            None => tracing::warn!(
                                "tokenizer_config.json eos_token {name:?} is not in the vocabulary; \
                                 keeping EOS {:?}",
                                tok.special_tokens.eos()
                            ),
                        }
                    }
                    None => {}
                }
            }
        }

        Ok(tok)
    }

    /// Load a TikToken tokenizer (`tiktoken.model` + sibling
    /// `tokenizer_config.json` for special tokens). Used by Moonshot
    /// releases (Moonlight, Kimi K2) that don't ship a tokenizer.json.
    pub fn from_tiktoken(model_path: impl AsRef<std::path::Path>) -> TokenizerResult<Self> {
        let model_path = model_path.as_ref();
        let content = std::fs::read_to_string(model_path)
            .map_err(|e| TokenizerError::MissingData(format!("{}: {}", model_path.display(), e)))?;
        let mut vocab = tiktoken::TikTokenVocab::parse(&content)?;

        let mut bos_token_id = None;
        let mut eos_token_id = None;
        let mut max_id = vocab.id_to_bytes.len() as u32;
        if let Some(dir) = model_path.parent() {
            let config_path = dir.join("tokenizer_config.json");
            if let Ok(config_str) = std::fs::read_to_string(&config_path)
                && let Ok(config) = serde_json::from_str::<serde_json::Value>(&config_str)
            {
                if let Some(added) = config
                    .get("added_tokens_decoder")
                    .and_then(|v| v.as_object())
                {
                    for (id_str, tok) in added {
                        if let (Ok(id), Some(content)) = (
                            id_str.parse::<u32>(),
                            tok.get("content").and_then(|v| v.as_str()),
                        ) {
                            vocab.add_special(content, id);
                            max_id = max_id.max(id + 1);
                        }
                    }
                }
                let token_content = |v: &serde_json::Value| -> Option<String> {
                    v.as_str()
                        .map(str::to_string)
                        .or_else(|| v.get("content")?.as_str().map(str::to_string))
                };
                if let Some(bos) = config.get("bos_token").and_then(token_content) {
                    bos_token_id = vocab.specials.get(&bos).copied();
                }
                if let Some(eos) = config.get("eos_token").and_then(token_content) {
                    eos_token_id = vocab.specials.get(&eos).copied();
                }
            }
        }

        // Without a configured BOS/EOS, record "none" ([`NO_TOKEN`]) rather
        // than 0: rank 0 is a real byte token, and treating it as BOS/EOS
        // would make it special on some paths (EOS checks, grammar) and text
        // on others. (The engine may still set EOS from generation_config.)
        let has_bos = bos_token_id.is_some();
        let special_tokens = SpecialTokens {
            bos_token_id: bos_token_id.unwrap_or(NO_TOKEN),
            eos_token_id: eos_token_id.unwrap_or(NO_TOKEN),
            pad_token_id: None,
            unk_token_id: None,
        };

        Ok(Self {
            token_to_id: HashMap::new(),
            id_to_token: Vec::new(),
            scores: Vec::new(),
            merges: HashMap::new(),
            special_tokens,
            add_space_prefix: false,
            has_explicit_bos: has_bos,
            tokenizer_type: TokenizerType::TikToken,
            vocab_size: max_id as usize,
            token_types: Vec::new(),
            gpt2_unicode_to_byte: None,
            gpt2_byte_to_unicode: None,
            normalizer: None,
            pre_tokenizer: None,
            post_processor: None,
            byte_level_pre: None,
            tiktoken: Some(vocab),
            wordpiece_prefix: "##".to_string(),
            control_token_strings: ControlTokens::default(),
            extra_eos_ids: Vec::new(),
            plain_special_ids: Vec::new(),
            add_bos_hint: None,
            grammar_vocab_cache: std::sync::Mutex::new(HashMap::new()),
            // tiktoken encodes through its own ranks, never the greedy matcher.
            max_piece_chars: 1,
        })
    }

    /// Parse tokenizer from a HuggingFace tokenizer.json string
    pub fn from_hf_json_str(json: &str) -> TokenizerResult<Self> {
        let root: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| TokenizerError::EncodingError(format!("Invalid tokenizer.json: {}", e)))?;

        let model = root
            .get("model")
            .ok_or_else(|| TokenizerError::MissingData("model section in tokenizer.json".into()))?;

        let model_type = model.get("type").and_then(|v| v.as_str()).unwrap_or("BPE");
        let tokenizer_type = match model_type {
            "BPE" => TokenizerType::BPE,
            "Unigram" => TokenizerType::SentencePiece,
            "WordPiece" => TokenizerType::WordPiece,
            _ => TokenizerType::Unknown,
        };

        let mut token_to_id = HashMap::new();
        let mut id_to_token: Vec<String>;
        let mut scores: Vec<f32>;
        let mut merges = HashMap::new();
        let mut wordpiece_prefix = "##".to_string();
        let mut model_unk_token: Option<String> = None;

        match tokenizer_type {
            TokenizerType::SentencePiece => {
                // Unigram: vocab is [[token, score], ...]
                let vocab_arr = model
                    .get("vocab")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| TokenizerError::MissingData("Unigram vocab array".into()))?;

                id_to_token = Vec::with_capacity(vocab_arr.len());
                scores = Vec::with_capacity(vocab_arr.len());

                for (id, entry) in vocab_arr.iter().enumerate() {
                    let arr = entry.as_array().ok_or_else(|| {
                        TokenizerError::MissingData(format!(
                            "Unigram vocab entry {} not an array",
                            id
                        ))
                    })?;
                    let token = arr.first().and_then(|v| v.as_str()).ok_or_else(|| {
                        TokenizerError::MissingData(format!(
                            "Unigram vocab entry {} missing token",
                            id
                        ))
                    })?;
                    let score = arr.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;

                    token_to_id.insert(token.to_string(), id as u32);
                    id_to_token.push(token.to_string());
                    scores.push(score);
                }

                if let Some(unk_id) = model.get("unk_id").and_then(|v| v.as_u64()) {
                    model_unk_token = id_to_token.get(unk_id as usize).cloned();
                }
            }
            TokenizerType::WordPiece => {
                // WordPiece: vocab is { token: id, ... }
                let vocab_obj = model
                    .get("vocab")
                    .and_then(|v| v.as_object())
                    .ok_or_else(|| TokenizerError::MissingData("WordPiece vocab object".into()))?;

                let vocab_size = vocab_obj.len();
                id_to_token = vec![String::new(); vocab_size];

                for (token, id_val) in vocab_obj {
                    let id = id_val.as_u64().ok_or_else(|| {
                        TokenizerError::MissingData(format!("Invalid vocab ID for '{}'", token))
                    })? as u32;
                    token_to_id.insert(token.clone(), id);
                    if (id as usize) < id_to_token.len() {
                        id_to_token[id as usize] = token.clone();
                    }
                }

                if let Some(prefix) = model
                    .get("continuing_subword_prefix")
                    .and_then(|v| v.as_str())
                {
                    wordpiece_prefix = prefix.to_string();
                }
                if let Some(unk) = model.get("unk_token").and_then(|v| v.as_str()) {
                    model_unk_token = Some(unk.to_string());
                }

                scores = vec![0.0; id_to_token.len()];
            }
            _ => {
                // BPE: vocab is { token: id, ... }
                let vocab_obj = model
                    .get("vocab")
                    .and_then(|v| v.as_object())
                    .ok_or_else(|| TokenizerError::MissingData("BPE vocab object".into()))?;

                let vocab_size = vocab_obj.len();
                id_to_token = vec![String::new(); vocab_size];

                for (token, id_val) in vocab_obj {
                    let id = id_val.as_u64().ok_or_else(|| {
                        TokenizerError::MissingData(format!("Invalid vocab ID for '{}'", token))
                    })? as u32;
                    token_to_id.insert(token.clone(), id);
                    if (id as usize) < id_to_token.len() {
                        id_to_token[id as usize] = token.clone();
                    }
                }

                if let Some(merges_arr) = model.get("merges").and_then(|v| v.as_array()) {
                    for (priority, merge_val) in merges_arr.iter().enumerate() {
                        // Support two merge formats:
                        // 1. String: "▁ t" (space-separated pair)
                        // 2. Array: ["▁", "t"] (pair of strings, used by Gemma 4)
                        let (part0, part1) = if let Some(merge_str) = merge_val.as_str() {
                            let parts: Vec<&str> = merge_str.split(' ').collect();
                            if parts.len() == 2 {
                                (parts[0].to_string(), parts[1].to_string())
                            } else {
                                continue;
                            }
                        } else if let Some(arr) = merge_val.as_array() {
                            if arr.len() == 2 {
                                if let (Some(a), Some(b)) = (arr[0].as_str(), arr[1].as_str()) {
                                    (a.to_string(), b.to_string())
                                } else {
                                    continue;
                                }
                            } else {
                                continue;
                            }
                        } else {
                            continue;
                        };

                        if let (Some(&id1), Some(&id2)) =
                            (token_to_id.get(&part0), token_to_id.get(&part1))
                        {
                            let merged = format!("{}{}", part0, part1);
                            if let Some(&merged_id) = token_to_id.get(&merged) {
                                merges.insert((id1, id2), (merged_id, priority));
                            }
                        }
                    }
                }

                scores = vec![0.0; id_to_token.len()];
            }
        }

        // Parse added_tokens and detect special token roles
        // NOTE: added-token ids may lie beyond the base vocab length
        // (e.g. ids 128000..129282 on a 128000 base). Grow `id_to_token`
        // and the length-coupled `scores` so every added id maps; gaps keep
        // defaults. `token_types`/`vocab_size` are derived after this block.
        let mut bos_token_id: Option<u32> = None;
        let mut eos_token_id: Option<u32> = None;
        let mut pad_token_id: Option<u32> = None;
        let mut unk_token_id: Option<u32> = None;
        let mut non_special_added: Vec<String> = Vec::new();
        // Ids of `"special": true` added tokens. Each is matched whole when
        // encoding (HF matches every added token whole); beyond the named
        // roles (BOS/EOS/pad/unk, control tokens below) it still decodes as
        // its text, so a chat template's stop pattern spelled by one
        // (Mistral's `[INST]`, ChatML's `<|im_start|>`) keeps matching.
        let mut special_added: Vec<u32> = Vec::new();

        if let Some(added_tokens) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for token_obj in added_tokens {
                let content = token_obj
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let id = token_obj
                    .get("id")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as u32);
                let special = token_obj
                    .get("special")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);

                if let Some(id) = id {
                    token_to_id.insert(content.to_string(), id);
                    let idx = id as usize;
                    if idx >= id_to_token.len() {
                        id_to_token.resize(idx + 1, String::new());
                        scores.resize(idx + 1, 0.0);
                    }
                    id_to_token[idx] = content.to_string();
                    if !content.is_empty() {
                        if special {
                            special_added.push(id);
                        } else {
                            non_special_added.push(content.to_string());
                        }
                    }

                    if special {
                        let content_lower = content.to_lowercase();
                        if content_lower.contains("bos")
                            || content == "<s>"
                            || content == "<|begin_of_text|>"
                            || content == "<|startoftext|>"
                        {
                            bos_token_id = Some(id);
                        }
                        if content_lower.contains("eos")
                            || content == "</s>"
                            || content == "<|end_of_text|>"
                            || content == "<|endoftext|>"
                            || content == "<|eot_id|>"
                        {
                            eos_token_id = Some(id);
                        }
                        if content_lower.contains("pad") || content == "<pad>" {
                            pad_token_id = Some(id);
                        }
                        if content_lower.contains("unk") || content == "<unk>" {
                            unk_token_id = Some(id);
                        }
                    }
                }
            }
        }

        // Resolve unk from model section if not found in added_tokens
        // (sized after added_tokens so beyond-base ids are included)
        let vocab_size = id_to_token.len();
        if unk_token_id.is_none()
            && let Some(ref unk_str) = model_unk_token
        {
            unk_token_id = token_to_id.get(unk_str).copied();
        }

        // Check post_processor for special token IDs
        if let Some(post_proc) = root.get("post_processor")
            && let Some(special_tokens_map) = post_proc.get("special_tokens")
        {
            if let Some(bos_obj) = special_tokens_map
                .get("<s>")
                .or_else(|| special_tokens_map.get("<|begin_of_text|>"))
                && let Some(ids) = bos_obj.get("ids").and_then(|v| v.as_array())
                && let Some(id) = ids.first().and_then(|v| v.as_u64())
            {
                bos_token_id = bos_token_id.or(Some(id as u32));
            }
            if let Some(eos_obj) = special_tokens_map
                .get("</s>")
                .or_else(|| special_tokens_map.get("<|end_of_text|>"))
                && let Some(ids) = eos_obj.get("ids").and_then(|v| v.as_array())
                && let Some(id) = ids.first().and_then(|v| v.as_u64())
            {
                eos_token_id = eos_token_id.or(Some(id as u32));
            }
        }

        // Detect GPT-2 byte-level BPE. The marker can live in the
        // pre_tokenizer (GPT-2, LLaMA-3 style) OR only in the decoder
        // (DeepSeek V2: pre_tokenizer is a Sequence of Splits, and the
        // byte-level mapping is declared as {"decoder": {"type": "ByteLevel"}}).
        let type_is_byte_level =
            |v: &serde_json::Value| v.get("type").and_then(|t| t.as_str()) == Some("ByteLevel");
        let uses_byte_level = root.get("pre_tokenizer").is_some_and(|v| {
            type_is_byte_level(v)
                || v.get("pretokenizers")
                    .and_then(|arr| arr.as_array())
                    .is_some_and(|a| a.iter().any(type_is_byte_level))
        }) || root.get("decoder").is_some_and(type_is_byte_level);

        // A BOS/EOS the tokenizer does not name falls back to the
        // conventional marker *by content* (SentencePiece `<s>`/`</s>`),
        // never to bare ids 1/2: those are ordinary pieces in byte-level
        // vocabs (a Qwen id 1 is '"'). With no such marker it is "none"
        // ([`NO_TOKEN`]); tokenizer_config.json and generation_config.json
        // can still name one. Only a *named* BOS/EOS becomes a control
        // token below: a fallback marker is a plain vocab piece the
        // tokenizer never declared special, so a config that later drops
        // or replaces it leaves no stale control token behind.
        // The fallback is for SentencePiece-style vocabs, where `<s>`/`</s>`
        // are the reserved markers; in a byte-level BPE vocab such a piece
        // is ordinary text (an HTML `</s>` close tag) and is never taken.
        let named = [bos_token_id, eos_token_id];
        let fallback = |names: &[&str]| {
            (!uses_byte_level)
                .then(|| conventional_special(&token_to_id, names))
                .flatten()
        };
        let special_tokens = SpecialTokens {
            bos_token_id: bos_token_id
                .or_else(|| fallback(CONVENTIONAL_BOS))
                .unwrap_or(NO_TOKEN),
            eos_token_id: eos_token_id
                .or_else(|| fallback(CONVENTIONAL_EOS))
                .unwrap_or(NO_TOKEN),
            pad_token_id,
            unk_token_id,
        };

        // Fallback markers decode as their text (see `plain_special_ids`).
        let plain_special_ids: Vec<u32> = [
            (bos_token_id, special_tokens.bos()),
            (eos_token_id, special_tokens.eos()),
        ]
        .into_iter()
        .filter_map(|(named, got)| if named.is_none() { got } else { None })
        .collect();

        // Build token types
        let mut token_types = vec![TokenType::Normal; vocab_size];
        for id in named.into_iter().flatten() {
            if (id as usize) < token_types.len() {
                token_types[id as usize] = TokenType::Control;
            }
        }
        if let Some(pad_id) = special_tokens.pad_token_id
            && (pad_id as usize) < token_types.len()
        {
            token_types[pad_id as usize] = TokenType::Control;
        }
        if let Some(unk_id) = special_tokens.unk_token_id
            && (unk_id as usize) < token_types.len()
        {
            token_types[unk_id as usize] = TokenType::Control;
        }
        // Added tokens that are not "special" (`<think>`, `<tool_call>`, ...)
        // are still matched whole when encoding, exactly as the GGUF loader
        // treats token type 4. Without this the two loaders would tokenize the
        // same vocabulary differently.
        for content in &non_special_added {
            if let Some(&id) = token_to_id.get(content.as_str())
                && (id as usize) < token_types.len()
                && token_types[id as usize] == TokenType::Normal
            {
                token_types[id as usize] = TokenType::UserDefined;
            }
        }
        for id in special_added {
            if (id as usize) < token_types.len() && token_types[id as usize] == TokenType::Normal {
                token_types[id as usize] = TokenType::UserDefined;
            }
        }
        for (token, &id) in &token_to_id {
            if token.starts_with("<0x")
                && token.ends_with('>')
                && token.len() == 6
                && (id as usize) < token_types.len()
            {
                token_types[id as usize] = TokenType::Byte;
            }
        }

        let (gpt2_unicode_to_byte, gpt2_byte_to_unicode) =
            if tokenizer_type == TokenizerType::BPE && uses_byte_level {
                let (u2b, b2u) = build_gpt2_mappings();
                (Some(u2b), Some(b2u))
            } else {
                (None, None)
            };

        // Parse HF pipeline components
        let normalizer = root.get("normalizer").and_then(|v| {
            if v.is_null() {
                None
            } else {
                Self::parse_normalizer(v)
            }
        });
        let pre_tokenizer = root.get("pre_tokenizer").and_then(|v| {
            if v.is_null() {
                None
            } else {
                Self::parse_pre_tokenizer(v)
            }
        });
        let post_processor = root.get("post_processor").and_then(|v| {
            if v.is_null() {
                None
            } else {
                Self::parse_post_processor(v, &token_to_id)
            }
        });

        let control_token_strings = ControlTokens::new(
            token_types
                .iter()
                .enumerate()
                .filter(|(_, tt)| matches!(tt, TokenType::Control | TokenType::UserDefined))
                .map(|(id, _)| (id_to_token[id].clone(), id as u32))
                .collect(),
        );

        let max_piece_chars = longest_piece_chars(&token_to_id);
        Ok(Self {
            token_to_id,
            id_to_token,
            scores,
            merges,
            special_tokens,
            tokenizer_type,
            vocab_size,
            token_types,
            gpt2_unicode_to_byte,
            gpt2_byte_to_unicode,
            normalizer,
            pre_tokenizer,
            post_processor,
            tiktoken: None,
            wordpiece_prefix,
            control_token_strings,
            extra_eos_ids: Vec::new(),
            plain_special_ids,
            add_bos_hint: None,
            grammar_vocab_cache: std::sync::Mutex::new(HashMap::new()),
            max_piece_chars,
            has_explicit_bos: bos_token_id.is_some(),
            add_space_prefix: true, // JSON tokenizers typically use pre-tokenizer to handle this
            byte_level_pre: Self::byte_level_family(&root),
        })
    }

    fn parse_normalizer(value: &serde_json::Value) -> Option<Normalizer> {
        let type_str = value.get("type")?.as_str()?;
        match type_str {
            "NFC" => Some(Normalizer::NFC),
            "NFKC" => Some(Normalizer::NFKC),
            "NFD" => Some(Normalizer::NFD),
            "NFKD" => Some(Normalizer::NFKD),
            "Lowercase" => Some(Normalizer::Lowercase),
            "Strip" => {
                let left = value
                    .get("strip_left")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let right = value
                    .get("strip_right")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                Some(Normalizer::Strip { left, right })
            }
            "Prepend" => {
                let prepend = value.get("prepend").and_then(|v| v.as_str()).unwrap_or("▁");
                Some(Normalizer::Prepend(prepend.to_string()))
            }
            "Replace" => {
                let pattern = value
                    .get("pattern")
                    .and_then(|v| v.get("String").and_then(|s| s.as_str()))
                    .unwrap_or("");
                let content = value.get("content").and_then(|v| v.as_str()).unwrap_or("");
                Some(Normalizer::Replace {
                    pattern: pattern.to_string(),
                    content: content.to_string(),
                })
            }
            "StripAccents" => Some(Normalizer::StripAccents),
            "Sequence" => {
                let normalizers = value.get("normalizers")?.as_array()?;
                let parsed: Vec<Normalizer> = normalizers
                    .iter()
                    .filter_map(Self::parse_normalizer)
                    .collect();
                if parsed.is_empty() {
                    None
                } else {
                    Some(Normalizer::Sequence(parsed))
                }
            }
            "BertNormalizer" => {
                let mut seq = Vec::new();
                if value
                    .get("lowercase")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true)
                {
                    seq.push(Normalizer::Lowercase);
                }
                if value
                    .get("strip_accents")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                {
                    seq.push(Normalizer::StripAccents);
                }
                match seq.len() {
                    0 => None,
                    1 => Some(seq.remove(0)),
                    _ => Some(Normalizer::Sequence(seq)),
                }
            }
            "Precompiled" => Some(Normalizer::NFC),
            _ => None,
        }
    }

    /// The byte-level pre-tokenizer family named by `tokenizer.ggml.pre`,
    /// derived from the `Split` regex in a HuggingFace `tokenizer.json`. The
    /// families differ only in their digit rule, but that rule decides how
    /// number runs tokenize, so it must survive a convert -> reload round trip.
    fn byte_level_family(root: &serde_json::Value) -> Option<String> {
        let pt = root.get("pre_tokenizer")?;
        let is_byte_level = pt.get("type").and_then(|t| t.as_str()) == Some("ByteLevel")
            || pt
                .get("pretokenizers")
                .and_then(|v| v.as_array())
                .is_some_and(|arr| {
                    arr.iter()
                        .any(|p| p.get("type").and_then(|t| t.as_str()) == Some("ByteLevel"))
                });
        if !is_byte_level {
            return None;
        }
        let re = pt
            .get("pretokenizers")
            .and_then(|v| v.as_array())
            .and_then(|arr| {
                arr.iter()
                    .find_map(|p| p.get("pattern")?.get("Regex")?.as_str())
            });
        Some(
            match re {
                Some(re) if re.contains("{1,3}") => "deepseek-llm",
                Some(re) if re.contains(r"\p{N}+") => "gpt2",
                Some(re) if re.contains(r"\p{N}") => "qwen2",
                // A bare `ByteLevel` pre-tokenizer (GPT-2, StarCoder) declares
                // its digit rule implicitly; GPT-2 is the family default.
                _ => "gpt2",
            }
            .to_string(),
        )
    }

    fn parse_pre_tokenizer(value: &serde_json::Value) -> Option<PreTokenizer> {
        let type_str = value.get("type")?.as_str()?;
        match type_str {
            "ByteLevel" => {
                let add_prefix_space = value
                    .get("add_prefix_space")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                Some(PreTokenizer::ByteLevel { add_prefix_space })
            }
            "Whitespace" | "WhitespaceSplit" => Some(PreTokenizer::Whitespace),
            "Metaspace" => {
                let replacement = value
                    .get("replacement")
                    .and_then(|v| v.as_str())
                    .and_then(|s| s.chars().next())
                    .unwrap_or('▁');
                let add_prefix_space = value
                    .get("add_prefix_space")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                Some(PreTokenizer::Metaspace {
                    replacement,
                    add_prefix_space,
                })
            }
            "Punctuation" | "BertPreTokenizer" => Some(PreTokenizer::Punctuation),
            "Digits" => {
                let individual_digits = value
                    .get("individual_digits")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                Some(PreTokenizer::Digits { individual_digits })
            }
            "Sequence" => {
                let pretokenizers = value.get("pretokenizers")?.as_array()?;
                let parsed: Vec<PreTokenizer> = pretokenizers
                    .iter()
                    .filter_map(Self::parse_pre_tokenizer)
                    .collect();
                if parsed.is_empty() {
                    None
                } else {
                    Some(PreTokenizer::Sequence(parsed))
                }
            }
            _ => None,
        }
    }

    fn parse_post_processor(
        value: &serde_json::Value,
        token_to_id: &HashMap<String, u32>,
    ) -> Option<PostProcessor> {
        let type_str = value.get("type")?.as_str()?;
        match type_str {
            "TemplateProcessing" => {
                let parse_template = |arr: &[serde_json::Value]| -> Vec<TemplateElement> {
                    arr.iter()
                        .filter_map(|item| {
                            if let Some(special) = item.get("SpecialToken") {
                                let id_str = special.get("id")?.as_str()?;
                                let token_id = token_to_id.get(id_str).copied()?;
                                Some(TemplateElement::SpecialToken {
                                    id: id_str.to_string(),
                                    token_id,
                                })
                            } else if item.get("Sequence").is_some() {
                                let type_id =
                                    item.get("Sequence")
                                        .and_then(|s| s.get("id"))
                                        .and_then(|v| v.as_u64())
                                        .unwrap_or(0) as u32;
                                Some(TemplateElement::Sequence { type_id })
                            } else {
                                None
                            }
                        })
                        .collect()
                };

                let single = value
                    .get("single")
                    .and_then(|v| v.as_array())
                    .map(|a| parse_template(a))
                    .unwrap_or_default();
                let pair = value
                    .get("pair")
                    .and_then(|v| v.as_array())
                    .map(|a| parse_template(a))
                    .unwrap_or_default();

                Some(PostProcessor::TemplateProcessing { single, pair })
            }
            "ByteLevel" => {
                let trim_offsets = value
                    .get("trim_offsets")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                Some(PostProcessor::ByteLevel { trim_offsets })
            }
            // `Sequence[ByteLevel, TemplateProcessing]` (Llama-3): the template
            // is the step that adds specials, so it is the one kept.
            "Sequence" => {
                let parsed: Vec<PostProcessor> = value
                    .get("processors")?
                    .as_array()?
                    .iter()
                    .filter_map(|p| Self::parse_post_processor(p, token_to_id))
                    .collect();
                let template = parsed
                    .iter()
                    .position(|p| matches!(p, PostProcessor::TemplateProcessing { .. }));
                let mut parsed = parsed;
                match template {
                    Some(i) => Some(parsed.swap_remove(i)),
                    None => parsed.into_iter().next(),
                }
            }
            "BertProcessing" => {
                let mut single = Vec::new();
                let mut pair = Vec::new();

                if let Some(cls) = value.get("cls").and_then(|v| v.as_array())
                    && let (Some(token), Some(id)) = (
                        cls.first().and_then(|v| v.as_str()),
                        cls.get(1).and_then(|v| v.as_u64()),
                    )
                {
                    let elem = TemplateElement::SpecialToken {
                        id: token.to_string(),
                        token_id: id as u32,
                    };
                    single.push(elem.clone());
                    pair.push(elem);
                }

                single.push(TemplateElement::Sequence { type_id: 0 });
                pair.push(TemplateElement::Sequence { type_id: 0 });

                if let Some(sep) = value.get("sep").and_then(|v| v.as_array())
                    && let (Some(token), Some(id)) = (
                        sep.first().and_then(|v| v.as_str()),
                        sep.get(1).and_then(|v| v.as_u64()),
                    )
                {
                    let elem = TemplateElement::SpecialToken {
                        id: token.to_string(),
                        token_id: id as u32,
                    };
                    single.push(elem.clone());
                    pair.push(elem.clone());
                    pair.push(TemplateElement::Sequence { type_id: 1 });
                    pair.push(elem);
                }

                Some(PostProcessor::TemplateProcessing { single, pair })
            }
            _ => None,
        }
    }
}

impl Tokenizer {
    /// Emit this tokenizer as GGUF `tokenizer.ggml.*` metadata.
    ///
    /// The exact inverse of `Tokenizer::from_gguf`, and it lives next to it
    /// on purpose: the two must agree about the token-type numbering, the
    /// `"a b"` merge encoding and the model string, and splitting them
    /// across modules is how they drift. It is also the only place with
    /// access to the private vocabulary fields.
    ///
    /// Without this the offline converter writes a GGUF that
    /// `Tokenizer::from_gguf` refuses -- `tokenizer.ggml.tokens` is a hard
    /// requirement there -- so the file would carry correct weights and be
    /// unloadable.
    pub(crate) fn to_gguf_metadata(&self) -> Vec<(String, crate::gguf::MetadataValue)> {
        use crate::gguf::{MetadataArray, MetadataValue};

        let mut kv: Vec<(String, MetadataValue)> = Vec::new();

        if self.is_byte_level_bpe()
            && let Some(pre) = &self.byte_level_pre
        {
            kv.push((
                "tokenizer.ggml.pre".to_string(),
                MetadataValue::String(pre.clone()),
            ));
        }
        kv.push((
            "tokenizer.ggml.model".to_string(),
            MetadataValue::String(
                if self.is_byte_level_bpe() {
                    // A byte-level BPE vocab (Qwen, DeepSeek, StarCoder) is the
                    // "gpt2" tokenizer model to every consumer that keys on it,
                    // including this crate's own loader -- which otherwise skips
                    // the byte<->unicode mapping and mis-tokenizes every prompt
                    // (six ids for `def fibonacci(n):` where the reference
                    // gives four, and generation that diverges from a forward
                    // over the reference ids).
                    "gpt2"
                } else {
                    self.tokenizer_type.to_gguf_str()
                }
                .to_string(),
            ),
        ));

        kv.push((
            "tokenizer.ggml.tokens".to_string(),
            MetadataValue::Array(MetadataArray {
                values: self
                    .id_to_token
                    .iter()
                    .map(|t| MetadataValue::String(t.clone()))
                    .collect(),
            }),
        ));

        // Scores are Unigram log-probabilities. Emitted unconditionally so
        // the array lengths line up with `tokens` on reload; an all-zero
        // score vector is what a BPE vocabulary legitimately has.
        kv.push((
            "tokenizer.ggml.scores".to_string(),
            MetadataValue::Array(MetadataArray {
                values: self
                    .scores
                    .iter()
                    .map(|s| MetadataValue::Float32(*s))
                    .collect(),
            }),
        ));

        // Int32, and the 1/2/3/6 numbering, both mirror `load_token_types`.
        kv.push((
            "tokenizer.ggml.token_type".to_string(),
            MetadataValue::Array(MetadataArray {
                values: self
                    .token_types
                    .iter()
                    .map(|t| {
                        MetadataValue::Int32(match t {
                            TokenType::Normal => 1,
                            TokenType::Unknown => 2,
                            TokenType::Control => 3,
                            TokenType::UserDefined => 4,
                            TokenType::Byte => 6,
                        })
                    })
                    .collect(),
            }),
        ));

        // Merges are stored as `"<left> <right>"` and must come back out in
        // priority order, because `load_merges` takes the array index as the
        // priority. The internal map is keyed by pair, so sort by the stored
        // priority rather than trusting HashMap iteration order -- otherwise
        // the same tokenizer round-trips to a different merge ranking on
        // every run.
        if !self.merges.is_empty() {
            /// `(left id, right id)` and `(merged id, priority)`, as stored.
            type MergeEntry<'a> = (&'a (u32, u32), &'a (u32, usize));
            let mut ordered: Vec<MergeEntry<'_>> = self.merges.iter().collect();
            ordered.sort_by_key(|(_, (_, priority))| *priority);
            kv.push((
                "tokenizer.ggml.merges".to_string(),
                MetadataValue::Array(MetadataArray {
                    values: ordered
                        .iter()
                        .filter_map(|((a, b), _)| {
                            let left = self.id_to_token.get(*a as usize)?;
                            let right = self.id_to_token.get(*b as usize)?;
                            Some(MetadataValue::String(format!("{left} {right}")))
                        })
                        .collect(),
                }),
            ));
        }

        // The BOS policy is written explicitly (`default_add_bos`, which
        // honours a template that prepends BOS), so every reader of the
        // converted file prepends exactly when this tokenizer does.
        kv.push((
            "tokenizer.ggml.add_bos_token".to_string(),
            MetadataValue::Bool(self.default_add_bos()),
        ));
        // A WordPiece `[CLS] $A [SEP]` template travels as the cls/sep ids,
        // which `from_gguf` turns back into the same template.
        if self.tokenizer_type == TokenizerType::WordPiece
            && let Some(PostProcessor::TemplateProcessing { single, .. }) = &self.post_processor
            && let [
                TemplateElement::SpecialToken { token_id: cls, .. },
                TemplateElement::Sequence { .. },
                TemplateElement::SpecialToken { token_id: sep, .. },
            ] = single.as_slice()
        {
            kv.push((
                "tokenizer.ggml.cls_token_id".to_string(),
                MetadataValue::Uint32(*cls),
            ));
            kv.push((
                "tokenizer.ggml.seperator_token_id".to_string(),
                MetadataValue::Uint32(*sep),
            ));
        }
        // A token the model does not define is omitted, not written as an id.
        if let Some(bos) = self.special_tokens.bos() {
            kv.push((
                "tokenizer.ggml.bos_token_id".to_string(),
                MetadataValue::Uint32(bos),
            ));
        }
        if let Some(eos) = self.special_tokens.eos() {
            kv.push((
                "tokenizer.ggml.eos_token_id".to_string(),
                MetadataValue::Uint32(eos),
            ));
        }
        if let Some(pad) = self.special_tokens.pad_token_id {
            kv.push((
                "tokenizer.ggml.padding_token_id".to_string(),
                MetadataValue::Uint32(pad),
            ));
        }
        if let Some(unk) = self.special_tokens.unk_token_id {
            kv.push((
                "tokenizer.ggml.unknown_token_id".to_string(),
                MetadataValue::Uint32(unk),
            ));
        }

        kv
    }
}

impl TokenizerType {
    /// The `tokenizer.ggml.model` string for this type.
    ///
    /// Deliberately NOT the inverse of `from_gguf_str`, which is many-to-one
    /// (`"llama"`, `"bpe"` and `"gpt2"` all map to `BPE`). This picks the
    /// canonical spelling for each type, and `from_gguf_str` accepts it.
    pub(crate) fn to_gguf_str(self) -> &'static str {
        match self {
            Self::BPE | Self::TikToken | Self::Unknown => "bpe",
            Self::SentencePiece => "sentencepiece",
            Self::WordPiece => "wordpiece",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At a text boundary pending bytes are finished, never carried past it
    /// (an unfinished character becomes U+FFFD before the later text).
    #[test]
    fn drain_utf8_lossy_finishes_pending_bytes() {
        let mut buf = vec![0xE4, 0xB8];
        assert_eq!(drain_utf8_lossy(&mut buf), "\u{FFFD}");
        assert!(buf.is_empty());
        let mut buf = "ok".as_bytes().to_vec();
        assert_eq!(drain_utf8_lossy(&mut buf), "ok");
    }

    #[test]
    fn flush_valid_utf8_separates_invalid_from_incomplete() {
        // A stray continuation byte is invalid: replaced, and the text after
        // it is not held back.
        let mut buf = vec![0x80, b'U', b's'];
        assert_eq!(flush_valid_utf8(&mut buf), "\u{FFFD}Us");
        assert!(buf.is_empty());
        // An unfinished 3-byte character waits for its last byte.
        let mut buf = "ab".as_bytes().to_vec();
        buf.extend_from_slice(&[0xE4, 0xB8]);
        assert_eq!(flush_valid_utf8(&mut buf), "ab");
        assert_eq!(buf, [0xE4, 0xB8]);
        buf.push(0xAD);
        assert_eq!(flush_valid_utf8(&mut buf), "\u{4E2D}");
        assert!(buf.is_empty());
        // Invalid bytes in the middle of longer text: one replacement per
        // invalid byte (as `from_utf8_lossy`), everything valid emitted.
        let mut buf = b"x".to_vec();
        buf.extend_from_slice(&[0xFF, 0xFE]);
        buf.extend_from_slice(b"User:");
        assert_eq!(flush_valid_utf8(&mut buf), "x\u{FFFD}\u{FFFD}User:");
    }

    /// A continuation carries on text already encoded: an HF `Prepend`
    /// normalizer or `add_prefix_space` pre-tokenizer adds no prefix to its
    /// start (the whole-text encode has none there), while the prompt start
    /// still takes it.
    #[test]
    fn continuation_takes_no_hf_prefix_at_its_start() {
        let norm = Normalizer::Prepend("\u{2581}".to_string());
        assert_eq!(norm.apply("a", true), "\u{2581}a");
        assert_eq!(norm.apply("a", false), "a");
        let pt = PreTokenizer::Metaspace {
            replacement: '\u{2581}',
            add_prefix_space: true,
        };
        assert!(pt.apply("a b", true)[0].starts_with('\u{2581}'));
        assert_eq!(pt.apply("a b", false), vec!["a", "\u{2581}b"]);
        let bl = PreTokenizer::ByteLevel {
            add_prefix_space: true,
        };
        assert_eq!(bl.apply("a b", true), vec![" a", " b"]);
        assert_eq!(bl.apply("a b", false), vec!["a", " b"]);
    }

    /// Only the piece at byte 0 of a continuation goes unprefixed: a piece
    /// after a control token is prefixed as in the whole-text encode.
    #[test]
    fn continuation_prefixes_the_piece_after_a_control_token() {
        let json = r#"{
            "model": {"type":"BPE","vocab":{"a":0,"\u2581a":1,"\u2581":2,"<c>":3},"merges":["\u2581 a"]},
            "normalizer": {"type":"Prepend","prepend":"\u2581"},
            "added_tokens": [{"id":3,"content":"<c>","special":true}]
        }"#;
        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        assert_eq!(tok.encode("<c>a", false).unwrap(), vec![3, 1]);
        assert_eq!(tok.encode_continuation("<c>a").unwrap(), vec![3, 1]);
        assert_eq!(tok.encode_continuation("a").unwrap(), vec![0]);
    }

    /// The SentencePiece dummy prefix belongs to the start of the prompt, not
    /// to each fragment an added token splits it into. Prepending it per
    /// segment inserted spaces the model never saw in training.
    #[test]
    fn space_prefix_applies_only_to_the_first_text_segment() {
        let vocab = [
            "<unk>",
            "<s>",
            "</s>",
            "a",
            "b",
            "<tool_call>",
            "\u{2581}a",
            "\u{2581}b",
        ];
        let mut token_types = vec![TokenType::Normal; vocab.len()];
        token_types[5] = TokenType::UserDefined;
        let tok = Tokenizer {
            token_to_id: vocab
                .iter()
                .enumerate()
                .map(|(i, t)| (t.to_string(), i as u32))
                .collect(),
            id_to_token: vocab.iter().map(|t| t.to_string()).collect(),
            token_types,
            control_token_strings: ControlTokens::new(vec![("<tool_call>".to_string(), 5u32)]),
            extra_eos_ids: Vec::new(),
            plain_special_ids: Vec::new(),
            add_bos_hint: None,
            grammar_vocab_cache: std::sync::Mutex::new(HashMap::new()),
            max_piece_chars: longest_piece_chars(
                &vocab.iter().map(|t| (t.to_string(), 0)).collect(),
            ),
            add_space_prefix: true,
            vocab_size: vocab.len(),
            ..Tokenizer::empty_for_test()
        };
        // "a" leads the prompt, so it takes the prefix ("\u{2581}a" = id 6);
        // "b" follows an added token and must not (plain "b" = id 4).
        assert_eq!(tok.encode("a<tool_call>b", false).unwrap(), vec![6, 5, 4]);
    }

    /// The single-pass splitter takes the longest control string at the
    /// earliest position, keeps the text between markers borrowed, and
    /// leaves a lone marker byte that starts no control string as text.
    #[test]
    fn special_token_split_is_longest_earliest_match() {
        let mut tok = Tokenizer::empty_for_test();
        tok.control_token_strings = ControlTokens::new(vec![
            ("<|im_start|>".to_string(), 7),
            ("<|im".to_string(), 8),
            ("</s>".to_string(), 2),
        ]);
        assert_eq!(
            tok.split_with_special_tokens("a<|im_start|>b<|imc</s>< d"),
            vec![
                TextSegment::Text("a"),
                TextSegment::SpecialToken(7),
                TextSegment::Text("b"),
                TextSegment::SpecialToken(8),
                TextSegment::Text("c"),
                TextSegment::SpecialToken(2),
                TextSegment::Text("< d"),
            ]
        );
        assert_eq!(
            tok.split_with_special_tokens("</s>"),
            vec![TextSegment::SpecialToken(2)]
        );
        assert_eq!(tok.split_with_special_tokens(""), Vec::<TextSegment>::new());
    }

    /// The byte-level split must match the checkpoint's `tokenizer.json`
    /// pattern: the GPT-4 alternation groups `"(n"` and `"):"`, so
    /// `def fibonacci(n):` is four chunks. The word/digit heuristic this
    /// replaced split both, producing six ids and diverging from a forward
    /// over the reference ids.
    #[test]
    fn qwen_byte_level_pretokenize_matches_the_reference_split() {
        let tok = Tokenizer::empty_for_test();
        assert!(!tok.is_byte_level_bpe());
        assert_eq!(
            tok.gpt2_pretokenize("def fibonacci(n):").unwrap(),
            vec!["def", " fibonacci", "(n", "):"]
        );
        // Lossless: the chunks always rejoin to the input, whatever the regex.
        let s = "a\r\nb 1 2 3 \u{00e9}\u{0301} x";
        assert_eq!(tok.gpt2_pretokenize(s).unwrap().concat(), s);
    }

    /// The `tokenizer.json` `Split` regex decides the family, and the family
    /// must survive as `tokenizer.ggml.pre` so a reload selects the same
    /// pattern. A bare `ByteLevel` pre-tokenizer is GPT-2.
    #[test]
    fn byte_level_family_is_classified_from_tokenizer_json() {
        let cases = [
            (
                r#"{"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\p{N}"}},{"type":"ByteLevel"}]}}"#,
                "qwen2",
            ),
            (
                r#"{"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"}},{"type":"ByteLevel"}]}}"#,
                "deepseek-llm",
            ),
            (
                r#"{"pre_tokenizer":{"type":"ByteLevel","use_regex":true}}"#,
                "gpt2",
            ),
        ];
        for (json, expected) in cases {
            let root: serde_json::Value = serde_json::from_str(json).unwrap();
            assert_eq!(
                Tokenizer::byte_level_family(&root).as_deref(),
                Some(expected),
                "{json}"
            );
        }
    }

    /// A byte-level tokenizer's family is emitted as `tokenizer.ggml.pre`.
    #[test]
    fn emits_the_byte_level_family_as_ggml_pre() {
        let json = r#"{
            "model": {"type":"BPE","vocab":{"a":0,"b":1,"ab":2,"<0x0A>":3},"merges":["a b"]},
            "pre_tokenizer": {"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},
                {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}
            ]},
            "decoder": {"type":"ByteLevel"}
        }"#;
        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        assert!(tok.is_byte_level_bpe());
        let kv = tok.to_gguf_metadata();
        let pre = kv.iter().find(|(k, _)| k == "tokenizer.ggml.pre");
        assert!(
            matches!(pre, Some((_, crate::gguf::MetadataValue::String(s))) if s == "deepseek-llm"),
            "expected pre=deepseek-llm, got {pre:?}"
        );
    }

    /// The three pre-tokenizer families disagree on digit runs, and the GGUF
    /// `tokenizer.ggml.pre` selects between them.
    #[test]
    fn byte_level_pretokenize_selects_the_family_pattern() {
        let mut deepseek = Tokenizer::empty_for_test();
        deepseek.byte_level_pre = Some("deepseek-llm".to_string());
        assert_eq!(
            deepseek.gpt2_pretokenize("12345").unwrap(),
            vec!["123", "45"]
        );

        let mut gpt2 = Tokenizer::empty_for_test();
        gpt2.byte_level_pre = Some("gpt2".to_string());
        assert_eq!(gpt2.gpt2_pretokenize("12345").unwrap(), vec!["12345"]);

        // No `pre` (and any Qwen family) uses the one-digit Qwen pattern.
        let qwen = Tokenizer::empty_for_test();
        assert_eq!(
            qwen.gpt2_pretokenize("12345").unwrap(),
            vec!["1", "2", "3", "4", "5"]
        );
    }

    #[test]
    fn test_tokenizer_type_parsing() {
        assert_eq!(TokenizerType::from_gguf_str("llama"), TokenizerType::BPE);
        assert_eq!(TokenizerType::from_gguf_str("bpe"), TokenizerType::BPE);
        assert_eq!(
            TokenizerType::from_gguf_str("sentencepiece"),
            TokenizerType::SentencePiece
        );
    }

    #[test]
    fn test_special_tokens_default() {
        let special = SpecialTokens::default();
        assert_eq!(special.bos_token_id, 1);
        assert_eq!(special.eos_token_id, 2);
    }

    /// A byte-level BPE vocab must serialize as the `"gpt2"` tokenizer model
    /// so the loader re-enables the byte<->unicode mapping on reload.
    #[test]
    fn byte_level_bpe_serializes_as_the_gpt2_model() {
        let mut tok = Tokenizer::empty_for_test();
        tok.gpt2_unicode_to_byte = Some(HashMap::new());
        tok.gpt2_byte_to_unicode = Some(['\0'; 256]);
        assert!(tok.is_byte_level_bpe());
        let kv = tok.to_gguf_metadata();
        let (_, model) = kv
            .iter()
            .find(|(k, _)| k == "tokenizer.ggml.model")
            .expect("model key");
        assert!(
            matches!(model, crate::gguf::MetadataValue::String(s) if s == "gpt2"),
            "got {model:?}"
        );
    }

    /// The BOS fallback used when the GGUF omits `add_bos_token`: a model
    /// that defines a BOS adds it only when it is not byte-level BPE. The real
    /// Qwen3.8-Flash-Next GGUF has a BOS id but no `add_bos_token` key and must
    /// not get a synthetic BOS.
    #[test]
    fn default_add_bos_skips_byte_level_bpe() {
        let mut tok = Tokenizer::empty_for_test();
        assert!(
            !tok.is_byte_level_bpe(),
            "the empty fixture is not byte-level BPE"
        );
        // Non-byte-level with a BOS id: add it.
        tok.has_explicit_bos = true;
        assert!(tok.default_add_bos());
        // Byte-level BPE with a BOS id: do not add it.
        tok.gpt2_unicode_to_byte = Some(HashMap::new());
        assert!(tok.is_byte_level_bpe());
        assert!(!tok.default_add_bos());
        // The Llama-3 byte-level family prepends (its files often omit the
        // key).
        tok.byte_level_pre = Some("llama-bpe".to_string());
        assert!(tok.default_add_bos());
        tok.byte_level_pre = None;
        // A stated policy wins either way.
        tok.add_bos_hint = Some(true);
        assert!(tok.default_add_bos());
        tok.gpt2_unicode_to_byte = None;
        tok.add_bos_hint = Some(false);
        assert!(
            !tok.default_add_bos(),
            "tokenizer_config add_bos_token=false"
        );
        tok.add_bos_hint = None;
        // No BOS at all: never add one, whatever else says so.
        tok.special_tokens.bos_token_id = NO_TOKEN;
        tok.add_bos_hint = Some(true);
        assert!(!tok.default_add_bos());
        tok.add_bos_hint = None;
        tok.has_explicit_bos = false;
        assert!(!tok.default_add_bos());
    }

    /// The grammar vocabulary is cached per size and per special tokens: a
    /// second size is cached on its own, and a changed special token gets a
    /// fresh build (never the stale one).
    #[test]
    #[cfg(feature = "server")]
    fn grammar_vocab_cache_is_keyed_by_size_and_specials() {
        let mut tok = Tokenizer::empty_for_test();
        assert!(tok.cached_grammar_vocab(4).is_none(), "cold");
        let a = tok.grammar_vocab(4);
        assert!(std::sync::Arc::ptr_eq(
            &a,
            &tok.cached_grammar_vocab(4).unwrap()
        ));
        let b = tok.grammar_vocab(6);
        assert_eq!(b.pieces.len(), 6);
        assert!(
            std::sync::Arc::ptr_eq(&b, &tok.grammar_vocab(6)),
            "second size cached"
        );
        tok.special_tokens.eos_token_id = 3;
        assert!(
            tok.cached_grammar_vocab(4).is_none(),
            "specials changed: rebuilt"
        );
    }

    /// The real builder keeps every byte-fallback piece's raw byte,
    /// continuation bytes included, so a grammar can complete a character
    /// it started: "é" (`<0xC3>` `<0xA9>`) under a choice of "é".
    #[test]
    fn grammar_vocab_keeps_raw_bytes_of_byte_pieces() {
        use crate::sampling::grammar::{Grammar, GrammarSampler};
        // Ids 0-2 are the fixture's unk/BOS/EOS defaults.
        let vocab = ["<unk>", "<s>", "</s>", "<0xC3>", "<0xA9>"];
        let types = vec![
            TokenType::Control,
            TokenType::Control,
            TokenType::Control,
            TokenType::Byte,
            TokenType::Byte,
        ];
        let tok = Tokenizer::for_test(&vocab, types);
        let gv = tok.grammar_vocab(5);
        assert_eq!(gv.partial.get(&3).map(|b| &b[..]), Some(&[0xC3u8][..]));
        assert_eq!(gv.partial.get(&4).map(|b| &b[..]), Some(&[0xA9u8][..]));
        let mut gs = GrammarSampler::from_vocab(Grammar::Choice(vec!["é".to_string()]), &gv);
        assert!(gs.get_token_mask()[3]);
        gs.record_token_id(3);
        assert!(gs.get_token_mask()[4], "the continuation byte completes é");
        gs.record_token_id(4);
        assert!(gs.is_complete());
    }

    /// A character with no piece, no byte fallback and no unk token is
    /// skipped (and logged), like an unk-less HF vocabulary; with an unk
    /// token it maps to that instead.
    #[test]
    fn sentencepiece_unrepresentable_character_is_skipped_or_unk() {
        let vocab = ["<unk>", "<s>", "</s>", "a"];
        let mut tok = Tokenizer::for_test(&vocab, vec![TokenType::Normal; vocab.len()]);
        tok.special_tokens.unk_token_id = None;
        assert_eq!(tok.encode_sentencepiece("aéa", false).unwrap(), vec![3, 3]);
        tok.special_tokens.unk_token_id = Some(0);
        assert_eq!(
            tok.encode_sentencepiece("aéa", false).unwrap(),
            vec![3, 0, 3],
            "an unrepresentable character maps to a single unk"
        );
    }

    /// The greedy SentencePiece matcher never tries a substring longer than
    /// the longest piece, so one long word encodes in linear time.
    #[test]
    fn sentencepiece_long_word_is_linear() {
        let vocab = ["<unk>", "<s>", "</s>", "a", "aa", "\u{2581}a"];
        let tok = Tokenizer::for_test(&vocab, vec![TokenType::Normal; vocab.len()]);
        let word = "a".repeat(60_000);
        let start = std::time::Instant::now();
        let ids = tok.encode_sentencepiece(&word, false).unwrap();
        assert!(start.elapsed() < std::time::Duration::from_secs(5));
        assert_eq!(ids, vec![4u32; 30_000], "greedy longest match: aa x 30000");
    }

    /// The heap merge equals the reference rescan on varied inputs
    /// (repeats, overlapping pairs, equal priorities), and a long single
    /// word is fast.
    #[test]
    fn bpe_merges_match_the_reference_and_scale() {
        let mut tok = Tokenizer::empty_for_test();
        // Symbols 0..4; merges a+a=5 (p0), b+b=6 (p1), 5+b=7 (p2), a+b=8 (p1), 6+6=9 (p3).
        tok.merges.insert((0, 0), (5, 0));
        tok.merges.insert((1, 1), (6, 1));
        tok.merges.insert((5, 1), (7, 2));
        tok.merges.insert((0, 1), (8, 1));
        tok.merges.insert((6, 6), (9, 3));
        let mut seed = 0x9E37_79B9u32;
        for len in 0..40 {
            for _ in 0..20 {
                let input: Vec<u32> = (0..len)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        seed % 3
                    })
                    .collect();
                let mut fast = input.clone();
                let mut slow = input.clone();
                tok.apply_bpe_merges(&mut fast);
                tok.apply_bpe_merges_reference(&mut slow);
                assert_eq!(fast, slow, "input {input:?}");
            }
        }
        let mut long = vec![0u32; 200_000];
        let start = std::time::Instant::now();
        tok.apply_bpe_merges(&mut long);
        assert!(start.elapsed() < std::time::Duration::from_secs(5));
    }

    /// `finish_streaming` ends a stream mid-character with U+FFFD, never
    /// dropping the pending bytes.
    #[test]
    fn finish_streaming_flushes_pending_bytes() {
        let tok = Tokenizer::empty_for_test();
        let mut pending = vec![0xE4u8, 0xB8];
        assert_eq!(tok.finish_streaming(&mut pending), "\u{FFFD}");
        assert!(pending.is_empty());
        assert_eq!(tok.finish_streaming(&mut pending), "");
    }

    /// Llama-3's post-processor is `Sequence[ByteLevel, TemplateProcessing]`;
    /// the template inside it is found, so the BOS-leading template rule
    /// keeps prepending `<|begin_of_text|>`.
    #[test]
    fn sequence_post_processor_keeps_the_llama3_template() {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "<|begin_of_text|>": 1}, "merges": []},
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "added_tokens": [{"id": 1, "content": "<|begin_of_text|>", "special": true}],
            "post_processor": {
                "type": "Sequence",
                "processors": [
                    {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true},
                    {"type": "TemplateProcessing",
                     "single": [{"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
                                {"Sequence": {"id": "A", "type_id": 0}}],
                     "pair": []}
                ]
            }
        }"#;
        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        assert!(tok.is_byte_level_bpe());
        assert!(tok.has_post_processor_template());
        assert!(tok.default_add_bos());
    }

    /// tokenizer_config.json's `add_bos_token` is the model's stated policy.
    #[test]
    fn hf_config_add_bos_token_is_honoured() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            r#"{
                "model": {"type": "BPE", "vocab": {"a": 0, "<s>": 1}, "merges": []},
                "added_tokens": [{"id": 1, "content": "<s>", "special": true}]
            }"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"bos_token": "<s>", "add_bos_token": false}"#,
        )
        .unwrap();
        let tok = Tokenizer::from_hf_json(dir.path().join("tokenizer.json")).unwrap();
        assert_eq!(tok.special_tokens.bos(), Some(1));
        assert!(!tok.default_add_bos());
    }

    #[test]
    fn test_gpt2_unicode_to_byte_table() {
        let (table, _) = build_gpt2_mappings();
        assert_eq!(table.len(), 256);

        // Printable ASCII maps to itself
        assert_eq!(table[&'!'], b'!');
        assert_eq!(table[&'A'], b'A');
        assert_eq!(table[&'~'], b'~');

        // GPT-2 special chars map to their byte values
        assert_eq!(table[&'Ġ'], b' '); // U+0120 → 0x20 (space)
        assert_eq!(table[&'Ċ'], b'\n'); // U+010A → 0x0A (newline)
        assert_eq!(table[&'ĉ'], b'\t'); // U+0109 → 0x09 (tab)

        // Latin-1 supplement bytes map to themselves
        assert_eq!(table[&'¡'], 0xA1);
        assert_eq!(table[&'®'], 0xAE);
        assert_eq!(table[&'ÿ'], 0xFF);
    }

    #[test]
    fn test_gpt2_decode_space_and_emoji() {
        let (table, _) = build_gpt2_mappings();

        // "ĠHello" should decode to " Hello"
        let bytes: Vec<u8> = "ĠHello".chars().map(|c| table[&c]).collect();
        assert_eq!(String::from_utf8(bytes).unwrap(), " Hello");

        // "ðŁĺĬ" is the GPT-2 encoding of 😊 (U+1F60A, UTF-8: F0 9F 98 8A)
        let bytes: Vec<u8> = "ðŁĺĬ".chars().map(|c| table[&c]).collect();
        let decoded = String::from_utf8(bytes).unwrap();
        assert_eq!(decoded, "😊");
    }

    #[test]
    fn grammar_piece_decodes_pieces_the_validator_will_see() {
        let (u2b, _) = build_gpt2_mappings();
        // Default specials are bos=1, eos=2 (and unk=0), so keep tested pieces
        // above them.
        let vocab = [
            "<s>",
            "</s>",
            "<pad>",
            "Ġ",
            "Ċ",
            "a",
            "<|im_end|>",
            "<0x0A>",
        ];
        let mut token_types = vec![TokenType::Normal; vocab.len()];
        token_types[6] = TokenType::Control;
        token_types[7] = TokenType::Byte;
        let tok = Tokenizer {
            token_to_id: vocab
                .iter()
                .enumerate()
                .map(|(i, t)| (t.to_string(), i as u32))
                .collect(),
            id_to_token: vocab.iter().map(|t| t.to_string()).collect(),
            token_types,
            gpt2_unicode_to_byte: Some(u2b),
            tokenizer_type: TokenizerType::BPE,
            vocab_size: vocab.len(),
            ..Tokenizer::empty_for_test()
        };

        // Raw `Normal` pieces are decoded to what the validator records.
        assert_eq!(tok.grammar_vocab(tok.vocab_size + 1).pieces[3], " ");
        assert_eq!(tok.grammar_vocab(tok.vocab_size + 1).pieces[4], "\n");
        assert_eq!(tok.grammar_vocab(tok.vocab_size + 1).pieces[5], "a");
        // Byte fallback `<0x0A>` must decode too, or the mask admits a newline
        // the validator rejects inside a JSON string.
        assert_eq!(tok.grammar_vocab(tok.vocab_size + 1).pieces[7], "\n");
        // Special (bos/eos/unk) and control pieces are empty, exactly what
        // the recorder sees for them; the sampler never admits an empty piece.
        assert_eq!(tok.grammar_vocab(tok.vocab_size + 1).pieces[0], "");
        assert_eq!(tok.grammar_vocab(tok.vocab_size + 1).pieces[6], "");
        // Unknown/absent ids contribute nothing rather than panicking.
        assert_eq!(
            tok.grammar_vocab(tok.vocab_size + 1).pieces[vocab.len()],
            ""
        );
    }

    /// Batch and streaming decode agree, including byte fallback split by a
    /// special token (finished as U+FFFD, never joined across it) and
    /// whole-text pieces after pending bytes.
    #[test]
    fn batch_decode_is_the_streaming_decode() {
        let vocab = [
            "<s>",
            "</s>",
            "<unk>",
            "<0xE4>",
            "<0xB8>",
            "<0xAD>",
            "\u{2581}ok",
        ];
        let mut token_types = vec![TokenType::Normal; vocab.len()];
        for t in &mut token_types[3..6] {
            *t = TokenType::Byte;
        }
        let tok = Tokenizer {
            token_to_id: vocab
                .iter()
                .enumerate()
                .map(|(i, t)| (t.to_string(), i as u32))
                .collect(),
            id_to_token: vocab.iter().map(|t| t.to_string()).collect(),
            token_types,
            vocab_size: vocab.len(),
            ..Tokenizer::empty_for_test()
        };
        let stream = |ids: &[u32]| {
            let mut pending = Vec::new();
            let mut out = String::new();
            for &id in ids {
                out.push_str(&tok.decode_token_streaming(id, &mut pending).unwrap());
            }
            out.push_str(&drain_utf8_lossy(&mut pending));
            out
        };
        for ids in [
            &[3u32, 4, 5][..],
            &[3, 4, 6, 5],
            &[3, 1, 4, 5],
            &[6, 3, 4, 5, 6],
        ] {
            assert_eq!(tok.decode(ids).unwrap(), stream(ids), "{ids:?}");
        }
        assert_eq!(tok.decode(&[3, 4, 5]).unwrap(), "\u{4E2D}");
        // A text piece after unfinished bytes: the bytes come out first.
        assert_eq!(tok.decode(&[3, 4, 6, 5]).unwrap(), "\u{FFFD} ok\u{FFFD}");
    }

    #[test]
    fn grammar_piece_decodes_sentencepiece_byte_fallback() {
        // Same contract on the SentencePiece path: `▁` becomes a leading space
        // and `<0x0A>` a real newline, not the raw piece.
        let vocab = ["<s>", "</s>", "<pad>", "▁hello", "<0x0A>"];
        let mut token_types = vec![TokenType::Normal; vocab.len()];
        token_types[4] = TokenType::Byte;
        let tok = Tokenizer {
            token_to_id: vocab
                .iter()
                .enumerate()
                .map(|(i, t)| (t.to_string(), i as u32))
                .collect(),
            id_to_token: vocab.iter().map(|t| t.to_string()).collect(),
            token_types,
            vocab_size: vocab.len(),
            ..Tokenizer::empty_for_test()
        };

        assert_eq!(tok.get_token_type(4), TokenType::Byte);
        assert_eq!(tok.grammar_vocab(tok.vocab_size + 1).pieces[3], " hello");
        assert_eq!(tok.grammar_vocab(tok.vocab_size + 1).pieces[4], "\n");
    }

    #[test]
    fn test_normalizer_nfc() {
        let norm = Normalizer::NFC;
        // U+00E9 (é precomposed) vs U+0065 + U+0301 (e + combining acute)
        let decomposed = "e\u{0301}";
        let result = norm.apply(decomposed, true);
        assert_eq!(result, "\u{00E9}");
    }

    #[test]
    fn test_normalizer_lowercase() {
        let norm = Normalizer::Lowercase;
        assert_eq!(norm.apply("HELLO World", true), "hello world");
    }

    #[test]
    fn test_normalizer_strip_accents() {
        let norm = Normalizer::StripAccents;
        assert_eq!(norm.apply("café", true), "cafe");
        assert_eq!(norm.apply("naïve", true), "naive");
    }

    #[test]
    fn test_normalizer_sequence() {
        let norm = Normalizer::Sequence(vec![Normalizer::NFKC, Normalizer::Lowercase]);
        assert_eq!(norm.apply("HÉLLO", true), "héllo");
    }

    #[test]
    fn test_normalizer_replace() {
        let norm = Normalizer::Replace {
            pattern: " ".to_string(),
            content: "▁".to_string(),
        };
        assert_eq!(norm.apply("hello world", true), "hello▁world");
    }

    #[test]
    fn test_pre_tokenizer_whitespace() {
        let pt = PreTokenizer::Whitespace;
        assert_eq!(
            pt.apply("Hello world  test", true),
            vec!["Hello", "world", "test"]
        );
    }

    #[test]
    fn test_pre_tokenizer_byte_level() {
        let pt = PreTokenizer::ByteLevel {
            add_prefix_space: true,
        };
        let result = pt.apply("Hello world", true);
        assert_eq!(result, vec![" Hello", " world"]);

        let pt_no_space = PreTokenizer::ByteLevel {
            add_prefix_space: false,
        };
        let result = pt_no_space.apply("Hello world", true);
        assert_eq!(result, vec!["Hello", " world"]);
    }

    /// tiktoken decodes by the shared rule: a gap id is unknown on both the
    /// batch and streaming paths, and bytes split by a special token are
    /// finished at it, identically in batch and streaming.
    #[test]
    fn tiktoken_batch_and_streaming_decode_agree() {
        let dir = tempfile::TempDir::new().unwrap();
        // h=0, i=1, (gap at 2), 0xE4=3, 0xB8 0xAD=4, "hi"=5.
        std::fs::write(
            dir.path().join("tiktoken.model"),
            "aA== 0\naQ== 1\n5A== 3\nuK0= 4\naGk= 5\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"added_tokens_decoder": {"100": {"content": "[EOS]", "special": true}},
                "eos_token": "[EOS]"}"#,
        )
        .unwrap();
        let tok = Tokenizer::from_tiktoken(dir.path().join("tiktoken.model")).unwrap();
        let stream = |ids: &[u32]| -> TokenizerResult<String> {
            let mut pending = Vec::new();
            let mut out = String::new();
            for &id in ids {
                tok.decode_token_streaming_into(id, &mut pending, &mut out)?;
            }
            drain_utf8_lossy_into(&mut pending, &mut out);
            Ok(out)
        };
        // Extra end-of-generation ids are bounded by the vocab size, not the
        // (empty for tiktoken) id-to-string table.
        let mut with_extra = Tokenizer::from_tiktoken(dir.path().join("tiktoken.model")).unwrap();
        with_extra.set_extra_eos_ids([5]);
        assert_eq!(with_extra.extra_eos_ids(), &[5]);
        assert!(with_extra.is_eos(5));
        for ids in [&[3u32, 4][..], &[3, 100, 4], &[5, 3, 100, 4, 5]] {
            assert_eq!(tok.decode(ids).unwrap(), stream(ids).unwrap(), "{ids:?}");
        }
        assert_eq!(tok.decode(&[3, 4]).unwrap(), "\u{4E2D}");
        // Exact text, so a change to the shared rule cannot pass silently.
        assert_eq!(
            tok.decode(&[3, 100, 4]).unwrap(),
            "\u{FFFD}\u{FFFD}\u{FFFD}"
        );
        assert_eq!(
            tok.decode(&[5, 3, 100, 4, 5]).unwrap(),
            "hi\u{FFFD}\u{FFFD}\u{FFFD}hi"
        );
        // Rank 0 ("h") is ordinary text: no BOS/EOS defaults to it, and with
        // no BOS configured none is ever added or seeded.
        assert!(!tok.is_special_token(0));
        assert_eq!(tok.decode(&[0, 1]).unwrap(), "hi");
        assert_eq!(tok.special_tokens.bos(), None);
        assert_eq!(tok.special_tokens.eos(), Some(100));
        assert_eq!(
            tok.encode("h", true).unwrap(),
            tok.encode("h", false).unwrap()
        );
        assert_eq!(tok.special_tokens.seed_token(), 0);
        // The gap id is unknown on both paths.
        assert!(tok.decode(&[5, 2]).is_err());
        assert!(tok.decode_token_streaming(2, &mut Vec::new()).is_err());
    }

    /// On a tiktoken vocabulary "decodes silently" follows the tiktoken
    /// decoder (silent only for its registered specials), even for an id the
    /// GGUF token types call Control: a marker it decodes as text is never
    /// re-injected (doubled), and its bytes reach the grammar view.
    #[test]
    #[cfg(feature = "server")]
    fn tiktoken_silence_follows_the_tiktoken_decoder() {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(
            dir.path().join("tiktoken.model"),
            "aA== 0
aQ== 1
aGk= 5
",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"added_tokens_decoder": {"100": {"content": "[EOS]", "special": true}},
                "eos_token": "[EOS]"}"#,
        )
        .unwrap();
        let mut tok = Tokenizer::from_tiktoken(dir.path().join("tiktoken.model")).unwrap();
        tok.token_types = vec![TokenType::Normal; 101];
        tok.token_types[5] = TokenType::Control;
        assert!(!tok.decodes_silently(5));
        assert_eq!(tok.decode(&[5]).unwrap(), "hi");
        assert_eq!(tok.token_raw_bytes(5), Some(b"hi".to_vec()));
        assert!(tok.decodes_silently(100));
        assert_eq!(tok.token_raw_bytes(100), None);
    }

    /// TikToken loading: tiktoken.model + tokenizer_config.json specials.
    #[test]
    fn test_from_tiktoken_model() {
        let dir = tempfile::TempDir::new().unwrap();
        // "hi"=2 built from h=0,i=1; base64: aA== / aQ== / aGk=
        std::fs::write(
            dir.path().join("tiktoken.model"),
            "aA== 0\naQ== 1\naGk= 2\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{
                "added_tokens_decoder": {
                    "100": {"content": "[BOS]", "special": true},
                    "101": {"content": "[EOS]", "special": true}
                },
                "bos_token": "[BOS]",
                "eos_token": "[EOS]"
            }"#,
        )
        .unwrap();

        let tok = Tokenizer::from_tiktoken(dir.path().join("tiktoken.model")).unwrap();
        assert_eq!(tok.tokenizer_type, TokenizerType::TikToken);
        assert_eq!(tok.special_tokens.bos_token_id, 100);
        assert_eq!(tok.special_tokens.eos_token_id, 101);
        assert_eq!(tok.vocab_size, 102);

        let ids = tok.encode("hi", true).unwrap();
        assert_eq!(ids, vec![100, 2]);
        assert_eq!(tok.decode(&[2, 101]).unwrap(), "hi");
        assert!(tok.is_special_token(101));
    }

    /// BOS/EOS must resolve from tokenizer_config.json when the added_tokens
    /// content heuristics can't recognize the marker names (DeepSeek's
    /// <BEGIN>/<END>-style tokens). Without this, generation never stops at
    /// EOS and decoding the generated EOS id fails.
    #[test]
    fn test_special_tokens_from_tokenizer_config() {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            r#"{
                "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 2}, "merges": []},
                "added_tokens": [
                    {"id": 100000, "content": "<BSTART>", "special": true},
                    {"id": 100001, "content": "<BEND>", "special": true}
                ]
            }"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{
                "bos_token": {"__type": "AddedToken", "content": "<BSTART>"},
                "eos_token": "<BEND>"
            }"#,
        )
        .unwrap();

        let tok = Tokenizer::from_hf_json(dir.path().join("tokenizer.json")).unwrap();
        assert_eq!(tok.special_tokens.bos_token_id, 100000);
        assert_eq!(tok.special_tokens.eos_token_id, 100001);
    }

    /// DeepSeek V2's tokenizer.json declares byte-level behavior only in the
    /// decoder ({"type": "ByteLevel"}); its pre_tokenizer is a Sequence of
    /// Split entries with no ByteLevel member. Detection keyed only on the
    /// pre_tokenizer leaves the GPT-2 byte mappings unbuilt, so decoded text
    /// keeps literal Ġ markers instead of spaces.
    #[test]
    fn test_byte_level_detected_from_decoder() {
        let json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "Ġhello": 5, "Ġworld": 6},
                "merges": []
            },
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "[\r\n]"}, "behavior": "Isolated", "invert": false}
                ]
            },
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "added_tokens": []
        }"#;

        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        let text = tok.decode(&[5, 6]).unwrap();
        assert_eq!(text, " hello world", "Ġ must decode to space, got {text:?}");
    }

    /// A tokenizer.json that names no BOS/EOS has none: ids 1/2 stay
    /// ordinary pieces (not prepended, not swallowed as control text).
    #[test]
    fn hf_json_without_specials_has_no_bos_eos() {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 2}, "merges": []},
            "added_tokens": []
        }"#;
        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        assert_eq!(tok.special_tokens.bos(), None);
        assert_eq!(tok.special_tokens.eos(), None);
        assert_eq!(tok.decode(&[1, 2]).unwrap(), "bc");
        assert_eq!(tok.encode("b", true).unwrap(), vec![1]);
    }

    /// With no BOS/EOS named anywhere, SentencePiece's `<s>`/`</s>` are
    /// found by content (whatever their ids), so older LLaMA-style
    /// tokenizers keep stopping at `</s>`.
    #[test]
    fn hf_json_falls_back_to_conventional_markers_by_content() {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "</s>": 2, "<s>": 3}, "merges": []},
            "added_tokens": []
        }"#;
        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        assert_eq!(tok.special_tokens.bos(), Some(3));
        assert_eq!(tok.special_tokens.eos(), Some(2));
        // A fallback marker is a plain piece, not a declared control token,
        // and decodes as its text.
        assert_eq!(tok.token_types[2], TokenType::Normal);
        assert_eq!(tok.decode(&[0, 2]).unwrap(), "a</s>");
    }

    /// In a byte-level BPE vocab a `</s>` piece is ordinary text (an HTML
    /// close tag): it is never taken as a fallback EOS.
    #[test]
    fn byte_level_vocab_takes_no_conventional_fallback() {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "</s>": 1, "<s>": 2}, "merges": []},
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "added_tokens": []
        }"#;
        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        assert_eq!(tok.special_tokens.bos(), None);
        assert_eq!(tok.special_tokens.eos(), None);
    }

    /// `encode(.., false)` adds neither BOS nor the post-processor template, so
    /// separately encoded pieces concatenate cleanly.
    #[test]
    fn encode_without_bos_skips_the_post_processor_template() {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "<s>": 2, "</s>": 3}, "merges": []},
            "added_tokens": [
                {"id": 2, "content": "<s>", "special": true},
                {"id": 3, "content": "</s>", "special": true}
            ],
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}},
                           {"Sequence": {"id": "A", "type_id": 0}},
                           {"SpecialToken": {"id": "</s>", "type_id": 0}}],
                "pair": []
            }
        }"#;
        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        // `encode` never applies the template (a trailing EOS would end a
        // generation prompt); `encode_with_template` is HF's
        // add_special_tokens wrapping.
        assert_eq!(tok.encode("a", true).unwrap(), vec![2, 0]);
        assert_eq!(tok.encode("a", false).unwrap(), vec![0]);
        assert_eq!(tok.encode_with_template("a").unwrap(), vec![2, 0, 3]);
        assert_eq!(tok.encode("ab", false).unwrap(), vec![0, 1]);
    }

    /// tokenizer_config.json: `"bos_token": null` removes the BOS, and a
    /// named EOS becomes the EOS without being re-typed: an ordinary vocab
    /// piece stays ordinary, so user text containing it is not encoded as
    /// the end id.
    #[test]
    fn hf_config_null_bos_and_named_eos() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            r#"{
                "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 2, "<s>": 3, "<end>": 4}, "merges": []},
                "added_tokens": [{"id": 3, "content": "<s>", "special": true}]
            }"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"bos_token": null, "eos_token": "<end>"}"#,
        )
        .unwrap();
        let tok = Tokenizer::from_hf_json(dir.path().join("tokenizer.json")).unwrap();
        assert_eq!(tok.special_tokens.bos(), None);
        assert_eq!(tok.special_tokens.eos(), Some(4));
        assert_eq!(tok.encode("a", true).unwrap(), vec![0]);
        assert!(tok.is_eos(4));
        assert_eq!(tok.token_types[4], TokenType::Normal);
        // An ordinary piece named EOS still decodes as its text, so text
        // that encodes to it round-trips.
        assert_eq!(tok.decode(&[0, 4]).unwrap(), "a<end>");
    }

    /// When a pre_tokenizer is declared (DeepSeek V2: Sequence of Splits),
    /// encoding goes through the HF pipeline path — which must still apply
    /// the GPT-2 byte→unicode mapping before vocab lookup. Without it,
    /// " hello" is looked up raw instead of as "Ġhello" and the prompt
    /// tokenizes to garbage (observed against deepseek-v2-lite: our ids
    /// diverged from HF tokenizers on every word after the first).
    #[test]
    fn test_byte_level_encode_with_pre_tokenizer() {
        let json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "c": 2, "d": 3,
                          "Ġ": 4, "h": 5, "e": 6, "l": 7, "o": 8,
                          "Ġh": 9, "Ġhe": 10, "Ġhel": 11, "Ġhell": 12, "Ġhello": 13},
                "merges": ["Ġ h", "Ġh e", "Ġhe l", "Ġhel l", "Ġhell o"]
            },
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "[\r\n]"}, "behavior": "Isolated", "invert": false},
                    {"type": "Digits", "individual_digits": true},
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
                ]
            },
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "added_tokens": []
        }"#;

        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        let ids = tok.encode(" hello", false).unwrap();
        assert_eq!(ids, vec![13], "space must map to Ġ before BPE, got {ids:?}");
    }

    #[test]
    fn test_pre_tokenizer_punctuation() {
        let pt = PreTokenizer::Punctuation;
        let result = pt.apply("Hello, world!", true);
        assert_eq!(result, vec!["Hello", ",", " world", "!"]);
    }

    #[test]
    fn test_pre_tokenizer_digits() {
        let pt = PreTokenizer::Digits {
            individual_digits: true,
        };
        let result = pt.apply("abc123def", true);
        assert_eq!(result, vec!["abc", "1", "2", "3", "def"]);
    }

    #[test]
    fn test_pre_tokenizer_sequence() {
        let pt = PreTokenizer::Sequence(vec![PreTokenizer::Whitespace, PreTokenizer::Punctuation]);
        let result = pt.apply("Hello, world!", true);
        assert_eq!(result, vec!["Hello", ",", "world", "!"]);
    }

    #[test]
    fn test_unigram_from_hf_json() {
        let json = r#"{
            "model": {
                "type": "Unigram",
                "unk_id": 0,
                "vocab": [
                    ["<unk>", 0.0],
                    ["▁", -1.0],
                    ["▁the", -2.0],
                    ["▁a", -2.5],
                    ["h", -3.0],
                    ["e", -3.0],
                    ["l", -3.0],
                    ["o", -3.0],
                    ["he", -2.0],
                    ["llo", -2.5]
                ]
            },
            "pre_tokenizer": {
                "type": "Metaspace",
                "replacement": "▁",
                "add_prefix_space": true
            },
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true}
            ]
        }"#;

        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        assert_eq!(tok.tokenizer_type, TokenizerType::SentencePiece);
        assert_eq!(tok.vocab_size, 10);
        assert!(tok.scores.iter().any(|&s| s != 0.0));
    }

    #[test]
    fn test_wordpiece_from_hf_json() {
        let json = r###"{
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "vocab": {
                    "[UNK]": 0,
                    "[CLS]": 1,
                    "[SEP]": 2,
                    "hello": 3,
                    "world": 4,
                    "he": 5,
                    "##llo": 6,
                    "wo": 7,
                    "##rld": 8
                }
            },
            "normalizer": {
                "type": "BertNormalizer",
                "lowercase": true,
                "strip_accents": false
            },
            "pre_tokenizer": {
                "type": "BertPreTokenizer"
            },
            "added_tokens": [
                {"id": 0, "content": "[UNK]", "special": true},
                {"id": 1, "content": "[CLS]", "special": true},
                {"id": 2, "content": "[SEP]", "special": true}
            ]
        }"###;

        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        assert_eq!(tok.tokenizer_type, TokenizerType::WordPiece);
        assert_eq!(tok.wordpiece_prefix, "##");

        // "hello" should encode to [3] (direct match)
        let tokens = tok.encode("hello", false).unwrap();
        assert_eq!(tokens, vec![3]);

        // "hello world" should encode to [3, 4] (both direct matches after whitespace split)
        let tokens = tok.encode("hello world", false).unwrap();
        assert_eq!(tokens, vec![3, 4]);
    }

    #[test]
    fn test_wordpiece_subword_splitting() {
        let json = r###"{
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "vocab": {
                    "[UNK]": 0,
                    "[BOS]": 1,
                    "[EOS]": 2,
                    "un": 3,
                    "##know": 4,
                    "##n": 5,
                    "unknown": 6,
                    "the": 7,
                    "##s": 8
                }
            },
            "pre_tokenizer": { "type": "Whitespace" },
            "added_tokens": [
                {"id": 0, "content": "[UNK]", "special": true},
                {"id": 1, "content": "[BOS]", "special": true},
                {"id": 2, "content": "[EOS]", "special": true}
            ]
        }"###;

        let tok = Tokenizer::from_hf_json_str(json).unwrap();

        // "unknown" is a direct vocabulary match
        let tokens = tok.encode("unknown", false).unwrap();
        assert_eq!(tokens, vec![6]);

        // "the" should encode to [7]
        let tokens = tok.encode("the", false).unwrap();
        assert_eq!(tokens, vec![7]);

        // "thes" should split to "the" + "##s"
        let tokens = tok.encode("thes", false).unwrap();
        assert_eq!(tokens, vec![7, 8]);
    }

    #[test]
    fn test_unigram_viterbi_encoding() {
        let json = r#"{
            "model": {
                "type": "Unigram",
                "unk_id": 0,
                "vocab": [
                    ["<unk>", 0.0],
                    ["<s>", 0.0],
                    ["</s>", 0.0],
                    ["a", -1.0],
                    ["b", -1.0],
                    ["c", -1.0],
                    ["ab", -0.5],
                    ["bc", -0.5],
                    ["abc", -0.1]
                ]
            },
            "pre_tokenizer": { "type": "Whitespace" },
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true},
                {"id": 1, "content": "<s>", "special": true},
                {"id": 2, "content": "</s>", "special": true}
            ]
        }"#;

        let tok = Tokenizer::from_hf_json_str(json).unwrap();

        // "abc" should prefer the single token [abc] (score -0.1) over
        // [a,bc] (score -1.5) or [ab,c] (score -1.5) or [a,b,c] (score -3.0)
        let tokens = tok.encode("abc", false).unwrap();
        assert_eq!(tokens, vec![8]); // id 8 = "abc"
    }

    #[test]
    fn test_bpe_with_pipeline() {
        let json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {
                    "<s>": 0,
                    "</s>": 1,
                    "h": 2,
                    "e": 3,
                    "l": 4,
                    "o": 5,
                    "he": 6,
                    "ll": 7,
                    "hell": 8,
                    "hello": 9,
                    " ": 10
                },
                "merges": [
                    "h e",
                    "l l",
                    "he ll",
                    "hell o"
                ]
            },
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false
            },
            "added_tokens": [
                {"id": 0, "content": "<s>", "special": true},
                {"id": 1, "content": "</s>", "special": true}
            ]
        }"#;

        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        assert_eq!(tok.tokenizer_type, TokenizerType::BPE);
        assert!(tok.pre_tokenizer.is_some());

        // Should encode "hello" -> merge h+e=he, l+l=ll, he+ll=hell, hell+o=hello -> [9]
        let tokens = tok.encode("hello", false).unwrap();
        assert_eq!(tokens, vec![9]);
    }

    #[test]
    fn test_parse_normalizer_types() {
        let nfc: serde_json::Value = serde_json::from_str(r#"{"type": "NFC"}"#).unwrap();
        let result = Tokenizer::parse_normalizer(&nfc);
        assert!(matches!(result, Some(Normalizer::NFC)));

        let bert: serde_json::Value = serde_json::from_str(
            r#"{"type": "BertNormalizer", "lowercase": true, "strip_accents": true}"#,
        )
        .unwrap();
        let result = Tokenizer::parse_normalizer(&bert);
        assert!(matches!(result, Some(Normalizer::Sequence(_))));

        let seq: serde_json::Value = serde_json::from_str(
            r#"{"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "Lowercase"}]}"#,
        )
        .unwrap();
        let result = Tokenizer::parse_normalizer(&seq);
        assert!(matches!(result, Some(Normalizer::Sequence(_))));
    }

    /// Added tokens with ids beyond the base vocab length must still decode.
    /// Regression: `id_to_token` was sized to the base vocab, so added ids
    /// (e.g. 128000..129282 on a 128000 base) failed decode with
    /// `Unknown token ID`.
    #[test]
    fn added_tokens_beyond_base_decode() {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
            "added_tokens": [
                {"id": 5, "content": "<foo>", "special": true},
                {"id": 6, "content": "bar", "special": false}
            ]
        }"#;

        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        // An added token beyond the base vocab decodes as its text, special
        // (not a BOS/EOS/pad/unk role) or not -- a template stop pattern
        // spelled by one must see it -- and neither is an unknown id.
        assert_eq!(tok.decode(&[5]).unwrap(), "<foo>");
        assert_eq!(tok.decode(&[6]).unwrap(), "bar");
        assert_eq!(tok.decode(&[0, 6, 5, 1]).unwrap(), "abar<foo>b");
        // Both are matched whole when encoding, as HF matches added tokens.
        assert_eq!(tok.encode("a<foo>bar", false).unwrap(), vec![0, 5, 6]);
    }

    #[test]
    fn unknown_id_still_errors() {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
            "added_tokens": [
                {"id": 5, "content": "<foo>", "special": true},
                {"id": 6, "content": "bar", "special": false}
            ]
        }"#;

        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        let err = tok.decode(&[999]).unwrap_err();
        assert!(
            matches!(err, TokenizerError::InvalidToken(_)),
            "expected InvalidToken, got {err:?}"
        );
    }

    #[test]
    fn test_parse_pre_tokenizer_types() {
        let bl: serde_json::Value =
            serde_json::from_str(r#"{"type": "ByteLevel", "add_prefix_space": false}"#).unwrap();
        let result = Tokenizer::parse_pre_tokenizer(&bl);
        assert!(matches!(
            result,
            Some(PreTokenizer::ByteLevel {
                add_prefix_space: false
            })
        ));

        let meta: serde_json::Value = serde_json::from_str(
            r#"{"type": "Metaspace", "replacement": "▁", "add_prefix_space": true}"#,
        )
        .unwrap();
        let result = Tokenizer::parse_pre_tokenizer(&meta);
        assert!(matches!(
            result,
            Some(PreTokenizer::Metaspace {
                add_prefix_space: true,
                ..
            })
        ));

        let seq: serde_json::Value = serde_json::from_str(
            r#"{"type": "Sequence", "pretokenizers": [{"type": "Whitespace"}, {"type": "Punctuation"}]}"#,
        )
        .unwrap();
        let result = Tokenizer::parse_pre_tokenizer(&seq);
        assert!(matches!(result, Some(PreTokenizer::Sequence(_))));
    }
}
