//! TikToken tokenizer support (Moonshot Kimi / Moonlight, DeepSeek-V3-family
//! releases that ship `tiktoken.model` instead of `tokenizer.json`).
//!
//! `tiktoken.model` format: one token per line, `<base64(token bytes)> <rank>`.
//! The rank doubles as the token id and as the BPE merge priority: encoding
//! splits text with the model family's declared regex, then greedily merges
//! adjacent byte segments, always taking the pair whose concatenation has the
//! lowest rank, until no adjacent pair concatenates to a known token.
//!
//! Special tokens (`[BOS]`, `<|im_end|>`, …) come from the sibling
//! `tokenizer_config.json` `added_tokens_decoder` map; they are matched as
//! literal strings before BPE and never split.

use std::collections::HashMap;

use super::{TokenizerError, TokenizerResult};

/// Split pattern declared by the Moonshot tokenizer family (Moonlight,
/// Kimi K2). Requires class intersection and one negative lookahead, hence
/// fancy-regex. Extracted verbatim from the model release's tokenizer
/// definition (model metadata, like its config).
const MOONSHOT_PAT: &str = concat!(
    r"[\p{Han}]+",
    "|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    "|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    "|",
    r"\p{N}{1,3}",
    "|",
    r" ?[^\s\p{L}\p{N}]+[\r\n]*",
    "|",
    r"\s*[\r\n]+",
    "|",
    r"\s+(?!\S)",
    "|",
    r"\s+",
);

/// A parsed tiktoken vocabulary plus special tokens.
pub struct TikTokenVocab {
    /// token bytes -> rank (= token id)
    pub ranks: HashMap<Vec<u8>, u32>,
    /// rank -> token bytes (index = id)
    pub id_to_bytes: Vec<Vec<u8>>,
    /// special token string -> id
    pub specials: HashMap<String, u32>,
    /// id -> special token string (sparse, above the base vocab)
    pub id_to_special: HashMap<u32, String>,
    split_re: fancy_regex::Regex,
}

impl std::fmt::Debug for TikTokenVocab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TikTokenVocab")
            .field("vocab_size", &self.id_to_bytes.len())
            .field("num_specials", &self.specials.len())
            .finish_non_exhaustive()
    }
}

impl TikTokenVocab {
    /// Parse `tiktoken.model` content (`<base64> <rank>` per line).
    pub fn parse(model_content: &str) -> TokenizerResult<Self> {
        let mut ranks: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut max_rank = 0u32;
        for (line_no, line) in model_content.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let (b64, rank_str) = line.split_once(' ').ok_or_else(|| {
                TokenizerError::EncodingError(format!(
                    "tiktoken.model line {}: expected '<base64> <rank>'",
                    line_no + 1
                ))
            })?;
            let bytes = base64_decode(b64).ok_or_else(|| {
                TokenizerError::EncodingError(format!(
                    "tiktoken.model line {}: invalid base64",
                    line_no + 1
                ))
            })?;
            let rank: u32 = rank_str.parse().map_err(|_| {
                TokenizerError::EncodingError(format!(
                    "tiktoken.model line {}: invalid rank {rank_str:?}",
                    line_no + 1
                ))
            })?;
            max_rank = max_rank.max(rank);
            ranks.insert(bytes, rank);
        }
        if ranks.is_empty() {
            return Err(TokenizerError::EncodingError(
                "tiktoken.model contained no tokens".into(),
            ));
        }

        let mut id_to_bytes = vec![Vec::new(); (max_rank + 1) as usize];
        for (bytes, &rank) in &ranks {
            id_to_bytes[rank as usize] = bytes.clone();
        }

        let split_re = fancy_regex::Regex::new(MOONSHOT_PAT)
            .map_err(|e| TokenizerError::EncodingError(format!("tiktoken pattern: {e}")))?;

        Ok(Self {
            ranks,
            id_to_bytes,
            specials: HashMap::new(),
            id_to_special: HashMap::new(),
            split_re,
        })
    }

    /// Register a special token (from tokenizer_config's added_tokens_decoder).
    pub fn add_special(&mut self, content: &str, id: u32) {
        self.specials.insert(content.to_string(), id);
        self.id_to_special.insert(id, content.to_string());
    }

    /// Encode text (no special-token splitting — caller handles specials).
    pub fn encode_ordinary(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        let mut out = Vec::new();
        let mut start = 0;
        while let Ok(Some(m)) = self.split_re.find_from_pos(text, start) {
            out.extend(self.bpe_piece(m.as_str().as_bytes())?);
            if m.end() == start {
                break; // zero-width safety
            }
            start = m.end();
        }
        Ok(out)
    }

    /// Encode text, matching registered special tokens as literals first.
    pub fn encode_with_specials(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        if self.specials.is_empty() {
            return self.encode_ordinary(text);
        }
        let mut out = Vec::new();
        let mut rest = text;
        'outer: while !rest.is_empty() {
            // Find the earliest special-token occurrence.
            let mut best: Option<(usize, &str, u32)> = None;
            for (s, &id) in &self.specials {
                if let Some(pos) = rest.find(s.as_str())
                    && best.is_none_or(|(bp, bs, _)| pos < bp || (pos == bp && s.len() > bs.len()))
                {
                    best = Some((pos, s, id));
                }
            }
            match best {
                Some((pos, s, id)) => {
                    out.extend(self.encode_ordinary(&rest[..pos])?);
                    out.push(id);
                    rest = &rest[pos + s.len()..];
                }
                None => {
                    out.extend(self.encode_ordinary(rest)?);
                    break 'outer;
                }
            }
        }
        Ok(out)
    }

    /// Greedy lowest-rank BPE over one pre-tokenized piece.
    fn bpe_piece(&self, piece: &[u8]) -> TokenizerResult<Vec<u32>> {
        if let Some(&rank) = self.ranks.get(piece) {
            return Ok(vec![rank]);
        }
        // Start from single bytes.
        let mut parts: Vec<&[u8]> = Vec::with_capacity(piece.len());
        for i in 0..piece.len() {
            parts.push(&piece[i..i + 1]);
        }
        loop {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..parts.len().saturating_sub(1) {
                let merged = [parts[i], parts[i + 1]].concat();
                if let Some(&rank) = self.ranks.get(&merged)
                    && best.is_none_or(|(_, br)| rank < br)
                {
                    best = Some((i, rank));
                }
            }
            let Some((i, _)) = best else { break };
            let merged_range = {
                let start = parts[i].as_ptr() as usize - piece.as_ptr() as usize;
                let end = start + parts[i].len() + parts[i + 1].len();
                start..end
            };
            parts.splice(i..i + 2, [&piece[merged_range]]);
        }
        parts
            .iter()
            .map(|p| {
                self.ranks.get(*p).copied().ok_or_else(|| {
                    TokenizerError::InvalidToken(format!(
                        "tiktoken byte segment {:?} not in vocab",
                        p
                    ))
                })
            })
            .collect()
    }

    /// The bytes of token `id`, or `None` for an unknown id. Gaps in the
    /// rank table are stored as empty byte strings, and a real token is never
    /// empty, so an empty entry is always an unknown id (id 0 included). The
    /// one lookup rule for every decode path.
    pub fn bytes_of(&self, id: u32) -> Option<&[u8]> {
        self.id_to_bytes
            .get(id as usize)
            .filter(|b| !b.is_empty())
            .map(Vec::as_slice)
    }

    /// Decode one token by the tokenizer's shared rule into `out`, keeping
    /// an unfinished character's bytes in `pending`: a special token ends any
    /// byte sequence before it (unfinished bytes become U+FFFD) and adds no
    /// text, and a gap id is an error. The single tiktoken decode step, used
    /// by [`Self::decode`] and `Tokenizer::decode_token_streaming_into`.
    pub fn decode_token_into(
        &self,
        id: u32,
        pending: &mut Vec<u8>,
        out: &mut String,
    ) -> TokenizerResult<()> {
        if self.id_to_special.contains_key(&id) {
            super::drain_utf8_lossy_into(pending, out);
            return Ok(());
        }
        let tok = self
            .bytes_of(id)
            .ok_or_else(|| TokenizerError::InvalidToken(format!("Unknown tiktoken ID: {id}")))?;
        pending.extend_from_slice(tok);
        super::flush_valid_utf8_into(pending, out);
        Ok(())
    }

    /// Decode `ids` by the shared rule (the same text `Tokenizer::decode`
    /// produces): [`Self::decode_token_into`] over the ids, then finished.
    pub fn decode(&self, ids: &[u32]) -> TokenizerResult<String> {
        let mut pending = Vec::new();
        let mut text = String::new();
        for &id in ids {
            self.decode_token_into(id, &mut pending, &mut text)?;
        }
        super::drain_utf8_lossy_into(&mut pending, &mut text);
        Ok(text)
    }
}

/// Minimal base64 (standard alphabet, padded) decoder — tiktoken.model uses
/// plain standard base64 and the repo has no base64 dependency.
fn base64_decode(s: &str) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a' + 26) as u32),
            b'0'..=b'9' => Some((c - b'0' + 52) as u32),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let s = s.trim_end_matches('=').as_bytes();
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    for chunk in s.chunks(4) {
        let n_bytes = match chunk.len() {
            4 => 3,
            3 => 2,
            2 => 1,
            _ => return None,
        };
        let mut acc = 0u32;
        for &c in chunk {
            acc = (acc << 6) | val(c)?;
        }
        acc <<= 6 * (4 - chunk.len()); // pad to 24 bits
        for b in 0..n_bytes {
            out.push(((acc >> (16 - 8 * b)) & 0xFF) as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b64(bytes: &[u8]) -> String {
        // Tiny standard-base64 encoder for test fixtures.
        const ABC: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let mut acc = 0u32;
            for (i, &b) in chunk.iter().enumerate() {
                acc |= (b as u32) << (16 - 8 * i);
            }
            for i in 0..4 {
                if i <= chunk.len() {
                    out.push(ABC[((acc >> (18 - 6 * i)) & 0x3F) as usize] as char);
                } else {
                    out.push('=');
                }
            }
        }
        out
    }

    fn tiny_vocab() -> TikTokenVocab {
        // Ranks: single bytes h,e,l,o,space,w,r,d get low ids; merged tokens
        // in merge-priority order: "he"(8) "hel"(9) "hell"(10) "hello"(11)
        // " w"(12) " wo"(13) " wor"(14) " worl"(15) " world"(16)
        let entries: Vec<(&[u8], u32)> = vec![
            (b"h", 0),
            (b"e", 1),
            (b"l", 2),
            (b"o", 3),
            (b" ", 4),
            (b"w", 5),
            (b"r", 6),
            (b"d", 7),
            (b"he", 8),
            (b"hel", 9),
            (b"hell", 10),
            (b"hello", 11),
            (b" w", 12),
            (b" wo", 13),
            (b" wor", 14),
            (b" worl", 15),
            (b" world", 16),
        ];
        let content: String = entries
            .iter()
            .map(|(bytes, rank)| format!("{} {rank}\n", b64(bytes)))
            .collect();
        TikTokenVocab::parse(&content).unwrap()
    }

    #[test]
    fn test_parse_and_decode_roundtrip() {
        let v = tiny_vocab();
        assert_eq!(v.ranks.len(), 17);
        assert_eq!(v.id_to_bytes[11], b"hello");
        assert_eq!(v.decode(&[11, 16]).unwrap(), "hello world");
    }

    /// Greedy lowest-rank merging must find the full-word tokens.
    #[test]
    fn test_encode_greedy_rank_bpe() {
        let v = tiny_vocab();
        let ids = v.encode_ordinary("hello world").unwrap();
        assert_eq!(ids, vec![11, 16], "expected whole-word merges, got {ids:?}");
    }

    /// Pieces the vocab can't fully merge fall back to byte tokens.
    #[test]
    fn test_encode_partial_merge() {
        let v = tiny_vocab();
        // "held": he(8) merges, then he+l -> hel(9); "d" has no continuation.
        let ids = v.encode_ordinary("held").unwrap();
        assert_eq!(ids, vec![9, 7]);
    }

    /// `decode` follows the shared rule: bytes split by a special token are
    /// finished at it, and a gap id is unknown.
    #[test]
    fn test_decode_shared_rule() {
        let content = format!(
            "{} 0\n{} 1\n{} 3\n",
            b64(&[0xE4]),
            b64(&[0xB8, 0xAD]),
            b64(b"x")
        );
        let mut v = TikTokenVocab::parse(&content).unwrap();
        v.add_special("<|s|>", 100);
        assert_eq!(v.decode(&[0, 1]).unwrap(), "\u{4E2D}");
        assert_eq!(v.decode(&[0, 100, 1]).unwrap(), "\u{FFFD}\u{FFFD}\u{FFFD}");
        assert_eq!(v.decode(&[3, 100, 3]).unwrap(), "xx");
        assert!(v.decode(&[3, 2]).is_err(), "rank 2 is a gap");
    }

    /// Special tokens match as literals and never get BPE'd.
    #[test]
    fn test_specials_split() {
        let mut v = tiny_vocab();
        v.add_special("<|end|>", 100);
        let ids = v.encode_with_specials("hello<|end|> world").unwrap();
        assert_eq!(ids, vec![11, 100, 16]);
        // Decode skips specials.
        assert_eq!(v.decode(&ids).unwrap(), "hello world");
    }

    /// The Moonshot split pattern keeps leading spaces attached to words and
    /// splits number runs to <= 3 digits.
    #[test]
    fn test_moonshot_split_pattern() {
        let v = tiny_vocab();
        let re = &v.split_re;
        let pieces: Vec<&str> = {
            let mut out = Vec::new();
            let mut start = 0;
            while let Ok(Some(m)) = re.find_from_pos("The capital 12345", start) {
                out.push(m.as_str());
                start = m.end();
            }
            out
        };
        assert_eq!(pieces, vec!["The", " capital", " ", "123", "45"]);
    }
}
