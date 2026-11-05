//! Bare-v1 prompt rendering, tokenization and state truncation for JEV-9B.

use serde_json::Value;

use super::protocol::{
    ChoiceCriterion, MAX_CHOICE_OPTIONS, Question, RequestError, SystemOneRequest,
};
use crate::tokenizer::Tokenizer;

/// Maximum prompt length in tokens; longer inputs have their state truncated.
pub const MAX_PROMPT_TOKENS: usize = 1024;

/// Letters used to label choice options.
const CHOICE_LETTERS: &str = "ABCDEFGHIJKLMNOP";

/// Question kind, as written in the `[kind]` line.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Yes/no probability.
    Noul,
    /// One of several options.
    Choice,
    /// Ordered rating.
    Score,
}

impl Kind {
    /// The kind's prompt/wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Noul => "noul",
            Kind::Choice => "choice",
            Kind::Score => "score",
        }
    }
}

/// A question rendered into its prompt pieces.
#[derive(Clone, Debug)]
pub struct RenderedQuestion {
    /// Question kind.
    pub kind: Kind,
    /// Text of the `[question]` line.
    pub question: String,
    /// Lines of the `[options]` block (single-line each).
    pub option_lines: Vec<String>,
    /// Caller option names / level names, or `["false","true"]` for noul.
    pub labels: Vec<String>,
}

/// Remove JSON whitespace outside string literals, keeping everything else verbatim.
fn minify_json(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_str = false;
    let mut escaped = false;
    for c in raw.chars() {
        if in_str {
            out.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_str = false;
            }
        } else if c == '"' {
            in_str = true;
            out.push(c);
        } else if !c.is_whitespace() {
            out.push(c);
        }
    }
    out
}

/// Render raw state JSON text: a string state verbatim (decoded), anything
/// else minified with the caller's key order and escapes intact.
pub fn render_state_raw(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with('"')
        && let Ok(Value::String(s)) = serde_json::from_str::<Value>(trimmed)
    {
        return s;
    }
    minify_json(trimmed)
}

/// Render a request's state for the `[state]` line.
pub fn render_state(req: &SystemOneRequest) -> String {
    if req.state_text.is_empty() {
        return match &req.state {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
    }
    render_state_raw(&req.state_text)
}

/// Collapse line breaks to spaces: every prompt line the caller fills in
/// (`[question]`, each option) must stay a single line.
fn one_line(s: &str) -> String {
    s.replace("\r\n", " ").replace(['\n', '\r'], " ")
}

// Request validation caps choice options at `MAX_CHOICE_OPTIONS`, one letter
// each; keep the two in step so `choice_line` always has a letter.
const _: () = assert!(CHOICE_LETTERS.len() == MAX_CHOICE_OPTIONS);

fn choice_line(index: usize, name: &str, crit: &Option<ChoiceCriterion>) -> String {
    // `index < MAX_CHOICE_OPTIONS == CHOICE_LETTERS.len()` once a request has
    // passed validation, so the `'?'` fallback is unreachable from the server.
    let letter = CHOICE_LETTERS.chars().nth(index).unwrap_or('?');
    let name = one_line(name);
    let desc = match crit {
        None => String::new(),
        Some(ChoiceCriterion::Text(t)) => one_line(t),
        Some(ChoiceCriterion::Structured {
            what,
            not_for,
            examples,
        }) => {
            let mut parts: Vec<String> = Vec::new();
            if let Some(w) = what {
                parts.push(one_line(w));
            }
            if let Some(n) = not_for {
                parts.push(format!("not for: {}", one_line(n)));
            }
            if !examples.is_empty() {
                let ex: Vec<String> = examples.iter().map(|e| one_line(e)).collect();
                parts.push(format!("examples: {}", ex.join(", ")));
            }
            parts.join("; ")
        }
    };
    if desc.is_empty() {
        format!("{letter}) {name}")
    } else {
        format!("{letter}) {name}: {desc}")
    }
}

/// Render a question into its prompt pieces.
pub fn render_question(q: &Question) -> RenderedQuestion {
    match q {
        Question::Noul {
            instructions,
            criteria,
        } => {
            let mut parts: Vec<String> = Vec::new();
            if let Some(c) = criteria {
                if let Some(t) = &c.when_true {
                    parts.push(format!("true: {}", one_line(t)));
                }
                if let Some(f) = &c.when_false {
                    parts.push(format!("false: {}", one_line(f)));
                }
            }
            let instructions = one_line(instructions);
            let question = if parts.is_empty() {
                instructions
            } else {
                format!("{instructions} ({})", parts.join("; "))
            };
            RenderedQuestion {
                kind: Kind::Noul,
                question,
                option_lines: vec!["false".into(), "true".into()],
                labels: vec!["false".into(), "true".into()],
            }
        }
        Question::Choice {
            instructions,
            criteria,
        } => RenderedQuestion {
            kind: Kind::Choice,
            question: one_line(instructions),
            option_lines: criteria
                .iter()
                .enumerate()
                .map(|(i, (name, c))| choice_line(i, name, c))
                .collect(),
            labels: criteria.keys().cloned().collect(),
        },
        Question::Score {
            instructions,
            criteria,
        } => RenderedQuestion {
            kind: Kind::Score,
            question: one_line(instructions),
            option_lines: (0..super::head::SCORE_LEVELS)
                .map(|i| i.to_string())
                .collect(),
            labels: criteria.clone(),
        },
    }
}

/// Prompt text before the state: `[kind] <kind>\n[state]`.
///
/// The space that separates `[state]` from the state is NOT part of the
/// prefix: a byte-level BPE pre-tokenizer attaches a leading space to the
/// word after it (`" SKU"`), so the space belongs to the state segment.
fn prompt_prefix(kind: Kind) -> String {
    format!("[kind] {}\n[state]", kind.as_str())
}

/// The state segment: `" <state>\n"`.
///
/// The newline that ends the `[state]` line belongs here, not to the suffix:
/// the pre-tokenizer glues a line break onto trailing punctuation (`"}\n"`,
/// `".\n"`), so splitting before it would tokenize the boundary differently
/// from the whole prompt.
fn state_segment(state: &str) -> String {
    format!(" {state}\n")
}

/// Prompt text after the state: `[question] ...` through `[decision]:`.
fn prompt_suffix(question: &str, option_lines: &[String]) -> String {
    format!(
        "[question] {question}\n[options]\n{}\n[decision]:",
        option_lines.join("\n")
    )
}

/// Assemble the full bare-v1 prompt text.
pub fn prompt_text(kind: Kind, state: &str, question: &str, option_lines: &[String]) -> String {
    format!(
        "{}{}{}",
        prompt_prefix(kind),
        state_segment(state),
        prompt_suffix(question, option_lines)
    )
}

/// Token slack allowed between the piece-wise and whole-prompt encodings
/// (two joins, each of which can split or merge a few tokens differently).
const JOIN_SLACK: usize = 16;

/// A request's state segment, tokenized once and shared by every question
/// of the request (it does not depend on the question).
pub struct EncodedState {
    /// The state as rendered, for the exact whole-prompt encoding.
    text: String,
    tokens: Vec<u32>,
    /// Prefix tokens per kind (`Kind as usize`), encoded on first use.
    prefixes: [std::cell::OnceCell<Vec<u32>>; 3],
}

/// The fixed client-facing text for input the tokenizer cannot encode (the
/// detail is logged, never returned), as on the other API surfaces.
pub const NOT_TOKENIZABLE: &str = "the input could not be tokenized";

/// Tokenize the state segment of a request (see [`state_segment`]) as a
/// continuation, for [`encode_prompt_with`].
pub fn encode_state(tok: &Tokenizer, state: &str) -> Result<EncodedState, RequestError> {
    let tokens = tok
        .encode_continuation(&state_segment(state))
        .map_err(|e| {
            tracing::debug!("JEV state could not be tokenized: {e}");
            RequestError {
                message: NOT_TOKENIZABLE.to_string(),
                param: Some("state".to_string()),
            }
        })?;
    Ok(EncodedState {
        text: state.to_string(),
        tokens,
        prefixes: Default::default(),
    })
}

/// Tokenize a prompt (no BOS). Over [`MAX_PROMPT_TOKENS`], only the state is
/// truncated, keeping the first 60% and last 40% of its token budget.
/// `name` is the caller's question name, used for error reporting.
///
/// Convenience over [`encode_prompt_with`] for a single question; a request
/// with several questions encodes its state once with [`encode_state`].
pub fn encode_prompt(
    tok: &Tokenizer,
    name: &str,
    rq: &RenderedQuestion,
    state: &str,
) -> Result<Vec<u32>, RequestError> {
    let st = encode_state(tok, state).map_err(|e| RequestError {
        param: Some(format!("questions.{name}")),
        ..e
    })?;
    encode_prompt_with(tok, name, rq, &st)
}

/// [`encode_prompt`] with the state already tokenized.
///
/// A prompt that fits [`MAX_PROMPT_TOKENS`] is encoded from its whole text,
/// so its tokens are exact for any tokenizer. The piece-wise count (prefix,
/// the request's state tokens, suffix) only decides whether the whole
/// encoding is worth trying (within a small slack of the cap), which avoids
/// re-encoding a state that cannot fit. Over the cap the prompt is
/// `prefix ++ head ++ tail ++ suffix`: the pieces are cut where the
/// pre-tokenizer splits the whole prompt anyway (see [`prompt_prefix`] and
/// [`state_segment`]), only the prefix is encoded as a sequence start, and
/// the state's middle is dropped.
pub fn encode_prompt_with(
    tok: &Tokenizer,
    name: &str,
    rq: &RenderedQuestion,
    state: &EncodedState,
) -> Result<Vec<u32>, RequestError> {
    let enc_err = |e: &dyn std::fmt::Display| {
        tracing::debug!("JEV question '{name}' could not be tokenized: {e}");
        RequestError {
            message: NOT_TOKENIZABLE.to_string(),
            param: Some(format!("questions.{name}")),
        }
    };
    let slot = &state.prefixes[rq.kind as usize];
    let prefix = match slot.get() {
        Some(p) => p,
        None => {
            let p = tok
                .encode(&prompt_prefix(rq.kind), false)
                .map_err(|e| enc_err(&e))?;
            slot.get_or_init(|| p)
        }
    };
    let suffix = tok
        .encode_continuation(&prompt_suffix(&rq.question, &rq.option_lines))
        .map_err(|e| enc_err(&e))?;
    let st = &state.tokens;
    // The pieces can differ from the whole encoding by a few tokens at the
    // two joins, so the exact encoding is tried whenever the pieces are
    // within that slack of the cap. The whole text is then at most about
    // MAX_PROMPT_TOKENS tokens long, so this per-question encode is cheap
    // next to the forward pass; a state far over the cap never gets here.
    if prefix.len() + st.len() + suffix.len() <= MAX_PROMPT_TOKENS + JOIN_SLACK {
        let whole = tok
            .encode(
                &prompt_text(rq.kind, &state.text, &rq.question, &rq.option_lines),
                false,
            )
            .map_err(|e| enc_err(&e))?;
        if whole.len() <= MAX_PROMPT_TOKENS {
            return Ok(whole);
        }
    }
    let budget = MAX_PROMPT_TOKENS.saturating_sub(prefix.len() + suffix.len());
    if budget < 2 {
        return Err(RequestError {
            message: format!(
                "question is too long: the prompt exceeds {MAX_PROMPT_TOKENS} tokens even without the state"
            ),
            param: Some(format!("questions.{name}")),
        });
    }
    let mut out = Vec::with_capacity(MAX_PROMPT_TOKENS);
    out.extend_from_slice(prefix);
    out.extend_from_slice(&truncate_middle(st, budget));
    out.extend_from_slice(&suffix);
    Ok(out)
}

/// Keep the first 60% and last 40% of `budget` tokens of `st`; a segment
/// that already fits is returned whole (never overlapping head and tail).
fn truncate_middle(st: &[u32], budget: usize) -> Vec<u32> {
    if st.len() <= budget {
        return st.to_vec();
    }
    let head = budget * 6 / 10;
    let tail = budget - head;
    let mut out = Vec::with_capacity(budget);
    out.extend_from_slice(&st[..head]);
    out.extend_from_slice(&st[st.len() - tail..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jev::protocol::parse_request;
    use serde_json::json;
    use std::path::Path;

    fn fixture_tok() -> Tokenizer {
        Tokenizer::from_hf_json(Path::new(
            "tests/fixtures/qwen35/hf_reference/tokenizer.json",
        ))
        .expect("fixture tokenizer")
    }

    fn rq(body: Value, name: &str) -> RenderedQuestion {
        let req = parse_request(body.to_string().as_bytes()).expect("valid");
        render_question(&req.questions[name])
    }

    #[test]
    fn prompt_text_matches_card_example() {
        let lines: Vec<String> = [
            "A) issue_warning",
            "B) renegotiate",
            "C) dual_source",
            "D) maintain",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let got = prompt_text(
            Kind::Choice,
            "SKU AX-330 stock at 8% of safety level; supplier late twice this quarter.",
            "Supplier response for this scenario.",
            &lines,
        );
        let want = "[kind] choice\n[state] SKU AX-330 stock at 8% of safety level; supplier late twice this quarter.\n[question] Supplier response for this scenario.\n[options]\nA) issue_warning\nB) renegotiate\nC) dual_source\nD) maintain\n[decision]:";
        assert_eq!(got, want);
    }

    #[test]
    fn noul_lines_are_false_true() {
        let r = rq(
            json!({"state":"s","questions":{"q":{"type":"noul","instructions":"Q?"}}}),
            "q",
        );
        assert_eq!(r.kind, Kind::Noul);
        assert_eq!(r.option_lines, ["false", "true"]);
        assert_eq!(r.labels, ["false", "true"]);
    }

    #[test]
    fn score_lines_are_0_to_5() {
        let r = rq(
            json!({"state":"s","questions":{"q":{"type":"score","instructions":"Q?","criteria":["bad","ok","good"]}}}),
            "q",
        );
        assert_eq!(r.option_lines, ["0", "1", "2", "3", "4", "5"]);
        assert_eq!(r.labels, ["bad", "ok", "good"]);
    }

    #[test]
    fn noul_criteria_inline() {
        let both = rq(
            json!({"state":"s","questions":{"q":{"type":"noul","instructions":"Q?","criteria":{"true":"T","false":"F"}}}}),
            "q",
        );
        assert_eq!(both.question, "Q? (true: T; false: F)");
        let only_true = rq(
            json!({"state":"s","questions":{"q":{"type":"noul","instructions":"Q?","criteria":{"true":"T"}}}}),
            "q",
        );
        assert_eq!(only_true.question, "Q? (true: T)");
        let none = rq(
            json!({"state":"s","questions":{"q":{"type":"noul","instructions":"Q?"}}}),
            "q",
        );
        assert_eq!(none.question, "Q?");
    }

    #[test]
    fn choice_lines_letters_and_descriptions() {
        // Raw text, not `json!`, so the caller's key order is what gets parsed.
        let body = r#"{"state":"s","questions":{"q":{"type":"choice","instructions":"Q?","criteria":{
            "refund":"wants money back",
            "other":null,
            "x":{"what":"what","not_for":"nf","examples":["e1","e2"]},
            "multi\nline":"a\nb"
        }}}}"#;
        let req = parse_request(body.as_bytes()).expect("valid");
        let r = render_question(&req.questions["q"]);
        assert_eq!(r.option_lines[0], "A) refund: wants money back");
        assert_eq!(r.option_lines[1], "B) other");
        assert_eq!(
            r.option_lines[2],
            "C) x: what; not for: nf; examples: e1, e2"
        );
        assert_eq!(r.option_lines[3], "D) multi line: a b");
        assert_eq!(r.labels[3], "multi\nline");
    }

    #[test]
    fn render_state_string_verbatim_and_object_compact() {
        let s = parse_request(
            json!({"state":"line1\n  \"q\"","questions":{"q":{"type":"noul","instructions":"Q?"}}})
                .to_string()
                .as_bytes(),
        )
        .expect("valid");
        assert_eq!(render_state(&s), "line1\n  \"q\"");
        let body = r#"{"state": {"z":1, "a":{"y":2,"b":"x  y"}}, "questions":{"q":{"type":"noul","instructions":"Q?"}}}"#;
        let o = parse_request(body.as_bytes()).expect("valid");
        assert_eq!(render_state(&o), r#"{"z":1,"a":{"y":2,"b":"x  y"}}"#);
        assert_eq!(
            render_state_raw(r#"{"z":1, "a":{"y":2,"b":3}}"#),
            r#"{"z":1,"a":{"y":2,"b":3}}"#
        );
    }

    #[test]
    fn encode_matches_hf_ids() {
        let raw = std::fs::read_to_string("tests/fixtures/qwen35/hf_reference/reference.json")
            .expect("reference.json");
        let v: Value = serde_json::from_str(&raw).expect("json");
        let text = v["prompt_ids"]["text"].as_str().expect("text");
        let want: Vec<u32> = v["prompt_ids"]["ids"]
            .as_array()
            .expect("ids")
            .iter()
            .map(|x| x.as_u64().expect("id") as u32)
            .collect();
        let got = fixture_tok().encode(text, false).expect("encode");
        assert_eq!(got, want);
        let r = rq(
            json!({"state":"hi","questions":{"q":{"type":"noul","instructions":"q?"}}}),
            "q",
        );
        assert_eq!(
            encode_prompt(&fixture_tok(), "q", &r, "hi").expect("ok"),
            want
        );
    }

    #[test]
    fn long_state_is_truncated_head_and_tail() {
        let tok = fixture_tok();
        let r = rq(
            json!({"state":"s","questions":{"q":{"type":"noul","instructions":"Q?"}}}),
            "q",
        );
        let state = format!("{}{}", "H".repeat(3000), "T".repeat(3000));
        let ids = encode_prompt(&tok, "q", &r, &state).expect("ok");
        assert_eq!(ids.len(), MAX_PROMPT_TOKENS);
        let prefix = tok.encode(&prompt_prefix(Kind::Noul), false).expect("p");
        let suffix = tok
            .encode(&prompt_suffix(&r.question, &r.option_lines), false)
            .expect("s");
        assert_eq!(&ids[..prefix.len()], &prefix[..]);
        assert_eq!(&ids[ids.len() - suffix.len()..], &suffix[..]);
        let mid = &ids[prefix.len()..ids.len() - suffix.len()];
        let one = |s: &str| tok.encode(s, false).expect("enc")[0];
        let (sp, h, t, nl) = (one(" "), one("H"), one("T"), one("\n"));
        let head = mid.len() * 6 / 10;
        // The head keeps the separating space, the tail the closing newline.
        assert_eq!(mid[0], sp);
        assert!(mid[1..head].iter().all(|&x| x == h));
        assert!(mid[head..mid.len() - 1].iter().all(|&x| x == t));
        assert_eq!(mid[mid.len() - 1], nl);
    }

    #[test]
    fn truncate_middle_emits_short_segment_whole() {
        let st: Vec<u32> = (0..5).collect();
        assert_eq!(truncate_middle(&st, 5), st);
        assert_eq!(truncate_middle(&st, 9), st);
        let long: Vec<u32> = (0..100).collect();
        let got = truncate_middle(&long, 10);
        assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 96, 97, 98, 99]);
    }

    /// The real JEV-9B pre-tokenizer: NFC, then the Qwen `Split` regex, then
    /// byte-level mapping.
    const QWEN_PRE_TOKENIZER: &str = r#"{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}"#;

    /// The fixture's byte vocabulary with the real pre-tokenizer and a few
    /// merges that only fire when a boundary is tokenized like the whole
    /// prompt: a space glued to the next word or brace, and a line break
    /// glued to trailing punctuation.
    fn boundary_tok() -> Tokenizer {
        let raw = std::fs::read_to_string("tests/fixtures/qwen35/hf_reference/tokenizer.json")
            .expect("fixture tokenizer.json");
        let mut v: Value = serde_json::from_str(&raw).expect("json");
        v["normalizer"] = json!({"type": "NFC"});
        v["pre_tokenizer"] = serde_json::from_str(QWEN_PRE_TOKENIZER).expect("pre");
        let pairs = [
            ("Ġ", "S"),
            ("Ġ", "{"),
            ("Ġ", "s"),
            ("}", "Ċ"),
            (".", "Ċ"),
            ("Ġ", "Ġ"),
            ("Ċ", "Ċ"),
            ("S", "K"),
        ];
        let vocab = v["model"]["vocab"].as_object_mut().expect("vocab");
        let first_id = vocab.len() as u64;
        for (id, (a, b)) in (first_id..).zip(pairs) {
            assert!(vocab.contains_key(a) && vocab.contains_key(b), "{a} {b}");
            vocab.insert(format!("{a}{b}"), json!(id));
        }
        v["model"]["merges"] = json!(
            pairs
                .iter()
                .map(|(a, b)| format!("{a} {b}"))
                .collect::<Vec<_>>()
        );
        Tokenizer::from_hf_json_str(&v.to_string()).expect("boundary tokenizer")
    }

    const BOUNDARY_STATES: [&str; 7] = [
        "SKU AX-330 stock at 8% of safety level.",
        r#"{"z":1,"a":{"b":"x"}}"#,
        "trailing space ",
        "two\nlines}",
        "  leading spaces",
        "ends with newline\n",
        "s",
    ];

    fn assert_split_matches_whole(tok: &Tokenizer, states: &[&str]) {
        let r = rq(
            json!({"state":"s","questions":{"q":{"type":"noul","instructions":"Is it ok?"}}}),
            "q",
        );
        for state in states {
            let whole = tok
                .encode(
                    &prompt_text(r.kind, state, &r.question, &r.option_lines),
                    false,
                )
                .expect("whole");
            // The pieces the truncation path concatenates (prefix as a
            // sequence start, state and suffix as continuations).
            let mut split = tok.encode(&prompt_prefix(r.kind), false).expect("prefix");
            split.extend(
                tok.encode_continuation(&state_segment(state))
                    .expect("state"),
            );
            split.extend(
                tok.encode_continuation(&prompt_suffix(&r.question, &r.option_lines))
                    .expect("suffix"),
            );
            assert_eq!(split, whole, "state {state:?}");
            // A fitting prompt is the whole encoding itself.
            assert_eq!(encode_prompt(tok, "q", &r, state).expect("fit"), whole);
        }
    }

    #[test]
    fn split_encoding_matches_whole_prompt_at_state_boundaries() {
        let tok = boundary_tok();
        assert_split_matches_whole(&tok, &BOUNDARY_STATES);
        // The merges really do see the boundary: cutting at the old places
        // (trailing space in the prefix, newline in the suffix) differs.
        let r = rq(
            json!({"state":"s","questions":{"q":{"type":"noul","instructions":"Is it ok?"}}}),
            "q",
        );
        for state in ["SKU stock.", r#"{"a":1}"#] {
            let whole = tok
                .encode(
                    &prompt_text(r.kind, state, &r.question, &r.option_lines),
                    false,
                )
                .expect("whole");
            let mut old = tok.encode("[kind] noul\n[state] ", false).expect("p");
            old.extend(tok.encode(state, false).expect("s"));
            old.extend(
                tok.encode(
                    &format!("\n{}", prompt_suffix(&r.question, &r.option_lines)),
                    false,
                )
                .expect("q"),
            );
            assert_ne!(old, whole, "old split should differ for {state:?}");
        }
    }

    #[test]
    fn truncated_prompt_keeps_whole_prompt_boundaries() {
        let tok = boundary_tok();
        let r = rq(
            json!({"state":"s","questions":{"q":{"type":"noul","instructions":"Is it ok?"}}}),
            "q",
        );
        let state = format!("SKU {} end.", "word ".repeat(2000));
        let ids = encode_prompt(&tok, "q", &r, &state).expect("ok");
        assert_eq!(ids.len(), MAX_PROMPT_TOKENS);
        let prefix = tok.encode(&prompt_prefix(r.kind), false).expect("p");
        let st = tok.encode(&state_segment(&state), false).expect("s");
        let suffix = tok
            .encode(&prompt_suffix(&r.question, &r.option_lines), false)
            .expect("q");
        let budget = MAX_PROMPT_TOKENS - prefix.len() - suffix.len();
        let mut want = prefix.clone();
        want.extend(truncate_middle(&st, budget));
        want.extend(&suffix);
        assert_eq!(ids, want);
        // The head starts with the merged " S" and the tail ends with ".\n",
        // exactly as in the untruncated encoding.
        let gs = tok.encode(" S", false).expect("gs");
        assert_eq!(gs.len(), 1);
        assert_eq!(ids[prefix.len()], gs[0]);
        let dot_nl = tok.encode(".\n", false).expect("dn");
        assert_eq!(dot_nl.len(), 1);
        assert_eq!(ids[ids.len() - suffix.len() - 1], dot_nl[0]);
    }

    /// Opt-in: the same boundary property with the real JEV-9B tokenizer.
    #[test]
    fn real_tokenizer_split_matches_whole_prompt() {
        let Ok(dir) = std::env::var("JEV_9B_DIR") else {
            eprintln!("skipping: JEV_9B_DIR not set");
            return;
        };
        let tok = Tokenizer::from_hf_json(Path::new(&dir).join("tokenizer.json"))
            .expect("real tokenizer");
        assert_split_matches_whole(&tok, &BOUNDARY_STATES);
        let r = rq(
            json!({"state":"s","questions":{"q":{"type":"noul","instructions":"Is it ok?"}}}),
            "q",
        );
        let state = format!("{{\"log\":\"{}\"}}", "entry ".repeat(3000));
        let ids = encode_prompt(&tok, "q", &r, &state).expect("ok");
        assert_eq!(ids.len(), MAX_PROMPT_TOKENS);
    }

    #[test]
    fn question_text_is_one_line() {
        let r = rq(
            json!({"state":"s","questions":{"q":{"type":"noul","instructions":"Is it\nok?",
                "criteria":{"true":"yes\r\nreally","false":"no\rway"}}}}),
            "q",
        );
        assert_eq!(r.question, "Is it ok? (true: yes really; false: no way)");
        let c = rq(
            json!({"state":"s","questions":{"q":{"type":"choice","instructions":"Pick\none",
                "criteria":{"a":null,"b":null}}}}),
            "q",
        );
        assert_eq!(c.question, "Pick one");
        let s = rq(
            json!({"state":"s","questions":{"q":{"type":"score","instructions":"Rate\nit",
                "criteria":["lo","hi"]}}}),
            "q",
        );
        assert_eq!(s.question, "Rate it");
        let text = prompt_text(r.kind, "st", &r.question, &r.option_lines);
        assert_eq!(
            text.lines().filter(|l| l.starts_with("[question]")).count(),
            1
        );
        assert!(text.contains("[question] Is it ok? (true: yes really; false: no way)\n"));
    }

    #[test]
    fn oversized_question_is_400() {
        let tok = fixture_tok();
        let r = rq(
            json!({"state":"s","questions":{"big":{"type":"noul","instructions":"x".repeat(2000)}}}),
            "big",
        );
        let e = encode_prompt(&tok, "big", &r, "state").expect_err("too long");
        assert_eq!(e.param.as_deref(), Some("questions.big"));
    }
}
