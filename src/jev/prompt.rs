//! Bare-v1 prompt rendering, tokenization and state truncation for JEV-9B.

use serde_json::Value;

use super::protocol::{ChoiceCriterion, Question, RequestError, SystemOneRequest};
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

fn one_line(s: &str) -> String {
    s.replace("\r\n", " ").replace(['\n', '\r'], " ")
}

fn choice_line(index: usize, name: &str, crit: &Option<ChoiceCriterion>) -> String {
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
                    parts.push(format!("true: {t}"));
                }
                if let Some(f) = &c.when_false {
                    parts.push(format!("false: {f}"));
                }
            }
            let question = if parts.is_empty() {
                instructions.clone()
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
            question: instructions.clone(),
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
            question: instructions.clone(),
            option_lines: (0..6).map(|i| i.to_string()).collect(),
            labels: criteria.clone(),
        },
    }
}

fn prompt_prefix(kind: Kind) -> String {
    format!("[kind] {}\n[state] ", kind.as_str())
}

fn prompt_suffix(question: &str, option_lines: &[String]) -> String {
    format!(
        "\n[question] {question}\n[options]\n{}\n[decision]:",
        option_lines.join("\n")
    )
}

/// Assemble the full bare-v1 prompt text.
pub fn prompt_text(kind: Kind, state: &str, question: &str, option_lines: &[String]) -> String {
    format!(
        "{}{state}{}",
        prompt_prefix(kind),
        prompt_suffix(question, option_lines)
    )
}

/// Tokenize a prompt (no BOS). Over [`MAX_PROMPT_TOKENS`], only the state is
/// truncated, keeping the first 60% and last 40% of its token budget.
/// `name` is the caller's question name, used for error reporting.
pub fn encode_prompt(
    tok: &Tokenizer,
    name: &str,
    rq: &RenderedQuestion,
    state: &str,
) -> Result<Vec<u32>, RequestError> {
    let enc_err = |e: &dyn std::fmt::Display| RequestError {
        message: format!("tokenization failed: {e}"),
        param: Some(format!("questions.{name}")),
    };
    let full = prompt_text(rq.kind, state, &rq.question, &rq.option_lines);
    let ids = tok.encode(&full, false).map_err(|e| enc_err(&e))?;
    if ids.len() <= MAX_PROMPT_TOKENS {
        return Ok(ids);
    }
    let prefix = tok
        .encode(&prompt_prefix(rq.kind), false)
        .map_err(|e| enc_err(&e))?;
    let suffix = tok
        .encode(&prompt_suffix(&rq.question, &rq.option_lines), false)
        .map_err(|e| enc_err(&e))?;
    let budget = MAX_PROMPT_TOKENS.saturating_sub(prefix.len() + suffix.len());
    if budget < 2 {
        return Err(RequestError {
            message: format!(
                "question is too long: the prompt exceeds {MAX_PROMPT_TOKENS} tokens even without the state"
            ),
            param: Some(format!("questions.{name}")),
        });
    }
    let st = tok.encode(state, false).map_err(|e| enc_err(&e))?;
    let head = budget * 6 / 10;
    let tail = budget - head;
    let mut out = Vec::with_capacity(MAX_PROMPT_TOKENS);
    out.extend_from_slice(&prefix);
    out.extend_from_slice(&st[..head.min(st.len())]);
    out.extend_from_slice(&st[st.len().saturating_sub(tail)..]);
    out.extend_from_slice(&suffix);
    Ok(out)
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
        let h = tok.encode("H", false).expect("h")[0];
        let t = tok.encode("T", false).expect("t")[0];
        let head = mid.len() * 6 / 10;
        assert!(mid[..head].iter().all(|&x| x == h));
        assert!(mid[head..].iter().all(|&x| x == t));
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
