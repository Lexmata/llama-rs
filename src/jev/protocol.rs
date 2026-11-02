//! SystemOne wire types and request validation (pure; no model, no server).

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use serde_json::{Value, json};

/// Maximum number of questions per request.
pub const MAX_QUESTIONS: usize = 10;
/// Minimum number of options for a choice question.
pub const MIN_CHOICE_OPTIONS: usize = 2;
/// Maximum number of options for a choice question.
pub const MAX_CHOICE_OPTIONS: usize = 16;
/// Minimum number of levels for a score question.
pub const MIN_SCORE_LEVELS: usize = 2;
/// Maximum number of levels for a score question.
pub const MAX_SCORE_LEVELS: usize = 10;
/// Maximum serialized length (chars) of `state` and, separately, of `questions`.
pub const MAX_SERIALIZED_CHARS: usize = 128_000;
/// Question names that collide with top-level response fields.
pub const RESERVED_QUESTION_NAMES: [&str; 6] =
    ["id", "object", "created", "model", "answers", "usage"];

/// A parsed `POST /v1/systemone` request body.
#[derive(Debug, Clone, Deserialize)]
pub struct SystemOneRequest {
    /// The document or data to classify (string, object or array).
    pub state: Value,
    /// The caller's raw `state` JSON text (preserves object key order).
    #[serde(skip)]
    pub state_text: String,
    /// Questions keyed by caller-chosen name, in request order.
    pub questions: IndexMap<String, Question>,
    /// Accepted and ignored for routing.
    #[serde(default)]
    pub model: Option<String>,
}

/// One question to answer about the state.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Question {
    /// Yes/no probability question.
    Noul {
        /// Question text.
        instructions: String,
        /// Optional descriptions of the true/false outcomes.
        #[serde(default)]
        criteria: Option<NoulCriteria>,
    },
    /// Pick one of several named options.
    Choice {
        /// Question text.
        instructions: String,
        /// Option name to optional description, in request order.
        criteria: IndexMap<String, Option<ChoiceCriterion>>,
    },
    /// Ordered rating scale.
    Score {
        /// Question text.
        instructions: String,
        /// Level names, lowest first.
        criteria: Vec<String>,
    },
}

impl Question {
    /// The question's instruction text.
    pub fn instructions(&self) -> &str {
        match self {
            Question::Noul { instructions, .. }
            | Question::Choice { instructions, .. }
            | Question::Score { instructions, .. } => instructions,
        }
    }
}

/// Descriptions for the two outcomes of a noul question.
#[derive(Debug, Clone, Deserialize)]
pub struct NoulCriteria {
    /// When the answer should be true.
    #[serde(rename = "true", default)]
    pub when_true: Option<String>,
    /// When the answer should be false.
    #[serde(rename = "false", default)]
    pub when_false: Option<String>,
}

/// Description of one choice option.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ChoiceCriterion {
    /// Plain description.
    Text(String),
    /// Structured description.
    Structured {
        /// What the option covers.
        what: Option<String>,
        /// What it must not be used for.
        not_for: Option<String>,
        /// Example inputs.
        #[serde(default)]
        examples: Vec<String>,
    },
}

/// One answer, serialized with a `type` tag.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Answer {
    /// Probability of true (no confidence field).
    Noul {
        /// P(true).
        noul: f64,
    },
    /// Chosen option.
    Choice {
        /// Winning option name.
        choice: String,
        /// Probability per option.
        probabilities: IndexMap<String, f64>,
        /// Confidence of the answer.
        confidence: f64,
    },
    /// Expected level index.
    Score {
        /// Expected (fractional) level index.
        score: f64,
        /// Level index to level name.
        legend: IndexMap<String, String>,
        /// Probability per level index.
        probabilities: IndexMap<String, f64>,
        /// Confidence of the answer.
        confidence: f64,
    },
}

/// Token usage.
#[derive(Debug, Clone, Serialize)]
pub struct Usage {
    /// Prompt tokens.
    pub input_tokens: u64,
    /// Generated tokens (always 0 for classification).
    pub output_tokens: u64,
}

/// A successful SystemOne response.
#[derive(Debug, Clone)]
pub struct SystemOneResponse {
    /// Unique response id.
    pub id: String,
    /// Unix seconds.
    pub created: u64,
    /// Local model id.
    pub model: String,
    /// Answers by question name.
    pub answers: IndexMap<String, Answer>,
    /// Token usage.
    pub usage: Usage,
}

impl SystemOneResponse {
    /// Documented shape, plus each answer copied to the top level.
    pub fn to_json(&self) -> Value {
        let answers = serde_json::to_value(&self.answers).unwrap_or(Value::Null);
        let usage = serde_json::to_value(&self.usage).unwrap_or(Value::Null);
        let mut out = serde_json::Map::new();
        out.insert("id".into(), json!(self.id));
        out.insert("object".into(), json!("systemone.classification"));
        out.insert("created".into(), json!(self.created));
        out.insert("model".into(), json!(self.model));
        out.insert("answers".into(), answers);
        out.insert("usage".into(), usage);
        for (name, answer) in &self.answers {
            if let Ok(v) = serde_json::to_value(answer) {
                out.insert(name.clone(), v);
            }
        }
        Value::Object(out)
    }
}

/// A request validation failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestError {
    /// Human-readable message.
    pub message: String,
    /// Offending request parameter, when known.
    pub param: Option<String>,
}

impl std::fmt::Display for RequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.param {
            Some(p) => write!(f, "{} (param: {p})", self.message),
            None => write!(f, "{}", self.message),
        }
    }
}

impl std::error::Error for RequestError {}

fn rerr(message: impl Into<String>, param: impl Into<String>) -> RequestError {
    RequestError {
        message: message.into(),
        param: Some(param.into()),
    }
}

/// Parse and validate a request body, enforcing all limits.
pub fn parse_request(body: &[u8]) -> Result<SystemOneRequest, RequestError> {
    let root: Value = serde_json::from_slice(body).map_err(|e| RequestError {
        message: e.to_string(),
        param: None,
    })?;
    let obj = root.as_object().ok_or_else(|| RequestError {
        message: "request body must be a JSON object".into(),
        param: None,
    })?;

    let state = obj
        .get("state")
        .cloned()
        .ok_or_else(|| rerr("state is required", "state"))?;
    let state_empty = match &state {
        Value::String(s) => s.trim().is_empty(),
        Value::Object(m) => m.is_empty(),
        Value::Array(a) => a.is_empty(),
        _ => {
            return Err(rerr("state must be a string, object or array", "state"));
        }
    };
    if state_empty {
        return Err(rerr("state must not be empty", "state"));
    }
    if state.to_string().chars().count() > MAX_SERIALIZED_CHARS {
        return Err(rerr(
            format!("state exceeds {MAX_SERIALIZED_CHARS} characters"),
            "state",
        ));
    }

    if !obj.get("questions").is_some_and(Value::is_object) {
        return Err(rerr(
            "questions is required and must be an object",
            "questions",
        ));
    }
    // Re-parse with raw values so question and criteria key order is preserved.
    #[derive(Deserialize)]
    struct Raw {
        state: Box<RawValue>,
        questions: IndexMap<String, Box<RawValue>>,
    }
    let raw: Raw = serde_json::from_slice(body)
        .map_err(|e| rerr(format!("invalid questions: {e}"), "questions"))?;
    let state_text = raw.state.get().to_string();
    let raw_q = raw.questions;
    if raw_q.is_empty() || raw_q.len() > MAX_QUESTIONS {
        return Err(rerr(
            format!("questions must contain 1 to {MAX_QUESTIONS} entries"),
            "questions",
        ));
    }
    let q_chars: usize = raw_q
        .iter()
        .map(|(k, v)| k.chars().count() + v.get().chars().count())
        .sum();
    if q_chars > MAX_SERIALIZED_CHARS {
        return Err(rerr(
            format!("questions exceed {MAX_SERIALIZED_CHARS} characters"),
            "questions",
        ));
    }

    let model = match obj.get("model") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err(rerr("model must be a string", "model")),
    };

    let mut questions = IndexMap::new();
    for (name, raw) in raw_q {
        let qp = format!("questions.{name}");
        if RESERVED_QUESTION_NAMES.contains(&name.as_str()) {
            return Err(rerr(format!("question name '{name}' is reserved"), qp));
        }
        let q: Question = serde_json::from_str(raw.get())
            .map_err(|e| rerr(format!("invalid question '{name}': {e}"), qp.clone()))?;
        validate_question(&q, &qp)?;
        questions.insert(name.clone(), q);
    }
    Ok(SystemOneRequest {
        state,
        state_text,
        questions,
        model,
    })
}

fn validate_question(q: &Question, qp: &str) -> Result<(), RequestError> {
    if q.instructions().trim().is_empty() {
        return Err(rerr(
            "instructions must not be empty",
            format!("{qp}.instructions"),
        ));
    }
    let cp = format!("{qp}.criteria");
    match q {
        Question::Noul { .. } => {}
        Question::Choice { criteria, .. } => {
            if !(MIN_CHOICE_OPTIONS..=MAX_CHOICE_OPTIONS).contains(&criteria.len()) {
                return Err(rerr(
                    format!(
                        "choice criteria must have {MIN_CHOICE_OPTIONS} to {MAX_CHOICE_OPTIONS} options"
                    ),
                    cp,
                ));
            }
        }
        Question::Score { criteria, .. } => {
            if !(MIN_SCORE_LEVELS..=MAX_SCORE_LEVELS).contains(&criteria.len()) {
                return Err(rerr(
                    format!(
                        "score criteria must have {MIN_SCORE_LEVELS} to {MAX_SCORE_LEVELS} levels"
                    ),
                    cp,
                ));
            }
        }
    }
    Ok(())
}

/// Build the OpenAI-style error envelope.
pub fn error_body(message: &str, error_type: &str, param: Option<&str>) -> Value {
    json!({"error": {"message": message, "type": error_type, "param": param, "code": null}})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn err(body: Value) -> RequestError {
        parse_request(body.to_string().as_bytes()).expect_err("expected Err")
    }

    fn q(t: &str) -> Value {
        json!({"type": t, "instructions": "x"})
    }

    #[test]
    fn parses_scaramucci_request() {
        let body = json!({
            "model": "jev-1.13.0",
            "state": {
                "range": {"start": "2020-01-01", "end": "2020-06-30"},
                "range_days": 182,
                "scaramucci": {"start": "2017-07-21", "end": "2017-07-31", "days": 11},
                "times": 2,
                "computed_scaramuccis": 16.54
            },
            "questions": {
                "is_scaramucci": {
                    "type": "noul",
                    "instructions": "One Scaramucci is the length of Anthony Scaramucci's tenure (2017-07-21 to 2017-07-31, 11 days). Is the date range at least 2 Scaramucci(s) long?",
                    "criteria": {
                        "true": "The range lasts at least 2 \u{d7} 11 = 22 days",
                        "false": "The range is shorter than 22 days"
                    }
                }
            }
        });
        let r = parse_request(body.to_string().as_bytes()).unwrap();
        assert_eq!(r.model.as_deref(), Some("jev-1.13.0"));
        assert_eq!(r.questions.len(), 1);
    }

    #[test]
    fn rejects_bad_state() {
        for s in [json!(""), json!({}), json!([])] {
            let e = err(json!({"state": s, "questions": {"a": q("noul")}}));
            assert_eq!(e.param.as_deref(), Some("state"));
        }
    }

    #[test]
    fn rejects_question_counts() {
        let e = err(json!({"state": "s", "questions": {}}));
        assert_eq!(e.param.as_deref(), Some("questions"));
        let mut m = serde_json::Map::new();
        for i in 0..11 {
            m.insert(format!("q{i}"), q("noul"));
        }
        let e = err(json!({"state": "s", "questions": m}));
        assert_eq!(e.param.as_deref(), Some("questions"));
    }

    #[test]
    fn rejects_bad_instructions() {
        let e = err(json!({"state": "s", "questions": {"a": {"type": "noul"}}}));
        assert!(e.param.is_some() || !e.message.is_empty());
        let e =
            err(json!({"state": "s", "questions": {"a": {"type": "noul", "instructions": ""}}}));
        assert_eq!(e.param.as_deref(), Some("questions.a.instructions"));
    }

    #[test]
    fn rejects_unknown_type() {
        let e =
            err(json!({"state": "s", "questions": {"a": {"type": "wat", "instructions": "x"}}}));
        assert!(e.param.is_some());
    }

    #[test]
    fn rejects_choice_option_counts() {
        for n in [1usize, 17] {
            let crit: serde_json::Map<String, Value> =
                (0..n).map(|i| (format!("o{i}"), Value::Null)).collect();
            let e = err(json!({"state": "s", "questions": {"a":
                {"type": "choice", "instructions": "x", "criteria": crit}}}));
            assert_eq!(e.param.as_deref(), Some("questions.a.criteria"));
        }
    }

    #[test]
    fn rejects_score_level_counts() {
        for n in [1usize, 11] {
            let lv: Vec<String> = (0..n).map(|i| format!("l{i}")).collect();
            let e = err(json!({"state": "s", "questions": {"a":
                {"type": "score", "instructions": "x", "criteria": lv}}}));
            assert_eq!(e.param.as_deref(), Some("questions.a.criteria"));
        }
    }

    #[test]
    fn rejects_reserved_name() {
        let e = err(json!({"state": "s", "questions": {"model": q("noul")}}));
        assert_eq!(e.param.as_deref(), Some("questions.model"));
    }

    #[test]
    fn rejects_oversized_state() {
        let big = "a".repeat(MAX_SERIALIZED_CHARS + 1);
        let e = err(json!({"state": big, "questions": {"a": q("noul")}}));
        assert_eq!(e.param.as_deref(), Some("state"));
    }

    #[test]
    fn rejects_non_json() {
        let e = parse_request(b"not json").err().unwrap();
        assert!(e.param.is_none());
        assert!(!e.message.is_empty());
    }

    #[test]
    fn choice_order_is_preserved() {
        // Raw text: a `json!` map would already be key-sorted.
        let body = r#"{"state":"s","questions":{"a":{"type":"choice","instructions":"x",
            "criteria":{"z":null,"a":"d","m":null}}}}"#;
        let r = parse_request(body.as_bytes()).unwrap();
        match &r.questions["a"] {
            Question::Choice { criteria, .. } => {
                let k: Vec<&str> = criteria.keys().map(String::as_str).collect();
                assert_eq!(k, ["z", "a", "m"]);
            }
            _ => panic!("not choice"),
        }
    }

    #[test]
    fn structured_and_null_choice_criteria_parse() {
        let body = json!({"state": "s", "questions": {"a": {"type": "choice", "instructions": "x",
            "criteria": {"p": null, "q": "text",
                "r": {"what": "w", "not_for": "n", "examples": ["e1"]}}}}});
        let r = parse_request(body.to_string().as_bytes()).unwrap();
        match &r.questions["a"] {
            Question::Choice { criteria, .. } => {
                assert!(criteria["p"].is_none());
                assert!(matches!(criteria["q"], Some(ChoiceCriterion::Text(_))));
                assert!(matches!(
                    criteria["r"],
                    Some(ChoiceCriterion::Structured { .. })
                ));
            }
            _ => panic!("not choice"),
        }
    }

    #[test]
    fn response_json_has_both_shapes() {
        let mut answers = IndexMap::new();
        answers.insert("q1".to_string(), Answer::Noul { noul: 0.75 });
        let resp = SystemOneResponse {
            id: "systemone-1".into(),
            created: 5,
            model: "m".into(),
            answers,
            usage: Usage {
                input_tokens: 3,
                output_tokens: 0,
            },
        };
        let v = resp.to_json();
        assert_eq!(v["object"], "systemone.classification");
        assert_eq!(v["answers"]["q1"], v["q1"]);
        assert_eq!(v["usage"]["output_tokens"], 0);
        assert_eq!(v["q1"]["noul"], 0.75);
        assert!(v["q1"].get("confidence").is_none());
    }

    #[test]
    fn error_body_shape() {
        assert_eq!(
            error_body("m", "invalid_request_error", Some("questions")),
            json!({"error": {"message": "m", "type": "invalid_request_error",
                "param": "questions", "code": null}})
        );
    }
}
