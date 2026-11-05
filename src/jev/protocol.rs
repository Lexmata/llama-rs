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
/// Maximum serialized length (chars) of `state` and, separately, of
/// `questions`. Both are measured the same way: as compact JSON after
/// decoding, so whitespace and `\uXXXX` escapes in the body do not count.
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

/// One question to answer about the state. An unknown field (a misspelled
/// `criteria`, say) is a 400, never silently ignored.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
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
#[serde(deny_unknown_fields)]
pub struct NoulCriteria {
    /// When the answer should be true.
    #[serde(rename = "true", default)]
    pub when_true: Option<String>,
    /// When the answer should be false.
    #[serde(rename = "false", default)]
    pub when_false: Option<String>,
}

/// Description of one choice option. The structured form takes only its
/// own fields: an object with any other key (`description`, `notFor`) is
/// refused rather than parsed as an empty description.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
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
    /// Documented shape, plus each answer copied to the top level, as a
    /// `Value`.
    ///
    /// A `Value` sorts object keys, so this loses the caller's question and
    /// option order; use [`SystemOneResponse::to_json_bytes`] for the wire.
    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }

    /// The wire body: answers in the caller's question order and every
    /// `probabilities` map in the caller's option (or level) order.
    pub fn to_json_bytes(&self) -> Vec<u8> {
        serde_json::to_vec(self).unwrap_or_default()
    }
}

/// Serialized field by field (not through a `Value`) so `answers`, the
/// top-level answer copies and each answer's maps keep their insertion
/// order, without enabling serde_json's crate-wide `preserve_order`.
impl Serialize for SystemOneResponse {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut m = s.serialize_map(Some(6 + self.answers.len()))?;
        m.serialize_entry("id", &self.id)?;
        m.serialize_entry("object", "systemone.classification")?;
        m.serialize_entry("created", &self.created)?;
        m.serialize_entry("model", &self.model)?;
        m.serialize_entry("answers", &self.answers)?;
        m.serialize_entry("usage", &self.usage)?;
        for (name, answer) in &self.answers {
            m.serialize_entry(name, answer)?;
        }
        m.end()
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

/// A JSON object's members in document order, duplicates kept, values unparsed.
///
/// `serde_json::Value` sorts keys and keeps only the last of a duplicated
/// key; this keeps both facts visible so the caller's order is preserved and
/// an ambiguous duplicate can be refused instead of silently dropped.
struct RawEntries(Vec<(String, Box<RawValue>)>);

impl<'de> Deserialize<'de> for RawEntries {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = RawEntries;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<RawEntries, A::Error> {
                let mut out = Vec::new();
                while let Some(key) = map.next_key::<String>()? {
                    let value: Box<RawValue> = map.next_value()?;
                    out.push((key, value));
                }
                Ok(RawEntries(out))
            }
        }
        d.deserialize_map(V)
    }
}

impl RawEntries {
    /// Parse `raw` as an object, or `None` if it is not one.
    fn parse(raw: &str) -> Option<Self> {
        serde_json::from_str(raw).ok()
    }

    /// The first key that appears more than once.
    fn duplicate(&self) -> Option<&str> {
        let mut seen = std::collections::HashSet::new();
        self.0
            .iter()
            .map(|(k, _)| k.as_str())
            .find(|k| !seen.insert(*k))
    }

    fn get(&self, key: &str) -> Option<&RawValue> {
        self.0
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_ref())
    }
}

/// A step in a JSON path: an object key or an array index.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PathSeg {
    Key(String),
    Index(usize),
}

/// Render `root` plus `segs` as `root.a.b[2].k`.
fn render_path(root: &str, segs: &[PathSeg]) -> String {
    let mut out = root.to_string();
    for seg in segs {
        match seg {
            PathSeg::Key(k) => {
                out.push('.');
                out.push_str(k);
            }
            PathSeg::Index(i) => out.push_str(&format!("[{i}]")),
        }
    }
    out
}

/// The path (as segments below the value) of the first key duplicated
/// anywhere inside the JSON value `raw`, which is rendered into the prompt
/// verbatim: a model must never see an object the request's own validation
/// (which keeps only the last duplicate) measured differently.
///
/// One streaming pass that stops at the first duplicate: scalars are
/// skipped, only the keys of the objects on the current path are held, and
/// nothing is built for the path until a duplicate is found.
fn nested_duplicate(raw: &str) -> Option<Vec<PathSeg>> {
    use std::cell::RefCell;

    /// Marker error that stops the walk at the first duplicate.
    const FOUND: &str = "\u{0}duplicate";

    struct Walk<'a> {
        path: &'a RefCell<Vec<PathSeg>>,
        found: &'a RefCell<Option<Vec<PathSeg>>>,
    }

    impl<'de> serde::de::DeserializeSeed<'de> for Walk<'_> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_any(self)
        }
    }

    impl<'de> serde::de::Visitor<'de> for Walk<'_> {
        type Value = ();
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("any JSON value")
        }
        fn visit_bool<E>(self, _: bool) -> Result<(), E> {
            Ok(())
        }
        fn visit_i64<E>(self, _: i64) -> Result<(), E> {
            Ok(())
        }
        fn visit_u64<E>(self, _: u64) -> Result<(), E> {
            Ok(())
        }
        fn visit_f64<E>(self, _: f64) -> Result<(), E> {
            Ok(())
        }
        fn visit_str<E>(self, _: &str) -> Result<(), E> {
            Ok(())
        }
        fn visit_unit<E>(self) -> Result<(), E> {
            Ok(())
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
            let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
            while let Some(key) = map.next_key::<String>()? {
                // One copy per key: the set owns one, the path the other
                // only while its value is walked.
                if !seen.insert(key.clone()) {
                    let mut at = self.path.borrow().clone();
                    at.push(PathSeg::Key(key));
                    *self.found.borrow_mut() = Some(at);
                    return Err(serde::de::Error::custom(FOUND));
                }
                self.path.borrow_mut().push(PathSeg::Key(key));
                map.next_value_seed(Walk {
                    path: self.path,
                    found: self.found,
                })?;
                self.path.borrow_mut().pop();
            }
            Ok(())
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
            let mut i = 0usize;
            loop {
                self.path.borrow_mut().push(PathSeg::Index(i));
                let more = seq.next_element_seed(Walk {
                    path: self.path,
                    found: self.found,
                })?;
                self.path.borrow_mut().pop();
                if more.is_none() {
                    return Ok(());
                }
                i += 1;
            }
        }
    }

    let path = RefCell::new(Vec::new());
    let found = RefCell::new(None);
    let mut de = serde_json::Deserializer::from_str(raw);
    // An `Err` is either the stop marker (`found` is set) or malformed JSON
    // (reported elsewhere); either way the walk is over.
    let _ = serde::de::DeserializeSeed::deserialize(
        Walk {
            path: &path,
            found: &found,
        },
        &mut de,
    );
    found.into_inner()
}

/// Parse and validate a request body, enforcing all limits.
///
/// The body is parsed once into its raw top-level members; each field is
/// then decoded from its own raw text. A duplicated key anywhere it would be
/// ambiguous (top level, question names, a question's fields, choice
/// options) is a 400 rather than a silent last-one-wins.
pub fn parse_request(body: &[u8]) -> Result<SystemOneRequest, RequestError> {
    let root: RawEntries = serde_json::from_slice(body).map_err(|e| RequestError {
        message: if e.is_data() {
            "request body must be a JSON object".into()
        } else {
            e.to_string()
        },
        param: None,
    })?;
    if let Some(key) = root.duplicate() {
        return Err(rerr(format!("duplicate key '{key}'"), key));
    }
    // A misspelled top-level field is refused, not ignored.
    if let Some((key, _)) = root
        .0
        .iter()
        .find(|(k, _)| !["state", "questions", "model"].contains(&k.as_str()))
    {
        return Err(rerr(format!("unknown field '{key}'"), key.clone()));
    }

    let state_raw = root
        .get("state")
        .ok_or_else(|| rerr("state is required", "state"))?;
    let state: Value = serde_json::from_str(state_raw.get())
        .map_err(|e| rerr(format!("invalid state: {e}"), "state"))?;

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
    if serialized_chars(&state) > MAX_SERIALIZED_CHARS {
        return Err(rerr(
            format!("state exceeds {MAX_SERIALIZED_CHARS} characters"),
            "state",
        ));
    }
    // The raw state text is what the model sees: a key duplicated anywhere
    // in it is ambiguous, so it is refused like one at the top level
    // (checked after the size limit, in one linear pass).
    if let Some(segs) = nested_duplicate(state_raw.get()) {
        let path = render_path("state", &segs);
        return Err(rerr(format!("duplicate key '{path}'"), path));
    }
    let state_text = state_raw.get().to_string();

    let raw_q = root
        .get("questions")
        .and_then(|raw| RawEntries::parse(raw.get()))
        .ok_or_else(|| rerr("questions is required and must be an object", "questions"))?;
    if raw_q.0.is_empty() || raw_q.0.len() > MAX_QUESTIONS {
        return Err(rerr(
            format!("questions must contain 1 to {MAX_QUESTIONS} entries"),
            "questions",
        ));
    }
    if let Some(name) = raw_q.duplicate() {
        return Err(rerr(
            format!("duplicate question name '{name}'"),
            format!("questions.{name}"),
        ));
    }
    // Compact `{"k":v,...}`: braces, commas, and each quoted key, colon and
    // value, all measured exactly like `state` -- decoded to a `Value` and
    // counted as serde_json writes it. The typed parse below needs the raw
    // text again (a `Value` map would lose the choice option order), so each
    // question is tokenized twice; both passes are bounded by the body limit.
    let mut q_chars = 2 + raw_q.0.len().saturating_sub(1);
    for (name, raw) in &raw_q.0 {
        let value: Value = serde_json::from_str(raw.get()).map_err(|e| {
            rerr(
                format!("invalid question '{name}': {e}"),
                format!("questions.{name}"),
            )
        })?;
        q_chars += serialized_chars(name.as_str()) + 1 + serialized_chars(&value);
    }
    if q_chars > MAX_SERIALIZED_CHARS {
        return Err(rerr(
            format!("questions exceed {MAX_SERIALIZED_CHARS} characters"),
            "questions",
        ));
    }

    let model = match root.get("model").map(|raw| serde_json::from_str(raw.get())) {
        None | Some(Ok(Value::Null)) => None,
        Some(Ok(Value::String(s))) => Some(s),
        Some(_) => return Err(rerr("model must be a string", "model")),
    };

    let mut questions = IndexMap::new();
    for (name, raw) in raw_q.0 {
        let qp = format!("questions.{name}");
        if RESERVED_QUESTION_NAMES.contains(&name.as_str()) {
            return Err(rerr(format!("question name '{name}' is reserved"), qp));
        }
        check_question_duplicates(raw.get(), &qp)?;
        let q: Question = serde_json::from_str(raw.get())
            .map_err(|e| rerr(format!("invalid question '{name}': {e}"), qp.clone()))?;
        validate_question(&q, &qp)?;
        questions.insert(name, q);
    }
    Ok(SystemOneRequest {
        state,
        state_text,
        questions,
        model,
    })
}

/// Characters in the compact JSON serialization of `value`, counted while it
/// is written rather than by building the string.
fn serialized_chars<T: serde::Serialize + ?Sized>(value: &T) -> usize {
    struct CharCount(usize);
    impl std::io::Write for CharCount {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            // serde_json writes valid UTF-8; count every non-continuation byte.
            self.0 += buf.iter().filter(|&&b| (b & 0xC0) != 0x80).count();
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = CharCount(0);
    // Writing a `Value` to an infallible writer cannot fail.
    let _ = serde_json::to_writer(&mut counter, value);
    counter.0
}

/// Refuse a question object with a repeated field, or a `criteria` object
/// with a repeated option name (which would otherwise collapse to one option).
fn check_question_duplicates(raw: &str, qp: &str) -> Result<(), RequestError> {
    // One pass over the whole question finds a duplicate at any depth; the
    // two documented cases keep their messages and params.
    let Some(segs) = nested_duplicate(raw) else {
        return Ok(());
    };
    match segs.as_slice() {
        [PathSeg::Key(field)] => Err(rerr(
            format!("duplicate field '{field}'"),
            format!("{qp}.{field}"),
        )),
        [PathSeg::Key(c), PathSeg::Key(option)] if c == "criteria" => Err(rerr(
            format!("duplicate criteria key '{option}'"),
            format!("{qp}.criteria"),
        )),
        _ => {
            let path = render_path(qp, &segs);
            Err(rerr(format!("duplicate key '{path}'"), path))
        }
    }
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

    /// A duplicate key inside a structured choice option is a 400 too.
    #[test]
    fn rejects_duplicate_keys_nested_in_a_question() {
        let body = r#"{"state":"s","questions":{"q":{"type":"choice","instructions":"pick","criteria":{"opt":{"what":"x","what":"y"},"other":"z"}}}}"#;
        let e = parse_request(body.as_bytes()).expect_err("nested duplicate");
        assert_eq!(e.param.as_deref(), Some("questions.q.criteria.opt.what"));
    }

    /// A duplicate key nested anywhere in `state` is a 400, like one at the
    /// top level (the model would otherwise see an object the size limit
    /// measured differently).
    #[test]
    fn rejects_duplicate_keys_nested_in_state() {
        let q = r#""questions":{"q":{"type":"noul","instructions":"ok?"}}"#;
        for (state, path) in [
            (r#"{"a":1,"a":2}"#, "state.a"),
            (r#"{"x":{"b":1,"b":2}}"#, "state.x.b"),
            (r#"{"items":[{"k":1},{"k":2,"k":3}]}"#, "state.items[1].k"),
        ] {
            let body = format!(r#"{{"state":{state},{q}}}"#);
            let e = parse_request(body.as_bytes()).expect_err(state);
            assert_eq!(e.param.as_deref(), Some(path), "{state}");
        }
        let ok = format!(r#"{{"state":{{"a":{{"b":1}},"c":[{{"b":2}}]}},{q}}}"#);
        parse_request(ok.as_bytes()).expect("distinct keys are fine");
    }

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
        assert_eq!(e.param.as_deref(), Some("questions.a"));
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
    fn serialized_chars_matches_compact_string() {
        let v = json!({"k": ["é", 1, null, {"x": "\u{1F600}"}]});
        assert_eq!(serialized_chars(&v), v.to_string().chars().count());
    }

    #[test]
    fn serialized_chars_counts_escapes_like_serde_json() {
        for text in [
            r#"{"a": [1, -2, 3.5, 1e3, 0.1, true, false, null], "b\"q": "tab\there\u0001\u00e9"}"#,
            r#""\ud83d\ude00 \\ / \b\f\n\r""#,
            r#"{"dup": 1, "dup": 22}"#,
        ] {
            let value: Value = serde_json::from_str(text).unwrap();
            assert_eq!(
                serialized_chars(&value),
                value.to_string().chars().count(),
                "{text}"
            );
        }
    }

    #[test]
    fn questions_limit_ignores_escapes_and_whitespace() {
        // About 100k chars of instructions, written as `\u00e9` escapes
        // (6 bytes each) with padding: far over the limit as raw text,
        // well under it once decoded.
        let n = 100_000;
        let escaped = "\\u00e9".repeat(n);
        let body = format!(
            r#"{{"state": "s", "questions": {{ "a" :  {{ "type": "noul", "instructions": "{escaped}" }} }} }}"#
        );
        assert!(body.len() > 6 * n);
        let r = parse_request(body.as_bytes()).expect("decoded size is under the limit");
        assert_eq!(r.questions.len(), 1);
    }

    #[test]
    fn rejects_oversized_questions() {
        let big = "a".repeat(MAX_SERIALIZED_CHARS);
        let e =
            err(json!({"state": "s", "questions": {"a": {"type": "noul", "instructions": big}}}));
        assert_eq!(e.param.as_deref(), Some("questions"));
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

    /// Unknown fields are refused at every level -- top level, question,
    /// noul criteria and a structured choice criterion -- never parsed into
    /// a request that silently drops them.
    #[test]
    fn unknown_fields_are_refused() {
        let cases = [
            (
                json!({"state": "s", "question": {}, "questions": {"a": {"type": "noul", "instructions": "x"}}}),
                "question",
            ),
            (
                json!({"state": "s", "questions": {"a": {"type": "noul", "instructions": "x", "criterion": {}}}}),
                "questions.a",
            ),
            (
                json!({"state": "s", "questions": {"a": {"type": "noul", "instructions": "x",
                    "criteria": {"true": "t", "maybe": "m"}}}}),
                "questions.a",
            ),
            (
                json!({"state": "s", "questions": {"a": {"type": "choice", "instructions": "x",
                    "criteria": {"refund": {"description": "money back"}, "other": null}}}}),
                "questions.a",
            ),
            (
                json!({"state": "s", "questions": {"a": {"type": "choice", "instructions": "x",
                    "criteria": {"refund": {"what": "w", "notFor": "n"}, "other": null}}}}),
                "questions.a",
            ),
        ];
        for (body, param) in cases {
            let e = parse_request(body.to_string().as_bytes())
                .err()
                .unwrap_or_else(|| panic!("must be refused: {body}"));
            assert_eq!(e.param.as_deref(), Some(param), "{body}: {}", e.message);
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
    fn rejects_duplicate_question_names() {
        let body = r#"{"state":"s","questions":{"a":{"type":"noul","instructions":"x"},
            "b":{"type":"noul","instructions":"y"},"a":{"type":"noul","instructions":"z"}}}"#;
        let e = parse_request(body.as_bytes()).expect_err("duplicate");
        assert_eq!(e.param.as_deref(), Some("questions.a"));
        assert!(e.message.contains("duplicate"), "{}", e.message);
    }

    #[test]
    fn rejects_duplicate_choice_options() {
        let body = r#"{"state":"s","questions":{"a":{"type":"choice","instructions":"x",
            "criteria":{"yes":null,"no":"n","yes":"again"}}}}"#;
        let e = parse_request(body.as_bytes()).expect_err("duplicate option");
        assert_eq!(e.param.as_deref(), Some("questions.a.criteria"));
        assert!(e.message.contains("yes"), "{}", e.message);
    }

    #[test]
    fn rejects_duplicate_fields() {
        let body =
            r#"{"state":"s","state":"t","questions":{"a":{"type":"noul","instructions":"x"}}}"#;
        let e = parse_request(body.as_bytes()).expect_err("duplicate state");
        assert_eq!(e.param.as_deref(), Some("state"));
        let body = r#"{"state":"s","questions":{"a":{"type":"noul","instructions":"x","instructions":"y"}}}"#;
        let e = parse_request(body.as_bytes()).expect_err("duplicate instructions");
        assert_eq!(e.param.as_deref(), Some("questions.a.instructions"));
    }

    #[test]
    fn rejects_non_object_body_and_questions() {
        let e = parse_request(b"[1,2]").expect_err("array body");
        assert!(e.message.contains("JSON object"), "{}", e.message);
        assert!(e.param.is_none());
        let e = err(json!({"state": "s", "questions": ["a"]}));
        assert_eq!(e.param.as_deref(), Some("questions"));
        let e = err(json!({"state": "s", "questions": {"a": q("noul")}, "model": 3}));
        assert_eq!(e.param.as_deref(), Some("model"));
    }

    #[test]
    fn state_text_keeps_caller_key_order() {
        let body =
            r#"{"state": {"z":1, "a":2}, "questions":{"q":{"type":"noul","instructions":"x"}}}"#;
        let r = parse_request(body.as_bytes()).unwrap();
        assert_eq!(r.state_text, r#"{"z":1, "a":2}"#);
        assert_eq!(r.state["a"], 2);
    }

    #[test]
    fn response_bytes_keep_caller_order() {
        let mut probs = IndexMap::new();
        for (k, p) in [("zulu", 0.5), ("alpha", 0.3), ("mike", 0.2)] {
            probs.insert(k.to_string(), p);
        }
        let mut answers = IndexMap::new();
        answers.insert(
            "zeta".to_string(),
            Answer::Choice {
                choice: "zulu".into(),
                probabilities: probs,
                confidence: 0.1,
            },
        );
        answers.insert("beta".to_string(), Answer::Noul { noul: 0.75 });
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
        let text = String::from_utf8(resp.to_json_bytes()).unwrap();
        let pos = |needle: &str| {
            text.find(needle)
                .unwrap_or_else(|| panic!("{needle} missing in {text}"))
        };
        // Top-level fields, then answers in question order.
        assert!(pos(r#""id""#) < pos(r#""object""#));
        let (top_zeta, top_beta) = (
            text.rfind(r#""zeta":{"#).unwrap(),
            text.rfind(r#""beta":{"#).unwrap(),
        );
        assert!(
            pos(r#""usage""#) < top_zeta && top_zeta < top_beta,
            "{text}"
        );
        let answers_at = pos(r#""answers""#);
        let zeta = answers_at + text[answers_at..].find(r#""zeta""#).unwrap();
        let beta = answers_at + text[answers_at..].find(r#""beta""#).unwrap();
        assert!(zeta < beta, "{text}");
        // Probabilities in option order, not sorted.
        let z = pos(r#""zulu":0.5"#);
        let a = pos(r#""alpha":0.3"#);
        let m = pos(r#""mike":0.2"#);
        assert!(z < a && a < m, "{text}");
        // Same content as the Value form.
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v, resp.to_json());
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
