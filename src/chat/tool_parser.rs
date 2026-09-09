//! Incremental parser for tool calls, `<think>` blocks and stop sequences in
//! streamed model output.
//!
//! Text is pushed in as it decodes; [`ParserEvent`]s come out. Any suffix
//! that could still grow into a marker is held back rather than emitted, so
//! a caller can forward `Text` deltas to a client immediately without ever
//! leaking half a `<tool_call>` tag.

use std::collections::HashMap;

use serde_json::Value;

/// How a model family spells its tool calls in generated text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolFormat {
    /// `<tool_call>…</tool_call>` with a GLM key/value body
    /// (`name<arg_key>k</arg_key><arg_value>v</arg_value>`), a Hermes / Qwen
    /// JSON body (`{"name": …, "arguments": {…}}`) or a Qwen3-Coder body
    /// (`<function=name><parameter=k>v</parameter></function>`). Decided per
    /// call from the payload's opening characters.
    Xml,
    /// Kimi K2: `<|tool_calls_section_begin|>` wrapping one or more
    /// `<|tool_call_begin|>functions.NAME:IDX<|tool_call_argument_begin|>{…}<|tool_call_end|>`.
    Kimi,
    /// DeepSeek V3: `<｜tool▁calls▁begin｜>` wrapping
    /// `<｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME\n```json\n{…}\n```<｜tool▁call▁end｜>`.
    DeepSeek,
    /// No known markup. When tools are declared the whole reply is buffered
    /// and checked for a bare `{"name": …, "arguments": …}` object at the end.
    Generic,
}

impl ToolFormat {
    /// Pick the format from the GGUF chat template source.
    pub fn detect(template: &str) -> Self {
        if template.contains("<|tool_calls_section_begin|>") {
            ToolFormat::Kimi
        } else if template.contains("<｜tool▁calls▁begin｜>") {
            ToolFormat::DeepSeek
        } else if template.contains("<tool_call>") {
            ToolFormat::Xml
        } else {
            ToolFormat::Generic
        }
    }

    fn markers(self) -> Markers {
        match self {
            ToolFormat::Xml => Markers {
                call_open: Some("<tool_call>"),
                call_close: Some("</tool_call>"),
                section_open: None,
                section_close: None,
            },
            ToolFormat::Kimi => Markers {
                call_open: Some("<|tool_call_begin|>"),
                call_close: Some("<|tool_call_end|>"),
                section_open: Some("<|tool_calls_section_begin|>"),
                section_close: Some("<|tool_calls_section_end|>"),
            },
            ToolFormat::DeepSeek => Markers {
                call_open: Some("<｜tool▁call▁begin｜>"),
                call_close: Some("<｜tool▁call▁end｜>"),
                section_open: Some("<｜tool▁calls▁begin｜>"),
                section_close: Some("<｜tool▁calls▁end｜>"),
            },
            ToolFormat::Generic => Markers {
                call_open: None,
                call_close: None,
                section_open: None,
                section_close: None,
            },
        }
    }
}

#[derive(Clone, Copy)]
struct Markers {
    call_open: Option<&'static str>,
    call_close: Option<&'static str>,
    section_open: Option<&'static str>,
    section_close: Option<&'static str>,
}

/// Delimiters that appear *inside* a call payload. They drive no state
/// transition, but [`ToolCallParser::parse_call`] splits on them, and most are
/// control tokens that decode to `""` -- so a caller must still be told, via
/// [`ToolCallParser::is_marker`], to re-inject their text.
fn payload_markers(format: ToolFormat) -> &'static [&'static str] {
    match format {
        ToolFormat::Xml => &["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"],
        ToolFormat::Kimi => &["<|tool_call_argument_begin|>"],
        ToolFormat::DeepSeek => &["<｜tool▁sep｜>"],
        ToolFormat::Generic => &[],
    }
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// One structured piece of model output.
#[derive(Debug, Clone, PartialEq)]
pub enum ParserEvent {
    /// Visible text.
    Text(String),
    ThinkingStart,
    Thinking(String),
    ThinkingEnd,
    /// A complete, parsed tool call. `input` is always a JSON object.
    ToolCall {
        name: String,
        input: Value,
    },
    /// A caller-supplied stop sequence matched; generation should end.
    Stop(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Text,
    Thinking,
    InCall,
    Stopped,
}

/// See the module docs.
pub struct ToolCallParser {
    markers: Markers,
    format: ToolFormat,
    /// `name -> input_schema`, used to type GLM's untyped `<arg_value>`s and
    /// to decide whether a Generic reply is a tool call at all.
    schemas: HashMap<String, Value>,
    stops: Vec<String>,
    /// Every string that can trigger a transition; drives the hold-back.
    triggers: Vec<String>,
    state: State,
    buf: String,
    in_section: bool,
    /// Byte offset in `buf` up to which the call-close search has already
    /// looked, so a long tool-call payload is scanned once, not per token.
    call_scanned: usize,
    /// Generic format with tools: the reply so far, while it is still
    /// undecided (or decided to be) a bare JSON tool call. Resolved in
    /// [`Self::finish`].
    generic_all: String,
    /// Generic format with tools: the first non-whitespace character was not
    /// the start of a JSON object or code fence, so the reply is prose and is
    /// streamed like any other text.
    generic_streaming: bool,
    /// See [`payload_markers`].
    payload_markers: &'static [&'static str],
    /// Byte offset in `buf` already searched for a trigger. Only ever nonzero
    /// while layout text is being held inside a Kimi/DeepSeek section, where
    /// the buffer grows without being drained; without it every token would
    /// rescan the whole held stretch.
    scan_from: usize,
}

impl ToolCallParser {
    /// `schemas` maps tool name to its JSON `input_schema`. `initial_thinking`
    /// is true when the prompt already ended with `<think>` (GLM, Qwen3 with
    /// thinking on), so the first output is reasoning, not text.
    pub fn new(
        format: ToolFormat,
        schemas: HashMap<String, Value>,
        stops: Vec<String>,
        initial_thinking: bool,
    ) -> Self {
        let markers = format.markers();
        let mut triggers: Vec<String> = [
            markers.call_open,
            markers.call_close,
            markers.section_open,
            markers.section_close,
            Some(THINK_OPEN),
            Some(THINK_CLOSE),
        ]
        .into_iter()
        .flatten()
        .map(String::from)
        .collect();
        triggers.extend(stops.iter().filter(|s| !s.is_empty()).cloned());
        Self {
            markers,
            format,
            payload_markers: payload_markers(format),
            schemas,
            stops,
            triggers,
            state: if initial_thinking {
                State::Thinking
            } else {
                State::Text
            },
            buf: String::new(),
            in_section: false,
            call_scanned: 0,
            scan_from: 0,
            generic_all: String::new(),
            generic_streaming: false,
        }
    }

    /// True if `s` is a marker this parser needs to see: a state-machine
    /// trigger or a delimiter inside a call payload. Callers use it to
    /// re-inject control tokens, which decode to `""`.
    pub fn is_marker(&self, s: &str) -> bool {
        self.triggers.iter().any(|t| t == s) || self.payload_markers.contains(&s)
    }

    /// True while the model is still inside its reasoning block.
    pub fn in_thinking(&self) -> bool {
        self.state == State::Thinking
    }

    /// Feed decoded text; returns the events it completes.
    pub fn push(&mut self, text: &str) -> Vec<ParserEvent> {
        let mut out = Vec::new();
        if self.state == State::Stopped || text.is_empty() {
            return out;
        }
        if self.format == ToolFormat::Generic && !self.schemas.is_empty() && !self.generic_streaming
        {
            // A bare JSON call can only be recognised once it is complete, but
            // whether the reply *is* one is decided by its first character.
            self.generic_all.push_str(text);
            match self.generic_all.trim_start().chars().next() {
                // Only whitespace, or a JSON object / fence: keep buffering,
                // but a stop sequence still ends the turn -- the state machine
                // below never sees this text, so check it here.
                None | Some('{') | Some('`') => {
                    if let Some((idx, stop)) = self.earliest_stop(&self.generic_all) {
                        self.generic_all.truncate(idx);
                        out.push(ParserEvent::Stop(stop));
                        self.state = State::Stopped;
                    }
                    return out;
                }
                Some(_) => {
                    self.generic_streaming = true;
                    self.buf.push_str(&std::mem::take(&mut self.generic_all));
                }
            }
        } else {
            self.buf.push_str(text);
        }
        loop {
            match self.state {
                State::Stopped => break,
                State::InCall => {
                    let Some(close) = self.markers.call_close else {
                        break;
                    };
                    // Resume just before the unscanned tail so a close marker
                    // straddling two pushes is still found.
                    let mut from = self.call_scanned.saturating_sub(close.len() - 1);
                    while !self.buf.is_char_boundary(from) {
                        from -= 1;
                    }
                    let Some(rel) = self.buf[from..].find(close) else {
                        self.call_scanned = self.buf.len();
                        break;
                    };
                    let idx = from + rel;
                    let payload: String = self.buf.drain(..idx).collect();
                    self.buf.drain(..close.len());
                    self.scan_from = 0;
                    match self.parse_call(&payload) {
                        Some((name, input)) => out.push(ParserEvent::ToolCall { name, input }),
                        None => {
                            // Unparseable: give the client the raw markup so
                            // the failure is visible instead of swallowed.
                            let open = self.markers.call_open.unwrap_or("");
                            out.push(ParserEvent::Text(format!("{open}{payload}{close}")));
                        }
                    }
                    self.state = State::Text;
                    self.call_scanned = 0;
                }
                State::Text | State::Thinking => {
                    let Some((idx, trigger)) = self.earliest_trigger() else {
                        // Inside a Kimi/DeepSeek section, text between calls is
                        // layout: hold it (dropped at the next marker, or
                        // surfaced by `finish` if the section never closes).
                        if self.in_section && self.state == State::Text {
                            // Resume the next scan just before the tail so a
                            // marker split across pushes is still found.
                            let longest = self.triggers.iter().map(String::len).max().unwrap_or(1);
                            let mut from = self.buf.len().saturating_sub(longest.saturating_sub(1));
                            while from > 0 && !self.buf.is_char_boundary(from) {
                                from -= 1;
                            }
                            self.scan_from = from;
                            break;
                        }
                        // No full trigger: emit everything except a suffix that
                        // might still be the start of one.
                        let hold = self.holdback_len();
                        let emit_end = self.buf.len() - hold;
                        if emit_end > 0 {
                            // Drain: one allocation for the emitted text, and
                            // the held-back tail moves in place.
                            let text: String = self.buf.drain(..emit_end).collect();
                            self.scan_from = 0;
                            self.emit_text(text, &mut out);
                        }
                        break;
                    };
                    let before: String = self.buf.drain(..idx).collect();
                    self.buf.drain(..trigger.len());
                    self.scan_from = 0;
                    self.emit_text(before, &mut out);
                    self.apply_trigger(&trigger, &mut out);
                }
            }
        }
        out
    }

    /// Flush at end of generation. Incomplete markup comes back as text.
    pub fn finish(mut self) -> Vec<ParserEvent> {
        let mut out = Vec::new();
        // An unterminated Kimi/DeepSeek section must not swallow the tail.
        self.in_section = false;
        self.scan_from = 0;
        if self.format == ToolFormat::Generic && !self.schemas.is_empty() && !self.generic_streaming
        {
            let all = std::mem::take(&mut self.generic_all);
            match generic_tool_call(&all, &self.schemas) {
                Some((name, input)) => out.push(ParserEvent::ToolCall { name, input }),
                None => {
                    let t = all.trim().to_string();
                    if !t.is_empty() {
                        out.push(ParserEvent::Text(t));
                    }
                }
            }
            return out;
        }
        let buf = std::mem::take(&mut self.buf);
        match self.state {
            State::Stopped => {}
            State::Text => self.emit_text(buf, &mut out),
            State::Thinking => {
                if !buf.is_empty() {
                    out.push(ParserEvent::Thinking(buf));
                }
                out.push(ParserEvent::ThinkingEnd);
            }
            State::InCall => {
                // Small models sometimes end the turn right after the call
                // body without the closing tag. If the payload parses as a
                // complete call, honour it; otherwise surface the raw markup
                // so the failure is visible.
                match self.parse_call(&buf) {
                    Some((name, input)) => out.push(ParserEvent::ToolCall { name, input }),
                    None => {
                        let open = self.markers.call_open.unwrap_or("");
                        out.push(ParserEvent::Text(format!("{open}{buf}")));
                    }
                }
            }
        }
        out
    }

    fn emit_text(&self, text: String, out: &mut Vec<ParserEvent>) {
        if text.is_empty() {
            return;
        }
        match self.state {
            State::Thinking => out.push(ParserEvent::Thinking(text)),
            // Whitespace between calls inside a Kimi/DeepSeek section is
            // layout, not content.
            State::Text if !self.in_section => out.push(ParserEvent::Text(text)),
            _ => {}
        }
    }

    fn apply_trigger(&mut self, trigger: &str, out: &mut Vec<ParserEvent>) {
        if self.stops.iter().any(|s| s == trigger) {
            out.push(ParserEvent::Stop(trigger.to_string()));
            self.state = State::Stopped;
            self.buf.clear();
            self.scan_from = 0;
            return;
        }
        if trigger == THINK_OPEN {
            if self.state != State::Thinking {
                out.push(ParserEvent::ThinkingStart);
                self.state = State::Thinking;
            }
            return;
        }
        if trigger == THINK_CLOSE {
            if self.state == State::Thinking {
                out.push(ParserEvent::ThinkingEnd);
                self.state = State::Text;
            }
            return;
        }
        if Some(trigger) == self.markers.call_open {
            self.state = State::InCall;
            self.call_scanned = 0;
        } else if Some(trigger) == self.markers.section_open {
            self.in_section = true;
        } else if Some(trigger) == self.markers.section_close {
            self.in_section = false;
        }
        // A stray call_close outside a call is dropped.
    }

    /// Which triggers are meaningful in the current state.
    fn active_triggers(&self) -> impl Iterator<Item = &str> {
        let thinking = self.state == State::Thinking;
        self.triggers.iter().map(String::as_str).filter(move |t| {
            if thinking {
                // Inside reasoning only the closer and stop sequences matter;
                // models happily write "<tool_call>" in prose while thinking.
                *t == THINK_CLOSE || self.stops.iter().any(|s| s == t)
            } else {
                // `</think>` stays active outside reasoning too: a model whose
                // prompt pre-filled an empty think block sometimes re-emits
                // the closer, and it must be dropped rather than shown.
                true
            }
        })
    }

    /// Earliest caller-supplied stop sequence in `text`, if any.
    fn earliest_stop(&self, text: &str) -> Option<(usize, String)> {
        self.stops
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| text.find(s.as_str()).map(|i| (i, s.clone())))
            .min_by_key(|(i, _)| *i)
    }

    fn earliest_trigger(&self) -> Option<(usize, String)> {
        let from = self.scan_from.min(self.buf.len());
        let tail = &self.buf[from..];
        self.active_triggers()
            .filter_map(|t| tail.find(t).map(|i| (from + i, t.to_string())))
            .min_by_key(|(i, t)| (*i, std::cmp::Reverse(t.len())))
    }

    /// Length of the longest buffer suffix that is a proper prefix of some
    /// active trigger. Always lands on a char boundary.
    fn holdback_len(&self) -> usize {
        let buf = &self.buf;
        let mut best = 0;
        for t in self.active_triggers() {
            for (start, _) in buf.char_indices() {
                let suffix = &buf[start..];
                if suffix.len() < t.len() && t.starts_with(suffix) {
                    best = best.max(suffix.len());
                    break;
                }
            }
        }
        best
    }

    fn parse_call(&self, payload: &str) -> Option<(String, Value)> {
        match self.format {
            ToolFormat::Xml => {
                let p = payload.trim();
                if p.starts_with('{') {
                    json_call(p)
                } else if p.starts_with("<function=") {
                    qwen_coder_call(p, &self.schemas)
                } else {
                    glm_call(p, &self.schemas)
                }
            }
            ToolFormat::Kimi => {
                let (head, args) = payload.split_once("<|tool_call_argument_begin|>")?;
                let head = head.trim();
                let name = head.strip_prefix("functions.").unwrap_or(head);
                let name = name.rsplit_once(':').map(|(n, _)| n).unwrap_or(name);
                let input = serde_json::from_str::<Value>(args.trim()).ok()?;
                input.is_object().then(|| (name.to_string(), input))
            }
            ToolFormat::DeepSeek => {
                let (_, after_sep) = payload.split_once("<｜tool▁sep｜>")?;
                let (name, body) = after_sep.split_once('\n')?;
                let body = body.trim();
                let body = body
                    .strip_prefix("```json")
                    .or_else(|| body.strip_prefix("```"))
                    .unwrap_or(body);
                let body = body.trim_end().strip_suffix("```").unwrap_or(body).trim();
                let input = serde_json::from_str::<Value>(body).ok()?;
                input.is_object().then(|| (name.trim().to_string(), input))
            }
            ToolFormat::Generic => None,
        }
    }
}

/// `{"name": …, "arguments": {…}}` (Hermes/Qwen) — also accepts `input` or
/// `parameters` as the argument key and a JSON-encoded string as the value.
fn json_call(p: &str) -> Option<(String, Value)> {
    let v: Value = serde_json::from_str(p).ok()?;
    let name = v.get("name")?.as_str()?.to_string();
    let args = ["arguments", "input", "parameters"]
        .iter()
        .find_map(|k| v.get(k))
        .cloned()
        .unwrap_or_else(|| Value::Object(Default::default()));
    let args = match args {
        Value::String(s) => serde_json::from_str(&s).ok()?,
        other => other,
    };
    args.is_object().then_some((name, args))
}

/// `name<arg_key>k</arg_key><arg_value>v</arg_value>…` (GLM-4.5+).
fn glm_call(p: &str, schemas: &HashMap<String, Value>) -> Option<(String, Value)> {
    let (name, mut rest) = match p.find("<arg_key>") {
        Some(i) => (p[..i].trim(), &p[i..]),
        None => (p.trim(), ""),
    };
    if name.is_empty() {
        return None;
    }
    let props = schemas
        .get(name)
        .and_then(|s| s.get("properties"))
        .and_then(Value::as_object);
    let mut input = serde_json::Map::new();
    while let Some(ks) = rest.find("<arg_key>") {
        let after_k = &rest[ks + "<arg_key>".len()..];
        let ke = after_k.find("</arg_key>")?;
        let key = after_k[..ke].trim();
        let after_ke = &after_k[ke + "</arg_key>".len()..];
        let vs = after_ke.find("<arg_value>")?;
        let after_vs = &after_ke[vs + "<arg_value>".len()..];
        let ve = after_vs.find("</arg_value>")?;
        let raw = &after_vs[..ve];
        let declared = props
            .and_then(|m| m.get(key))
            .and_then(|s| s.get("type"))
            .and_then(Value::as_str);
        input.insert(key.to_string(), coerce_glm_value(raw, declared));
        rest = &after_vs[ve + "</arg_value>".len()..];
    }
    Some((name.to_string(), Value::Object(input)))
}

/// `<function=NAME>\n<parameter=k>\nv\n</parameter>…</function>` (Qwen3-Coder).
/// Values are bare text like GLM's, so the same schema-driven typing applies.
fn qwen_coder_call(p: &str, schemas: &HashMap<String, Value>) -> Option<(String, Value)> {
    let after = p.strip_prefix("<function=")?;
    let name_end = after.find('>')?;
    let name = after[..name_end].trim();
    if name.is_empty() {
        return None;
    }
    let mut rest = &after[name_end + 1..];
    let props = schemas
        .get(name)
        .and_then(|s| s.get("properties"))
        .and_then(Value::as_object);
    let mut input = serde_json::Map::new();
    while let Some(ps) = rest.find("<parameter=") {
        let after_p = &rest[ps + "<parameter=".len()..];
        let ke = after_p.find('>')?;
        let key = after_p[..ke].trim();
        let after_k = &after_p[ke + 1..];
        let ve = after_k.find("</parameter>")?;
        // The template puts the value on its own line; strip exactly that.
        // The template puts the value on its own line. Strip each newline
        // independently: chaining `unwrap_or(original)` would undo the first
        // strip whenever the second one did not match.
        let mut raw = &after_k[..ve];
        raw = raw.strip_prefix('\n').unwrap_or(raw);
        raw = raw.strip_suffix('\n').unwrap_or(raw);
        let declared = props
            .and_then(|m| m.get(key))
            .and_then(|s| s.get("type"))
            .and_then(Value::as_str);
        input.insert(key.to_string(), coerce_glm_value(raw, declared));
        rest = &after_k[ve + "</parameter>".len()..];
    }
    Some((name.to_string(), Value::Object(input)))
}

/// GLM and Qwen3-Coder write string arguments bare and everything else as
/// JSON. Trust the schema when it names a type; otherwise accept JSON if it
/// parses.
fn coerce_glm_value(raw: &str, declared: Option<&str>) -> Value {
    let trimmed = raw.trim();
    match declared {
        Some("string") => Value::String(raw.to_string()),
        Some(_) => serde_json::from_str(trimmed).unwrap_or_else(|_| Value::String(raw.to_string())),
        None => match serde_json::from_str::<Value>(trimmed) {
            // A bare word that happens to be valid JSON (`true`, `12`) with no
            // schema to say otherwise: keep the parsed form, that is what the
            // model meant.
            Ok(v) if !v.is_string() => v,
            _ => Value::String(raw.to_string()),
        },
    }
}

/// Last-resort detection for models with no tool-call markup: the reply is a
/// JSON object (possibly fenced) naming a declared tool.
fn generic_tool_call(text: &str, schemas: &HashMap<String, Value>) -> Option<(String, Value)> {
    let t = text.trim();
    let candidate = if let Some(start) = t.find("```json") {
        let after = &t[start + 7..];
        after[..after.find("```")?].trim()
    } else {
        let s = t.find('{')?;
        let e = t.rfind('}')?;
        // A reply whose last `}` precedes its first `{` is prose, not a call.
        // Slicing it would panic on the reversed range.
        if e < s {
            return None;
        }
        &t[s..=e]
    };
    let (name, input) = json_call(candidate).or_else(|| {
        // The legacy system-prompt instruction asks for `{"tool_calls": [...]}`.
        let v: Value = serde_json::from_str(candidate).ok()?;
        let first = v.get("tool_calls")?.as_array()?.first()?;
        json_call(&first.to_string())
    })?;
    schemas.contains_key(&name).then_some((name, input))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn schemas() -> HashMap<String, Value> {
        HashMap::from([(
            "Bash".to_string(),
            json!({"type": "object", "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "integer"},
                "opts": {"type": "object"}
            }}),
        )])
    }

    fn run(format: ToolFormat, text: &str, chunk: usize, thinking: bool) -> Vec<ParserEvent> {
        let mut p = ToolCallParser::new(format, schemas(), vec!["<STOP>".into()], thinking);
        let mut out = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        for piece in chars.chunks(chunk.max(1)) {
            out.extend(p.push(&piece.iter().collect::<String>()));
        }
        out.extend(p.finish());
        out
    }

    /// Concatenate adjacent Text / Thinking deltas so chunking does not
    /// change the comparison.
    fn squash(events: Vec<ParserEvent>) -> Vec<ParserEvent> {
        let mut out: Vec<ParserEvent> = Vec::new();
        for e in events {
            match (out.last_mut(), &e) {
                (Some(ParserEvent::Text(a)), ParserEvent::Text(b)) => a.push_str(b),
                (Some(ParserEvent::Thinking(a)), ParserEvent::Thinking(b)) => a.push_str(b),
                _ => out.push(e),
            }
        }
        out
    }

    const GLM_TURN: &str = "Let me check.\n<tool_call>Bash<arg_key>command</arg_key><arg_value>ls -la</arg_value><arg_key>timeout</arg_key><arg_value>5</arg_value></tool_call>";

    #[test]
    fn detect_from_template_markers() {
        assert_eq!(
            ToolFormat::detect("… <tool_call>{{ x }}</tool_call>"),
            ToolFormat::Xml
        );
        assert_eq!(
            ToolFormat::detect("<|tool_calls_section_begin|>"),
            ToolFormat::Kimi
        );
        assert_eq!(
            ToolFormat::detect("<｜tool▁calls▁begin｜>"),
            ToolFormat::DeepSeek
        );
        assert_eq!(ToolFormat::detect("<|im_start|>user"), ToolFormat::Generic);
    }

    #[test]
    fn glm_call_is_parsed_and_typed_for_every_chunking() {
        let expected = vec![
            ParserEvent::Text("Let me check.\n".into()),
            ParserEvent::ToolCall {
                name: "Bash".into(),
                input: json!({"command": "ls -la", "timeout": 5}),
            },
        ];
        for chunk in 1..=GLM_TURN.len() {
            assert_eq!(
                squash(run(ToolFormat::Xml, GLM_TURN, chunk, false)),
                expected,
                "chunk={chunk}"
            );
        }
    }

    #[test]
    fn glm_string_typed_json_looking_value_stays_string() {
        let ev = run(
            ToolFormat::Xml,
            "<tool_call>Bash<arg_key>command</arg_key><arg_value>{\"not\": 1}</arg_value><arg_key>opts</arg_key><arg_value>{\"a\": 1}</arg_value></tool_call>",
            7,
            false,
        );
        assert_eq!(
            ev,
            vec![ParserEvent::ToolCall {
                name: "Bash".into(),
                input: json!({"command": "{\"not\": 1}", "opts": {"a": 1}}),
            }]
        );
    }

    #[test]
    fn qwen_coder_function_call_is_parsed_and_typed() {
        let text = "<tool_call>\n<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>";
        for chunk in [1, 4, 9, text.len()] {
            assert_eq!(
                squash(run(ToolFormat::Xml, text, chunk, false)),
                vec![ParserEvent::ToolCall {
                    name: "Bash".into(),
                    input: json!({"command": "ls -la", "timeout": 30}),
                }],
                "chunk={chunk}"
            );
        }
    }

    #[test]
    fn hermes_json_call_and_parallel_calls() {
        let text = "<tool_call>\n{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>\n<tool_call>{\"name\":\"Bash\",\"arguments\":\"{\\\"command\\\":\\\"pwd\\\"}\"}</tool_call>";
        let ev = squash(run(ToolFormat::Xml, text, 3, false));
        assert_eq!(
            ev,
            vec![
                ParserEvent::ToolCall {
                    name: "Bash".into(),
                    input: json!({"command": "ls"})
                },
                ParserEvent::Text("\n".into()),
                ParserEvent::ToolCall {
                    name: "Bash".into(),
                    input: json!({"command": "pwd"})
                },
            ]
        );
    }

    #[test]
    fn kimi_section_with_two_calls_drops_layout_text() {
        let text = "Sure.<|tool_calls_section_begin|><|tool_call_begin|>functions.Bash:0<|tool_call_argument_begin|>{\"command\": \"ls\"}<|tool_call_end|>\n<|tool_call_begin|>functions.Bash:1<|tool_call_argument_begin|>{\"command\": \"pwd\"}<|tool_call_end|><|tool_calls_section_end|>";
        let ev = squash(run(ToolFormat::Kimi, text, 5, false));
        assert_eq!(
            ev,
            vec![
                ParserEvent::Text("Sure.".into()),
                ParserEvent::ToolCall {
                    name: "Bash".into(),
                    input: json!({"command": "ls"})
                },
                ParserEvent::ToolCall {
                    name: "Bash".into(),
                    input: json!({"command": "pwd"})
                },
            ]
        );
    }

    #[test]
    fn unterminated_section_does_not_swallow_trailing_text() {
        let text = "<|tool_calls_section_begin|><|tool_call_begin|>functions.Bash:0<|tool_call_argument_begin|>{\"command\": \"ls\"}<|tool_call_end|>trailing prose";
        let ev = squash(run(ToolFormat::Kimi, text, 5, false));
        assert_eq!(
            ev,
            vec![
                ParserEvent::ToolCall {
                    name: "Bash".into(),
                    input: json!({"command": "ls"})
                },
                ParserEvent::Text("trailing prose".into()),
            ]
        );
    }

    #[test]
    fn long_call_payload_is_found_across_chunk_boundaries() {
        let big = "x".repeat(20_000);
        let text = format!(
            "<tool_call>Bash<arg_key>command</arg_key><arg_value>{big}</arg_value></tool_call>"
        );
        for chunk in [1, 7, 4096] {
            let ev = run(ToolFormat::Xml, &text, chunk, false);
            assert_eq!(ev.len(), 1, "chunk={chunk}");
            assert!(
                matches!(&ev[0], ParserEvent::ToolCall { input, .. } if input["command"].as_str() == Some(big.as_str()))
            );
        }
    }

    #[test]
    fn deepseek_fenced_json_call() {
        let text = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>Bash\n```json\n{\"command\": \"ls\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
        let ev = squash(run(ToolFormat::DeepSeek, text, 4, false));
        assert_eq!(
            ev,
            vec![ParserEvent::ToolCall {
                name: "Bash".into(),
                input: json!({"command": "ls"})
            }]
        );
    }

    #[test]
    fn thinking_block_then_text_then_call() {
        // Prompt ended with <think>, so the stream starts inside reasoning.
        let text = "I should list files.</think>\nListing.<tool_call>Bash<arg_key>command</arg_key><arg_value>ls</arg_value></tool_call>";
        let ev = squash(run(ToolFormat::Xml, text, 6, true));
        assert_eq!(
            ev,
            vec![
                ParserEvent::Thinking("I should list files.".into()),
                ParserEvent::ThinkingEnd,
                ParserEvent::Text("\nListing.".into()),
                ParserEvent::ToolCall {
                    name: "Bash".into(),
                    input: json!({"command": "ls"})
                },
            ]
        );
    }

    #[test]
    fn tool_call_marker_inside_thinking_is_prose() {
        let ev = squash(run(
            ToolFormat::Xml,
            "maybe <tool_call> here</think>ok",
            4,
            true,
        ));
        assert_eq!(
            ev,
            vec![
                ParserEvent::Thinking("maybe <tool_call> here".into()),
                ParserEvent::ThinkingEnd,
                ParserEvent::Text("ok".into()),
            ]
        );
    }

    #[test]
    fn stray_think_close_in_text_is_dropped() {
        let ev = squash(run(ToolFormat::Xml, "</think>\n\nhello", 3, false));
        assert_eq!(ev, vec![ParserEvent::Text("\n\nhello".into())]);
    }

    #[test]
    fn explicit_think_open_mid_stream() {
        let ev = squash(run(ToolFormat::Xml, "<think>hmm</think>yes", 2, false));
        assert_eq!(
            ev,
            vec![
                ParserEvent::ThinkingStart,
                ParserEvent::Thinking("hmm".into()),
                ParserEvent::ThinkingEnd,
                ParserEvent::Text("yes".into()),
            ]
        );
    }

    #[test]
    fn stop_sequence_ends_output_and_drops_tail() {
        let ev = squash(run(ToolFormat::Xml, "one two<STOP>three", 3, false));
        assert_eq!(
            ev,
            vec![
                ParserEvent::Text("one two".into()),
                ParserEvent::Stop("<STOP>".into())
            ]
        );
    }

    #[test]
    fn partial_marker_is_held_back_until_disambiguated() {
        let mut p = ToolCallParser::new(ToolFormat::Xml, schemas(), vec![], false);
        assert_eq!(
            p.push("hello <tool"),
            vec![ParserEvent::Text("hello ".into())]
        );
        // "<tool" could still become "<tool_call>", so nothing more yet…
        assert_eq!(p.push("_ca"), vec![]);
        // …until it turns out to be prose.
        assert_eq!(p.push("t"), vec![ParserEvent::Text("<tool_cat".into())]);
    }

    #[test]
    fn unterminated_but_complete_call_at_end_is_honoured() {
        // Qwen3-4B under Claude Code: `<|im_end|>` right after the JSON body.
        let text = "<tool_call>\n{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls\", \"run_in_background\": false}}";
        let ev = squash(run(ToolFormat::Xml, text, 5, false));
        assert_eq!(
            ev,
            vec![ParserEvent::ToolCall {
                name: "Bash".into(),
                input: json!({"command": "ls", "run_in_background": false}),
            }]
        );
        // GLM shape too.
        let ev = squash(run(
            ToolFormat::Xml,
            "<tool_call>Bash<arg_key>command</arg_key><arg_value>ls</arg_value>",
            4,
            false,
        ));
        assert_eq!(
            ev,
            vec![ParserEvent::ToolCall {
                name: "Bash".into(),
                input: json!({"command": "ls"})
            }]
        );
    }

    #[test]
    fn incomplete_call_at_end_is_returned_as_text() {
        let ev = squash(run(ToolFormat::Xml, "x<tool_call>Bash<arg_key>c", 3, false));
        assert_eq!(
            ev,
            vec![ParserEvent::Text("x<tool_call>Bash<arg_key>c".into())]
        );
    }

    #[test]
    fn malformed_call_is_surfaced_as_text() {
        let ev = squash(run(
            ToolFormat::Xml,
            "<tool_call>{not json</tool_call>",
            4,
            false,
        ));
        assert_eq!(
            ev,
            vec![ParserEvent::Text("<tool_call>{not json</tool_call>".into())]
        );
    }

    #[test]
    fn generic_buffers_and_resolves_bare_json_call() {
        let ev = run(
            ToolFormat::Generic,
            "```json\n{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls\"}}\n```",
            5,
            false,
        );
        assert_eq!(
            ev,
            vec![ParserEvent::ToolCall {
                name: "Bash".into(),
                input: json!({"command": "ls"})
            }]
        );
        let ev = squash(run(ToolFormat::Generic, "Just prose.", 5, false));
        assert_eq!(ev, vec![ParserEvent::Text("Just prose.".into())]);
        // The legacy `{"tool_calls": [...]}` envelope is accepted as well.
        let ev = run(
            ToolFormat::Generic,
            "{\"tool_calls\": [{\"name\": \"Bash\", \"arguments\": {\"command\": \"pwd\"}}]}",
            9,
            false,
        );
        assert_eq!(
            ev,
            vec![ParserEvent::ToolCall {
                name: "Bash".into(),
                input: json!({"command": "pwd"})
            }]
        );
    }

    #[test]
    fn generic_with_tools_streams_prose_once_decided() {
        let mut p = ToolCallParser::new(ToolFormat::Generic, schemas(), vec![], false);
        assert_eq!(p.push("  \n"), vec![], "leading whitespace is held");
        assert_eq!(
            p.push("Sure, "),
            vec![ParserEvent::Text("  \nSure, ".into())]
        );
        assert_eq!(p.push("here"), vec![ParserEvent::Text("here".into())]);
        assert_eq!(p.finish(), vec![]);
        // A JSON-looking reply stays buffered until the end.
        let mut p = ToolCallParser::new(ToolFormat::Generic, schemas(), vec![], false);
        assert_eq!(p.push("{\"name\": \"Bash\", "), vec![]);
        assert_eq!(p.push("\"arguments\": {\"command\": \"ls\"}}"), vec![]);
        assert_eq!(
            p.finish(),
            vec![ParserEvent::ToolCall {
                name: "Bash".into(),
                input: json!({"command": "ls"})
            }]
        );
    }

    #[test]
    fn generic_without_tools_streams_text() {
        let mut p = ToolCallParser::new(ToolFormat::Generic, HashMap::new(), vec![], false);
        assert_eq!(p.push("hi "), vec![ParserEvent::Text("hi ".into())]);
        assert_eq!(p.push("there"), vec![ParserEvent::Text("there".into())]);
    }

    #[test]
    fn is_marker_covers_triggers_and_payload_delimiters() {
        let p = ToolCallParser::new(ToolFormat::Kimi, HashMap::new(), vec![], false);
        assert!(p.is_marker("<|tool_calls_section_begin|>"));
        assert!(p.is_marker("<think>"));
        // Payload delimiter: not a state transition, but `parse_call` splits
        // on it, and it decodes to "" as a control token.
        assert!(p.is_marker("<|tool_call_argument_begin|>"));
        assert!(!p.is_marker("<|im_end|>"));

        let p = ToolCallParser::new(ToolFormat::DeepSeek, HashMap::new(), vec![], false);
        assert!(p.is_marker("<｜tool▁sep｜>"));

        let p = ToolCallParser::new(ToolFormat::Xml, HashMap::new(), vec![], false);
        for m in ["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"] {
            assert!(p.is_marker(m), "{m}");
        }
    }

    #[test]
    fn generic_prose_with_reversed_braces_does_not_panic() {
        // `rfind('}')` lands before `find('{')`; slicing that range panics.
        let ev = squash(run(
            ToolFormat::Generic,
            "`}` closes what `{` opens.",
            4,
            false,
        ));
        assert_eq!(
            ev,
            vec![ParserEvent::Text("`}` closes what `{` opens.".into())]
        );
    }

    #[test]
    fn generic_buffering_still_honours_stop_sequences() {
        // The buffered branch returns before the trigger loop, so the stop
        // check has to live there too.
        let mut p =
            ToolCallParser::new(ToolFormat::Generic, schemas(), vec!["<STOP>".into()], false);
        assert_eq!(p.push("{\"partial\": 1}"), vec![]);
        assert_eq!(
            p.push("<STOP>trailing"),
            vec![ParserEvent::Stop("<STOP>".into())]
        );
        assert_eq!(p.push("more"), vec![], "stopped parser ignores later text");
    }

    #[test]
    fn qwen_coder_value_with_only_a_leading_newline_is_stripped() {
        let text = "<tool_call><function=Bash><parameter=command>\nls -la</parameter></function></tool_call>";
        assert_eq!(
            squash(run(ToolFormat::Xml, text, 6, false)),
            vec![ParserEvent::ToolCall {
                name: "Bash".into(),
                input: json!({"command": "ls -la"})
            }]
        );
        // ...and one with only a trailing newline, the mirror case.
        let text = "<tool_call><function=Bash><parameter=command>ls -la\n</parameter></function></tool_call>";
        assert_eq!(
            squash(run(ToolFormat::Xml, text, 6, false)),
            vec![ParserEvent::ToolCall {
                name: "Bash".into(),
                input: json!({"command": "ls -la"})
            }]
        );
    }

    #[test]
    fn long_layout_run_inside_a_section_still_finds_the_next_call() {
        // The scan offset must not skip a marker that lands after it.
        let filler = "z".repeat(5_000);
        let text = format!(
            "<|tool_calls_section_begin|>{filler}<|tool_call_begin|>functions.Bash:0<|tool_call_argument_begin|>{{\"command\": \"ls\"}}<|tool_call_end|><|tool_calls_section_end|>done"
        );
        assert_eq!(
            squash(run(ToolFormat::Kimi, &text, 17, false)),
            vec![
                ParserEvent::ToolCall {
                    name: "Bash".into(),
                    input: json!({"command": "ls"})
                },
                ParserEvent::Text("done".into()),
            ]
        );
    }
}
