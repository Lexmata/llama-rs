//! Prompt rendering through the model's own Jinja chat template.

use minijinja::value::Kwargs;
use minijinja::{Environment, ErrorKind, Value, context};

use crate::gguf::GgufFile;

/// Template compile or render failure.
#[derive(Debug, thiserror::Error)]
#[error("chat template error: {0}")]
pub struct RenderError(String);

impl From<minijinja::Error> for RenderError {
    fn from(e: minijinja::Error) -> Self {
        // Walk the source chain: minijinja's top-level message is often just
        // "could not render template" with the real cause underneath.
        let mut msg = e.to_string();
        let mut src = std::error::Error::source(&e);
        while let Some(s) = src {
            msg.push_str(": ");
            msg.push_str(&s.to_string());
            src = s.source();
        }
        RenderError(msg)
    }
}

/// Per-request knobs that chat templates read as top-level variables.
#[derive(Debug, Clone, Default)]
pub struct RenderOptions {
    /// Append the assistant-turn opener so the model starts generating.
    pub add_generation_prompt: bool,
    /// `enable_thinking` for templates that gate `<think>` on it (GLM, Qwen3).
    pub enable_thinking: Option<bool>,
    /// `reasoning_effort` for templates that accept one (GLM-5.x).
    pub reasoning_effort: Option<String>,
}

/// A compiled chat template ready to render conversations.
pub struct PromptRenderer {
    env: Environment<'static>,
    /// Whether the template reads a `tools` variable at all. Older templates
    /// (Llama-2 `[INST]`, plain ChatML, Gemma, Phi-3) do not, and a caller
    /// that passes tools to one of those must describe them some other way.
    supports_tools: bool,
}

impl PromptRenderer {
    /// Compile the GGUF's `tokenizer.chat_template`, if it has one.
    pub fn from_gguf(gguf: &GgufFile) -> Option<Result<Self, RenderError>> {
        gguf.data
            .get_string("tokenizer.chat_template")
            .map(|src| Self::new(src.to_string()))
    }

    /// Compile a template from source.
    pub fn new(source: String) -> Result<Self, RenderError> {
        let mut env = Environment::new();
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        // HF templates call these two; neither is a Jinja builtin.
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<Value, minijinja::Error> {
                Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
            },
        );
        env.add_function("strftime_now", |fmt: String| -> String {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            strftime(&fmt, now)
        });
        // `tojson` as transformers defines it for chat templates: Python
        // `json.dumps` separators (`", "`, `": "`), `ensure_ascii=False` by
        // default, `indent` supported. minijinja's builtin is compact and
        // rejects the keywords, and the exact bytes matter because they are
        // what the model saw in training.
        env.add_filter(
            "tojson",
            |v: Value, kw: Kwargs| -> Result<String, minijinja::Error> {
                let ensure_ascii = kw.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
                let indent: Option<usize> = kw.get("indent")?;
                kw.assert_all_used()?;
                let json = serde_json::to_value(&v).map_err(|e| {
                    minijinja::Error::new(ErrorKind::InvalidOperation, e.to_string())
                })?;
                let mut out = String::new();
                py_json(&json, ensure_ascii, indent, 0, &mut out);
                Ok(out)
            },
        );
        let supports_tools = source.contains("tools");
        env.add_template_owned("chat", source)?;
        Ok(Self {
            env,
            supports_tools,
        })
    }

    /// True if the template lays out tool definitions itself.
    pub fn supports_tools(&self) -> bool {
        self.supports_tools
    }

    /// Render `messages` (HF shape, see the module docs) with `tools`.
    pub fn render(
        &self,
        messages: &[serde_json::Value],
        tools: &[serde_json::Value],
        opts: &RenderOptions,
    ) -> Result<String, RenderError> {
        let tmpl = self.env.get_template("chat")?;
        let messages = Value::from_serialize(messages);
        // Templates test `{% if tools %}`; an empty list must read as falsy
        // *and* `none` must not blow up `for tool in tools`. Pass `none` when
        // there are no tools, matching what transformers does.
        let tools = if tools.is_empty() {
            Value::from(())
        } else {
            Value::from_serialize(tools)
        };
        let mut ctx = context! {
            messages => messages,
            tools => tools,
            add_generation_prompt => opts.add_generation_prompt,
        };
        if let Some(t) = opts.enable_thinking {
            ctx = context! { enable_thinking => t, ..ctx };
        }
        if let Some(ref e) = opts.reasoning_effort {
            ctx = context! { reasoning_effort => e.as_str(), ..ctx };
        }
        Ok(tmpl.render(ctx)?)
    }
}

/// `json.dumps`-compatible serialisation.
fn py_json(
    v: &serde_json::Value,
    ensure_ascii: bool,
    indent: Option<usize>,
    level: usize,
    out: &mut String,
) {
    use serde_json::Value as J;
    let newline = |out: &mut String, lvl: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', n * lvl));
        }
    };
    match v {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Number(n) => out.push_str(&n.to_string()),
        J::String(s) => py_str(s, ensure_ascii, out),
        J::Array(a) => {
            if a.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                    if indent.is_none() {
                        out.push(' ');
                    }
                }
                newline(out, level + 1);
                py_json(x, ensure_ascii, indent, level + 1, out);
            }
            newline(out, level);
            out.push(']');
        }
        J::Object(m) => {
            if m.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                    if indent.is_none() {
                        out.push(' ');
                    }
                }
                newline(out, level + 1);
                py_str(k, ensure_ascii, out);
                out.push_str(": ");
                py_json(x, ensure_ascii, indent, level + 1, out);
            }
            newline(out, level);
            out.push('}');
        }
    }
}

fn py_str(s: &str, ensure_ascii: bool, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if ensure_ascii && (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// The `strftime` directives chat templates use (Llama 3.x's `%d %b %Y`,
/// Gemma's `%B %d, %Y`, date/time stamps), evaluated in UTC.
fn strftime(fmt: &str, unix_secs: u64) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    // 1970-01-01 was a Thursday.
    const DAYS: [&str; 7] = [
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
    ];
    let days = (unix_secs / 86_400) as i64;
    let (y, m, d) = civil_from_days(days);
    let (h, mi, s) = (
        (unix_secs % 86_400) / 3_600,
        (unix_secs % 3_600) / 60,
        unix_secs % 60,
    );
    let weekday = DAYS[days.rem_euclid(7) as usize];
    let month = MONTHS[(m - 1) as usize];
    let mut out = String::with_capacity(fmt.len() + 16);
    let mut chars = fmt.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&format!("{y:04}")),
            Some('y') => out.push_str(&format!("{:02}", y.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{m:02}")),
            Some('d') => out.push_str(&format!("{d:02}")),
            Some('e') => out.push_str(&format!("{d:>2}")),
            Some('B') => out.push_str(month),
            Some('b') | Some('h') => out.push_str(&month[..3]),
            Some('A') => out.push_str(weekday),
            Some('a') => out.push_str(&weekday[..3]),
            Some('H') => out.push_str(&format!("{h:02}")),
            Some('M') => out.push_str(&format!("{mi:02}")),
            Some('S') => out.push_str(&format!("{s:02}")),
            Some('F') => out.push_str(&format!("{y:04}-{m:02}-{d:02}")),
            Some('T') => out.push_str(&format!("{h:02}:{mi:02}:{s:02}")),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

/// Days since 1970-01-01 to (year, month, day). Howard Hinnant's algorithm.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const GLM52: &str = include_str!("../../tests/fixtures/glm52_chat_template.jinja");

    fn glm() -> PromptRenderer {
        PromptRenderer::new(GLM52.to_string()).expect("GLM-5.2 template compiles")
    }

    #[test]
    fn py_json_matches_python_defaults() {
        let v = json!({"b": [1, 2, {"c": "é\n"}], "a": true, "n": null});
        let mut s = String::new();
        py_json(&v, true, None, 0, &mut s);
        // Insertion order is preserved (serde_json `preserve_order`), as in
        // Python, so tool schemas render in the order the client sent them.
        assert_eq!(
            s,
            r#"{"b": [1, 2, {"c": "\u00e9\n"}], "a": true, "n": null}"#
        );
        let mut s = String::new();
        py_json(&v, false, None, 0, &mut s);
        assert!(s.contains("\"é\\n\""));
        let mut s = String::new();
        py_json(&json!({"a": [1]}), true, Some(2), 0, &mut s);
        assert_eq!(s, "{\n  \"a\": [\n    1\n  ]\n}");
    }

    #[test]
    fn glm_renders_system_user_and_generation_prompt() {
        let out = glm()
            .render(
                &[
                    json!({"role": "system", "content": "You are terse."}),
                    json!({"role": "user", "content": "hi"}),
                ],
                &[],
                &RenderOptions {
                    add_generation_prompt: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(out.starts_with("[gMASK]<sop>"), "{out}");
        assert!(
            out.contains("<|system|>You are terse.<|user|>hi<|assistant|>"),
            "{out}"
        );
        assert!(out.ends_with("<|assistant|><think>"), "{out}");
        assert!(!out.contains("# Tools"), "no tools section without tools");
    }

    #[test]
    fn glm_renders_tools_calls_and_results() {
        let tools = vec![json!({"type": "function", "function": {
            "name": "Bash", "description": "run cmd",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]}
        }})];
        let messages = vec![
            json!({"role": "user", "content": [{"type": "text", "text": "list files"}]}),
            json!({"role": "assistant", "content": "I will list.", "tool_calls": [
                {"id": "toolu_1", "type": "function", "function": {"name": "Bash", "arguments": {"command": "ls", "timeout": 5}}}
            ]}),
            json!({"role": "tool", "tool_call_id": "toolu_1", "content": "a.rs\nb.rs"}),
        ];
        let out = glm()
            .render(
                &messages,
                &tools,
                &RenderOptions {
                    add_generation_prompt: true,
                    enable_thinking: Some(false),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(out.contains("<tools>"), "{out}");
        assert!(out.contains(r#""name": "Bash""#), "{out}");
        assert!(
            out.contains("<tool_call>Bash<arg_key>command</arg_key><arg_value>ls</arg_value><arg_key>timeout</arg_key><arg_value>5</arg_value></tool_call>"),
            "{out}"
        );
        assert!(
            out.contains("<|observation|><tool_response>a.rs\nb.rs</tool_response>"),
            "{out}"
        );
        assert!(out.ends_with("<|assistant|><think></think>"), "{out}");
    }

    #[test]
    fn glm_reasoning_effort_is_threaded_through() {
        let out = glm()
            .render(
                &[json!({"role": "user", "content": "hi"})],
                &[],
                &RenderOptions {
                    add_generation_prompt: true,
                    reasoning_effort: Some("high".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        // GLM-5.2 only distinguishes "high" from its default "max".
        assert!(out.contains("Reasoning Effort: High"), "{out}");
    }

    #[test]
    fn raise_exception_surfaces_as_render_error() {
        let r = PromptRenderer::new("{{ raise_exception('nope') }}".into()).unwrap();
        let err = r.render(&[], &[], &RenderOptions::default()).unwrap_err();
        assert!(err.to_string().contains("nope"), "{err}");
    }

    #[test]
    fn tojson_defaults_to_unescaped_unicode_like_transformers() {
        let r = glm();
        let tmpl = r
            .env
            .template_from_str("{{ v | tojson }}|{{ v | tojson(ensure_ascii=True) }}")
            .unwrap();
        let s = tmpl.render(context! { v => json!({"k": "é"}) }).unwrap();
        assert_eq!(s, r#"{"k": "é"}|{"k": "\u00e9"}"#);
    }

    #[test]
    fn supports_tools_reflects_template_source() {
        assert!(glm().supports_tools());
        let inst = PromptRenderer::new("[INST] {{ messages[0].content }} [/INST]".into()).unwrap();
        assert!(!inst.supports_tools());
    }

    #[test]
    fn strftime_known_directives() {
        // 2026-09-06 15:04:05 UTC, a Sunday.
        let t = 20_702 * 86_400 + 15 * 3_600 + 4 * 60 + 5;
        assert_eq!(strftime("%d %b %Y", t), "06 Sep 2026");
        assert_eq!(strftime("%B %d, %Y", t), "September 06, 2026");
        assert_eq!(
            strftime("%A %F %T %% %Q", t),
            "Sunday 2026-09-06 15:04:05 % %Q"
        );
        assert_eq!(strftime("%y%m%d%e", t), "260906 6");
    }

    #[test]
    fn civil_from_days_known_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_702), (2026, 9, 6));
    }
}
