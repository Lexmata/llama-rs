//! Prompt construction for models whose GGUF carries no Jinja chat template.
//!
//! Uses the hard-coded role markers in [`ChatTemplate`] and describes tools
//! as JSON in the system prompt, asking the model to answer with a bare
//! `{"name", "arguments"}` object when it wants to call one. Shared by the
//! OpenAI and Anthropic front-ends so the two cannot drift apart.

use serde_json::{Value, json};

use crate::engine::ChatTemplate;

/// System-prompt section describing `tools` (HF shape, see the module docs
/// in [`crate::chat`]) and the reply format the parsers understand.
pub fn tools_section(tools: &[Value]) -> String {
    let mut section = String::from(
        "You have access to the following tools. To call a tool, respond with a JSON object in this exact format:\n\
         {\"tool_calls\": [{\"name\": \"function_name\", \"arguments\": {\"arg\": \"value\"}}]}\n\n\
         Available tools:\n",
    );
    for t in tools {
        let f = &t["function"];
        section.push_str(&format!("- {}", f["name"].as_str().unwrap_or("")));
        if let Some(desc) = f.get("description").and_then(Value::as_str) {
            section.push_str(&format!(": {desc}"));
        }
        section.push('\n');
        // A tool with no `parameters` gets no line at all; printing
        // `Parameters: null` would tell the model its schema is null.
        if let Some(params) = f.get("parameters").filter(|p| !p.is_null())
            && let Ok(pretty) = serde_json::to_string_pretty(params)
        {
            section.push_str(&format!("  Parameters: {pretty}\n"));
        }
    }
    section
}

/// Append `section` to the leading system message, or create one.
pub fn inject_system_section(messages: &mut Vec<Value>, section: &str) {
    match messages.first_mut() {
        Some(m) if m["role"] == "system" => {
            let existing = m["content"].as_str().unwrap_or("").to_string();
            m["content"] = Value::String(if existing.is_empty() {
                section.to_string()
            } else {
                format!("{existing}\n\n{section}")
            });
        }
        _ => messages.insert(0, json!({"role": "system", "content": section})),
    }
}

/// Render `messages` (HF shape) with the legacy hard-coded markers.
///
/// Every system message that precedes the first user turn is hoisted into
/// that turn's system block (joined by a blank line); a system message that
/// appears later is a mid-conversation operator instruction and becomes its
/// own turn. Tool calls are replayed as JSON and tool results as
/// `[Tool Result (call_id=…)]` turns.
///
/// A trailing assistant message is a *prefill*: its text is emitted without
/// an end-of-turn marker so the model continues it. Otherwise the caller is
/// expected to have appended the assistant opener already (every
/// `format_first_turn` / `format_continuation` ends with one).
pub fn render(template: &ChatTemplate, messages: &[Value]) -> String {
    let role_of = |m: &Value| m["role"].as_str().unwrap_or("").to_string();
    // Systems before the first user turn are the system prompt; the rest are
    // operator instructions in the middle of the conversation.
    let first_user = messages.iter().position(|m| role_of(m) == "user");
    let hoist_before = first_user.unwrap_or(messages.len());
    let system = messages
        .iter()
        .take(hoist_before)
        .filter(|m| role_of(m) == "system")
        .filter_map(|m| m["content"].as_str())
        .filter(|c| !c.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");

    let mut prompt = String::new();
    let mut user_rendered = false;
    for (i, m) in messages.iter().enumerate() {
        let role = role_of(m);
        let content = m["content"].as_str().unwrap_or("");
        let is_last = i + 1 == messages.len();
        match role.as_str() {
            // Hoisted above; a later one is its own turn.
            "system" if i < hoist_before => {}
            "system" => {
                prompt.push_str(&template.format_continuation(&format!("[System]: {content}")));
            }
            "user" => {
                if !user_rendered && !system.is_empty() {
                    prompt.push_str(&template.format_first_turn(&system, content));
                } else {
                    prompt.push_str(&template.format_continuation(content));
                }
                user_rendered = true;
            }
            "assistant" => {
                let mut turn = content.to_string();
                if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
                    for c in calls {
                        let call = json!({
                            "name": c["function"]["name"],
                            "arguments": c["function"]["arguments"],
                        });
                        if !turn.is_empty() {
                            turn.push('\n');
                        }
                        turn.push_str(&call.to_string());
                    }
                }
                if is_last {
                    // Prefill: leave the turn open for the model to continue.
                    prompt.push_str(&turn);
                } else {
                    prompt.push_str(&template.format_assistant_turn(&turn));
                }
            }
            "tool" => {
                let text = match m.get("tool_call_id").and_then(Value::as_str) {
                    Some(id) if !id.is_empty() => {
                        format!("[Tool Result (call_id={id})]:\n{content}")
                    }
                    _ => format!("[Tool Result]:\n{content}"),
                };
                prompt.push_str(&template.format_continuation(&text));
            }
            _ => {}
        }
    }
    // A system-only conversation still needs an assistant opener.
    if !user_rendered && !system.is_empty() {
        prompt.push_str(&template.format_first_turn(&system, ""));
    }
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_turn_chatml_closes_assistant_turns() {
        let msgs = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "hi"}),
            json!({"role": "assistant", "content": "hello"}),
            json!({"role": "user", "content": "more"}),
        ];
        let out = render(&ChatTemplate::ChatML, &msgs);
        assert_eq!(
            out,
            "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n\
             hello<|im_end|>\n<|im_start|>user\nmore<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn trailing_assistant_message_is_left_open_for_prefill() {
        let msgs = vec![
            json!({"role": "user", "content": "2+2?"}),
            json!({"role": "assistant", "content": "The answer is"}),
        ];
        let out = render(&ChatTemplate::ChatML, &msgs);
        assert!(
            out.ends_with("<|im_start|>assistant\nThe answer is"),
            "{out}"
        );
        assert!(
            !out.ends_with("<|im_end|>\n"),
            "prefill must not be closed: {out}"
        );
    }

    #[test]
    fn systems_before_the_first_user_turn_are_joined_not_overwritten() {
        let msgs = vec![
            json!({"role": "system", "content": "TOOLS"}),
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "hi"}),
        ];
        let out = render(&ChatTemplate::ChatML, &msgs);
        assert!(
            out.starts_with("<|im_start|>system\nTOOLS\n\nBe brief.<|im_end|>\n"),
            "{out}"
        );
    }

    #[test]
    fn system_prompt_reaches_the_first_turn_even_after_an_assistant_turn() {
        // `first_user` used to be cleared only by a user message, so a leading
        // assistant turn pushed the system block out of order.
        let msgs = vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "assistant", "content": "hello"}),
            json!({"role": "user", "content": "hi"}),
        ];
        let out = render(&ChatTemplate::ChatML, &msgs);
        // The system prompt rides in the first *user* turn, wherever that is;
        // it used to be emitted after it, or dropped.
        assert!(
            out.contains("<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nhi"),
            "{out}"
        );
        assert!(out.ends_with("<|im_start|>assistant\n"), "{out}");
    }

    #[test]
    fn mid_conversation_system_message_becomes_its_own_turn() {
        let msgs = vec![
            json!({"role": "user", "content": "hi"}),
            json!({"role": "assistant", "content": "hello"}),
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "more"}),
        ];
        let out = render(&ChatTemplate::ChatML, &msgs);
        assert!(
            out.contains("<|im_start|>user\n[System]: Be brief.<|im_end|>"),
            "{out}"
        );
        assert!(
            !out.contains("<|im_start|>system\n<|im_end|>"),
            "no empty system block: {out}"
        );
    }

    #[test]
    fn tool_calls_and_results_are_replayed() {
        let msgs = vec![
            json!({"role": "user", "content": "ls"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": {"command": "ls"}}}
            ]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "a.rs"}),
        ];
        let out = render(&ChatTemplate::ChatML, &msgs);
        assert!(
            out.contains("{\"arguments\":{\"command\":\"ls\"},\"name\":\"Bash\"}<|im_end|>"),
            "{out}"
        );
        assert!(out.contains("[Tool Result (call_id=c1)]:\na.rs"), "{out}");
    }

    #[test]
    fn tools_section_is_injected_into_the_system_prompt() {
        let mut msgs = vec![json!({"role": "user", "content": "hi"})];
        let tools = vec![
            json!({"type": "function", "function": {"name": "Bash", "description": "run", "parameters": {"type": "object"}}}),
        ];
        inject_system_section(&mut msgs, &tools_section(&tools));
        assert_eq!(msgs[0]["role"], "system");
        let sys = msgs[0]["content"].as_str().unwrap();
        assert!(sys.contains("- Bash: run"), "{sys}");
        assert!(sys.contains("\"tool_calls\""), "{sys}");
        // Existing system prompt is extended, not replaced.
        let mut msgs = vec![
            json!({"role": "system", "content": "keep"}),
            json!({"role": "user", "content": "hi"}),
        ];
        inject_system_section(&mut msgs, "SECTION");
        assert_eq!(msgs[0]["content"], "keep\n\nSECTION");
    }
}
