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
        if let Some(params) = f.get("parameters")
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
/// The first system message rides in the first user turn; later ones are
/// rendered as their own turn so mid-conversation operator instructions are
/// not lost. Assistant turns from history are closed with the template's
/// end-of-turn marker; tool calls are replayed as JSON, tool results as
/// `[Tool Result (call_id=…)]` turns.
pub fn render(template: &ChatTemplate, messages: &[Value]) -> String {
    let mut system = String::new();
    let mut prompt = String::new();
    let mut first_user = true;
    for m in messages {
        let role = m["role"].as_str().unwrap_or("");
        let content = m["content"].as_str().unwrap_or("");
        match role {
            "system" => {
                if first_user {
                    system = content.to_string();
                } else {
                    prompt.push_str(&template.format_continuation(&format!("[System]: {content}")));
                }
            }
            "user" => {
                if first_user && !system.is_empty() {
                    prompt.push_str(&template.format_first_turn(&system, content));
                } else {
                    prompt.push_str(&template.format_continuation(content));
                }
                first_user = false;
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
                prompt.push_str(&template.format_assistant_turn(&turn));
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
    if first_user && !system.is_empty() {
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
