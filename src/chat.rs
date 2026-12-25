//! Tokenizer and chat template.

use std::{fs, path::Path};

use anyhow::{Context, Result, anyhow, ensure};
use minijinja::{
    Environment, Error, ErrorKind,
    value::{Kwargs, Serde},
};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

/// Control tokens of the chat format.
#[derive(Debug, Clone, Copy)]
pub struct Control {
    pub model: u32,
    pub text: u32,
    pub thinking: u32,
    pub tool_call: u32,
    pub end_message: u32,
    pub end_sampling: u32,
}

/// How long the model may think. The numbers are part of the prompt format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum Effort {
    None,
    Minimal,
    Low,
    #[default]
    Medium,
    High,
    Max,
}

impl Effort {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "none" => Self::None,
            "minimal" => Self::Minimal,
            "low" => Self::Low,
            "medium" => Self::Medium,
            "high" => Self::High,
            "xhigh" | "max" => Self::Max,
            _ => return None,
        })
    }

    const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Max => "max",
        }
    }

    /// Thinking tokens allowed before the model is told to answer, out of `max_new` in total.
    pub fn thinking_budget(self, max_new: usize) -> usize {
        let rest = |reserve: usize| max_new.saturating_sub(reserve);
        match self {
            Self::None => 0,
            _ if max_new < 768 => max_new / 2,
            Self::Minimal | Self::Low => rest(1024).clamp(512, 2048),
            Self::Medium => rest(2048).clamp(1024, 4096),
            Self::High => rest(2048).clamp(2048, 12288),
            Self::Max => rest(2048).max(2048),
        }
    }
}

pub struct ChatTokenizer {
    tokenizer: Tokenizer,
    templates: Environment<'static>,
    control: Control,
    /// Spellings of all control tokens, which must not be smuggled in through message text.
    reserved: Vec<String>,
}

impl ChatTokenizer {
    /// Loads `tokenizer.json` and `chat_template.jinja` from `dir`.
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&path)
            .map_err(|e| anyhow!("cannot load {}: {e}", path.display()))?;
        let path = dir.join("chat_template.jinja");
        let source =
            fs::read_to_string(&path).with_context(|| format!("cannot read {}", path.display()))?;
        // Training-only markers that plain Jinja does not know.
        let source = source.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "");
        let mut templates = Environment::new();
        templates.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        templates.add_filter("tojson", python_json);
        templates.add_function("raise_exception", |message: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, message))
        });
        templates.add_template_owned("chat", source).context("bad chat template")?;
        let id = |token: &str| {
            tokenizer.token_to_id(token).with_context(|| format!("tokenizer lacks {token}"))
        };
        let control = Control {
            model: id("<|message_model|>")?,
            text: id("<|content_text|>")?,
            thinking: id("<|content_thinking|>")?,
            tool_call: id("<|content_invoke_tool_json|>")?,
            end_message: id("<|end_message|>")?,
            end_sampling: id("<|content_model_end_sampling|>")?,
        };
        let reserved = tokenizer
            .get_added_tokens_decoder()
            .into_values()
            .map(|token| token.content)
            .filter(|content| content.starts_with("<|"))
            .collect();
        Ok(Self { tokenizer, templates, control, reserved })
    }

    pub fn control(&self) -> Control {
        self.control
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self.tokenizer.encode(text, false).map_err(|e| anyhow!("encode: {e}"))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer.decode(ids, false).map_err(|e| anyhow!("decode: {e}"))
    }

    /// Prompt tokens for OpenAI-style `messages`, ready for the model's next turn.
    pub fn encode_chat(
        &self,
        messages: &[Value],
        tools: &[Value],
        effort: Effort,
    ) -> Result<Vec<u32>> {
        ensure!(!messages.is_empty(), "messages must not be empty");
        ensure!(messages.iter().all(Value::is_object), "messages must be objects");
        let mut context = json!({
            "messages": messages.iter().map(normalize_message).collect::<Vec<_>>(),
            "tools": tools,
            "add_generation_prompt": true,
            "reasoning_effort": effort.name(),
        });
        self.defuse(&mut context);
        let rendered = self
            .templates
            .get_template("chat")?
            .render(minijinja::Value::from(Serde(&context)))
            .map_err(|e| anyhow!("{}", e.detail().unwrap_or("cannot render the chat template")))?;
        let mut ids = self.encode(&rendered)?;
        // Without thinking the template opens a text answer; with tools leave the choice open.
        if !tools.is_empty() && ids.ends_with(&[self.control.model, self.control.text]) {
            ids.pop();
        }
        Ok(ids)
    }

    /// Splits control-token spellings in all strings so that they encode as ordinary text.
    fn defuse(&self, value: &mut Value) {
        match value {
            Value::String(text) if text.contains("<|") => {
                for token in &self.reserved {
                    if text.contains(token) {
                        *text = text.replace(token, &token.replacen("<|", "< |", 1));
                    }
                }
            }
            Value::Array(items) => items.iter_mut().for_each(|item| self.defuse(item)),
            Value::Object(fields) => fields.values_mut().for_each(|field| self.defuse(field)),
            _ => {}
        }
    }
}

/// Maps the looser OpenAI message forms to what the template accepts.
fn normalize_message(message: &Value) -> Value {
    let mut message = message.clone();
    if message.get("content").is_none_or(Value::is_null) {
        message["content"] = json!("");
    }
    if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
        // Calls without a function object are left for the template to reject.
        for function in
            calls.iter_mut().filter_map(|call| call.get_mut("function")?.as_object_mut())
        {
            let arguments = function.remove("arguments").unwrap_or_default();
            let arguments = match arguments {
                Value::String(text) if text.trim().is_empty() => json!({}),
                Value::String(text) => match serde_json::from_str(&text) {
                    Ok(Value::Object(fields)) => Value::Object(fields),
                    Ok(other) => json!({ "value": other }),
                    Err(_) => json!({ "raw": text }),
                },
                Value::Null => json!({}),
                Value::Object(fields) => Value::Object(fields),
                other => json!({ "value": other }),
            };
            function.insert("arguments".to_owned(), arguments);
        }
    }
    message
}

/// Python's `json.dumps(value, ensure_ascii=False, sort_keys=..., separators=...)`.
fn python_json(value: &minijinja::Value, options: Kwargs) -> Result<String, Error> {
    let sorted = options.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let separators = options.get::<Option<Vec<String>>>("separators")?;
    options.assert_all_used()?;
    let (item, key) = match separators.as_deref() {
        Some([item, key]) => (item.as_str(), key.as_str()),
        _ => (", ", ": "),
    };
    let value = serde_json::to_value(value)
        .map_err(|e| Error::new(ErrorKind::BadSerialization, e.to_string()))?;
    let mut out = String::new();
    write_json(&value, sorted, item, key, &mut out);
    Ok(out)
}

fn write_json(value: &Value, sorted: bool, item: &str, colon: &str, out: &mut String) {
    match value {
        Value::Array(items) => {
            out.push('[');
            for (i, value) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                write_json(value, sorted, item, colon, out);
            }
            out.push(']');
        }
        Value::Object(fields) => {
            let mut fields: Vec<_> = fields.iter().collect();
            if sorted {
                fields.sort_by_key(|(name, _)| *name);
            }
            out.push('{');
            for (i, (name, value)) in fields.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                out.push_str(&Value::from(name.as_str()).to_string());
                out.push_str(colon);
                write_json(value, sorted, item, colon, out);
            }
            out.push('}');
        }
        scalar => out.push_str(&scalar.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_matches_python() {
        let value = json!({"b": [1, 2.5, null], "a": "é<\n"});
        let mut out = String::new();
        write_json(&value, true, ",", ":", &mut out);
        assert_eq!(out, r#"{"a":"é<\n","b":[1,2.5,null]}"#);
        out.clear();
        write_json(&value, false, ", ", ": ", &mut out);
        assert_eq!(out, r#"{"b": [1, 2.5, null], "a": "é<\n"}"#);
    }

    #[test]
    fn budgets_leave_room_for_the_answer() {
        assert_eq!(Effort::None.thinking_budget(16384), 0);
        assert_eq!(Effort::Medium.thinking_budget(16384), 4096);
        assert_eq!(Effort::Medium.thinking_budget(500), 250);
        assert_eq!(Effort::High.thinking_budget(16384), 12288);
    }

    #[test]
    fn tool_arguments_become_objects() {
        let call = |arguments: &str| {
            let message = json!({"role": "assistant", "content": null,
                "tool_calls": [{"function": {"name": "f", "arguments": arguments}}]});
            normalize_message(&message)["tool_calls"][0]["function"]["arguments"].clone()
        };
        assert_eq!(call(r#"{"x":1}"#), json!({"x": 1}));
        assert_eq!(call(""), json!({}));
        assert_eq!(call("oops"), json!({"raw": "oops"}));
    }
}
