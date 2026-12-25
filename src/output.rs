//! Turns generated tokens into thinking text, answer text and tool calls.

use anyhow::Result;
use serde_json::Value;

use crate::chat::{ChatTokenizer, Control};

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Thinking(String),
    Text(String),
    ToolCall { name: String, arguments: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    /// Between messages, or in a message header, which names the tool being called.
    Header,
    Thinking,
    Text,
    ToolCall,
}

/// Incremental parser of the model's turn.
pub struct OutputParser<'a> {
    tokenizer: &'a ChatTokenizer,
    control: Control,
    part: Part,
    /// Tokens of the current part, with the ranges already turned into text.
    ids: Vec<u32>,
    context: usize,
    emitted: usize,
    header: String,
    stops: Vec<String>,
    /// Answer text that may be the beginning of a stop string.
    held: String,
    stopped: bool,
}

impl<'a> OutputParser<'a> {
    /// `prompt` decides whether the turn starts inside an already opened answer.
    pub fn new(tokenizer: &'a ChatTokenizer, prompt: &[u32], stops: Vec<String>) -> Self {
        let control = tokenizer.control();
        let part = if prompt.last() == Some(&control.text)
            && prompt.ends_with(&[control.model, control.text])
        {
            Part::Text
        } else {
            Part::Header
        };
        Self {
            tokenizer,
            control,
            part,
            ids: Vec::new(),
            context: 0,
            emitted: 0,
            header: String::new(),
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            held: String::new(),
            stopped: false,
        }
    }

    /// True once a stop string was produced; later tokens are ignored.
    pub fn stopped(&self) -> bool {
        self.stopped
    }

    pub fn push(&mut self, id: u32) -> Result<Vec<Event>> {
        let mut events = Vec::new();
        if self.stopped {
            return Ok(events);
        }
        let c = self.control;
        let next = if id == c.thinking {
            Part::Thinking
        } else if id == c.text {
            Part::Text
        } else if id == c.tool_call {
            Part::ToolCall
        } else if id == c.model || id == c.end_message || id == c.end_sampling {
            Part::Header
        } else {
            self.ids.push(id);
            if self.part == Part::Thinking || self.part == Part::Text {
                let text = self.new_text(false)?;
                self.emit(text, false, &mut events);
            }
            return Ok(events);
        };
        self.close(&mut events)?;
        self.part = next;
        Ok(events)
    }

    /// Flushes text still waiting for more tokens at the end of the turn.
    pub fn finish(&mut self) -> Result<Vec<Event>> {
        let mut events = Vec::new();
        if !self.stopped {
            self.close(&mut events)?;
        }
        Ok(events)
    }

    fn close(&mut self, events: &mut Vec<Event>) -> Result<()> {
        match self.part {
            Part::Header => self.header = self.tokenizer.decode(&self.ids)?.trim().to_owned(),
            Part::ToolCall => {
                let payload = self.tokenizer.decode(&self.ids)?;
                events.push(tool_call(&self.header, payload.trim()));
            }
            Part::Thinking | Part::Text => {
                let text = self.new_text(true)?;
                self.emit(text, true, events);
            }
        }
        self.ids.clear();
        (self.context, self.emitted) = (0, 0);
        Ok(())
    }

    /// Text completed by the latest tokens. Unless `last`, an unfinished UTF-8 sequence waits.
    fn new_text(&mut self, last: bool) -> Result<String> {
        let before = self.tokenizer.decode(&self.ids[self.context..self.emitted])?;
        let after = self.tokenizer.decode(&self.ids[self.context..])?;
        if !last && after.ends_with('\u{FFFD}') {
            return Ok(String::new());
        }
        let text = after.get(before.len()..).unwrap_or_default().to_owned();
        self.context = self.emitted;
        self.emitted = self.ids.len();
        Ok(text)
    }

    fn emit(&mut self, text: String, last: bool, events: &mut Vec<Event>) {
        if self.part == Part::Thinking {
            if !text.is_empty() {
                events.push(Event::Thinking(text));
            }
            return;
        }
        self.held.push_str(&text);
        let found = self.stops.iter().filter_map(|stop| self.held.find(stop.as_str())).min();
        let ready = if let Some(at) = found {
            self.stopped = true;
            at
        } else if last {
            self.held.len()
        } else {
            self.held.len() - self.stops.iter().map(|s| overlap(&self.held, s)).max().unwrap_or(0)
        };
        let rest = self.held.split_off(ready);
        let text = std::mem::replace(&mut self.held, rest);
        if !text.is_empty() {
            events.push(Event::Text(text));
        }
    }
}

/// Length of the longest proper prefix of `stop` that ends `text`.
fn overlap(text: &str, stop: &str) -> usize {
    stop.char_indices().map(|(i, _)| i).rev().find(|&i| text.ends_with(&stop[..i])).unwrap_or(0)
}

/// Parses `{"name": ..., "args": {...}}`; malformed calls are returned as text.
fn tool_call(header: &str, payload: &str) -> Event {
    let Ok(Value::Object(mut fields)) = serde_json::from_str(payload) else {
        return Event::Text(payload.to_owned());
    };
    let name = match fields.shift_remove("name") {
        Some(Value::String(name)) if !name.is_empty() => name,
        _ => header.to_owned(),
    };
    let arguments = fields
        .shift_remove("args")
        .or_else(|| fields.shift_remove("arguments"))
        .unwrap_or(Value::Object(fields));
    let arguments = match arguments {
        Value::String(text) => text,
        other => other.to_string(),
    };
    Event::ToolCall { name, arguments }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_overlap_is_the_longest_prefix() {
        assert_eq!(overlap("abc##", "###"), 2);
        assert_eq!(overlap("abc", "###"), 0);
        assert_eq!(overlap("né", "éa"), 2);
    }

    #[test]
    fn tool_calls_accept_both_argument_names() {
        let call = |payload| tool_call("fallback", payload);
        let expected = Event::ToolCall { name: "f".into(), arguments: r#"{"b":1,"a":2}"#.into() };
        assert_eq!(call(r#"{"name":"f","args":{"b":1,"a":2}}"#), expected);
        assert_eq!(call(r#"{"name":"f","arguments":{"b":1,"a":2}}"#), expected);
        assert_eq!(call("nope"), Event::Text("nope".into()));
        let unnamed = Event::ToolCall { name: "fallback".into(), arguments: "{}".into() };
        assert_eq!(call(r#"{"args":{}}"#), unnamed);
    }
}
