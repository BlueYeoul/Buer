//! OpenAI-compatible chat client with native tool calls and streamed output.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::time::Duration;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum Message {
    System { content: String },
    User { content: String, #[serde(default, skip_serializing_if = "Vec::is_empty")] images: Vec<String> },
    Assistant { content: String, #[serde(default, skip_serializing_if = "Vec::is_empty")] tool_calls: Vec<ToolCall> },
    Tool { tool_call_id: String, name: String, content: String, #[serde(default, skip_serializing_if = "Vec::is_empty")] images: Vec<String> },
}

impl Message {
    pub fn user(s: impl Into<String>) -> Message {
        Message::User { content: s.into(), images: vec![] }
    }
    pub fn system(s: impl Into<String>) -> Message {
        Message::System { content: s.into() }
    }
    pub fn text(&self) -> &str {
        match self {
            Message::System { content } | Message::User { content, .. } | Message::Assistant { content, .. } | Message::Tool { content, .. } => content,
        }
    }
    fn image_parts(text: &str, images: &[String]) -> Value {
        let mut parts = vec![json!({"type": "text", "text": text})];
        for img in images {
            parts.push(json!({"type": "image_url", "image_url": {"url": img}}));
        }
        Value::Array(parts)
    }
    /// Wire format. Images attached to tool results are delivered in a follow-up user turn,
    /// because most OpenAI-compatible servers only accept images from the user.
    pub fn to_wire(&self, out: &mut Vec<Value>) {
        match self {
            Message::System { content } => out.push(json!({"role": "system", "content": content})),
            Message::User { content, images } if images.is_empty() => out.push(json!({"role": "user", "content": content})),
            Message::User { content, images } => out.push(json!({"role": "user", "content": Message::image_parts(content, images)})),
            Message::Assistant { content, tool_calls } => {
                let mut m = json!({"role": "assistant", "content": content});
                if !tool_calls.is_empty() {
                    m["tool_calls"] = tool_calls.iter().map(|c| json!({"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}})).collect();
                }
                out.push(m)
            }
            Message::Tool { tool_call_id, name, content, images } => {
                out.push(json!({"role": "tool", "tool_call_id": tool_call_id, "name": name, "content": content}));
                if !images.is_empty() {
                    out.push(json!({"role": "user", "content": Message::image_parts(&format!("[image returned by {name}]"), images)}));
                }
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Reply {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelConfig {
    pub base_url: String,
    pub model: String,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default = "default_timeout")]
    pub timeout_secs: u64,
}

fn default_max_tokens() -> u32 {
    4096
}
fn default_timeout() -> u64 {
    600
}

/// A client for a model config: `lfm:` URLs go to the local LFM daemon, others are OpenAI-compatible.
pub fn client_for(cfg: &ModelConfig) -> std::sync::Arc<dyn Llm> {
    if crate::lfm::is_lfm_url(&cfg.base_url) {
        std::sync::Arc::new(crate::lfm::LfmClient::new(cfg.clone()))
    } else {
        std::sync::Arc::new(OpenAiClient::new(cfg.clone()))
    }
}

/// A piece of a reply as it streams in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Delta<'a> {
    /// Answer text, shown to the user.
    Text(&'a str),
    /// The model's reasoning before it answers; front ends show progress, not the text.
    Reasoning(&'a str),
    /// Part of a tool call (name or arguments) being written.
    ToolCall(&'a str),
}

pub trait Llm: Send + Sync {
    fn chat(&self, messages: &[Message], tools: &[Value], on: &mut dyn FnMut(Delta)) -> Result<Reply>;
    fn name(&self) -> String;
}

pub struct OpenAiClient {
    pub cfg: ModelConfig,
    agent: ureq::Agent,
}

impl OpenAiClient {
    pub fn new(cfg: ModelConfig) -> OpenAiClient {
        let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(5)).timeout_read(Duration::from_secs(cfg.timeout_secs)).build();
        OpenAiClient { cfg, agent }
    }

    fn url(&self, path: &str) -> String {
        let base = self.cfg.base_url.trim_end_matches('/');
        if base.ends_with("/v1") { format!("{base}{path}") } else { format!("{base}/v1{path}") }
    }

    pub fn list_models(&self) -> Result<Vec<String>> {
        let mut req = self.agent.get(&self.url("/models"));
        if let Some(k) = &self.cfg.api_key {
            req = req.set("Authorization", &format!("Bearer {k}"));
        }
        let v: Value = req.call()?.into_json()?;
        Ok(v["data"].as_array().into_iter().flatten().filter_map(|m| m["id"].as_str().map(String::from)).collect())
    }
}

impl Llm for OpenAiClient {
    fn name(&self) -> String {
        self.cfg.model.clone()
    }

    fn chat(&self, messages: &[Message], tools: &[Value], on: &mut dyn FnMut(Delta)) -> Result<Reply> {
        let mut wire = vec![];
        for m in messages {
            m.to_wire(&mut wire);
        }
        let mut body = json!({"model": self.cfg.model, "messages": wire, "max_tokens": self.cfg.max_tokens, "stream": true, "stream_options": {"include_usage": true}});
        if !tools.is_empty() {
            body["tools"] = Value::Array(tools.to_vec());
            body["tool_choice"] = json!("auto");
        }
        if let Some(t) = self.cfg.temperature {
            body["temperature"] = json!(t);
        }
        // Hold the model for this request (modeld, if running, may have unloaded it).
        let lease = crate::models::hold(&self.cfg.base_url)?;
        // The request runs on a worker so that Ctrl+C returns at once, even during a long
        // prefill that sends nothing; the worker drops the connection at the next chunk, which
        // stops the server's generation.
        // Streamed pieces travel as (kind, text): 0 text, 1 reasoning, 2 tool call.
        let (tx, rx) = std::sync::mpsc::channel::<std::result::Result<(u8, String), Result<Reply>>>();
        let abandoned = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (agent, url, key, gone) = (self.agent.clone(), self.url("/chat/completions"), self.cfg.api_key.clone(), abandoned.clone());
        std::thread::spawn(move || {
            let _lease = lease;
            let cancel = || gone.load(std::sync::atomic::Ordering::SeqCst);
            let r = Self::request(&agent, &url, key.as_deref(), &body, &mut |d| {
                let piece = match d {
                    Delta::Text(t) => (0, t),
                    Delta::Reasoning(t) => (1, t),
                    Delta::ToolCall(t) => (2, t),
                };
                let _ = tx.send(Ok((piece.0, piece.1.to_string())));
            }, &cancel);
            let _ = tx.send(Err(r));
        });
        loop {
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(Ok((k, t))) => on(match k {
                    0 => Delta::Text(&t),
                    1 => Delta::Reasoning(&t),
                    _ => Delta::ToolCall(&t),
                }),
                Ok(Err(r)) => return r.with_context(|| format!("chat with {} at {}", self.cfg.model, self.cfg.base_url)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if crate::interrupt::requested() {
                        abandoned.store(true, std::sync::atomic::Ordering::SeqCst);
                        return Err(crate::interrupt::Interrupted.into());
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => bail!("model request thread ended without a reply"),
            }
        }
    }
}

impl OpenAiClient {
    fn request(agent: &ureq::Agent, url: &str, key: Option<&str>, body: &Value, on: &mut dyn FnMut(Delta), cancel: &dyn Fn() -> bool) -> Result<Reply> {
        let mut last_err = None;
        for attempt in 0..3 {
            let mut req = agent.post(url).set("Content-Type", "application/json");
            if let Some(k) = key {
                req = req.set("Authorization", &format!("Bearer {k}"));
            }
            match req.send_json(body) {
                Ok(resp) => return parse_stream_until(resp.into_reader(), on, cancel),
                Err(ureq::Error::Status(code, resp)) => {
                    let text = resp.into_string().unwrap_or_default();
                    if code >= 500 && attempt < 2 {
                        last_err = Some(anyhow::anyhow!("server error {code}: {text}"));
                        std::thread::sleep(Duration::from_millis(800 * (attempt + 1)));
                        continue;
                    }
                    bail!("model server returned {code}: {}", text.chars().take(500).collect::<String>());
                }
                Err(e) => {
                    last_err = Some(e.into());
                    std::thread::sleep(Duration::from_millis(800 * (attempt + 1)));
                }
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("model request failed")))
    }
}

/// Parse an SSE stream (or a plain JSON body) into a reply.
pub fn parse_stream(reader: impl std::io::Read, on: &mut dyn FnMut(Delta)) -> Result<Reply> {
    parse_stream_until(reader, on, &|| false)
}

/// `parse_stream`, stopping (and dropping the connection) as soon as `cancel` says so.
pub fn parse_stream_until(reader: impl std::io::Read, on: &mut dyn FnMut(Delta), cancel: &dyn Fn() -> bool) -> Result<Reply> {
    let mut r = Reply::default();
    let mut calls: Vec<(String, String, String)> = vec![];
    let mut plain = String::new();
    let mut saw_sse = false;
    for line in BufReader::new(reader).lines() {
        if cancel() {
            return Err(crate::interrupt::Interrupted.into());
        }
        let line = line?;
        let Some(data) = line.strip_prefix("data:") else {
            if !saw_sse {
                plain.push_str(&line);
                plain.push('\n');
            }
            continue;
        };
        saw_sse = true;
        let data = data.trim();
        if data == "[DONE]" {
            break;
        }
        let v: Value = serde_json::from_str(data).with_context(|| format!("bad stream chunk: {data}"))?;
        if let Some(err) = v.get("error") {
            bail!("model error: {err}");
        }
        if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
            r.prompt_tokens = u["prompt_tokens"].as_u64().unwrap_or(0);
            r.completion_tokens = u["completion_tokens"].as_u64().unwrap_or(0);
        }
        let Some(delta) = v["choices"].get(0).map(|c| &c["delta"]) else { continue };
        if let Some(t) = delta["content"].as_str() {
            if !t.is_empty() {
                on(Delta::Text(t));
                r.content.push_str(t);
            }
        }
        if let Some(t) = delta["reasoning_content"].as_str().or_else(|| delta["reasoning"].as_str()) {
            if !t.is_empty() {
                on(Delta::Reasoning(t));
                r.reasoning.push_str(t);
            }
        }
        for tc in delta["tool_calls"].as_array().into_iter().flatten() {
            let idx = tc["index"].as_u64().unwrap_or(calls.len() as u64) as usize;
            while calls.len() <= idx {
                calls.push(Default::default());
            }
            let c = &mut calls[idx];
            if let Some(id) = tc["id"].as_str() {
                c.0 = id.to_string();
            }
            if let Some(n) = tc["function"]["name"].as_str() {
                c.1.push_str(n);
                on(Delta::ToolCall(n));
            }
            if let Some(a) = tc["function"]["arguments"].as_str() {
                c.2.push_str(a);
                if !a.is_empty() {
                    on(Delta::ToolCall(a));
                }
            }
        }
    }
    if !saw_sse {
        let v: Value = serde_json::from_str(plain.trim()).context("unparseable model response")?;
        let m = &v["choices"][0]["message"];
        r.content = m["content"].as_str().unwrap_or("").to_string();
        if !r.content.is_empty() {
            on(Delta::Text(&r.content));
        }
        r.reasoning = m["reasoning_content"].as_str().unwrap_or("").to_string();
        for (i, tc) in m["tool_calls"].as_array().into_iter().flatten().enumerate() {
            calls.push((tc["id"].as_str().map(String::from).unwrap_or_else(|| format!("call_{i}")), tc["function"]["name"].as_str().unwrap_or("").to_string(), tc["function"]["arguments"].as_str().unwrap_or("{}").to_string()));
        }
        r.prompt_tokens = v["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
        r.completion_tokens = v["usage"]["completion_tokens"].as_u64().unwrap_or(0);
    }
    r.tool_calls = calls
        .into_iter()
        .enumerate()
        .filter(|(_, c)| !c.1.is_empty())
        .map(|(i, (id, name, args))| ToolCall { id: if id.is_empty() { format!("call_{i}") } else { id }, name, arguments: if args.trim().is_empty() { "{}".into() } else { args } })
        .collect();
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stream_with_split_tool_arguments() {
        let s = "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n\
data: {\"choices\":[{\"delta\":{\"content\":\"Hi \"}}]}\n\n\
data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"ls\",\"arguments\":\"{\\\"pa\"}}]}}]}\n\n\
data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"th\\\":\\\"/tmp\\\"}\"}}]}}]}\n\n\
data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":3}}\n\n\
data: [DONE]\n";
        let (mut seen, mut thought, mut call) = (String::new(), String::new(), String::new());
        let r = parse_stream(s.as_bytes(), &mut |d| match d {
            Delta::Text(t) => seen.push_str(t),
            Delta::Reasoning(t) => thought.push_str(t),
            Delta::ToolCall(t) => call.push_str(t),
        })
        .unwrap();
        assert_eq!(seen, "Hi ");
        assert_eq!(thought, "think");
        assert_eq!(call, "ls{\"path\":\"/tmp\"}");
        assert_eq!(r.reasoning, "think");
        assert_eq!(r.tool_calls, vec![ToolCall { id: "c1".into(), name: "ls".into(), arguments: "{\"path\":\"/tmp\"}".into() }]);
        assert_eq!((r.prompt_tokens, r.completion_tokens), (10, 3));
    }
    #[test]
    fn plain_json_body() {
        let s = r#"{"choices":[{"message":{"content":"done","tool_calls":[{"id":"x","function":{"name":"f","arguments":"{}"}}]}}],"usage":{"prompt_tokens":1,"completion_tokens":2}}"#;
        let r = parse_stream(s.as_bytes(), &mut |_| {}).unwrap();
        assert_eq!(r.content, "done");
        assert_eq!(r.tool_calls[0].name, "f");
    }
    #[test]
    fn tool_images_become_user_turn() {
        let mut w = vec![];
        Message::Tool { tool_call_id: "a".into(), name: "screenshot".into(), content: "ok".into(), images: vec!["data:image/png;base64,AA".into()] }.to_wire(&mut w);
        assert_eq!(w.len(), 2);
        assert_eq!(w[1]["role"], "user");
    }
}
