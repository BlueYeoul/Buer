//! Client for the local LFM daemon (`lfm daemon`, LFM3-VL-2B on Core AI).
//!
//! The daemon speaks length-prefixed JSON over a Unix socket: a 4-byte big-endian length,
//! then an `RPCRequest`. LFM3 writes tool calls as text in the Qwen3-Coder style:
//! `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`,
//! with the tool schemas listed inside `<tools>` in the system prompt.
//!
//! A model config selects this client with a base URL of the form `lfm:` (default socket)
//! or `lfm:///path/to/socket`.

use crate::llm::{Llm, Message, ModelConfig, Reply, ToolCall};
use anyhow::{bail, Context, Result};
use base64::Engine;
use regex::Regex;
use serde_json::{json, Map, Value};
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

pub struct LfmClient {
    pub cfg: ModelConfig,
    socket: PathBuf,
}

/// The daemon's default socket, `/tmp/lfmd-<uid>.sock`, unless LFM_SOCKET_PATH says otherwise.
pub fn default_socket() -> PathBuf {
    if let Some(p) = std::env::var_os("LFM_SOCKET_PATH") {
        return PathBuf::from(p);
    }
    use std::os::unix::fs::MetadataExt;
    let uid = std::fs::metadata(crate::config::home_dir()).map(|m| m.uid()).unwrap_or(501);
    PathBuf::from(format!("/tmp/lfmd-{uid}.sock"))
}

pub fn is_lfm_url(url: &str) -> bool {
    url.starts_with("lfm:")
}

impl LfmClient {
    pub fn new(cfg: ModelConfig) -> LfmClient {
        let path = cfg.base_url.trim_start_matches("lfm:").trim_start_matches("//");
        let socket = if path.is_empty() || path == "/" { default_socket() } else { PathBuf::from(path) };
        LfmClient { cfg, socket }
    }

    fn connect(&self) -> Result<UnixStream> {
        if let Ok(s) = UnixStream::connect(&self.socket) {
            return Ok(s);
        }
        // Start the daemon through the lfm CLI, which owns its lifecycle.
        let lfm = crate::tools::gui::lfm_binary().context("the LFM daemon is not running and the `lfm` command was not found")?;
        let _ = std::process::Command::new(lfm).args(["daemon", "start"]).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status();
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            match UnixStream::connect(&self.socket) {
                Ok(s) => return Ok(s),
                Err(e) if Instant::now() > deadline => return Err(e).with_context(|| format!("connect to LFM daemon at {}", self.socket.display())),
                Err(_) => std::thread::sleep(Duration::from_millis(250)),
            }
        }
    }

    /// One RPC round trip. The daemon may send progress frames first; the last frame is the answer.
    pub fn call(&self, req: &Value) -> Result<Value> {
        let mut s = self.connect()?;
        s.set_read_timeout(Some(Duration::from_secs(self.cfg.timeout_secs)))?;
        let body = serde_json::to_vec(req)?;
        s.write_all(&(body.len() as u32).to_be_bytes())?;
        s.write_all(&body)?;
        let mut last = None;
        loop {
            let mut len = [0u8; 4];
            match s.read_exact(&mut len) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof && last.is_some() => break,
                Err(e) => return Err(e).context("read from LFM daemon"),
            }
            let mut buf = vec![0u8; u32::from_be_bytes(len) as usize];
            s.read_exact(&mut buf)?;
            let v: Value = serde_json::from_slice(&buf).context("bad LFM daemon frame")?;
            let progress = v.get("progressTokens").map_or(false, |p| !p.is_null()) && v.get("generate").map_or(true, Value::is_null);
            last = Some(v);
            if !progress {
                break;
            }
        }
        let v = last.context("LFM daemon closed the connection")?;
        if v["ok"] != json!(true) {
            bail!("LFM daemon error: {}", v["error"].as_str().unwrap_or("unknown"));
        }
        Ok(v)
    }
}

/// Render tool schemas (OpenAI format) as the `<tools>` block LFM3 was trained on.
pub fn tools_block(tools: &[Value]) -> String {
    let lines: Vec<String> = tools.iter().map(|t| t.get("function").unwrap_or(t).to_string()).collect();
    format!("<tools>\n{}\n</tools>", lines.join("\n"))
}

/// Text form of an assistant tool call, as LFM3 writes it.
pub fn render_call(c: &ToolCall) -> String {
    let mut s = format!("<tool_call>\n<function={}>\n", c.name);
    if let Ok(Value::Object(args)) = serde_json::from_str::<Value>(&c.arguments) {
        for (k, v) in args {
            let text = match v {
                Value::String(s) => s,
                other => other.to_string(),
            };
            s.push_str(&format!("<parameter={k}>\n{text}\n</parameter>\n"));
        }
    }
    s.push_str("</function>\n</tool_call>");
    s
}

/// Extract text and tool calls from an LFM3 reply. Parameter values become JSON values when
/// the schema says they are not strings.
pub fn parse_reply(text: &str, tools: &[Value]) -> (String, Vec<ToolCall>) {
    static CALL: OnceLock<Regex> = OnceLock::new();
    static PARAM: OnceLock<Regex> = OnceLock::new();
    let call_re = CALL.get_or_init(|| Regex::new(r"(?s)<tool_call>\s*<function=([\w\-.]+)>(.*?)</function>\s*(?:</tool_call>|$)").unwrap());
    let param_re = PARAM.get_or_init(|| Regex::new(r"(?s)<parameter=([\w\-.]+)>(.*?)</parameter>").unwrap());
    let text = match text.rfind("</think>") {
        Some(i) => &text[i + 8..],
        None => text,
    };
    let content = text.split("<tool_call>").next().unwrap_or("").trim().to_string();
    let mut calls = vec![];
    for (n, m) in call_re.captures_iter(text).enumerate() {
        let name = m[1].to_string();
        let props = tools
            .iter()
            .map(|t| t.get("function").unwrap_or(t))
            .find(|f| f["name"] == name.as_str())
            .map(|f| f["parameters"]["properties"].clone())
            .unwrap_or(Value::Null);
        let mut args = Map::new();
        for p in param_re.captures_iter(&m[2]) {
            let key = p[1].to_string();
            let raw = p[2].strip_prefix('\n').unwrap_or(&p[2]);
            let raw = raw.strip_suffix('\n').unwrap_or(raw);
            let ty = props[&key]["type"].as_str().unwrap_or("string");
            let value = if ty == "string" {
                Value::String(raw.to_string())
            } else {
                serde_json::from_str(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string()))
            };
            args.insert(key, value);
        }
        calls.push(ToolCall { id: format!("lfm_{n}_{}", chrono::Local::now().timestamp_micros()), name, arguments: Value::Object(args).to_string() });
    }
    (content, calls)
}

/// Save a data-URL image to a temporary file the daemon can read.
fn image_file(data_url: &str) -> Result<PathBuf> {
    let (meta, b64) = data_url.split_once(',').context("image is not a data URL")?;
    let ext = if meta.contains("jpeg") || meta.contains("jpg") { "jpg" } else { "png" };
    let bytes = base64::engine::general_purpose::STANDARD.decode(b64)?;
    let path = std::env::temp_dir().join(format!("buer-lfm-{}-{}.{ext}", std::process::id(), chrono::Local::now().timestamp_micros()));
    std::fs::write(&path, bytes)?;
    Ok(path)
}

/// Build the daemon request: system prompt with tools, earlier turns as history, the last
/// message as the prompt, and the newest image (LFM3 takes one image per request).
pub fn build_request(messages: &[Message], tools: &[Value], max_tokens: u32) -> Result<(Value, Option<PathBuf>)> {
    let mut system = String::new();
    let mut turns: Vec<(String, String)> = vec![];
    let mut image: Option<String> = None;
    for m in messages {
        match m {
            Message::System { content } => system.push_str(content),
            Message::User { content, images } => {
                if let Some(i) = images.last() {
                    image = Some(i.clone());
                }
                turns.push(("user".into(), content.clone()));
            }
            Message::Assistant { content, tool_calls } => {
                let mut t = content.clone();
                for c in tool_calls {
                    if !t.is_empty() {
                        t.push('\n');
                    }
                    t.push_str(&render_call(c));
                }
                turns.push(("assistant".into(), t));
            }
            Message::Tool { content, images, .. } => {
                if let Some(i) = images.last() {
                    image = Some(i.clone());
                }
                // Consecutive results of parallel calls arrive as one tool turn.
                match turns.last_mut() {
                    Some((role, text)) if role == "tool" => {
                        text.push_str("\n\n");
                        text.push_str(content);
                    }
                    _ => turns.push(("tool".into(), content.clone())),
                }
            }
        }
    }
    if !tools.is_empty() {
        system.push_str("\n\n");
        system.push_str(&tools_block(tools));
        system.push_str("\nTo use a tool, reply with only the tool call. A plain-text reply ends your turn.");
    }
    let (role, prompt) = turns.pop().context("no message to answer")?;
    if role == "assistant" {
        bail!("the last message must come from the user or a tool");
    }
    // The image belongs to the request only when it arrived after the model last spoke.
    let last_assistant = messages.iter().rposition(|m| matches!(m, Message::Assistant { .. }));
    let image_is_new = messages.iter().enumerate().any(|(i, m)| {
        last_assistant.map_or(true, |a| i > a) && matches!(m, Message::User { images, .. } | Message::Tool { images, .. } if !images.is_empty())
    });
    let path = match (&image, image_is_new) {
        (Some(url), true) => Some(image_file(url)?),
        _ => None,
    };
    let history: Vec<Value> = turns.into_iter().map(|(role, content)| json!({"role": role, "content": content})).collect();
    let mut req = json!({
        "method": "generate", "prompt": prompt, "systemPrompt": system, "history": history,
        "maxTokens": max_tokens, "toolResult": role == "tool", "cacheScope": "buer",
    });
    if let Some(p) = &path {
        req["imagePath"] = json!(p.to_string_lossy());
    }
    Ok((req, path))
}

impl Llm for LfmClient {
    fn name(&self) -> String {
        self.cfg.model.clone()
    }

    fn chat(&self, messages: &[Message], tools: &[Value], on: &mut dyn FnMut(crate::llm::Delta)) -> Result<Reply> {
        let (req, image) = build_request(messages, tools, self.cfg.max_tokens.min(4096))?;
        let _lease = crate::models::hold("lfm:")?;
        let result = self.call(&req);
        if let Some(p) = image {
            let _ = std::fs::remove_file(p);
        }
        let v = result?;
        let text = v["generate"]["text"].as_str().unwrap_or("");
        let (content, tool_calls) = parse_reply(text, tools);
        if !content.is_empty() {
            on(crate::llm::Delta::Text(&content));
        }
        let stats = &v["generate"]["stats"];
        Ok(Reply {
            content,
            reasoning: String::new(),
            tool_calls,
            prompt_tokens: stats["promptTokens"].as_u64().unwrap_or(0),
            completion_tokens: stats["generatedTokens"].as_u64().unwrap_or(0),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Vec<Value> {
        vec![json!({"type": "function", "function": {"name": "xlsx_write", "description": "d", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "ops": {"type": "array"}, "n": {"type": "integer"}}}}})]
    }

    #[test]
    fn parses_calls_with_typed_parameters() {
        let text = "<think>plan</think>Sure.\n<tool_call>\n<function=xlsx_write>\n<parameter=path>\na b.xlsx\n</parameter>\n<parameter=ops>\n[{\"op\":\"set\"}]\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>";
        let (content, calls) = parse_reply(text, &tools());
        assert_eq!(content, "Sure.");
        assert_eq!(calls.len(), 1);
        let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args, json!({"path": "a b.xlsx", "ops": [{"op": "set"}], "n": 3}));
    }

    #[test]
    fn round_trips_history() {
        let call = ToolCall { id: "1".into(), name: "xlsx_write".into(), arguments: json!({"path": "x", "n": 2}).to_string() };
        let msgs = vec![
            Message::system("sys"),
            Message::user("go"),
            Message::Assistant { content: String::new(), tool_calls: vec![call.clone()] },
            Message::Tool { tool_call_id: "1".into(), name: "xlsx_write".into(), content: "ok".into(), images: vec![] },
        ];
        let (req, img) = build_request(&msgs, &tools(), 512).unwrap();
        assert!(img.is_none());
        assert_eq!(req["prompt"], "ok");
        assert_eq!(req["toolResult"], true);
        assert!(req["systemPrompt"].as_str().unwrap().contains("<tools>\n{"));
        let hist = req["history"].as_array().unwrap();
        assert_eq!(hist.len(), 2);
        let (_, back) = parse_reply(hist[1]["content"].as_str().unwrap(), &tools());
        assert_eq!(serde_json::from_str::<Value>(&back[0].arguments).unwrap(), json!({"path": "x", "n": 2}));
    }
}
