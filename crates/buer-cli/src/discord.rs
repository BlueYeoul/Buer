//! Discord front end: a gateway client (WebSocket, JSON encoding, API v10) and REST calls.
//!
//! Buer acts only for the user IDs in `discord.allowed_users`. Every channel (or DM) gets its
//! own persistent conversation, worked on by one thread, so messages in a channel are handled
//! in order. Commands the approver considers risky are put to the owner in the channel and
//! wait up to five minutes for `yes` / `no`. Image attachments go to the model; audio
//! attachments (including Discord voice messages) are transcribed with Whisper, and the reply
//! to a voice message also comes back as a voice message.

use crate::voice::{strip_markdown, Voice};
use crate::{runtime, Config};
use anyhow::{bail, Context, Result};
use base64::Engine;
use buer_agent::agent::Agent;
use buer_agent::llm::Message;
use buer_agent::tools::{self, arg_opt_str, arg_str, Approver, Cx, Event, Tool, ToolOutput};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Read;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{Message as WsMessage, WebSocket};

/// GUILDS, GUILD_MESSAGES, DIRECT_MESSAGES, MESSAGE_CONTENT (privileged: enable it for the bot).
pub const INTENTS: u64 = (1 << 0) | (1 << 9) | (1 << 12) | (1 << 15);
/// View Channels, Send Messages, Attach Files, Read Message History.
pub const PERMISSIONS: u64 = 1024 | 2048 | 32768 | 65536;
const MAX_UPLOAD: u64 = 10 * 1024 * 1024;

const PROMPT: &str = "You are talking with your owner through Discord. Keep replies short and in Discord markdown (under about 1500 characters unless asked for more). To deliver a file you made, call `send_file`. Risky commands are put to the owner for approval in the chat; ask before anything irreversible or that sends something on their behalf.";

/// Who owns the application: the team owner for a team application.
pub fn owner_id(app: &Value) -> Option<String> {
    app["team"]["owner_user_id"].as_str().or_else(|| app["owner"]["id"].as_str()).filter(|s| !s.is_empty()).map(String::from)
}

/// Whether the Message Content intent is on (GATEWAY_MESSAGE_CONTENT or its _LIMITED variant).
pub fn has_message_content(app: &Value) -> bool {
    app["flags"].as_u64().unwrap_or(0) & ((1 << 18) | (1 << 19)) != 0
}

pub fn invite_url(bot_id: &str) -> String {
    format!("https://discord.com/oauth2/authorize?client_id={bot_id}&scope=bot&permissions={PERMISSIONS}")
}

/// The pid of a bot started in the background by `buer discord start`, if it still runs.
pub fn bot_pid(cfg: &Config) -> Option<i32> {
    let pid: i32 = std::fs::read_to_string(cfg.home.join("discord.pid")).ok()?.trim().parse().ok()?;
    (pid > 0 && unsafe { libc::kill(pid, 0) } == 0).then_some(pid)
}

pub fn token_path(cfg: &Config) -> PathBuf {
    cfg.home.join("discord_token")
}

/// The bot token from BUER_DISCORD_TOKEN or `<home>/discord_token`.
pub fn token(cfg: &Config) -> Result<String> {
    if let Ok(t) = std::env::var("BUER_DISCORD_TOKEN") {
        if !t.trim().is_empty() {
            return Ok(t.trim().to_string());
        }
    }
    let p = token_path(cfg);
    let t = std::fs::read_to_string(&p).with_context(|| format!("no Discord token: set BUER_DISCORD_TOKEN or run `buer discord token` (reads {})", p.display()))?;
    use std::os::unix::fs::PermissionsExt;
    if let Ok(m) = std::fs::metadata(&p) {
        if m.permissions().mode() & 0o077 != 0 {
            let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600));
        }
    }
    Ok(t.trim().to_string())
}

fn api_base() -> String {
    std::env::var("BUER_DISCORD_API").unwrap_or_else(|_| "https://discord.com/api/v10".into()).trim_end_matches('/').to_string()
}

fn gateway_url() -> String {
    std::env::var("BUER_DISCORD_GATEWAY").unwrap_or_else(|_| "wss://gateway.discord.gg".into()).trim_end_matches('/').to_string()
}

pub struct Rest {
    api: String,
    auth: String,
    agent: ureq::Agent,
}

impl Rest {
    pub fn new(token: &str) -> Rest {
        let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(10)).timeout(Duration::from_secs(120)).build();
        Rest { api: api_base(), auth: format!("Bot {token}"), agent }
    }

    fn request(&self, method: &str, path: &str) -> ureq::Request {
        self.agent
            .request(method, &format!("{}{path}", self.api))
            .set("Authorization", &self.auth)
            .set("User-Agent", "DiscordBot (https://localhost/buer, 0.1)")
    }

    /// A JSON request, retried when Discord rate-limits it.
    fn call(&self, method: &str, path: &str, body: Option<&Value>) -> Result<Value> {
        for _ in 0..4 {
            let req = self.request(method, path);
            let res = match body {
                Some(b) => req.send_json(b),
                None => req.call(),
            };
            match res {
                Ok(r) => {
                    let text = r.into_string().unwrap_or_default();
                    return Ok(if text.trim().is_empty() { Value::Null } else { serde_json::from_str(&text).unwrap_or(Value::Null) });
                }
                Err(ureq::Error::Status(429, r)) => {
                    let v: Value = r.into_json().unwrap_or(Value::Null);
                    let wait = v["retry_after"].as_f64().unwrap_or(1.0).clamp(0.05, 30.0);
                    std::thread::sleep(Duration::from_secs_f64(wait));
                }
                Err(ureq::Error::Status(code, r)) => bail!("Discord {method} {path}: HTTP {code} {}", r.into_string().unwrap_or_default().chars().take(300).collect::<String>()),
                Err(e) => return Err(e).with_context(|| format!("Discord {method} {path}")),
            }
        }
        bail!("Discord {method} {path}: still rate limited")
    }

    pub fn me(&self) -> Result<Value> {
        self.call("GET", "/users/@me", None)
    }

    /// The bot's application: its owner and flags (intents).
    pub fn application(&self) -> Result<Value> {
        self.call("GET", "/oauth2/applications/@me", None)
    }

    /// Send text, split into messages under Discord's 2000-character limit.
    pub fn send(&self, channel: &str, text: &str) -> Result<()> {
        for part in split_message(text, 1900) {
            self.call("POST", &format!("/channels/{channel}/messages"), Some(&json!({"content": part, "allowed_mentions": {"parse": []}})))?;
        }
        Ok(())
    }

    pub fn typing(&self, channel: &str) {
        let _ = self.call("POST", &format!("/channels/{channel}/typing"), None);
    }

    /// Upload a file. A voice message carries its duration and waveform and no text.
    pub fn upload(&self, channel: &str, path: &Path, text: Option<&str>, voice: Option<(f32, String)>) -> Result<()> {
        let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        if data.len() as u64 > MAX_UPLOAD {
            bail!("{} is {:.1} MB; Discord bots may upload at most {} MB", path.display(), data.len() as f64 / 1e6, MAX_UPLOAD / 1024 / 1024);
        }
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or("file".into());
        let mut attachment = json!({"id": 0, "filename": name});
        let mut payload = json!({"allowed_mentions": {"parse": []}});
        if let Some((secs, waveform)) = voice {
            attachment["duration_secs"] = json!(secs);
            attachment["waveform"] = json!(waveform);
            payload["flags"] = json!(1 << 13);
        } else if let Some(t) = text {
            payload["content"] = json!(t.chars().take(1900).collect::<String>());
        }
        payload["attachments"] = json!([attachment]);
        let boundary = format!("buer{:x}", chrono::Local::now().timestamp_nanos_opt().unwrap_or(0));
        let mut body = Vec::new();
        body.extend(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"payload_json\"\r\nContent-Type: application/json\r\n\r\n{payload}\r\n").bytes());
        body.extend(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"files[0]\"; filename=\"{}\"\r\nContent-Type: {}\r\n\r\n", name.replace('"', "_"), mime(&name)).bytes());
        body.extend(&data);
        body.extend(format!("\r\n--{boundary}--\r\n").bytes());
        for _ in 0..4 {
            let r = self.request("POST", &format!("/channels/{channel}/messages")).set("Content-Type", &format!("multipart/form-data; boundary={boundary}")).send_bytes(&body);
            match r {
                Ok(_) => return Ok(()),
                Err(ureq::Error::Status(429, r)) => {
                    let v: Value = r.into_json().unwrap_or(Value::Null);
                    std::thread::sleep(Duration::from_secs_f64(v["retry_after"].as_f64().unwrap_or(1.0).clamp(0.05, 30.0)));
                }
                Err(ureq::Error::Status(code, r)) => bail!("upload: HTTP {code} {}", r.into_string().unwrap_or_default().chars().take(300).collect::<String>()),
                Err(e) => return Err(e.into()),
            }
        }
        bail!("upload: still rate limited")
    }

    /// Download an attachment. Only Discord's CDN (or the configured API host, for tests).
    pub fn download(&self, url: &str, limit: u64) -> Result<Vec<u8>> {
        let host_ok = ["https://cdn.discordapp.com/", "https://media.discordapp.net/"].iter().any(|p| url.starts_with(p))
            || url.starts_with(&format!("{}/", self.api.split("/api").next().unwrap_or(&self.api)));
        if !host_ok {
            bail!("refusing to download from {url}");
        }
        let r = self.agent.get(url).call()?;
        let mut buf = Vec::new();
        r.into_reader().take(limit + 1).read_to_end(&mut buf)?;
        if buf.len() as u64 > limit {
            bail!("attachment larger than {} MB", limit / 1024 / 1024);
        }
        Ok(buf)
    }
}

fn mime(name: &str) -> &'static str {
    match name.rsplit('.').next().unwrap_or("").to_lowercase().as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "ogg" | "opus" => "audio/ogg",
        "wav" => "audio/wav",
        "txt" | "md" | "csv" | "log" => "text/plain",
        "json" => "application/json",
        "pdf" => "application/pdf",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        _ => "application/octet-stream",
    }
}

/// Split at line breaks (or hard-wrap long lines), keeping code fences balanced per part.
/// `/free` → Some(true), `/unfree` → Some(false) (also with `!`, any case).
fn free_command(text: &str) -> Option<bool> {
    match text.trim().to_lowercase().as_str() {
        "/free" | "!free" => Some(true),
        "/unfree" | "!unfree" => Some(false),
        _ => None,
    }
}

/// What an image job will draw, for the channel: the model and size, then the prompt (and
/// what to avoid) as Markdown block quotes.
fn image_prompt_message(args: &str) -> Option<String> {
    let v: Value = serde_json::from_str(args).ok()?;
    let prompt = v["prompt"].as_str().filter(|p| !p.trim().is_empty())?;
    let quote = |t: &str| -> String {
        let t: String = t.chars().take(1500).collect();
        t.lines().map(|l| format!("> {l}")).collect::<Vec<_>>().join("\n")
    };
    let editing = v["images"].as_array().is_some_and(|l| !l.is_empty());
    let mut head = if editing { "🖌️ 이 프롬프트로 고칠게요".to_string() } else { "🎨 이 프롬프트로 그릴게요".to_string() };
    let mut meta = vec![];
    if let Some(m) = v["model"].as_str() {
        meta.push(format!("**{m}**"));
    }
    if let (Some(w), Some(h)) = (v["width"].as_u64(), v["height"].as_u64()) {
        meta.push(format!("{w}×{h}"));
    }
    if let Some(s) = v["seed"].as_u64() {
        meta.push(format!("seed {s}"));
    }
    if !meta.is_empty() {
        head.push_str(&format!(" ({})", meta.join(" · ")));
    }
    let mut msg = format!("{head}\n{}", quote(prompt));
    if let Some(n) = v["negative"].as_str().filter(|n| !n.trim().is_empty()) {
        msg.push_str(&format!("\n제외:\n{}", quote(n)));
    }
    Some(msg)
}

/// `49초`, `1분 10초`.
fn korean_dur(s: u64) -> String {
    match (s / 60, s % 60) {
        (0, s) => format!("{s}초"),
        (m, 0) => format!("{m}분"),
        (m, s) => format!("{m}분 {s}초"),
    }
}

pub fn split_message(text: &str, max: usize) -> Vec<String> {
    let text = if text.trim().is_empty() { "(no reply)" } else { text };
    let mut parts = vec![];
    let mut cur = String::new();
    let mut fence = false;
    for line in text.split_inclusive('\n') {
        let mut line = line.to_string();
        loop {
            let room = max.saturating_sub(cur.chars().count() + if fence { 4 } else { 0 });
            if line.chars().count() <= room {
                cur.push_str(&line);
                break;
            }
            if !cur.is_empty() {
                if fence {
                    cur.push_str("\n```");
                }
                parts.push(std::mem::take(&mut cur));
                if fence {
                    cur.push_str("```\n");
                }
                continue;
            }
            let head: String = line.chars().take(room.max(1)).collect();
            line = line.chars().skip(head.chars().count()).collect();
            cur.push_str(&head);
            parts.push(std::mem::take(&mut cur));
        }
        if line.trim_start().starts_with("```") {
            fence = !fence;
        }
    }
    if !cur.trim().is_empty() {
        parts.push(cur);
    }
    parts
}

struct Bot {
    cfg: Config,
    rest: Arc<Rest>,
    bot_id: String,
    voice: Arc<Voice>,
    /// Channel → the approval prompt waiting for an answer (approvals in a channel are serial).
    pending: Mutex<HashMap<String, Sender<String>>>,
    workers: Mutex<HashMap<String, Worker>>,
    /// Guild channels answered without a mention (`/free` there, or `buer discord free`).
    free: Mutex<Vec<String>>,
    refused: Mutex<HashMap<String, Instant>>,
}

struct Job {
    text: String,
    attachments: Vec<Value>,
}

impl Job {
    /// Fold a later message into this one (texts in order, all attachments).
    fn merge(&mut self, more: Job) {
        if !more.text.trim().is_empty() {
            if !self.text.trim().is_empty() {
                self.text.push_str("\n\n");
            }
            self.text.push_str(&more.text);
        }
        self.attachments.extend(more.attachments);
    }
}

/// A channel's conversation thread. A message that arrives while it is answering stops the
/// turn (`stop`) and is answered together with what came before, in one reply.
struct Worker {
    tx: Sender<Job>,
    busy: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
}

/// Opens the turn that continues an interrupted one.
const MORE: &str = "(While you were working on the request above, the user sent the message below. Your work so far is kept: continue from it, take this into account, and give one answer that covers everything.)";

enum End {
    Reconnect,
}

struct Resume {
    session_id: String,
    url: String,
    seq: Option<u64>,
}

pub fn run_bot(cfg: Config) -> Result<()> {
    if cfg.discord.allowed_users.is_empty() {
        bail!("no owner configured: run `buer discord allow <your Discord user ID>` first (Buer only acts for allowed users)");
    }
    // One bot per home: a second copy would answer every message twice.
    if let Some(pid) = bot_pid(&cfg).filter(|p| *p as u32 != std::process::id()) {
        bail!("another Buer Discord bot already runs (pid {pid}); `buer discord stop` stops it");
    }
    std::fs::write(cfg.home.join("discord.pid"), std::process::id().to_string())?;
    let token = token(&cfg)?;
    let rest = Arc::new(Rest::new(&token));
    let me = rest.me().context("check the bot token")?;
    let bot_id = me["id"].as_str().context("bot id")?.to_string();
    eprintln!("buer discord: logged in as {} ({bot_id}); owners {:?}", me["username"].as_str().unwrap_or("?"), cfg.discord.allowed_users);
    let cfg_free = cfg.discord.free_channels.clone();
    let bot = Arc::new(Bot { voice: Voice::new(cfg.clone()), cfg, rest, bot_id, pending: Mutex::default(), workers: Mutex::default(), free: Mutex::new(cfg_free), refused: Mutex::default() });
    let mut resume: Option<Resume> = None;
    let mut backoff = 1u64;
    loop {
        let started = Instant::now();
        match session(&bot, &token, &mut resume) {
            Ok(End::Reconnect) => {}
            Err(e) => {
                let msg = format!("{e:#}");
                if msg.contains("4004") || msg.contains("4014") || msg.contains("4013") || msg.contains("4012") || msg.contains("4011") || msg.contains("4010") {
                    return Err(e);
                }
                eprintln!("buer discord: {msg}; reconnecting in {backoff}s");
                std::thread::sleep(Duration::from_secs(backoff));
            }
        }
        backoff = if started.elapsed() > Duration::from_secs(60) { 1 } else { (backoff * 2).min(60) };
    }
}

fn set_timeout(ws: &mut WebSocket<MaybeTlsStream<TcpStream>>, d: Duration) {
    match ws.get_mut() {
        MaybeTlsStream::Plain(s) => {
            let _ = s.set_read_timeout(Some(d));
        }
        MaybeTlsStream::Rustls(s) => {
            let _ = s.get_ref().set_read_timeout(Some(d));
        }
        _ => {}
    }
}

fn send_ws(ws: &mut WebSocket<MaybeTlsStream<TcpStream>>, v: Value) -> Result<()> {
    ws.send(WsMessage::Text(v.to_string().into()))?;
    Ok(())
}

fn session(bot: &Arc<Bot>, token: &str, resume: &mut Option<Resume>) -> Result<End> {
    let base = resume.as_ref().map(|r| r.url.clone()).unwrap_or_else(gateway_url);
    let (mut ws, _) = tungstenite::connect(format!("{}/?v=10&encoding=json", base.trim_end_matches('/'))).context("connect to the Discord gateway")?;
    set_timeout(&mut ws, Duration::from_millis(250));
    let mut interval = None;
    let deadline = Instant::now() + Duration::from_secs(20);
    while interval.is_none() {
        if Instant::now() > deadline {
            bail!("no Hello from the gateway");
        }
        match ws.read() {
            Ok(WsMessage::Text(t)) => {
                let v: Value = serde_json::from_str(&t)?;
                if v["op"] == 10 {
                    interval = v["d"]["heartbeat_interval"].as_u64();
                }
            }
            Ok(_) => {}
            Err(tungstenite::Error::Io(e)) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {}
            Err(e) => return Err(e.into()),
        }
    }
    let interval = Duration::from_millis(interval.unwrap_or(41_250));
    match resume.as_ref() {
        Some(r) => send_ws(&mut ws, json!({"op": 6, "d": {"token": token, "session_id": r.session_id, "seq": r.seq}}))?,
        None => send_ws(
            &mut ws,
            json!({"op": 2, "d": {"token": token, "intents": INTENTS, "properties": {"os": "macos", "browser": "buer", "device": "buer"}}}),
        )?,
    }
    // First heartbeat after a random fraction of the interval, as the gateway asks.
    let jitter = Duration::from_millis((chrono::Local::now().timestamp_subsec_millis() as u64 * interval.as_millis() as u64) / 1000);
    let mut next_beat = Instant::now() + jitter;
    let mut awaiting_ack = false;
    let mut seq: Option<u64> = resume.as_ref().and_then(|r| r.seq);
    loop {
        if Instant::now() >= next_beat {
            if awaiting_ack {
                // No ACK for the last heartbeat: the connection is a zombie.
                let _ = ws.close(None);
                return Ok(End::Reconnect);
            }
            send_ws(&mut ws, json!({"op": 1, "d": seq}))?;
            awaiting_ack = true;
            next_beat = Instant::now() + interval;
        }
        let msg = match ws.read() {
            Ok(m) => m,
            Err(tungstenite::Error::Io(e)) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => continue,
            Err(tungstenite::Error::ConnectionClosed | tungstenite::Error::AlreadyClosed) => return Ok(End::Reconnect),
            Err(e) => return Err(e.into()),
        };
        let text = match msg {
            WsMessage::Text(t) => t.to_string(),
            WsMessage::Close(frame) => {
                let code = frame.as_ref().map(|f| u16::from(f.code)).unwrap_or(1000);
                let reason = frame.map(|f| f.reason.to_string()).unwrap_or_default();
                match code {
                    4004 => bail!("gateway closed 4004: the bot token was rejected"),
                    4014 => bail!("gateway closed 4014: enable the Message Content intent for the bot in the Developer Portal (Bot → Privileged Gateway Intents)"),
                    4010..=4013 => bail!("gateway closed {code}: {reason}"),
                    4007 | 4009 => *resume = None,
                    _ => {}
                }
                return Ok(End::Reconnect);
            }
            _ => continue,
        };
        let v: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if let Some(s) = v["s"].as_u64() {
            seq = Some(s);
            if let Some(r) = resume.as_mut() {
                r.seq = seq;
            }
        }
        match v["op"].as_u64() {
            Some(0) => match v["t"].as_str() {
                Some("READY") => {
                    let d = &v["d"];
                    *resume = Some(Resume {
                        session_id: d["session_id"].as_str().unwrap_or_default().to_string(),
                        url: d["resume_gateway_url"].as_str().map(String::from).unwrap_or_else(gateway_url),
                        seq,
                    });
                    eprintln!("buer discord: ready");
                }
                Some("RESUMED") => eprintln!("buer discord: resumed"),
                Some("MESSAGE_CREATE") => {
                    let b = bot.clone();
                    let d = v["d"].clone();
                    // Never block the gateway loop (heartbeats) on REST or agent work.
                    std::thread::spawn(move || b.on_message(&d));
                }
                _ => {}
            },
            Some(1) => {
                send_ws(&mut ws, json!({"op": 1, "d": seq}))?;
            }
            Some(7) => {
                let _ = ws.close(None);
                return Ok(End::Reconnect);
            }
            Some(9) => {
                if v["d"] != json!(true) {
                    *resume = None;
                }
                std::thread::sleep(Duration::from_millis(1500));
                let _ = ws.close(None);
                return Ok(End::Reconnect);
            }
            Some(11) => awaiting_ack = false,
            _ => {}
        }
    }
}

fn yes(answer: &str) -> bool {
    matches!(answer.trim().trim_matches(|c: char| c == '.' || c == '!').to_lowercase().as_str(), "y" | "yes" | "ok" | "ㅇ" | "ㅇㅇ" | "응" | "네" | "예" | "허용" | "승인")
}

impl Bot {
    fn on_message(self: &Arc<Self>, d: &Value) {
        let author = d["author"]["id"].as_str().unwrap_or_default();
        if d["author"]["bot"] == json!(true) || author == self.bot_id || author.is_empty() {
            return;
        }
        let Some(channel) = d["channel_id"].as_str() else { return };
        let dm = d["guild_id"].is_null();
        let mentioned = d["mentions"].as_array().is_some_and(|m| m.iter().any(|u| u["id"].as_str() == Some(&self.bot_id)));
        let free = self.free.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|c| c == channel);
        if !(dm || mentioned || free) {
            return;
        }
        if !self.cfg.discord.allowed_users.iter().any(|u| u == author) {
            let mut refused = self.refused.lock().unwrap_or_else(|e| e.into_inner());
            let fresh = refused.get(author).is_none_or(|t| t.elapsed() > Duration::from_secs(3600));
            if fresh {
                refused.insert(author.to_string(), Instant::now());
                let _ = self.rest.send(channel, "이 봇은 소유자의 요청만 처리합니다. (Buer only takes instructions from its owner.)");
            }
            return;
        }
        let text = d["content"].as_str().unwrap_or_default().replace(&format!("<@{}>", self.bot_id), "").replace(&format!("<@!{}>", self.bot_id), "").trim().to_string();
        // `/free` or `/unfree` in a channel: answer it without mentions, or only with them.
        if let Some(add) = free_command(&text) {
            let msg = if dm {
                "DM에서는 원래 태그 없이 답해요.".to_string()
            } else {
                match crate::edit_discord_config(&self.cfg, |d| crate::list_edit(d, "free_channels", channel, add)) {
                    Ok(()) => {
                        let mut f = self.free.lock().unwrap_or_else(|e| e.into_inner());
                        f.retain(|c| c != channel);
                        if add {
                            f.push(channel.to_string());
                        }
                        if add { "이제 이 채널에서는 태그 없이 모든 메시지에 답할게요. (되돌리기: `@봇 /unfree`)" } else { "이제 이 채널에서는 태그한 메시지에만 답할게요." }.to_string()
                    }
                    Err(e) => format!("⚠️ 설정을 저장하지 못했어요: {e:#}"),
                }
            };
            let _ = self.rest.send(channel, &msg);
            return;
        }
        // An answer to a waiting approval prompt.
        if let Some(tx) = self.pending.lock().unwrap_or_else(|e| e.into_inner()).remove(channel) {
            let _ = tx.send(text);
            return;
        }
        let attachments = d["attachments"].as_array().cloned().unwrap_or_default();
        if text.is_empty() && attachments.is_empty() {
            return;
        }
        let job = Job { text, attachments };
        let mut workers = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        let w = workers.entry(channel.to_string()).or_insert_with(|| {
            let (tx, rx) = channel_pair();
            let (busy, stop) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
            let (bot, ch, b2, s2) = (self.clone(), channel.to_string(), busy.clone(), stop.clone());
            std::thread::Builder::new().name(format!("discord-{ch}")).spawn(move || bot.worker(&ch, rx, b2, s2)).expect("spawn worker");
            Worker { tx, busy, stop }
        });
        if w.tx.send(job).is_err() {
            workers.remove(channel);
        } else if w.busy.load(Ordering::SeqCst) {
            // Mid-answer: stop it; the worker picks this message up with the earlier one.
            w.stop.store(true, Ordering::SeqCst);
        }
    }

    fn worker(self: Arc<Self>, channel: &str, rx: Receiver<Job>, busy: Arc<AtomicBool>, stop: Arc<AtomicBool>) {
        let session_file = self.cfg.home.join("sessions").join(format!("discord-{channel}.json"));
        let new_agent = |bot: &Arc<Bot>| -> Agent {
            let approver: Arc<dyn Approver> = Arc::new(DiscordApprover { bot: bot.clone(), channel: channel.to_string(), one_at_a_time: Mutex::new(()) });
            let log = Arc::new(Mutex::new(Vec::<String>::new()));
            let l2 = log.clone();
            // Image jobs take a minute or more: say when the model is loading and, once the
            // first steps give a pace, how long the image will take.
            let said = Arc::new(Mutex::new(String::new()));
            let (rest, ch) = (bot.rest.clone(), channel.to_string());
            let sink: tools::EventSink = Arc::new(move |_: &str, e: Event| match e {
                Event::ToolStart { name, args } => {
                    said.lock().unwrap_or_else(|e| e.into_inner()).clear();
                    if name == "generate_image" {
                        if let Some(text) = image_prompt_message(&args) {
                            let _ = rest.send(&ch, &text);
                        }
                    }
                    l2.lock().unwrap_or_else(|e| e.into_inner()).push(name);
                }
                Event::ToolStatus(v) => {
                    let mut said = said.lock().unwrap_or_else(|e| e.into_inner());
                    let model = v["model"].as_str().unwrap_or("이미지 모델");
                    let msg = match v["phase"].as_str().unwrap_or("") {
                        "starting" | "loading" if said.is_empty() => Some(("load", format!("⏳ {model} 모델을 불러오는 중이에요 (보통 30초 안팎)."))),
                        "denoise" if !said.contains("gen") && v["step"].as_u64().unwrap_or(0) >= 2 => v["eta"].as_f64().map(|eta| {
                            let steps = v["steps"].as_u64().unwrap_or(0);
                            ("gen", format!("🎨 {model}로 그리는 중 · {steps}스텝 · 약 {} 남았어요.", korean_dur(eta.round() as u64)))
                        }),
                        _ => None,
                    };
                    if let Some((key, text)) = msg {
                        said.push_str(key);
                        let _ = rest.send(&ch, &text);
                    }
                }
                _ => {}
            });
            let rt = runtime(bot.cfg.clone(), bot.cfg.workspace.clone(), approver, sink, false, Some(bot.voice.clone()));
            let (rest, ch) = (bot.rest.clone(), channel.to_string());
            rt.extra_tools.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::new(move || vec![Arc::new(SendFile { rest: rest.clone(), channel: ch.clone() }) as Arc<dyn Tool>]));
            Agent::main(rt, PROMPT)
        };
        let mut agent = new_agent(&self);
        if session_file.exists() {
            if let Err(e) = agent.load_session(&session_file) {
                eprintln!("buer discord: could not resume {channel}: {e:#}");
            }
        }
        let mut continuing = false;
        while let Ok(mut job) = rx.recv() {
            // Messages that piled up are one turn. Taking them and marking the turn busy happen
            // under the lock `on_message` holds while it queues a message and checks `busy`, so a
            // message that is part of this turn never stops it.
            {
                let _workers = self.workers.lock().unwrap_or_else(|e| e.into_inner());
                while let Ok(more) = rx.try_recv() {
                    job.merge(more);
                }
                stop.store(false, Ordering::SeqCst);
                busy.store(true, Ordering::SeqCst);
            }
            if matches!(job.text.as_str(), "/new" | "!new" | "/reset" | "!reset") {
                busy.store(false, Ordering::SeqCst);
                agent = new_agent(&self);
                continuing = false;
                let _ = std::fs::remove_file(&session_file);
                let _ = self.rest.send(channel, "새 대화를 시작합니다.");
                continue;
            }
            if continuing {
                job.text = format!("{MORE}\n\n{}", job.text);
            }
            let done = Arc::new(AtomicBool::new(false));
            let typing = {
                let (rest, ch, done) = (self.rest.clone(), channel.to_string(), done.clone());
                std::thread::spawn(move || {
                    while !done.load(Ordering::Relaxed) {
                        rest.typing(&ch);
                        for _ in 0..40 {
                            if done.load(Ordering::Relaxed) {
                                return;
                            }
                            std::thread::sleep(Duration::from_millis(200));
                        }
                    }
                })
            };
            let (input, spoken) = self.prepare(&job);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| buer_agent::interrupt::scoped(Some(stop.clone()), || agent.run(input))));
            busy.store(false, Ordering::SeqCst);
            done.store(true, Ordering::Relaxed);
            let _ = typing.join();
            // Stopped by a newer message: no reply now; the next turn answers both.
            continuing = matches!(&result, Ok(Err(e)) if buer_agent::interrupt::is(e));
            if continuing {
                if let Err(e) = agent.save_session(&session_file) {
                    eprintln!("buer discord: save session: {e:#}");
                }
                continue;
            }
            let reply = match result {
                Ok(Ok((text, _))) => text,
                Ok(Err(e)) => format!("⚠️ 오류: {e:#}"),
                Err(_) => "⚠️ 내부 오류로 이 요청을 끝내지 못했습니다.".into(),
            };
            if let Err(e) = self.rest.send(channel, &reply) {
                eprintln!("buer discord: send failed: {e:#}");
            }
            if spoken {
                if let Err(e) = self.voice_reply(channel, &reply) {
                    eprintln!("buer discord: voice reply failed: {e:#}");
                }
            }
            if let Err(e) = agent.save_session(&session_file) {
                eprintln!("buer discord: save session: {e:#}");
            }
        }
    }

    /// The user turn: text plus images (also saved, with their paths in the text), and
    /// transcripts of audio attachments.
    fn prepare(&self, job: &Job) -> (Message, bool) {
        let mut text = job.text.clone();
        let mut images = vec![];
        let mut spoken = false;
        let dir = std::env::temp_dir().join(format!("buer-discord-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        for a in &job.attachments {
            let (Some(url), Some(name)) = (a["url"].as_str(), a["filename"].as_str()) else { continue };
            let ctype = a["content_type"].as_str().unwrap_or(mime(name));
            let size = a["size"].as_u64().unwrap_or(0);
            if ctype.starts_with("image/") && size <= 8 * 1024 * 1024 {
                match self.rest.download(url, 8 * 1024 * 1024) {
                    Ok(b) => {
                        // Also on disk, so the agent can edit it (generate_image `images`).
                        let dest = self.cfg.workspace.join("discord").join(format!("{}-{}", chrono::Local::now().format("%Y%m%d-%H%M%S"), safe_name(name)));
                        let _ = std::fs::create_dir_all(dest.parent().unwrap());
                        if std::fs::write(&dest, &b).is_ok() {
                            text.push_str(&format!("\n[image {name} saved to {}]", dest.display()));
                        }
                        images.push(format!("data:{};base64,{}", ctype.split(';').next().unwrap_or("image/png"), base64::engine::general_purpose::STANDARD.encode(b)));
                    }
                    Err(e) => text.push_str(&format!("\n[attachment {name} could not be downloaded: {e}]")),
                }
            } else if ctype.starts_with("audio/") || name.ends_with(".ogg") || name.ends_with(".wav") {
                match self.transcribe(url, name, &dir) {
                    Ok(t) => {
                        spoken = true;
                        text.push_str(&format!("{}{}", if text.is_empty() { "" } else { "\n" }, t));
                    }
                    Err(e) => text.push_str(&format!("\n[voice attachment {name} could not be transcribed: {e:#}]")),
                }
            } else if size <= MAX_UPLOAD {
                // Other files land in the workspace for the agent to read.
                match self.rest.download(url, MAX_UPLOAD) {
                    Ok(b) => {
                        let dest = self.cfg.workspace.join("discord").join(safe_name(name));
                        let _ = std::fs::create_dir_all(dest.parent().unwrap());
                        match std::fs::write(&dest, b) {
                            Ok(()) => text.push_str(&format!("\n[attached file saved to {}]", dest.display())),
                            Err(e) => text.push_str(&format!("\n[attached file {name} could not be saved: {e}]")),
                        }
                    }
                    Err(e) => text.push_str(&format!("\n[attachment {name} could not be downloaded: {e}]")),
                }
            }
        }
        (Message::User { content: if text.trim().is_empty() { "(attachment)".into() } else { text }, images }, spoken)
    }

    fn transcribe(&self, url: &str, name: &str, dir: &Path) -> Result<String> {
        let bytes = self.rest.download(url, 25 * 1024 * 1024)?;
        let src = dir.join(format!("in-{}-{}", chrono::Local::now().timestamp_micros(), name.replace('/', "_")));
        std::fs::write(&src, bytes)?;
        let wav = src.with_extension("wav");
        // CoreAudio decodes Ogg/Opus (Discord voice messages), MP3, AAC, WAV …
        let st = std::process::Command::new("afconvert").args(["-f", "WAVE", "-d", "LEF32@16000", "-c", "1"]).arg(&src).arg(&wav).output()?;
        let _ = std::fs::remove_file(&src);
        if !st.status.success() {
            bail!("afconvert: {}", String::from_utf8_lossy(&st.stderr).trim());
        }
        let t = self.voice.transcribe_file(&wav, self.cfg.voice.language.as_deref());
        let _ = std::fs::remove_file(&wav);
        Ok(t?.text)
    }

    /// Speak the reply and post it as a Discord voice message (Ogg/Opus with a waveform).
    fn voice_reply(&self, channel: &str, text: &str) -> Result<()> {
        let plain = strip_markdown(text);
        let plain: String = plain.chars().take(600).collect();
        if plain.trim().is_empty() {
            return Ok(());
        }
        let speech = self.voice.synthesize(&plain, None, None)?;
        let dir = std::env::temp_dir();
        let stem = format!("buer-voice-{}", chrono::Local::now().timestamp_micros());
        let wav = dir.join(format!("{stem}.wav"));
        let caf = dir.join(format!("{stem}.caf"));
        let ogg = dir.join(format!("{stem}.ogg"));
        buer_voice::wav::write_wav(&wav, &speech.samples, speech.sample_rate)?;
        // CoreAudio encodes Opus into CAF; Buer re-muxes the packets into Ogg for Discord.
        let st = std::process::Command::new("afconvert").args(["-f", "caff", "-d", "opus", "-b", "32000"]).arg(&wav).arg(&caf).output()?;
        let _ = std::fs::remove_file(&wav);
        if !st.status.success() {
            bail!("afconvert: {}", String::from_utf8_lossy(&st.stderr).trim());
        }
        let muxed = buer_voice::ogg::caf_opus_to_ogg(&std::fs::read(&caf)?);
        let _ = std::fs::remove_file(&caf);
        std::fs::write(&ogg, muxed?)?;
        let secs = speech.samples.len() as f32 / speech.sample_rate as f32;
        let r = self.rest.upload(channel, &ogg, None, Some((secs, waveform(&speech.samples))));
        let _ = std::fs::remove_file(&ogg);
        r
    }
}

fn channel_pair() -> (Sender<Job>, Receiver<Job>) {
    channel()
}

/// Discord's voice-message waveform: up to 256 bytes of loudness, base64-encoded.
pub fn waveform(samples: &[f32]) -> String {
    let n = 64usize.min(samples.len().max(1));
    let chunk = samples.len().div_ceil(n).max(1);
    let peaks: Vec<f32> = samples.chunks(chunk).map(|c| c.iter().fold(0f32, |m, v| m.max(v.abs()))).collect();
    let top = peaks.iter().cloned().fold(1e-6, f32::max);
    let bytes: Vec<u8> = peaks.iter().map(|p| ((p / top) * 255.0).round() as u8).collect();
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

struct DiscordApprover {
    bot: Arc<Bot>,
    channel: String,
    one_at_a_time: Mutex<()>,
}

impl Approver for DiscordApprover {
    fn approve(&self, action: &str, detail: &str) -> bool {
        let _turn = self.one_at_a_time.lock().unwrap_or_else(|e| e.into_inner());
        let (tx, rx) = channel();
        self.bot.pending.lock().unwrap_or_else(|e| e.into_inner()).insert(self.channel.clone(), tx);
        let detail: String = detail.chars().take(1500).collect();
        let asked = self.bot.rest.send(&self.channel, &format!("⚠️ **승인 요청** — {action}\n```\n{}\n```\n`yes` 또는 `no` 로 답해 주세요. (5분 안에 답이 없으면 거절합니다)", detail.replace("```", "'''")));
        let answer = if asked.is_ok() { rx.recv_timeout(Duration::from_secs(300)).ok() } else { None };
        // Free the slot if nobody answered (timeout or failed send).
        self.bot.pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.channel);
        let ok = answer.as_deref().is_some_and(yes);
        let _ = self.bot.rest.send(&self.channel, if ok { "✅ 승인됨" } else { "⛔ 거절됨" });
        ok
    }
}

/// `send_file`: upload a file from the computer to the current Discord conversation.
struct SendFile {
    rest: Arc<Rest>,
    channel: String,
}

impl Tool for SendFile {
    fn name(&self) -> &str {
        "send_file"
    }
    fn description(&self) -> String {
        "Upload a file (spreadsheet, image, document, audio …, up to 10 MB) to the current Discord conversation, with an optional short message.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"path": {"type": "string"}, "message": {"type": "string"}}, "required": ["path"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let path = cx.resolve(arg_str(args, "path")?);
        if !path.is_file() {
            bail!("{} is not a file", path.display());
        }
        self.rest.upload(&self.channel, &path, arg_opt_str(args, "message"), None)?;
        Ok(ToolOutput::text(format!("Sent {} to the Discord conversation.", path.display())))
    }
}

/// Post a scheduled job's result to the configured notify channel, if any.
pub fn notify(cfg: &Config, title: &str, text: &str) -> Result<()> {
    let Some(ch) = cfg.discord.notify_channel.as_deref() else { return Ok(()) };
    let token = token(cfg)?;
    Rest::new(&token).send(ch, &format!("**{title}**\n{text}"))
}

/// A file name safe to write: letters, digits and `.-_ `; anything else becomes `_`.
fn safe_name(name: &str) -> String {
    name.chars().map(|c| if c.is_alphanumeric() || ".-_ ".contains(c) { c } else { '_' }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_commands() {
        assert_eq!(free_command(" /free "), Some(true));
        assert_eq!(free_command("!UNFREE"), Some(false));
        assert_eq!(free_command("/free please"), None);
    }

    #[test]
    fn piled_up_messages_merge_in_order() {
        let mut j = Job { text: "draw a fox".into(), attachments: vec![json!({"filename": "a.png"})] };
        j.merge(Job { text: String::new(), attachments: vec![json!({"filename": "b.png"})] });
        j.merge(Job { text: "make it blue".into(), attachments: vec![] });
        assert_eq!(j.text, "draw a fox\n\nmake it blue");
        assert_eq!(j.attachments.len(), 2);
    }

    #[test]
    fn image_prompt_is_quoted() {
        let m = image_prompt_message(r#"{"prompt":"a fox in snow\nat night","model":"qwen-image","width":1024,"height":768,"negative":"blur"}"#).unwrap();
        assert_eq!(m, "🎨 이 프롬프트로 그릴게요 (**qwen-image** · 1024×768)\n> a fox in snow\n> at night\n제외:\n> blur");
        assert_eq!(image_prompt_message(r#"{"prompt":"cat"}"#).unwrap(), "🎨 이 프롬프트로 그릴게요\n> cat");
        assert!(image_prompt_message(r#"{"prompt":" "}"#).is_none());
        let m = image_prompt_message(r#"{"prompt":"make it night","images":["/tmp/a.png"]}"#).unwrap();
        assert_eq!(m, "🖌️ 이 프롬프트로 고칠게요\n> make it night");
    }

    #[test]
    fn splits_long_text_and_keeps_fences() {
        let text = format!("intro\n```\n{}```\nend", "line of code\n".repeat(400));
        let parts = split_message(&text, 500);
        assert!(parts.len() > 5);
        for p in &parts {
            assert!(p.chars().count() <= 500, "{}", p.len());
            assert_eq!(p.matches("```").count() % 2, 0, "unbalanced fence in {p:?}");
        }
        let joined: String = parts.concat();
        assert!(joined.contains("intro") && joined.contains("end"));
        assert_eq!(split_message(&"가".repeat(1000), 300).len(), 4);
    }

    #[test]
    fn approval_words() {
        for y in ["yes", "Y", "네", "응", "ok!"] {
            assert!(yes(y), "{y}");
        }
        for n in ["no", "아니", "", "yes please delete everything"] {
            assert!(!yes(n), "{n}");
        }
    }
}
