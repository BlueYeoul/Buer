//! End-to-end check of `buer discord` against local fixtures: a Discord gateway (WebSocket),
//! the Discord REST API, and an OpenAI-compatible model that follows a script. Nothing here
//! talks to Discord or a real model.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tungstenite::{accept, Message, WebSocket};

const OWNER: &str = "111";
const STRANGER: &str = "222";
const BOT: &str = "999";
const PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0x0d, 0x49, 0x48, 0x44, 0x52, 0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0, 0x1f, 0x15, 0xc4, 0x89, 0, 0, 0, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78,
    0xda, 0x63, 0xfc, 0xcf, 0xc0, 0x50, 0x0f, 0, 0x04, 0x85, 0x01, 0x80, 0x84, 0xa9, 0x8c, 0x21, 0, 0, 0, 0, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

#[derive(Default)]
struct Seen {
    /// (path, body) of every Discord REST call.
    rest: Vec<(String, String)>,
    /// Last user/tool text of every model call.
    llm: Vec<String>,
}

fn http_server(seen: Arc<Mutex<Seen>>) -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for s in l.incoming().flatten() {
            let seen = seen.clone();
            std::thread::spawn(move || serve(s, &seen));
        }
    });
    port
}

fn serve(mut s: TcpStream, seen: &Mutex<Seen>) {
    let mut r = BufReader::new(s.try_clone().unwrap());
    let mut line = String::new();
    if r.read_line(&mut line).is_err() || line.is_empty() {
        return;
    }
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next().unwrap_or("").to_string(), parts.next().unwrap_or("").to_string());
    let mut len = 0usize;
    let mut auth = String::new();
    loop {
        let mut h = String::new();
        r.read_line(&mut h).unwrap();
        if h.trim().is_empty() {
            break;
        }
        let lower = h.to_lowercase();
        if let Some(v) = lower.strip_prefix("content-length:") {
            len = v.trim().parse().unwrap();
        }
        if lower.starts_with("authorization:") {
            auth = h["authorization:".len()..].trim().to_string();
        }
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body).unwrap();
    let body = String::from_utf8_lossy(&body).into_owned();
    let (status, ctype, out): (&str, &str, Vec<u8>) = if path.starts_with("/api/v10/") {
        assert_eq!(auth, "Bot fixture-token", "REST call without the bot token: {path}");
        seen.lock().unwrap().rest.push((path.clone(), body.clone()));
        if path == "/api/v10/users/@me" {
            ("200 OK", "application/json", json!({"id": BOT, "username": "buer-fixture"}).to_string().into_bytes())
        } else if path.ends_with("/typing") {
            ("204 No Content", "application/json", vec![])
        } else {
            ("200 OK", "application/json", json!({"id": "1"}).to_string().into_bytes())
        }
    } else if path == "/files/pic.png" {
        ("200 OK", "image/png", PNG.to_vec())
    } else if path == "/files/voice-message.ogg" {
        ("200 OK", "audio/ogg", std::fs::read(std::env::temp_dir().join(format!("buer-discord-voice-{}.ogg", std::process::id()))).unwrap())
    } else if path == "/v1/chat/completions" && method == "POST" {
        let req: Value = serde_json::from_str(&body).unwrap();
        ("200 OK", "application/json", model(&req, seen).to_string().into_bytes())
    } else {
        ("404 Not Found", "text/plain", b"no".to_vec())
    };
    let _ = write!(s, "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", out.len());
    let _ = s.write_all(&out);
}

/// The scripted model: answers by the latest user request and what happened since.
fn model(req: &Value, seen: &Mutex<Seen>) -> Value {
    let msgs = req["messages"].as_array().unwrap();
    let text_of = |m: &Value| -> String {
        match &m["content"] {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join(" "),
            _ => String::new(),
        }
    };
    let last = msgs.last().unwrap();
    seen.lock().unwrap().llm.push(text_of(last));
    let user = msgs.iter().rev().find(|m| m["role"] == "user" && !text_of(m).starts_with("[image returned")).map(text_of).unwrap_or_default();
    let has_image = msgs.iter().any(|m| m["content"].as_array().is_some_and(|p| p.iter().any(|x| x["image_url"]["url"].as_str().is_some_and(|u| u.starts_with("data:image/png;base64,")))));
    let after_tool = last["role"] == "tool";
    let say = |t: &str| json!({"choices": [{"message": {"role": "assistant", "content": t}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}});
    let call = |name: &str, args: Value| {
        json!({"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": name, "arguments": args.to_string()}}]}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}})
    };
    if user.contains("회의") {
        say("내일 회의는 오전 열 시에 시작합니다.")
    } else if user.contains("ping") {
        say("pong")
    } else if user.contains("delete it") {
        if after_tool { say(&format!("result: {}", text_of(last).chars().take(80).collect::<String>())) } else { call("shell", json!({"command": "rm -rf /tmp/buer-discord-fixture-nothing"})) }
    } else if user.contains("describe image") {
        say(if has_image { "saw image" } else { "no image" })
    } else if user.contains("send file") {
        if after_tool { say("sent") } else { call("send_file", json!({"path": "note.txt", "message": "here"})) }
    } else {
        say("?")
    }
}

struct Gateway {
    ws: WebSocket<TcpStream>,
    beats: usize,
}

impl Gateway {
    fn accept(l: &TcpListener) -> Gateway {
        l.set_nonblocking(false).unwrap();
        let (s, _) = l.accept().unwrap();
        s.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
        let mut ws = accept(s).unwrap();
        ws.send(Message::Text(json!({"op": 10, "d": {"heartbeat_interval": 300}}).to_string().into())).unwrap();
        Gateway { ws, beats: 0 }
    }
    fn send(&mut self, v: Value) {
        self.ws.send(Message::Text(v.to_string().into())).unwrap();
    }
    /// Next client payload that is not a heartbeat (heartbeats are acknowledged).
    fn next(&mut self, within: Duration) -> Option<Value> {
        let end = Instant::now() + within;
        while Instant::now() < end {
            match self.ws.read() {
                Ok(Message::Text(t)) => {
                    let v: Value = serde_json::from_str(&t).unwrap();
                    if v["op"] == 1 {
                        self.beats += 1;
                        self.send(json!({"op": 11}));
                        continue;
                    }
                    return Some(v);
                }
                Ok(_) => {}
                Err(tungstenite::Error::Io(e)) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {}
                Err(_) => return None,
            }
        }
        None
    }
    /// Keep the connection alive (acknowledging heartbeats) for a while.
    fn pump(&mut self, d: Duration) {
        let _ = self.next(d);
    }
    fn message(&mut self, author: &str, content: &str, guild: bool, mention: bool, attachments: Value) {
        let mut d = json!({"id": "m", "channel_id": if guild { "c-guild" } else { "c-dm" }, "author": {"id": author, "username": "u"}, "content": content, "mentions": if mention { json!([{"id": BOT}]) } else { json!([]) }, "attachments": attachments});
        if guild {
            d["guild_id"] = json!("g1");
        }
        self.send(json!({"op": 0, "t": "MESSAGE_CREATE", "s": 2, "d": d}));
    }
}

/// Wait (keeping the gateway alive) until a REST message matching `want` has been posted.
fn wait_rest(gw: &mut Gateway, seen: &Mutex<Seen>, want: impl Fn(&str, &str) -> bool, what: &str) -> String {
    let end = Instant::now() + Duration::from_secs(30);
    while Instant::now() < end {
        if let Some((_, b)) = seen.lock().unwrap().rest.iter().find(|(p, b)| want(p, b)) {
            return b.clone();
        }
        gw.pump(Duration::from_millis(100));
    }
    panic!("timed out waiting for {what}; REST calls: {:#?}", seen.lock().unwrap().rest);
}

struct Kill(Child);
impl Drop for Kill {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn discord_bot_end_to_end() {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let port = http_server(seen.clone());
    let gw_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let gw_port = gw_listener.local_addr().unwrap().port();
    let home = std::env::temp_dir().join(format!("buer-discord-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(home.join("workspace")).unwrap();
    std::fs::write(home.join("workspace/note.txt"), "fixture note").unwrap();
    let bin = env!("CARGO_BIN_EXE_buer");
    let env = |c: &mut Command| {
        c.env("BUER_HOME", &home)
            .env("BUER_API_BASE", format!("http://127.0.0.1:{port}/v1"))
            .env("BUER_MODEL", "fixture")
            .env("BUER_DISCORD_TOKEN", "fixture-token")
            .env("BUER_DISCORD_API", format!("http://127.0.0.1:{port}/api/v10"))
            .env("BUER_DISCORD_GATEWAY", format!("ws://127.0.0.1:{gw_port}"));
    };
    let mut allow = Command::new(bin);
    env(&mut allow);
    assert!(allow.args(["discord", "allow", OWNER]).status().unwrap().success());
    // Scheduled-job results go to the notify channel.
    let run = |args: &[&str]| {
        let mut c = Command::new(bin);
        env(&mut c);
        assert!(c.args(args).stdout(Stdio::null()).status().unwrap().success(), "buer {args:?}");
    };
    run(&["discord", "notify", "777"]);
    run(&["cron", "add", "ping-job", "every 1h", "ping"]);
    run(&["cron", "run", "ping-job"]);
    assert!(seen.lock().unwrap().rest.iter().any(|(p, b)| p == "/api/v10/channels/777/messages" && b.contains("ping-job") && b.contains("pong")), "cron result not posted: {:?}", seen.lock().unwrap().rest);
    seen.lock().unwrap().llm.clear();
    // Voice-message fixture, made before the gateway starts so heartbeats are answered later.
    let ogg = std::env::temp_dir().join(format!("buer-discord-voice-{}.ogg", std::process::id()));
    let wav = ogg.with_extension("wav");
    let mut say = Command::new(bin);
    env(&mut say);
    let made = say.args(["say", "내일 회의는 몇 시에 시작해?", "--out"]).arg(&wav).stdout(Stdio::null()).stderr(Stdio::null()).status().unwrap().success()
        && Command::new("afconvert").args(["-f", "caff", "-d", "opus"]).arg(&wav).arg(ogg.with_extension("caf")).status().unwrap().success()
        && std::fs::write(&ogg, buer_voice::ogg::caf_opus_to_ogg(&std::fs::read(ogg.with_extension("caf")).unwrap()).unwrap()).is_ok();
    let mut cmd = Command::new(bin);
    env(&mut cmd);
    let _bot = Kill(cmd.arg("discord").stdout(Stdio::null()).stderr(Stdio::inherit()).spawn().unwrap());

    // Identify with the token and the message intents.
    let mut gw = Gateway::accept(&gw_listener);
    let ident = gw.next(Duration::from_secs(10)).expect("identify");
    assert_eq!(ident["op"], 2);
    assert_eq!(ident["d"]["token"], "fixture-token");
    let intents = ident["d"]["intents"].as_u64().unwrap();
    assert_eq!(intents & (1 << 15), 1 << 15, "MESSAGE_CONTENT intent");
    assert_eq!(intents & (1 << 12), 1 << 12, "DIRECT_MESSAGES intent");
    gw.send(json!({"op": 0, "t": "READY", "s": 1, "d": {"session_id": "s1", "resume_gateway_url": format!("ws://127.0.0.1:{gw_port}"), "user": {"id": BOT}}}));

    // A stranger is refused without reaching the model.
    gw.message(STRANGER, "ping", false, false, json!([]));
    wait_rest(&mut gw, &seen, |p, b| p.ends_with("/channels/c-dm/messages") && b.contains("소유자"), "refusal");
    assert!(seen.lock().unwrap().llm.is_empty(), "stranger reached the model");
    // In a server, the owner must mention the bot.
    gw.message(OWNER, "ping unmentioned", true, false, json!([]));
    gw.pump(Duration::from_millis(600));
    assert!(seen.lock().unwrap().llm.is_empty(), "unmentioned guild message reached the model");

    // Owner DM → model → reply.
    gw.message(OWNER, "ping", false, false, json!([]));
    wait_rest(&mut gw, &seen, |p, b| p.ends_with("/channels/c-dm/messages") && b.contains("pong"), "pong");
    // Mention in a server works and the mention is stripped.
    gw.message(OWNER, &format!("<@{BOT}> ping again"), true, true, json!([]));
    wait_rest(&mut gw, &seen, |p, b| p.ends_with("/channels/c-guild/messages") && b.contains("pong"), "guild pong");
    assert!(seen.lock().unwrap().llm.iter().any(|t| t.contains("ping again") && !t.contains("<@")));

    // A risky command asks for approval in the channel; "no" denies it.
    gw.message(OWNER, "delete it", false, false, json!([]));
    wait_rest(&mut gw, &seen, |_, b| b.contains("승인 요청") && b.contains("rm -rf"), "approval prompt");
    gw.message(OWNER, "no", false, false, json!([]));
    wait_rest(&mut gw, &seen, |_, b| b.contains("거절됨"), "denial notice");
    let result = wait_rest(&mut gw, &seen, |_, b| b.contains("result:"), "result after denial");
    assert!(result.to_lowercase().contains("denied") || result.contains("not approve") || result.contains("declined") || result.contains("refused"), "tool result should report the denial: {result}");
    assert!(!seen.lock().unwrap().llm.iter().any(|t| t == "no"), "the approval answer must not become a chat turn");

    // Image attachments reach the model as images.
    gw.message(OWNER, "describe image", false, false, json!([{"url": format!("http://127.0.0.1:{port}/files/pic.png"), "filename": "pic.png", "content_type": "image/png", "size": PNG.len()}]));
    wait_rest(&mut gw, &seen, |_, b| b.contains("saw image"), "image seen");

    // send_file uploads from the workspace as multipart.
    gw.message(OWNER, "send file", false, false, json!([]));
    let upload = wait_rest(&mut gw, &seen, |_, b| b.contains("filename=\"note.txt\""), "upload");
    assert!(upload.contains("fixture note") && upload.contains("payload_json"));
    wait_rest(&mut gw, &seen, |_, b| b.contains("\"sent\""), "sent reply");

    // A voice message (Ogg/Opus) is transcribed, and the answer comes back as text and voice.
    if made {
        gw.message(OWNER, "", false, false, json!([{"url": format!("http://127.0.0.1:{port}/files/voice-message.ogg"), "filename": "voice-message.ogg", "content_type": "audio/ogg", "size": std::fs::metadata(&ogg).unwrap().len()}]));
        wait_rest(&mut gw, &seen, |_, b| b.contains("오전 열 시"), "text answer to voice");
        let heard = seen.lock().unwrap().llm.iter().find(|t| t.contains("회의")).cloned().unwrap_or_default();
        assert!(heard.contains("내일") && heard.contains("시"), "transcript reached the model: {heard:?}");
        let voice = wait_rest(&mut gw, &seen, |_, b| b.contains("\"flags\":8192"), "voice message upload");
        assert!(voice.contains("duration_secs") && voice.contains("waveform") && voice.contains("OggS") && voice.contains("OpusHead"), "voice upload is an Ogg Opus voice message");
        let _ = std::fs::remove_file(&wav);
        let _ = std::fs::remove_file(&ogg);
    } else {
        eprintln!("skipping the voice step: speech models or afconvert unavailable");
    }

    // Heartbeats flowed, and after op 7 the client resumes the same session.
    gw.pump(Duration::from_millis(700));
    assert!(gw.beats >= 1, "no heartbeats");
    gw.send(json!({"op": 7, "d": null}));
    let mut gw2 = Gateway::accept(&gw_listener);
    let resume = gw2.next(Duration::from_secs(10)).expect("resume");
    assert_eq!(resume["op"], 6, "expected Resume, got {resume}");
    assert_eq!(resume["d"]["session_id"], "s1");
    assert_eq!(resume["d"]["token"], "fixture-token");
    let _ = std::fs::remove_dir_all(&home);
}

/// The same Discord path with the real local model (run with `--ignored`; needs the Qwen server).
#[test]
#[ignore]
fn discord_live_model() {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let port = http_server(seen.clone());
    let gw_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let gw_port = gw_listener.local_addr().unwrap().port();
    let home = std::env::temp_dir().join(format!("buer-discord-live-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(&home).unwrap();
    let bin = env!("CARGO_BIN_EXE_buer");
    let env = |c: &mut Command| {
        c.env("BUER_HOME", &home)
            .env_remove("BUER_API_BASE")
            .env_remove("BUER_MODEL")
            .env("BUER_DISCORD_TOKEN", "fixture-token")
            .env("BUER_DISCORD_API", format!("http://127.0.0.1:{port}/api/v10"))
            .env("BUER_DISCORD_GATEWAY", format!("ws://127.0.0.1:{gw_port}"));
    };
    let mut allow = Command::new(bin);
    env(&mut allow);
    assert!(allow.args(["discord", "allow", OWNER]).status().unwrap().success());
    let mut cmd = Command::new(bin);
    env(&mut cmd);
    let _bot = Kill(cmd.arg("discord").stdout(Stdio::null()).stderr(Stdio::inherit()).spawn().unwrap());
    let mut gw = Gateway::accept(&gw_listener);
    gw.next(Duration::from_secs(10)).expect("identify");
    gw.send(json!({"op": 0, "t": "READY", "s": 1, "d": {"session_id": "s1", "resume_gateway_url": format!("ws://127.0.0.1:{gw_port}"), "user": {"id": BOT}}}));
    let t0 = Instant::now();
    gw.message(OWNER, "workspace 에 hello.txt 를 만들어서 내용으로 '안녕 Buer' 한 줄만 쓰고, 그 파일을 send_file 로 나한테 보내줘.", false, false, json!([]));
    let end = Instant::now() + Duration::from_secs(300);
    let upload = loop {
        if let Some((_, b)) = seen.lock().unwrap().rest.iter().find(|(_, b)| b.contains("filename=\"hello.txt\"")) {
            break b.clone();
        }
        assert!(Instant::now() < end, "no upload; REST: {:#?}", seen.lock().unwrap().rest);
        gw.pump(Duration::from_millis(200));
    };
    assert!(upload.contains("안녕 Buer"), "uploaded file content: {upload}");
    // Then a text reply follows.
    let end = Instant::now() + Duration::from_secs(120);
    loop {
        let n = seen.lock().unwrap().rest.iter().filter(|(p, b)| p.ends_with("/messages") && b.starts_with('{') && b.contains("content")).count();
        if n > 0 {
            break;
        }
        assert!(Instant::now() < end, "no text reply");
        gw.pump(Duration::from_millis(200));
    }
    eprintln!("live Discord round trip: {:.1}s; replies: {:?}", t0.elapsed().as_secs_f32(), seen.lock().unwrap().rest.iter().filter(|(p, b)| p.ends_with("/messages") && b.starts_with('{')).map(|(_, b)| b.chars().take(200).collect::<String>()).collect::<Vec<_>>());
    let _ = std::fs::remove_dir_all(&home);
}
