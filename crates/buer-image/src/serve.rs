//! `buer-image serve`: keep a model resident and answer Buer's image-server protocol on
//! localhost. GET /health → {"ok":true}; POST /generate {prompt, width, height, steps, seed,
//! out} → {"path", "seed", "seconds", …}. One request at a time (the GPU is the bottleneck).

use crate::krea2::{Gen, Krea2};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

pub fn run(args: &[String]) -> Result<()> {
    let model = arg(args, "--model").unwrap_or_else(|| "krea2".into());
    if model != "krea2" {
        bail!("unknown model {model} (available: krea2)");
    }
    let port: u16 = arg(args, "--port").map(|p| p.parse()).transpose()?.unwrap_or(7861);
    let root = match arg(args, "--model-dir") {
        Some(p) => PathBuf::from(p),
        None => crate::krea2::find_snapshot().context("Krea 2 Turbo is not in the Hugging Face cache (hf download krea/Krea-2-Turbo)")?,
    };
    // Bind first so a second copy fails fast instead of loading 33 GB.
    let listener = TcpListener::bind(("127.0.0.1", port)).with_context(|| format!("listen on 127.0.0.1:{port}"))?;
    let mut k = Krea2::new(&root)?;
    k.int8 = args.iter().any(|a| a == "--int8");
    let t = std::time::Instant::now();
    eprintln!("buer-image: loading Krea 2 Turbo from {} on {}", root.display(), k.ops.gpu.name());
    k.load_all()?;
    eprintln!("buer-image: ready in {:.1}s on http://127.0.0.1:{port}", t.elapsed().as_secs_f64());
    for s in listener.incoming() {
        let Ok(mut s) = s else { continue };
        if let Err(e) = handle(&mut k, &mut s) {
            let _ = respond(&mut s, 500, &json!({"error": format!("{e:#}")}));
        }
    }
    Ok(())
}

fn respond(s: &mut TcpStream, code: u16, v: &Value) -> Result<()> {
    let body = v.to_string();
    let reason = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Internal Server Error",
    };
    write!(s, "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())?;
    Ok(())
}

fn handle(k: &mut Krea2, s: &mut TcpStream) -> Result<()> {
    s.set_read_timeout(Some(std::time::Duration::from_secs(30)))?;
    let mut r = BufReader::new(s.try_clone()?);
    let mut head = String::new();
    loop {
        let mut line = String::new();
        if r.read_line(&mut line)? == 0 {
            break;
        }
        head.push_str(&line);
        if line == "\r\n" || line == "\n" {
            break;
        }
        if head.len() > 64 * 1024 {
            bail!("header too large");
        }
    }
    let mut hdrs = [httparse::EMPTY_HEADER; 32];
    let mut req = httparse::Request::new(&mut hdrs);
    req.parse(head.as_bytes())?;
    let len = req.headers.iter().find(|h| h.name.eq_ignore_ascii_case("content-length")).and_then(|h| std::str::from_utf8(h.value).ok()?.trim().parse::<usize>().ok()).unwrap_or(0);
    let mut body = vec![0u8; len.min(1 << 20)];
    r.read_exact(&mut body)?;
    match (req.method.unwrap_or(""), req.path.unwrap_or("")) {
        ("GET", "/health") => respond(s, 200, &json!({"ok": true, "model": "krea2", "device": k.ops.gpu.name()})),
        ("POST", "/generate") => {
            let v: Value = serde_json::from_slice(&body).context("JSON body")?;
            let prompt = v["prompt"].as_str().filter(|p| !p.trim().is_empty()).context("prompt is required")?.to_string();
            let num = |key: &str, d: u64| v[key].as_u64().unwrap_or(d) as usize;
            let (w, h) = (num("width", 1024) / 16 * 16, num("height", 1024) / 16 * 16);
            if !(256..=2048).contains(&w) || !(256..=2048).contains(&h) {
                return respond(s, 400, &json!({"error": "width and height must be within 256..2048"}));
            }
            // Krea 2 Turbo is distilled for 8 steps; Buer's generic default (20) means "default".
            let steps = match v["steps"].as_u64() {
                Some(n) if (1..=8).contains(&n) => n as usize,
                _ => 8,
            };
            let seed = v["seed"].as_u64().unwrap_or(0);
            let out = match v["out"].as_str() {
                Some(p) => PathBuf::from(p),
                None => std::env::temp_dir().join(format!("krea2-{seed}.png")),
            };
            let t = std::time::Instant::now();
            let rep = k.generate(&Gen { prompt, width: w, height: h, steps, seed, latents: None }, &out, &mut |_, _| {})?;
            respond(s, 200, &json!({"path": out, "seed": seed, "width": w, "height": h, "steps": steps, "seconds": t.elapsed().as_secs_f64(), "denoise_seconds": rep.denoise}))
        }
        _ => respond(s, 404, &json!({"error": "not found"})),
    }
}
