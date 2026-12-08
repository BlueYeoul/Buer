//! `buer-image serve`: keep a model (Krea 2 Turbo or Qwen-Image 2.1) resident and answer Buer's image-server protocol on
//! localhost. GET /health → {"ok":true} once loaded (503 before); GET /progress → what it is
//! doing (phase, step/steps, elapsed, eta in seconds); POST /cancel stops the current image;
//! POST /generate {prompt, width, height, steps, seed,
//! out} → {"path", "seed", "seconds", …}. One request at a time (the GPU is the bottleneck).

use crate::krea2::{Gen, Krea2, Report};
use crate::qwen_image::QwenImage;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

/// A resident model.
pub enum Engine {
    Krea2(Krea2),
    Qwen(QwenImage),
}

impl Engine {
    pub fn id(&self) -> &'static str {
        match self {
            Engine::Krea2(_) => "krea2",
            Engine::Qwen(_) => "qwen-image",
        }
    }
    fn title(&self) -> &'static str {
        match self {
            Engine::Krea2(_) => "Krea 2 Turbo",
            Engine::Qwen(_) => "Qwen-Image 2.1",
        }
    }
    fn cancel_flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        match self {
            Engine::Krea2(k) => k.cancel.clone(),
            Engine::Qwen(k) => k.cancel.clone(),
        }
    }
    fn device(&self) -> String {
        match self {
            Engine::Krea2(k) => k.ops.gpu.name(),
            Engine::Qwen(k) => k.ops.gpu.name(),
        }
    }
    /// Steps for a request: Krea 2 Turbo is distilled for 8 (Buer's generic default of 20
    /// means "default"); Qwen-Image 2.1 samples 40 by default.
    fn steps(&self, asked: Option<u64>) -> usize {
        match self {
            Engine::Krea2(_) => match asked {
                Some(n) if (1..=8).contains(&n) => n as usize,
                _ => 8,
            },
            Engine::Qwen(_) => match asked {
                Some(n) if (1..=100).contains(&n) && n != 20 => n as usize,
                _ => crate::qwen_image::DEFAULT_STEPS,
            },
        }
    }
    /// Pixel granularity of width and height.
    fn multiple(&self) -> usize {
        match self {
            Engine::Krea2(_) => 16,
            Engine::Qwen(_) => 32,
        }
    }
    /// Load everything; `part(name, done, of)` reports progress (`of` 0: not counted).
    fn load_all(&mut self, part: &mut dyn FnMut(&str, usize, usize)) -> Result<()> {
        match self {
            Engine::Krea2(k) => k.load_all_with(part),
            Engine::Qwen(k) => k.load_all_with(part),
        }
    }
    pub fn generate(&mut self, g: &Gen, out: &std::path::Path, on_step: &mut dyn FnMut(usize, usize)) -> Result<Report> {
        match self {
            Engine::Krea2(k) => k.generate(g, out, on_step),
            Engine::Qwen(k) => k.generate(g, out, on_step),
        }
    }
}

pub fn run(args: &[String]) -> Result<()> {
    let model = arg(args, "--model").unwrap_or_else(|| "krea2".into());
    let port: u16 = arg(args, "--port").map(|p| p.parse()).transpose()?.unwrap_or(7861);
    let dir = arg(args, "--model-dir").map(PathBuf::from);
    let int8 = args.iter().any(|a| a == "--int8");
    // Bind first so a second copy fails fast instead of loading tens of GB.
    let listener = TcpListener::bind(("127.0.0.1", port)).with_context(|| format!("listen on 127.0.0.1:{port}"))?;
    let mut k = match model.as_str() {
        "krea2" => {
            let root = match dir {
                Some(p) => p,
                None => crate::krea2::find_snapshot().context("Krea 2 Turbo is not in the Hugging Face cache (hf download krea/Krea-2-Turbo)")?,
            };
            let mut k = Krea2::new(&root)?;
            k.int8 = int8;
            Engine::Krea2(k)
        }
        "qwen-image" => {
            let root = match dir {
                Some(p) => p,
                None => crate::qwen_image::find_snapshot().context("Qwen-Image 2.1 is not in the Hugging Face cache (hf download Qwen/Qwen-Image-2.1)")?,
            };
            let mut k = QwenImage::new(&root)?;
            k.int8 = int8;
            Engine::Qwen(k)
        }
        _ => bail!("unknown model {model} (available: krea2, qwen-image)"),
    };
    let t = Instant::now();
    eprintln!("buer-image: loading {} on {}", k.title(), k.device());
    // Requests are read on their own threads so /health and /progress answer while the GPU
    // works; generations queue to this thread, which owns the model.
    let prog = Arc::new(Mutex::new(Progress::default()));
    prog.lock().unwrap().loading = Some((String::new(), 0, 0, t));
    let (tx, rx) = mpsc::channel::<(TcpStream, Value)>();
    let cancel = k.cancel_flag();
    {
        let (prog, cancel) = (prog.clone(), cancel.clone());
        std::thread::spawn(move || {
            for s in listener.incoming() {
                let Ok(s) = s else { continue };
                let (prog, tx, cancel) = (prog.clone(), tx.clone(), cancel.clone());
                std::thread::spawn(move || {
                    let mut s = s;
                    if let Err(e) = route(&mut s, &prog, &tx, &cancel) {
                        let _ = respond(&mut s, 500, &json!({"error": format!("{e:#}")}));
                    }
                });
            }
        });
    }
    k.load_all(&mut |part, done, of| {
        let mut p = prog.lock().unwrap();
        let t0 = match &p.loading {
            Some((name, _, _, t0)) if name == part => *t0,
            _ => Instant::now(),
        };
        p.loading = Some((part.to_string(), done, of, t0));
    })?;
    {
        let mut p = prog.lock().unwrap();
        p.loading = None;
        p.ready = true;
    }
    eprintln!("buer-image: ready in {:.1}s on http://127.0.0.1:{port}", t.elapsed().as_secs_f64());
    for (mut s, v) in rx {
        cancel.store(false, std::sync::atomic::Ordering::Relaxed);
        let r = generate(&mut k, &v, &prog);
        prog.lock().unwrap().job = None;
        let _ = match r {
            Ok((code, v)) => respond(&mut s, code, &v),
            Err(e) => respond(&mut s, 500, &json!({"error": format!("{e:#}")})),
        };
    }
    Ok(())
}

/// What the server is doing, for GET /progress.
#[derive(Default)]
struct Progress {
    ready: bool,
    /// While loading: (part, done, of, when the part started).
    loading: Option<(String, usize, usize, Instant)>,
    job: Option<Job>,
    /// From the last image: seconds per step per image token, and decode seconds per pixel.
    step_rate: Option<f64>,
    decode_rate: Option<f64>,
}

struct Job {
    started: Instant,
    steps: usize,
    done: usize,
    tokens: usize,
    pixels: usize,
    /// When the first and the last step finished (decode starts after the last).
    first: Option<Instant>,
    last: Option<Instant>,
}

impl Progress {
    fn json(&self) -> Value {
        if let Some((part, done, of, t0)) = &self.loading {
            let el = t0.elapsed().as_secs_f64();
            let eta = (*done > 0 && of > done).then(|| el / *done as f64 * (of - done) as f64);
            return json!({"phase": "loading", "part": if part.is_empty() { None } else { Some(part) }, "done": done, "of": of, "eta": eta});
        }
        let Some(j) = &self.job else {
            return json!({"phase": "idle", "ready": self.ready});
        };
        let el = j.started.elapsed().as_secs_f64();
        let decode = self.decode_rate.map(|r| r * j.pixels as f64);
        let (phase, eta) = if j.done == 0 {
            ("text", self.step_rate.map(|r| r * j.tokens as f64 * j.steps as f64 + decode.unwrap_or(0.0)))
        } else if j.done < j.steps {
            // Pace from the steps after the first, which also paid for the prompt and warm-up;
            // until then, the last image's pace if there was one.
            let per = match (j.first, j.last) {
                (Some(a), Some(b)) if j.done >= 2 => Some(b.duration_since(a).as_secs_f64() / (j.done - 1) as f64),
                _ => self.step_rate.map(|r| r * j.tokens as f64),
            };
            let since = j.last.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
            ("denoise", per.map(|p| (p * (j.steps - j.done) as f64 - since).max(0.0) + decode.unwrap_or(0.0)))
        } else {
            ("decode", decode.map(|d| (d - j.last.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0)).max(0.0)))
        };
        json!({"phase": phase, "step": j.done, "steps": j.steps, "elapsed": (el * 10.0).round() / 10.0, "eta": eta.map(|e| (e * 10.0).round() / 10.0)})
    }
}

fn respond(s: &mut TcpStream, code: u16, v: &Value) -> Result<()> {
    let body = v.to_string();
    let reason = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    write!(s, "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())?;
    Ok(())
}

fn route(s: &mut TcpStream, prog: &Arc<Mutex<Progress>>, tx: &mpsc::Sender<(TcpStream, Value)>, cancel: &std::sync::atomic::AtomicBool) -> Result<()> {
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
        // Not healthy until loaded, so the scheduler waits for the weights.
        ("GET", "/health") => {
            let ready = prog.lock().unwrap().ready;
            respond(s, if ready { 200 } else { 503 }, &json!({"ok": ready}))
        }
        ("GET", "/progress") => {
            let v = prog.lock().unwrap().json();
            respond(s, 200, &v)
        }
        // Stop the image being made (at its next step); its /generate answers with an error.
        ("POST", "/cancel") => {
            let busy = prog.lock().unwrap().job.is_some();
            if busy {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            respond(s, 200, &json!({"cancelled": busy}))
        }
        ("POST", "/generate") => {
            let v: Value = serde_json::from_slice(&body).context("JSON body")?;
            tx.send((s.try_clone()?, v)).ok().context("the server is shutting down")
        }
        _ => respond(s, 404, &json!({"error": "not found"})),
    }
}

fn generate(k: &mut Engine, v: &Value, prog: &Arc<Mutex<Progress>>) -> Result<(u16, Value)> {
    let prompt = v["prompt"].as_str().filter(|p| !p.trim().is_empty()).context("prompt is required")?.to_string();
    let num = |key: &str, d: u64| v[key].as_u64().unwrap_or(d) as usize;
    let mul = k.multiple();
    let images: Vec<PathBuf> = v["images"].as_array().map(|a| a.iter().filter_map(|p| p.as_str()).map(PathBuf::from).collect()).unwrap_or_default();
    // Condition images: each is resized to an area of 1024², and the output takes the last
    // one's aspect ratio unless a size is given.
    let mut cond_tokens = 0;
    let (mut dw, mut dh) = (1024, 1024);
    for p in &images {
        let img = match crate::image::load(p) {
            Ok(i) => i,
            Err(e) => return Ok((400, json!({"error": format!("cannot read the image: {e:#}")}))),
        };
        (dw, dh) = crate::image::dimensions(1024.0 * 1024.0, img.w as f64 / img.h as f64);
        cond_tokens += (dw / 16) * (dh / 16);
    }
    let (w, h) = (num("width", dw as u64) / mul * mul, num("height", dh as u64) / mul * mul);
    if !(256..=2048).contains(&w) || !(256..=2048).contains(&h) {
        return Ok((400, json!({"error": "width and height must be within 256..2048"})));
    }
    let steps = k.steps(v["steps"].as_u64());
    let seed = v["seed"].as_u64().unwrap_or(0);
    let out = match v["out"].as_str() {
        Some(p) => PathBuf::from(p),
        None => std::env::temp_dir().join(format!("{}-{seed}.png", k.id())),
    };
    let t = Instant::now();
    // a step's cost grows with the condition tokens it attends to (measured: ~half a target token each)
    let tokens = (w / 16) * (h / 16) + cond_tokens / 2;
    prog.lock().unwrap().job = Some(Job { started: t, steps, done: 0, tokens, pixels: w * h, first: None, last: None });
    let n_images = images.len();
    let rep = k.generate(&Gen { prompt, width: w, height: h, steps, seed, latents: None, images, cond_res: 0 }, &out, &mut |s, _| {
        if let Some(j) = prog.lock().unwrap().job.as_mut() {
            j.done = s + 1;
            j.last = Some(Instant::now());
            j.first = j.first.or(j.last);
        }
    })?;
    {
        let mut p = prog.lock().unwrap();
        p.step_rate = Some(rep.denoise / steps as f64 / tokens as f64);
        p.decode_rate = Some(rep.decode / (w * h) as f64);
    }
    Ok((200, json!({"path": out, "seed": seed, "width": w, "height": h, "steps": steps, "images": n_images, "seconds": t.elapsed().as_secs_f64(), "denoise_seconds": rep.denoise})))
}
