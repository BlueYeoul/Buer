//! GUI automation through the Swift helper `buer-mac`: screenshots with numbered element
//! marks (accessibility tree + OCR), clicks, typing, keys and scrolling. Optional local
//! vision models (d1 grounding and LFM3-VL via the `lfm` CLI) when installed.

use super::{arg_bool, arg_opt_str, arg_str, arg_u64, clip, Cx, Tool, ToolOutput};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub fn tools() -> Vec<Arc<dyn Tool>> {
    let mut v: Vec<Arc<dyn Tool>> = vec![Arc::new(Windows), Arc::new(Screenshot), Arc::new(Click), Arc::new(TypeText), Arc::new(Key), Arc::new(Scroll)];
    if lfm_binary().is_some() {
        v.push(Arc::new(Find));
        v.push(Arc::new(Describe));
    }
    v
}

pub fn helper_path() -> Option<PathBuf> {
    let mut c = vec![];
    if let Some(p) = std::env::var_os("BUER_MAC_HELPER") {
        c.push(PathBuf::from(p));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            c.push(d.join("buer-mac"));
            c.push(d.join("../swift/release/buer-mac"));
        }
    }
    c.push(PathBuf::from("/Volumes/Osaka/Buer/target/swift/release/buer-mac"));
    c.push(crate::config::home_dir().join(".buer/bin/buer-mac"));
    c.into_iter().find(|p| p.is_file())
}

pub fn lfm_binary() -> Option<PathBuf> {
    [std::env::var_os("BUER_LFM").map(PathBuf::from), Some(crate::config::home_dir().join(".local/bin/lfm"))].into_iter().flatten().find(|p| p.exists())
}

/// Run the helper and parse its JSON reply.
/// Whether the helper uses Buer.app's own macOS permissions (the default) rather than those of
/// the app that runs Buer (the terminal). `buer setup` switches it; stored in `<home>/mac_permissions`.
pub fn own_permissions() -> bool {
    let home = std::env::var_os("BUER_HOME").map(std::path::PathBuf::from).unwrap_or_else(|| crate::config::home_dir().join(".buer"));
    std::fs::read_to_string(home.join("mac_permissions")).map(|s| s.trim() != "terminal").unwrap_or(true)
}

pub fn helper(args: &[&str]) -> Result<Value> {
    helper_with(args, Duration::from_secs(60))
}

/// `helper` with its own time limit (a macOS dialog the user has not answered yet can hold it).
pub fn helper_with(args: &[&str], timeout: Duration) -> Result<Value> {
    let path = helper_path().context("the macOS helper buer-mac is not installed (run ./install.sh)")?;
    // The real path, so macOS sees Buer.app (not the ~/.local/bin link) as the helper's app.
    let mut cmd = Command::new(std::fs::canonicalize(&path).unwrap_or(path));
    cmd.args(args);
    if std::env::var_os("BUER_MAC_INHERIT").is_none() && !own_permissions() {
        cmd.env("BUER_MAC_INHERIT", "1");
    }
    let r = super::shell::run_command(cmd, timeout)?;
    if r.timed_out {
        bail!("the macOS helper did not answer within {}s (a macOS dialog may be waiting)", timeout.as_secs());
    }
    let line = r.output.lines().rev().find(|l| l.trim_start().starts_with('{')).unwrap_or("").to_string();
    let v: Value = serde_json::from_str(&line).with_context(|| format!("helper returned: {}", clip(&r.output, 400)))?;
    if let Some(e) = v.get("error").and_then(|e| e.as_str()) {
        bail!("{e}");
    }
    Ok(v)
}

#[derive(Clone, Debug, Default)]
struct Element {
    role: String,
    label: String,
    value: String,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Capture {
    pid: Option<i64>,
    app: String,
    /// window origin and size in screen points
    ox: f64,
    oy: f64,
    pw: f64,
    ph: f64,
    /// screenshot pixels per screen point
    scale: f64,
    path: PathBuf,
    elements: Vec<Element>,
}

static LAST: Mutex<Option<Capture>> = Mutex::new(None);

fn last() -> Result<Capture> {
    LAST.lock().unwrap_or_else(|e| e.into_inner()).clone().context("take a gui_screenshot first")
}

fn windows(app: Option<&str>) -> Result<Vec<Value>> {
    let mut a = vec!["windows"];
    if let Some(x) = app {
        a.extend(["--app", x]);
    }
    Ok(helper(&a)?["windows"].as_array().cloned().unwrap_or_default())
}

pub struct Windows;
impl Tool for Windows {
    fn name(&self) -> &str {
        "gui_windows"
    }
    fn description(&self) -> String {
        "List visible application windows (id, app, title, position) front to back.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"app": {"type": "string"}}})
    }
    fn run(&self, args: &Value, _: &Cx) -> Result<ToolOutput> {
        let w = windows(arg_opt_str(args, "app"))?;
        Ok(ToolOutput::text(if w.is_empty() { "No matching windows.".into() } else {
            w.iter().map(|w| format!("window {} — {} “{}” at ({},{}) {}x{}", w["id"], w["app"].as_str().unwrap_or(""), w["title"].as_str().unwrap_or(""), w["x"], w["y"], w["w"], w["h"])).collect::<Vec<_>>().join("\n")
        }))
    }
}

pub struct Screenshot;
impl Tool for Screenshot {
    fn name(&self) -> &str {
        "gui_screenshot"
    }
    fn description(&self) -> String {
        "Capture an app window (by `app` name or `window` id; default: the frontmost window) and look at it. Interactive elements are outlined with numbers and listed; use those numbers with gui_click/gui_type. Set `ocr` true to also list on-screen text with positions (useful for web pages, canvases and games).".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"app": {"type": "string"}, "window": {"type": "integer"}, "ocr": {"type": "boolean"}, "marks": {"type": "boolean", "description": "draw element numbers (default true)"}}})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let all = windows(None)?;
        let win = if let Some(id) = arg_u64(args, "window") {
            all.iter().find(|w| w["id"].as_u64() == Some(id)).cloned()
        } else if let Some(app) = arg_opt_str(args, "app") {
            let lower = app.to_lowercase();
            if !all.iter().any(|w| w["app"].as_str().unwrap_or("").to_lowercase().contains(&lower)) {
                let _ = helper(&["activate", "--app", app]);
                std::thread::sleep(Duration::from_millis(400));
            }
            windows(None)?.into_iter().find(|w| w["app"].as_str().unwrap_or("").to_lowercase().contains(&lower))
        } else {
            all.first().cloned()
        };
        let dir = cx.rt.cfg.home.join("screens");
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(format!("shot-{}.png", chrono::Local::now().format("%H%M%S%3f")));
        let p = path.to_string_lossy().to_string();
        let mut cap = Capture { path: path.clone(), ..Default::default() };
        let shot = match &win {
            Some(w) => {
                let id = w["id"].as_u64().unwrap_or(0).to_string();
                cap.pid = w["pid"].as_i64();
                cap.app = w["app"].as_str().unwrap_or("").into();
                (cap.ox, cap.oy, cap.pw, cap.ph) = (w["x"].as_f64().unwrap_or(0.0), w["y"].as_f64().unwrap_or(0.0), w["w"].as_f64().unwrap_or(1.0), w["h"].as_f64().unwrap_or(1.0));
                helper(&["capture", "--window", &id, "--out", &p, "--max", "1600"])?
            }
            None => {
                let s = helper(&["capture", "--out", &p, "--max", "1600"])?;
                // full display: assume the main display starts at the origin
                let raw_w = s["raw_width"].as_f64().unwrap_or(1.0);
                let backing = 2.0;
                (cap.pw, cap.ph) = (raw_w / backing, s["raw_height"].as_f64().unwrap_or(1.0) / backing);
                s
            }
        };
        let img_w = shot["width"].as_f64().unwrap_or(1.0);
        cap.scale = img_w / cap.pw.max(1.0);
        // accessibility elements inside the window
        if let Some(pid) = cap.pid {
            let r = helper(&["elements", "--pid", &pid.to_string(), "--x", &cap.ox.to_string(), "--y", &cap.oy.to_string(), "--w", &cap.pw.to_string(), "--h", &cap.ph.to_string(), "--max", "200"]);
            if let Ok(v) = r {
                for e in v["elements"].as_array().into_iter().flatten() {
                    let el = Element {
                        role: e["role"].as_str().unwrap_or("").trim_start_matches("AX").into(),
                        label: e["label"].as_str().unwrap_or("").into(),
                        value: e["value"].as_str().unwrap_or("").into(),
                        x: e["x"].as_f64().unwrap_or(0.0),
                        y: e["y"].as_f64().unwrap_or(0.0),
                        w: e["w"].as_f64().unwrap_or(0.0),
                        h: e["h"].as_f64().unwrap_or(0.0),
                    };
                    let inside = el.x + el.w > cap.ox && el.x < cap.ox + cap.pw && el.y + el.h > cap.oy && el.y < cap.oy + cap.ph;
                    if inside && (el.w * el.h) < cap.pw * cap.ph * 0.6 {
                        cap.elements.push(el);
                    }
                }
            }
        }
        let mut text = format!("Screenshot of {} ({}x{} px; window at {},{} size {}x{} pt).\n", if cap.app.is_empty() { "the display" } else { &cap.app }, img_w, shot["height"], cap.ox, cap.oy, cap.pw, cap.ph);
        if arg_bool(args, "marks").unwrap_or(true) && !cap.elements.is_empty() {
            let boxes: Vec<Value> = cap.elements.iter().enumerate().map(|(i, e)| json!({"n": i + 1, "x": (e.x - cap.ox) * cap.scale, "y": (e.y - cap.oy) * cap.scale, "w": e.w * cap.scale, "h": e.h * cap.scale})).collect();
            let marked = format!("{p}.marked.png");
            if helper(&["mark", "--in", &p, "--out", &marked, "--boxes", &Value::Array(boxes).to_string()]).is_ok() {
                std::fs::rename(&marked, &path)?;
            }
        }
        if !cap.elements.is_empty() {
            text.push_str("Elements (number: role \"label\" = value):\n");
            for (i, e) in cap.elements.iter().enumerate() {
                let v = if e.value.is_empty() { String::new() } else { format!(" = \"{}\"", e.value.chars().take(80).collect::<String>()) };
                text.push_str(&format!("[{}] {} \"{}\"{v}\n", i + 1, e.role, e.label.chars().take(80).collect::<String>()));
            }
        } else {
            text.push_str("No accessibility elements found; click by pixel coordinates (x,y in this screenshot) or use ocr.\n");
        }
        if arg_bool(args, "ocr").unwrap_or(false) {
            let o = helper(&["ocr", "--in", &p])?;
            text.push_str("On-screen text (x,y = centre in screenshot pixels):\n");
            for l in o["lines"].as_array().into_iter().flatten().take(150) {
                text.push_str(&format!("({:.0},{:.0}) {}\n", l["x"].as_f64().unwrap_or(0.0) + l["w"].as_f64().unwrap_or(0.0) / 2.0, l["y"].as_f64().unwrap_or(0.0) + l["h"].as_f64().unwrap_or(0.0) / 2.0, l["text"].as_str().unwrap_or("")));
            }
        }
        *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(cap);
        Ok(ToolOutput { text: clip(&text, 16_000), images: vec![super::fs::image_data_url(&path)?] })
    }
}

/// Resolve an element number or screenshot pixel position to a screen point.
fn target(args: &Value) -> Result<(Capture, f64, f64, Option<Element>)> {
    let cap = last()?;
    if let Some(n) = arg_u64(args, "element") {
        let e = cap.elements.get((n as usize).wrapping_sub(1)).cloned().with_context(|| format!("no element {n} in the last screenshot (1..{})", cap.elements.len()))?;
        return Ok((cap, e.x + e.w / 2.0, e.y + e.h / 2.0, Some(e)));
    }
    let (Some(x), Some(y)) = (args.get("x").and_then(|v| v.as_f64()), args.get("y").and_then(|v| v.as_f64())) else { bail!("give `element` or `x` and `y` (screenshot pixels)") };
    let (sx, sy) = (cap.ox + x / cap.scale, cap.oy + y / cap.scale);
    Ok((cap, sx, sy, None))
}

pub struct Click;
impl Tool for Click {
    fn name(&self) -> &str {
        "gui_click"
    }
    fn description(&self) -> String {
        "Click an element from the last gui_screenshot by its number, or at pixel x,y of that screenshot. Options: button `right`, `double` true.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"element": {"type": "integer"}, "x": {"type": "number"}, "y": {"type": "number"}, "button": {"type": "string", "enum": ["left", "right"]}, "double": {"type": "boolean"}}})
    }
    fn run(&self, args: &Value, _: &Cx) -> Result<ToolOutput> {
        let (cap, x, y, el) = target(args)?;
        let (xs, ys) = (format!("{x:.1}"), format!("{y:.1}"));
        let pid = cap.pid.map(|p| p.to_string());
        let right = arg_opt_str(args, "button") == Some("right");
        let double = arg_bool(args, "double").unwrap_or(false);
        let text_like = el.as_ref().is_some_and(|e| e.role.contains("Text") || e.role.contains("Search") || e.role.contains("ComboBox"));
        let mut a: Vec<&str> = if !right && !double && !text_like && el.is_some() && pid.is_some() { vec!["press"] } else { vec!["click"] };
        a.extend(["--x", &xs, "--y", &ys]);
        if let Some(p) = &pid {
            a.extend(["--pid", p]);
        }
        if right {
            a.extend(["--button", "right"]);
        }
        if double {
            a.extend(["--count", "2"]);
        }
        let r = helper(&a)?;
        std::thread::sleep(Duration::from_millis(350));
        Ok(ToolOutput::text(format!("Clicked {}at screen ({x:.0},{y:.0}) via {}. Take a screenshot to check the result.", el.map(|e| format!("{} \"{}\" ", e.role, e.label)).unwrap_or_default(), r["method"].as_str().unwrap_or("click"))))
    }
}

pub struct TypeText;
impl Tool for TypeText {
    fn name(&self) -> &str {
        "gui_type"
    }
    fn description(&self) -> String {
        "Type text into the focused field of the last screenshot's app (optionally click `element` first). Supports any language. Add `enter` true to press Return afterwards.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"text": {"type": "string"}, "element": {"type": "integer"}, "enter": {"type": "boolean"}}, "required": ["text"]})
    }
    fn run(&self, args: &Value, _: &Cx) -> Result<ToolOutput> {
        let cap = last()?;
        let pid = cap.pid.map(|p| p.to_string());
        let mut at = None;
        if args.get("element").is_some() {
            let (_, x, y, _) = target(args)?;
            at = Some((x, y));
            let (xs, ys) = (format!("{x:.1}"), format!("{y:.1}"));
            let mut a = vec!["click", "--x", &xs, "--y", &ys];
            if let Some(p) = &pid {
                a.extend(["--pid", p]);
            }
            helper(&a)?;
            std::thread::sleep(Duration::from_millis(200));
        }
        let text = arg_str(args, "text")?;
        let mut a = vec!["type", "--text", text];
        if let Some(p) = &pid {
            a.extend(["--pid", p]);
        }
        helper(&a)?;
        std::thread::sleep(Duration::from_millis(150));
        // read the field back so a lost keystroke or wrong focus is visible immediately
        let mut check = String::new();
        if let (Some((x, y)), Some(p)) = (at, &pid) {
            if let Ok(v) = helper(&["value", "--pid", p, "--x", &format!("{x:.1}"), "--y", &format!("{y:.1}")]) {
                let got = v["value"].as_str().unwrap_or("");
                check = if got.contains(text) { " Field now contains the text.".into() } else { format!(" WARNING: the field now reads {:?}, not the typed text — click the field and type again.", clip(got, 200)) };
            }
        }
        if arg_bool(args, "enter").unwrap_or(false) {
            helper(&["key", "--combo", "return"])?;
        }
        std::thread::sleep(Duration::from_millis(200));
        Ok(ToolOutput::text(format!("Typed {} characters{}.{check}", text.chars().count(), if arg_bool(args, "enter").unwrap_or(false) { " and pressed Return" } else { "" })))
    }
}

pub struct Key;
impl Tool for Key {
    fn name(&self) -> &str {
        "gui_key"
    }
    fn description(&self) -> String {
        "Press keys in the last screenshot's app, e.g. `cmd+l`, `return`, `tab`, `cmd+shift+t`, `escape`, arrows `left`/`up`. Several combos separated by spaces are pressed in order.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"keys": {"type": "string"}}, "required": ["keys"]})
    }
    fn run(&self, args: &Value, _: &Cx) -> Result<ToolOutput> {
        let keys = arg_str(args, "keys")?;
        let cap = LAST.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let pid = cap.and_then(|c| c.pid).map(|p| p.to_string());
        let mut a = vec!["key", "--combo", keys];
        if let Some(p) = &pid {
            a.extend(["--pid", p]);
        }
        helper(&a)?;
        std::thread::sleep(Duration::from_millis(250));
        Ok(ToolOutput::text(format!("Pressed {keys}.")))
    }
}

pub struct Scroll;
impl Tool for Scroll {
    fn name(&self) -> &str {
        "gui_scroll"
    }
    fn description(&self) -> String {
        "Scroll over an element (or x,y, or the window centre) of the last screenshot. `amount` lines: negative scrolls down, positive up.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"amount": {"type": "integer"}, "element": {"type": "integer"}, "x": {"type": "number"}, "y": {"type": "number"}}, "required": ["amount"]})
    }
    fn run(&self, args: &Value, _: &Cx) -> Result<ToolOutput> {
        let (x, y) = match target(args) {
            Ok((_, x, y, _)) => (x, y),
            Err(_) => {
                let c = last()?;
                (c.ox + c.pw / 2.0, c.oy + c.ph / 2.0)
            }
        };
        let amount = args.get("amount").and_then(|v| v.as_i64()).unwrap_or(-5).to_string();
        helper(&["scroll", "--x", &format!("{x:.1}"), "--y", &format!("{y:.1}"), "--dy", &amount])?;
        std::thread::sleep(Duration::from_millis(300));
        Ok(ToolOutput::text(format!("Scrolled {amount} at ({x:.0},{y:.0}).")))
    }
}

fn lfm_json(args: &[&str]) -> Result<Value> {
    let bin = lfm_binary().context("lfm is not installed")?;
    let _lease = crate::models::hold("lfm:")?;
    let mut cmd = Command::new(bin);
    cmd.args(args).env("LFM_API_BASE", "");
    let r = super::shell::run_command(cmd, Duration::from_secs(120))?;
    let start = r.output.find('{').context("lfm returned no JSON")?;
    Ok(serde_json::from_str(&r.output[start..]).with_context(|| clip(&r.output, 400))?)
}

pub struct Find;
impl Tool for Find {
    fn name(&self) -> &str {
        "gui_find"
    }
    fn description(&self) -> String {
        "Locate a described element in the last screenshot with the local d1 grounding model (~0.2 s), e.g. `the blue Send button`. Returns its pixel position for gui_click x,y. Use when the element list does not contain it.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]})
    }
    fn run(&self, args: &Value, _: &Cx) -> Result<ToolOutput> {
        let cap = last()?;
        let p = cap.path.to_string_lossy().to_string();
        let v = lfm_json(&["find", arg_str(args, "target")?, "--image", &p, "--json"])?;
        let d = &v["detection"];
        let found = d["found"].as_f64().unwrap_or(0.0);
        let b = &d["box"];
        let (img_w, img_h) = (cap.pw * cap.scale, cap.ph * cap.scale);
        let cx = (b["left"].as_f64().unwrap_or(0.0) + b["right"].as_f64().unwrap_or(0.0)) / 2.0 * img_w;
        let cy = (b["top"].as_f64().unwrap_or(0.0) + b["bottom"].as_f64().unwrap_or(0.0)) / 2.0 * img_h;
        Ok(ToolOutput::text(if found < 0.5 { format!("Not found (found={found:.2}).") } else { format!("Found at x={cx:.0}, y={cy:.0} (found={found:.2}). Use gui_click with these x,y.") }))
    }
}

pub struct Describe;
impl Tool for Describe {
    fn name(&self) -> &str {
        "gui_describe"
    }
    fn description(&self) -> String {
        "Ask the small local vision model (LFM3-VL) a question about the last screenshot. Cheap second opinion; you can also look at the screenshot yourself.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]})
    }
    fn run(&self, args: &Value, _: &Cx) -> Result<ToolOutput> {
        let cap = last()?;
        let p = cap.path.to_string_lossy().to_string();
        let v = lfm_json(&["see", arg_str(args, "question")?, "--image", &p, "--json"])?;
        Ok(ToolOutput::text(v["text"].as_str().unwrap_or("").to_string()))
    }
}
