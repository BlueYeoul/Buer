//! `generate_image`: text-to-image through modeld, which loads the image model when memory
//! allows (unloading idle models first) and frees it afterwards.

use super::{arg_str, Cx, Event, Tool, ToolOutput};
use anyhow::{Context, Result};
use buer_models::server::Client;
use serde_json::{json, Value};

pub struct GenerateImage {
    pub models: Vec<(String, Option<String>)>,
}

impl Tool for GenerateImage {
    fn name(&self) -> &str {
        "generate_image"
    }
    fn description(&self) -> String {
        let names: Vec<&str> = self.models.iter().map(|m| m.0.as_str()).collect();
        format!(
            "Generate an image from a text prompt with a local image model ({}; the first is the default). It can take minutes: the scheduler may first unload idle models to make room. Returns the saved PNG path, the prompt and the seed; share the image with send_file when talking on Discord.",
            names.join(", ")
        )
    }
    fn parameters(&self) -> Value {
        let names: Vec<&str> = self.models.iter().map(|m| m.0.as_str()).collect();
        json!({"type": "object", "properties": {
            "prompt": {"type": "string", "description": "What to draw, in detail (English works best)."},
            "negative": {"type": "string", "description": "What to avoid (models that support it)."},
            "model": {"type": "string", "enum": names},
            "width": {"type": "integer"}, "height": {"type": "integer"},
            "steps": {"type": "integer"}, "seed": {"type": "integer"},
            "path": {"type": "string", "description": "Where to save the PNG (default: ~/.buer/images/)."}
        }, "required": ["prompt"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let mut req = json!({"op": "image", "prompt": arg_str(args, "prompt")?});
        for k in ["negative", "model", "width", "height", "steps", "seed"] {
            if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                req[k] = v.clone();
            }
        }
        if let Some(p) = args.get("path").and_then(|v| v.as_str()) {
            let p = cx.resolve(p);
            cx.check_writable(&p)?;
            req["out"] = json!(p);
        }
        Client::connect(&cx.rt.cfg.home).context("the model scheduler is not running; start it with `buer models serve` (or run `buer daemon`, which includes it)")?;
        // An interrupted turn stops the image too (modeld cancels it when we hang up).
        let r = match buer_models::image::generate_watched(&cx.rt.cfg.home, req, &mut |v| cx.emit(Event::ToolStatus(v.clone())), &crate::interrupt::requested) {
            Err(_) if crate::interrupt::requested() => return Err(crate::interrupt::Interrupted.into()),
            r => r?,
        };
        let mut text = format!("Saved {} ({}, {} s", r["path"].as_str().unwrap_or("?"), r["model"].as_str().unwrap_or("?"), r["seconds"]);
        if r["waited_seconds"].as_f64().unwrap_or(0.0) >= 1.0 {
            text.push_str(&format!(", after waiting {} s for memory", r["waited_seconds"]));
        }
        text.push(')');
        text.push_str(&format!("\nPrompt: {}", r["prompt"].as_str().unwrap_or("")));
        if let Some(n) = r["negative"].as_str() {
            text.push_str(&format!("\nNegative: {n}"));
        }
        text.push_str(&format!("\nSeed {} · {}×{}{}", r["seed"], r["width"], r["height"], r["steps"].as_u64().map(|s| format!(" · {s} steps")).unwrap_or_default()));
        Ok(ToolOutput::text(text))
    }
}
