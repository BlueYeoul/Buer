//! Against the real models on this machine. `cargo test -p buer-models --test live -- --ignored --nocapture`

use buer_models::backends::{External, Lfm};
use buer_models::config::lfm_socket;
use buer_models::mem::{self, MB};
use buer_models::{MacMemory, Policy, Scheduler};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn model<'a>(st: &'a serde_json::Value, name: &str) -> &'a serde_json::Value {
    st["models"].as_array().unwrap().iter().find(|m| m["name"] == name).unwrap()
}

#[test]
#[ignore]
fn lfm_daemon_unloads_and_reloads() {
    let lfm = Arc::new(Lfm { socket: lfm_socket(), lfm_binary: buer_models::backends::which("lfm"), warm: "lfm3".into() });
    let s = Scheduler::new(8000 * MB, 0, Box::new(MacMemory));
    s.register("lfm", "vision", Policy { cost_mb: 2500, ..Policy::default() }, lfm);
    s.tick();
    println!("before: {}", model(&s.status(), "lfm"));

    let avail0 = mem::available_bytes();
    let t = Instant::now();
    s.unload("lfm").unwrap();
    s.tick();
    let st = s.status();
    assert_eq!(model(&st, "lfm")["state"], "unloaded", "{st}");
    println!("unloaded in {:?}; system available {} -> {} MB", t.elapsed(), avail0 / MB, mem::available_bytes() / MB);

    let t = Instant::now();
    let l = s.acquire("lfm", Duration::from_secs(300)).unwrap();
    let st = s.status();
    let m = model(&st, "lfm");
    assert_eq!(m["state"], "loaded");
    println!("loaded in {:?}: measured {} MB, endpoint {:?}", t.elapsed(), m["measured_mb"], l.endpoint());
    assert!(m["measured_mb"].as_u64().unwrap() > 100);
}

#[test]
#[ignore]
fn local_qwen_is_seen_as_external() {
    let q = Arc::new(External {
        health_url: Some("http://127.0.0.1:23546/v1/models".into()),
        process: Some("fastqwen serve".into()),
        endpoint: Some("http://127.0.0.1:23546/v1".into()),
    });
    let s = Scheduler::new(60_000 * MB, 0, Box::new(MacMemory));
    s.register("qwen", "llm", Policy { cost_mb: 36_000, priority: 10, ..Policy::default() }, q);
    let l = s.acquire("qwen", Duration::from_secs(5)).unwrap();
    assert_eq!(l.endpoint(), Some("http://127.0.0.1:23546/v1"));
    let st = s.status();
    println!("qwen: {}", model(&st, "qwen"));
    assert!(s.unload("qwen").is_err(), "never stopped by Buer");
}

/// Against a fastqwen with /admin/weights (FASTQWEN_URL, default http://127.0.0.1:23547).
#[test]
#[ignore]
fn fastqwen_partial_unload_through_the_scheduler() {
    use buer_models::backends::Fastqwen;
    use buer_models::Backend;
    let url = std::env::var("FASTQWEN_URL").unwrap_or("http://127.0.0.1:23547".into());
    assert!(Fastqwen::supported(&url), "no /admin/weights at {url}");
    let fq = Arc::new(Fastqwen { url: url.clone(), keep_layers: 4, drop: false, server: None });
    let full = fq.footprint().unwrap();
    println!("fastqwen full size {} MB", full / MB);
    // A budget with 3 GB to spare next to it; the "image model" needs 10 GB.
    let s = Scheduler::new(full + 3000 * MB, 0, Box::new(MacMemory));
    s.register("qwen", "llm", Policy { cost_mb: 40_000, priority: 10, ..Policy::default() }, fq.clone());
    struct Img;
    impl Backend for Img {
        fn load(&self) -> anyhow::Result<()> {
            Ok(())
        }
        fn unload(&self) -> anyhow::Result<()> {
            Ok(())
        }
    }
    s.register("img", "image", Policy { cost_mb: 10_000, transient: true, ..Policy::default() }, Arc::new(Img));

    let t = Instant::now();
    let l = s.acquire("img", Duration::from_secs(60)).unwrap();
    let released = fq.released().unwrap();
    println!("image lease after {:?}: fastqwen released {} MB", t.elapsed(), released / MB);
    assert!(released >= 7000 * MB, "released only {} MB", released / MB);
    assert!(s.status()["used_mb"].as_u64().unwrap() * MB <= full + 3000 * MB);
    drop(l);

    // The LLM's next lease takes the memory back and restores; the answer is unchanged.
    let t = Instant::now();
    let l = s.acquire("qwen", Duration::from_secs(60)).unwrap();
    let ep = l.endpoint().unwrap().to_string();
    let r: serde_json::Value = ureq::post(&format!("{ep}/completions"))
        .send_json(serde_json::json!({"prompt": "The three primary colors of light are", "max_tokens": 12, "temperature": 0}))
        .unwrap()
        .into_json()
        .unwrap();
    let text = r["choices"][0]["text"].as_str().unwrap().to_string();
    println!("qwen answered in {:?}: {text:?}", t.elapsed());
    assert!(text.starts_with(" red, green, and blue"), "{text}");
    drop(l);
    s.tick();
    assert_eq!(fq.released(), Some(0));
    let st = s.status();
    println!("{}", st["log"]);
}
