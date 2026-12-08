use anyhow::{bail, Result};
use buer_models::mem::MB;
use buer_models::{Backend, Policy, Scheduler, SystemMemory};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const GB: u64 = 1024 * MB;

#[derive(Default)]
struct World {
    log: Mutex<Vec<String>>,
    /// Resident bytes of fake models right now, and the maximum ever seen.
    resident: AtomicI64,
    peak: AtomicI64,
    avail: AtomicU64,
}

struct Fake {
    name: String,
    bytes: i64,
    w: Arc<World>,
    fail: AtomicBool,
    delay: Duration,
}

impl Backend for Fake {
    fn load(&self) -> Result<()> {
        std::thread::sleep(self.delay);
        if self.fail.load(Ordering::SeqCst) {
            bail!("boom");
        }
        let now = self.w.resident.fetch_add(self.bytes, Ordering::SeqCst) + self.bytes;
        self.w.peak.fetch_max(now, Ordering::SeqCst);
        self.w.log.lock().unwrap().push(format!("load {}", self.name));
        Ok(())
    }
    fn unload(&self) -> Result<()> {
        self.w.resident.fetch_sub(self.bytes, Ordering::SeqCst);
        self.w.log.lock().unwrap().push(format!("unload {}", self.name));
        Ok(())
    }
}

struct Ext {
    up: AtomicBool,
}
impl Backend for Ext {
    fn load(&self) -> Result<()> {
        bail!("external")
    }
    fn unload(&self) -> Result<()> {
        bail!("external")
    }
    fn probe(&self) -> Option<bool> {
        Some(self.up.load(Ordering::SeqCst))
    }
    fn managed(&self) -> bool {
        false
    }
}

struct Sys(Arc<World>);
impl SystemMemory for Sys {
    fn available(&self) -> u64 {
        self.0.avail.load(Ordering::SeqCst)
    }
}

fn setup(budget_gb: u64) -> (Arc<Scheduler>, Arc<World>) {
    let w = Arc::new(World::default());
    w.avail.store(1000 * GB, Ordering::SeqCst);
    (Scheduler::new(budget_gb * GB, 2 * GB, Box::new(Sys(w.clone()))), w)
}

fn add(s: &Scheduler, w: &Arc<World>, name: &str, gb: u64, policy: Policy) -> Arc<Fake> {
    let f = Arc::new(Fake { name: name.into(), bytes: (gb * GB) as i64, w: w.clone(), fail: AtomicBool::new(false), delay: Duration::from_millis(5) });
    s.register(name, "test", Policy { cost_mb: gb * 1024, ..policy }, f.clone());
    f
}

fn p() -> Policy {
    Policy { cost_mb: 0, priority: 0, idle_secs: 0, pinned: false, transient: false }
}

fn log(w: &World) -> Vec<String> {
    w.log.lock().unwrap().clone()
}

const T: Duration = Duration::from_secs(5);

#[test]
fn loads_once_and_reuses() {
    let (s, w) = setup(10);
    add(&s, &w, "a", 2, p());
    let l1 = s.acquire("a", T).unwrap();
    let l2 = s.acquire("a", T).unwrap();
    drop((l1, l2));
    drop(s.acquire("a", T).unwrap());
    assert_eq!(log(&w), ["load a"]);
}

#[test]
fn evicts_least_recently_used_idle_model() {
    let (s, w) = setup(10);
    add(&s, &w, "a", 4, p());
    add(&s, &w, "b", 4, p());
    add(&s, &w, "c", 4, p());
    drop(s.acquire("a", T).unwrap());
    drop(s.acquire("b", T).unwrap());
    std::thread::sleep(Duration::from_millis(5));
    drop(s.acquire("a", T).unwrap()); // a is now more recent than b
    drop(s.acquire("c", T).unwrap());
    assert_eq!(log(&w), ["load a", "load b", "unload b", "load c"]);
}

#[test]
fn priority_outranks_recency() {
    let (s, w) = setup(10);
    add(&s, &w, "keep", 4, Policy { priority: 5, ..p() });
    add(&s, &w, "b", 4, p());
    add(&s, &w, "c", 4, p());
    drop(s.acquire("b", T).unwrap());
    drop(s.acquire("keep", T).unwrap());
    drop(s.acquire("b", T).unwrap()); // b most recent, but lower priority
    drop(s.acquire("c", T).unwrap());
    assert_eq!(log(&w).last().unwrap(), "load c");
    assert!(log(&w).contains(&"unload b".to_string()) && !log(&w).contains(&"unload keep".to_string()));
}

#[test]
fn leased_model_is_kept_and_the_request_waits() {
    let (s, w) = setup(10);
    add(&s, &w, "a", 6, p());
    add(&s, &w, "b", 6, p());
    let la = s.acquire("a", T).unwrap();
    let s2 = s.clone();
    let t0 = Instant::now();
    let h = std::thread::spawn(move || s2.acquire("b", T).map(|_| t0.elapsed()));
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(log(&w), ["load a"], "b must not load while a is leased");
    drop(la);
    let waited = h.join().unwrap().unwrap();
    assert!(waited >= Duration::from_millis(290), "b waited {waited:?}");
    assert_eq!(log(&w), ["load a", "unload a", "load b"]);
}

#[test]
fn timeout_names_what_is_busy() {
    let (s, w) = setup(10);
    add(&s, &w, "a", 6, p());
    add(&s, &w, "b", 6, p());
    let _la = s.acquire("a", T).unwrap();
    let e = s.acquire("b", Duration::from_millis(200)).err().unwrap().to_string();
    assert!(e.contains("timed out") && e.contains("a (6144 MB, 1 in use)"), "{e}");
}

#[test]
fn too_big_for_the_budget() {
    let (s, w) = setup(10);
    add(&s, &w, "huge", 12, p());
    let e = s.acquire("huge", T).err().unwrap().to_string();
    assert!(e.contains("needs 12288 MB") && e.contains("budget is 10240 MB"), "{e}");
}

#[test]
fn transient_jobs_free_memory_on_release() {
    let (s, w) = setup(10);
    add(&s, &w, "job", 8, Policy { transient: true, ..p() });
    drop(s.acquire("job", T).unwrap());
    assert_eq!(log(&w), ["load job", "unload job"]);
    assert_eq!(w.resident.load(Ordering::SeqCst), 0);
}

#[test]
fn idle_models_unload_on_tick() {
    let (s, w) = setup(10);
    add(&s, &w, "a", 2, Policy { idle_secs: 1, ..p() });
    add(&s, &w, "forever", 2, p());
    drop(s.acquire("a", T).unwrap());
    drop(s.acquire("forever", T).unwrap());
    s.tick();
    assert_eq!(log(&w).len(), 2);
    std::thread::sleep(Duration::from_millis(1100));
    s.tick();
    assert_eq!(log(&w), ["load a", "load forever", "unload a"]);
}

#[test]
fn system_pressure_unloads_idle_models() {
    let (s, w) = setup(20);
    add(&s, &w, "a", 2, p());
    add(&s, &w, "b", 2, Policy { priority: 1, ..p() });
    drop(s.acquire("a", T).unwrap());
    drop(s.acquire("b", T).unwrap());
    w.avail.store(GB, Ordering::SeqCst); // below the 2 GB reserve, and stays there
    s.tick();
    assert_eq!(log(&w), ["load a", "load b", "unload a", "unload b"]);
}

#[test]
fn low_system_memory_makes_room_before_a_load_that_fits_the_budget() {
    let (s, w) = setup(20);
    add(&s, &w, "a", 4, p());
    add(&s, &w, "b", 4, p());
    drop(s.acquire("a", T).unwrap());
    w.avail.store(5 * GB, Ordering::SeqCst); // 5 - 2 reserve < 4 needed
    drop(s.acquire("b", T).unwrap());
    assert_eq!(log(&w), ["load a", "unload a", "load b"]);
}

#[test]
fn pinned_models_stay() {
    let (s, w) = setup(10);
    add(&s, &w, "pin", 6, Policy { pinned: true, ..p() });
    add(&s, &w, "b", 6, p());
    drop(s.acquire("pin", T).unwrap());
    assert!(s.acquire("b", Duration::from_millis(200)).is_err());
    s.tick();
    assert_eq!(log(&w), ["load pin"]);
}

#[test]
fn external_models_count_but_are_never_stopped() {
    let (s, w) = setup(10);
    let ext = Arc::new(Ext { up: AtomicBool::new(true) });
    s.register("llm", "llm", Policy { cost_mb: 6 * 1024, ..p() }, ext.clone());
    add(&s, &w, "img", 6, p());
    let e = s.acquire("img", Duration::from_millis(200)).err().unwrap().to_string();
    assert!(e.contains("timed out"), "{e}");
    assert!(s.unload("llm").is_err());
    // Once the external server is stopped by its owner, the memory is free.
    ext.up.store(false, Ordering::SeqCst);
    s.tick();
    drop(s.acquire("img", T).unwrap());
    let e = s.acquire("llm", T).err().unwrap().to_string();
    assert!(e.contains("not running") && e.contains("external"), "{e}");
}

#[test]
fn failed_load_is_reported_and_retried() {
    let (s, w) = setup(10);
    let f = add(&s, &w, "a", 2, p());
    f.fail.store(true, Ordering::SeqCst);
    let e = format!("{:#}", s.acquire("a", T).err().unwrap());
    assert!(e.contains("boom"), "{e}");
    assert_eq!(s.status()["used_mb"], 0);
    f.fail.store(false, Ordering::SeqCst);
    drop(s.acquire("a", T).unwrap());
    assert_eq!(log(&w), ["load a"]);
}

#[test]
fn concurrent_use_never_exceeds_the_budget() {
    let (s, w) = setup(10);
    for (n, gb) in [("a", 4), ("b", 4), ("c", 3), ("d", 5), ("e", 2)] {
        add(&s, &w, n, gb, p());
    }
    let names = ["a", "b", "c", "d", "e"];
    let handles: Vec<_> = (0..8)
        .map(|t| {
            let s = s.clone();
            std::thread::spawn(move || {
                let mut seed = 0x9e37_79b9u32.wrapping_mul(t + 1);
                for _ in 0..60 {
                    seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                    let m = names[(seed >> 16) as usize % names.len()];
                    let l = s.acquire(m, Duration::from_secs(20)).expect("acquire");
                    std::thread::sleep(Duration::from_micros((seed % 3000) as u64));
                    drop(l);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let peak = w.peak.load(Ordering::SeqCst) as u64;
    assert!(peak <= 10 * GB, "peak resident {} MB over a 10240 MB budget", peak / MB);
    let st = s.status();
    assert!(st["models"].as_array().unwrap().iter().all(|m| m["leases"] == 0));
    assert!(st["used_mb"].as_u64().unwrap() <= 10 * 1024);
}

/// A model that can give back up to `max_release` of its memory while it stays up (fastqwen).
struct Partial {
    w: Arc<World>,
    max_release: i64,
    released: AtomicI64,
    managed: bool,
    /// Answer release with the total released so far, as fastqwen does.
    reports_total: bool,
}

impl Backend for Partial {
    fn load(&self) -> Result<()> {
        bail!("started by hand")
    }
    fn unload(&self) -> Result<()> {
        bail!("not stopped")
    }
    fn probe(&self) -> Option<bool> {
        Some(true)
    }
    fn managed(&self) -> bool {
        self.managed
    }
    fn can_release(&self) -> bool {
        true
    }
    fn release(&self, bytes: u64) -> Result<u64> {
        let have = self.max_release - self.released.load(Ordering::SeqCst);
        let n = (bytes as i64).min(have).max(0);
        self.released.fetch_add(n, Ordering::SeqCst);
        self.w.resident.fetch_sub(n, Ordering::SeqCst);
        self.w.log.lock().unwrap().push(format!("release {} MB", n / MB as i64));
        Ok(if self.reports_total { self.released.load(Ordering::SeqCst) as u64 } else { n as u64 })
    }
    fn restore(&self) -> Result<()> {
        let n = self.released.swap(0, Ordering::SeqCst);
        let now = self.w.resident.fetch_add(n, Ordering::SeqCst) + n;
        self.w.peak.fetch_max(now, Ordering::SeqCst);
        self.w.log.lock().unwrap().push(format!("restore {} MB", n / MB as i64));
        Ok(())
    }
    fn released(&self) -> Option<u64> {
        Some(self.released.load(Ordering::SeqCst) as u64)
    }
}

fn add_partial(s: &Scheduler, w: &Arc<World>, gb: u64, releasable_gb: u64) -> Arc<Partial> {
    let part = Arc::new(Partial { w: w.clone(), max_release: (releasable_gb * GB) as i64, released: AtomicI64::new(0), managed: false, reports_total: false });
    w.resident.fetch_add((gb * GB) as i64, Ordering::SeqCst);
    s.register("llm", "llm", Policy { cost_mb: gb * 1024, priority: 10, ..p() }, part.clone());
    part
}

#[test]
fn partial_release_makes_exactly_the_room_needed_and_the_next_lease_takes_it_back() {
    let (s, w) = setup(10);
    add_partial(&s, &w, 8, 6);
    add(&s, &w, "img", 4, p());
    // img (4 GB) next to the 8 GB LLM in a 10 GB budget: 2 GB of the LLM's weights are released.
    let l = s.acquire("img", T).unwrap();
    assert_eq!(log(&w), ["release 2048 MB", "load img"]);
    assert!(s.status()["used_mb"].as_u64().unwrap() <= 10 * 1024);
    let llm = s.status()["models"].as_array().unwrap().iter().find(|m| m["name"] == "llm").unwrap().clone();
    assert_eq!((llm["state"].as_str(), llm["released_mb"].as_u64()), (Some("loaded"), Some(2048)));
    // The LLM is wanted while img is in use: it waits (img is leased) ...
    let s2 = s.clone();
    let h = std::thread::spawn(move || s2.acquire("llm", T).map(|_| ()));
    std::thread::sleep(Duration::from_millis(200));
    assert!(!log(&w).iter().any(|x| x.starts_with("restore")), "{:?}", log(&w));
    // ... and once img is idle, img is unloaded and the LLM's weights come back.
    drop(l);
    h.join().unwrap().unwrap();
    assert_eq!(log(&w)[2..], ["unload img", "restore 2048 MB"]);
    assert!(w.peak.load(Ordering::SeqCst) as u64 <= 10 * GB, "peak {} MB", w.peak.load(Ordering::SeqCst) as u64 / MB);
}

#[test]
fn partial_release_stops_at_what_the_model_can_give() {
    let (s, w) = setup(10);
    add_partial(&s, &w, 8, 1); // only 1 GB releasable (keep_layers)
    add(&s, &w, "img", 4, p());
    let e = s.acquire("img", Duration::from_millis(300)).err().unwrap().to_string();
    assert!(e.contains("timed out"), "{e}");
    assert_eq!(log(&w), ["release 2048 MB", "release 0 MB"].map(|x| x.replace("2048", "1024")));
}

#[test]
fn a_restore_by_someone_else_is_noticed() {
    let (s, w) = setup(10);
    let llm = add_partial(&s, &w, 8, 6);
    add(&s, &w, "img", 4, Policy { transient: true, ..p() });
    drop(s.acquire("img", T).unwrap());
    assert_eq!(s.status()["used_mb"].as_u64().unwrap(), 6 * 1024);
    llm.restore().unwrap(); // another client's request restored it
    s.tick();
    assert_eq!(s.status()["used_mb"].as_u64().unwrap(), 8 * 1024);
}

#[test]
fn a_backend_reporting_its_total_does_not_make_release_loop() {
    // System memory stays low (something outside Buer holds it): after the one release that
    // frees memory, a repeat that frees nothing must count as exhausted, not as progress.
    let (s, w) = setup(20);
    let part = Arc::new(Partial { w: w.clone(), max_release: (3 * GB) as i64, released: AtomicI64::new(0), managed: false, reports_total: true });
    w.resident.fetch_add((8 * GB) as i64, Ordering::SeqCst);
    s.register("llm", "llm", Policy { cost_mb: 8 * 1024, priority: 10, ..p() }, part);
    add(&s, &w, "img", 4, p());
    w.avail.store(GB, Ordering::SeqCst);
    let e = s.acquire("img", Duration::from_millis(400)).err().map(|e| e.to_string());
    let releases = log(&w).iter().filter(|x| x.starts_with("release")).count();
    assert!(releases <= 2, "{releases} release calls: {:?}", &log(&w)[..log(&w).len().min(6)]);
    // Unmanaged LLM, nothing else to free: the request fits the budget and loads anyway.
    assert!(e.is_none() || e.as_deref().unwrap().contains("timed out"), "{e:?}");
}
