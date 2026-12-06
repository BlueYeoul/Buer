//! The scheduler: decides which models are resident within a memory budget.
//!
//! A caller takes a [`Lease`] on a model for as long as it uses it. A leased model is never
//! unloaded. When a load does not fit, idle models are unloaded in order of priority, then
//! least recent use; if leases keep too much memory busy, the request waits (first come,
//! first served) until leases are returned or its timeout passes. Idle models are unloaded
//! after their idle time, and when the system itself runs short of memory.

use crate::mem::{self, MB};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// How a model is brought into and out of memory.
pub trait Backend: Send + Sync {
    fn load(&self) -> Result<()>;
    fn unload(&self) -> Result<()>;
    /// Whether it is resident right now, for models that can change state outside the
    /// scheduler (another process, a daemon with its own idle timer). None: trust the scheduler.
    fn probe(&self) -> Option<bool> {
        None
    }
    /// Measured memory of the resident model, when the backend can tell (a process's footprint).
    fn footprint(&self) -> Option<u64> {
        None
    }
    /// Where to reach it while loaded (a URL or socket), if it is a service.
    fn endpoint(&self) -> Option<String> {
        None
    }
    /// False for models Buer only observes (started by someone else): never loaded or unloaded.
    fn managed(&self) -> bool {
        true
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Policy {
    /// Expected resident size; the measured footprint replaces it when larger.
    pub cost_mb: u64,
    /// Higher stays longer when memory is needed.
    #[serde(default)]
    pub priority: i32,
    /// Unload after this long without a lease (0: only when memory is needed).
    #[serde(default)]
    pub idle_secs: u64,
    /// Never unloaded by the scheduler.
    #[serde(default)]
    pub pinned: bool,
    /// Resident only while leased (one-shot jobs such as an image-generation command).
    #[serde(default)]
    pub transient: bool,
}

impl Default for Policy {
    fn default() -> Self {
        Policy { cost_mb: 1024, priority: 0, idle_secs: 300, pinned: false, transient: false }
    }
}

pub trait SystemMemory: Send + Sync {
    fn available(&self) -> u64;
}

pub struct MacMemory;
impl SystemMemory for MacMemory {
    fn available(&self) -> u64 {
        mem::available_bytes()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum St {
    Unloaded,
    Loading,
    Loaded,
    Unloading,
}

struct Entry {
    name: String,
    kind: String,
    policy: Policy,
    backend: Arc<dyn Backend>,
    state: St,
    leases: usize,
    last_used: Instant,
    measured: Option<u64>,
    loads: u64,
    evictions: u64,
    load_ms: Option<u64>,
    error: Option<String>,
    /// Unloading failed: do not pick it as a victim again.
    stuck: bool,
}

impl Entry {
    /// What the model counts against the budget: its measured size once it is loaded (an
    /// estimate can be far off: mmap'd weights page in on demand), else the `cost_mb` estimate.
    fn cost(&self) -> u64 {
        match (self.state, self.measured) {
            (St::Loaded, Some(m)) => m,
            _ => self.policy.cost_mb * MB,
        }
    }
    fn holds_memory(&self) -> bool {
        matches!(self.state, St::Loading | St::Loaded | St::Unloading)
    }
}

struct State {
    models: Vec<Entry>,
    next_ticket: u64,
    waiting: VecDeque<u64>,
    log: VecDeque<String>,
}

pub struct Scheduler {
    st: Mutex<State>,
    cv: Condvar,
    budget: u64,
    reserve: u64,
    sys: Box<dyn SystemMemory>,
    started: Instant,
}

/// Use of a loaded model. Dropping it returns the model to the scheduler.
pub struct Lease {
    sched: Arc<Scheduler>,
    name: String,
    endpoint: Option<String>,
}

impl Lease {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn endpoint(&self) -> Option<&str> {
        self.endpoint.as_deref()
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.sched.release(&self.name);
    }
}

impl Scheduler {
    /// `budget`: bytes the models may use together; `reserve`: system memory to keep free.
    pub fn new(budget: u64, reserve: u64, sys: Box<dyn SystemMemory>) -> Arc<Scheduler> {
        Arc::new(Scheduler {
            st: Mutex::new(State { models: vec![], next_ticket: 0, waiting: VecDeque::new(), log: VecDeque::new() }),
            cv: Condvar::new(),
            budget,
            reserve,
            sys,
            started: Instant::now(),
        })
    }

    pub fn budget(&self) -> u64 {
        self.budget
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn note(&self, g: &mut State, msg: String) {
        let line = format!("{:>8.1}s {msg}", self.started.elapsed().as_secs_f64());
        if std::env::var_os("BUER_MODELS_LOG").is_some() {
            eprintln!("[models] {line}");
        }
        g.log.push_back(line);
        while g.log.len() > 200 {
            g.log.pop_front();
        }
    }

    pub fn register(&self, name: &str, kind: &str, policy: Policy, backend: Arc<dyn Backend>) {
        let state = if backend.probe() == Some(true) { St::Loaded } else { St::Unloaded };
        let measured = if state == St::Loaded { backend.footprint() } else { None };
        let mut g = self.lock();
        g.models.retain(|e| e.name != name);
        g.models.push(Entry {
            name: name.into(),
            kind: kind.into(),
            policy,
            backend,
            state,
            leases: 0,
            last_used: Instant::now(),
            measured,
            loads: 0,
            evictions: 0,
            load_ms: None,
            error: None,
            stuck: false,
        });
    }

    /// Add a line to the scheduler's log.
    pub fn record(&self, msg: impl Into<String>) {
        let mut g = self.lock();
        self.note(&mut g, msg.into());
    }

    /// Models of one kind (e.g. "image"), in registration order.
    pub fn of_kind(&self, kind: &str) -> Vec<String> {
        self.lock().models.iter().filter(|e| e.kind == kind).map(|e| e.name.clone()).collect()
    }

    /// The model serving `url` (an LLM base URL such as http://127.0.0.1:23546/v1, or an
    /// `lfm:` URL for the lfm daemon).
    pub fn find_endpoint(&self, url: &str) -> Option<String> {
        let want = normalize_endpoint(url);
        self.lock().models.iter().find(|e| e.backend.endpoint().is_some_and(|ep| normalize_endpoint(&ep) == want)).map(|e| e.name.clone())
    }

    pub fn names(&self) -> Vec<String> {
        self.lock().models.iter().map(|e| e.name.clone()).collect()
    }

    fn idx(g: &State, name: &str) -> Option<usize> {
        g.models.iter().position(|e| e.name == name)
    }

    fn used(g: &State) -> u64 {
        g.models.iter().filter(|e| e.holds_memory()).map(Entry::cost).sum()
    }

    /// The model to unload first: idle, managed, not pinned; lowest priority, then least recent.
    fn victim(g: &State, except: usize) -> Option<usize> {
        g.models
            .iter()
            .enumerate()
            .filter(|(i, e)| *i != except && e.state == St::Loaded && e.leases == 0 && !e.policy.pinned && !e.stuck && e.backend.managed())
            .min_by_key(|(_, e)| (e.policy.priority, e.last_used))
            .map(|(i, _)| i)
    }

    /// Unload model `i` (lock released while the backend works). Returns the guard.
    fn evict<'a>(&'a self, mut g: MutexGuard<'a, State>, i: usize, why: &str) -> MutexGuard<'a, State> {
        let (name, backend, cost) = (g.models[i].name.clone(), g.models[i].backend.clone(), g.models[i].cost());
        g.models[i].state = St::Unloading;
        self.note(&mut g, format!("unload {name} ({} MB): {why}", cost / MB));
        drop(g);
        let r = backend.unload();
        let mut g = self.lock();
        if let Some(i) = Self::idx(&g, &name) {
            match r {
                Ok(()) => {
                    let e = &mut g.models[i];
                    e.state = St::Unloaded;
                    e.evictions += 1;
                }
                Err(err) => {
                    let e = &mut g.models[i];
                    e.state = St::Loaded;
                    e.stuck = true;
                    e.error = Some(format!("unload failed: {err:#}"));
                    self.note(&mut g, format!("unload {name} failed: {err:#}"));
                }
            }
        }
        self.cv.notify_all();
        g
    }

    /// Apply what a probe saw, unless the scheduler is in the middle of changing the model.
    fn apply_probe(e: &mut Entry, up: Option<bool>, size: Option<u64>) {
        if !matches!(e.state, St::Loading | St::Unloading) && e.leases == 0 {
            if let Some(up) = up {
                e.state = if up { St::Loaded } else { St::Unloaded };
            }
        }
        if e.state == St::Loaded {
            if let Some(f) = size {
                e.measured = Some(f);
            }
        }
    }

    /// Probe a model the scheduler does not control (it may have been started or stopped by
    /// hand). The probe talks to the outside world, so it runs without the lock.
    fn probe_external<'a>(&'a self, g: MutexGuard<'a, State>, i: usize) -> MutexGuard<'a, State> {
        let e = &g.models[i];
        if e.backend.managed() || matches!(e.state, St::Loading | St::Unloading) || e.leases > 0 {
            return g;
        }
        let (name, backend) = (e.name.clone(), e.backend.clone());
        drop(g);
        let up = backend.probe();
        let size = if up == Some(true) { backend.footprint() } else { None };
        let mut g = self.lock();
        if let Some(i) = Self::idx(&g, &name) {
            Self::apply_probe(&mut g.models[i], up, size);
        }
        g
    }

    /// Lease `name`, loading it (and making room) if needed. Waits up to `timeout`.
    pub fn acquire(self: &Arc<Self>, name: &str, timeout: Duration) -> Result<Lease> {
        let deadline = Instant::now() + timeout;
        let mut g = self.lock();
        let ticket = g.next_ticket;
        g.next_ticket += 1;
        g.waiting.push_back(ticket);
        let (mut g, result) = self.acquire_inner(g, name, ticket, deadline);
        g.waiting.retain(|t| *t != ticket);
        self.cv.notify_all();
        drop(g);
        let endpoint = result?;
        Ok(Lease { sched: self.clone(), name: name.into(), endpoint })
    }

    /// The acquisition loop. The guard is passed by value so that unloading, loading and
    /// waiting can release the lock and take it back.
    fn acquire_inner<'a>(&'a self, mut g: MutexGuard<'a, State>, name: &str, ticket: u64, deadline: Instant) -> (MutexGuard<'a, State>, Result<Option<String>>) {
        loop {
            let Some(i) = Self::idx(&g, name) else { return (g, Err(anyhow::anyhow!("unknown model `{name}`"))) };
            g = self.probe_external(g, i);
            let Some(i) = Self::idx(&g, name) else { continue };
            match g.models[i].state {
                St::Loaded => {
                    let e = &mut g.models[i];
                    e.leases += 1;
                    e.last_used = Instant::now();
                    let ep = e.backend.endpoint();
                    return (g, Ok(ep));
                }
                St::Loading | St::Unloading => {}
                St::Unloaded => {
                    if !g.models[i].backend.managed() {
                        return (g, Err(anyhow::anyhow!("`{name}` is not running, and Buer does not start it (it is marked external)")));
                    }
                    let need = g.models[i].cost();
                    if need > self.budget {
                        return (g, Err(anyhow::anyhow!("`{name}` needs {} MB but the model budget is {} MB", need / MB, self.budget / MB)));
                    }
                    let head = g.waiting.front() == Some(&ticket);
                    let fits = Self::used(&g) + need <= self.budget;
                    if fits {
                        // Fits the budget; also leave the system its reserve when we can.
                        if self.sys.available().saturating_sub(self.reserve) < need {
                            if let Some(v) = Self::victim(&g, i) {
                                g = self.evict(g, v, &format!("system memory low for {name}"));
                                continue;
                            }
                        }
                        return self.load_inner(g, i);
                    }
                    if head {
                        // Make room: the oldest waiter unloads idle models one at a time.
                        if let Some(v) = Self::victim(&g, i) {
                            g = self.evict(g, v, &format!("{name} needs {} MB", need / MB));
                            continue;
                        }
                    }
                }
            }
            let now = Instant::now();
            if now >= deadline {
                let busy: Vec<String> = g.models.iter().filter(|e| e.leases > 0).map(|e| format!("{} ({} MB, {} in use)", e.name, e.cost() / MB, e.leases)).collect();
                let msg = format!("timed out waiting for memory for `{name}`; busy: {}", if busy.is_empty() { "nothing (another load is in progress)".into() } else { busy.join(", ") });
                return (g, Err(anyhow::anyhow!(msg)));
            }
            g = self.cv.wait_timeout(g, deadline - now).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    fn load_inner<'a>(&'a self, mut g: MutexGuard<'a, State>, i: usize) -> (MutexGuard<'a, State>, Result<Option<String>>) {
        g.models[i].state = St::Loading;
        let (name, backend, cost) = (g.models[i].name.clone(), g.models[i].backend.clone(), g.models[i].cost());
        let used = Self::used(&g);
        self.note(&mut g, format!("load {name} ({} MB; {} / {} MB in use)", cost / MB, used / MB, self.budget / MB));
        drop(g);
        let before = mem::self_footprint();
        let t = Instant::now();
        let r = backend.load();
        let ms = t.elapsed().as_millis() as u64;
        let delta = mem::self_footprint().saturating_sub(before);
        let mut g = self.lock();
        let Some(i) = Self::idx(&g, &name) else { return (g, Err(anyhow::anyhow!("`{name}` was removed while loading"))) };
        let out = match r {
            Ok(()) => {
                let e = &mut g.models[i];
                e.state = St::Loaded;
                e.leases += 1;
                e.loads += 1;
                e.last_used = Instant::now();
                e.load_ms = Some(ms);
                e.error = None;
                e.stuck = false;
                e.measured = e.backend.footprint().or((delta > 64 * MB).then_some(delta));
                let endpoint = e.backend.endpoint();
                let measured = e.measured;
                self.note(&mut g, format!("loaded {name} in {ms} ms{}", measured.map(|m| format!(", measured {} MB", m / MB)).unwrap_or_default()));
                Ok(endpoint)
            }
            Err(err) => {
                let e = &mut g.models[i];
                e.state = St::Unloaded;
                e.error = Some(format!("{err:#}"));
                self.note(&mut g, format!("load {name} failed: {err:#}"));
                Err(err.context(format!("load `{name}`")))
            }
        };
        self.cv.notify_all();
        (g, out)
    }

    fn release(&self, name: &str) {
        let mut g = self.lock();
        let Some(i) = Self::idx(&g, name) else { return };
        let e = &mut g.models[i];
        e.leases = e.leases.saturating_sub(1);
        e.last_used = Instant::now();
        if e.leases == 0 && e.policy.transient && e.state == St::Loaded {
            g = self.evict(g, i, "transient job finished");
        }
        self.cv.notify_all();
        drop(g);
    }

    /// Load without keeping a lease.
    pub fn preload(self: &Arc<Self>, name: &str, timeout: Duration) -> Result<()> {
        drop(self.acquire(name, timeout)?);
        Ok(())
    }

    /// Unload now, if nobody holds it.
    pub fn unload(&self, name: &str) -> Result<()> {
        let g = self.lock();
        let Some(i) = Self::idx(&g, name) else { bail!("unknown model `{name}`") };
        let e = &g.models[i];
        if e.leases > 0 {
            bail!("`{name}` is in use ({} leases)", e.leases);
        }
        if e.state != St::Loaded {
            return Ok(());
        }
        if !e.backend.managed() {
            bail!("`{name}` is external; Buer does not stop it");
        }
        drop(self.evict(g, i, "requested"));
        Ok(())
    }

    /// Housekeeping: refresh external state and sizes, unload idle models, relieve pressure.
    pub fn tick(&self) {
        // Probe every model (a managed server may have crashed, an external one may have
        // been started or stopped) without holding the lock.
        let backends: Vec<(String, Arc<dyn Backend>)> = self.lock().models.iter().map(|e| (e.name.clone(), e.backend.clone())).collect();
        let seen: Vec<(String, Option<bool>, Option<u64>)> = backends
            .into_iter()
            .map(|(n, b)| {
                let up = b.probe();
                let size = if up != Some(false) { b.footprint() } else { None };
                (n, up, size)
            })
            .collect();
        let mut g = self.lock();
        for (n, up, size) in seen {
            if let Some(i) = Self::idx(&g, &n) {
                Self::apply_probe(&mut g.models[i], up, size);
            }
        }
        loop {
            let now = Instant::now();
            let idle = g.models.iter().position(|e| {
                e.state == St::Loaded && e.leases == 0 && !e.policy.pinned && !e.stuck && e.backend.managed() && e.policy.idle_secs > 0 && now.duration_since(e.last_used) >= Duration::from_secs(e.policy.idle_secs)
            });
            match idle {
                Some(i) => g = self.evict(g, i, "idle"),
                None => break,
            }
        }
        while self.sys.available() < self.reserve {
            match Self::victim(&g, usize::MAX) {
                Some(v) => g = self.evict(g, v, "system memory pressure"),
                None => break,
            }
        }
    }

    /// Stop every model Buer started (modeld exiting). External models are left alone.
    pub fn shutdown(&self) {
        let mut g = self.lock();
        while let Some(i) = g.models.iter().position(|e| e.state == St::Loaded && e.backend.managed() && !e.stuck) {
            g = self.evict(g, i, "shutting down");
        }
    }

    pub fn spawn_reaper(self: &Arc<Self>, period: Duration) {
        let s = Arc::downgrade(self);
        std::thread::Builder::new()
            .name("buer-models-reaper".into())
            .spawn(move || loop {
                std::thread::sleep(period);
                match s.upgrade() {
                    Some(s) => s.tick(),
                    None => return,
                }
            })
            .expect("spawn reaper");
    }

    pub fn status(&self) -> Value {
        let g = self.lock();
        let now = Instant::now();
        let models: Vec<Value> = g
            .models
            .iter()
            .map(|e| {
                json!({
                    "name": e.name, "kind": e.kind,
                    "state": format!("{:?}", e.state).to_lowercase(),
                    "leases": e.leases, "cost_mb": e.cost() / MB, "estimate_mb": e.policy.cost_mb, "measured_mb": e.measured.map(|m| m / MB),
                    "priority": e.policy.priority, "pinned": e.policy.pinned, "transient": e.policy.transient,
                    "managed": e.backend.managed(), "idle_s": now.duration_since(e.last_used).as_secs(),
                    "loads": e.loads, "evictions": e.evictions, "load_ms": e.load_ms, "error": e.error,
                    "endpoint": if e.state == St::Loaded { e.backend.endpoint() } else { None },
                })
            })
            .collect();
        json!({
            "budget_mb": self.budget / MB, "used_mb": Self::used(&g) / MB, "reserve_mb": self.reserve / MB,
            "system_available_mb": self.sys.available() / MB, "physical_mb": mem::physical_bytes() / MB,
            "waiting": g.waiting.len(), "models": models, "log": g.log.iter().rev().take(20).collect::<Vec<_>>(),
        })
    }
}

/// Compare endpoints loosely: scheme-less host:port, `localhost` = 127.0.0.1, no trailing
/// slash or `/v1`. Every `lfm:` URL means the one lfm daemon.
pub fn normalize_endpoint(url: &str) -> String {
    let u = url.trim().to_ascii_lowercase();
    if u.starts_with("lfm") {
        return "lfm".into();
    }
    let u = u.split("://").last().unwrap_or(&u).trim_end_matches('/');
    let u = u.strip_suffix("/v1").unwrap_or(u).trim_end_matches('/');
    u.replace("localhost", "127.0.0.1")
}
