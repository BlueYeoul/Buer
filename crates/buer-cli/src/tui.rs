//! The interactive terminal: a raw-mode line editor (UTF-8 and IME aware, history, bracketed
//! paste, a `/` command menu) and the output side (a spinner while the model works, tool
//! blocks with a short preview and the full output on Ctrl+O, answers rendered from streamed
//! markdown, a usage line per turn, approvals). Model and tool text is shown as printable
//! content only: terminal control characters never reach the terminal.

use buer_agent::tools::{Approver, Event, Stage, Todo};
use serde_json::Value;
use std::io::Write;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------- terminal basics

/// Display cells of one character (East Asian wide = 2, combining = 0).
pub fn width(c: char) -> usize {
    let u = c as u32;
    if u < 0x20 || (0x7f..0xa0).contains(&u) {
        return 0;
    }
    if matches!(u, 0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05BD | 0x0610..=0x061A | 0x064B..=0x065F | 0x0E31 | 0x0E34..=0x0E3A | 0x0E47..=0x0E4E
        | 0x1160..=0x11FF | 0x200B..=0x200F | 0x2028..=0x202E | 0x2060..=0x2064 | 0x20D0..=0x20FF | 0xD7B0..=0xD7FF | 0xFE00..=0xFE0F | 0xFE20..=0xFE2F | 0xE0100..=0xE01EF)
    {
        return 0;
    }
    if matches!(u, 0x1100..=0x115F | 0x231A..=0x231B | 0x2329..=0x232A | 0x23E9..=0x23EC | 0x23F0 | 0x23F3 | 0x25FD..=0x25FE | 0x2614..=0x2615 | 0x2648..=0x2653
        | 0x267F | 0x2693 | 0x26A1 | 0x26AA..=0x26AB | 0x26BD..=0x26BE | 0x26C4..=0x26C5 | 0x26CE | 0x26D4 | 0x26EA | 0x26F2..=0x26F3 | 0x26F5 | 0x26FA | 0x26FD
        | 0x2705 | 0x270A..=0x270B | 0x2728 | 0x274C | 0x274E | 0x2753..=0x2755 | 0x2757 | 0x2795..=0x2797 | 0x27B0 | 0x27BF | 0x2B1B..=0x2B1C | 0x2B50 | 0x2B55
        | 0x2E80..=0x303E | 0x3041..=0x33FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xA000..=0xA4CF | 0xA960..=0xA97F | 0xAC00..=0xD7A3 | 0xF900..=0xFAFF
        | 0xFE10..=0xFE19 | 0xFE30..=0xFE6F | 0xFF00..=0xFF60 | 0xFFE0..=0xFFE6 | 0x1F004 | 0x1F0CF | 0x1F18E | 0x1F191..=0x1F19A | 0x1F200..=0x1F251
        | 0x1F300..=0x1F64F | 0x1F680..=0x1F6FF | 0x1F7E0..=0x1F7EB | 0x1F900..=0x1F9FF | 0x1FA70..=0x1FAFF | 0x20000..=0x3FFFD)
    {
        return 2;
    }
    1
}

pub fn str_width(s: &str) -> usize {
    s.chars().map(width).sum()
}

/// Printable content only: drops C0/C1 controls (so no escape sequence from a model or a tool
/// can reach the terminal), keeps newlines and tabs.
pub fn clean(s: &str) -> String {
    s.chars().filter(|&c| c == '\n' || c == '\t' || !(c < ' ' || ('\u{7f}'..='\u{9f}').contains(&c))).collect()
}

/// Clip to `cells` display cells, with an ellipsis when something was cut.
pub fn clip(s: &str, cells: usize) -> String {
    if str_width(s) <= cells {
        return s.to_string();
    }
    let mut out = String::new();
    let mut used = 0;
    for c in s.chars() {
        let w = width(c);
        if used + w + 1 > cells {
            break;
        }
        out.push(c);
        used += w;
    }
    out.push('…');
    out
}

pub fn size() -> (usize, usize) {
    let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
    let ok = unsafe { libc::ioctl(libc::STDERR_FILENO, libc::TIOCGWINSZ, &mut ws) } == 0;
    if !ok || ws.ws_col == 0 {
        return (80, 24);
    }
    (ws.ws_col as usize, ws.ws_row.max(1) as usize)
}

pub fn is_tty() -> bool {
    std::env::var("TERM").map(|t| t != "dumb").unwrap_or(false) && [0, 1, 2].iter().all(|&fd| unsafe { libc::isatty(fd) } == 1)
}

pub(crate) fn emit(s: &str) {
    let mut e = std::io::stderr().lock();
    let _ = e.write_all(s.as_bytes());
    let _ = e.flush();
}

/// A terminal in raw mode until dropped.
pub(crate) struct Raw {
    fd: i32,
    saved: libc::termios,
}

impl Raw {
    pub(crate) fn enter(fd: i32, keep_signals: bool) -> Option<Raw> {
        let mut t: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(fd, &mut t) } != 0 {
            return None;
        }
        let saved = t;
        t.c_lflag &= !(libc::ECHO | libc::ICANON | libc::IEXTEN);
        if !keep_signals {
            t.c_lflag &= !libc::ISIG;
        }
        t.c_iflag &= !(libc::IXON | libc::ICRNL);
        t.c_cc[libc::VMIN] = 1;
        t.c_cc[libc::VTIME] = 0;
        if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &t) } != 0 {
            return None;
        }
        Some(Raw { fd, saved })
    }
}

impl Drop for Raw {
    fn drop(&mut self) {
        unsafe { libc::tcsetattr(self.fd, libc::TCSANOW, &self.saved) };
    }
}

/// While a turn runs: keystrokes are not echoed into the output (Ctrl+C still interrupts).
pub struct Quiet(#[allow(dead_code)] Option<Raw>);

impl Quiet {
    pub fn new() -> Quiet {
        let mut t: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(0, &mut t) } != 0 {
            return Quiet(None);
        }
        let saved = t;
        t.c_lflag &= !libc::ECHO;
        if unsafe { libc::tcsetattr(0, libc::TCSANOW, &t) } != 0 {
            return Quiet(None);
        }
        Quiet(Some(Raw { fd: 0, saved }))
    }
}

extern "C" fn on_sigint(_: libc::c_int) {
    if buer_agent::interrupt::requested() {
        // A second Ctrl+C while the turn is still stopping: the default action (quit).
        unsafe { libc::signal(libc::SIGINT, libc::SIG_DFL) };
    } else {
        buer_agent::interrupt::request();
    }
}

/// Ctrl+C during the next turn interrupts it (a second one quits).
pub fn arm_interrupt() {
    buer_agent::interrupt::clear();
    unsafe { libc::signal(libc::SIGINT, on_sigint as *const () as usize) };
}

pub(crate) fn poll_read(fd: i32, timeout_ms: i32, buf: &mut Vec<u8>) -> std::io::Result<bool> {
    let mut p = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
    let r = unsafe { libc::poll(&mut p, 1, timeout_ms) };
    if r == 0 {
        return Ok(false);
    }
    if r < 0 {
        let e = std::io::Error::last_os_error();
        return if e.kind() == std::io::ErrorKind::Interrupted { Ok(false) } else { Err(e) };
    }
    let mut chunk = [0u8; 4096];
    let n = unsafe { libc::read(fd, chunk.as_mut_ptr() as *mut _, chunk.len()) };
    if n <= 0 {
        return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "end of input"));
    }
    buf.extend_from_slice(&chunk[..n as usize]);
    Ok(true)
}

// ---------------------------------------------------------------- keys

#[derive(Debug, Clone, PartialEq)]
pub enum Key {
    Text(String),
    Enter,
    Newline,
    Tab,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    WordLeft,
    WordRight,
    Backspace,
    Delete,
    DeleteWord,
    KillEnd,
    KillStart,
    CtrlC,
    CtrlD,
    CtrlL,
    CtrlO,
    Esc,
    Ignore,
}

const PASTE_START: &[u8] = b"\x1b[200~";
const PASTE_END: &[u8] = b"\x1b[201~";

/// Decode one key from the front of `b`: the key and the bytes it used, or None when more
/// bytes are needed (an escape sequence, a paste or a UTF-8 character cut in the middle).
pub fn decode(b: &[u8]) -> Option<(Key, usize)> {
    let &first = b.first()?;
    match first {
        27 => {
            if b.len() == 1 {
                return None;
            }
            if b.starts_with(PASTE_START) {
                let rest = &b[PASTE_START.len()..];
                let end = rest.windows(PASTE_END.len()).position(|w| w == PASTE_END)?;
                let text = String::from_utf8_lossy(&rest[..end]).replace("\r\n", "\n").replace('\r', "\n");
                return Some((Key::Text(text), PASTE_START.len() + end + PASTE_END.len()));
            }
            if PASTE_START.starts_with(b) {
                return None;
            }
            match b[1] {
                b'[' | b'O' => {
                    let mut i = 2;
                    while i < b.len() && i < 32 {
                        if (0x40..=0x7e).contains(&b[i]) {
                            let body = std::str::from_utf8(&b[2..=i]).unwrap_or("");
                            let k = match body {
                                "A" => Key::Up,
                                "B" => Key::Down,
                                "C" => Key::Right,
                                "D" => Key::Left,
                                "H" | "1~" | "7~" => Key::Home,
                                "F" | "4~" | "8~" => Key::End,
                                "3~" => Key::Delete,
                                "1;3D" | "1;5D" | "1;9D" => Key::WordLeft,
                                "1;3C" | "1;5C" | "1;9C" => Key::WordRight,
                                _ => Key::Ignore,
                            };
                            return Some((k, i + 1));
                        }
                        i += 1;
                    }
                    if i >= 32 {
                        Some((Key::Ignore, i))
                    } else {
                        None
                    }
                }
                b'b' => Some((Key::WordLeft, 2)),
                b'f' => Some((Key::WordRight, 2)),
                127 | 8 => Some((Key::DeleteWord, 2)),
                b'\r' | b'\n' => Some((Key::Newline, 2)),
                27 => Some((Key::Esc, 1)),
                _ => Some((Key::Ignore, 2)),
            }
        }
        1 => Some((Key::Home, 1)),
        2 => Some((Key::Left, 1)),
        3 => Some((Key::CtrlC, 1)),
        4 => Some((Key::CtrlD, 1)),
        5 => Some((Key::End, 1)),
        6 => Some((Key::Right, 1)),
        8 | 127 => Some((Key::Backspace, 1)),
        9 => Some((Key::Tab, 1)),
        10 => Some((Key::Newline, 1)),
        11 => Some((Key::KillEnd, 1)),
        12 => Some((Key::CtrlL, 1)),
        13 => Some((Key::Enter, 1)),
        14 => Some((Key::Down, 1)),
        15 => Some((Key::CtrlO, 1)),
        16 => Some((Key::Up, 1)),
        21 => Some((Key::KillStart, 1)),
        23 => Some((Key::DeleteWord, 1)),
        0..=31 => Some((Key::Ignore, 1)),
        _ => {
            // A printable burst (IMEs often commit several characters at once), up to the last
            // complete UTF-8 character.
            let n = b.iter().position(|&c| c < 32 || c == 127).unwrap_or(b.len());
            let s = &b[..n];
            let valid = match std::str::from_utf8(s) {
                Ok(_) => n,
                Err(e) if e.error_len().is_none() => e.valid_up_to(),
                Err(e) => e.valid_up_to() + e.error_len().unwrap_or(1),
            };
            if valid == 0 {
                return None;
            }
            Some((Key::Text(String::from_utf8_lossy(&s[..valid]).into_owned()), valid))
        }
    }
}

// ---------------------------------------------------------------- line editor

pub const COMMANDS: &[(&str, &str)] = &[
    ("/help", "List commands and keys"),
    ("/new", "Start a new conversation"),
    ("/todos", "Show the current plan"),
    ("/status", "Models and memory"),
    ("/output", "Show the last tool output in full"),
    ("/setup", "macOS permissions and approvals"),
    ("/speak", "Toggle reading answers aloud"),
    ("/listen", "Speak one message"),
    ("/exit", "Quit"),
];

#[derive(Debug, PartialEq)]
pub enum Action {
    None,
    Submit(String),
    Eof,
    ShowOutput,
    ClearScreen,
}

#[derive(Default)]
pub struct Editor {
    pub text: Vec<char>,
    pub cursor: usize,
    pub history: Vec<String>,
    hist_at: usize,
    draft: Vec<char>,
    pub sel: usize,
    pub quit_hint: bool,
}

impl Editor {
    pub fn with_history(history: Vec<String>) -> Editor {
        Editor { hist_at: history.len(), history, ..Default::default() }
    }

    pub fn line(&self) -> String {
        self.text.iter().collect()
    }

    /// The commands matching what is typed (`/` and no space yet).
    pub fn menu(&self) -> Vec<(&'static str, &'static str)> {
        let t = self.line();
        if !t.starts_with('/') || t.contains(char::is_whitespace) {
            return vec![];
        }
        if let Some(c) = COMMANDS.iter().find(|c| c.0 == t) {
            return vec![*c];
        }
        COMMANDS.iter().filter(|c| c.0.starts_with(&t)).copied().collect()
    }

    fn set(&mut self, s: &str) {
        self.text = s.chars().collect();
        self.cursor = self.text.len();
    }

    fn word_left(&self) -> usize {
        let mut i = self.cursor;
        while i > 0 && self.text[i - 1].is_whitespace() {
            i -= 1;
        }
        while i > 0 && !self.text[i - 1].is_whitespace() {
            i -= 1;
        }
        i
    }

    fn word_right(&self) -> usize {
        let mut i = self.cursor;
        while i < self.text.len() && self.text[i].is_whitespace() {
            i += 1;
        }
        while i < self.text.len() && !self.text[i].is_whitespace() {
            i += 1;
        }
        i
    }

    pub fn apply(&mut self, k: Key) -> Action {
        let before = self.text.clone();
        let menu = self.menu();
        if k != Key::CtrlC {
            self.quit_hint = false;
        }
        match k {
            Key::Text(s) => {
                let ins: Vec<char> = s.chars().filter(|&c| c == '\n' || c == '\t' || !c.is_control()).collect();
                let n = ins.len();
                self.text.splice(self.cursor..self.cursor, ins);
                self.cursor += n;
            }
            Key::Newline => {
                self.text.insert(self.cursor, '\n');
                self.cursor += 1;
            }
            Key::Left => self.cursor = self.cursor.saturating_sub(1),
            Key::Right => self.cursor = (self.cursor + 1).min(self.text.len()),
            Key::Home => self.cursor = 0,
            Key::End => self.cursor = self.text.len(),
            Key::WordLeft => self.cursor = self.word_left(),
            Key::WordRight => self.cursor = self.word_right(),
            Key::Backspace if self.cursor > 0 => {
                self.cursor -= 1;
                self.text.remove(self.cursor);
            }
            Key::Delete if self.cursor < self.text.len() => {
                self.text.remove(self.cursor);
            }
            Key::DeleteWord => {
                let to = self.word_left();
                self.text.drain(to..self.cursor);
                self.cursor = to;
            }
            Key::KillEnd => self.text.truncate(self.cursor),
            Key::KillStart => {
                self.text.drain(..self.cursor);
                self.cursor = 0;
            }
            Key::Up | Key::Down if !menu.is_empty() => {
                self.sel = if k == Key::Up { self.sel.saturating_sub(1) } else { (self.sel + 1).min(menu.len() - 1) };
                return Action::None;
            }
            Key::Up | Key::Down => {
                if self.hist_at == self.history.len() {
                    self.draft = self.text.clone();
                }
                self.hist_at = if k == Key::Up { self.hist_at.saturating_sub(1) } else { (self.hist_at + 1).min(self.history.len()) };
                let t: String = if self.hist_at == self.history.len() { self.draft.iter().collect() } else { self.history[self.hist_at].clone() };
                self.set(&t);
            }
            Key::Tab => {
                if let Some(c) = menu.get(self.sel) {
                    self.set(c.0);
                }
            }
            Key::Enter => {
                let line = match menu.get(self.sel) {
                    Some(c) => c.0.to_string(),
                    None => self.line(),
                };
                if !line.trim().is_empty() && self.history.last() != Some(&line) {
                    self.history.push(line.clone());
                }
                self.hist_at = self.history.len();
                self.text.clear();
                self.cursor = 0;
                self.sel = 0;
                return Action::Submit(line);
            }
            Key::CtrlC => {
                if self.text.is_empty() {
                    self.quit_hint = true;
                } else {
                    self.text.clear();
                    self.cursor = 0;
                    self.hist_at = self.history.len();
                }
            }
            Key::CtrlD if self.text.is_empty() => return Action::Eof,
            Key::CtrlD if self.cursor < self.text.len() => {
                self.text.remove(self.cursor);
            }
            Key::CtrlO => return Action::ShowOutput,
            Key::CtrlL => return Action::ClearScreen,
            _ => {}
        }
        if self.text != before {
            self.sel = 0;
        }
        Action::None
    }

    /// The input row: the part of the text around the cursor that fits `cells`, and the
    /// cursor's column inside it. Newlines and tabs show as ↵ and ⇥.
    pub fn view(&self, cells: usize) -> (String, usize) {
        let glyph = |c: char| match c {
            '\n' => '↵',
            '\t' => '⇥',
            c => c,
        };
        let mut start = self.cursor;
        let mut used = 0;
        while start > 0 {
            let w = width(glyph(self.text[start - 1]));
            if used + w > cells.saturating_sub(1) {
                break;
            }
            used += w;
            start -= 1;
        }
        let col = used;
        let mut end = self.cursor;
        while end < self.text.len() {
            let w = width(glyph(self.text[end]));
            if used + w > cells {
                break;
            }
            used += w;
            end += 1;
        }
        (self.text[start..end].iter().map(|&c| glyph(c)).collect(), col)
    }
}

// ---------------------------------------------------------------- streamed markdown

/// Renders markdown as it streams in, character by character: headings, bullets, quotes,
/// fenced code, `code` and **bold**. The output does not depend on how the text was split.
pub struct Md {
    color: bool,
    line_start: bool,
    first_line: bool,
    lead: String,
    in_block: bool,
    skip_line: bool,
    raw_line: bool,
    heading: bool,
    bold: bool,
    code: bool,
    star: bool,
}

const ACCENT: &str = "38;5;173";

impl Md {
    pub fn new(color: bool) -> Md {
        Md { color, line_start: true, first_line: true, lead: String::new(), in_block: false, skip_line: false, raw_line: false, heading: false, bold: false, code: false, star: false }
    }

    /// The cursor is at the start of an empty line after some output (a spinner may use it).
    pub fn fresh_line(&self) -> bool {
        self.line_start && self.lead.is_empty() && !self.first_line && !self.skip_line
    }

    fn sgr(&self, out: &mut String) {
        if !self.color {
            return;
        }
        out.push_str("\x1b[0m");
        if self.heading || self.bold {
            out.push_str("\x1b[1m");
        }
        if self.code {
            out.push_str(&format!("\x1b[{ACCENT}m"));
        }
    }

    fn indent(&self) -> &'static str {
        if self.first_line {
            ""
        } else {
            "  "
        }
    }

    fn paint(&self, s: &str, code: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{s}\x1b[0m")
        } else {
            s.to_string()
        }
    }

    pub fn push(&mut self, s: &str) -> String {
        let mut out = String::new();
        for c in clean(s).chars() {
            self.feed(c, &mut out);
        }
        out
    }

    fn end_line(&mut self, out: &mut String) {
        let styled = self.heading || self.bold || self.code;
        if self.star {
            out.push('*');
            self.star = false;
        }
        self.heading = false;
        self.bold = false;
        self.code = false;
        if styled {
            self.sgr(out);
        }
        out.push('\n');
        self.line_start = true;
        self.first_line = false;
        self.skip_line = false;
        self.raw_line = false;
    }

    fn feed(&mut self, c: char, out: &mut String) {
        if self.skip_line {
            if c == '\n' {
                self.skip_line = false;
                self.line_start = true;
            }
            return;
        }
        if self.line_start {
            if c == '\n' && self.lead.is_empty() {
                out.push('\n');
                self.first_line = false;
                return;
            }
            if c != '\n' {
                self.lead.push(c);
            }
            let l = self.lead.as_str();
            let hashes = l.len() - l.trim_start_matches('#').len();
            let pending = c != '\n' && ("```".starts_with(l) || (!self.in_block && ((hashes == l.len() && hashes <= 6) || matches!(l, "-" | "*" | "+" | ">"))));
            if pending {
                return;
            }
            let lead = std::mem::take(&mut self.lead);
            self.line_start = false;
            if lead.starts_with("```") {
                if self.in_block {
                    self.in_block = false;
                } else {
                    self.in_block = true;
                    // the language, if any, as a dim label
                    let lang: String = lead[3..].to_string();
                    let ind = self.indent();
                    if c == '\n' {
                        self.line_start = true;
                        return;
                    }
                    out.push_str(ind);
                    if self.color {
                        out.push_str("\x1b[2m");
                    }
                    out.push_str(&lang);
                    self.raw_line = true;
                    self.code = false;
                    return;
                }
                self.skip_line = c != '\n';
                self.line_start = c == '\n';
                return;
            }
            out.push_str(self.indent());
            if self.in_block {
                out.push_str(&self.paint("│", ACCENT));
                out.push(' ');
                self.raw_line = true;
                out.push_str(&lead);
                if c == '\n' {
                    self.end_line(out);
                }
                return;
            }
            let mut rest = lead.as_str();
            if hashes > 0 && hashes <= 6 && lead[hashes..].starts_with(' ') {
                self.heading = true;
                self.sgr(out);
                rest = &lead[hashes + 1..];
            } else if matches!(lead.as_str(), "- " | "* " | "+ ") {
                out.push_str("• ");
                rest = "";
            } else if lead == "> " {
                out.push_str(&self.paint("│", "2"));
                out.push(' ');
                rest = "";
            }
            for ch in rest.to_string().chars() {
                self.inline(ch, out);
            }
            if c == '\n' {
                self.end_line(out);
            }
            return;
        }
        if c == '\n' {
            if self.raw_line && self.color {
                out.push_str("\x1b[0m");
            }
            self.end_line(out);
            return;
        }
        if self.raw_line {
            out.push(c);
        } else {
            self.inline(c, out);
        }
    }

    fn inline(&mut self, c: char, out: &mut String) {
        if c == '*' && !self.code {
            if self.star {
                self.star = false;
                self.bold = !self.bold;
                self.sgr(out);
            } else {
                self.star = true;
            }
            return;
        }
        if self.star {
            self.star = false;
            out.push('*');
        }
        if c == '`' {
            self.code = !self.code;
            self.sgr(out);
            return;
        }
        out.push(c);
    }

    /// End of the streamed segment: flush what is held back and leave the cursor at a line
    /// start. The next segment starts fresh.
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        if !self.lead.is_empty() {
            let lead = std::mem::take(&mut self.lead);
            out.push_str(self.indent());
            for ch in lead.chars() {
                self.inline(ch, &mut out);
            }
            self.line_start = false;
        }
        if !self.line_start {
            if self.raw_line && self.color {
                out.push_str("\x1b[0m");
            }
            self.end_line(&mut out);
        }
        *self = Md::new(self.color);
        out
    }
}

// ---------------------------------------------------------------- output side

struct LastOutput {
    name: String,
    brief: String,
    ok: bool,
    output: String,
}

struct St {
    spin: Option<(String, Instant)>,
    spin_shown: bool,
    paused: bool,
    md: Md,
    text_open: bool,
    turn: Option<Instant>,
    chunks: u64,
    briefs: Vec<(String, String)>,
    last: Option<LastOutput>,
}

pub struct Ui {
    st: Mutex<St>,
    pub color: bool,
}

const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

impl Ui {
    pub fn new() -> Arc<Ui> {
        let color = std::env::var_os("NO_COLOR").is_none();
        let ui = Arc::new(Ui {
            color,
            st: Mutex::new(St { spin: None, spin_shown: false, paused: false, md: Md::new(color), text_open: false, turn: None, chunks: 0, briefs: vec![], last: None }),
        });
        let weak: Weak<Ui> = Arc::downgrade(&ui);
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_millis(100));
            let Some(ui) = weak.upgrade() else { return };
            ui.tick();
        });
        ui
    }

    pub fn paint(&self, s: &str, code: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{s}\x1b[0m")
        } else {
            s.to_string()
        }
    }
    pub fn accent(&self, s: &str) -> String {
        self.paint(s, ACCENT)
    }
    pub fn dim(&self, s: &str) -> String {
        self.paint(s, "2")
    }
    pub fn bold(&self, s: &str) -> String {
        self.paint(s, "1")
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, St> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn out(st: &mut St, s: &str) {
        if st.spin_shown {
            emit("\r\x1b[2K");
            st.spin_shown = false;
        }
        emit(s);
    }

    /// Print a line (or several) above whatever the turn is doing.
    pub fn say(&self, s: &str) {
        let mut st = self.lock();
        Self::close_text(&mut st);
        Self::out(&mut st, s);
    }

    fn tick(&self) {
        let mut st = self.lock();
        let Some((label, t0)) = st.spin.clone() else { return };
        if st.paused || (st.text_open && !st.md.fresh_line()) {
            return;
        }
        let secs = t0.elapsed().as_secs_f64();
        let since = st.turn.map(|t| t.elapsed().as_secs_f64()).unwrap_or(secs);
        let tokens = match st.chunks { 0 => String::new(), 1 => " · ↓ 1 token".into(), n => format!(" · ↓ {n} tokens") };
        let (cols, _) = size();
        let line = clip(&format!("{label} · {since:.0}s{tokens} · Ctrl+C to interrupt"), cols.saturating_sub(4));
        let frame = FRAMES[(secs * 10.0) as usize % FRAMES.len()];
        emit(&format!("\r\x1b[2K{} {}", self.accent(frame), self.dim(&line)));
        st.spin_shown = true;
    }

    fn spin(st: &mut St, label: &str) {
        st.spin = Some((label.to_string(), Instant::now()));
    }

    fn close_text(st: &mut St) {
        if st.text_open {
            let rest = st.md.finish();
            Self::out(st, &rest);
            st.text_open = false;
        }
    }

    pub fn begin_turn(&self) {
        let mut st = self.lock();
        st.turn = Some(Instant::now());
        st.chunks = 0;
        Self::spin(&mut st, "Thinking");
    }

    /// Close the turn: the usage line, or how it ended.
    pub fn end_turn(&self, stats: Option<&buer_agent::agent::RunStats>, error: Option<&anyhow::Error>) {
        let mut st = self.lock();
        let had_text = st.text_open;
        Self::close_text(&mut st);
        st.spin = None;
        let secs = st.turn.take().map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
        let mut line = String::new();
        if let Some(e) = error {
            if buer_agent::interrupt::is(e) {
                line.push_str(&format!("\n{} {}\n", self.paint("■", "33"), self.dim("Interrupted. The conversation keeps what was done so far.")));
            } else {
                line.push_str(&format!("\n{} {}\n", self.paint("✗", "31"), self.paint(&clean(&format!("{e:#}")), "31")));
            }
        }
        let mut parts = vec![format!("{secs:.1}s")];
        if let Some(s) = stats {
            parts.push(format!("{} step{}", s.steps, if s.steps == 1 { "" } else { "s" }));
            if s.tool_calls > 0 {
                parts.push(format!("{} tool call{}", s.tool_calls, if s.tool_calls == 1 { "" } else { "s" }));
            }
            if s.prompt_tokens > 0 {
                parts.push(format!("context {}", human(s.prompt_tokens)));
            }
            if s.completion_tokens > 0 {
                parts.push(format!("generated {}", human(s.completion_tokens)));
            }
        }
        if had_text && error.is_none() {
            line.push('\n');
        }
        line.push_str(&format!("  {}\n", self.dim(&parts.join(" · "))));
        Self::out(&mut st, &line);
    }

    pub fn event(&self, label: &str, e: Event) {
        let mut st = self.lock();
        let sub = label != "buer";
        let tag = if sub { format!("{} ", self.paint(&format!("[{}]", label.trim_start_matches("buer>")), "35")) } else { String::new() };
        match e {
            Event::Text(t) if !sub => {
                st.chunks += 1;
                if !st.text_open {
                    st.text_open = true;
                    let head = format!("\n{} ", self.accent("●"));
                    Self::out(&mut st, &head);
                }
                let s = st.md.push(&t);
                Self::out(&mut st, &s);
                Self::spin(&mut st, "Working");
            }
            Event::Text(_) => {}
            Event::Progress(stage) if !sub => {
                st.chunks += 1;
                match stage {
                    Stage::Reasoning if !st.text_open => {
                        if st.spin.as_ref().is_some_and(|s| s.0 != "Thinking") {
                            Self::spin(&mut st, "Thinking");
                        }
                    }
                    Stage::Reasoning => {}
                    Stage::ToolCall => {
                        // The answer so far is done; show the call being written.
                        Self::close_text(&mut st);
                        if st.spin.as_ref().is_none_or(|s| s.0 != "Writing a tool call") {
                            Self::spin(&mut st, "Writing a tool call");
                        }
                    }
                }
            }
            Event::Progress(_) => {}
            Event::ToolStatus(v) => {
                Self::close_text(&mut st);
                let line = buer_models::image::progress_line(&v);
                Self::spin(&mut st, &if sub { format!("[{}] {line}", label.trim_start_matches("buer>")) } else { line });
            }
            Event::ToolStart { name, args } => {
                Self::close_text(&mut st);
                let brief = brief(&name, &args);
                let (cols, _) = size();
                if sub {
                    let s = format!("  {tag}{}\n", self.dim(&clip(&format!("→ {name} {brief}"), cols.saturating_sub(8))));
                    Self::out(&mut st, &s);
                } else {
                    let room = cols.saturating_sub(str_width(&name) + 6);
                    let mut s = format!("\n{} {}  {}\n", self.accent("●"), self.bold(&name), self.dim(&clip(&brief.replace('\n', " ↵ "), room)));
                    // An image prompt is worth reading whole: quote it under the header.
                    if name == "generate_image" {
                        let v: Value = serde_json::from_str(&args).unwrap_or(Value::Null);
                        for (label, key) in [("", "prompt"), ("not: ", "negative")] {
                            if let Some(p) = v[key].as_str().filter(|p| !p.trim().is_empty()) {
                                for line in wrap(&format!("{label}{p}"), cols.saturating_sub(6).max(20)) {
                                    s.push_str(&format!("  {} {}\n", self.dim("▏"), self.dim(&line)));
                                }
                            }
                        }
                    }
                    Self::out(&mut st, &s);
                    st.briefs.push((name.clone(), brief));
                }
                Self::spin(&mut st, &format!("Running {name}"));
            }
            Event::ToolEnd { name, ok, summary, output } => {
                let (cols, _) = size();
                let mark = if ok { self.paint("✓", "32") } else { self.paint("✗", "31") };
                if sub {
                    let s = format!("  {tag}{mark} {}\n", self.dim(&clip(&clean(&format!("{name}: {summary}")), cols.saturating_sub(10))));
                    Self::out(&mut st, &s);
                } else {
                    let out = clean(&output);
                    let lines: Vec<&str> = out.lines().collect();
                    let body: Vec<&str> = lines.iter().skip(1).copied().filter(|l| !l.trim().is_empty()).collect();
                    let mut s = String::new();
                    for l in body.iter().take(3) {
                        s.push_str(&format!("  {}\n", self.dim(&format!("│ {}", clip(&l.replace('\t', "  "), cols.saturating_sub(6))))));
                    }
                    if body.len() > 3 {
                        s.push_str(&format!("  {}\n", self.dim(&format!("│ … {} more lines · Ctrl+O to see all", body.len() - 3))));
                    }
                    let head = clean(lines.first().copied().unwrap_or(""));
                    let head = clip(&head, cols.saturating_sub(8));
                    s.push_str(&format!("  {} {}\n", self.dim("╰"), if ok { format!("{mark} {}", self.dim(&head)) } else { format!("{mark} {}", self.paint(&head, "31")) }));
                    Self::out(&mut st, &s);
                    let brief = st.briefs.iter().rposition(|b| b.0 == name).map(|i| st.briefs.remove(i).1).unwrap_or_default();
                    st.last = Some(LastOutput { name: name.clone(), brief, ok, output: out });
                }
                Self::spin(&mut st, "Thinking");
            }
            Event::Todos(t) => {
                Self::close_text(&mut st);
                let s = format!("\n{} {}\n{}", self.accent("●"), self.bold("Plan"), self.todos(&t));
                Self::out(&mut st, &s);
            }
            Event::Notice(n) => {
                Self::close_text(&mut st);
                let s = format!("  {tag}{}\n", self.dim(&format!("· {}", clean(&n))));
                Self::out(&mut st, &s);
            }
        }
    }

    pub fn todos(&self, t: &[Todo]) -> String {
        if t.is_empty() {
            return format!("  {}\n", self.dim("(no plan yet)"));
        }
        t.iter()
            .map(|t| {
                let text = clean(&t.content);
                match t.status.as_str() {
                    "completed" => format!("  {} {}\n", self.paint("☑", "32"), self.dim(&text)),
                    "in_progress" => format!("  {} {}\n", self.accent("◐"), self.bold(&text)),
                    _ => format!("  ☐ {text}\n"),
                }
            })
            .collect()
    }

    /// The last tool's full output (Ctrl+O, /output).
    pub fn last_output(&self) -> String {
        let st = self.lock();
        match &st.last {
            None => format!("  {}\n", self.dim("No tool has run yet.")),
            Some(l) => {
                let mut s = format!("{} {}  {}\n", self.accent("●"), self.bold(&l.name), self.dim(&l.brief.replace('\n', " ↵ ")));
                for line in l.output.lines() {
                    s.push_str(&format!("  {} {}\n", self.dim("│"), line.replace('\t', "  ")));
                }
                s.push_str(&format!("  {} {}\n", self.dim("╰"), if l.ok { self.paint("ok", "32") } else { self.paint("failed", "31") }));
                s
            }
        }
    }

    pub fn has_output(&self) -> bool {
        self.lock().last.is_some()
    }

    // ------------------------------------------------------------ input

    fn render(&self, ed: &Editor, status: &str, below_prev: usize) -> usize {
        let (cols, rows) = size();
        let prompt = format!("{} ", self.accent("❯"));
        let (view, col) = ed.view(cols.saturating_sub(4));
        let mut s = String::from("\r\x1b[J");
        if ed.text.is_empty() {
            s.push_str(&prompt);
            s.push_str(&self.dim(&clip("Ask Buer anything", cols.saturating_sub(4))));
        } else {
            s.push_str(&prompt);
            s.push_str(&view);
        }
        let menu = ed.menu();
        let mut below: Vec<String> = vec![];
        if rows >= 6 && cols >= 24 {
            let w = cols - 1;
            if !menu.is_empty() {
                let n = menu.len().min(rows.saturating_sub(4).max(1)).min(6);
                let first = ed.sel.saturating_sub(n - 1).min(menu.len() - n);
                for (i, (name, hint)) in menu.iter().enumerate().skip(first).take(n) {
                    let row = clip(&format!("{} {name:<10} {hint}", if i == ed.sel { "›" } else { " " }), w.saturating_sub(2));
                    below.push(format!("  {}", if i == ed.sel { self.accent(&row) } else { self.dim(&row) }));
                }
                below.push(format!("  {}", self.dim(&clip("↑↓ select · Tab complete · Enter run", w.saturating_sub(2)))));
            } else if ed.quit_hint {
                below.push(format!("  {}", self.paint(&clip("Ctrl+D or /exit to quit", w.saturating_sub(2)), "33")));
            } else {
                let mut hint = format!("{status} · / commands · ↑↓ history · Ctrl+J newline");
                if self.has_output() {
                    hint.push_str(" · Ctrl+O last output");
                }
                below.push(format!("  {}", self.dim(&clip(&hint, w.saturating_sub(2)))));
            }
        }
        for l in &below {
            s.push_str("\r\n");
            s.push_str(l);
        }
        if !below.is_empty() {
            s.push_str(&format!("\x1b[{}A", below.len()));
        }
        s.push('\r');
        let c = 2 + if ed.text.is_empty() { 0 } else { col };
        if c > 0 {
            s.push_str(&format!("\x1b[{c}C"));
        }
        let _ = below_prev;
        emit(&s);
        below.len()
    }

    /// Read one line with the editor. None at end of input (Ctrl+D on an empty line).
    pub fn read_line(&self, ed: &mut Editor, status: &str) -> Option<String> {
        let Some(raw) = Raw::enter(0, false) else {
            let mut l = String::new();
            return match std::io::stdin().read_line(&mut l) {
                Ok(0) | Err(_) => None,
                Ok(_) => Some(l.trim_end_matches('\n').to_string()),
            };
        };
        emit("\x1b[?2004h");
        let mut buf: Vec<u8> = vec![];
        let mut last_size = size();
        let mut below = self.render(ed, status, 0);
        let result = 'read: loop {
            let mut changed = false;
            while let Some((k, n)) = decode(&buf) {
                buf.drain(..n);
                match ed.apply(k) {
                    Action::None => changed = true,
                    Action::Submit(line) => break 'read Some(line),
                    Action::Eof => break 'read None,
                    Action::ShowOutput => {
                        emit("\r\x1b[J");
                        emit(&self.last_output());
                        changed = true;
                    }
                    Action::ClearScreen => {
                        emit("\x1b[H\x1b[2J");
                        changed = true;
                    }
                }
            }
            if changed && buf.is_empty() {
                below = self.render(ed, status, below);
            }
            match poll_read(0, if buf.is_empty() { 200 } else { 40 }, &mut buf) {
                Ok(true) => {}
                Ok(false) => {
                    // Nothing more came: a lone Esc, or the start of a sequence that never ended.
                    if !buf.is_empty() && decode(&buf).is_none() && !(buf.starts_with(PASTE_START) && buf.len() > PASTE_START.len()) {
                        buf.drain(..1);
                    }
                    let now = size();
                    if now != last_size {
                        last_size = now;
                        below = self.render(ed, status, below);
                    }
                }
                Err(_) => break 'read None,
            }
        };
        let Some(result) = result else {
            emit("\r\x1b[J");
            drop(raw);
            emit("\x1b[?2004l");
            return None;
        };
        emit("\r\x1b[J");
        drop(raw);
        emit("\x1b[?2004l");
        let shown: Vec<String> = clean(&result).lines().map(String::from).collect();
        emit(&format!("{} {}\n", self.accent("❯"), shown.join("\n  ")));
        Some(result)
    }

    /// Ask a yes/no question on the terminal (approvals), pausing the spinner.
    pub fn ask(&self, action: &str, detail: &str) -> bool {
        let mut st = self.lock();
        Self::close_text(&mut st);
        st.paused = true;
        let (cols, _) = size();
        let mut s = format!("\n{} {}\n", self.paint("⚠", "33"), self.bold(&clean(&format!("Buer wants to: {action}"))));
        let detail = clean(detail);
        let lines: Vec<&str> = detail.lines().collect();
        for l in lines.iter().take(8) {
            s.push_str(&format!("  {}\n", self.dim(&clip(l, cols.saturating_sub(4)))));
        }
        if lines.len() > 8 {
            s.push_str(&format!("  {}\n", self.dim(&format!("… {} more lines", lines.len() - 8))));
        }
        s.push_str(&format!("  Allow? {} ", self.dim("[y/N]")));
        Self::out(&mut st, &s);
        let yes = match std::fs::OpenOptions::new().read(true).write(true).open("/dev/tty") {
            Ok(tty) => {
                use std::os::fd::AsRawFd;
                let fd = tty.as_raw_fd();
                let raw = Raw::enter(fd, false);
                let mut buf = vec![];
                let answer = loop {
                    if poll_read(fd, 1000, &mut buf).is_err() {
                        break false;
                    }
                    let t = String::from_utf8_lossy(&buf).to_string();
                    if let Some(c) = t.chars().next() {
                        match c {
                            'y' | 'Y' | 'ㅛ' => break true,
                            '\u{3}' => {
                                buer_agent::interrupt::request();
                                break false;
                            }
                            'n' | 'N' | 'ㅜ' | '\r' | '\n' | '\u{1b}' => break false,
                            _ => buf.clear(),
                        }
                    }
                };
                drop(raw);
                answer
            }
            Err(_) => false,
        };
        emit(&format!("{}\n", if yes { self.paint("yes", "32") } else { self.paint("no", "31") }));
        st.paused = false;
        yes
    }
}

pub fn human(n: u64) -> String {
    if n >= 10_000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}

/// One line saying what a tool call does: its command, path, query or task.
/// Wrap text to `cols` display columns (wide characters count two), keeping line breaks.
pub fn wrap(text: &str, cols: usize) -> Vec<String> {
    let mut out = vec![];
    for para in text.lines() {
        let (mut line, mut w) = (String::new(), 0);
        for word in para.split_inclusive(' ') {
            let ww = str_width(word);
            if w + ww > cols && !line.is_empty() {
                out.push(line.trim_end().to_string());
                line.clear();
                w = 0;
            }
            // A single word longer than a line is split by characters.
            for ch in word.chars() {
                let cw = str_width(&ch.to_string());
                if w + cw > cols {
                    out.push(std::mem::take(&mut line));
                    w = 0;
                }
                line.push(ch);
                w += cw;
            }
        }
        out.push(line.trim_end().to_string());
    }
    out
}

pub fn brief(name: &str, args: &str) -> String {
    let v: Value = serde_json::from_str(args).unwrap_or(Value::Null);
    for k in ["command", "code", "path", "file", "url", "query", "pattern", "description", "goal", "prompt", "text", "name"] {
        if let Some(s) = v.get(k).and_then(|x| x.as_str()) {
            let mut s = clean(s);
            if k == "code" {
                s = s.lines().next().unwrap_or("").to_string();
            }
            return s;
        }
    }
    let _ = name;
    match &v {
        Value::Object(m) if m.is_empty() => String::new(),
        Value::Null => clean(args),
        other => clean(&other.to_string()),
    }
}

pub struct TuiApprover {
    pub ui: Arc<Ui>,
    pub auto_yes: bool,
}

impl Approver for TuiApprover {
    fn approve(&self, action: &str, detail: &str) -> bool {
        self.auto_yes || self.ui.ask(action, detail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widths() {
        assert_eq!(str_width("abc"), 3);
        assert_eq!(str_width("한글"), 4);
        assert_eq!(str_width("e\u{301}"), 1);
        assert_eq!(str_width("👍"), 2);
        assert_eq!(clip("한글입니다", 5), "한글…");
        assert_eq!(clean("a\x1b[31mb\x07c\n\td\u{9b}"), "a[31mbc\n\td");
    }

    #[test]
    fn keys() {
        assert_eq!(decode(b"\x1b[A"), Some((Key::Up, 3)));
        assert_eq!(decode(b"\x1b["), None);
        assert_eq!(decode(b"\x1b"), None);
        assert_eq!(decode(b"\x1b[1;5D"), Some((Key::WordLeft, 6)));
        assert_eq!(decode(b"\x1b[3~x"), Some((Key::Delete, 4)));
        assert_eq!(decode(b"\x1bb"), Some((Key::WordLeft, 2)));
        assert_eq!(decode(b"\r"), Some((Key::Enter, 1)));
        // a Korean IME burst, and one cut in the middle of a character
        let s = "안녕하세요".as_bytes();
        assert_eq!(decode(s), Some((Key::Text("안녕하세요".into()), s.len())));
        assert_eq!(decode(&s[..4]), Some((Key::Text("안".into()), 3)));
        assert_eq!(decode(&s[..2]), None);
        assert_eq!(decode(b"ab\rc"), Some((Key::Text("ab".into()), 2)));
        // bracketed paste with newlines, complete and not yet complete
        let p = b"\x1b[200~line 1\r\nline 2\x1b[201~z";
        assert_eq!(decode(p), Some((Key::Text("line 1\nline 2".into()), p.len() - 1)));
        assert_eq!(decode(&p[..10]), None);
        assert_eq!(decode(b"\x1b[20"), None);
    }

    fn typed(ed: &mut Editor, s: &str) {
        ed.apply(Key::Text(s.into()));
    }

    #[test]
    fn editing() {
        let mut ed = Editor::default();
        typed(&mut ed, "hello world");
        ed.apply(Key::WordLeft);
        ed.apply(Key::DeleteWord);
        assert_eq!(ed.line(), "world");
        typed(&mut ed, "새 ");
        assert_eq!((ed.line().as_str(), ed.cursor), ("새 world", 2));
        ed.apply(Key::KillEnd);
        ed.apply(Key::Newline);
        typed(&mut ed, "x");
        assert_eq!(ed.apply(Key::Enter), Action::Submit("새 \nx".into()));
        typed(&mut ed, "second");
        assert_eq!(ed.apply(Key::Enter), Action::Submit("second".into()));
        // history, with the draft kept
        typed(&mut ed, "draft");
        ed.apply(Key::Up);
        assert_eq!(ed.line(), "second");
        ed.apply(Key::Up);
        assert_eq!(ed.line(), "새 \nx");
        ed.apply(Key::Down);
        ed.apply(Key::Down);
        assert_eq!(ed.line(), "draft");
        // Ctrl+C clears, then hints; Ctrl+D on an empty line ends
        ed.apply(Key::CtrlC);
        assert_eq!(ed.line(), "");
        assert!(!ed.quit_hint);
        ed.apply(Key::CtrlC);
        assert!(ed.quit_hint);
        assert_eq!(ed.apply(Key::CtrlD), Action::Eof);
    }

    #[test]
    fn command_menu() {
        let mut ed = Editor::default();
        typed(&mut ed, "/");
        assert_eq!(ed.menu().len(), COMMANDS.len());
        typed(&mut ed, "s");
        let names: Vec<&str> = ed.menu().iter().map(|c| c.0).collect();
        assert_eq!(names, ["/status", "/setup", "/speak"]);
        ed.apply(Key::Down);
        ed.apply(Key::Tab);
        assert_eq!(ed.line(), "/setup");
        let mut ed = Editor::default();
        typed(&mut ed, "/n");
        assert_eq!(ed.apply(Key::Enter), Action::Submit("/new".into()));
        // Up/Down move the history once a space is typed
        typed(&mut ed, "/n x");
        assert!(ed.menu().is_empty());
    }

    #[test]
    fn view_scrolls_with_the_cursor() {
        let mut ed = Editor::default();
        typed(&mut ed, "가나다라마바사아자차");
        let (v, col) = ed.view(9);
        assert_eq!((v.as_str(), col), ("사아자차", 8));
        ed.apply(Key::Home);
        let (v, col) = ed.view(9);
        assert_eq!((v.as_str(), col), ("가나다라", 0));
        typed(&mut ed, "\n");
        assert!(ed.view(20).0.starts_with('↵'));
    }

    fn md(s: &str) -> String {
        let mut m = Md::new(false);
        let mut out = m.push(s);
        out += &m.finish();
        out
    }

    #[test]
    fn markdown_plain() {
        let src = "# Title\nSome **bold** and `code` here.\n\n- one\n* two\n> quote\n```rust\nlet x = 1;\n```\nafter *star\n";
        assert_eq!(md(src), "Title\n  Some bold and code here.\n\n  • one\n  • two\n  │ quote\n  rust\n  │ let x = 1;\n  after *star\n");
    }

    #[test]
    fn markdown_does_not_depend_on_chunking() {
        let src = "## 결과\n**완료**: `ls` 실행 — 3개 파일.\n```\na * b\n```\n- 끝 **굵게**\n마지막 줄 without newline";
        for color in [false, true] {
            let mut whole = Md::new(color);
            let expect = whole.push(src) + &whole.finish();
            let mut m = Md::new(color);
            let mut got = String::new();
            for c in src.chars() {
                got += &m.push(&c.to_string());
            }
            got += &m.finish();
            assert_eq!(got, expect);
        }
    }

    #[test]
    fn markdown_strips_escapes() {
        assert!(!md("evil \x1b]0;title\x07 text").contains('\x1b'));
    }

    #[test]
    fn wraps() {
        assert_eq!(wrap("a cat under a red umbrella", 12), ["a cat under", "a red", "umbrella"]);
        assert_eq!(wrap("서울 골목의 고양이", 10), ["서울", "골목의", "고양이"]);
        assert_eq!(wrap("가나다라마바사", 6), ["가나다", "라마바", "사"]);
        assert_eq!(wrap("one\ntwo", 80), ["one", "two"]);
    }

    #[test]
    fn briefs() {
        assert_eq!(brief("shell", r#"{"command":"ls -la"}"#), "ls -la");
        assert_eq!(brief("read_file", r#"{"path":"a.txt","offset":3}"#), "a.txt");
        assert_eq!(brief("x", r#"{"n":3}"#), r#"{"n":3}"#);
    }
}
