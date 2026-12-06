//! Filesystem tools: the agent's working memory and the way it edits code and documents.

use super::{arg_bool, arg_opt_str, arg_str, arg_u64, clip, Cx, Tool, ToolOutput};
use anyhow::{bail, Context, Result};
use base64::Engine;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;

pub fn tools() -> Vec<Arc<dyn Tool>> {
    vec![Arc::new(Ls), Arc::new(ReadFile), Arc::new(WriteFile), Arc::new(EditFile), Arc::new(Glob), Arc::new(Grep)]
}

const SKIP_DIRS: &[&str] = &[".git", "target", "node_modules", ".build", "__pycache__", ".venv", "DerivedData"];

fn skip(e: &walkdir::DirEntry) -> bool {
    let name = e.file_name().to_string_lossy();
    (e.file_type().is_dir() && SKIP_DIRS.contains(&name.as_ref())) || name.starts_with("._")
}

pub struct Ls;
impl Tool for Ls {
    fn name(&self) -> &str {
        "ls"
    }
    fn description(&self) -> String {
        "List a directory (default: the working directory). Shows type, size and name.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"path": {"type": "string"}}})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let p = cx.resolve(arg_opt_str(args, "path").unwrap_or("."));
        let mut rows: Vec<(bool, String, u64)> = std::fs::read_dir(&p)
            .with_context(|| format!("cannot list {}", p.display()))?
            .flatten()
            .filter(|e| !e.file_name().to_string_lossy().starts_with("._"))
            .map(|e| {
                let md = e.metadata().ok();
                (md.as_ref().is_some_and(|m| m.is_dir()), e.file_name().to_string_lossy().into_owned(), md.map_or(0, |m| m.len()))
            })
            .collect();
        rows.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let total = rows.len();
        let mut out = format!("{} ({} entries)\n", p.display(), total);
        for (d, n, s) in rows.into_iter().take(300) {
            out.push_str(&if d { format!("dir   {n}/\n") } else { format!("file  {n} ({s} bytes)\n") });
        }
        if total > 300 {
            out.push_str("… (truncated)\n");
        }
        Ok(ToolOutput::text(out))
    }
}

pub fn image_data_url(path: &Path) -> Result<String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    let mime = match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        _ => bail!("not an image"),
    };
    let bytes = std::fs::read(path)?;
    Ok(format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)))
}

pub struct ReadFile;
impl Tool for ReadFile {
    fn name(&self) -> &str {
        "read_file"
    }
    fn description(&self) -> String {
        "Read a text file with line numbers (use offset/limit for long files), or look at an image file (png/jpg). For .xlsx use xlsx_read.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer", "description": "first line, 1-based"}, "limit": {"type": "integer", "description": "number of lines (default 400)"}}, "required": ["path"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let p = cx.resolve(arg_str(args, "path")?);
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        if ["png", "jpg", "jpeg", "gif", "webp"].contains(&ext.as_str()) {
            return Ok(ToolOutput { text: format!("Image {}", p.display()), images: vec![image_data_url(&p)?] });
        }
        if ["xlsx", "xlsm"].contains(&ext.as_str()) {
            bail!("{} is a spreadsheet; use xlsx_read", p.display());
        }
        let bytes = std::fs::read(&p).with_context(|| format!("cannot read {}", p.display()))?;
        if bytes.iter().take(8000).any(|&b| b == 0) {
            bail!("{} looks like a binary file ({} bytes)", p.display(), bytes.len());
        }
        let text = String::from_utf8_lossy(&bytes);
        let offset = arg_u64(args, "offset").unwrap_or(1).max(1) as usize;
        let limit = arg_u64(args, "limit").unwrap_or(400).clamp(1, 4000) as usize;
        let lines: Vec<&str> = text.lines().collect();
        let mut out = String::new();
        for (i, l) in lines.iter().enumerate().skip(offset - 1).take(limit) {
            let l = if l.chars().count() > 2000 { format!("{}…", l.chars().take(2000).collect::<String>()) } else { l.to_string() };
            out.push_str(&format!("{:>6}\t{}\n", i + 1, l));
        }
        if lines.is_empty() {
            out = "(empty file)\n".into();
        } else if offset - 1 + limit < lines.len() {
            out.push_str(&format!("… {} more lines (file has {}); continue with offset={}\n", lines.len() - (offset - 1 + limit), lines.len(), offset + limit));
        }
        Ok(ToolOutput::text(out))
    }
}

pub struct WriteFile;
impl Tool for WriteFile {
    fn name(&self) -> &str {
        "write_file"
    }
    fn description(&self) -> String {
        "Create or overwrite a text file with the given content (parent folders are created). Prefer edit_file for changing existing files.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let p = cx.resolve(arg_str(args, "path")?);
        let content = arg_str(args, "content")?;
        cx.check_writable(&p)?;
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        let existed = p.exists();
        std::fs::write(&p, content).with_context(|| format!("cannot write {}", p.display()))?;
        Ok(ToolOutput::text(format!("{} {} ({} lines, {} bytes)", if existed { "Overwrote" } else { "Created" }, p.display(), content.lines().count(), content.len())))
    }
}

pub struct EditFile;
impl Tool for EditFile {
    fn name(&self) -> &str {
        "edit_file"
    }
    fn description(&self) -> String {
        "Replace an exact string in a file. `old_string` must match the file exactly (including indentation) and be unique unless replace_all is true. Read the file first.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}, "replace_all": {"type": "boolean"}}, "required": ["path", "old_string", "new_string"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let p = cx.resolve(arg_str(args, "path")?);
        let old = arg_str(args, "old_string")?;
        let new = arg_str(args, "new_string")?;
        let all = arg_bool(args, "replace_all").unwrap_or(false);
        cx.check_writable(&p)?;
        let text = std::fs::read_to_string(&p).with_context(|| format!("cannot read {}", p.display()))?;
        if old.is_empty() {
            bail!("old_string is empty; use write_file to create files");
        }
        if old == new {
            bail!("old_string and new_string are identical");
        }
        let count = text.matches(old).count();
        if count == 0 {
            // help the model recover: show the closest line
            let first = old.lines().next().unwrap_or("").trim();
            let hint = text.lines().enumerate().find(|(_, l)| !first.is_empty() && l.contains(first)).map(|(i, l)| format!(" Line {} contains `{}` — check whitespace.", i + 1, l.trim())).unwrap_or_default();
            bail!("old_string not found in {}.{hint}", p.display());
        }
        if count > 1 && !all {
            bail!("old_string occurs {count} times in {}; add surrounding context or set replace_all", p.display());
        }
        let updated = if all { text.replace(old, new) } else { text.replacen(old, new, 1) };
        std::fs::write(&p, &updated)?;
        let line = updated.find(new).map(|i| updated[..i].lines().count().max(1)).unwrap_or(0);
        Ok(ToolOutput::text(format!("Edited {} ({} replacement{}, near line {line})", p.display(), if all { count } else { 1 }, if all && count > 1 { "s" } else { "" })))
    }
}

pub struct Glob;
impl Tool for Glob {
    fn name(&self) -> &str {
        "glob"
    }
    fn description(&self) -> String {
        "Find files by glob pattern, e.g. `**/*.rs` or `src/**/test_*.py`, under a directory (default: working directory).".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let root = cx.resolve(arg_opt_str(args, "path").unwrap_or("."));
        let g = globset::GlobBuilder::new(arg_str(args, "pattern")?).literal_separator(false).build()?.compile_matcher();
        let mut hits = vec![];
        for e in walkdir::WalkDir::new(&root).max_depth(25).into_iter().filter_entry(|e| !skip(e)).flatten() {
            if e.file_type().is_file() {
                let rel = e.path().strip_prefix(&root).unwrap_or(e.path());
                if g.is_match(rel) || g.is_match(e.file_name()) {
                    hits.push(rel.display().to_string());
                    if hits.len() >= 500 {
                        break;
                    }
                }
            }
        }
        hits.sort();
        Ok(ToolOutput::text(if hits.is_empty() { format!("No files under {} match", root.display()) } else { format!("{} match(es) under {}:\n{}", hits.len(), root.display(), hits.join("\n")) }))
    }
}

pub struct Grep;
impl Tool for Grep {
    fn name(&self) -> &str {
        "grep"
    }
    fn description(&self) -> String {
        "Search file contents with a regular expression. Returns file:line: text. Optional `glob` filters files (e.g. `*.py`).".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string"}, "ignore_case": {"type": "boolean"}}, "required": ["pattern"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let root = cx.resolve(arg_opt_str(args, "path").unwrap_or("."));
        let re = regex::RegexBuilder::new(arg_str(args, "pattern")?).case_insensitive(arg_bool(args, "ignore_case").unwrap_or(false)).build()?;
        let filter = arg_opt_str(args, "glob").map(|g| globset::Glob::new(g).map(|g| g.compile_matcher())).transpose()?;
        let mut out = vec![];
        let walker: Box<dyn Iterator<Item = walkdir::DirEntry>> = if root.is_file() {
            Box::new(walkdir::WalkDir::new(&root).into_iter().flatten())
        } else {
            Box::new(walkdir::WalkDir::new(&root).max_depth(25).into_iter().filter_entry(|e| !skip(e)).flatten())
        };
        'files: for e in walker {
            if !e.file_type().is_file() || e.metadata().map_or(true, |m| m.len() > 5_000_000) {
                continue;
            }
            if let Some(f) = &filter {
                if !f.is_match(e.file_name()) {
                    continue;
                }
            }
            let Ok(text) = std::fs::read_to_string(e.path()) else { continue };
            for (i, l) in text.lines().enumerate() {
                if re.is_match(l) {
                    let rel = e.path().strip_prefix(&root).unwrap_or(e.path());
                    let rel = if rel.as_os_str().is_empty() { e.path() } else { rel };
                    out.push(format!("{}:{}: {}", rel.display(), i + 1, l.trim_end().chars().take(300).collect::<String>()));
                    if out.len() >= 300 {
                        break 'files;
                    }
                }
            }
        }
        Ok(ToolOutput::text(if out.is_empty() { "No matches".into() } else { clip(&out.join("\n"), 30_000) }))
    }
}
