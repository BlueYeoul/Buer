//! Excel workbook tools: inspect, create/edit (values, formulas, styles, sheets, rows),
//! and recalculate formulas with Microsoft Excel when it is installed.

use super::{arg_opt_str, arg_str, arg_u64, clip, Cx, Tool, ToolOutput};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;
use umya_spreadsheet as us;

pub fn tools() -> Vec<Arc<dyn Tool>> {
    vec![Arc::new(XlsxRead), Arc::new(XlsxWrite), Arc::new(XlsxRecalc)]
}

pub fn col_to_num(col: &str) -> Result<u32> {
    let mut n = 0u32;
    for c in col.chars() {
        if !c.is_ascii_alphabetic() {
            bail!("bad column `{col}`");
        }
        n = n * 26 + (c.to_ascii_uppercase() as u32 - 'A' as u32 + 1);
    }
    if n == 0 {
        bail!("empty column");
    }
    Ok(n)
}

pub fn num_to_col(mut n: u32) -> String {
    let mut s = vec![];
    while n > 0 {
        let r = (n - 1) % 26;
        s.push((b'A' + r as u8) as char);
        n = (n - 1) / 26;
    }
    s.iter().rev().collect()
}

/// "B12" → (col 2, row 12)
pub fn parse_cell(a: &str) -> Result<(u32, u32)> {
    let a = a.trim().replace('$', "");
    let split = a.find(|c: char| c.is_ascii_digit()).ok_or_else(|| anyhow!("bad cell `{a}`"))?;
    let (c, r) = a.split_at(split);
    Ok((col_to_num(c)?, r.parse().with_context(|| format!("bad row in `{a}`"))?))
}

/// "A1:C3" (or a single cell) → ((c1,r1),(c2,r2))
pub fn parse_range(r: &str) -> Result<((u32, u32), (u32, u32))> {
    let mut it = r.split(':');
    let a = parse_cell(it.next().unwrap_or(""))?;
    let b = match it.next() {
        Some(x) => parse_cell(x)?,
        None => a,
    };
    Ok(((a.0.min(b.0), a.1.min(b.1)), (a.0.max(b.0), a.1.max(b.1))))
}

fn open(path: &Path) -> Result<us::Spreadsheet> {
    us::reader::xlsx::read(path).map_err(|e| anyhow!("cannot open {}: {e:?}", path.display()))
}

fn sheet_index(book: &us::Spreadsheet, name: Option<&str>) -> Result<usize> {
    let sheets = book.get_sheet_collection();
    match name {
        None => Ok(0),
        Some(n) => sheets.iter().position(|s| s.get_name() == n).or_else(|| n.parse::<usize>().ok().filter(|&i| i < sheets.len())).ok_or_else(|| anyhow!("no sheet `{n}`; sheets: {}", sheets.iter().map(|s| s.get_name().to_string()).collect::<Vec<_>>().join(", "))),
    }
}

pub fn describe(path: &Path, sheet: Option<&str>, range: Option<&str>, max_rows: u32) -> Result<String> {
    let book = open(path)?;
    let mut out = format!("Workbook {}\n", path.display());
    for (i, s) in book.get_sheet_collection().iter().enumerate() {
        let (c, r) = s.get_highest_column_and_row();
        out.push_str(&format!("  sheet {i}: \"{}\" used range A1:{}{}\n", s.get_name(), num_to_col(c.max(1)), r.max(1)));
    }
    let idx = sheet_index(&book, sheet)?;
    let s = book.get_sheet(&idx).context("sheet")?;
    let (hc, hr) = s.get_highest_column_and_row();
    let ((c1, r1), (c2, r2)) = match range {
        Some(r) => parse_range(r)?,
        None => ((1, 1), (hc.max(1).min(40), hr.max(1).min(max_rows))),
    };
    out.push_str(&format!("\nSheet \"{}\" {}{}:{}{}\n", s.get_name(), num_to_col(c1), r1, num_to_col(c2), r2));
    let mut formulas = vec![];
    let mut ev = crate::formula::Evaluator::new(&book);
    let sheet_name = s.get_name().to_string();
    for r in r1..=r2 {
        let mut cells = vec![];
        for c in c1..=c2 {
            let v = match s.get_cell((c, r)) {
                Some(cell) => {
                    let f = cell.get_formula();
                    let val = cell.get_value().to_string();
                    if !f.is_empty() {
                        let computed = crate::formula::display(&ev.cell(&sheet_name, c, r));
                        let cached = if val.is_empty() { String::new() } else { format!(" (Excel cached: {val})") };
                        formulas.push(format!("{}{} ={}  → {computed}{cached}", num_to_col(c), r, f));
                        if val.is_empty() { computed } else { val }
                    } else {
                        val
                    }
                }
                None => String::new(),
            };
            cells.push(v.replace('\t', " ").replace('\n', "⏎"));
        }
        if cells.iter().any(|c| !c.is_empty()) {
            out.push_str(&format!("{r:>4} | {}\n", cells.join(" | ")));
        }
    }
    out.push_str(&format!("     columns: {}\n", (c1..=c2).map(num_to_col).collect::<Vec<_>>().join(" | ")));
    if range.is_none() && (hr > r2 || hc > c2) {
        out.push_str(&format!("(showing {}×{} of {}×{}; pass `range` to see more)\n", c2, r2, hc, hr));
    }
    if !formulas.is_empty() {
        out.push_str(&format!("\nFormulas (→ value computed by Buer's evaluator):\n{}\n", formulas.join("\n")));
    }
    let merges: Vec<String> = s.get_merge_cells().iter().map(|m| m.get_range().to_string()).collect();
    if !merges.is_empty() {
        out.push_str(&format!("Merged: {}\n", merges.join(", ")));
    }
    Ok(out)
}

pub struct XlsxRead;
impl Tool for XlsxRead {
    fn name(&self) -> &str {
        "xlsx_read"
    }
    fn description(&self) -> String {
        "Inspect an Excel workbook: lists sheets with used ranges, then shows cell values for a sheet (default first sheet, first 60 rows) or a given range like `A1:F30`, plus formulas with their cached results.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"path": {"type": "string"}, "sheet": {"type": "string"}, "range": {"type": "string"}, "max_rows": {"type": "integer"}}, "required": ["path"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let p = cx.resolve(arg_str(args, "path")?);
        Ok(ToolOutput::text(clip(&describe(&p, arg_opt_str(args, "sheet"), arg_opt_str(args, "range"), arg_u64(args, "max_rows").unwrap_or(60) as u32)?, 30_000)))
    }
}

fn set_value(cell: &mut us::Cell, v: &Value) {
    match v {
        Value::Null => {
            cell.set_value_string("");
        }
        Value::Bool(b) => {
            cell.set_value_bool(*b);
        }
        Value::Number(n) => {
            cell.set_value_number(n.as_f64().unwrap_or(0.0));
        }
        Value::String(s) if s.starts_with('=') && s.len() > 1 => {
            cell.set_formula(&s[1..]);
        }
        Value::String(s) => {
            // numeric-looking text becomes a number so formulas can use it (but keep "007", "+82…")
            let t = s.trim();
            let leading_zero = t.len() > 1 && t.starts_with('0') && !t.starts_with("0.");
            match t.parse::<f64>() {
                Ok(n) if !leading_zero && !t.starts_with('+') && n.is_finite() => {
                    cell.set_value_number(n);
                }
                _ => {
                    cell.set_value_string(s.as_str());
                }
            }
        }
        other => {
            cell.set_value_string(other.to_string());
        }
    }
}

fn sheet_mut<'a>(book: &'a mut us::Spreadsheet, name: Option<&str>) -> Result<&'a mut us::Worksheet> {
    if let Some(n) = name {
        if !book.get_sheet_collection().iter().any(|s| s.get_name() == n) && n.parse::<usize>().is_err() {
            // a fresh workbook's untouched "Sheet1" is renamed; otherwise a new sheet is added
            let fresh = book.get_sheet_count() == 1 && book.get_sheet(&0).is_some_and(|s| s.get_name() == "Sheet1" && s.get_cell_collection().is_empty());
            if fresh {
                book.get_sheet_mut(&0).context("sheet")?.set_name(n);
            } else {
                book.new_sheet(n).map_err(|e| anyhow!("add sheet {n}: {e}"))?;
            }
        }
    }
    let idx = sheet_index(book, name)?;
    book.get_sheet_mut(&idx).context("sheet")
}

fn apply(book: &mut us::Spreadsheet, op: &Value) -> Result<String> {
    let kind = arg_str(op, "op")?;
    let sheet = arg_opt_str(op, "sheet");
    match kind {
        "set" => {
            let cell = arg_str(op, "cell")?;
            let (c, r) = parse_cell(cell)?;
            let v = op.get("value").cloned().unwrap_or(Value::Null);
            set_value(sheet_mut(book, sheet)?.get_cell_mut((c, r)), &v);
            Ok(format!("set {cell}"))
        }
        "set_rows" => {
            let (c0, r0) = parse_cell(arg_opt_str(op, "start").unwrap_or("A1"))?;
            let rows = op.get("rows").and_then(|v| v.as_array()).context("`rows` must be an array of arrays")?;
            let ws = sheet_mut(book, sheet)?;
            let mut n = 0;
            for (i, row) in rows.iter().enumerate() {
                let row = row.as_array().context("each row must be an array")?;
                for (j, v) in row.iter().enumerate() {
                    set_value(ws.get_cell_mut((c0 + j as u32, r0 + i as u32)), v);
                    n += 1;
                }
            }
            Ok(format!("wrote {n} cells from {}{}", num_to_col(c0), r0))
        }
        "add_sheet" => {
            let name = arg_str(op, "name")?;
            book.new_sheet(name).map_err(|e| anyhow!("add_sheet {name}: {e}"))?;
            Ok(format!("added sheet {name}"))
        }
        "rename_sheet" => {
            let name = arg_str(op, "name")?;
            sheet_mut(book, sheet)?.set_name(name);
            Ok(format!("renamed sheet to {name}"))
        }
        "delete_sheet" => {
            let idx = sheet_index(book, sheet)?;
            book.remove_sheet(idx).map_err(|e| anyhow!("delete_sheet: {e}"))?;
            Ok("deleted sheet".into())
        }
        "insert_rows" | "delete_rows" => {
            let row = arg_u64(op, "row").context("`row`")? as u32;
            let count = arg_u64(op, "count").unwrap_or(1) as u32;
            let ws = sheet_mut(book, sheet)?;
            if kind == "insert_rows" {
                ws.insert_new_row(&row, &count);
            } else {
                ws.remove_row(&row, &count);
            }
            Ok(format!("{kind} at {row} x{count}"))
        }
        "merge" => {
            let range = arg_str(op, "range")?;
            parse_range(range)?;
            sheet_mut(book, sheet)?.add_merge_cells(range);
            Ok(format!("merged {range}"))
        }
        "column_width" => {
            let cols = arg_str(op, "columns")?;
            let width = op.get("width").and_then(|v| v.as_f64()).context("`width`")?;
            let (a, b) = cols.split_once(':').unwrap_or((cols, cols));
            let ws = sheet_mut(book, sheet)?;
            for c in col_to_num(a)?..=col_to_num(b)? {
                ws.get_column_dimension_by_number_mut(&c).set_width(width);
            }
            Ok(format!("width {width} for {cols}"))
        }
        "style" => {
            let range = arg_str(op, "range")?;
            let ((c1, r1), (c2, r2)) = parse_range(range)?;
            let ws = sheet_mut(book, sheet)?;
            for r in r1..=r2 {
                for c in c1..=c2 {
                    let st = ws.get_style_mut((c, r));
                    if let Some(b) = op.get("bold").and_then(|v| v.as_bool()) {
                        st.get_font_mut().set_bold(b);
                    }
                    if let Some(b) = op.get("italic").and_then(|v| v.as_bool()) {
                        st.get_font_mut().set_italic(b);
                    }
                    if let Some(sz) = op.get("font_size").and_then(|v| v.as_f64()) {
                        st.get_font_mut().set_size(sz);
                    }
                    if let Some(col) = arg_opt_str(op, "font_color") {
                        st.get_font_mut().get_color_mut().set_argb(argb(col));
                    }
                    if let Some(col) = arg_opt_str(op, "fill") {
                        st.set_background_color(argb(col));
                    }
                    if let Some(f) = arg_opt_str(op, "number_format") {
                        st.get_number_format_mut().set_format_code(f);
                    }
                    if let Some(a) = arg_opt_str(op, "align") {
                        let v = match a {
                            "center" => us::HorizontalAlignmentValues::Center,
                            "right" => us::HorizontalAlignmentValues::Right,
                            "left" => us::HorizontalAlignmentValues::Left,
                            _ => us::HorizontalAlignmentValues::General,
                        };
                        st.get_alignment_mut().set_horizontal(v);
                    }
                    if let Some(w) = op.get("wrap").and_then(|v| v.as_bool()) {
                        st.get_alignment_mut().set_wrap_text(w);
                    }
                    if op.get("border").and_then(|v| v.as_bool()) == Some(true) {
                        let b = st.get_borders_mut();
                        b.get_left_mut().set_border_style(us::Border::BORDER_THIN);
                        b.get_right_mut().set_border_style(us::Border::BORDER_THIN);
                        b.get_top_mut().set_border_style(us::Border::BORDER_THIN);
                        b.get_bottom_mut().set_border_style(us::Border::BORDER_THIN);
                    }
                }
            }
            Ok(format!("styled {range}"))
        }
        other => bail!("unknown op `{other}` (use set, set_rows, add_sheet, rename_sheet, delete_sheet, insert_rows, delete_rows, merge, column_width, style)"),
    }
}

fn argb(c: &str) -> String {
    let c = c.trim_start_matches('#').to_uppercase();
    if c.len() == 6 { format!("FF{c}") } else { c }
}

pub fn write_ops(path: &Path, ops: &[Value]) -> Result<Vec<String>> {
    let mut book = if path.exists() { open(path)? } else { us::new_file() };
    let mut log = vec![];
    for (i, op) in ops.iter().enumerate() {
        log.push(apply(&mut book, op).with_context(|| format!("operation {} ({})", i + 1, op))?);
    }
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    us::writer::xlsx::write(&book, path).map_err(|e| anyhow!("cannot save {}: {e:?}", path.display()))?;
    Ok(log)
}

pub struct XlsxWrite;
impl Tool for XlsxWrite {
    fn name(&self) -> &str {
        "xlsx_write"
    }
    fn description(&self) -> String {
        r##"Create or edit an .xlsx workbook by applying operations in order, then save. The file is created if missing (with "Sheet1"). Operations (objects with `op`):
- {"op":"set","sheet":"Sheet1","cell":"B2","value":42}  — strings starting with "=" become formulas, e.g. "=SUM(B2:B9)"
- {"op":"set_rows","sheet":"Sheet1","start":"A1","rows":[["Name","Qty"],["Apple",3]]}
- {"op":"add_sheet","name":"Summary"} / {"op":"rename_sheet","sheet":"Sheet1","name":"Data"} / {"op":"delete_sheet","sheet":"Old"}
- {"op":"insert_rows","sheet":"Data","row":5,"count":2} / {"op":"delete_rows",...}
- {"op":"style","sheet":"Data","range":"A1:D1","bold":true,"fill":"#FFF2CC","font_color":"#000000","number_format":"#,##0","align":"center","wrap":true,"border":true,"font_size":12}
- {"op":"column_width","sheet":"Data","columns":"A:D","width":18} / {"op":"merge","sheet":"Data","range":"A1:D1"}
Omit "sheet" to use the first sheet."##
            .into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"path": {"type": "string"}, "operations": {"type": "array", "items": {"type": "object"}}}, "required": ["path", "operations"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let p = cx.resolve(arg_str(args, "path")?);
        cx.check_writable(&p)?;
        let ops: Vec<Value> = match args.get("operations") {
            Some(Value::Array(a)) => a.clone(),
            Some(Value::String(s)) => serde_json::from_str(s).context("operations must be a JSON array")?,
            _ => bail!("missing `operations` array"),
        };
        let existed = p.exists();
        let log = write_ops(&p, &ops)?;
        Ok(ToolOutput::text(format!("{} {} with {} operation(s): {}\nFormulas are stored uncalculated; run xlsx_recalc to compute and check them.", if existed { "Updated" } else { "Created" }, p.display(), log.len(), log.join("; "))))
    }
}

/// Recalculate with Microsoft Excel: open through LaunchServices (which grants the sandboxed
/// app access to the file), then calculate and save via AppleScript.
pub fn excel_recalc(path: &Path) -> Result<()> {
    if !Path::new("/Applications/Microsoft Excel.app").exists() {
        bail!("Microsoft Excel is not installed");
    }
    let name = path.file_name().and_then(|n| n.to_str()).context("file name")?.replace('"', "");
    let st = std::process::Command::new("open").args(["-g", "-a", "Microsoft Excel"]).arg(path).status()?;
    if !st.success() {
        bail!("could not open the workbook in Excel");
    }
    let script = format!(
        r#"with timeout of 20 seconds
    tell application "Microsoft Excel"
        repeat 60 times
            if exists workbook "{name}" then exit repeat
            delay 0.5
        end repeat
        set wb to workbook "{name}"
        calculate full
        save wb
        close wb saving no
    end tell
end timeout"#
    );
    let mut cmd = std::process::Command::new("osascript");
    cmd.arg("-e").arg(script);
    let r = super::shell::run_command(cmd, std::time::Duration::from_secs(45))?;
    if r.code != Some(0) {
        let hint = if r.output.contains("-1743") || r.output.contains("-1712") || r.timed_out {
            " — macOS may be asking for permission to control Microsoft Excel (System Settings › Privacy & Security › Automation)"
        } else {
            ""
        };
        bail!("Excel recalculation failed: {}{hint}", r.output.trim());
    }
    Ok(())
}

pub struct XlsxRecalc;
impl Tool for XlsxRecalc {
    fn name(&self) -> &str {
        "xlsx_recalc"
    }
    fn description(&self) -> String {
        "Recalculate every formula with Microsoft Excel (falls back to Buer's built-in evaluator) and show the results, to verify formulas.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"path": {"type": "string"}, "sheet": {"type": "string"}, "range": {"type": "string"}}, "required": ["path"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let p = cx.resolve(arg_str(args, "path")?);
        cx.check_writable(&p)?;
        let note = match excel_recalc(&p) {
            Ok(()) => "Recalculated and saved with Microsoft Excel.".to_string(),
            Err(e) => format!("Excel recalculation unavailable ({e:#}); values below come from Buer's built-in evaluator."),
        };
        Ok(ToolOutput::text(format!("{note}\n{}", clip(&describe(&p, arg_opt_str(args, "sheet"), arg_opt_str(args, "range"), 60)?, 30_000))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coordinates() {
        assert_eq!(col_to_num("A").unwrap(), 1);
        assert_eq!(col_to_num("AA").unwrap(), 27);
        assert_eq!(num_to_col(28), "AB");
        assert_eq!(parse_cell("$C$12").unwrap(), (3, 12));
        assert_eq!(parse_range("C3:A1").unwrap(), ((1, 1), (3, 3)));
    }
    #[test]
    fn create_edit_read_roundtrip() {
        let dir = std::env::temp_dir().join(format!("buer-xlsx-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.xlsx");
        write_ops(&p, &[
            json!({"op":"set_rows","start":"A1","rows":[["Item","Qty","Price"],["Apple",3,1.5],["Pear","4","2"]]}),
            json!({"op":"set","cell":"D2","value":"=B2*C2"}),
            json!({"op":"style","range":"A1:C1","bold":true,"fill":"#FFFF00"}),
            json!({"op":"add_sheet","name":"Summary"}),
            json!({"op":"set","sheet":"Summary","cell":"A1","value":"합계"}),
        ]).unwrap();
        write_ops(&p, &[json!({"op":"insert_rows","row":2,"count":1}), json!({"op":"set","cell":"A2","value":"Fig"})]).unwrap();
        let d = describe(&p, None, None, 60).unwrap();
        assert!(d.contains("\"Summary\""), "{d}");
        assert!(d.contains("2 | Fig"), "{d}");
        assert!(d.contains("4 | Pear | 4 | 2"), "{d}");
        assert!(d.contains("B3*C3"), "formula should shift with the inserted row: {d}");
        let s = describe(&p, Some("Summary"), Some("A1"), 5).unwrap();
        assert!(s.contains("합계"));
        // writing to a missing sheet creates it
        write_ops(&p, &[json!({"op":"set","sheet":"New","cell":"A1","value":1})]).unwrap();
        assert!(describe(&p, None, None, 5).unwrap().contains("\"New\""));
        // a fresh workbook's default sheet is renamed instead of left empty
        let q = dir.join("fresh.xlsx");
        write_ops(&q, &[json!({"op":"set_rows","sheet":"Sales","rows":[["x"]]})]).unwrap();
        let d = describe(&q, None, None, 5).unwrap();
        assert!(d.contains("\"Sales\"") && !d.contains("\"Sheet1\""), "{d}");
        std::fs::remove_dir_all(dir).ok();
    }
}
