//! Intermediate report model and its two renderers (Markdown, self-contained HTML).

use analysis::units::fmt_compact;

/// One bar of a [`Block::Bars`] chart.
#[derive(Debug, Clone)]
pub(crate) struct Bar {
    pub label: String,
    pub value: f64,
    /// 95% confidence interval (low, high).
    pub ci: Option<(f64, f64)>,
}

/// One block of a report.
#[derive(Debug, Clone)]
pub(crate) enum Block {
    Title(String),
    Heading(String),
    Para(String),
    Warn(String),
    List(Vec<String>),
    KeyValues(Vec<(String, String)>),
    Table {
        head: Vec<String>,
        rows: Vec<Vec<String>>,
        /// Columns from this index on are right-aligned.
        numeric_from: usize,
    },
    Bars {
        title: String,
        unit: String,
        items: Vec<Bar>,
    },
}

// ===== Markdown =====

/// A table cell: backslash, pipe, `<` and `&` escaped, line breaks turned into spaces. `*` stays as it is: the trailing
/// " *" caveat mark renders literally in a cell.
fn md_cell(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' | '|' | '<' | '&' => {
                o.push('\\');
                o.push(c);
            }
            '\r' | '\n' => o.push(' '),
            _ => o.push(c),
        }
    }
    o
}

/// One line of text outside a table: line breaks turned into spaces, every Markdown inline special backslash-escaped,
/// and a leading block marker (heading, list item, setext rule, ordered list) defused.
fn md_text(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' | '`' | '*' | '_' | '[' | ']' | '<' | '>' | '&' | '|' => {
                o.push('\\');
                o.push(c);
            }
            '\r' | '\n' => o.push(' '),
            _ => o.push(c),
        }
    }
    let lead = o.len() - o.trim_start_matches(' ').len();
    let rest = &o[lead..];
    let digits = rest.chars().take_while(char::is_ascii_digit).count();
    let at = if rest.starts_with(['#', '-', '+', '=']) {
        Some(lead)
    } else if digits > 0 && rest[digits..].starts_with(['.', ')']) {
        Some(lead + digits)
    } else {
        None
    };
    if let Some(i) = at {
        o.insert(i, '\\');
    }
    o
}

/// The lines of a paragraph, each through [`md_text`], joined with `sep`.
fn md_lines(s: &str, sep: &str) -> String {
    s.split('\n').map(md_text).collect::<Vec<_>>().join(sep)
}

fn md_row(cells: impl Iterator<Item = String>) -> String {
    let v: Vec<String> = cells.collect();
    format!("| {} |", v.join(" | "))
}

pub(crate) fn to_markdown(blocks: &[Block]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for b in blocks {
        match b {
            Block::Title(t) => parts.push(format!("# {}", md_text(t))),
            Block::Heading(h) => parts.push(format!("## {}", md_text(h))),
            Block::Para(p) => parts.push(md_lines(p, "\n")),
            Block::Warn(w) => parts.push(format!("> **Warning:** {}", md_lines(w, "\n> "))),
            Block::List(items) => {
                parts.push(items.iter().map(|i| format!("- {}", md_text(i))).collect::<Vec<_>>().join("\n"));
            }
            Block::KeyValues(kv) => {
                let mut s = String::from("| Field | Value |\n|---|---|");
                for (k, v) in kv {
                    s.push('\n');
                    s.push_str(&md_row([md_cell(k), md_cell(v)].into_iter()));
                }
                parts.push(s);
            }
            Block::Table { head, rows, numeric_from } => {
                let mut s = md_row(head.iter().map(|h| md_cell(h)));
                s.push('\n');
                let seps: Vec<&str> = (0..head.len()).map(|j| if j >= *numeric_from { "---:" } else { "---" }).collect();
                s.push_str(&format!("|{}|", seps.join("|")));
                for r in rows {
                    s.push('\n');
                    s.push_str(&md_row(r.iter().map(|c| md_cell(c))));
                }
                parts.push(s);
            }
            // The same numbers are already in the tables.
            Block::Bars { .. } => {}
        }
    }
    let mut out = parts.join("\n\n");
    out.push('\n');
    out
}

// ===== HTML =====

/// Escapes a text node or attribute value.
fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '"' => o.push_str("&quot;"),
            '\'' => o.push_str("&#39;"),
            _ => o.push(c),
        }
    }
    o
}

const CSS: &str = "\
body{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;\
line-height:1.45;color:#1b1f23;background:#fff}\
h1{font-size:1.6rem;margin-bottom:.5rem}h2{font-size:1.2rem;margin-top:2rem;border-bottom:1px solid #d0d7de}\
h3{font-size:1rem;margin:1rem 0 .25rem}\
p{white-space:pre-line}\
table{border-collapse:collapse;margin:.75rem 0;width:100%}\
th,td{border:1px solid #d0d7de;padding:.3rem .6rem;text-align:left;vertical-align:top}\
thead th,table.kv th{background:#f0f3f6}\
table.kv th{width:14rem;font-weight:600}\
tbody tr:nth-child(even){background:#f6f8fa}\
.num{text-align:right;font-variant-numeric:tabular-nums}\
.warn{border:1px solid #d4a72c;background:#fff8c5;padding:.5rem .8rem;border-radius:4px}\
svg{max-width:100%;height:auto;color:#1b1f23}svg text{fill:currentColor;font-size:12px}\
svg .bar{fill:#4c78a8}svg .wh{stroke:currentColor;stroke-width:1.5}\
@media (prefers-color-scheme:dark){\
body{color:#e6edf3;background:#0d1117}h2,th,td{border-color:#30363d}\
thead th,table.kv th{background:#161b22}tbody tr:nth-child(even){background:#12171e}\
.warn{background:#3b2e00;border-color:#9e6a03}svg{color:#e6edf3}svg .bar{fill:#6a9fd1}}";

const SVG_W: f64 = 640.0;
const SVG_LABEL_W: f64 = 180.0;
const SVG_ROW_H: f64 = 26.0;
/// Room right of the longest bar for the value text.
const SVG_VALUE_W: f64 = 110.0;
const LABEL_MAX_CHARS: usize = 24;

/// Truncates on a char boundary to at most [`LABEL_MAX_CHARS`] chars, ending in "…" when cut.
fn short_label(s: &str) -> String {
    if s.chars().count() <= LABEL_MAX_CHARS {
        return s.to_string();
    }
    let mut t: String = s.chars().take(LABEL_MAX_CHARS - 1).collect();
    t.push('…');
    t
}

fn bars_html(title: &str, unit: &str, items: &[Bar]) -> String {
    let items: Vec<&Bar> = items.iter().filter(|b| b.value.is_finite()).collect();
    let ci_of = |b: &Bar| b.ci.filter(|(lo, hi)| lo.is_finite() && hi.is_finite());
    let scale = items
        .iter()
        .flat_map(|b| [Some(b.value), ci_of(b).map(|c| c.1)])
        .flatten()
        .fold(0.0_f64, f64::max);
    let mut s = format!("<h3>{}</h3>\n", esc(title));
    if items.is_empty() || scale <= 0.0 || !scale.is_finite() {
        s.push_str("<p>no data to chart</p>");
        return s;
    }
    let plot_w = SVG_W - SVG_LABEL_W - SVG_VALUE_W;
    let x_of = |v: f64| SVG_LABEL_W + v.clamp(0.0, scale) / scale * plot_w;
    let height = items.len() as f64 * SVG_ROW_H + 4.0;
    s.push_str(&format!(
        "<svg width=\"{SVG_W}\" height=\"{height}\" viewBox=\"0 0 {SVG_W} {height}\" role=\"img\" aria-label=\"{}\">\n",
        esc(title)
    ));
    for (i, b) in items.iter().enumerate() {
        let top = i as f64 * SVG_ROW_H + 2.0;
        let mid = top + SVG_ROW_H / 2.0;
        let x1 = x_of(b.value);
        let mut end = x1;
        s.push_str(&format!("<g><title>{}: {} {}</title>\n", esc(&b.label), fmt_compact(b.value), esc(unit)));
        s.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\">{}</text>\n",
            SVG_LABEL_W - 4.0,
            mid + 4.0,
            esc(&short_label(&b.label))
        ));
        s.push_str(&format!(
            "<rect class=\"bar\" x=\"{SVG_LABEL_W}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\"/>\n",
            top + 4.0,
            x1 - SVG_LABEL_W,
            SVG_ROW_H - 8.0
        ));
        if let Some((lo, hi)) = ci_of(b) {
            let (xl, xh) = (x_of(lo), x_of(hi));
            end = end.max(xh);
            s.push_str(&format!(
                "<line class=\"wh\" x1=\"{xl:.1}\" y1=\"{mid:.1}\" x2=\"{xh:.1}\" y2=\"{mid:.1}\"/>\n\
                 <line class=\"wh\" x1=\"{xl:.1}\" y1=\"{:.1}\" x2=\"{xl:.1}\" y2=\"{:.1}\"/>\n\
                 <line class=\"wh\" x1=\"{xh:.1}\" y1=\"{:.1}\" x2=\"{xh:.1}\" y2=\"{:.1}\"/>\n",
                mid - 5.0,
                mid + 5.0,
                mid - 5.0,
                mid + 5.0
            ));
        }
        s.push_str(&format!("<text x=\"{:.1}\" y=\"{:.1}\">{}</text>\n</g>\n", end + 6.0, mid + 4.0, fmt_compact(b.value)));
    }
    s.push_str("</svg>");
    s
}

fn table_html(head: &[String], rows: &[Vec<String>], numeric_from: usize) -> String {
    let cls = |j: usize| if j >= numeric_from { " class=\"num\"" } else { "" };
    let mut s = String::from("<table>\n<thead><tr>");
    for (j, h) in head.iter().enumerate() {
        s.push_str(&format!("<th{}>{}</th>", cls(j), esc(h)));
    }
    s.push_str("</tr></thead>\n<tbody>\n");
    for r in rows {
        s.push_str("<tr>");
        for (j, c) in r.iter().enumerate() {
            s.push_str(&format!("<td{}>{}</td>", cls(j), esc(c)));
        }
        s.push_str("</tr>\n");
    }
    s.push_str("</tbody>\n</table>");
    s
}

pub(crate) fn to_html(title: &str, blocks: &[Block]) -> String {
    let mut body: Vec<String> = Vec::new();
    for b in blocks {
        body.push(match b {
            Block::Title(t) => format!("<h1>{}</h1>", esc(t)),
            Block::Heading(h) => format!("<h2>{}</h2>", esc(h)),
            Block::Para(p) => format!("<p>{}</p>", esc(p)),
            Block::Warn(w) => format!("<p class=\"warn\"><strong>Warning:</strong> {}</p>", esc(w)),
            Block::List(items) => {
                let li: Vec<String> = items.iter().map(|i| format!("<li>{}</li>", esc(i))).collect();
                format!("<ul>\n{}\n</ul>", li.join("\n"))
            }
            Block::KeyValues(kv) => {
                let rows: Vec<String> =
                    kv.iter().map(|(k, v)| format!("<tr><th>{}</th><td>{}</td></tr>", esc(k), esc(v))).collect();
                format!("<table class=\"kv\">\n{}\n</table>", rows.join("\n"))
            }
            Block::Table { head, rows, numeric_from } => table_html(head, rows, *numeric_from),
            Block::Bars { title, unit, items } => bars_html(title, unit, items),
        });
    }
    format!(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
         <title>{}</title>\n<style>{CSS}</style></head>\n<body>\n{}\n</body></html>\n",
        esc(title),
        body.join("\n")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const EVIL: &str = "<script>&\"'";

    fn s(x: &str) -> String {
        x.to_string()
    }

    #[test]
    fn html_escapes_every_text_node() {
        let blocks = vec![
            Block::Title(s(EVIL)),
            Block::Heading(s(EVIL)),
            Block::Para(s(EVIL)),
            Block::Warn(s(EVIL)),
            Block::List(vec![s(EVIL)]),
            Block::KeyValues(vec![(s(EVIL), s(EVIL))]),
            Block::Table { head: vec![s(EVIL)], rows: vec![vec![s(EVIL)]], numeric_from: 0 },
            Block::Bars { title: s(EVIL), unit: s(EVIL), items: vec![Bar { label: s(EVIL), value: 1.0, ci: None }] },
        ];
        let h = to_html(EVIL, &blocks);
        assert!(!h.contains("<script>"), "{h}");
        assert!(h.contains("&lt;script&gt;&amp;&quot;&#39;"));
    }

    #[test]
    fn markdown_table_escapes_pipes_and_newlines_and_aligns() {
        let blocks = vec![Block::Table {
            head: vec![s("a|b"), s("n")],
            rows: vec![vec![s("x|y\nz\r"), s("1")]],
            numeric_from: 1,
        }];
        let m = to_markdown(&blocks);
        assert!(m.contains("a\\|b"), "{m}");
        assert!(m.contains("x\\|y z "), "{m}");
        assert!(m.contains("|---|---:|"), "{m}");
        assert_eq!(m.lines().count(), 3);
    }

    #[test]
    fn markdown_escapes_the_text_outside_tables() {
        let m = to_markdown(&[Block::Para(s("* after a score: x"))]);
        assert_eq!(m, "\\* after a score: x\n");
        let m = to_markdown(&[Block::Heading(s("# a <img src=x> [l](u)"))]);
        assert_eq!(m, "## \\# a \\<img src=x\\> \\[l\\](u)\n");
        assert!(!m.replace("\\<", "").contains('<'), "{m}");
        let m = to_markdown(&[Block::List(vec![s("1. x\ny"), s("- z"), s("2) w"), s("a_b `c` | d & e")])]);
        assert_eq!(m, "- 1\\. x y\n- \\- z\n- 2\\) w\n- a\\_b \\`c\\` \\| d \\& e\n");
        let m = to_markdown(&[Block::Title(s("a\\b"))]);
        assert_eq!(m, "# a\\\\b\n");
        // A paragraph and a warning keep their line structure; every line is escaped on its own.
        let m = to_markdown(&[Block::Para(s("+ a\n= b\n12. c")), Block::Warn(s("# x\n* y"))]);
        assert_eq!(m, "\\+ a\n\\= b\n12\\. c\n\n> **Warning:** \\# x\n> \\* y\n");
        // Not a block marker: left alone.
        assert_eq!(md_text("v1.5 GiB/s - ok"), "v1.5 GiB/s - ok");
        assert_eq!(md_text("1.5 GiB/s"), "1\\.5 GiB/s");
        assert_eq!(md_text("  - x"), "  \\- x");
        assert_eq!(md_text("p<0.05"), "p\\<0.05");
    }

    #[test]
    fn markdown_cells_escape_backslash_pipe_angle_and_ampersand_but_not_the_caveat_star() {
        assert_eq!(md_cell(r"a\|b<c&d"), r"a\\\|b\<c\&d");
        assert_eq!(md_cell("9,000 *"), "9,000 *");
        assert_eq!(md_cell("x\r\ny"), "x  y");
    }

    #[test]
    fn bars_without_finite_data_render_no_chart() {
        let items = vec![
            Bar { label: s("a"), value: f64::NAN, ci: None },
            Bar { label: s("b"), value: f64::INFINITY, ci: None },
        ];
        let h = to_html("t", &[Block::Bars { title: s("T"), unit: s("u"), items }]);
        assert!(h.contains("no data to chart"));
        assert!(!h.contains("<svg"));
    }

    #[test]
    fn bars_with_ci_emit_whiskers() {
        let items = vec![Bar { label: s("a"), value: 10.0, ci: Some((8.0, 12.0)) }];
        let h = to_html("t", &[Block::Bars { title: s("T"), unit: s("u"), items }]);
        assert!(h.contains("<svg"));
        assert_eq!(h.matches("class=\"wh\"").count(), 3);
        let none = vec![Bar { label: s("a"), value: 10.0, ci: None }];
        let h = to_html("t", &[Block::Bars { title: s("T"), unit: s("u"), items: none }]);
        assert_eq!(h.matches("class=\"wh\"").count(), 0);
    }

    #[test]
    fn html_is_one_self_contained_document() {
        let h = to_html("t", &[Block::Title(s("x")), Block::Para(s("p"))]);
        assert!(h.starts_with("<!doctype html>"));
        assert_eq!(h.matches("<html").count(), 1);
        assert!(!h.contains("http"));
        assert!(!h.contains("src=") && !h.contains("href="));
    }

    #[test]
    fn long_non_ascii_labels_truncate_on_char_boundary() {
        let label = "é".repeat(30);
        let h = to_html("t", &[Block::Bars {
            title: s("T"),
            unit: s("u"),
            items: vec![Bar { label: label.clone(), value: 1.0, ci: None }],
        }]);
        let short = short_label(&label);
        assert_eq!(short.chars().count(), LABEL_MAX_CHARS);
        assert!(short.ends_with('…'));
        assert!(h.contains(&format!(">{short}</text>")));
        assert!(h.contains(&format!("<title>{label}:")));
    }
}
