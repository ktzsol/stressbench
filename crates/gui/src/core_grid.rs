//! Per-core quality heat grid of the History run detail: cores grouped by L3, coloured by verdict.
use crate::theme;
use analysis::units::{fmt_rate, fmt_value};
use eframe::egui;
use std::collections::BTreeMap;
use store::CoreVerdict;

const CELL: egui::Vec2 = egui::vec2(44.0, 34.0);
const LABEL_W: f32 = 56.0;
const SWATCH: f32 = 12.0;
const VERDICTS: [CoreVerdict; 5] =
    [CoreVerdict::Errors, CoreVerdict::Suspect, CoreVerdict::Stretched, CoreVerdict::Clean, CoreVerdict::NotTested];

/// Style of one note line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Note {
    /// Warning colour.
    Warn,
    /// Normal text.
    Plain,
    /// De-emphasised text.
    Weak,
}

/// Indices into `m.cores` grouped by L3 (known ascending, unknown last), ascending core id within a group.
pub(crate) fn groups(m: &store::CoreMap) -> Vec<(Option<u32>, Vec<usize>)> {
    let mut by: BTreeMap<Option<u32>, Vec<usize>> = BTreeMap::new();
    for (i, c) in m.cores.iter().enumerate() {
        by.entry(c.l3).or_default().push(i);
    }
    let mut out: Vec<(Option<u32>, Vec<usize>)> = by.into_iter().collect();
    for (_, v) in &mut out {
        v.sort_by_key(|&i| m.cores[i].core);
    }
    // `None` sorts before `Some` in an Option key: move it last.
    out.sort_by_key(|(l3, _)| (l3.is_none(), *l3));
    out
}

/// Second cell line, so colour is never the only cue.
pub(crate) fn verdict_short(v: CoreVerdict) -> &'static str {
    match v {
        CoreVerdict::Errors => "ERR",
        CoreVerdict::Suspect => "SUSP",
        CoreVerdict::Stretched => "STR",
        CoreVerdict::Clean => "ok",
        CoreVerdict::NotTested => "–",
    }
}

/// Black or white, whichever contrasts with `fill`.
pub(crate) fn text_on(fill: egui::Color32) -> egui::Color32 {
    let lum = 0.299 * f64::from(fill.r()) + 0.587 * f64::from(fill.g()) + 0.114 * f64::from(fill.b());
    if lum > 140.0 { egui::Color32::BLACK } else { egui::Color32::WHITE }
}

/// "mean (min lo – max hi)" of a channel in `unit`, formatted like every other telemetry value.
fn stats_text(s: &Option<store::ChannelStats>, unit: &str) -> String {
    match s {
        Some(s) => format!(
            "{} (min {} – max {})",
            fmt_value(s.mean, unit),
            fmt_value(s.min, unit),
            fmt_value(s.max, unit)
        ),
        None => "n/a".to_string(),
    }
}

/// Hover text of one core.
pub(crate) fn tooltip(c: &store::CoreQuality, unit: &str) -> String {
    let l3 = c.l3.map_or("?".to_string(), |l| l.to_string());
    let mut t = format!("Core {} · L3 {l3} · {}", c.core, store::core_verdict_text(c.verdict()));
    let cnt = |n: u64| if c.tested() || n > 0 { n.to_string() } else { "-".into() };
    if c.tested() {
        let ops = c.ops_per_sec.map_or("n/a".to_string(), |v| fmt_rate(v, unit));
        t.push_str(&format!("\n{} iterations · busy {:.1} s · {ops}", c.iterations, c.busy_ns as f64 / 1e9));
    } else {
        t.push_str("\nNo iterations on this core");
    }
    if c.tested() || c.verify_errors + c.verify_failures + c.workload_errors + c.hw_errors > 0 {
        t.push_str(&format!(
            "\nVerify errors {} · failed checks {} · workload errors {} · hardware errors {}",
            cnt(c.verify_errors),
            cnt(c.verify_failures),
            cnt(c.workload_errors),
            cnt(c.hw_errors)
        ));
    }
    if c.tested() {
        let stretch = c.stretch_pct.map_or("n/a".to_string(), |v| format!("{v:+.1} %"));
        t.push_str(&format!(
            "\nActive clock {}\nRequested clock {}\nStretch {stretch}\nRequested voltage {}\nPower {}\nSamples {}",
            stats_text(&c.active_clock, "MHz"),
            stats_text(&c.req_clock, "MHz"),
            stats_text(&c.vid, "V"),
            stats_text(&c.power, "W"),
            c.active_clock.as_ref().map_or("n/a".to_string(), |s| s.samples.to_string())
        ));
    }
    t
}

/// Notes under the grid (shorter than the CLI/report wording), suspect first.
pub(crate) fn notes(m: &store::CoreMap) -> Vec<(Note, String)> {
    let mut out = Vec::new();
    if let Some(t) = store::core_suspect_text(&m.suspect_cores) {
        out.push((Note::Warn, t));
    }
    if m.skipped_events > 0 {
        out.push((Note::Plain, format!("{} error events could not be read and are not counted", m.skipped_events)));
    }
    let u = &m.unattributed;
    let parts: Vec<String> = [(u.verify_errors, "verify"), (u.workload_errors, "workload"), (u.hw_errors, "hardware")]
        .into_iter()
        .filter(|(n, _)| *n > 0)
        .map(|(n, what)| format!("{n} {what}"))
        .collect();
    if !parts.is_empty() {
        out.push((Note::Plain, format!("Not tied to a core: {}", parts.join(", "))));
    }
    if !m.has_req_clock {
        out.push((Note::Weak, "Clock stretch not measured on this CPU".to_string()));
    }
    out
}

/// Fills `rect` with the verdict colour and outlines it (suspect: extra strong 2 px stroke).
fn paint_box(ui: &egui::Ui, rect: egui::Rect, v: CoreVerdict) -> egui::Color32 {
    let fill = theme::core_verdict(ui, v);
    let radius = egui::CornerRadius::same(3);
    let p = ui.painter();
    p.rect_filled(rect, radius, fill);
    p.rect_stroke(rect, radius, ui.visuals().widgets.noninteractive.bg_stroke, egui::StrokeKind::Inside);
    if v == CoreVerdict::Suspect {
        p.rect_stroke(rect, radius, egui::Stroke::new(2.0, ui.visuals().strong_text_color()), egui::StrokeKind::Inside);
    }
    fill
}

/// Header, grid, legend and notes.
pub(crate) fn ui(ui: &mut egui::Ui, m: &store::CoreMap, unit: &str) {
    let tested = m.cores.iter().filter(|c| c.tested()).count();
    let mut head = format!("{tested}/{} cores tested", m.cores.len());
    // The same words as the Cores control; any other pinning is not worth a segment.
    match m.pinning.as_deref() {
        Some("core_cycle") => head.push_str(" · core cycle"),
        Some("cores") => head.push_str(" · specific cores"),
        _ => {}
    }
    if m.interrupted {
        head.push_str(" · interrupted");
    }
    ui.weak(head);
    for (l3, idxs) in groups(m) {
        ui.horizontal_wrapped(|ui| {
            let label = l3.map_or("L3 ?".to_string(), |n| format!("L3 {n}"));
            ui.add_sized([LABEL_W, CELL.y], egui::Label::new(egui::RichText::new(label).weak()));
            for i in idxs {
                let c = &m.cores[i];
                let v = c.verdict();
                let (rect, resp) = ui.allocate_exact_size(CELL, egui::Sense::hover());
                let fill = paint_box(ui, rect, v);
                let col = text_on(fill);
                let p = ui.painter();
                p.text(
                    rect.center_top() + egui::vec2(0.0, 4.0),
                    egui::Align2::CENTER_TOP,
                    c.core.to_string(),
                    egui::FontId::proportional(14.0),
                    col,
                );
                p.text(
                    rect.center_bottom() - egui::vec2(0.0, 3.0),
                    egui::Align2::CENTER_BOTTOM,
                    verdict_short(v),
                    egui::FontId::proportional(10.0),
                    col,
                );
                resp.on_hover_text(tooltip(c, unit));
            }
        });
    }
    ui.horizontal_wrapped(|ui| {
        for v in VERDICTS {
            let (rect, _) = ui.allocate_exact_size(egui::vec2(SWATCH, SWATCH), egui::Sense::hover());
            paint_box(ui, rect, v);
            let label = ui.label(format!("{} ({})", store::core_verdict_text(v), verdict_short(v)));
            if v == CoreVerdict::Stretched {
                label.on_hover_text(format!(
                    "Active clock at least {:.1} % below the requested clock",
                    store::STRETCH_FLAG_PCT
                ));
            }
            ui.add_space(6.0);
        }
    });
    for (kind, text) in notes(m) {
        match kind {
            Note::Warn => {
                ui.colored_label(theme::warn(ui), text);
            }
            Note::Plain => {
                ui.label(text);
            }
            Note::Weak => {
                ui.weak(text);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use store::{ChannelStats, CoreMap, CoreQuality, Unattributed};

    fn q(core: u32, l3: Option<u32>, iterations: u64) -> CoreQuality {
        CoreQuality {
            core,
            l3,
            iterations,
            busy_ns: iterations * 10_000_000,
            ops: iterations,
            ops_per_sec: (iterations > 0).then_some(100.0),
            verify_errors: 0,
            verify_failures: 0,
            workload_errors: 0,
            hw_errors: 0,
            active_clock: None,
            req_clock: None,
            stretch_pct: None,
            vid: None,
            power: None,
            suspect: false,
        }
    }

    fn map(cores: Vec<CoreQuality>) -> CoreMap {
        CoreMap {
            run_id: 1,
            workload_id: "cpu.mock".into(),
            pinning: Some("core_cycle".into()),
            interrupted: false,
            cores,
            unattributed: Unattributed::default(),
            suspect_cores: Vec::new(),
            has_req_clock: true,
            skipped_events: 0,
        }
    }

    fn st(mean: f64, samples: u32) -> ChannelStats {
        ChannelStats { mean, min: mean - 1.0, max: mean + 1.0, samples }
    }

    #[test]
    fn groups_by_l3_then_unknown() {
        let m = map(vec![q(0, Some(1), 1), q(1, Some(0), 1), q(2, None, 1), q(3, Some(0), 1)]);
        assert_eq!(groups(&m), vec![(Some(0), vec![1, 3]), (Some(1), vec![0]), (None, vec![2])]);
    }

    #[test]
    fn tooltip_untested_suspect() {
        let mut c = q(4, Some(0), 0);
        c.suspect = true;
        let t = tooltip(&c, "ops");
        assert!(t.contains("suspect") && t.contains("No iterations"), "{t}");
        assert!(!t.contains("MHz"), "{t}");
    }

    #[test]
    fn tooltip_tested_core() {
        let mut c = q(7, Some(1), 100);
        c.active_clock = Some(st(4800.0, 9));
        c.req_clock = Some(st(5000.0, 9));
        c.stretch_pct = Some(4.0);
        c.vid = Some(st(1.35, 9));
        c.power = Some(st(11.0, 9));
        let t = tooltip(&c, "ops");
        assert!(t.contains("Core 7") && t.contains("L3 1") && t.contains("stretched"), "{t}");
        assert!(t.contains(&format!("Active clock {}", fmt_value(4800.0, "MHz"))), "{t}");
        assert!(t.contains("Active clock 4.80 GHz (min 4.80 GHz – max 4.80 GHz)"), "{t}");
        assert!(t.contains("Requested clock 5.00 GHz") && t.contains("Stretch +4.0 %"), "{t}");
        assert!(t.contains("Requested voltage 1.350 V (min 0.350 V – max 2.350 V)"), "{t}");
        assert!(t.contains("Power 11.0 W") && t.contains("Samples 9"), "{t}");
        assert!(t.contains("Verify errors 0 · failed checks 0 · workload errors 0 · hardware errors 0"), "{t}");
        assert!(t.contains("100 iterations · busy 1.0 s"), "{t}");
        assert!(t.contains(&fmt_rate(100.0, "ops")), "{t}");
    }

    #[test]
    fn notes_cover_cli_lines() {
        let mut m = map(vec![q(3, None, 0)]);
        m.suspect_cores = vec![3];
        m.unattributed.hw_errors = 2;
        m.has_req_clock = false;
        m.skipped_events = 1;
        let n = notes(&m);
        assert_eq!(n[0], (Note::Warn, store::core_suspect_text(&[3]).unwrap()));
        assert!(n.contains(&(Note::Plain, "Not tied to a core: 2 hardware".to_string())), "{n:?}");
        assert!(n.contains(&(Note::Weak, "Clock stretch not measured on this CPU".to_string())), "{n:?}");
        assert!(n.iter().any(|(_, s)| s.contains("could not be read")));
        assert_eq!(n.len(), 4);

        m.unattributed.verify_errors = 1;
        m.unattributed.workload_errors = 3;
        let n = notes(&m);
        assert!(n.contains(&(Note::Plain, "Not tied to a core: 1 verify, 3 workload, 2 hardware".to_string())));

        // Nothing to say for a clean run on a CPU with a requested clock.
        assert!(notes(&map(vec![q(0, None, 1)])).is_empty());
    }

    #[test]
    fn render_explains_the_codes_and_names_pinning_like_the_cores_control() {
        let mut stretched = q(1, Some(0), 100);
        stretched.stretch_pct = Some(4.0);
        let mut m = map(vec![q(0, Some(0), 100), stretched]);
        m.pinning = None;
        let lines = crate::monitor::test_text::rendered_lines(800.0, |u| super::ui(u, &m, "ops"));
        assert!(lines.iter().any(|l| l == "2/2 cores tested"), "{lines:?}");
        assert!(lines.iter().any(|l| l == "errors (ERR)"), "{lines:?}");
        assert!(lines.iter().any(|l| l == "stretched (STR)"), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("pinning")), "{lines:?}");
        m.pinning = Some("core_cycle".into());
        let lines = crate::monitor::test_text::rendered_lines(800.0, |u| super::ui(u, &m, "ops"));
        assert!(lines.iter().any(|l| l == "2/2 cores tested · core cycle"), "{lines:?}");
        m.pinning = Some("cores".into());
        let lines = crate::monitor::test_text::rendered_lines(800.0, |u| super::ui(u, &m, "ops"));
        assert!(lines.iter().any(|l| l == "2/2 cores tested · specific cores"), "{lines:?}");
        for other in ["none", "physical_first"] {
            m.pinning = Some(other.into());
            let lines = crate::monitor::test_text::rendered_lines(800.0, |u| super::ui(u, &m, "ops"));
            assert!(lines.iter().any(|l| l == "2/2 cores tested"), "{other}: {lines:?}");
        }
    }


    #[test]
    fn verdict_short_distinct() {
        let mut s: Vec<&str> = VERDICTS.iter().map(|v| verdict_short(*v)).collect();
        s.sort_unstable();
        s.dedup();
        assert_eq!(s.len(), 5);
    }

    #[test]
    fn text_on_contrasts() {
        assert_eq!(text_on(egui::Color32::from_rgb(205, 185, 60)), egui::Color32::BLACK);
        assert_eq!(text_on(egui::Color32::from_rgb(20, 30, 40)), egui::Color32::WHITE);
    }
}
