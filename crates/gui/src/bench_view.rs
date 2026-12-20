//! The Bench page: the four fixed benchmarks with a minimal setup, and the widgets that show a benchmark result (the
//! live monitor header and the History detail read the same texts).
use crate::drives;
use crate::monitor::{self, HERO_SIZE, TILE_SIZE};
use crate::theme;
use analysis::bench::{BENCH_REPEATS, BENCHMARKS, BenchDef, PART_SECS, run_duration_secs};
use analysis::units::{fmt_rate, fmt_score};
use eframe::egui;
use engine::RunSpec;
use std::time::Duration;
use store::score::{
    BENCH_NOT_SUPPORTED, Headline, NOT_IN_OVERALL, NOT_SUPPORTED, NotScored, PartScore, RunScore,
    all_parts_not_supported,
};
use workload_api::Mode;

/// What the Bench page holds between frames. Only `stop_on_error` is persisted (gui-settings.json
/// `bench_stop_on_error`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BenchState {
    /// Index into `analysis::bench::BENCHMARKS`.
    pub selected: usize,
    /// Index into the GPU list (`device` order); used only with 2+ GPUs.
    pub gpu: usize,
    /// Storage test folder; "" = the default (temp) folder.
    pub dir: String,
    /// The "Stop on error" checkbox: end the benchmark at the first error and save it as Failed. On by default.
    pub stop_on_error: bool,
}

impl Default for BenchState {
    fn default() -> Self {
        Self { selected: 0, gpu: 0, dir: String::new(), stop_on_error: true }
    }
}

impl BenchState {
    /// The selected benchmark (the first when the index is out of range).
    pub(crate) fn def(&self) -> &'static BenchDef {
        BENCHMARKS.get(self.selected).unwrap_or(&BENCHMARKS[0])
    }

    /// The GPU the page runs on and shows: the chosen index, 0 when it is outside the list of `count` GPUs. The combo
    /// and `bench_spec` both read it, so they never disagree.
    pub(crate) fn gpu_index(&self, count: usize) -> usize {
        if self.gpu < count { self.gpu } else { 0 }
    }
}

/// The run a click on Start begins for `def`: mode bench, `BENCH_REPEATS` repeats, duration `run_duration_secs(def)`,
/// every other `RunSpec::new` default (automatic threads, no pinning, no abort limits, no load schedule, no soak, no
/// ambient). `stop_on_error` (and `error_stop_fails` with it) comes from the page's Stop on error checkbox. `label` is
/// the page's Label text under the one label rule (`store::normalize_label`: trimmed, None when blank or invalid;
/// Start is disabled while it is invalid, so a spec is never built from an invalid label). Params: `{}`;
/// `{"device": gpu}` when the benchmark forwards "device" and `gpu_count >= 2` (index clamped to the list, 0 when out
/// of range); `{"dir": dir}` when it forwards "dir" and `dir` is not empty.
pub(crate) fn bench_spec(def: &BenchDef, state: &BenchState, gpu_count: usize, label: &str) -> RunSpec {
    let mut spec = RunSpec::new(def.id, Mode::Bench);
    spec.repeats = BENCH_REPEATS;
    spec.stop_on_error = state.stop_on_error;
    spec.error_stop_fails = state.stop_on_error;
    spec.duration = Duration::from_secs(run_duration_secs(def));
    spec.label = store::normalize_label(label).ok().flatten();
    let mut params = serde_json::Map::new();
    match def.forward_param {
        Some("device") if gpu_count >= 2 => {
            let device = state.gpu_index(gpu_count);
            params.insert("device".to_string(), serde_json::Value::from(device));
        }
        Some("dir") if !state.dir.is_empty() => {
            params.insert("dir".to_string(), serde_json::Value::from(state.dir.clone()));
        }
        _ => {}
    }
    spec.params = serde_json::Value::Object(params);
    spec
}

/// Nominal length of a benchmark run in seconds: parts x PART_SECS x BENCH_REPEATS (preparation not counted).
pub(crate) fn nominal_secs(def: &BenchDef) -> u64 {
    def.parts.len() as u64 * PART_SECS * u64::from(BENCH_REPEATS)
}

/// (name, one-sentence hover) of every benchmark in the list, in `BENCHMARKS` order.
pub(crate) fn lineup() -> Vec<(&'static str, &'static str)> {
    BENCHMARKS.iter().map(|d| (d.name, d.description)).collect()
}

/// The "About n min" line of a benchmark.
pub(crate) fn about_minutes(def: &BenchDef) -> String {
    format!("About {} min", nominal_secs(def).div_ceil(60))
}

/// One headline or overall tile of a result.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResultTile {
    pub caption: String,
    pub value: String,
    pub note: Option<String>,
    pub hover: Option<String>,
    /// The Overall tile, drawn smaller than the headline tiles.
    pub overall: bool,
}

/// One row of the parts table: part, result, score.
pub(crate) type PartRow = [String; 3];

/// The texts of a benchmark result, independent of drawing.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResultTexts {
    /// The one plain line that replaces tiles and parts table when the hardware can run no part.
    pub banner: Option<&'static str>,
    /// One tile per headline in group order, then Overall when there is one.
    pub tiles: Vec<ResultTile>,
    /// The parts table; empty while the run has no part results and under the banner.
    pub parts: Vec<PartRow>,
}

fn dash() -> String {
    "\u{2014}".to_string()
}

/// A tile of a scored value or of a missing one: the score text with " *" when it has caveats and the caveats (or the
/// reason it is missing) as the note.
fn score_tile(caption: &str, score: &RunScore, overall: bool) -> ResultTile {
    let (mut value, reason, hover) = monitor::score_parts(score);
    let caveat = matches!(score, RunScore::Scored { .. }) && reason.is_some();
    if caveat {
        value.push_str(" *");
    }
    let note = reason.map(|r| if caveat { format!("* {r}") } else { r });
    ResultTile { caption: caption.to_string(), value, note, hover: Some(hover), overall }
}

/// The texts of a benchmark result. A headline the hardware cannot run reads `NOT_SUPPORTED` with no note and no mark;
/// a headline outside the overall score gets the note `NOT_IN_OVERALL` (after its own note, when it has one); the
/// Overall tile exists only when the overall score is scored (for any other reason there is no tile and no note).
/// When `all_parts_not_supported(parts)` the result is the one `BENCH_NOT_SUPPORTED`
/// line and nothing else.
pub(crate) fn result_texts(headlines: &[Headline], overall: &RunScore, parts: &[PartScore]) -> ResultTexts {
    if all_parts_not_supported(parts) {
        return ResultTexts { banner: Some(BENCH_NOT_SUPPORTED), tiles: Vec::new(), parts: Vec::new() };
    }
    let mut tiles: Vec<ResultTile> = headlines
        .iter()
        .map(|h| {
            let mut tile = match &h.score {
                RunScore::NotScored(n @ NotScored::NotSupported { .. }) => ResultTile {
                    caption: h.name.clone(),
                    value: NOT_SUPPORTED.to_string(),
                    note: None,
                    hover: Some(n.detail()),
                    overall: false,
                },
                other => score_tile(&h.name, other, false),
            };
            if !h.in_overall {
                // A headline outside the overall score says so in its note, after any note it already has.
                tile.note = Some(match tile.note.take() {
                    Some(r) => format!("{r}; {NOT_IN_OVERALL}"),
                    None => NOT_IN_OVERALL.to_string(),
                });
            }
            tile
        })
        .collect();
    if matches!(overall, RunScore::Scored { .. }) {
        tiles.push(score_tile("Overall", overall, true));
    }
    let rows = parts
        .iter()
        .map(|p| {
            if p.not_supported {
                [p.name.clone(), dash(), NOT_SUPPORTED.to_string()]
            } else {
                [p.name.clone(), fmt_rate(p.ops_per_sec, &p.unit), p.score.map_or_else(dash, fmt_score)]
            }
        })
        .collect();
    ResultTexts { banner: None, tiles, parts: rows }
}

/// Whether `texts` carries a " *" mark that no "* <reason>" note explains (the History detail then needs the legend).
pub(crate) fn has_unexplained_mark(texts: &ResultTexts) -> bool {
    texts.tiles.iter().any(|t| t.value.contains(" *") && !t.note.as_deref().is_some_and(|n| n.starts_with("* ")))
        || texts.parts.iter().any(|row| row.iter().any(|c| c.contains(" *")))
}

/// Draws the banner or the tiles of `texts` into the current row (the caller provides the wrapping row; the headline
/// tiles are the big ones, Overall the smaller secondary one).
pub(crate) fn result_tiles(ui: &mut egui::Ui, texts: &ResultTexts) {
    if let Some(line) = texts.banner {
        ui.label(line);
        return;
    }
    for t in &texts.tiles {
        let size = if t.overall { TILE_SIZE } else { HERO_SIZE };
        let resp = monitor::tile(ui, &t.caption, &t.value, None, t.note.as_deref(), size);
        if let Some(h) = &t.hover {
            resp.on_hover_text(h);
        }
    }
}

/// Draws the parts table of `texts` (nothing when there are no parts).
pub(crate) fn parts_grid(ui: &mut egui::Ui, texts: &ResultTexts) {
    if texts.parts.is_empty() {
        return;
    }
    egui::Grid::new("bench-parts").striped(true).show(ui, |ui| {
        for h in ["Part", "Result", "Score"] {
            ui.strong(h);
        }
        ui.end_row();
        for row in &texts.parts {
            for cell in row {
                ui.label(cell);
            }
            ui.end_row();
        }
    });
}

/// A benchmark result as the History detail shows it: the tiles in a wrapping row, then the parts table.
pub(crate) fn result_ui(ui: &mut egui::Ui, headlines: &[Headline], overall: &RunScore, parts: &[PartScore]) {
    let texts = result_texts(headlines, overall, parts);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(22.0, 6.0);
        result_tiles(ui, &texts);
    });
    parts_grid(ui, &texts);
}

/// Hover of the Label field of the Stress and Bench pages.
const LABEL_HOVER: &str = "Compare groups runs by label. Up to 64 characters; '#' followed by digits is not allowed.";

/// The Label row both pages share: one label for the hardware configuration, never persisted. A label the one label
/// rule refuses is explained under the field (and blocks Start).
pub(crate) fn label_row(ui: &mut egui::Ui, label: &mut String) {
    ui.horizontal(|ui| {
        ui.label("Label");
        ui.add(egui::TextEdit::singleline(label)).on_hover_text(LABEL_HOVER);
    });
    label_error_line(ui, label);
}

/// The reason `label` is not allowed as a run label (None when it is allowed or blank).
pub(crate) fn label_error(label: &str) -> Option<String> {
    store::normalize_label(label).err().map(|e| e.to_string())
}

/// Draws the reason `label` is refused, if it is, in the error colour.
pub(crate) fn label_error_line(ui: &mut egui::Ui, label: &str) {
    if let Some(e) = label_error(label) {
        ui.colored_label(theme::error(ui), e);
    }
}

/// The setup form of the Bench page: the benchmark list, its description and length, the GPU or drive choice where the
/// benchmark has one, the Label, "Stop on error" and "Save run to history". Nothing else.
pub(crate) fn setup_form(
    ui: &mut egui::Ui,
    state: &mut BenchState,
    gpu_names: &[String],
    volumes: &mut Option<Vec<platform::VolumeEntry>>,
    label: &mut String,
    store_enabled: &mut bool,
) {
    let items: Vec<(&str, Option<&str>)> = lineup().into_iter().map(|(name, hover)| (name, Some(hover))).collect();
    let clicked = theme::choice_tiles(ui, "bench-pick", &items, Some(state.selected));
    if let Some(i) = clicked.filter(|&i| i != state.selected) {
        state.selected = i;
        // Entering the storage benchmark re-lists the drives (free space and removable drives change).
        *volumes = None;
    }
    let def = state.def();
    monitor::card(ui, |ui| {
        ui.add(egui::Label::new(egui::RichText::new(def.description).weak()).wrap());
        ui.label(about_minutes(def));
    });
    if def.forward_param == Some("device") && gpu_names.len() >= 2 {
        let labels = crate::app::gpu_labels(gpu_names);
        let gpu = state.gpu_index(labels.len());
        ui.horizontal(|ui| {
            ui.label("GPU");
            egui::ComboBox::from_id_salt("bench-gpu").selected_text(labels[gpu].as_str()).show_ui(ui, |ui| {
                for (i, name) in labels.iter().enumerate() {
                    ui.selectable_value(&mut state.gpu, i, name);
                }
            });
        });
    }
    if def.forward_param == Some("dir") {
        drive_choice(ui, &mut state.dir, volumes);
    }
    ui.separator();
    label_row(ui, label);
    ui.checkbox(&mut state.stop_on_error, "Stop on error").on_hover_text(
        "End the benchmark at the first error: a failed result check, a workload error or a counted hardware error. A \
         run stopped this way is saved as Failed. Off: the benchmark runs to the end and counts the errors.",
    );
    ui.checkbox(store_enabled, "Save run to history");
}

/// "Drive to test" (only with 2+ drives) and the folder the test file goes to (always).
fn drive_choice(ui: &mut egui::Ui, dir: &mut String, volumes: &mut Option<Vec<platform::VolumeEntry>>) {
    let vols = volumes.get_or_insert_with(platform::list_volumes);
    let temp = std::env::temp_dir().to_string_lossy().into_owned();
    if vols.len() >= 2 {
        let windows_drive = drives::drive_letter(&std::env::var("SystemDrive").unwrap_or_else(|_| "C:".into()));
        ui.label("Drive to test").on_hover_text("Writes a temporary test file here and deletes it afterwards");
        for v in vols.iter() {
            let text = drives::volume_text(v, windows_drive);
            if ui.selectable_label(drives::is_selected(v, dir, &temp), text).clicked() {
                *dir = drives::button_value(v, &temp);
            }
        }
    }
    ui.weak(format!("Test file goes to: {}", drives::effective_folder(dir, &temp)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::monitor::test_text::rendered_lines;
    use store::score::{Caveat, Headline};

    fn scored(v: f64, caveats: Vec<Caveat>) -> RunScore {
        RunScore::Scored { score: v, repeat_scores: vec![v], ci95_half: None, caveats }
    }

    fn headline(key: &str, name: &str, score: RunScore) -> Headline {
        Headline { key: key.into(), name: name.into(), in_overall: true, score }
    }

    /// A headline outside the overall score (the VRAM one).
    fn outside(key: &str, name: &str, score: RunScore) -> Headline {
        Headline { in_overall: false, ..headline(key, name, score) }
    }

    fn part(key: &str, name: &str, unit: &str, ops: f64, score: Option<f64>, not_supported: bool) -> PartScore {
        PartScore { key: key.into(), name: name.into(), unit: unit.into(), ops_per_sec: ops, score, not_supported }
    }

    fn unsupported(parts: &[&str]) -> RunScore {
        RunScore::NotScored(NotScored::NotSupported { parts: parts.iter().map(|p| (*p).to_string()).collect() })
    }

    fn gpu_parts(ray_supported: bool) -> Vec<PartScore> {
        vec![
            part("compute", "Compute", "FLOP", 2.0e12, Some(10_100.0), false),
            part("raster", "Raster", "pixel", 3.0e9, Some(9_900.0), false),
            if ray_supported {
                part("ray", "Ray tracing", "ray", 1.0e9, Some(10_000.0), false)
            } else {
                part("ray", "Ray tracing", "ray", 0.0, None, true)
            },
            part("vram", "VRAM bandwidth", "MiB", 3.0e5, Some(10_200.0), false),
        ]
    }

    #[test]
    fn nominal_length_is_parts_times_part_secs_times_repeats() {
        let want = [("bench.cpu", 240), ("bench.memory", 240), ("bench.gpu", 240), ("bench.storage", 240)];
        for (id, secs) in want {
            let def = analysis::bench::bench_def(id).unwrap();
            assert_eq!(nominal_secs(def), secs, "{id}");
            assert_eq!(nominal_secs(def), def.parts.len() as u64 * PART_SECS * u64::from(BENCH_REPEATS));
        }
        assert_eq!(about_minutes(analysis::bench::bench_def("bench.gpu").unwrap()), "About 4 min");
        assert_eq!(about_minutes(analysis::bench::bench_def("bench.cpu").unwrap()), "About 4 min");
    }

    #[test]
    fn a_mark_needs_the_legend_only_when_no_note_explains_it() {
        let tile = |value: &str, note: Option<&str>| ResultTile {
            caption: "CPU".into(),
            value: value.into(),
            note: note.map(str::to_string),
            hover: None,
            overall: false,
        };
        let texts = |tiles: Vec<ResultTile>, parts: Vec<PartRow>| ResultTexts { banner: None, tiles, parts };
        assert!(!has_unexplained_mark(&texts(vec![tile("1,000", None)], Vec::new())));
        assert!(!has_unexplained_mark(&texts(vec![tile("1,000 *", Some("* errors"))], Vec::new())));
        assert!(has_unexplained_mark(&texts(vec![tile("1,000 *", None)], Vec::new())));
        assert!(has_unexplained_mark(&texts(vec![tile("1,000 *", Some("errors"))], Vec::new())));
        assert!(has_unexplained_mark(&texts(Vec::new(), vec![["a".into(), "b".into(), "9 *".into()]])));
        // The texts a caveated score produces always carry their own note.
        let heads = [headline("cpu", "CPU", scored(10_000.0, vec![Caveat::Errors]))];
        assert!(!has_unexplained_mark(&result_texts(&heads, &scored(10_000.0, vec![Caveat::Errors]), &[])));
    }

    #[test]
    fn lineup_is_the_four_benchmarks_in_order() {
        let lineup = lineup();
        assert_eq!(BENCHMARKS.len(), 4);
        assert_eq!(lineup.iter().map(|(n, _)| *n).collect::<Vec<_>>(), ["CPU", "Memory", "GPU", "Storage"]);
    }

    #[test]
    fn all_parts_ran_gives_a_tile_per_headline_and_overall() {
        let def = analysis::bench::bench_def("bench.gpu").unwrap();
        let heads: Vec<Headline> = def
            .groups
            .iter()
            .zip([10_100.0, 9_900.0, 10_000.0, 10_200.0])
            .map(|(g, v)| Headline { in_overall: g.in_overall, ..headline(g.key, g.name, scored(v, Vec::new())) })
            .collect();
        let t = result_texts(&heads, &scored(10_000.0, Vec::new()), &gpu_parts(true));
        assert_eq!(t.banner, None);
        let captions: Vec<&str> = t.tiles.iter().map(|x| x.caption.as_str()).collect();
        assert_eq!(captions, ["Compute", "Raster", "Ray tracing", "VRAM", "Overall"]);
        assert!(t.tiles[..3].iter().all(|x| !x.overall && x.note.is_none() && !x.value.contains('*')));
        // The VRAM tile says it is outside the overall score; caption and value are the plain ones.
        assert_eq!((t.tiles[3].value.as_str(), t.tiles[3].note.as_deref()), ("10,200", Some(NOT_IN_OVERALL)));
        assert!(t.tiles[4].overall && t.tiles[4].note.is_none());
        assert_eq!(t.parts.len(), 4);
        assert_eq!(t.parts[0][0], "Compute");
        assert_eq!(t.parts[0][2], fmt_score(10_100.0));
    }

    #[test]
    fn a_headline_outside_the_overall_score_notes_it_on_every_kind_of_tile() {
        // Scored: the note is the plain one.
        let heads = [outside("vram", "VRAM", scored(10_200.0, Vec::new()))];
        let t = result_texts(&heads, &scored(10_000.0, Vec::new()), &gpu_parts(true));
        assert_eq!((t.tiles[0].value.as_str(), t.tiles[0].note.as_deref()), ("10,200", Some("not in the overall score")));
        // With a caveat: appended to the caveat note, the mark stays explained.
        let heads = [outside("vram", "VRAM", scored(10_200.0, vec![Caveat::Errors]))];
        let t = result_texts(&heads, &scored(10_000.0, Vec::new()), &gpu_parts(true));
        assert_eq!(t.tiles[0].value, "10,200 *");
        assert_eq!(t.tiles[0].note.as_deref(), Some("* errors; not in the overall score"));
        assert!(!has_unexplained_mark(&t));
        // Not supported: the note is no longer empty, the value and the hover are unchanged.
        let heads = [outside("vram", "VRAM", unsupported(&["VRAM bandwidth"]))];
        let t = result_texts(&heads, &scored(10_000.0, Vec::new()), &gpu_parts(true));
        assert_eq!(t.tiles[0].value, NOT_SUPPORTED);
        assert_eq!(t.tiles[0].note.as_deref(), Some(NOT_IN_OVERALL));
        assert!(t.tiles[0].hover.as_deref().is_some_and(|h| h.contains("VRAM bandwidth")));
        // An older run: no data, a missing value with its reason first.
        let heads = [outside("vram", "VRAM", RunScore::NotScored(NotScored::NoData))];
        let t = result_texts(&heads, &scored(10_000.0, Vec::new()), &gpu_parts(true));
        assert_eq!(t.tiles[0].value, "\u{2014}");
        assert_eq!(t.tiles[0].note.as_deref(), Some("no data; not in the overall score"));
        // A headline in the overall score never gets the note.
        let heads = [headline("compute", "Compute", unsupported(&["Compute"]))];
        assert_eq!(result_texts(&heads, &RunScore::NotScored(NotScored::Incomplete), &gpu_parts(true)).tiles[0].note, None);
    }

    #[test]
    fn a_caveat_marks_the_value_and_notes_the_reason() {
        let heads = [headline("compute", "Compute", scored(10_100.0, vec![Caveat::Errors]))];
        let t = result_texts(&heads, &scored(10_100.0, vec![Caveat::Errors]), &[]);
        assert_eq!(t.tiles[0].value, "10,100 *");
        assert_eq!(t.tiles[0].note.as_deref(), Some("* errors"));
    }

    #[test]
    fn one_unsupported_part_reads_not_supported_and_has_no_overall() {
        let heads = vec![
            headline("compute", "Compute", scored(10_100.0, Vec::new())),
            headline("raster", "Raster", scored(9_900.0, Vec::new())),
            headline("ray", "Ray tracing", unsupported(&["Ray tracing"])),
        ];
        let overall = unsupported(&["Ray tracing"]);
        let t = result_texts(&heads, &overall, &gpu_parts(false));
        assert_eq!(t.banner, None);
        assert_eq!(t.tiles.len(), 3, "no Overall tile");
        assert_eq!((t.tiles[2].caption.as_str(), t.tiles[2].value.as_str()), ("Ray tracing", NOT_SUPPORTED));
        assert_eq!(t.tiles[2].note, None);
        for x in &t.tiles[..2] {
            assert!(!x.value.contains('*') && x.note.is_none(), "{x:?}");
        }
        assert_eq!(t.parts[2], ["Ray tracing".to_string(), dash(), NOT_SUPPORTED.to_string()]);
    }

    #[test]
    fn the_overall_tile_is_drawn_only_when_the_overall_is_scored() {
        let heads = vec![
            headline("compute", "Compute", scored(10_100.0, Vec::new())),
            headline("raster", "Raster", scored(9_900.0, Vec::new())),
        ];
        let overall = |s: &RunScore| result_texts(&heads, s, &gpu_parts(true)).tiles.iter().any(|t| t.overall);
        assert!(overall(&scored(10_000.0, Vec::new())));
        for not_scored in [
            NotScored::Incomplete,
            NotScored::NoData,
            NotScored::NotABenchmark,
            NotScored::NoReference { workload_id: "bench.gpu".into(), version: "1".into(), variant: None },
            NotScored::NotSupported { parts: vec!["Ray tracing".into()] },
        ] {
            let s = RunScore::NotScored(not_scored.clone());
            let t = result_texts(&heads, &s, &gpu_parts(true));
            assert_eq!(t.tiles.len(), 2, "{not_scored:?}: no tile");
            assert!(t.tiles.iter().all(|x| x.note.is_none()), "{not_scored:?}: no note about the overall");
            let lines = rendered_lines(900.0, |ui| result_ui(ui, &heads, &s, &gpu_parts(true)));
            assert!(!lines.iter().any(|l| l.starts_with("Overall")), "{not_scored:?}: {lines:?}");
        }
    }

    #[test]
    fn no_part_supported_is_the_one_line_and_nothing_else() {
        let heads: Vec<Headline> = ["Compute", "Raster", "Ray tracing"]
            .iter()
            .map(|n| headline(&n.to_lowercase(), n, unsupported(&[n])))
            .collect();
        let parts: Vec<PartScore> = gpu_parts(false)
            .into_iter()
            .map(|p| part(&p.key, &p.name, &p.unit, 0.0, None, true))
            .collect();
        let t = result_texts(&heads, &unsupported(&["Compute"]), &parts);
        assert_eq!(t.banner, Some(BENCH_NOT_SUPPORTED));
        assert!(t.tiles.is_empty() && t.parts.is_empty());
        let lines = rendered_lines(900.0, |ui| result_ui(ui, &heads, &unsupported(&["Compute"]), &parts));
        assert_eq!(lines, vec![BENCH_NOT_SUPPORTED.to_string()]);
    }

    #[test]
    fn every_headline_unsupported_but_a_part_ran_shows_tiles_and_the_parts() {
        let names = ["Sequential", "Random"];
        let heads: Vec<Headline> =
            names.iter().map(|n| headline(&n.to_lowercase(), n, unsupported(&["Sequential write"]))).collect();
        let parts = vec![
            part("seq_read", "Sequential read", "MiB", 3.0e9, Some(10_000.0), false),
            part("seq_write", "Sequential write", "MiB", 0.0, None, true),
        ];
        let t = result_texts(&heads, &unsupported(&["Sequential write"]), &parts);
        assert_eq!(t.banner, None);
        assert_eq!(t.tiles.len(), 2);
        assert!(t.tiles.iter().all(|x| x.value == NOT_SUPPORTED && x.note.is_none()));
        assert_eq!(t.parts.len(), 2);
        let lines = rendered_lines(900.0, |ui| result_ui(ui, &heads, &unsupported(&["Sequential write"]), &parts));
        assert!(lines.iter().any(|l| l.starts_with("Sequential\n") && l.contains(NOT_SUPPORTED)), "{lines:?}");
        assert!(lines.iter().any(|l| l == "Sequential read"), "{lines:?}");
        assert!(!lines.iter().any(|l| l == BENCH_NOT_SUPPORTED), "{lines:?}");
    }

    #[test]
    fn spec_is_the_fixed_benchmark_setup() {
        let defaults = |id: &str| RunSpec::new(id, Mode::Bench);
        for def in BENCHMARKS {
            let s = bench_spec(def, &BenchState::default(), 1, "");
            let d = defaults(def.id);
            assert_eq!((s.mode, s.repeats), (Mode::Bench, BENCH_REPEATS), "{}", def.id);
            assert_eq!(s.duration, Duration::from_secs(run_duration_secs(def)));
            assert_eq!(s.params, serde_json::json!({}));
            assert_eq!((s.threads, s.pinning, s.max_iterations), (d.threads, d.pinning, d.max_iterations));
            assert_eq!((s.verify_every, s.seed), (d.verify_every, d.seed));
            // The page default is Stop on error on; a plain bench spec (CLI, suites) stops on nothing.
            assert_eq!((s.stop_on_error, s.error_stop_fails), (true, true), "{}", def.id);
            assert_eq!((d.stop_on_error, d.error_stop_fails), (false, false), "{}", def.id);
            let fixed = |s: &RunSpec| (s.abort.clone(), s.load_schedule.clone(), s.soak, s.ambient_c);
            assert_eq!(fixed(&s), fixed(&d));
            assert_eq!((s.cores, s.cycle_dwell, s.telemetry_interval), (d.cores, d.cycle_dwell, d.telemetry_interval));
            assert_eq!(s.label, None);
        }
    }

    #[test]
    fn spec_follows_the_stop_on_error_checkbox_for_every_benchmark() {
        assert!(BenchState::default().stop_on_error);
        for def in BENCHMARKS {
            for on in [true, false] {
                let state = BenchState { stop_on_error: on, ..BenchState::default() };
                for gpus in [1, 2] {
                    let s = bench_spec(def, &state, gpus, "");
                    assert_eq!((s.stop_on_error, s.error_stop_fails), (on, on), "{} gpus {gpus}", def.id);
                }
            }
        }
    }

    #[test]
    fn spec_label_is_trimmed_and_blank_is_none() {
        let def = &BENCHMARKS[0];
        let label = |t: &str| bench_spec(def, &BenchState::default(), 1, t).label;
        assert_eq!((label(""), label("  ")), (None, None));
        assert_eq!(label(" cl30 "), Some("cl30".to_string()));
    }

    #[test]
    fn a_label_the_rule_refuses_gives_no_label_and_an_error_text() {
        let def = &BENCHMARKS[0];
        for bad in ["#12", " #7 ", "a\nb", &"x".repeat(65)] {
            assert_eq!(bench_spec(def, &BenchState::default(), 1, bad).label, None, "{bad:?}");
            assert!(label_error(bad).is_some(), "{bad:?}");
        }
        assert!(label_error("#12").unwrap().contains("not allowed"));
        for ok in ["", "  ", "cl30", "#", "12", "#12a"] {
            assert_eq!(label_error(ok), None, "{ok:?}");
        }
    }

    #[test]
    fn spec_params_forward_only_the_benchmarks_own_param() {
        let gpu = analysis::bench::bench_def("bench.gpu").unwrap();
        let storage = analysis::bench::bench_def("bench.storage").unwrap();
        let cpu = analysis::bench::bench_def("bench.cpu").unwrap();
        let state = BenchState { selected: 2, gpu: 1, dir: "D:\\".to_string(), ..BenchState::default() };
        let params = |def: &BenchDef, s: &BenchState, gpus: usize| bench_spec(def, s, gpus, "").params;
        assert_eq!(params(gpu, &state, 1), serde_json::json!({}));
        assert_eq!(params(gpu, &state, 2), serde_json::json!({"device": 1}));
        assert_eq!(params(gpu, &BenchState { gpu: 7, ..state.clone() }, 2), serde_json::json!({"device": 0}));
        assert_eq!(params(storage, &state, 2), serde_json::json!({"dir": "D:\\"}));
        assert_eq!(params(storage, &BenchState::default(), 2), serde_json::json!({}));
        assert_eq!(params(cpu, &state, 2), serde_json::json!({}));
        for def in BENCHMARKS {
            let p = params(def, &state, 3);
            let keys: Vec<&str> = p.as_object().unwrap().keys().map(String::as_str).collect();
            match def.forward_param {
                Some(k) => assert_eq!(keys, [k], "{}", def.id),
                None => assert!(keys.is_empty(), "{}", def.id),
            }
        }
    }

    /// A complete summary of `def`: three repeats, every part at the reference rate.
    fn complete_summary(def: &BenchDef) -> engine::RunSummary {
        let repeats = (0..BENCH_REPEATS)
            .map(|i| {
                let parts: Vec<engine::PartSummary> = def
                    .parts
                    .iter()
                    .map(|p| {
                        let (id, version, variant) = p.reference;
                        let row = analysis::score::reference_variant(id, version, variant).expect("a reference row");
                        engine::PartSummary { part: p.key.into(), ops: 1, busy_ns: 1, ops_per_sec: row.ops_per_sec }
                    })
                    .collect();
                engine::RepeatSummary {
                    repeat: i,
                    wall_ns: 1,
                    busy_ns: 1,
                    ops: 1,
                    bytes: 0,
                    ops_per_sec: parts.iter().map(|p| p.ops_per_sec).sum(),
                    iterations: 1,
                    errors: 0,
                    parts,
                    skipped_parts: Vec::new(),
                }
            })
            .collect();
        engine::RunSummary {
            status: engine::RunStatus::Completed,
            wall_ns: 1,
            iterations: 3,
            errors: 0,
            repeats,
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }
    }

    #[test]
    fn the_pages_own_spec_is_a_run_under_reference_conditions() {
        for def in BENCHMARKS {
            let spec = bench_spec(def, &BenchState::default(), 1, "");
            assert!(spec.stop_on_error, "{}: stop on error is the page default, not a custom setting", def.id);
            let heads = store::score::headlines(
                def.id,
                def.version,
                Some(&spec),
                Some(&serde_json::json!({})),
                Some(&complete_summary(def)),
            );
            assert_eq!(heads.len(), def.groups.len(), "{}", def.id);
            for h in &heads {
                assert!(matches!(h.score, RunScore::Scored { .. }), "{}: {h:?}", def.id);
                assert!(h.score.caveats().is_empty(), "{}: {} has caveats {:?}", def.id, h.name, h.score.caveats());
            }
        }
    }

    /// The benchmark descriptors the registry (and so the Stress and Bench pages) carry, by id.
    fn registry_descriptors() -> Vec<workload_api::Descriptor> {
        crate::controller::default_registry().unwrap().list()
    }

    #[test]
    fn the_gpu_combo_and_the_spec_read_an_out_of_range_gpu_as_the_first() {
        let gpu = analysis::bench::bench_def("bench.gpu").unwrap();
        let names = vec!["GPU A".to_string(), "GPU B".to_string()];
        let mut state = BenchState { selected: 2, gpu: 7, ..BenchState::default() };
        assert_eq!(state.gpu_index(2), 0);
        assert_eq!(BenchState { gpu: 1, ..state.clone() }.gpu_index(2), 1);
        assert_eq!(bench_spec(gpu, &state, 2, "").params, serde_json::json!({"device": 0}));
        let (mut volumes, mut label, mut store) = (None, String::new(), true);
        let lines = rendered_lines(900.0, |ui| {
            setup_form(ui, &mut state, &names, &mut volumes, &mut label, &mut store);
        });
        assert!(lines.iter().any(|l| l == "GPU A"), "the combo shows the first GPU: {lines:?}");
        assert!(!lines.iter().any(|l| l == "GPU B"), "{lines:?}");
        // The page did not rewrite the stale index: the spec keeps reading it as 0.
        assert_eq!(bench_spec(gpu, &state, 2, "").params, serde_json::json!({"device": 0}));
    }

    #[test]
    fn the_lineup_hovers_are_the_registry_descriptions_and_the_page_shows_the_selected_one() {
        let descriptors = registry_descriptors();
        let lineup = lineup();
        assert_eq!(lineup.len(), 4);
        for ((name, hover), def) in lineup.iter().zip(BENCHMARKS) {
            let d = descriptors.iter().find(|d| d.id == def.id).unwrap_or_else(|| panic!("{} not registered", def.id));
            assert_eq!(*hover, d.description, "{name}: the hover is the registry description");
        }
        // The description card of the rendered page is the registry description of the selected benchmark.
        for (i, def) in BENCHMARKS.iter().enumerate() {
            let d = descriptors.iter().find(|d| d.id == def.id).unwrap();
            let mut state = BenchState { selected: i, ..BenchState::default() };
            let (mut volumes, mut label, mut store) = (Some(Vec::new()), String::new(), true);
            let lines = rendered_lines(900.0, |ui| {
                setup_form(ui, &mut state, &[], &mut volumes, &mut label, &mut store);
            });
            assert!(lines.contains(&d.description), "{}: {lines:?}", def.id);
            for (name, _) in &lineup {
                assert!(lines.iter().any(|l| l == name), "{name} in {lines:?}");
            }
        }
    }

    fn two_volumes() -> Vec<platform::VolumeEntry> {
        let vol = |root: &str| platform::VolumeEntry {
            root: root.into(),
            label: String::new(),
            fs_name: "NTFS".into(),
            free_bytes: 812_400_000_000,
            total_bytes: 2_000_000_000_000,
            removable: false,
            disks: Vec::new(),
        };
        vec![vol("C:\\"), vol("D:\\")]
    }

    #[test]
    fn the_drive_choice_lists_the_drives_only_with_two_or_more_and_always_names_the_test_folder() {
        let storage = BenchState { selected: 3, ..BenchState::default() };
        let windows_drive = drives::drive_letter(&std::env::var("SystemDrive").unwrap_or_else(|_| "C:".into()));
        let render = |vols: Vec<platform::VolumeEntry>| {
            let mut state = storage.clone();
            let mut volumes = Some(vols);
            let (mut label, mut store) = (String::new(), true);
            rendered_lines(1000.0, |ui| setup_form(ui, &mut state, &[], &mut volumes, &mut label, &mut store))
        };
        let temp = std::env::temp_dir().to_string_lossy().into_owned();
        let folder = format!("Test file goes to: {}", drives::effective_folder("", &temp));
        let two = two_volumes();
        let lines = render(two_volumes());
        assert!(lines.iter().any(|l| l == "Drive to test"), "{lines:?}");
        for v in &two {
            let text = drives::volume_text(v, windows_drive);
            assert!(lines.contains(&text), "{text} in {lines:?}");
        }
        assert!(lines.contains(&folder), "{lines:?}");
        let mut one = two_volumes();
        one.truncate(1);
        let lines = render(one);
        assert!(!lines.iter().any(|l| l == "Drive to test"), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("unknown drive")), "{lines:?}");
        assert!(lines.contains(&folder), "{lines:?}");
        let lines = render(Vec::new());
        assert!(lines.contains(&folder), "{lines:?}");
    }

    #[test]
    fn a_device_or_dir_the_page_forwards_is_not_a_custom_setting() {
        let gpu = analysis::bench::bench_def("bench.gpu").unwrap();
        let storage = analysis::bench::bench_def("bench.storage").unwrap();
        let state = BenchState { selected: 2, gpu: 1, dir: "D:\\".to_string(), ..BenchState::default() };
        for (def, gpus, resolved) in [
            (gpu, 2, serde_json::json!({"device": 1})),
            (storage, 1, serde_json::json!({"dir": "D:\\"})),
        ] {
            let spec = bench_spec(def, &state, gpus, "");
            assert_eq!(spec.params, resolved, "{}", def.id);
            let heads = store::score::headlines(
                def.id,
                def.version,
                Some(&spec),
                Some(&resolved),
                Some(&complete_summary(def)),
            );
            assert_eq!(heads.len(), def.groups.len(), "{}", def.id);
            for h in &heads {
                assert!(matches!(h.score, RunScore::Scored { .. }), "{}: {h:?}", def.id);
                assert!(h.score.caveats().is_empty(), "{}: {} has caveats {:?}", def.id, h.name, h.score.caveats());
            }
        }
    }
}
