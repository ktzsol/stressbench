//! Semantic colours for the dark visuals the app always runs with, and the shared tile-button row.
use eframe::egui;

/// Error text colour.
pub fn error(ui: &egui::Ui) -> egui::Color32 {
    ui.visuals().error_fg_color
}

/// Warning text colour.
pub fn warn(ui: &egui::Ui) -> egui::Color32 {
    ui.visuals().warn_fg_color
}

/// Pass colour: a finished run with zero errors whose hardware-error check ran.
pub fn pass(_ui: &egui::Ui) -> egui::Color32 {
    pass_colour()
}

/// The pass colour on the dark background.
pub fn pass_colour() -> egui::Color32 {
    egui::Color32::from_rgb(110, 200, 120)
}

/// De-emphasised colour.
pub fn muted(ui: &egui::Ui) -> egui::Color32 {
    ui.visuals().weak_text_color()
}

/// The primary action button (accent fill, strong text, min 110x30).
pub fn primary_button(ui: &egui::Ui, text: &str) -> egui::Button<'static> {
    let v = ui.visuals();
    egui::Button::new(egui::RichText::new(text).strong().color(v.selection.stroke.color))
        .fill(v.selection.bg_fill)
        .min_size(egui::vec2(110.0, 30.0))
}

/// Fill colour of a per-core grid cell for a verdict.
pub fn core_verdict(ui: &egui::Ui, v: store::CoreVerdict) -> egui::Color32 {
    match v {
        store::CoreVerdict::Errors => error(ui),
        store::CoreVerdict::Suspect => warn(ui),
        store::CoreVerdict::Stretched => egui::Color32::from_rgb(205, 185, 60),
        store::CoreVerdict::Clean => egui::Color32::from_rgb(70, 160, 90),
        store::CoreVerdict::NotTested => ui.visuals().widgets.noninteractive.bg_fill,
    }
}

/// Number of distinct series colours.
pub const SERIES_LEN: usize = 6;

const SERIES: [egui::Color32; SERIES_LEN] = [
    egui::Color32::from_rgb(90, 160, 240),
    egui::Color32::from_rgb(240, 150, 70),
    egui::Color32::from_rgb(110, 200, 120),
    egui::Color32::from_rgb(220, 100, 130),
    egui::Color32::from_rgb(170, 130, 220),
    egui::Color32::from_rgb(200, 190, 90),
];

/// Categorical series colour `i` (wraps).
pub fn series(i: usize) -> egui::Color32 {
    SERIES[i % SERIES_LEN]
}

/// Colour of a limit line that has no paired sensor (aggregated groups, unpaired limits); distinct from every
/// `series` colour.
pub fn limit() -> egui::Color32 {
    egui::Color32::from_rgb(170, 170, 170)
}

/// Tiles per row of [`choice_tiles`].
const TILES_PER_ROW: usize = 4;
/// Height of a choice tile.
const TILE_HEIGHT: f32 = 40.0;

/// A row of equal-width selectable tiles drawn in the card style (the `Frame::group` look): 4 tiles per row, the
/// selected one in the accent colours. `items` is (text, optional hover text). Returns the index clicked this frame,
/// also when that tile is already selected. A disabled `ui` draws the tiles faded (its painter already fades) and
/// never reports a click.
pub(crate) fn choice_tiles(
    ui: &mut egui::Ui,
    id_salt: &str,
    items: &[(&str, Option<&str>)],
    selected: Option<usize>,
) -> Option<usize> {
    let mut clicked = None;
    ui.push_id(id_salt, |ui| {
        ui.vertical(|ui| {
            let gap = ui.spacing().item_spacing.x;
            let width = ((ui.available_width() - (TILES_PER_ROW - 1) as f32 * gap) / TILES_PER_ROW as f32).max(56.0);
            for (row, chunk) in items.chunks(TILES_PER_ROW).enumerate() {
                ui.horizontal(|ui| {
                    for (k, (text, hover)) in chunk.iter().enumerate() {
                        let i = row * TILES_PER_ROW + k;
                        if tile(ui, egui::vec2(width, TILE_HEIGHT), text, *hover, selected == Some(i)) {
                            clicked = Some(i);
                        }
                    }
                });
            }
        });
    });
    clicked
}

/// One tile of [`choice_tiles`]; true when it was clicked.
fn tile(ui: &mut egui::Ui, size: egui::Vec2, text: &str, hover: Option<&str>, is_selected: bool) -> bool {
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), is_selected, text));
    if ui.is_rect_visible(rect) {
        let v = ui.visuals();
        let radius = v.widgets.noninteractive.corner_radius;
        let (fill, stroke, colour) = if is_selected {
            (v.selection.bg_fill, v.selection.stroke, v.selection.stroke.color)
        } else if resp.hovered() {
            (v.widgets.hovered.weak_bg_fill, v.widgets.hovered.bg_stroke, v.widgets.inactive.text_color())
        } else {
            (v.faint_bg_color, v.widgets.noninteractive.bg_stroke, v.widgets.inactive.text_color())
        };
        let font = egui::TextStyle::Button.resolve(ui.style());
        let painter = ui.painter();
        painter.rect_filled(rect, radius, fill);
        painter.rect_stroke(rect, radius, stroke, egui::StrokeKind::Inside);
        let galley = painter.layout(text.to_string(), font, colour, rect.width() - 8.0);
        painter.galley(rect.center() - galley.size() / 2.0, galley, colour);
    }
    let clicked = resp.clicked();
    if let Some(h) = hover {
        resp.on_hover_text(h);
    }
    clicked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limit_differs_from_series() {
        for i in 0..SERIES_LEN {
            assert_ne!(limit(), series(i));
        }
    }

    #[test]
    fn series_wraps() {
        for i in 0..SERIES_LEN {
            assert_eq!(series(i + SERIES_LEN), series(i));
        }
    }

    /// WCAG relative luminance of an sRGB colour.
    fn luminance(c: egui::Color32) -> f64 {
        let lin = |v: u8| {
            let v = f64::from(v) / 255.0;
            if v <= 0.03928 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        };
        0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b())
    }

    fn contrast(a: egui::Color32, b: egui::Color32) -> f64 {
        let (la, lb) = (luminance(a), luminance(b));
        (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
    }

    #[test]
    fn pass_is_readable_on_the_dark_panel() {
        assert!(contrast(pass_colour(), egui::Visuals::dark().panel_fill) >= 4.5);
    }

    #[test]
    fn pass_differs_from_error_and_warn() {
        let v = egui::Visuals::dark();
        assert_ne!(pass_colour(), v.error_fg_color);
        assert_ne!(pass_colour(), v.warn_fg_color);
    }

    const ITEMS: [(&str, Option<&str>); 6] =
        [("CPU", None), ("Memory", Some("RAM")), ("GPU", None), ("Storage", None), ("System", None), ("Suites", None)];

    /// One frame of `choice_tiles` (tile 1 selected) with the given pointer events: the click it reported and the
    /// centre of every painted tile label.
    fn frame(
        ctx: &egui::Context,
        events: Vec<egui::Event>,
        enabled: bool,
    ) -> (Option<usize>, Vec<(String, egui::Pos2)>) {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0))),
            events,
            ..Default::default()
        };
        let mut clicked = None;
        let out = ctx.run_ui(input, |ui| {
            if !enabled {
                ui.disable();
            }
            clicked = choice_tiles(ui, "tiles", &ITEMS, Some(1));
        });
        let mut labels = Vec::new();
        for c in &out.shapes {
            if let egui::Shape::Text(t) = &c.shape {
                labels.push((t.galley.text().to_string(), t.pos + t.galley.rect.center().to_vec2()));
            }
        }
        out.drop_without_applying_deltas();
        (clicked, labels)
    }

    fn button(pos: egui::Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() }
    }

    /// Hover, press and release over the label `target`; the click reported by every frame.
    fn click_on(target: &str, enabled: bool) -> Vec<Option<usize>> {
        let ctx = egui::Context::default();
        let (_, labels) = frame(&ctx, Vec::new(), enabled);
        let (_, labels2) = frame(&ctx, Vec::new(), enabled);
        assert_eq!(labels, labels2);
        let pos = labels.iter().find(|(t, _)| t == target).map(|(_, p)| *p).expect("label painted");
        vec![
            frame(&ctx, vec![egui::Event::PointerMoved(pos)], enabled).0,
            frame(&ctx, vec![button(pos, true)], enabled).0,
            frame(&ctx, vec![button(pos, false)], enabled).0,
        ]
    }

    #[test]
    fn tiles_are_painted_in_order_four_to_a_row() {
        let ctx = egui::Context::default();
        let (_, labels) = frame(&ctx, Vec::new(), true);
        let names: Vec<&str> = labels.iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(names, ["CPU", "Memory", "GPU", "Storage", "System", "Suites"]);
        let y = |i: usize| labels[i].1.y;
        assert!(labels[0].1.x < labels[1].1.x && labels[1].1.x < labels[3].1.x);
        assert!((y(0) - y(3)).abs() < 0.5, "first four share a row");
        assert!(y(4) > y(3) + 20.0, "the fifth starts a second row");
        assert!((labels[0].1.x - labels[4].1.x).abs() < 0.5, "rows align");
    }

    #[test]
    fn a_click_returns_the_tile_index_also_when_selected() {
        assert_eq!(click_on("GPU", true), [None, None, Some(2)]);
        assert_eq!(click_on("Memory", true), [None, None, Some(1)], "tile 1 is the selected one");
        assert_eq!(click_on("Suites", true), [None, None, Some(5)]);
    }

    #[test]
    fn a_disabled_ui_never_reports_a_click() {
        assert_eq!(click_on("GPU", false), [None, None, None]);
    }
}
