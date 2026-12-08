//! Theme preference and semantic colours that follow the active egui visuals.
use eframe::egui;

/// User-selectable theme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemeChoice {
    /// Follow the OS.
    #[default]
    System,
    /// Always dark.
    Dark,
    /// Always light.
    Light,
}

impl ThemeChoice {
    /// The egui equivalent.
    pub fn to_egui(self) -> egui::ThemePreference {
        match self {
            Self::System => egui::ThemePreference::System,
            Self::Dark => egui::ThemePreference::Dark,
            Self::Light => egui::ThemePreference::Light,
        }
    }

    /// From the egui preference.
    pub fn from_egui(p: egui::ThemePreference) -> Self {
        match p {
            egui::ThemePreference::System => Self::System,
            egui::ThemePreference::Dark => Self::Dark,
            egui::ThemePreference::Light => Self::Light,
        }
    }
}

/// Applies the preference to the context.
pub fn apply(ctx: &egui::Context, choice: ThemeChoice) {
    ctx.set_theme(choice.to_egui());
}

/// Reads the current preference back from the context.
pub fn current(ctx: &egui::Context) -> ThemeChoice {
    ThemeChoice::from_egui(ctx.options(|o| o.theme_preference))
}

/// Error text colour.
pub fn error(ui: &egui::Ui) -> egui::Color32 {
    ui.visuals().error_fg_color
}

/// Warning text colour.
pub fn warn(ui: &egui::Ui) -> egui::Color32 {
    ui.visuals().warn_fg_color
}

/// Pass colour: a finished run with zero errors whose hardware-error check ran. Readable on both themes.
pub fn pass(ui: &egui::Ui) -> egui::Color32 {
    pass_colour(ui.visuals().dark_mode)
}

/// The pass colour for a dark or light background.
pub fn pass_colour(dark_mode: bool) -> egui::Color32 {
    if dark_mode { egui::Color32::from_rgb(110, 200, 120) } else { egui::Color32::from_rgb(25, 120, 50) }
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
    let dark = ui.visuals().dark_mode;
    match v {
        store::CoreVerdict::Errors => error(ui),
        store::CoreVerdict::Suspect => warn(ui),
        store::CoreVerdict::Stretched if dark => egui::Color32::from_rgb(205, 185, 60),
        store::CoreVerdict::Stretched => egui::Color32::from_rgb(150, 120, 0),
        store::CoreVerdict::Clean if dark => egui::Color32::from_rgb(70, 160, 90),
        store::CoreVerdict::Clean => egui::Color32::from_rgb(40, 140, 70),
        store::CoreVerdict::NotTested => ui.visuals().widgets.noninteractive.bg_fill,
    }
}

/// Number of distinct series colours.
pub const SERIES_LEN: usize = 6;

const DARK_SERIES: [egui::Color32; SERIES_LEN] = [
    egui::Color32::from_rgb(90, 160, 240),
    egui::Color32::from_rgb(240, 150, 70),
    egui::Color32::from_rgb(110, 200, 120),
    egui::Color32::from_rgb(220, 100, 130),
    egui::Color32::from_rgb(170, 130, 220),
    egui::Color32::from_rgb(200, 190, 90),
];

const LIGHT_SERIES: [egui::Color32; SERIES_LEN] = [
    egui::Color32::from_rgb(20, 100, 200),
    egui::Color32::from_rgb(200, 100, 10),
    egui::Color32::from_rgb(30, 140, 50),
    egui::Color32::from_rgb(190, 40, 80),
    egui::Color32::from_rgb(110, 60, 180),
    egui::Color32::from_rgb(140, 125, 0),
];

/// Categorical series colour `i` (wraps), tuned for a dark or light background.
pub fn series(i: usize, dark_mode: bool) -> egui::Color32 {
    let p = if dark_mode { &DARK_SERIES } else { &LIGHT_SERIES };
    p[i % SERIES_LEN]
}

/// Colour of a limit line that has no paired sensor (aggregated groups, unpaired limits); distinct from every
/// `series` colour.
pub fn limit(dark_mode: bool) -> egui::Color32 {
    if dark_mode { egui::Color32::from_rgb(170, 170, 170) } else { egui::Color32::from_rgb(110, 110, 110) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limit_differs_from_series() {
        for d in [true, false] {
            for i in 0..SERIES_LEN {
                assert_ne!(limit(d), series(i, d));
            }
        }
    }

    #[test]
    fn choice_round_trips_egui() {
        for c in [ThemeChoice::System, ThemeChoice::Dark, ThemeChoice::Light] {
            assert_eq!(ThemeChoice::from_egui(c.to_egui()), c);
        }
    }

    #[test]
    fn series_wraps() {
        for d in [true, false] {
            for i in 0..SERIES_LEN {
                assert_eq!(series(i + SERIES_LEN, d), series(i, d));
            }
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
    fn pass_is_readable_on_both_themes() {
        assert!(contrast(pass_colour(true), egui::Visuals::dark().panel_fill) >= 4.5);
        assert!(contrast(pass_colour(false), egui::Visuals::light().panel_fill) >= 4.5);
    }

    #[test]
    fn pass_differs_from_error_and_warn() {
        for (dark, v) in [(true, egui::Visuals::dark()), (false, egui::Visuals::light())] {
            assert_ne!(pass_colour(dark), v.error_fg_color);
            assert_ne!(pass_colour(dark), v.warn_fg_color);
        }
    }

    #[test]
    fn palettes_differ() {
        for i in 0..SERIES_LEN {
            assert_ne!(series(i, true), series(i, false));
        }
    }
}
