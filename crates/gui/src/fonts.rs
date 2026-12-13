//! Windows system fonts for the GUI. egui's bundled fonts are not shipped (licence: see THIRD-PARTY-NOTICES).
use eframe::egui::{self, FontData, FontDefinitions, FontFamily};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

/// (file stem in %WINDIR%\Fonts; a missing file only adds a warning, see `load`)
const PROPORTIONAL: &[&str] = &["segoeui", "seguisym"];
const MONOSPACE: &[&str] = &["consola", "segoeui", "seguisym"];

/// `%WINDIR%\Fonts`, falling back to `C:\Windows\Fonts`.
pub fn fonts_dir() -> PathBuf {
    match std::env::var_os("WINDIR") {
        Some(w) if !w.is_empty() => PathBuf::from(w).join("Fonts"),
        _ => PathBuf::from(r"C:\Windows\Fonts"),
    }
}

fn load() -> (FontDefinitions, Vec<String>) {
    let dir = fonts_dir();
    let mut defs = FontDefinitions::empty();
    let mut warnings = Vec::new();
    let mut stems: Vec<&str> = Vec::new();
    for s in PROPORTIONAL.iter().chain(MONOSPACE) {
        if !stems.contains(s) {
            stems.push(s);
        }
    }
    for stem in stems {
        let file = format!("{stem}.ttf");
        match std::fs::read(dir.join(&file)) {
            Ok(bytes) => {
                defs.font_data.insert(stem.to_owned(), Arc::new(FontData::from_owned(bytes)));
            }
            Err(_) => warnings.push(if stem == "segoeui" {
                format!("Segoe UI not found in {}; text may render as boxes", dir.display())
            } else {
                format!("{file} not found; some symbols may not render")
            }),
        }
    }
    for (family, names) in [(FontFamily::Proportional, PROPORTIONAL), (FontFamily::Monospace, MONOSPACE)] {
        let list: Vec<String> =
            names.iter().filter(|n| defs.font_data.contains_key(**n)).map(|n| (*n).to_owned()).collect();
        defs.families.insert(family, list);
    }
    (defs, warnings)
}

/// System font definitions, loaded once.
pub fn system_font_definitions() -> &'static (FontDefinitions, Vec<String>) {
    static CELL: OnceLock<(FontDefinitions, Vec<String>)> = OnceLock::new();
    CELL.get_or_init(load)
}

/// Install the system fonts on `ctx`; returns human-readable warnings.
pub fn install(ctx: &egui::Context) -> Vec<String> {
    let (defs, warnings) = system_font_definitions();
    ctx.set_fonts(defs.clone());
    warnings.clone()
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use eframe::egui::FontId;
    use eframe::egui::epaint::text::{Fonts, TextOptions};

    #[test]
    fn family_names_exist_in_font_data() {
        let (defs, _) = system_font_definitions();
        for list in defs.families.values() {
            for n in list {
                assert!(defs.font_data.contains_key(n), "{n}");
            }
        }
    }

    #[test]
    fn system_fonts_load_without_warnings() {
        let (defs, w) = system_font_definitions();
        assert!(w.is_empty(), "{w:?}");
        for n in ["segoeui", "seguisym", "consola"] {
            assert!(defs.font_data.contains_key(n), "{n}");
        }
    }

    #[test]
    fn glyph_coverage() {
        let (defs, _) = system_font_definitions();
        let mut fonts = Fonts::new(TextOptions::default(), defs.clone());
        let prop = FontId::proportional(14.0);
        let mono = FontId::monospace(14.0);
        let mut missing = Vec::new();
        for c in "\u{2026}\u{b0}\u{2265}\u{b1}\u{2013}\u{2014}\u{b7}\u{2192}\u{2605}\u{25cf}\u{2715}\
            \u{2212}\u{25be}\u{203a}\u{2190}\u{d7}"
            .chars()
        {
            if !fonts.has_glyph(&prop, c) {
                missing.push(format!("proportional U+{:04X}", c as u32));
            }
        }
        for c in ['\u{2212}', '\u{d7}'].into_iter().chain(' '..='~') {
            if !fonts.has_glyph(&mono, c) {
                missing.push(format!("monospace U+{:04X}", c as u32));
            }
        }
        assert!(missing.is_empty(), "uncovered: {missing:?}");
    }
}
