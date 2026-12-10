//! Pure helpers behind the "Drive to test" picker of the storage workloads' parameter form.
use platform::VolumeEntry;

/// Upper-case drive letter of a `X:` path; None for UNC, relative and empty paths.
pub(crate) fn drive_letter(path: &str) -> Option<char> {
    let mut c = path.trim().chars();
    match (c.next(), c.next()) {
        (Some(l), Some(':')) if l.is_ascii_alphabetic() => Some(l.to_ascii_uppercase()),
        _ => None,
    }
}

/// The folder the test file ends up in: the temp folder when `dir` is blank, else `dir` trimmed.
pub(crate) fn effective_folder(dir: &str, temp_dir: &str) -> String {
    if dir.trim().is_empty() { temp_dir.to_string() } else { dir.trim().to_string() }
}

fn holds_temp(v: &VolumeEntry, temp_dir: &str) -> bool {
    drive_letter(&v.root).is_some() && drive_letter(&v.root) == drive_letter(temp_dir)
}

/// The `dir` value a click on the volume's button sets: "" (the temp folder) for the volume holding the temp folder,
/// else its root.
pub(crate) fn button_value(v: &VolumeEntry, temp_dir: &str) -> String {
    if holds_temp(v, temp_dir) { String::new() } else { v.root.clone() }
}

/// True when the effective folder lies on the volume's drive letter.
pub(crate) fn is_selected(v: &VolumeEntry, dir: &str, temp_dir: &str) -> bool {
    let letter = drive_letter(&effective_folder(dir, temp_dir));
    letter.is_some() && letter == drive_letter(&v.root)
}

/// True when `dir` names a folder no drive button sets: not blank and not the value of any listed volume's button.
pub(crate) fn is_custom_folder(dir: &str, vols: &[VolumeEntry], temp_dir: &str) -> bool {
    let dir = dir.trim();
    !dir.is_empty() && !vols.iter().any(|v| button_value(v, temp_dir) == dir)
}

/// Decimal size with one decimal, e.g. "812.4 GB", "1.8 TB".
fn size_text(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e12 {
        format!("{:.1} TB", b / 1e12)
    } else if b >= 1e9 {
        format!("{:.1} GB", b / 1e9)
    } else {
        format!("{:.1} MB", b / 1e6)
    }
}

/// One line describing the volume: letter, label, physical drive model(s), free space and notes.
pub(crate) fn volume_text(v: &VolumeEntry, windows_drive: Option<char>) -> String {
    let letter = drive_letter(&v.root);
    let mut s = match letter {
        Some(l) => format!("{l}:"),
        None => v.root.clone(),
    };
    if !v.label.is_empty() {
        s.push_str(&format!(" \"{}\"", v.label));
    }
    if v.disks.is_empty() {
        s.push_str("  unknown drive");
    } else {
        let models: Vec<&str> = v.disks.iter().map(|d| d.model.as_str()).collect();
        s.push_str(&format!("  {}", models.join(" + ")));
    }
    s.push_str(&format!(" · {} free", size_text(v.free_bytes)));
    if letter.is_some() && letter == windows_drive.map(|c| c.to_ascii_uppercase()) {
        s.push_str(" · Windows");
    }
    if v.removable {
        s.push_str(" · removable");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use platform::nvme::DriveInfo;

    const TEMP: &str = "C:\\Users\\me\\AppData\\Local\\Temp";

    fn disk(index: u32, model: &str, bus_type: u32) -> DriveInfo {
        DriveInfo { index, model: model.into(), firmware: "1".into(), bus_type }
    }

    fn vol(root: &str, label: &str, disks: Vec<DriveInfo>) -> VolumeEntry {
        VolumeEntry {
            root: root.into(),
            label: label.into(),
            fs_name: "NTFS".into(),
            free_bytes: 812_400_000_000,
            total_bytes: 2_000_000_000_000,
            removable: false,
            disks,
        }
    }

    #[test]
    fn letters() {
        assert_eq!(drive_letter("d:\\x"), Some('D'));
        assert_eq!(drive_letter("D:\\"), Some('D'));
        assert_eq!(drive_letter("  e:"), Some('E'));
        assert_eq!(drive_letter(""), None);
        assert_eq!(drive_letter("\\\\server\\share"), None);
        assert_eq!(drive_letter("rel\\path"), None);
        assert_eq!(drive_letter("1:\\"), None);
    }

    #[test]
    fn effective_folder_rules() {
        assert_eq!(effective_folder("", TEMP), TEMP);
        assert_eq!(effective_folder("  \t", TEMP), TEMP);
        assert_eq!(effective_folder("  D:\\tests  ", TEMP), "D:\\tests");
    }

    #[test]
    fn button_value_is_empty_only_for_the_temp_volume() {
        assert_eq!(button_value(&vol("C:\\", "", vec![]), TEMP), "");
        assert_eq!(button_value(&vol("D:\\", "", vec![]), TEMP), "D:\\");
    }

    #[test]
    fn selection_follows_the_effective_folder_letter() {
        let (c, d) = (vol("C:\\", "", vec![]), vol("D:\\", "", vec![]));
        assert!(is_selected(&c, "", TEMP) && !is_selected(&d, "", TEMP));
        assert!(is_selected(&c, "   ", TEMP));
        assert!(is_selected(&d, "d:\\x", TEMP) && !is_selected(&c, "d:\\x", TEMP));
        assert!(!is_selected(&c, "\\\\server\\share", TEMP) && !is_selected(&d, "\\\\server\\share", TEMP));
        assert!(!is_selected(&c, "", "\\\\server\\tmp"));
    }

    #[test]
    fn custom_folder_detection() {
        let vols = [vol("C:\\", "", vec![]), vol("D:\\", "", vec![])];
        // Blank (the temp folder) and a drive root are what the buttons set.
        assert!(!is_custom_folder("", &vols, TEMP));
        assert!(!is_custom_folder("  \t", &vols, TEMP));
        assert!(!is_custom_folder("D:\\", &vols, TEMP));
        assert!(!is_custom_folder("  D:\\ ", &vols, TEMP));
        // A folder, a UNC path, an unlisted drive and a spelled-out temp folder are custom.
        assert!(is_custom_folder("D:\\tests", &vols, TEMP));
        assert!(is_custom_folder("\\\\server\\share", &vols, TEMP));
        assert!(is_custom_folder("E:\\", &vols, TEMP));
        assert!(is_custom_folder(TEMP, &vols, TEMP));
        // No drives listed: any non-blank folder is custom.
        assert!(is_custom_folder("D:\\", &[], TEMP));
        assert!(!is_custom_folder("", &[], TEMP));
    }

    #[test]
    fn text_for_a_two_disk_volume() {
        let v = vol("D:\\", "", vec![disk(1, "Foo A", 17), disk(2, "Bar B", 17)]);
        assert_eq!(volume_text(&v, Some('C')), "D:  Foo A + Bar B · 812.4 GB free");
    }

    #[test]
    fn text_without_disks_says_unknown_drive() {
        let v = vol("E:\\", "", vec![]);
        assert_eq!(volume_text(&v, Some('C')), "E:  unknown drive · 812.4 GB free");
    }

    #[test]
    fn text_with_label_and_suffixes() {
        let mut v = vol("C:\\", "Games", vec![disk(0, "Foo A", 11)]);
        assert_eq!(volume_text(&v, Some('c')), "C: \"Games\"  Foo A · 812.4 GB free · Windows");
        v.root = "F:\\".into();
        v.removable = true;
        assert_eq!(volume_text(&v, Some('C')), "F: \"Games\"  Foo A · 812.4 GB free · removable");
    }
}
