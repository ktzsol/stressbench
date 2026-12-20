//! The one rule for run labels (run start and relabel), and the naming of compare groups.

/// Longest label, in characters.
pub const MAX_LABEL_CHARS: usize = 64;

/// A label the rule does not allow.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LabelError {
    /// More than [`MAX_LABEL_CHARS`] characters.
    #[error("label is too long ({0} characters; the limit is 64)")]
    TooLong(usize),
    /// Line break, tab or another control character.
    #[error("label must not contain control characters such as line breaks or tabs")]
    ControlChar,
    /// `#` followed by digits: that shape is how run numbers are shown.
    #[error("label '{0}' is not allowed: '#' followed by digits is how run numbers are shown")]
    RunNumber(String),
}

/// The one label rule, used at run start (CLI run/bench/suite run, GUI Stress/Bench/suite) and on relabel:
/// trim surrounding whitespace; empty after trim -> `Ok(None)` (no label / clear); more than 64 characters
/// -> `TooLong`; any control character -> `ControlChar`; `#` followed by one or more ASCII digits and nothing else
/// (`#12`, `#007`) -> `RunNumber`. Everything else (`12`, `#`, `#a`, `a#1`, `#12a`, an existing label) is allowed.
pub fn normalize_label(raw: &str) -> Result<Option<String>, LabelError> {
    let t = raw.trim();
    if t.is_empty() {
        return Ok(None);
    }
    let n = t.chars().count();
    if n > MAX_LABEL_CHARS {
        return Err(LabelError::TooLong(n));
    }
    if t.chars().any(char::is_control) {
        return Err(LabelError::ControlChar);
    }
    if let Some(rest) = t.strip_prefix('#')
        && !rest.is_empty()
        && rest.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(LabelError::RunNumber(t.to_string()));
    }
    Ok(Some(t.to_string()))
}

/// Display name of a compare group / regression series: the label, or `#<run id>` for an unlabelled run.
pub fn group_name(label: Option<&str>, run_id: i64) -> String {
    analysis::group_name(label, run_id)
}

/// Parses a run reference `12` or `#12` (whitespace trimmed) to a positive run id.
pub fn parse_run_ref(s: &str) -> Result<i64, String> {
    let t = s.trim();
    let digits = t.strip_prefix('#').unwrap_or(t);
    match digits.parse::<i64>() {
        Ok(n) if n > 0 && digits.bytes().all(|b| b.is_ascii_digit()) => Ok(n),
        _ => Err(format!("'{s}' is not a run number (use a positive number such as 12)")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trims_and_blank_is_none() {
        assert_eq!(normalize_label("  stock "), Ok(Some("stock".to_string())));
        assert_eq!(normalize_label(""), Ok(None));
        assert_eq!(normalize_label(" \u{a0} "), Ok(None));
    }

    #[test]
    fn length_counts_characters() {
        assert_eq!(normalize_label(&"a".repeat(64)), Ok(Some("a".repeat(64))));
        assert_eq!(normalize_label(&"a".repeat(65)), Err(LabelError::TooLong(65)));
        // 64 two-byte characters are 128 bytes but within the limit; one more is not.
        assert!(normalize_label(&"é".repeat(64)).is_ok());
        assert_eq!(normalize_label(&"é".repeat(65)), Err(LabelError::TooLong(65)));
    }

    #[test]
    fn control_characters_rejected() {
        assert_eq!(normalize_label("a\nb"), Err(LabelError::ControlChar));
        assert_eq!(normalize_label("a\tb"), Err(LabelError::ControlChar));
    }

    #[test]
    fn run_number_shape_reserved() {
        for s in ["#12", "#007", " #3 "] {
            assert!(matches!(normalize_label(s), Err(LabelError::RunNumber(_))), "{s}");
        }
        assert_eq!(normalize_label(" #3 "), Err(LabelError::RunNumber("#3".to_string())));
        for s in ["12", "#", "#a", "a#1", "#12a", "# 12"] {
            assert_eq!(normalize_label(s), Ok(Some(s.to_string())), "{s}");
        }
    }

    #[test]
    fn error_messages() {
        assert_eq!(LabelError::TooLong(70).to_string(), "label is too long (70 characters; the limit is 64)");
        assert!(LabelError::RunNumber("#3".into()).to_string().contains("'#3'"));
    }

    #[test]
    fn run_refs() {
        for s in ["12", "#12", " #12 "] {
            assert_eq!(parse_run_ref(s), Ok(12), "{s}");
        }
        for s in ["0", "-1", "#", "x", "", "#-3", "1 2", "+5"] {
            let e = parse_run_ref(s).unwrap_err();
            assert!(e.contains(&format!("'{s}'")), "{s}: {e}");
        }
    }

    #[test]
    fn names() {
        assert_eq!(group_name(Some("x"), 3), "x");
        assert_eq!(group_name(None, 3), "#3");
    }
}
