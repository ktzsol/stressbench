//! Process-wide panic hook: remembers the last panic message and appends a record to a log file.
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

static INSTALLED: OnceLock<()> = OnceLock::new();
static LAST: Mutex<Option<String>> = Mutex::new(None);

/// Rotate threshold for the panic log.
const LOG_LIMIT: u64 = 1024 * 1024;

/// Install a process-wide panic hook once (later calls are no-ops). The hook calls the previously installed hook,
/// remembers the message for [`last_panic`] and, when `log_path` is Some, appends a record plus a backtrace to the file.
/// All IO errors are ignored.
pub fn install(log_path: Option<PathBuf>) {
    if INSTALLED.set(()).is_err() {
        return;
    }
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        prev(info);
        let thread = std::thread::current();
        let name = thread.name();
        let loc = info.location().map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()));
        let payload = info.payload();
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else {
            "<non-string panic payload>".to_string()
        };
        let line = format!(
            "thread '{}' panicked at {}: {}",
            name.unwrap_or("<unnamed>"),
            loc.as_deref().unwrap_or("<unknown>"),
            msg
        );
        {
            let mut g = LAST.lock().unwrap_or_else(|e| e.into_inner());
            *g = Some(line);
        }
        if let Some(path) = &log_path {
            let rec = format_record(chrono::Utc::now(), name, loc, &msg);
            let bt = std::backtrace::Backtrace::force_capture();
            let _ = append_log(path, &format!("{rec}\n{bt}\n"));
        }
    }));
}

/// Last panic message seen by the hook in this process.
pub fn last_panic() -> Option<String> {
    LAST.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// One log line: "<rfc3339 utc> stressbench <version> thread '<name>' panicked at <loc>: <msg>".
pub fn format_record(
    now: chrono::DateTime<chrono::Utc>,
    thread: Option<&str>,
    location: Option<String>,
    msg: &str,
) -> String {
    format!(
        "{} stressbench {} thread '{}' panicked at {}: {}",
        now.to_rfc3339(),
        env!("CARGO_PKG_VERSION"),
        thread.unwrap_or("<unnamed>"),
        location.as_deref().unwrap_or("<unknown>"),
        msg
    )
}

fn append_log(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    rotate_if_large(path, LOG_LIMIT);
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    f.write_all(text.as_bytes())
}

/// Rename `path` to `<name>.old` (replacing a previous one) when it is larger than `limit` bytes.
fn rotate_if_large(path: &Path, limit: u64) {
    let Ok(meta) = std::fs::metadata(path) else { return };
    if meta.len() <= limit {
        return;
    }
    let mut old = path.as_os_str().to_owned();
    old.push(".old");
    let old = PathBuf::from(old);
    let _ = std::fs::remove_file(&old);
    let _ = std::fs::rename(path, &old);
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[test]
    fn record_format() {
        let t = chrono::Utc.with_ymd_and_hms(2026, 11, 29, 10, 11, 12).unwrap();
        let s = format_record(t, Some("main"), Some("a.rs:1:2".into()), "boom");
        assert!(s.starts_with("2026-11-29T10:11:12+00:00 stressbench "));
        assert!(s.ends_with("thread 'main' panicked at a.rs:1:2: boom"));
        assert!(format_record(t, None, None, "x").contains("thread '<unnamed>'"));
    }

    #[test]
    fn rotates_large_file() {
        let dir = std::env::temp_dir().join(format!("sb-panic-rot-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("panic.log");
        std::fs::write(&p, vec![b'x'; 100]).unwrap();
        rotate_if_large(&p, 10);
        assert!(!p.exists());
        assert!(dir.join("panic.log.old").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
