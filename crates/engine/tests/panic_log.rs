//! The panic hook is process-global, so this lives in its own test binary.
#[test]
fn hook_records_and_logs() {
    let dir = std::env::temp_dir().join(format!("sb-panic-log-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let log = dir.join("sub").join("panic.log");
    engine::panic_log::install(Some(log.clone()));
    engine::panic_log::install(Some(dir.join("other.log")));
    let r = std::panic::catch_unwind(|| panic!("boom-42"));
    assert!(r.is_err());
    assert!(engine::panic_log::last_panic().unwrap().contains("boom-42"));
    let text = std::fs::read_to_string(&log).unwrap();
    assert!(text.contains("boom-42") && text.contains("panicked at"));
    assert!(!dir.join("other.log").exists());
    let _ = std::fs::remove_dir_all(&dir);
}
