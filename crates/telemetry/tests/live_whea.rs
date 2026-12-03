#![cfg(windows)]
use telemetry::hwerr::{HwErrorOrigin, HwErrorSource, HwSeverity, whea::{WheaSource, parse_event_xml}};

#[test]
#[ignore = "reads the live Kernel-WHEA/Operational log"]
fn parses_real_manifest_events() {
    let v = platform::query_xml("Microsoft-Windows-Kernel-WHEA/Operational", "*", 5, true).expect("query");
    eprintln!("{} events", v.len());
    for xml in &v {
        let e = parse_event_xml(xml).unwrap_or_else(|err| panic!("{err}: {xml}"));
        assert!(matches!(e.event_id, Some(5 | 42)), "{xml}");
        assert!(e.record_id.is_some(), "{xml}");
        assert!(e.time_created.is_some(), "{xml}");
        assert_eq!(e.severity, HwSeverity::Info, "{xml}");
    }
}

#[test]
#[ignore = "reads the live Kernel-WHEA/Operational log"]
fn decodes_real_kernel_whea_entries() {
    let v = telemetry::hwerr::kernel_whea::recent_events(50).expect("query");
    eprintln!("{} entries", v.len());
    for (i, r) in v.iter().enumerate() {
        let e = r.as_ref().unwrap_or_else(|err| panic!("{err}"));
        assert_eq!(e.origin, HwErrorOrigin::KernelWhea, "{}", e.detail);
        assert!(e.entry_id.is_some(), "{}", e.detail);
        assert!(!e.detail.contains("raw=invalid"), "{}", e.detail);
        assert!(!e.counts(), "unexpected counting entry: {}", e.detail);
        if i < 3 {
            eprintln!("{}", e.detail);
        }
    }
}

#[test]
#[ignore = "subscribes to the live Kernel-WHEA/Operational log"]
fn whea_source_subscribes_kernel_channel() {
    let mut src = WheaSource::start().expect("start");
    for ev in src.poll() {
        assert!(!ev.detail.contains("subscription unavailable"), "{}", ev.detail);
        assert!(!ev.detail.contains("subscription error"), "{}", ev.detail);
    }
}
