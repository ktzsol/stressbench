#![cfg(windows)]
use telemetry::hwerr::{HwSeverity, whea::parse_event_xml};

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
