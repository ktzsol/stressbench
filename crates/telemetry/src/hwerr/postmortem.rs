//! Post-mortem event-log queries: crash evidence (fatal WHEA, Kernel-Power 41, unexpected shutdown) for a time window.
use super::HwSeverity;
use super::whea::{parse_event_xml, parse_num};

/// Which crash evidence a record is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PostMortemKind {
    /// WHEA-Logger fatal machine-check / error event (EventID 1 or 18, Level 1-2).
    WheaFatal,
    /// Kernel-Power EventID 41 (system rebooted without a clean shutdown).
    KernelPower41,
    /// EventLog EventID 6008 (previous shutdown was unexpected).
    UnexpectedShutdown,
}

/// One post-mortem event.
#[derive(Debug, Clone, PartialEq)]
pub struct PostMortemRecord {
    /// Kind of evidence.
    pub kind: PostMortemKind,
    /// EventID.
    pub event_id: u32,
    /// TimeCreated@SystemTime verbatim.
    pub time_created: Option<String>,
    /// One human-readable line.
    pub detail: String,
}

/// Result of one post-mortem query: records oldest first per kind, plus one message per failed kind query.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PostMortemQuery {
    /// Parsed events.
    pub records: Vec<PostMortemRecord>,
    /// One message per failed kind query.
    pub errors: Vec<String>,
}

/// XPath time predicate; `since`/`until` are UTC "YYYY-MM-DDTHH:MM:SS.mmmZ" strings.
pub fn time_predicate(since: &str, until: &str) -> String {
    format!("TimeCreated[@SystemTime>='{since}' and @SystemTime<='{until}']")
}

/// XPath (channel System) selecting `kind` events created in [since, until].
pub fn xpath(kind: PostMortemKind, since: &str, until: &str) -> String {
    let t = time_predicate(since, until);
    match kind {
        PostMortemKind::WheaFatal => format!(
            "*[System[Provider[@Name='Microsoft-Windows-WHEA-Logger'] and (EventID=1 or EventID=18) and (Level=1 or Level=2) and {t}]]"
        ),
        PostMortemKind::KernelPower41 => {
            format!("*[System[Provider[@Name='Microsoft-Windows-Kernel-Power'] and EventID=41 and {t}]]")
        }
        PostMortemKind::UnexpectedShutdown => format!("*[System[Provider[@Name='EventLog'] and EventID=6008 and {t}]]"),
    }
}

/// Well-known bugcheck code names.
pub fn bugcheck_name(code: u64) -> Option<&'static str> {
    Some(match code {
        0x0A => "IRQL_NOT_LESS_OR_EQUAL",
        0x1A => "MEMORY_MANAGEMENT",
        0x1E => "KMODE_EXCEPTION_NOT_HANDLED",
        0x3B => "SYSTEM_SERVICE_EXCEPTION",
        0x50 => "PAGE_FAULT_IN_NONPAGED_AREA",
        0x7E => "SYSTEM_THREAD_EXCEPTION_NOT_HANDLED",
        0x9C => "MACHINE_CHECK_EXCEPTION",
        0xD1 => "DRIVER_IRQL_NOT_LESS_OR_EQUAL",
        0xEF => "CRITICAL_PROCESS_DIED",
        0x101 => "CLOCK_WATCHDOG_TIMEOUT",
        0x109 => "CRITICAL_STRUCTURE_CORRUPTION",
        0x116 => "VIDEO_TDR_FAILURE",
        0x119 => "VIDEO_SCHEDULER_INTERNAL_ERROR",
        0x124 => "WHEA_UNCORRECTABLE_ERROR",
        0x133 => "DPC_WATCHDOG_VIOLATION",
        0x139 => "KERNEL_SECURITY_CHECK_FAILURE",
        _ => return None,
    })
}

fn strip_marks(s: &str) -> String {
    s.chars().filter(|c| !matches!(c, '\u{200E}' | '\u{200F}')).collect::<String>().trim().to_string()
}

/// Parse one rendered event; None if unparseable or not a match for `kind` (e.g. a non-fatal WHEA event).
pub fn parse_record(kind: PostMortemKind, xml: &str) -> Option<PostMortemRecord> {
    if kind == PostMortemKind::WheaFatal {
        let e = parse_event_xml(xml).ok()?;
        let id = e.event_id.filter(|i| matches!(i, 1 | 18))?;
        if e.severity != HwSeverity::Fatal {
            return None;
        }
        return Some(PostMortemRecord { kind, event_id: id, time_created: e.time_created, detail: e.detail });
    }
    let doc = roxmltree::Document::parse(xml).ok()?;
    let el = |name: &str| doc.descendants().find(|n| n.is_element() && n.tag_name().name() == name);
    let event_id = el("EventID").and_then(|n| n.text()).and_then(parse_num).and_then(|v| u32::try_from(v).ok())?;
    let time_created = el("TimeCreated").and_then(|n| n.attribute("SystemTime")).map(str::to_string);
    let mut data = doc.descendants().filter(|n| n.is_element() && n.tag_name().name() == "Data");
    let detail = if kind == PostMortemKind::KernelPower41 {
        if event_id != 41 {
            return None;
        }
        let code = data
            .find(|n| n.attribute("Name") == Some("BugcheckCode"))
            .and_then(|n| n.text())
            .and_then(parse_num);
        match code {
            None => "no bugcheck code in event".to_string(),
            Some(0) => "no bugcheck recorded (power loss, hard reset or hang)".to_string(),
            Some(c) => match bugcheck_name(c) {
                Some(n) => format!("bugcheck 0x{c:X} ({n})"),
                None => format!("bugcheck 0x{c:X}"),
            },
        }
    } else {
        if event_id != 6008 {
            return None;
        }
        let mut next = || strip_marks(data.next().and_then(|n| n.text()).unwrap_or(""));
        let (time, date) = (next(), next());
        if !time.is_empty() && !date.is_empty() {
            format!("previous shutdown at {time} on {date} was unexpected")
        } else {
            "unexpected shutdown".to_string()
        }
    };
    Some(PostMortemRecord { kind, event_id, time_created, detail })
}

/// Query the System log for all three kinds in [since, until] (UTC "YYYY-MM-DDTHH:MM:SS.mmmZ"), oldest first.
#[cfg(windows)]
pub fn query(since: &str, until: &str, max_per_kind: usize) -> PostMortemQuery {
    let mut out = PostMortemQuery::default();
    for kind in [PostMortemKind::WheaFatal, PostMortemKind::KernelPower41, PostMortemKind::UnexpectedShutdown] {
        match platform::query_xml("System", &xpath(kind, since, until), max_per_kind, false) {
            Ok(xs) => out.records.extend(xs.iter().filter_map(|x| parse_record(kind, x))),
            Err(e) => out.errors.push(format!("{kind:?}: {e}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const NS: &str = "xmlns='http://schemas.microsoft.com/win/2004/08/events/event'";

    fn kp41(data: &str) -> String {
        format!(
            "<Event {NS}><System><Provider Name='Microsoft-Windows-Kernel-Power' Guid='{{331c3b3a-2005-44c2-ac5e-77220c37d6b4}}'/>\
             <EventID>41</EventID><Version>10</Version><Level>1</Level>\
             <TimeCreated SystemTime='2026-11-25T12:53:05.3494450Z'/></System><EventData>{data}</EventData></Event>"
        )
    }

    fn d6008(time: &str, date: &str) -> String {
        format!(
            "<Event {NS}><System><Provider Name='EventLog'/><EventID Qualifiers='32768'>6008</EventID><Version>0</Version>\
             <Level>2</Level><TimeCreated SystemTime='2026-11-25T12:53:14.2509957Z'/></System><EventData><Data>{time}</Data>\
             <Data>{date}</Data><Data></Data><Data></Data><Data>69612</Data><Data></Data><Data></Data><Binary>EA070B00</Binary></EventData></Event>"
        )
    }

    fn whea(id: u32, level: u32) -> String {
        format!(
            "<Event {NS}><System><Provider Name='Microsoft-Windows-WHEA-Logger'/><EventID>{id}</EventID><Level>{level}</Level>\
             <TimeCreated SystemTime='2026-11-25T12:00:00.0000000Z'/></System><EventData><Data Name='ApicId'>3</Data></EventData></Event>"
        )
    }

    fn kp(code: &str) -> Option<PostMortemRecord> {
        parse_record(PostMortemKind::KernelPower41, &kp41(&format!("<Data Name='BugcheckCode'>{code}</Data>")))
    }

    #[test]
    fn kernel_power_bugcheck_details() {
        let r = kp("292").unwrap();
        assert_eq!(r.detail, "bugcheck 0x124 (WHEA_UNCORRECTABLE_ERROR)");
        assert_eq!((r.event_id, r.kind), (41, PostMortemKind::KernelPower41));
        assert_eq!(r.time_created.as_deref(), Some("2026-11-25T12:53:05.3494450Z"));
        assert_eq!(kp("0").unwrap().detail, "no bugcheck recorded (power loss, hard reset or hang)");
        assert_eq!(kp("0x1234").unwrap().detail, "bugcheck 0x1234");
        let none = parse_record(PostMortemKind::KernelPower41, &kp41("<Data Name='BugcheckParameter1'>0x0</Data>"));
        assert_eq!(none.unwrap().detail, "no bugcheck code in event");
    }

    #[test]
    fn unexpected_shutdown_strips_direction_marks() {
        let xml = d6008("6:44:23 AM", "\u{200E}11/\u{200E}25/\u{200E}2026");
        let r = parse_record(PostMortemKind::UnexpectedShutdown, &xml).unwrap();
        assert_eq!(r.detail, "previous shutdown at 6:44:23 AM on 11/25/2026 was unexpected");
        assert_eq!(r.event_id, 6008);
        let bare = parse_record(PostMortemKind::UnexpectedShutdown, &d6008("", "")).unwrap();
        assert_eq!(bare.detail, "unexpected shutdown");
    }

    #[test]
    fn whea_fatal_filter() {
        let f = parse_record(PostMortemKind::WheaFatal, &whea(18, 2)).unwrap();
        assert_eq!((f.event_id, f.kind), (18, PostMortemKind::WheaFatal));
        assert!(f.detail.contains("WHEA 18"));
        assert!(parse_record(PostMortemKind::WheaFatal, &whea(19, 3)).is_none());
        assert!(parse_record(PostMortemKind::WheaFatal, &whea(19, 2)).is_none());
        assert!(parse_record(PostMortemKind::WheaFatal, &whea(18, 3)).is_none());
    }

    #[test]
    fn wrong_event_id_or_garbage_is_none() {
        assert!(parse_record(PostMortemKind::KernelPower41, &d6008("a", "b")).is_none());
        assert!(parse_record(PostMortemKind::UnexpectedShutdown, &kp41("")).is_none());
        assert!(parse_record(PostMortemKind::KernelPower41, "not xml").is_none());
    }

    #[test]
    fn xpath_has_time_predicate() {
        let (s, u) = ("2026-11-25T00:00:00.000Z", "2026-11-25T01:00:00.000Z");
        let pred = "TimeCreated[@SystemTime>='2026-11-25T00:00:00.000Z' and @SystemTime<='2026-11-25T01:00:00.000Z']";
        assert_eq!(time_predicate(s, u), pred);
        for k in [PostMortemKind::WheaFatal, PostMortemKind::KernelPower41, PostMortemKind::UnexpectedShutdown] {
            assert!(xpath(k, s, u).contains(pred));
        }
        assert!(xpath(PostMortemKind::KernelPower41, s, u).contains("EventID=41"));
    }

    #[test]
    fn bugcheck_names() {
        assert_eq!(bugcheck_name(0x124), Some("WHEA_UNCORRECTABLE_ERROR"));
        assert_eq!(bugcheck_name(0x1234), None);
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "queries the live System event log"]
    fn live_query_has_no_errors() {
        let q = query("2000-01-01T00:00:00.000Z", "2100-01-01T00:00:00.000Z", 8);
        assert!(q.errors.is_empty(), "{:?}", q.errors);
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "queries the live System event log"]
    fn live_time_predicate_filters() {
        let count = |s: &str, u: &str| {
            let xp = format!("*[System[{}]]", time_predicate(s, u));
            platform::query_xml("System", &xp, 1, false).expect("query").len()
        };
        assert_eq!(count("2000-01-01T00:00:00.000Z", "2100-01-01T00:00:00.000Z"), 1);
        assert_eq!(count("2000-01-01T00:00:00.000Z", "2000-01-02T00:00:00.000Z"), 0);
        assert_eq!(count("2100-01-01T00:00:00.000Z", "2100-01-02T00:00:00.000Z"), 0);
    }
}
