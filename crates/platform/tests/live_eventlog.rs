#![cfg(windows)]
use platform::{EventSubscription, Topology, apic_ids, query_xml};
use std::collections::HashSet;
use std::process::Command;
use std::time::{Duration, Instant};

const XPATH: &str = "*[System[Provider[@Name='StressbenchM1c'] and (EventID=100)]]";

fn create_event() {
    let out = Command::new("eventcreate")
        .args(["/L", "APPLICATION", "/T", "WARNING", "/ID", "100", "/SO", "StressbenchM1c", "/D", "m1c-live"])
        .output()
        .expect("run eventcreate");
    assert!(out.status.success(), "eventcreate failed: {}", String::from_utf8_lossy(&out.stderr));
}

#[test]
#[ignore = "needs admin (eventcreate)"]
fn subscription_receives_event() {
    let mut sub = EventSubscription::subscribe("Application", XPATH).expect("subscribe");
    assert!(sub.drain(16).expect("drain before eventcreate").is_empty());
    create_event();
    let t0 = Instant::now();
    let mut found = None;
    while t0.elapsed() < Duration::from_secs(5) {
        let v = sub.drain(16).expect("drain in wait loop");
        if let Some(x) = v.into_iter().find(|x| x.contains(">100</EventID>")) {
            found = Some(x);
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let xml = found.expect("event not delivered within 5 s");
    eprintln!("{xml}");
    assert!(sub.drain(16).expect("second drain").is_empty());
    drop(sub);
}

#[test]
#[ignore = "needs admin (eventcreate)"]
fn query_finds_event() {
    create_event();
    let v = query_xml("Application", XPATH, 5, true).expect("query");
    assert!(!v.is_empty());
    assert!(v.len() <= 5, "query_xml returned {} > max 5", v.len());
}

#[test]
#[ignore = "needs admin (eventcreate)"]
fn drain_cap_path() {
    const XP: &str = "*[System[Provider[@Name='StressbenchM1c'] and (EventID=102)]]";
    let mut sub = EventSubscription::subscribe("Application", XP).expect("subscribe");
    assert!(sub.drain(1).expect("initial drain").is_empty());
    let out = Command::new("eventcreate")
        .args(["/L", "APPLICATION", "/T", "WARNING", "/ID", "102", "/SO", "StressbenchM1c", "/D", "m1c-cap"])
        .output()
        .expect("run eventcreate");
    assert!(out.status.success(), "eventcreate failed: {}", String::from_utf8_lossy(&out.stderr));
    let t0 = Instant::now();
    let mut got = 0;
    while t0.elapsed() < Duration::from_secs(5) && got == 0 {
        got = sub.drain(1).expect("drain in wait loop").len();
        if got == 0 {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    assert!(got >= 1, "event not delivered within 5 s");
    for i in 0..3 {
        let v = sub.drain(1).unwrap_or_else(|e| panic!("post-cap drain {i} failed: {e}"));
        assert!(v.is_empty(), "post-cap drain {i} returned {} events", v.len());
    }
}

#[test]
#[ignore = "pins threads; run elevated"]
fn apic_ids_unique() {
    let lps: Vec<_> = Topology::detect().expect("topology").cores.iter().flat_map(|c| c.lps.clone()).collect();
    let ids = apic_ids(&lps).expect("apic ids");
    assert_eq!(ids.len(), lps.len());
    let uniq: HashSet<u32> = ids.iter().map(|x| x.1).collect();
    assert_eq!(uniq.len(), lps.len(), "{ids:?}");
}

#[test]
#[ignore = "needs admin (eventcreate)"]
fn subscription_burst_no_loss_no_dup() {
    const XP: &str = "*[System[Provider[@Name='StressbenchM1c'] and (EventID=101)]]";
    let mut sub = EventSubscription::subscribe("Application", XP).expect("subscribe");
    assert!(sub.drain(16).expect("initial drain").is_empty());
    let firer = std::thread::spawn(|| {
        for _ in 0..20 {
            let out = Command::new("eventcreate")
                .args(["/L", "APPLICATION", "/T", "WARNING", "/ID", "101", "/SO", "StressbenchM1c", "/D", "m1c-burst"])
                .output()
                .expect("run eventcreate");
            assert!(out.status.success());
        }
    });
    let mut ids = Vec::new();
    let mut drains = 0u32;
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(15) && ids.len() < 20 {
        let v = sub.drain(16).unwrap_or_else(|e| panic!("drain {drains} failed: {e}"));
        drains += 1;
        for x in v {
            let id = x.split("<EventRecordID>").nth(1).and_then(|r| r.split('<').next()).expect("record id").to_string();
            ids.push(id);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    firer.join().expect("firer thread");
    // a few more drains to catch stragglers / duplicates
    for _ in 0..10 {
        for x in sub.drain(16).expect("trailing drain") {
            ids.push(x.split("<EventRecordID>").nth(1).and_then(|r| r.split('<').next()).expect("record id").to_string());
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let uniq: HashSet<&String> = ids.iter().collect();
    eprintln!("burst: received {} unique {} in {drains} drains", ids.len(), uniq.len());
    assert_eq!(ids.len(), 20);
    assert_eq!(uniq.len(), 20, "duplicate EventRecordID");
}
