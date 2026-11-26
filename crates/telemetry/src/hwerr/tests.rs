use super::mca::*;
use super::whea::*;
use super::*;
use crate::amd_zen::{ZenBackend, ZenError};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn event(id: u32, level: u32, data: &str) -> String {
    format!(
        "<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'><System>\
         <Provider Name='Microsoft-Windows-WHEA-Logger' Guid='{{c26c4f3c-3f66-4e99-8f8a-39405cfed220}}'/>\
         <EventID>{id}</EventID><Version>0</Version><Level>{level}</Level><Task>0</Task>\
         <TimeCreated SystemTime='2026-11-25T10:00:00.1234567Z'/><EventRecordID>4242</EventRecordID>\
         <Channel>System</Channel><Computer>pc</Computer></System><EventData>{data}</EventData></Event>"
    )
}

#[test]
fn whea_19_corrected_full() {
    let xml = event(
        19,
        3,
        "<Data Name='ErrorSource'>3</Data><Data Name='ApicId'>12</Data><Data Name='MCABank'>5</Data>\
         <Data Name='MciStat'>0x9c2040000000011b</Data><Data Name='MciAddr'>0x0</Data><Data Name='MciMisc'>0x0</Data>\
         <Data Name='ErrorType'>9</Data>",
    );
    let e = parse_event_xml(&xml).unwrap();
    assert_eq!(e.origin, HwErrorOrigin::Whea);
    assert_eq!(e.severity, HwSeverity::Corrected);
    assert_eq!(e.component, HwComponent::ProcessorCore);
    assert_eq!(e.event_id, Some(19));
    assert_eq!(e.record_id, Some(4242));
    assert_eq!(e.time_created.as_deref(), Some("2026-11-25T10:00:00.1234567Z"));
    assert_eq!(e.apic_id, Some(12));
    assert_eq!(e.bank, Some(5));
    assert_eq!(e.mci_status, Some(0x9c20_4000_0000_011b));
    assert_eq!(e.mci_addr, Some(0));
    assert_eq!(e.mci_misc, Some(0));
    assert_eq!(e.error_type, Some(9));
    assert!(!e.preexisting && e.lp.is_none());
    assert!(e.counts());
    assert!(e.detail.starts_with("WHEA 19 Corrected ProcessorCore apic=12 bank=5 status=0x9c2040000000011b"), "{}", e.detail);
}

#[test]
fn whea_18_fatal() {
    let e = parse_event_xml(&event(18, 2, "<Data Name='ApicId'>1</Data>")).unwrap();
    assert_eq!(e.severity, HwSeverity::Fatal);
    assert_eq!(e.component, HwComponent::ProcessorCore);
    assert!(e.counts());
}

#[test]
fn whea_49_memory_hex_bank() {
    let e = parse_event_xml(&event(49, 3, "<Data Name='Bank'>0x10</Data><Data Name='MciStatus'>0x8000000000000001</Data>")).unwrap();
    assert_eq!(e.bank, Some(16));
    assert_eq!(e.component, HwComponent::Memory);
    assert_eq!(e.mci_status, Some(0x8000_0000_0000_0001));
    assert!(e.counts());
}

#[test]
fn whea_pcie_does_not_count() {
    let e = parse_event_xml(&event(17, 3, "")).unwrap();
    assert_eq!(e.component, HwComponent::Pcie);
    assert_eq!(e.severity, HwSeverity::Corrected);
    assert!(!e.counts());
}

#[test]
fn whea_generic_fatal_and_info() {
    let e = parse_event_xml(&event(1, 2, "<Data Name='Length'>8</Data><Data Name='RawData'>0011</Data>")).unwrap();
    assert_eq!((e.component, e.severity), (HwComponent::Generic, HwSeverity::Fatal));
    assert!(e.counts());
    let i = parse_event_xml(&event(3, 4, "")).unwrap();
    assert_eq!(i.severity, HwSeverity::Info);
    assert!(!i.counts());
}

#[test]
fn whea_classic_eventid_attributes_and_errors() {
    let xml = "<Event xmlns='x'><System><EventID Qualifiers='0'>20</EventID><Level>3</Level></System></Event>";
    let e = parse_event_xml(xml).unwrap();
    assert_eq!((e.event_id, e.component), (Some(20), HwComponent::Northbridge));
    assert!(matches!(parse_event_xml("<Event><System><Level>3</Level></System></Event>"), Err(WheaParseError::NoEventId)));
    assert!(matches!(parse_event_xml("<Event><System>"), Err(WheaParseError::Xml(_))));
}

#[test]
fn component_table() {
    for id in [18, 19, 28, 29] {
        assert_eq!(component_of(id), HwComponent::ProcessorCore);
    }
    for id in [20, 21] {
        assert_eq!(component_of(id), HwComponent::Northbridge);
    }
    for id in [22, 23, 46, 47, 48, 49] {
        assert_eq!(component_of(id), HwComponent::Memory);
    }
    for id in [16, 17] {
        assert_eq!(component_of(id), HwComponent::Pcie);
    }
    for id in (24..=27).chain(42..=45) {
        assert_eq!(component_of(id), HwComponent::Pci);
    }
    for id in [1, 2, 3, 40, 41] {
        assert_eq!(component_of(id), HwComponent::Generic);
    }
    assert_eq!(component_of(999), HwComponent::Other);
    assert_eq!(severity_of_level(1), HwSeverity::Fatal);
    assert_eq!(severity_of_level(2), HwSeverity::Fatal);
    assert_eq!(severity_of_level(3), HwSeverity::Corrected);
    assert_eq!(severity_of_level(4), HwSeverity::Info);
}

#[test]
fn parse_num_table() {
    assert_eq!(parse_num(" 12 "), Some(12));
    assert_eq!(parse_num("0x10"), Some(16));
    assert_eq!(parse_num("0X1f"), Some(31));
    assert_eq!(parse_num("0x"), None);
    assert_eq!(parse_num("abc"), None);
    assert_eq!(parse_num(""), None);
}

#[test]
fn decode_status_bits() {
    let s = decode_status(u64::MAX);
    assert!(s.val && s.overflow && s.uc && s.en && s.miscv && s.addrv && s.pcc && s.deferred);
    assert_eq!(decode_status(0), decode_status(0));
    let z = decode_status(0);
    assert!(!(z.val || z.overflow || z.uc || z.en || z.miscv || z.addrv || z.pcc || z.deferred));
    for (bit, check) in [
        (63u32, (|s: McaStatus| s.val) as fn(McaStatus) -> bool),
        (62, |s| s.overflow),
        (61, |s| s.uc),
        (60, |s| s.en),
        (59, |s| s.miscv),
        (58, |s| s.addrv),
        (57, |s| s.pcc),
        (44, |s| s.deferred),
    ] {
        let s = decode_status(1u64 << bit);
        assert!(check(s), "bit {bit}");
        assert_eq!(
            [s.val, s.overflow, s.uc, s.en, s.miscv, s.addrv, s.pcc, s.deferred].iter().filter(|b| **b).count(),
            1,
            "bit {bit}"
        );
    }
}

#[test]
fn severity_table() {
    let sev = |raw| severity_of(&decode_status(raw));
    assert_eq!(sev(1 << 63), HwSeverity::Corrected);
    assert_eq!(sev((1 << 63) | (1 << 44)), HwSeverity::Deferred);
    assert_eq!(sev((1 << 63) | (1 << 61)), HwSeverity::Uncorrected);
    assert_eq!(sev((1 << 63) | (1 << 61) | (1 << 57)), HwSeverity::Fatal);
    assert_eq!(sev((1 << 63) | (1 << 61) | (1 << 44)), HwSeverity::Uncorrected);
    assert_eq!(sev((1 << 63) | (1 << 57)), HwSeverity::Corrected);
}

// ---- McaPoller with a fake backend ----

const VAL: u64 = 1 << 63;
const ADDRV: u64 = 1 << 58;
const MISCV: u64 = 1 << 59;

#[derive(Default)]
struct State {
    msr: HashMap<(LogicalProcessor, u32), u64>,
    fail: HashSet<LogicalProcessor>,
    /// (LP, MSR) pairs whose read fails; a batch containing one fails as a whole.
    fail_msr: HashSet<(LogicalProcessor, u32)>,
    cap: u64,
    cap_lp: HashMap<LogicalProcessor, u64>,
}

#[derive(Clone)]
struct Fake(Arc<Mutex<State>>);

impl ZenBackend for Fake {
    fn read_msrs_on(&mut self, lp: LogicalProcessor, msrs: &[u32], out: &mut [u64]) -> Result<Instant, ZenError> {
        let st = self.0.lock().unwrap();
        if st.fail.contains(&lp) {
            return Err(ZenError::Probe("denied".into()));
        }
        if msrs.iter().any(|m| st.fail_msr.contains(&(lp, *m))) {
            return Err(ZenError::Probe("denied msr".into()));
        }
        for (m, o) in msrs.iter().zip(out.iter_mut()) {
            *o = if *m == MCG_CAP { st.cap_lp.get(&lp).copied().unwrap_or(st.cap) } else { st.msr.get(&(lp, *m)).copied().unwrap_or(0) };
        }
        Ok(Instant::now())
    }
    fn read_smn(&mut self, _addr: u32) -> Result<u32, ZenError> {
        Err(ZenError::Probe("no smn".into()))
    }
}

fn lp(n: u8) -> LogicalProcessor {
    LogicalProcessor { group: 0, number: n }
}

fn st_msr(bank: u32) -> u32 {
    SMCA_STATUS_BASE + 0x10 * bank
}

fn fake(banks: u64) -> Fake {
    Fake(Arc::new(Mutex::new(State { cap: banks, ..State::default() })))
}

fn poller(f: &Fake, n: u8, interval: Duration) -> Result<McaPoller<Fake>, ZenError> {
    let lps: Vec<_> = (0..n).map(lp).collect();
    let apic = lps.iter().map(|l| (*l, u32::from(l.number) * 2)).collect();
    McaPoller::with_backend(f.clone(), lps, apic, interval)
}

fn set(f: &Fake, l: u8, msr: u32, v: u64) {
    f.0.lock().unwrap().msr.insert((lp(l), msr), v);
}

#[test]
fn mca_baseline_hit_is_preexisting() {
    let f = fake(4);
    set(&f, 0, st_msr(2), VAL | 0x11);
    let mut p = poller(&f, 2, Duration::ZERO).unwrap();
    assert_eq!(p.banks(), 4);
    assert_eq!(p.name(), "mca");
    let ev = p.poll();
    assert_eq!(ev.len(), 1);
    assert!(ev[0].preexisting && !ev[0].counts());
    assert_eq!((ev[0].bank, ev[0].origin, ev[0].apic_id), (Some(2), HwErrorOrigin::Mca, Some(0)));
    assert!(ev[0].detail.contains("(preexisting)"), "{}", ev[0].detail);
    assert!(p.poll().is_empty(), "unchanged raw must not repeat");
}

#[test]
fn mca_baseline_read_failure_is_error() {
    let f = fake(4);
    f.0.lock().unwrap().fail.insert(lp(1));
    assert!(poller(&f, 2, Duration::ZERO).is_err());
}

#[test]
fn mca_interval_gates_poll_but_not_finish() {
    let f = fake(4);
    let mut p = poller(&f, 1, Duration::from_secs(3600)).unwrap();
    set(&f, 0, st_msr(1), VAL | 0x22);
    assert!(p.poll().is_empty());
    let ev = p.finish();
    assert_eq!(ev.len(), 1);
    assert!(!ev[0].preexisting && ev[0].counts());
}

#[test]
fn mca_unchanged_then_new_raw() {
    let f = fake(4);
    set(&f, 0, st_msr(0), VAL | 5);
    let mut p = poller(&f, 1, Duration::ZERO).unwrap();
    assert_eq!(p.poll().len(), 1); // baseline
    assert!(p.poll().is_empty());
    set(&f, 0, st_msr(0), VAL | 6);
    let ev = p.poll();
    assert_eq!(ev.len(), 1);
    assert!(!ev[0].preexisting && ev[0].counts());
    assert_eq!(ev[0].severity, HwSeverity::Corrected);
}

#[test]
fn mca_cleared_then_reset_is_detected() {
    let f = fake(2);
    let mut p = poller(&f, 1, Duration::ZERO).unwrap();
    set(&f, 0, st_msr(0), VAL | 5);
    assert_eq!(p.poll().len(), 1);
    set(&f, 0, st_msr(0), 0);
    assert!(p.poll().is_empty());
    set(&f, 0, st_msr(0), VAL | 5);
    assert_eq!(p.poll().len(), 1);
}

#[test]
fn mca_same_raw_on_two_lps_dedupes() {
    let f = fake(4);
    let mut p = poller(&f, 2, Duration::ZERO).unwrap();
    set(&f, 0, st_msr(3), VAL | 9);
    set(&f, 1, st_msr(3), VAL | 9);
    let ev = p.poll();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].lp, Some(lp(0)));
    assert!(ev[0].detail.contains("seen on lps=[0:0, 0:1]"), "{}", ev[0].detail);
}

#[test]
fn mca_addr_misc_filled() {
    let f = fake(4);
    let mut p = poller(&f, 1, Duration::ZERO).unwrap();
    set(&f, 0, st_msr(1), VAL | ADDRV | MISCV | 3);
    set(&f, 0, st_msr(1) + 1, 0xDEAD_BEEF);
    set(&f, 0, st_msr(1) + 2, 0xCAFE);
    let ev = p.poll();
    assert_eq!(ev.len(), 1);
    assert_eq!((ev[0].mci_addr, ev[0].mci_misc), (Some(0xDEAD_BEEF), Some(0xCAFE)));
    set(&f, 0, st_msr(2), VAL | ADDRV | 4);
    set(&f, 0, st_msr(2) + 1, 0x10);
    let ev = p.poll();
    assert_eq!((ev[0].mci_addr, ev[0].mci_misc), (Some(0x10), None));
}

#[test]
fn mca_read_error_on_one_lp_skips_only_that_lp() {
    let f = fake(4);
    let mut p = poller(&f, 3, Duration::ZERO).unwrap();
    f.0.lock().unwrap().fail.insert(lp(1));
    set(&f, 0, st_msr(0), VAL | 1);
    set(&f, 1, st_msr(1), VAL | 2);
    set(&f, 2, st_msr(2), VAL | 3);
    let ev = p.poll();
    let banks: Vec<_> = ev.iter().filter_map(|e| e.bank).collect();
    assert_eq!(banks, [0, 2]);
}

#[test]
fn mca_zero_banks_is_error() {
    assert!(poller(&fake(0), 1, Duration::ZERO).is_err());
    assert!(McaPoller::with_backend(fake(4), Vec::new(), HashMap::new(), Duration::ZERO).is_err());
}

#[test]
fn mca_per_lp_bank_counts() {
    let f = fake(2);
    f.0.lock().unwrap().cap_lp.insert(lp(0), 8);
    set(&f, 0, st_msr(7), VAL | 1);
    set(&f, 1, st_msr(1), VAL | 2);
    let mut p = poller(&f, 2, Duration::ZERO).unwrap();
    assert_eq!(p.banks(), 8);
    let banks: Vec<_> = p.poll().iter().filter_map(|e| e.bank).collect();
    assert_eq!(banks, [7, 1]);
    // LP 1 has only 2 banks: a value at bank 7 there must never be read.
    set(&f, 1, st_msr(7), VAL | 3);
    assert!(p.poll().is_empty());
}

// ---- bank kinds (IPID) ----

const SYNDV: u64 = 1 << 53;
const UMC_IPID: u64 = 0x0000_0096_0015_0000;
const CORE_IPID: u64 = 0x0000_00B0_0000_0001;

fn ipid_msr(bank: u32) -> u32 {
    st_msr(bank) + SMCA_IPID_OFFSET
}

#[test]
fn decode_ipid_table() {
    let z = decode_ipid(0);
    assert_eq!((z.kind, z.hwid, z.mca_type, z.instance), (McaBankKind::Unknown, 0, 0, 0));
    let u = decode_ipid(UMC_IPID | (0x2u64 << 48));
    assert_eq!((u.kind, u.hwid, u.mca_type, u.instance), (McaBankKind::Umc, 0x096, 2, 0x0015_0000));
    assert_eq!(decode_ipid(CORE_IPID).kind, McaBankKind::Core);
    assert_eq!(decode_ipid(CORE_IPID).hwid, HWID_CORE);
    assert_eq!(decode_ipid(0x0000_002E_0000_0000).kind, McaBankKind::Other);
    assert_eq!(component_of_kind(McaBankKind::Umc), HwComponent::Memory);
    assert_eq!(component_of_kind(McaBankKind::Core), HwComponent::ProcessorCore);
    assert_eq!(component_of_kind(McaBankKind::Unknown), HwComponent::ProcessorCore);
    assert_eq!(component_of_kind(McaBankKind::Other), HwComponent::Northbridge);
}

#[test]
fn mca_kind_classifies_hits() {
    let f = fake(4);
    set(&f, 0, ipid_msr(1), UMC_IPID);
    set(&f, 0, ipid_msr(2), CORE_IPID);
    set(&f, 0, ipid_msr(3), 0x0000_002E_0000_0007);
    let mut p = poller(&f, 1, Duration::ZERO).unwrap();
    assert!(p.poll().is_empty());
    for b in 0..4 {
        set(&f, 0, st_msr(b), VAL | 0x11);
    }
    let ev = p.poll();
    assert_eq!(ev.len(), 4);
    assert_eq!((ev[0].component, ev[0].mca_ipid), (HwComponent::ProcessorCore, None));
    assert!(ev[0].detail.starts_with("MCA bank 0 status"), "{}", ev[0].detail);
    assert_eq!((ev[1].component, ev[1].mca_ipid), (HwComponent::Memory, Some(UMC_IPID)));
    assert!(ev[1].detail.contains("MCA bank 1 [UMC inst 0x00150000]"), "{}", ev[1].detail);
    assert!(ev[1].counts());
    assert_eq!((ev[2].component, ev[2].mca_ipid), (HwComponent::ProcessorCore, Some(CORE_IPID)));
    assert!(ev[2].detail.contains("MCA bank 2 [core] status"), "{}", ev[2].detail);
    assert_eq!(ev[3].component, HwComponent::Northbridge);
    assert!(ev[3].detail.contains("[hwid 0x02e]"), "{}", ev[3].detail);
}

#[test]
fn mca_baseline_umc_hit_is_memory_and_preexisting() {
    let f = fake(2);
    set(&f, 0, ipid_msr(1), UMC_IPID);
    set(&f, 0, st_msr(1), VAL | 0x11);
    let mut p = poller(&f, 1, Duration::ZERO).unwrap();
    let ev = p.poll();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].component, HwComponent::Memory);
    assert!(ev[0].preexisting && !ev[0].counts());
}

#[test]
fn mca_synd_read_only_when_syndv() {
    let f = fake(3);
    let mut p = poller(&f, 1, Duration::ZERO).unwrap();
    set(&f, 0, st_msr(1), VAL | SYNDV | 3);
    set(&f, 0, st_msr(1) + SMCA_SYND_OFFSET, 0xABCD);
    set(&f, 0, st_msr(2), VAL | ADDRV | 4);
    set(&f, 0, st_msr(2) + SMCA_SYND_OFFSET, 0x1234);
    set(&f, 0, st_msr(2) + 1, 0x10);
    let ev = p.poll();
    assert_eq!(ev.len(), 2);
    assert_eq!((ev[0].mci_synd, ev[0].mci_addr), (Some(0xABCD), None));
    assert_eq!((ev[1].mci_synd, ev[1].mci_addr), (None, Some(0x10)));
}

#[test]
fn mca_ipid_read_failure_is_not_fatal() {
    let f = fake(2);
    for l in 0..2 {
        set(&f, l, ipid_msr(1), UMC_IPID);
    }
    f.0.lock().unwrap().fail_msr.insert((lp(1), ipid_msr(0)));
    let mut p = poller(&f, 2, Duration::ZERO).unwrap();
    assert!(p.bank_kinds().get(lp(1), 1).is_none() && p.bank_kinds().get(lp(0), 1).is_some());
    assert!(p.poll().is_empty());
    set(&f, 0, st_msr(1), VAL | 1);
    set(&f, 1, st_msr(1), VAL | 2);
    let ev = p.poll();
    assert_eq!(ev.len(), 2);
    assert_eq!(ev[0].component, HwComponent::Memory);
    assert_eq!((ev[1].component, ev[1].mca_ipid), (HwComponent::ProcessorCore, None));
}

fn kinds_of(f: &Fake, n: u8) -> BankKinds {
    poller(f, n, Duration::ZERO).unwrap().bank_kinds()
}

fn whea_ev(id: u32, lp: Option<LogicalProcessor>, bank: Option<u32>) -> HwError {
    let mut e = parse_event_xml(&event(id, 3, "")).unwrap();
    (e.lp, e.bank) = (lp, bank);
    e
}

#[test]
fn whea_apply_bank_kind() {
    let f = fake(3);
    for l in 0..2 {
        set(&f, l, ipid_msr(1), UMC_IPID);
        set(&f, l, ipid_msr(2), CORE_IPID);
    }
    let kinds = kinds_of(&f, 2);
    let mut e = whea_ev(19, Some(lp(0)), Some(1));
    apply_bank_kind(&mut e, &kinds);
    assert_eq!((e.component, e.mca_ipid), (HwComponent::Memory, Some(UMC_IPID)));
    assert!(e.detail.ends_with(" [UMC]") && e.counts());
    let mut e = whea_ev(19, Some(lp(0)), Some(2));
    apply_bank_kind(&mut e, &kinds);
    assert_eq!((e.component, e.mca_ipid), (HwComponent::ProcessorCore, None));
    let mut e = whea_ev(47, Some(lp(0)), Some(1));
    apply_bank_kind(&mut e, &kinds);
    assert_eq!(e.mca_ipid, None);
    // Fallback: no LP, all LPs agree on bank 1.
    let mut e = whea_ev(18, None, Some(1));
    apply_bank_kind(&mut e, &kinds);
    assert_eq!(e.component, HwComponent::Memory);
    // LP beyond the map (fewer banks there): fallback too.
    let mut e = whea_ev(18, Some(lp(9)), Some(1));
    apply_bank_kind(&mut e, &kinds);
    assert_eq!(e.component, HwComponent::Memory);
    // Bank None: untouched.
    let mut e = whea_ev(19, Some(lp(0)), None);
    apply_bank_kind(&mut e, &kinds);
    assert_eq!(e.component, HwComponent::ProcessorCore);
    // Entries disagree on bank 2: untouched.
    set(&f, 1, ipid_msr(2), UMC_IPID);
    let kinds = kinds_of(&f, 2);
    assert!(kinds.bank_kind(2).is_none());
    let mut e = whea_ev(19, None, Some(2));
    apply_bank_kind(&mut e, &kinds);
    assert_eq!(e.component, HwComponent::ProcessorCore);
    let mut e = whea_ev(19, None, Some(1));
    apply_bank_kind(&mut e, &BankKinds::default());
    assert_eq!(e.component, HwComponent::ProcessorCore);
    // Exact (lp, bank) entry is Unknown (raw 0) while the other LPs agree on Umc: fallback applies.
    let f = fake(3);
    for l in 1..3 {
        set(&f, l, ipid_msr(1), UMC_IPID);
    }
    let kinds = kinds_of(&f, 3);
    assert_eq!(kinds.get(lp(0), 1).map(|i| i.raw), Some(0));
    let mut e = whea_ev(19, Some(lp(0)), Some(1));
    apply_bank_kind(&mut e, &kinds);
    assert_eq!(e.component, HwComponent::Memory);
}

#[test]
fn mca_status_text_rows() {
    assert_eq!(mca_status_text(32, 0, false), "on (32 banks)");
    assert_eq!(mca_status_text(32, 16, false), "on (32 banks, 16 memory)");
    assert_eq!(mca_status_text(32, 0, true), "on (32 banks; virtualized: hypervisor present, likely blind)");
    assert_eq!(mca_status_text(32, 16, true), "on (32 banks, 16 memory; virtualized: hypervisor present, likely blind)");
}

#[test]
fn mca_virtualized_name() {
    let f = fake(4);
    let mut p = poller(&f, 2, Duration::ZERO).unwrap();
    assert!(!p.virtualized());
    assert_eq!(p.name(), "mca");
    p.set_virtualized(true);
    assert!(p.virtualized());
    assert_eq!(p.name(), "mca (virtualized)");
}

#[test]
fn bank_kinds_summary_collapses_lps() {
    let f = fake(2);
    for l in 0..2 {
        set(&f, l, ipid_msr(0), CORE_IPID);
    }
    set(&f, 0, ipid_msr(1), UMC_IPID);
    set(&f, 1, ipid_msr(1), UMC_IPID | 1);
    let kinds = kinds_of(&f, 2);
    assert!(!kinds.is_empty());
    let s = kinds.summary();
    assert_eq!(s.len(), 3);
    assert_eq!((s[0].0, s[0].1.raw, s[0].2.clone()), (0, CORE_IPID, vec![lp(0), lp(1)]));
    assert_eq!((s[1].0, s[1].1.raw, s[1].2.clone()), (1, UMC_IPID, vec![lp(0)]));
    assert_eq!((s[2].0, s[2].1.raw, s[2].2.clone()), (1, UMC_IPID | 1, vec![lp(1)]));
}
