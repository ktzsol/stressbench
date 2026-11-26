//! SPD device detection and paged reads, generic over the SMBus master.
//!
//! Safety rules enforced here (and by `bus::write_allowed`): the only writes are SPD5118 MR11 page selects to
//! addresses identified as SPD5118, and EE1004 page-0/page-1 selects (send-byte 0 to 0x36/0x37). The page readback
//! decides, never the write result, and every path restores page 0.
use super::bus::{EE1004_SPA0, EE1004_SPA1, SPD_ADDRS, SPD5118_MR11, SmbusBus, XferError};

/// Kind of SPD device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum SpdKind {
    /// DDR5 SPD hub (SPD5118), 1024 bytes in 8 pages.
    Ddr5Spd5118,
    /// DDR4 EE1004, 512 bytes in 2 pages.
    Ddr4Ee1004,
}

/// One DIMM's raw SPD image.
#[derive(Debug, Clone, serde::Serialize)]
pub struct DimmRead {
    /// 7-bit SMBus address.
    pub addr: u8,
    /// Device kind.
    pub kind: SpdKind,
    /// Raw image: 1024 bytes (DDR5) or 512 bytes (DDR4); shorter when page select was blocked.
    pub raw: Vec<u8>,
    /// Human notes, e.g. "page select blocked by controller; only page 0 read".
    pub notes: Vec<String>,
}

/// Result of scanning the bus.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ScanResult {
    /// Decoded-able DIMM images.
    pub dimms: Vec<DimmRead>,
    /// Addresses that ACKed but were not identified.
    pub unidentified: Vec<(u8, String)>,
    /// Per-DIMM failures after identification.
    pub errors: Vec<(u8, String)>,
    /// Every failed MR0 probe in 0x50..=0x57: (addr, PawnIO HRESULT if any).
    pub probe_failures: Vec<(u8, Option<u32>)>,
}

/// What SMBIOS Type 17 says is installed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Generation {
    /// DDR5 / LPDDR5.
    Ddr5,
    /// DDR4 / LPDDR4.
    Ddr4,
    /// None or mixed.
    Unknown,
}

fn read_regs<B: SmbusBus>(bus: &mut B, addr: u8, lo: u8, hi: u8, out: &mut Vec<u8>) -> Result<(), XferError> {
    for reg in lo..=hi {
        out.push(bus.read_byte_data(addr, reg)?);
    }
    Ok(())
}

fn unknown_reason(mr0: u8, mr1: u8, smbios: Generation) -> String {
    if (mr0, mr1) == (0, 0) {
        "no SPD5118 signature (maybe left on a non-zero page by another tool; reboot and retry)".into()
    } else if smbios == Generation::Ddr5 {
        "not an SPD5118 although SMBIOS reports DDR5".into()
    } else {
        format!("unknown device, bytes 0-1 = {mr0:02x} {mr1:02x}")
    }
}

/// Scan 0x50..=0x57 and read every identified DIMM. See the module docs for the safety rules.
pub fn scan<B: SmbusBus>(bus: &mut B, smbios: Generation) -> ScanResult {
    let mut res = ScanResult { dimms: Vec::new(), unidentified: Vec::new(), errors: Vec::new(), probe_failures: Vec::new() };
    let mut responders: Vec<(u8, u8, u8)> = Vec::new();
    for a in SPD_ADDRS {
        let mr0 = match bus.read_byte_data(a, 0x00) {
            Ok(v) => v,
            Err(e) => {
                res.probe_failures.push((a, e.code));
                continue;
            }
        };
        match bus.read_byte_data(a, 0x01) {
            Ok(mr1) => responders.push((a, mr0, mr1)),
            Err(e) => res.unidentified.push((a, e.to_string())),
        }
    }
    let is5118 = |r: &&(u8, u8, u8)| (r.1, r.2) == (0x51, 0x18);
    let spd5118: Vec<u8> = responders.iter().filter(is5118).map(|r| r.0).collect();
    let others: Vec<(u8, u8, u8)> = responders.iter().filter(|r| !is5118(r)).copied().collect();

    if !spd5118.is_empty() {
        // The bus is DDR5: 0x36/0x37 are never touched.
        for a in spd5118 {
            if smbios == Generation::Ddr4 {
                res.unidentified.push((a, "SPD5118 signature although SMBIOS reports DDR4; not touched".into()));
            } else {
                read_ddr5(bus, a, &mut res);
            }
        }
        for (a, mr0, mr1) in others {
            res.unidentified.push((a, unknown_reason(mr0, mr1, Generation::Unknown)));
        }
    } else if smbios == Generation::Ddr5 {
        for (a, mr0, mr1) in others {
            res.unidentified.push((a, unknown_reason(mr0, mr1, smbios)));
        }
    } else if !others.is_empty() {
        read_ddr4(bus, &others, smbios, &mut res);
    }
    res.dimms.sort_by_key(|d| d.addr);
    res.unidentified.sort_by_key(|u| u.0);
    res.errors.sort_by_key(|e| e.0);
    res
}

/// Read MR11 back; if the page is not 0, write 0 and read back again.
fn restore_page0<B: SmbusBus>(bus: &mut B, addr: u8) -> Result<(), String> {
    if let Ok(v) = bus.read_byte_data(addr, SPD5118_MR11)
        && v & 0x07 == 0
    {
        return Ok(());
    }
    let _ = bus.write_byte_data(addr, SPD5118_MR11, 0);
    match bus.read_byte_data(addr, SPD5118_MR11) {
        Ok(v) if v & 0x07 == 0 => Ok(()),
        Ok(v) => Err(format!("page restore failed: MR11 = {v:#04x}; power-cycle to reset")),
        Err(e) => Err(format!("page restore failed: {e}; power-cycle to reset")),
    }
}

fn read_ddr5<B: SmbusBus>(bus: &mut B, addr: u8, res: &mut ScanResult) {
    let mr11 = match bus.read_byte_data(addr, SPD5118_MR11) {
        Ok(v) => v,
        Err(e) => {
            res.errors.push((addr, e.to_string()));
            return;
        }
    };
    if mr11 & 0x08 != 0 {
        res.errors.push((addr, "2-byte addressing mode active; not supported".into()));
        return;
    }
    let mut cur = mr11 & 0x07;
    let mut raw = Vec::with_capacity(1024);
    let mut notes = Vec::new();
    let mut failure: Option<String> = None;
    for page in 0..8u8 {
        if cur != page {
            // The write result is ignored: the readback below decides.
            let _ = bus.write_byte_data(addr, SPD5118_MR11, page);
        }
        match bus.read_byte_data(addr, SPD5118_MR11) {
            Ok(v) => cur = v & 0x07,
            Err(e) => {
                failure = Some(e.to_string());
                break;
            }
        }
        if cur != page {
            let why = "page select blocked by controller (SPD write protection?)";
            if page == 0 {
                failure = Some(format!("{why}; page 0 not selectable"));
            } else {
                notes.push(format!("{why}; only pages 0..={} read", page - 1));
            }
            break;
        }
        if let Err(e) = read_regs(bus, addr, 0x80, 0xFF, &mut raw) {
            failure = Some(e.to_string());
            break;
        }
    }
    let restored = restore_page0(bus, addr);
    if let Some(f) = failure {
        res.errors.push((addr, f));
    } else {
        res.dimms.push(DimmRead { addr, kind: SpdKind::Ddr5Spd5118, raw, notes });
    }
    if let Err(m) = restored {
        res.errors.push((addr, m));
    }
}

fn ee_page0_acks<B: SmbusBus>(bus: &mut B) -> bool {
    bus.read_byte(EE1004_SPA0).is_ok()
}

fn read_ddr4<B: SmbusBus>(bus: &mut B, responders: &[(u8, u8, u8)], smbios: Generation, res: &mut ScanResult) {
    if !ee_page0_acks(bus) {
        let _ = bus.write_byte(EE1004_SPA0, 0);
        if !ee_page0_acks(bus) {
            for r in responders {
                res.unidentified.push((r.0, "EE1004 page select not acknowledged".into()));
            }
            return;
        }
    }
    let mut ddr4 = Vec::new();
    for &(a, mr0, mr1) in responders {
        match bus.read_byte_data(a, 2) {
            Ok(0x0C) => ddr4.push(a),
            Ok(_) => res.unidentified.push((a, unknown_reason(mr0, mr1, smbios))),
            Err(e) => res.unidentified.push((a, e.to_string())),
        }
    }
    for a in ddr4 {
        read_ee1004(bus, a, res);
    }
}

fn read_ee1004<B: SmbusBus>(bus: &mut B, addr: u8, res: &mut ScanResult) {
    let mut raw = Vec::with_capacity(512);
    let mut notes = Vec::new();
    let mut ok = true;
    if let Err(e) = read_regs(bus, addr, 0, 255, &mut raw) {
        res.errors.push((addr, e.to_string()));
        ok = false;
    }
    if ok {
        // A NACK on the select itself is tolerated; the page-0 probe decides (page 1 => 0x36 stops ACKing).
        let _ = bus.write_byte(EE1004_SPA1, 0);
        if bus.read_byte(EE1004_SPA0).is_err() {
            if let Err(e) = read_regs(bus, addr, 0, 255, &mut raw) {
                res.errors.push((addr, e.to_string()));
                ok = false;
            }
        } else {
            notes.push("page 1 select blocked; only 256 bytes".into());
        }
    }
    let _ = bus.write_byte(EE1004_SPA0, 0);
    if !ee_page0_acks(bus) {
        res.errors.push((addr, "page 0 restore not confirmed".into()));
    }
    if ok {
        res.dimms.push(DimmRead { addr, kind: SpdKind::Ddr4Ee1004, raw, notes });
    }
}

#[cfg(test)]
mod tests {
    use super::super::bus::{WriteKind, write_allowed};
    use super::*;
    use std::collections::BTreeMap;

    #[derive(Clone, Copy, PartialEq)]
    enum Block {
        No,
        Err,
        Ignore,
    }

    enum Dev {
        D5 { page: u8, nvm: Vec<u8>, block: Block, fail_read_at: Option<(u8, u8)>, mr11_extra: u8 },
        D4 { nvm: Vec<u8> },
        Unknown { b0: u8, b1: u8 },
        Mr0Only,
    }

    struct FakeBus {
        devs: BTreeMap<u8, Dev>,
        ee_page: u8,
        block_ee1: bool,
        writes: Vec<(u8, WriteKind)>,
        touched: Vec<u8>,
    }

    fn d5_image(seed: u8) -> Vec<u8> {
        (0..1024usize).map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed)).collect()
    }
    fn d4_image(seed: u8) -> Vec<u8> {
        let mut v: Vec<u8> = (0..512usize).map(|i| (i as u8).wrapping_mul(5).wrapping_add(seed)).collect();
        v[2] = 0x0C;
        v
    }
    fn d5(seed: u8) -> Dev {
        Dev::D5 { page: 0, nvm: d5_image(seed), block: Block::No, fail_read_at: None, mr11_extra: 0 }
    }

    impl FakeBus {
        fn new(devs: Vec<(u8, Dev)>) -> FakeBus {
            FakeBus { devs: devs.into_iter().collect(), ee_page: 0, block_ee1: false, writes: Vec::new(), touched: Vec::new() }
        }
        fn has_d4(&self) -> bool {
            self.devs.values().any(|d| matches!(d, Dev::D4 { .. }))
        }
        fn nack(what: &'static str, addr: u8) -> XferError {
            XferError { what, addr, code: Some(0x8007_0000) }
        }
        fn record(&mut self, addr: u8, w: WriteKind) {
            assert!(write_allowed(&w), "disallowed write reached the bus: {w:?}");
            self.writes.push((addr, w));
        }
    }

    impl SmbusBus for FakeBus {
        fn read_byte_data(&mut self, addr: u8, reg: u8) -> Result<u8, XferError> {
            self.touched.push(addr);
            let ee_page = self.ee_page;
            match self.devs.get(&addr) {
                None => Err(Self::nack("read", addr)),
                Some(Dev::Mr0Only) => {
                    if reg == 0 {
                        Ok(0x23)
                    } else {
                        Err(Self::nack("read", addr))
                    }
                }
                Some(Dev::Unknown { b0, b1 }) => Ok(match reg {
                    0 => *b0,
                    1 => *b1,
                    _ => 0xFF,
                }),
                Some(Dev::D4 { nvm }) => Ok(nvm[usize::from(ee_page) * 256 + usize::from(reg)]),
                Some(Dev::D5 { page, nvm, fail_read_at, mr11_extra, .. }) => match reg {
                    0 => Ok(0x51),
                    1 => Ok(0x18),
                    0x0B => Ok(*page | *mr11_extra),
                    0x80..=0xFF => {
                        if *fail_read_at == Some((*page, reg)) {
                            Err(Self::nack("read", addr))
                        } else {
                            Ok(nvm[usize::from(*page) * 128 + usize::from(reg - 0x80)])
                        }
                    }
                    _ => Ok(0),
                },
            }
        }

        fn read_byte(&mut self, addr: u8) -> Result<u8, XferError> {
            self.touched.push(addr);
            if addr == EE1004_SPA0 && self.has_d4() && self.ee_page == 0 {
                Ok(0)
            } else {
                Err(Self::nack("receive byte", addr))
            }
        }

        fn write_byte_data(&mut self, addr: u8, reg: u8, val: u8) -> Result<(), XferError> {
            self.touched.push(addr);
            self.record(addr, WriteKind::ByteData { addr, reg, val });
            match self.devs.get_mut(&addr) {
                Some(Dev::D5 { page, block, .. }) => match block {
                    Block::No => {
                        *page = val & 7;
                        Ok(())
                    }
                    Block::Err => Err(Self::nack("write", addr)),
                    Block::Ignore => Ok(()),
                },
                Some(Dev::Mr0Only) | None => Err(Self::nack("write", addr)),
                Some(_) => Ok(()),
            }
        }

        fn write_byte(&mut self, addr: u8, val: u8) -> Result<(), XferError> {
            self.touched.push(addr);
            self.record(addr, WriteKind::Byte { addr, val });
            if !self.has_d4() {
                return Err(Self::nack("send byte", addr));
            }
            match addr {
                EE1004_SPA0 => self.ee_page = 0,
                EE1004_SPA1 => {
                    if !self.block_ee1 {
                        self.ee_page = 1;
                    }
                }
                _ => return Err(Self::nack("send byte", addr)),
            }
            Ok(())
        }
    }

    fn only_mr11(b: &FakeBus) -> bool {
        b.writes.iter().all(|(_, w)| matches!(w, WriteKind::ByteData { reg: 0x0B, .. }))
    }
    fn d5_page(b: &FakeBus, a: u8) -> u8 {
        match b.devs.get(&a) {
            Some(Dev::D5 { page, .. }) => *page,
            _ => 99,
        }
    }

    #[test]
    fn a_two_ddr5() {
        let mut bus = FakeBus::new(vec![(0x50, d5(1)), (0x52, d5(2))]);
        let r = scan(&mut bus, Generation::Unknown);
        assert_eq!(r.dimms.len(), 2);
        assert_eq!(r.dimms[0].addr, 0x50);
        assert_eq!(r.dimms[0].raw, d5_image(1));
        assert_eq!(r.dimms[1].raw, d5_image(2));
        assert!(r.errors.is_empty() && r.unidentified.is_empty());
        assert_eq!(r.probe_failures.len(), 6);
        assert_eq!((d5_page(&bus, 0x50), d5_page(&bus, 0x52)), (0, 0));
        assert!(only_mr11(&bus) && !bus.writes.is_empty());
        assert!(!bus.touched.iter().any(|a| *a == 0x36 || *a == 0x37));
    }

    #[test]
    fn b_ddr5_blocked_writes() {
        let dev = Dev::D5 { page: 0, nvm: d5_image(1), block: Block::Err, fail_read_at: None, mr11_extra: 0 };
        let mut bus = FakeBus::new(vec![(0x50, dev)]);
        let r = scan(&mut bus, Generation::Unknown);
        assert_eq!(r.dimms.len(), 1);
        assert_eq!(r.dimms[0].raw, d5_image(1)[..128]);
        assert!(r.dimms[0].notes[0].contains("page select blocked"));
        assert!(r.errors.is_empty());
        assert_eq!(d5_page(&bus, 0x50), 0);
    }

    #[test]
    fn c_ddr5_read_failure_restores() {
        let dev = Dev::D5 { page: 0, nvm: d5_image(1), block: Block::No, fail_read_at: Some((3, 0x90)), mr11_extra: 0 };
        let mut bus = FakeBus::new(vec![(0x50, dev)]);
        let r = scan(&mut bus, Generation::Unknown);
        assert!(r.dimms.is_empty());
        assert_eq!(r.errors.len(), 1);
        assert_eq!(d5_page(&bus, 0x50), 0);
        assert!(only_mr11(&bus));
    }

    #[test]
    fn d_zero_signature_unidentified() {
        let mut bus = FakeBus::new(vec![(0x50, Dev::Unknown { b0: 0, b1: 0 })]);
        let r = scan(&mut bus, Generation::Ddr5);
        assert!(r.dimms.is_empty());
        assert_eq!(r.unidentified.len(), 1);
        assert!(r.unidentified[0].1.contains("no SPD5118 signature"));
        assert!(bus.writes.is_empty());
    }

    #[test]
    fn e_ddr5_plus_unknown() {
        let mut bus = FakeBus::new(vec![(0x50, d5(1)), (0x51, Dev::Unknown { b0: 0x12, b1: 0x34 })]);
        let r = scan(&mut bus, Generation::Unknown);
        assert_eq!(r.dimms.len(), 1);
        assert_eq!(r.unidentified.len(), 1);
        assert!(r.unidentified[0].1.contains("12 34"));
        assert!(bus.writes.iter().all(|(a, _)| *a == 0x50));
        assert!(!bus.touched.iter().any(|a| *a == 0x36 || *a == 0x37));
    }

    #[test]
    fn f_two_ddr4_start_on_page1() {
        let mut bus = FakeBus::new(vec![(0x50, Dev::D4 { nvm: d4_image(1) }), (0x51, Dev::D4 { nvm: d4_image(2) })]);
        bus.ee_page = 1;
        let r = scan(&mut bus, Generation::Unknown);
        assert_eq!(r.dimms.len(), 2, "{r:?}");
        assert_eq!(r.dimms[0].raw, d4_image(1));
        assert_eq!(r.dimms[1].raw, d4_image(2));
        assert_eq!(bus.ee_page, 0);
        assert!(bus.writes.iter().all(|(_, w)| matches!(w, WriteKind::Byte { .. })));
    }

    #[test]
    fn g_ddr4_page1_blocked() {
        let mut bus = FakeBus::new(vec![(0x50, Dev::D4 { nvm: d4_image(1) })]);
        bus.block_ee1 = true;
        let r = scan(&mut bus, Generation::Ddr4);
        assert_eq!(r.dimms.len(), 1);
        assert_eq!(r.dimms[0].raw.len(), 256);
        assert!(r.dimms[0].notes[0].contains("page 1 select blocked"));
        assert!(r.errors.is_empty());
        assert_eq!(bus.ee_page, 0);
    }

    #[test]
    fn h_two_byte_addressing() {
        let dev = Dev::D5 { page: 0, nvm: d5_image(1), block: Block::No, fail_read_at: None, mr11_extra: 0x08 };
        let mut bus = FakeBus::new(vec![(0x50, dev)]);
        let r = scan(&mut bus, Generation::Unknown);
        assert!(r.dimms.is_empty());
        assert_eq!(r.errors.len(), 1);
        assert!(bus.writes.is_empty());
    }

    #[test]
    fn i_smbios_ddr5_garbled_never_touches_ee1004() {
        let mut bus = FakeBus::new(vec![
            (0x50, Dev::D4 { nvm: d4_image(1) }),
            (0x51, Dev::Unknown { b0: 0x12, b1: 0x34 }),
            (0x52, Dev::Unknown { b0: 0, b1: 0 }),
        ]);
        let r = scan(&mut bus, Generation::Ddr5);
        assert!(r.dimms.is_empty());
        assert_eq!(r.unidentified.len(), 3);
        assert!(bus.writes.is_empty());
        assert!(!bus.touched.iter().any(|a| *a == 0x36 || *a == 0x37));
    }

    #[test]
    fn j_smbios_ddr4_with_spd5118_signature() {
        let mut bus = FakeBus::new(vec![(0x50, d5(1)), (0x51, d5(2))]);
        let r = scan(&mut bus, Generation::Ddr4);
        assert!(r.dimms.is_empty());
        assert_eq!(r.unidentified.len(), 2);
        assert!(bus.writes.is_empty());
        assert!(!bus.touched.iter().any(|a| *a == 0x36 || *a == 0x37));
    }

    #[test]
    fn k_blocked_writes_page0_only() {
        for block in [Block::Err, Block::Ignore] {
            let dev = Dev::D5 { page: 0, nvm: d5_image(1), block, fail_read_at: None, mr11_extra: 0 };
            let mut bus = FakeBus::new(vec![(0x50, dev)]);
            let r = scan(&mut bus, Generation::Unknown);
            assert_eq!(r.dimms.len(), 1);
            assert_eq!(r.dimms[0].raw.len(), 128);
            assert!(!r.dimms[0].notes.is_empty());
            assert!(r.errors.is_empty());
        }
    }

    #[test]
    fn l_all_probes_fail() {
        let mut bus = FakeBus::new(vec![]);
        let r = scan(&mut bus, Generation::Unknown);
        assert_eq!(r.probe_failures.len(), 8);
        assert!(r.probe_failures.iter().all(|p| p.1 == Some(0x8007_0000)));
        assert!(r.dimms.is_empty() && bus.writes.is_empty());
        assert!(!bus.touched.iter().any(|a| *a == 0x36 || *a == 0x37));
    }

    #[test]
    fn m_mr0_ack_without_mr1_no_ee1004_select() {
        for generation in [Generation::Unknown, Generation::Ddr4] {
            let mut bus = FakeBus::new(vec![(0x50, Dev::Mr0Only)]);
            let r = scan(&mut bus, generation);
            assert!(r.dimms.is_empty());
            assert!(r.unidentified.len() == 1 && r.unidentified[0].0 == 0x50);
            assert!(bus.writes.is_empty());
            assert!(!bus.touched.iter().any(|a| *a == 0x36 || *a == 0x37));
        }
    }
}
