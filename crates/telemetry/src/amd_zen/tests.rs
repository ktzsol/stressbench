use super::*;
use std::collections::VecDeque;

type MsrScript = VecDeque<Result<(Vec<u64>, Instant), ZenError>>;

type SmnQueue = VecDeque<Result<u32, ZenError>>;

/// Address-keyed SMN scripts. `push_back`/`clear`/`from` act on the Tctl address so Tctl-only tests stay terse.
#[derive(Default)]
struct SmnScript(std::collections::HashMap<u32, SmnQueue>);

impl SmnScript {
    fn from<const N: usize>(items: [Result<u32, ZenError>; N]) -> Self {
        let mut s = Self::default();
        s.0.insert(SMN_THM_TCON_CUR_TMP, VecDeque::from(items));
        s
    }
    fn push_back(&mut self, v: Result<u32, ZenError>) {
        self.at(SMN_THM_TCON_CUR_TMP).push_back(v);
    }
    fn clear(&mut self) {
        self.at(SMN_THM_TCON_CUR_TMP).clear();
    }
    fn at(&mut self, addr: u32) -> &mut SmnQueue {
        self.0.entry(addr).or_default()
    }
}

struct FakeBackend {
    msr: MsrScript,
    smn: SmnScript,
}

impl ZenBackend for FakeBackend {
    fn read_msrs_on(&mut self, _lp: LogicalProcessor, msrs: &[u32], out: &mut [u64]) -> Result<Instant, ZenError> {
        match self.msr.pop_front() {
            Some(Ok((v, t))) => {
                assert_eq!(v.len(), msrs.len());
                assert_eq!(out.len(), msrs.len());
                out.copy_from_slice(&v);
                Ok(t)
            }
            Some(Err(e)) => Err(e),
            None => Err(ZenError::Probe("script exhausted".into())),
        }
    }
    fn read_smn(&mut self, addr: u32) -> Result<u32, ZenError> {
        self.smn.at(addr).pop_front().unwrap_or(Err(ZenError::Probe("smn exhausted".into())))
    }
}

const UNIT_REG: u64 = 0x000A_1003;
const PSTATE: u64 = (1 << 63) | 860;
const TCTL_RAW: u32 = 0x258 << 21;

fn lp(n: u8) -> LogicalProcessor {
    LogicalProcessor { group: 0, number: n }
}

fn ms(base: Instant, k: u64) -> Instant {
    base + Duration::from_millis(k)
}

fn fake(base: Instant, pstate: u64) -> FakeBackend {
    let mut msr = MsrScript::new();
    msr.push_back(Ok((vec![UNIT_REG, pstate], base)));
    msr.push_back(Err(ZenError::Probe("no hw pstate".into())));
    FakeBackend { msr, smn: SmnScript::from([Ok(TCTL_RAW)]) }
}

fn fake_hwps(base: Instant, pstate: u64, hwps_probe: u64) -> FakeBackend {
    let mut msr = MsrScript::new();
    msr.push_back(Ok((vec![UNIT_REG, pstate], base)));
    msr.push_back(Ok((vec![hwps_probe], base)));
    FakeBackend { msr, smn: SmnScript::from([Ok(TCTL_RAW)]) }
}

const HWPS: u64 = (225 << 14) | 1030;

fn core0h(t: Instant, mperf: u64, aperf: u64, e: u64, hwps: u64, pkg: u64) -> Result<(Vec<u64>, Instant), ZenError> {
    Ok((vec![mperf, aperf, e, hwps, pkg], t))
}

fn core1h(t: Instant, mperf: u64, aperf: u64, e: u64, hwps: u64) -> Result<(Vec<u64>, Instant), ZenError> {
    Ok((vec![mperf, aperf, e, hwps], t))
}

fn two_cores() -> Vec<(u32, LogicalProcessor)> {
    vec![(0, lp(0)), (1, lp(2))]
}

fn core0(t: Instant, mperf: u64, aperf: u64, e: u64, pkg: u64) -> Result<(Vec<u64>, Instant), ZenError> {
    Ok((vec![mperf, aperf, e, pkg], t))
}

fn core1(t: Instant, mperf: u64, aperf: u64, e: u64) -> Result<(Vec<u64>, Instant), ZenError> {
    Ok((vec![mperf, aperf, e], t))
}

fn find(r: &[Reading], id: &str) -> Option<f64> {
    r.iter().find(|x| x.channel == id).map(|x| x.value)
}

#[test]
fn first_sample_only_tctl_and_sample_ms() {
    let base = Instant::now();
    let mut b = fake(base, PSTATE);
    b.msr.push_back(core0(ms(base, 0), 1, 1, 0, 0));
    b.msr.push_back(core1(ms(base, 0), 1, 1, 0));
    b.smn.push_back(Ok(TCTL_RAW));
    let mut p = AmdZenProvider::with_backend(b, 0x1A, 0x44, two_cores()).unwrap();
    let r = p.sample();
    let mut ids: Vec<&str> = r.iter().map(|x| x.channel.as_str()).collect();
    ids.sort_unstable();
    assert_eq!(ids, ["amd.sample_ms", "amd.tctl"]);
    assert_eq!(find(&r, "amd.tctl"), Some(75.0));
}

#[test]
fn second_sample_rates() {
    let base = Instant::now();
    let mut b = fake(base, PSTATE);
    b.msr.push_back(core0(ms(base, 0), 1000, 2000, 0xFFFF_0000, 0xFFFF_0000));
    b.msr.push_back(core1(ms(base, 0), 1000, 2000, 0xFFFF_0000));
    b.msr.push_back(core0(ms(base, 500), 1000 + 2_150_000_000, 2000 + 2_500_000_000, 0x0000_F000, 0x0000_F000));
    b.msr.push_back(core1(ms(base, 500), 1000 + 2_150_000_000, 2000 + 2_500_000_000, 0x0000_F000));
    b.smn.push_back(Ok(TCTL_RAW));
    b.smn.push_back(Ok(TCTL_RAW));
    let mut p = AmdZenProvider::with_backend(b, 0x1A, 0x44, two_cores()).unwrap();
    assert_eq!(p.info().p0_mhz, Some(4300.0));
    p.sample();
    let r = p.sample();
    let eps = 1e-6;
    for c in ["amd.core0", "amd.core1"] {
        assert!((find(&r, &format!("{c}_eff_clock")).unwrap() - 5000.0).abs() < eps);
        assert!((find(&r, &format!("{c}_active_clock")).unwrap() - 5000.0).abs() < eps);
        assert!((find(&r, &format!("{c}_power")).unwrap() - 3.875).abs() < eps);
    }
    assert!((find(&r, "amd.package_power").unwrap() - 3.875).abs() < eps);
    assert!(find(&r, "amd.sample_ms").is_some());
}

#[test]
fn per_core_error_rebaselines() {
    let base = Instant::now();
    let mut b = fake(base, PSTATE);
    // sample 1
    b.msr.push_back(core0(ms(base, 0), 0, 0, 0, 0));
    b.msr.push_back(core1(ms(base, 0), 0, 0, 0));
    // sample 2: core 1 fails
    b.msr.push_back(core0(ms(base, 500), 1_000_000, 1_000_000, 0, 0));
    b.msr.push_back(Err(ZenError::Probe("boom".into())));
    // sample 3
    b.msr.push_back(core0(ms(base, 1000), 2_000_000, 2_000_000, 0, 0));
    b.msr.push_back(core1(ms(base, 1000), 2_000_000, 2_000_000, 0));
    // sample 4
    b.msr.push_back(core0(ms(base, 1500), 3_000_000, 3_000_000, 0, 0));
    b.msr.push_back(core1(ms(base, 1500), 3_000_000, 3_000_000, 0));
    for _ in 0..4 {
        b.smn.push_back(Ok(TCTL_RAW));
    }
    let mut p = AmdZenProvider::with_backend(b, 0x1A, 0x44, two_cores()).unwrap();
    p.sample();
    let r2 = p.sample();
    assert!(find(&r2, "amd.core0_eff_clock").is_some());
    assert!(find(&r2, "amd.core1_eff_clock").is_none());
    let r3 = p.sample();
    assert!(find(&r3, "amd.core0_eff_clock").is_some());
    assert!(find(&r3, "amd.core1_eff_clock").is_none());
    let r4 = p.sample();
    assert!(find(&r4, "amd.core1_eff_clock").is_some());
}

#[test]
fn no_pstate_means_no_active_clock() {
    let base = Instant::now();
    let mut b = fake(base, 0);
    b.msr.push_back(core0(ms(base, 0), 0, 0, 0, 0));
    b.msr.push_back(core1(ms(base, 0), 0, 0, 0));
    b.msr.push_back(core0(ms(base, 500), 1000, 1000, 0, 0));
    b.msr.push_back(core1(ms(base, 500), 1000, 1000, 0));
    b.smn.push_back(Ok(TCTL_RAW));
    b.smn.push_back(Ok(TCTL_RAW));
    let mut p = AmdZenProvider::with_backend(b, 0x1A, 0x44, two_cores()).unwrap();
    assert!(p.channels().iter().all(|c| !c.id.ends_with("_active_clock")));
    p.sample();
    let r = p.sample();
    assert!(r.iter().all(|x| !x.channel.ends_with("_active_clock")));
    assert!(find(&r, "amd.core0_eff_clock").is_some());
}

#[test]
fn tctl_probe_and_busy() {
    let base = Instant::now();
    let mut b = fake(base, PSTATE);
    b.smn.clear();
    b.smn.push_back(Err(ZenError::Probe("nope".into())));
    let p = AmdZenProvider::with_backend(b, 0x1A, 0x44, two_cores()).unwrap();
    assert!(!p.info().tctl);
    assert!(p.channels().iter().all(|c| c.id != "amd.tctl"));

    let mut b = fake(base, PSTATE);
    b.msr.push_back(core0(ms(base, 0), 0, 0, 0, 0));
    b.msr.push_back(core1(ms(base, 0), 0, 0, 0));
    b.smn.push_back(Err(ZenError::Busy));
    let mut p = AmdZenProvider::with_backend(b, 0x1A, 0x44, two_cores()).unwrap();
    assert!(p.info().tctl);
    let r = p.sample();
    assert!(find(&r, "amd.tctl").is_none());
    assert!(find(&r, "amd.sample_ms").is_some());
}

#[test]
fn channels_are_stable_and_cover_readings() {
    let base = Instant::now();
    let mut b = fake(base, PSTATE);
    b.msr.push_back(core0(ms(base, 0), 0, 0, 0, 0));
    b.msr.push_back(core1(ms(base, 0), 0, 0, 0));
    b.msr.push_back(core0(ms(base, 500), 1000, 1000, 100, 100));
    b.msr.push_back(core1(ms(base, 500), 1000, 1000, 100));
    b.smn.push_back(Ok(TCTL_RAW));
    b.smn.push_back(Ok(TCTL_RAW));
    let mut p = AmdZenProvider::with_backend(b, 0x1A, 0x44, two_cores()).unwrap();
    let c1: Vec<String> = p.channels().into_iter().map(|c| c.id).collect();
    let c2: Vec<String> = p.channels().into_iter().map(|c| c.id).collect();
    assert_eq!(c1, c2);
    p.sample();
    for r in p.sample() {
        assert!(c1.contains(&r.channel), "{}", r.channel);
    }
}

#[test]
fn hw_pstate_channels_and_readings() {
    let base = Instant::now();
    let mut b = fake_hwps(base, PSTATE, HWPS);
    b.msr.push_back(core0h(ms(base, 0), 1000, 2000, 0xFFFF_0000, HWPS, 0xFFFF_0000));
    b.msr.push_back(core1h(ms(base, 0), 1000, 2000, 0xFFFF_0000, HWPS));
    b.msr.push_back(core0h(ms(base, 500), 1000 + 2_150_000_000, 2000 + 2_500_000_000, 0x0000_F000, HWPS, 0x0000_F000));
    b.msr.push_back(core1h(ms(base, 500), 1000 + 2_150_000_000, 2000 + 2_500_000_000, 0x0000_F000, HWPS));
    b.smn.push_back(Ok(TCTL_RAW));
    b.smn.push_back(Ok(TCTL_RAW));
    let mut p = AmdZenProvider::with_backend(b, 0x1A, 0x44, two_cores()).unwrap();
    assert!(p.info().hw_pstate);
    let chans = p.channels();
    for id in [0, 1] {
        let req = chans.iter().find(|c| c.id == format!("amd.core{id}_req_clock")).unwrap();
        assert_eq!((req.unit.as_str(), req.kind), ("MHz", ChannelKind::ClockMhz));
        let vid = chans.iter().find(|c| c.id == format!("amd.core{id}_vid")).unwrap();
        assert_eq!((vid.unit.as_str(), vid.kind), ("V", ChannelKind::VoltageV));
    }
    let r1 = p.sample();
    assert!(r1.iter().all(|x| !x.channel.ends_with("_req_clock") && !x.channel.ends_with("_vid")));
    let r = p.sample();
    let eps = 1e-6;
    for c in ["amd.core0", "amd.core1"] {
        assert_eq!(find(&r, &format!("{c}_req_clock")), Some(5150.0));
        assert!((find(&r, &format!("{c}_vid")).unwrap() - 1.370).abs() < 1e-9);
        assert!((find(&r, &format!("{c}_eff_clock")).unwrap() - 5000.0).abs() < eps);
        assert!((find(&r, &format!("{c}_active_clock")).unwrap() - 5000.0).abs() < eps);
        assert!((find(&r, &format!("{c}_power")).unwrap() - 3.875).abs() < eps);
    }
    assert!((find(&r, "amd.package_power").unwrap() - 3.875).abs() < eps);
}

#[test]
fn hw_pstate_probe_failure_disables() {
    let base = Instant::now();
    let p = AmdZenProvider::with_backend(fake(base, PSTATE), 0x1A, 0x44, two_cores()).unwrap();
    assert!(!p.info().hw_pstate);
    assert!(p.channels().iter().all(|c| !c.id.ends_with("_req_clock") && !c.id.ends_with("_vid")));
    let p = AmdZenProvider::with_backend(fake_hwps(base, PSTATE, 0), 0x1A, 0x44, two_cores()).unwrap();
    assert!(!p.info().hw_pstate);
    assert!(p.channels().iter().all(|c| !c.id.ends_with("_req_clock") && !c.id.ends_with("_vid")));
}

/// Two sampled intervals of the requested-clock MSR on both cores; returns the second sample.
fn sample_hwps(family: u32, model: u32, probe: u64, raw: u64) -> (AmdZenProvider<FakeBackend>, Vec<Reading>) {
    let base = Instant::now();
    let mut b = fake_hwps(base, (1 << 63) | (8 << 8) | 0x90, probe);
    b.msr.push_back(core0h(ms(base, 0), 0, 0, 0, raw, 0));
    b.msr.push_back(core1h(ms(base, 0), 0, 0, 0, raw));
    b.msr.push_back(core0h(ms(base, 500), 1000, 1000, 100, raw, 100));
    b.msr.push_back(core1h(ms(base, 500), 1000, 1000, 100, raw));
    b.smn.push_back(Ok(TCTL_RAW));
    b.smn.push_back(Ok(TCTL_RAW));
    let mut p = AmdZenProvider::with_backend(b, family, model, two_cores()).unwrap();
    p.sample();
    let r = p.sample();
    (p, r)
}

fn assert_req_vid(r: &[Reading], mhz: f64, volts: f64) {
    for c in ["amd.core0", "amd.core1"] {
        assert_eq!(find(r, &format!("{c}_req_clock")), Some(mhz));
        assert!((find(r, &format!("{c}_vid")).unwrap() - volts).abs() < 1e-9);
    }
}

#[test]
fn zen3_hw_pstate_svi2() {
    // FID 0x90, DID 8 -> 3600 MHz; VID 60 -> 1.175 V.
    let raw = 0x000F_0890;
    let (p, r) = sample_hwps(0x19, 0x21, raw, raw);
    assert!(p.info().hw_pstate);
    assert_eq!(p.info().vid_scheme, VidScheme::Svi2);
    assert_eq!(p.info().p0_mhz, Some(3600.0));
    let ids: Vec<String> = p.channels().into_iter().map(|c| c.id).collect();
    for c in ["amd.core0", "amd.core1"] {
        assert!(ids.contains(&format!("{c}_req_clock")) && ids.contains(&format!("{c}_vid")));
    }
    assert_req_vid(&r, 3600.0, 1.175);
    // FID 0xA0, DID 8 -> 4000 MHz; VID 40 -> 1.300 V.
    let raw = 0x000A_08A0;
    let (_, r) = sample_hwps(0x19, 0x21, raw, raw);
    assert_req_vid(&r, 4000.0, 1.300);
}

#[test]
fn zen2_hw_pstate_svi2() {
    // FID 0x90, DID 0x0C -> 2400 MHz; VID 112 -> 0.850 V.
    let raw = 0x001C_0C90;
    let (p, r) = sample_hwps(0x17, 0x71, raw, raw);
    assert!(p.info().hw_pstate);
    assert_eq!(p.info().vid_scheme, VidScheme::Svi2);
    assert_req_vid(&r, 2400.0, 0.850);
}

#[test]
fn zen4_req_clock_without_vid() {
    // FID 0xB4, DID 8 -> 4500 MHz; VID 180 (encoding unverified on Zen4, so no vid channel).
    let raw = 0x002D_08B4;
    let (p, r) = sample_hwps(0x19, 0x61, raw, raw);
    assert!(p.info().hw_pstate);
    assert_eq!(p.info().vid_scheme, VidScheme::Unknown);
    let ids: Vec<String> = p.channels().into_iter().map(|c| c.id).collect();
    assert!(ids.contains(&"amd.core0_req_clock".to_string()) && ids.contains(&"amd.core1_req_clock".to_string()));
    assert!(ids.iter().all(|c| !c.ends_with("_vid")));
    assert_eq!(find(&r, "amd.core0_req_clock"), Some(4500.0));
    assert_eq!(find(&r, "amd.core1_req_clock"), Some(4500.0));
    assert!(r.iter().all(|x| !x.channel.ends_with("_vid")));
    for x in &r {
        assert!(ids.contains(&x.channel), "{}", x.channel);
    }
}

#[test]
fn zen_hw_pstate_probe_failure_on_0x19() {
    let base = Instant::now();
    let p0 = (1 << 63) | (8 << 8) | 0x90;
    let no_req = |p: &AmdZenProvider<FakeBackend>| {
        assert!(!p.info().hw_pstate);
        assert_eq!(p.info().p0_mhz, Some(3600.0));
        assert!(p.channels().iter().all(|c| !c.id.ends_with("_req_clock") && !c.id.ends_with("_vid")));
    };
    // Read error.
    let p = AmdZenProvider::with_backend(fake(base, p0), 0x19, 0x21, two_cores()).unwrap();
    no_req(&p);
    // DfsId 0.
    let p = AmdZenProvider::with_backend(fake_hwps(base, p0, 0x000F_0090), 0x19, 0x21, two_cores()).unwrap();
    no_req(&p);
    // Out of range: FID 8, DID 8 -> 200 MHz.
    let p = AmdZenProvider::with_backend(fake_hwps(base, p0, 0x0808), 0x19, 0x21, two_cores()).unwrap();
    no_req(&p);
}

#[test]
fn hw_pstate_out_of_range_skipped() {
    let base = Instant::now();
    let bad = 50u64; // fid12 = 50 (250 MHz), vid = 0
    let mut b = fake_hwps(base, PSTATE, HWPS);
    b.msr.push_back(core0h(ms(base, 0), 0, 0, 0, bad, 0));
    b.msr.push_back(core1h(ms(base, 0), 0, 0, 0, bad));
    b.msr.push_back(core0h(ms(base, 500), 1000, 1000, 0, bad, 0));
    b.msr.push_back(core1h(ms(base, 500), 1000, 1000, 0, bad));
    b.smn.push_back(Ok(TCTL_RAW));
    b.smn.push_back(Ok(TCTL_RAW));
    let mut p = AmdZenProvider::with_backend(b, 0x1A, 0x44, two_cores()).unwrap();
    p.sample();
    let r = p.sample();
    assert!(find(&r, "amd.core0_eff_clock").is_some());
    assert!(r.iter().all(|x| !x.channel.ends_with("_req_clock") && !x.channel.ends_with("_vid")));
}

#[test]
fn channels_are_stable_and_cover_readings_hwps() {
    let base = Instant::now();
    let mut b = fake_hwps(base, PSTATE, HWPS);
    b.msr.push_back(core0h(ms(base, 0), 0, 0, 0, HWPS, 0));
    b.msr.push_back(core1h(ms(base, 0), 0, 0, 0, HWPS));
    b.msr.push_back(core0h(ms(base, 500), 1000, 1000, 100, HWPS, 100));
    b.msr.push_back(core1h(ms(base, 500), 1000, 1000, 100, HWPS));
    b.smn.push_back(Ok(TCTL_RAW));
    b.smn.push_back(Ok(TCTL_RAW));
    let mut p = AmdZenProvider::with_backend(b, 0x1A, 0x44, two_cores()).unwrap();
    let c1: Vec<String> = p.channels().into_iter().map(|c| c.id).collect();
    let c2: Vec<String> = p.channels().into_iter().map(|c| c.id).collect();
    assert_eq!(c1, c2);
    p.sample();
    for r in p.sample() {
        assert!(c1.contains(&r.channel), "{}", r.channel);
    }
}

#[test]
fn construction_failures() {
    let base = Instant::now();
    let b = FakeBackend { msr: VecDeque::from([Err(ZenError::Probe("denied".into()))]), smn: SmnScript::default() };
    assert!(AmdZenProvider::with_backend(b, 0x1A, 0x44, two_cores()).is_err());
    assert!(AmdZenProvider::with_backend(fake(base, PSTATE), 0x1A, 0x44, vec![]).is_err());
}

#[test]
fn zen_error_hint() {
    let missing = pawnio::Error::MissingSymbol("pawnio_open");
    assert_eq!(ZenError::Pawnio(missing).hint(), Some(pawnio::INSTALL_HINT));
    assert!(ZenError::Pawnio(pawnio::Error::NoModule).hint().is_none());
    assert!(ZenError::Unsupported { vendor: "GenuineIntel".into(), family: 6 }.hint().is_none());
    assert!(ZenError::Busy.hint().is_none());
    assert!(ZenError::Probe("x".into()).hint().is_none());
    let io = std::io::Error::from(std::io::ErrorKind::NotFound);
    assert!(ZenError::ModuleMissing { path: PathBuf::from("x"), source: io }.hint().is_none());
}

#[test]
fn module_dir_resolution() {
    assert_eq!(resolve_module_dir(Some(Path::new("X:\\m"))), PathBuf::from("X:\\m"));
}

#[test]
fn ccd_layout_table() {
    assert_eq!(ccd_temp_layout(0x1A, 0x44), Some((0x308, 8)));
    assert_eq!(ccd_temp_addr(0x308, 1), 0x59B0C);
    assert_eq!(ccd_temp_layout(0x19, 0x61), Some((0x308, 8)));
    assert_eq!(ccd_temp_layout(0x17, 0x71), Some((0x154, 8)));
    assert_eq!(ccd_temp_layout(0x17, 0x47), Some((0x154, 8)));
    assert_eq!(ccd_temp_layout(0x17, 0x01), Some((0x154, 4)));
    assert_eq!(ccd_temp_layout(0x17, 0xA5), Some((0x300, 8)));
    assert_eq!(ccd_temp_layout(0x19, 0x44), Some((0x300, 8)));
    assert_eq!(ccd_temp_layout(0x19, 0x11), Some((0x300, 12)));
    assert_eq!(ccd_temp_layout(0x19, 0x21), Some((0x154, 8)));
    assert_eq!(ccd_temp_layout(0x1A, 0x02), Some((0x1F0, 16)));
    assert_eq!(ccd_temp_layout(0x1A, 0x20), None);
    assert_eq!(ccd_temp_layout(0x16, 0), None);
}

#[test]
fn ccd_decode() {
    assert_eq!(decode_ccd_temp(600), None);
    assert_eq!(decode_ccd_temp(0xFFFF_FFFF), None);
    assert_eq!(decode_ccd_temp(0x800 | 600), Some(26.0));
    assert_eq!(decode_ccd_temp(0x800 | 0x7FF), Some(255.875 - 49.0));
}

const CCD0: u32 = 0x59B08;
const CCD1: u32 = 0x59B0C;
const CCD2: u32 = 0x59B10;
const V0: u32 = 0x800 | 600;
const V1: u32 = 0x800 | 640;

fn ccd_provider(base: Instant) -> AmdZenProvider<FakeBackend> {
    let mut b = fake(base, PSTATE);
    b.msr.push_back(core0(ms(base, 0), 0, 0, 0, 0));
    b.msr.push_back(core1(ms(base, 0), 0, 0, 0));
    b.smn.at(CCD0).push_back(Ok(V0));
    b.smn.at(CCD1).push_back(Ok(V1));
    b.smn.at(CCD2).push_back(Ok(0x100));
    AmdZenProvider::with_backend(b, 0x1A, 0x44, two_cores()).unwrap()
}

fn queue_msr(p: &mut AmdZenProvider<FakeBackend>, base: Instant) {
    p.backend.msr.push_back(core0(ms(base, 0), 0, 0, 0, 0));
    p.backend.msr.push_back(core1(ms(base, 0), 0, 0, 0));
}

#[test]
fn ccd_channels_probe_and_sample() {
    let base = Instant::now();
    let mut p = ccd_provider(base);
    assert_eq!(p.info().ccds, vec![0, 1]);
    let chans = p.channels();
    let pos = |id: &str| chans.iter().position(|c| c.id == id);
    assert!(pos("amd.ccd0_temp").is_some() && pos("amd.ccd1_temp").is_some());
    assert!(pos("amd.ccd2_temp").is_none());
    for id in ["amd.ccd0_temp", "amd.ccd1_temp"] {
        assert_eq!(chans[pos(id).unwrap()].kind, ChannelKind::TemperatureC);
        assert!(pos(id).unwrap() < pos("amd.sample_ms").unwrap());
    }

    // both readings
    queue_msr(&mut p, base);
    p.backend.smn.push_back(Ok(TCTL_RAW));
    p.backend.smn.at(CCD0).push_back(Ok(V0));
    p.backend.smn.at(CCD1).push_back(Ok(V1));
    let r = p.sample();
    assert_eq!(find(&r, "amd.ccd0_temp"), Some(26.0));
    assert_eq!(find(&r, "amd.ccd1_temp"), Some(31.0));

    // ccd1 busy: only ccd0
    queue_msr(&mut p, base);
    p.backend.smn.push_back(Ok(TCTL_RAW));
    p.backend.smn.at(CCD0).push_back(Ok(V0));
    p.backend.smn.at(CCD1).push_back(Err(ZenError::Busy));
    let r = p.sample();
    assert_eq!(find(&r, "amd.ccd0_temp"), Some(26.0));
    assert!(find(&r, "amd.ccd1_temp").is_none());

    // ccd0 busy: stop, ccd1 never read
    queue_msr(&mut p, base);
    p.backend.smn.push_back(Ok(TCTL_RAW));
    p.backend.smn.at(CCD0).push_back(Err(ZenError::Busy));
    p.backend.smn.at(CCD1).push_back(Ok(V1));
    let r = p.sample();
    assert!(find(&r, "amd.ccd0_temp").is_none() && find(&r, "amd.ccd1_temp").is_none());
    assert_eq!(p.backend.smn.at(CCD1).len(), 1);
    p.backend.smn.at(CCD1).clear();

    // tctl busy: no ccd reads
    queue_msr(&mut p, base);
    p.backend.smn.push_back(Err(ZenError::Busy));
    p.backend.smn.at(CCD0).push_back(Ok(V0));
    let r = p.sample();
    assert!(find(&r, "amd.ccd0_temp").is_none());
    assert_eq!(p.backend.smn.at(CCD0).len(), 1);
}

#[test]
fn ccd_probe_busy_retries() {
    let base = Instant::now();
    let mut b = fake(base, PSTATE);
    for _ in 0..2 {
        b.smn.at(CCD0).push_back(Err(ZenError::Busy));
    }
    b.smn.at(CCD0).push_back(Ok(V0));
    let p = AmdZenProvider::with_backend(b, 0x1A, 0x44, two_cores()).unwrap();
    assert_eq!(p.info().ccds, vec![0]);

    let mut b = fake(base, PSTATE);
    for _ in 0..5 {
        b.smn.at(CCD0).push_back(Err(ZenError::Busy));
    }
    let p = AmdZenProvider::with_backend(b, 0x1A, 0x44, two_cores()).unwrap();
    assert!(p.info().ccds.is_empty());
}

// ---- SMU PM table channels ----

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Default, Clone)]
struct SmuCalls {
    code: Arc<AtomicUsize>,
    resolve: Arc<AtomicUsize>,
    snapshot: Arc<AtomicUsize>,
}

impl SmuCalls {
    fn total(&self) -> usize {
        self.code.load(Ordering::SeqCst) + self.resolve.load(Ordering::SeqCst) + self.snapshot.load(Ordering::SeqCst)
    }
    fn snaps(&self) -> usize {
        self.snapshot.load(Ordering::SeqCst)
    }
}

/// Scripted `SmuSource`; the call counters are shared with the test because `with_smu` consumes the box.
struct FakeSmu {
    code: VecDeque<Result<i64, ZenError>>,
    resolve: VecDeque<Result<(u32, u64), ZenError>>,
    snap: SnapScript,
    calls: SmuCalls,
}

impl SmuSource for FakeSmu {
    fn code_name(&mut self) -> Result<i64, ZenError> {
        self.calls.code.fetch_add(1, Ordering::SeqCst);
        self.code.pop_front().unwrap_or(Err(ZenError::Probe("code exhausted".into())))
    }
    fn resolve(&mut self) -> Result<(u32, u64), ZenError> {
        self.calls.resolve.fetch_add(1, Ordering::SeqCst);
        self.resolve.pop_front().unwrap_or(Err(ZenError::Probe("resolve exhausted".into())))
    }
    fn snapshot(&mut self, floats: usize) -> Result<Vec<f32>, ZenError> {
        assert_eq!(floats, 613);
        self.calls.snapshot.fetch_add(1, Ordering::SeqCst);
        self.snap.lock().unwrap().pop_front().unwrap_or(Err(ZenError::Probe("snapshot exhausted".into())))
    }
}

type SnapScript = Arc<std::sync::Mutex<VecDeque<Result<Vec<f32>, ZenError>>>>;

fn table(ppt_lim: f32, tdc_lim: f32, tdc: f32, edc_lim: f32, edc: f32) -> Vec<f32> {
    let mut d = vec![0.0f32; 613];
    d[2] = ppt_lim;
    d[8] = tdc_lim;
    d[9] = tdc;
    d[63] = edc_lim;
    d[64] = edc;
    d
}

fn good_table() -> Vec<f32> {
    table(720.0, 480.0, 10.0, 640.0, 30.0)
}

fn fake_smu(code: i64, version: u32, first: Vec<f32>) -> (Box<FakeSmu>, SmuCalls, SnapScript) {
    let calls = SmuCalls::default();
    let snap: SnapScript = Arc::new(std::sync::Mutex::new(VecDeque::from([Ok(first)])));
    let s = FakeSmu {
        code: VecDeque::from([Ok(code)]),
        resolve: VecDeque::from([Ok((version, 0x1000))]),
        snap: snap.clone(),
        calls: calls.clone(),
    };
    (Box::new(s), calls, snap)
}

const SMU_IDS: [&str; 5] =
    ["amd.ppt_power_limit", "amd.tdc_current", "amd.tdc_current_limit", "amd.edc_current", "amd.edc_current_limit"];

fn attached(base: Instant) -> (AmdZenProvider<FakeBackend>, SmuCalls, SnapScript) {
    let (s, calls, snap) = fake_smu(17, 0x0062_0205, good_table());
    let p = ccd_provider(base).with_smu(s, 0x1A, 0x44);
    assert_eq!(p.info().smu_table, Some(0x0062_0205));
    (p, calls, snap)
}

fn queue_tctl_sample(p: &mut AmdZenProvider<FakeBackend>, base: Instant) {
    queue_msr(p, base);
    p.backend.smn.push_back(Ok(TCTL_RAW));
    p.backend.smn.at(CCD0).push_back(Ok(V0));
    p.backend.smn.at(CCD1).push_back(Ok(V1));
}

fn age_smu(p: &mut AmdZenProvider<FakeBackend>) {
    p.smu.as_mut().unwrap().last_attempt = Instant::now().checked_sub(Duration::from_secs(1)).unwrap();
}

fn smu_ids_in(r: &[Reading]) -> usize {
    SMU_IDS.iter().filter(|id| find(r, id).is_some()).count()
}

#[test]
fn smu_attaches_on_granite_ridge() {
    let base = Instant::now();
    let (mut p, calls, _) = attached(base);
    assert_eq!((calls.code.load(Ordering::SeqCst), calls.resolve.load(Ordering::SeqCst), calls.snaps()), (1, 1, 1));
    let chans = p.channels();
    let ids: Vec<&str> = chans.iter().map(|c| c.id.as_str()).collect();
    let at = ids.iter().position(|i| *i == "amd.ppt_power_limit").unwrap();
    assert_eq!(&ids[at..at + 5], SMU_IDS);
    assert_eq!(ids[at + 5], "amd.sample_ms");
    assert_eq!(ids.len(), at + 6);
    let want = [("PPT limit (SMU)", "W"), ("TDC current (SMU)", "A"), ("TDC limit (SMU)", "A"), ("EDC current (SMU)", "A"), ("EDC limit (SMU)", "A")];
    for (c, (name, unit)) in chans[at..at + 5].iter().zip(want) {
        assert_eq!((c.name.as_str(), c.unit.as_str(), c.kind), (name, unit, ChannelKind::Other));
    }
    queue_tctl_sample(&mut p, base);
    let r = p.sample();
    assert_eq!(find(&r, "amd.ppt_power_limit"), Some(720.0));
    assert_eq!(find(&r, "amd.tdc_current"), Some(10.0));
    assert_eq!(find(&r, "amd.tdc_current_limit"), Some(480.0));
    assert_eq!(find(&r, "amd.edc_current"), Some(30.0));
    assert_eq!(find(&r, "amd.edc_current_limit"), Some(640.0));
    for x in &r {
        assert!(ids.contains(&x.channel.as_str()), "{}", x.channel);
    }
}

#[test]
fn smu_rate_cap() {
    let base = Instant::now();
    let (mut p, calls, _) = attached(base);
    queue_tctl_sample(&mut p, base);
    let r1 = p.sample();
    queue_tctl_sample(&mut p, base);
    let r2 = p.sample();
    assert_eq!(calls.snaps(), 1);
    assert_eq!(smu_ids_in(&r1), 5);
    for id in SMU_IDS {
        assert_eq!(find(&r1, id), find(&r2, id), "{id}");
        assert!(find(&r2, id).is_some());
    }
}

#[test]
fn smu_snapshot_failure_emits_nothing() {
    let base = Instant::now();
    let (mut p, calls, snap) = attached(base);
    age_smu(&mut p);
    snap.lock().unwrap().push_back(Err(ZenError::Busy));
    queue_tctl_sample(&mut p, base);
    let r = p.sample();
    assert_eq!(calls.snaps(), 2);
    assert_eq!(smu_ids_in(&r), 0);
    assert!(find(&r, "amd.sample_ms").is_some());
    // Immediate next sample: no new snapshot call, still nothing.
    queue_tctl_sample(&mut p, base);
    let r = p.sample();
    assert_eq!(calls.snaps(), 2);
    assert_eq!(smu_ids_in(&r), 0);
    // After the interval a valid snapshot recovers all five.
    age_smu(&mut p);
    snap.lock().unwrap().push_back(Ok(good_table()));
    queue_tctl_sample(&mut p, base);
    let r = p.sample();
    assert_eq!(calls.snaps(), 3);
    assert_eq!(smu_ids_in(&r), 5);
}

#[test]
fn smu_skipped_when_pci_busy() {
    let base = Instant::now();
    // Tctl busy.
    let (mut p, calls, _) = attached(base);
    age_smu(&mut p);
    queue_msr(&mut p, base);
    p.backend.smn.push_back(Err(ZenError::Busy));
    let r = p.sample();
    assert_eq!(calls.snaps(), 1);
    assert_eq!(smu_ids_in(&r), 5);
    // The skipped tick must not consume the attempt: the next clear tick snapshots.
    queue_tctl_sample(&mut p, base);
    p.sample();
    assert_eq!(calls.snaps(), 2);

    // First CCD read busy.
    let (mut p, calls, _) = attached(base);
    age_smu(&mut p);
    queue_msr(&mut p, base);
    p.backend.smn.push_back(Ok(TCTL_RAW));
    p.backend.smn.at(CCD0).push_back(Err(ZenError::Busy));
    let r = p.sample();
    assert_eq!(calls.snaps(), 1);
    assert_eq!(smu_ids_in(&r), 5);
}

#[test]
fn smu_not_attached() {
    let base = Instant::now();
    let plain: Vec<String> = ccd_provider(base).channels().into_iter().map(|c| c.id).collect();
    let check = |p: AmdZenProvider<FakeBackend>| {
        assert_eq!(p.info().smu_table, None);
        assert!(p.smu.is_none());
        let ids: Vec<String> = p.channels().into_iter().map(|c| c.id).collect();
        assert_eq!(ids, plain);
    };
    // (a) wrong model: src never called.
    let (s, calls, _) = fake_smu(17, 0x0062_0205, good_table());
    check(ccd_provider(base).with_smu(s, 0x1A, 0x45));
    assert_eq!(calls.total(), 0);
    // (b) wrong code name: resolve never called.
    let (s, calls, _) = fake_smu(16, 0x0062_0205, good_table());
    check(ccd_provider(base).with_smu(s, 0x1A, 0x44));
    assert_eq!((calls.code.load(Ordering::SeqCst), calls.resolve.load(Ordering::SeqCst), calls.snaps()), (1, 0, 0));
    // (b2) code name error.
    let (mut s, calls, _) = fake_smu(17, 0x0062_0205, good_table());
    s.code = VecDeque::from([Err(ZenError::Probe("boom".into()))]);
    check(ccd_provider(base).with_smu(s, 0x1A, 0x44));
    assert_eq!((calls.code.load(Ordering::SeqCst), calls.resolve.load(Ordering::SeqCst), calls.snaps()), (1, 0, 0));
    // (c) unverified table version: no snapshot.
    let (s, calls, _) = fake_smu(17, 0x0062_0105, good_table());
    check(ccd_provider(base).with_smu(s, 0x1A, 0x44));
    assert_eq!(calls.snaps(), 0);
    // (d) NaN in the first snapshot.
    let mut d = good_table();
    d[2] = f32::NAN;
    let (s, _, _) = fake_smu(17, 0x0062_0205, d);
    check(ccd_provider(base).with_smu(s, 0x1A, 0x44));
    // (e) negative current in the first snapshot.
    let mut d = good_table();
    d[9] = -1.0;
    let (s, _, _) = fake_smu(17, 0x0062_0205, d);
    check(ccd_provider(base).with_smu(s, 0x1A, 0x44));
}

#[test]
fn smu_extract() {
    let v = extract(&good_table()).unwrap();
    assert_eq!(
        v,
        SmuValues { ppt_limit: 720.0, tdc: 10.0, tdc_limit: 480.0, edc: 30.0, edc_limit: 640.0 }
    );
    for i in [2, 8, 9, 63, 64] {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut d = good_table();
            d[i] = bad;
            assert_eq!(extract(&d), None, "d[{i}] = {bad}");
        }
    }
    for i in [2, 8, 63] {
        let mut d = good_table();
        d[i] = 0.0;
        assert_eq!(extract(&d), None, "limit d[{i}] = 0");
    }
    for i in [9, 64] {
        let mut d = good_table();
        d[i] = -0.5;
        assert_eq!(extract(&d), None, "value d[{i}] < 0");
        d[i] = 0.0;
        assert!(extract(&d).is_some());
    }
    assert_eq!(extract(&good_table()[..64]), None);
    assert_eq!(extract(&[]), None);
}

#[test]
fn smu_info_unchanged_without_smu() {
    let base = Instant::now();
    let p = ccd_provider(base);
    assert_eq!(p.info().smu_table, None);
    assert!(p.channels().iter().all(|c| !c.id.contains("(SMU)") && !c.name.contains("(SMU)")));
}
