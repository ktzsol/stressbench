use super::*;
use std::collections::VecDeque;

type MsrScript = VecDeque<Result<(Vec<u64>, Instant), ZenError>>;

struct FakeBackend {
    msr: MsrScript,
    smn: VecDeque<Result<u32, ZenError>>,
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
    fn read_smn(&mut self, _addr: u32) -> Result<u32, ZenError> {
        self.smn.pop_front().unwrap_or(Err(ZenError::Probe("smn exhausted".into())))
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
    FakeBackend { msr, smn: VecDeque::from([Ok(TCTL_RAW)]) }
}

fn fake_hwps(base: Instant, pstate: u64, hwps_probe: u64) -> FakeBackend {
    let mut msr = MsrScript::new();
    msr.push_back(Ok((vec![UNIT_REG, pstate], base)));
    msr.push_back(Ok((vec![hwps_probe], base)));
    FakeBackend { msr, smn: VecDeque::from([Ok(TCTL_RAW)]) }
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
    let b = FakeBackend { msr: VecDeque::from([Err(ZenError::Probe("denied".into()))]), smn: VecDeque::new() };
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
