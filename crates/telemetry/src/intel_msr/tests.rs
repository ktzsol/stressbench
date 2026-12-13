use super::*;
use std::collections::VecDeque;

type Slots = Vec<Option<u64>>;
type MsrScript = VecDeque<Result<(Slots, Instant), IntelError>>;

struct FakeBackend {
    msr: MsrScript,
    /// (logical processor, MSRs) of every call, in order.
    seen: Vec<(LogicalProcessor, Vec<u32>)>,
}

impl IntelBackend for FakeBackend {
    fn read_msrs_on(
        &mut self,
        lp: LogicalProcessor,
        msrs: &[u32],
        out: &mut [Option<u64>],
    ) -> Result<Instant, IntelError> {
        self.seen.push((lp, msrs.to_vec()));
        match self.msr.pop_front() {
            Some(Ok((v, t))) => {
                assert_eq!(v.len(), msrs.len());
                assert_eq!(out.len(), msrs.len());
                out.copy_from_slice(&v);
                Ok(t)
            }
            Some(Err(e)) => Err(e),
            None => Err(IntelError::Probe("script exhausted".into())),
        }
    }
}

const PLAT: u64 = 0x2400; // 3600 MHz
const TT: u64 = 0x0064_0000; // TjMax 100
const THERM: u64 = 0x8030_0000; // 52 C, valid
const PKG_THERM: u64 = 0x0030_0000; // 52 C
const UNIT: u64 = 0x0E00; // 1/16384 J
const PERF: u64 = 0x0000_2800_0000_2E00; // 4600 MHz, 1.25 V
const PERF_NO_VID: u64 = 0x2E00;

fn lp(n: u8) -> LogicalProcessor {
    LogicalProcessor { group: 0, number: n }
}

fn ms(base: Instant, k: u64) -> Instant {
    base + Duration::from_millis(k)
}

fn core(id: u32, class: u8) -> IntelCore {
    IntelCore { id, lp: lp(id as u8 * 2), efficiency_class: class }
}

fn cores(n: u32) -> Vec<IntelCore> {
    (0..n).map(|i| core(i, 0)).collect()
}

/// Scripted probe results; `None` = the read fails.
struct Probe {
    plat: Option<u64>,
    tt: Option<u64>,
    /// Per-core THERM_STATUS slot of the per-core probe (only read when TjMax decodes).
    therm: Vec<Option<u64>>,
    pkg_therm: Option<u64>,
    unit: Option<u64>,
    pkge: Option<u64>,
    pp0e: Option<u64>,
    perf: Vec<Option<u64>>,
}

fn full(n: usize) -> Probe {
    Probe {
        plat: Some(PLAT),
        tt: Some(TT),
        therm: vec![Some(THERM); n],
        pkg_therm: Some(PKG_THERM),
        unit: Some(UNIT),
        pkge: Some(1000),
        pp0e: Some(1000),
        perf: vec![Some(PERF); n],
    }
}

fn ok(v: &[u64], t: Instant) -> Result<(Slots, Instant), IntelError> {
    Ok((v.iter().map(|x| Some(*x)).collect(), t))
}

/// A call that succeeds as a whole but whose `None` slots failed individually.
fn part(v: &[Option<u64>], t: Instant) -> Result<(Slots, Instant), IntelError> {
    Ok((v.to_vec(), t))
}

fn one(r: Option<u64>, t: Instant) -> Result<(Slots, Instant), IntelError> {
    match r {
        Some(v) => ok(&[v], t),
        None => Err(IntelError::Probe("denied".into())),
    }
}

/// Probe script in the exact order of `with_backend`.
fn script(base: Instant, p: &Probe) -> MsrScript {
    let mut s = MsrScript::new();
    s.push_back(ok(&[0, 0], base));
    s.push_back(one(p.plat, base));
    s.push_back(one(p.tt, base));
    let tjmax = p.tt.and_then(decode_tjmax).is_some();
    if tjmax {
        s.push_back(one(p.pkg_therm, base));
    }
    s.push_back(one(p.unit, base));
    if p.unit.is_some_and(|u| (u >> 8) & 0x1F != 0) {
        s.push_back(one(p.pkge, base));
        s.push_back(one(p.pp0e, base));
    }
    for (i, r) in p.perf.iter().enumerate() {
        s.push_back(if tjmax { part(&[*r, p.therm[i]], base) } else { part(&[*r], base) });
    }
    s
}

fn provider(base: Instant, p: &Probe, cores: Vec<IntelCore>) -> IntelMsrProvider<FakeBackend> {
    let backend = FakeBackend { msr: script(base, p), seen: Vec::new() };
    IntelMsrProvider::with_backend(backend, 6, 0x9A, cores).unwrap()
}

fn find(r: &[Reading], id: &str) -> Option<f64> {
    r.iter().find(|x| x.channel == id).map(|x| x.value)
}

fn near(a: Option<f64>, b: f64) {
    let a = a.expect("reading missing");
    assert!((a - b).abs() < 1e-3, "{a} != {b}");
}

/// Every MSR read so far, flattened.
fn flat(p: &IntelMsrProvider<FakeBackend>) -> Vec<u32> {
    p.backend.seen.iter().flat_map(|(_, m)| m.iter().copied()).collect()
}

/// The per-core probe calls (the ones that read PERF_STATUS during construction).
fn core_probes(p: &IntelMsrProvider<FakeBackend>) -> Vec<&(LogicalProcessor, Vec<u32>)> {
    p.backend.seen.iter().filter(|(_, m)| m.contains(&MSR_PERF_STATUS)).collect()
}

fn ids<B: IntelBackend>(p: &IntelMsrProvider<B>) -> Vec<String> {
    p.channels().into_iter().map(|c| c.id).collect()
}

fn assert_known<B: IntelBackend>(p: &IntelMsrProvider<B>, r: &[Reading]) {
    let known = ids(p);
    for x in r {
        assert!(known.contains(&x.channel), "unknown channel {}", x.channel);
    }
}

/// Core 0 sample with every optional MSR: [MPERF, APERF, PERF, THERM, PKG_THERM, PKG_E, PP0_E].
fn c0(t: Instant, m: u64, a: u64, pkg: u64, pp0: u64) -> Result<(Slots, Instant), IntelError> {
    ok(&[m, a, PERF, THERM, PKG_THERM, pkg, pp0], t)
}

/// Core 1+ sample: [MPERF, APERF, PERF, THERM].
fn c1(t: Instant, m: u64, a: u64) -> Result<(Slots, Instant), IntelError> {
    ok(&[m, a, PERF, THERM], t)
}

#[test]
fn full_two_core_channels_and_samples() {
    let base = Instant::now();
    let mut p = provider(base, &full(2), cores(2));
    assert_eq!(
        ids(&p),
        [
            "intel.core0_eff_clock",
            "intel.core0_active_clock",
            "intel.core0_ratio_clock",
            "intel.core0_vid",
            "intel.core0_temp",
            "intel.core1_eff_clock",
            "intel.core1_active_clock",
            "intel.core1_ratio_clock",
            "intel.core1_vid",
            "intel.core1_temp",
            "intel.package_temp",
            "intel.package_power",
            "intel.pp0_power",
            "intel.sample_ms",
        ]
    );
    let i = p.info().clone();
    assert_eq!((i.family, i.model, i.cores, i.hybrid), (6, 0x9A, 2, false));
    assert_eq!((i.base_mhz, i.tjmax_c), (Some(3600.0), Some(100.0)));
    assert!(i.core_temp && i.package_temp && i.package_power && i.pp0_power);
    assert_eq!(i.temp_cores, 2);
    assert_eq!((i.ratio_cores, i.vid_cores), (2, 2));
    assert_eq!(i.energy_unit_j, Some(1.0 / 16384.0));
    assert_eq!(p.name(), "intel");

    p.backend.msr.extend([c0(base, 0, 0, 1000, 1000), c1(base, 0, 0)]);
    let r = p.sample();
    assert_known(&p, &r);
    near(find(&r, "intel.core0_ratio_clock"), 4600.0);
    near(find(&r, "intel.core1_vid"), 1.25);
    near(find(&r, "intel.core0_temp"), 52.0);
    near(find(&r, "intel.package_temp"), 52.0);
    assert!(find(&r, "intel.sample_ms").is_some());
    for id in ["core0_eff_clock", "core0_active_clock", "package_power", "pp0_power"] {
        assert_eq!(find(&r, &format!("intel.{id}")), None);
    }

    let t = ms(base, 100);
    p.backend.msr.extend([c0(t, 360_000_000, 450_000_000, 1000 + 163_840, 1000 + 163_840), c1(t, 360_000_000, 450_000_000)]);
    let r = p.sample();
    assert_known(&p, &r);
    near(find(&r, "intel.core0_eff_clock"), 4500.0);
    near(find(&r, "intel.core0_active_clock"), 4500.0);
    near(find(&r, "intel.core1_eff_clock"), 4500.0);
    near(find(&r, "intel.package_power"), 100.0);
    near(find(&r, "intel.pp0_power"), 100.0);
}

#[test]
fn mandatory_probe_error_fails() {
    let mut msr = MsrScript::new();
    msr.push_back(Err(IntelError::Probe("denied".into())));
    let b = FakeBackend { msr, seen: Vec::new() };
    assert!(IntelMsrProvider::with_backend(b, 6, 0x9A, cores(1)).is_err());
    let b = FakeBackend { msr: MsrScript::new(), seen: Vec::new() };
    assert!(IntelMsrProvider::with_backend(b, 6, 0x9A, Vec::new()).is_err());
}

#[test]
fn no_platform_info_means_no_active_clock() {
    let mut pr = full(2);
    pr.plat = None;
    let p = provider(Instant::now(), &pr, cores(2));
    let ids = ids(&p);
    assert!(!ids.iter().any(|i| i.ends_with("_active_clock")));
    assert!(ids.contains(&"intel.core1_eff_clock".to_string()));
    assert!(ids.contains(&"intel.core0_temp".to_string()));
    assert!(ids.contains(&"intel.pp0_power".to_string()));
    assert_eq!(p.info().base_mhz, None);
}

#[test]
fn undecodable_tjmax_skips_temperature_probes() {
    let mut pr = full(1);
    pr.tt = Some(0);
    let p = provider(Instant::now(), &pr, cores(1));
    assert!(!ids(&p).iter().any(|i| i.ends_with("_temp")));
    assert!(!p.info().core_temp && !p.info().package_temp);
    assert!(!p.info().core_temp && p.info().temp_cores == 0);
    let flat = flat(&p);
    assert!(!flat.contains(&MSR_THERM_STATUS) && !flat.contains(&MSR_PACKAGE_THERM_STATUS));
}

#[test]
fn no_rapl_unit_means_no_power() {
    let mut pr = full(1);
    pr.unit = None;
    let p = provider(Instant::now(), &pr, cores(1));
    assert!(!ids(&p).iter().any(|i| i.ends_with("_power")));
    assert_eq!(p.info().energy_unit_j, None);
    let flat = flat(&p);
    assert!(!flat.contains(&MSR_PKG_ENERGY_STATUS) && !flat.contains(&MSR_PP0_ENERGY_STATUS));

    let mut pr = full(1);
    pr.pp0e = Some(0);
    let p = provider(Instant::now(), &pr, cores(1));
    let ids = ids(&p);
    assert!(ids.contains(&"intel.package_power".to_string()));
    assert!(!ids.contains(&"intel.pp0_power".to_string()));
}

#[test]
fn per_core_perf_status_probe() {
    let base = Instant::now();
    let mut pr = full(3);
    pr.perf = vec![Some(PERF), Some(PERF_NO_VID), None];
    let mut p = provider(base, &pr, cores(3));
    let ids = ids(&p);
    assert!(ids.contains(&"intel.core0_vid".to_string()));
    assert!(ids.contains(&"intel.core1_ratio_clock".to_string()));
    assert!(!ids.contains(&"intel.core1_vid".to_string()));
    assert!(!ids.iter().any(|i| i.starts_with("intel.core2_r") || i == "intel.core2_vid"));
    assert_eq!((p.info().ratio_cores, p.info().vid_cores), (2, 1));
    p.backend.msr.extend([
        c0(base, 0, 0, 1000, 1000),
        c1(base, 0, 0),
        ok(&[0, 0, THERM], base),
    ]);
    let r = p.sample();
    assert_known(&p, &r);
    assert_eq!(p.backend.seen.last().unwrap(), &(lp(4), vec![MSR_MPERF, MSR_APERF, MSR_THERM_STATUS]));
    assert!(find(&r, "intel.core2_temp").is_some());
    assert!(find(&r, "intel.core1_vid").is_none());
}

#[test]
fn hybrid_tags() {
    let base = Instant::now();
    let cs = vec![core(0, 1), core(1, 1), core(2, 0)];
    let p = provider(base, &full(3), cs);
    assert!(p.info().hybrid);
    let names: Vec<String> = p.channels().into_iter().filter(|c| c.id.ends_with("_eff_clock")).map(|c| c.name).collect();
    assert_eq!(
        names,
        ["Core 0 effective clock (P-core)", "Core 1 effective clock (P-core)", "Core 2 effective clock (E-core)"]
    );
    let p = provider(base, &full(2), cores(2));
    assert!(!p.info().hybrid);
    assert!(p.channels().iter().all(|c| !c.name.contains("-core)")));
}

#[test]
fn read_error_resets_prev_and_short_dt_keeps_old() {
    let base = Instant::now();
    let mut p = provider(base, &full(1), cores(1));
    p.backend.msr.push_back(c0(base, 0, 0, 1000, 1000));
    p.sample();
    p.backend.msr.push_back(Err(IntelError::Probe("boom".into())));
    let r = p.sample();
    assert_eq!(find(&r, "intel.core0_temp"), None);
    assert!(find(&r, "intel.sample_ms").is_some());
    // First successful read after the error re-primes: no rates, no power.
    p.backend.msr.push_back(c0(ms(base, 100), 100, 100, 5000, 5000));
    let r = p.sample();
    assert_eq!(find(&r, "intel.core0_eff_clock"), None);
    assert_eq!(find(&r, "intel.package_power"), None);
    assert_eq!(find(&r, "intel.pp0_power"), None);
    // dt < MIN_DT emits no rates and keeps the old prev.
    p.backend.msr.push_back(c0(ms(base, 105), 105, 105, 5100, 5100));
    let r = p.sample();
    assert_eq!(find(&r, "intel.core0_eff_clock"), None);
    assert_eq!(find(&r, "intel.package_power"), None);
    // Next read computes from the stored prev at +100 ms (the +105 ms read was ignored).
    p.backend.msr.push_back(c0(ms(base, 200), 360_000_100, 450_000_100, 5000 + 163_840, 5000 + 163_840));
    let r = p.sample();
    near(find(&r, "intel.core0_eff_clock"), 4500.0);
    near(find(&r, "intel.core0_active_clock"), 4500.0);
    near(find(&r, "intel.package_power"), 100.0);
    near(find(&r, "intel.pp0_power"), 100.0);
}

#[test]
fn energy_counter_wraps_at_32_bits() {
    let base = Instant::now();
    let mut p = provider(base, &full(1), cores(1));
    p.backend.msr.push_back(c0(base, 0, 0, 0xFFFF_FF00, 0xFFFF_FF00));
    p.sample();
    p.backend.msr.push_back(c0(ms(base, 100), 1, 1, 0x0000_0100, 0x0000_0100));
    let r = p.sample();
    near(find(&r, "intel.package_power"), 512.0 / 16384.0 / 0.1);
}

#[test]
fn zero_package_therm_probe_drops_channel() {
    let mut pr = full(1);
    pr.pkg_therm = Some(0);
    let p = provider(Instant::now(), &pr, cores(1));
    assert!(!p.info().package_temp);
    assert!(!ids(&p).contains(&"intel.package_temp".to_string()));
}

#[test]
fn invalid_therm_bit_drops_that_tick_only() {
    let base = Instant::now();
    let mut p = provider(base, &full(1), cores(1));
    p.backend.msr.push_back(ok(&[0, 0, PERF, 0x0030_0000, PKG_THERM, 1000, 1000], base));
    let r = p.sample();
    assert_eq!(find(&r, "intel.core0_temp"), None);
    near(find(&r, "intel.package_temp"), 52.0);
    p.backend.msr.push_back(c0(ms(base, 100), 1, 1, 1000, 1000));
    let r = p.sample();
    near(find(&r, "intel.core0_temp"), 52.0);
    assert_known(&p, &r);
}

#[test]
fn per_core_temp_probe() {
    let base = Instant::now();
    let mut pr = full(2);
    pr.therm = vec![None, Some(THERM)];
    let mut p = provider(base, &pr, cores(2));
    let ids = ids(&p);
    assert!(!ids.contains(&"intel.core0_temp".to_string()));
    assert!(ids.contains(&"intel.core1_temp".to_string()));
    assert!(p.info().core_temp);
    assert_eq!(p.info().temp_cores, 1);
    let probes = core_probes(&p);
    assert_eq!(probes.len(), 2);
    assert_eq!(probes[1], &(lp(2), vec![MSR_PERF_STATUS, MSR_THERM_STATUS]));
    p.backend.msr.extend([ok(&[0, 0, PERF, PKG_THERM, 1000, 1000], base), c1(base, 0, 0)]);
    let r = p.sample();
    assert_known(&p, &r);
    assert_eq!(p.backend.seen[p.backend.seen.len() - 2].1, vec![MSR_MPERF, MSR_APERF, MSR_PERF_STATUS, MSR_PACKAGE_THERM_STATUS, MSR_PKG_ENERGY_STATUS, MSR_PP0_ENERGY_STATUS]);
    assert_eq!(find(&r, "intel.core0_temp"), None);
    near(find(&r, "intel.core1_temp"), 52.0);
}

#[test]
fn no_tjmax_no_therm_in_per_core_probe() {
    let mut pr = full(2);
    pr.tt = Some(0);
    let p = provider(Instant::now(), &pr, cores(2));
    let probes = core_probes(&p);
    assert_eq!(probes.len(), 2);
    assert!(probes.iter().all(|(_, m)| m == &vec![MSR_PERF_STATUS]));
    assert!(!ids(&p).iter().any(|i| i.ends_with("_temp")));
    assert_eq!((p.info().core_temp, p.info().temp_cores), (false, 0));
}

#[test]
fn optional_msr_failure_keeps_core_readings() {
    let base = Instant::now();
    let mut p = provider(base, &full(1), cores(1));
    p.backend.msr.push_back(c0(base, 0, 0, 1000, 1000));
    p.sample();
    // Tick 2: this core's THERM_STATUS read fails, everything else on the core still reads.
    let t = ms(base, 100);
    let (m, a, e) = (360_000_000, 450_000_000, 1000 + 163_840);
    p.backend.msr.push_back(part(&[Some(m), Some(a), Some(PERF), None, Some(PKG_THERM), Some(e), Some(e)], t));
    let r = p.sample();
    assert_known(&p, &r);
    near(find(&r, "intel.core0_eff_clock"), 4500.0);
    near(find(&r, "intel.core0_active_clock"), 4500.0);
    near(find(&r, "intel.core0_ratio_clock"), 4600.0);
    near(find(&r, "intel.core0_vid"), 1.25);
    near(find(&r, "intel.package_temp"), 52.0);
    near(find(&r, "intel.package_power"), 100.0);
    assert_eq!(find(&r, "intel.core0_temp"), None);
    // Tick 3: it comes back.
    p.backend.msr.push_back(c0(ms(base, 200), 2 * m, 2 * a, 1000 + 2 * 163_840, 1000 + 2 * 163_840));
    let r = p.sample();
    near(find(&r, "intel.core0_temp"), 52.0);
    near(find(&r, "intel.core0_eff_clock"), 4500.0);
}

#[test]
fn mperf_slot_failure_drops_only_clocks() {
    let base = Instant::now();
    let mut p = provider(base, &full(1), cores(1));
    p.backend.msr.push_back(c0(base, 0, 0, 1000, 1000));
    p.sample();
    p.backend.msr.push_back(part(&[None, Some(5), Some(PERF), Some(THERM), Some(PKG_THERM), Some(1000), Some(1000)], ms(base, 100)));
    let r = p.sample();
    assert_eq!(find(&r, "intel.core0_eff_clock"), None);
    assert_eq!(find(&r, "intel.core0_active_clock"), None);
    near(find(&r, "intel.core0_ratio_clock"), 4600.0);
    near(find(&r, "intel.core0_temp"), 52.0);
    // The next tick re-seeds prev: no rate yet.
    p.backend.msr.push_back(c0(ms(base, 200), 1, 1, 1000, 1000));
    let r = p.sample();
    assert_eq!(find(&r, "intel.core0_eff_clock"), None);
    // The one after yields a rate again.
    p.backend.msr.push_back(c0(ms(base, 300), 1 + 360_000_000, 1 + 450_000_000, 1000, 1000));
    let r = p.sample();
    near(find(&r, "intel.core0_eff_clock"), 4500.0);
}

#[test]
fn energy_slot_failure_keeps_prev() {
    let base = Instant::now();
    let mut p = provider(base, &full(1), cores(1));
    p.backend.msr.push_back(c0(base, 0, 0, 1000, 1000));
    p.sample();
    p.backend.msr.push_back(part(&[Some(1), Some(1), Some(PERF), Some(THERM), Some(PKG_THERM), None, Some(1000)], ms(base, 100)));
    let r = p.sample();
    assert_eq!(find(&r, "intel.package_power"), None);
    near(find(&r, "intel.core0_ratio_clock"), 4600.0);
    // Average over the longer interval t1..t3.
    let e2 = 1000 + 327_680;
    p.backend.msr.push_back(c0(ms(base, 200), 2, 2, e2, 1000));
    let r = p.sample();
    near(find(&r, "intel.package_power"), (e2 - 1000) as f64 / 16384.0 / 0.2);
}

#[test]
fn probe_mperf_slot_none_fails() {
    for slots in [[None, Some(0)], [Some(0), None]] {
        let mut msr = MsrScript::new();
        msr.push_back(part(&slots, Instant::now()));
        let b = FakeBackend { msr, seen: Vec::new() };
        assert!(IntelMsrProvider::with_backend(b, 6, 0x9A, cores(1)).is_err());
    }
}
