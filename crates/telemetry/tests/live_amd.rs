use std::path::PathBuf;
use std::time::{Duration, Instant};
use telemetry::amd_zen::*;
use telemetry::TelemetryProvider;

fn module_dir() -> PathBuf {
    match std::env::var_os(MODULE_DIR_ENV) {
        Some(v) if !v.is_empty() => PathBuf::from(v),
        _ => panic!("{MODULE_DIR_ENV} must point to the directory containing {MODULE_FILE}"),
    }
}

fn first_lp() -> platform::LogicalProcessor {
    platform::Topology::detect().expect("topology").cores[0].lps[0]
}

#[test]
#[ignore = "needs PawnIO installed, admin and AMD Zen"]
fn pinned_counters_monotonic() {
    let dir = module_dir();
    let mut b = PawnioBackend::open(&dir).expect("open backend");
    let lp = first_lp();
    let mut a = [0u64; 2];
    b.read_msrs_on(lp, &[MSR_MPERF_RO, MSR_APERF_RO], &mut a).expect("read 1");
    std::thread::sleep(Duration::from_millis(10));
    let mut c = [0u64; 2];
    b.read_msrs_on(lp, &[MSR_MPERF_RO, MSR_APERF_RO], &mut c).expect("read 2");
    assert!(c[0] > a[0], "MPERF {} !> {}", c[0], a[0]);
    assert!(c[1] > a[1], "APERF {} !> {}", c[1], a[1]);

    let blob = std::fs::read(dir.join(MODULE_FILE)).expect("read blob");
    let mut ex = pawnio::Library::load().expect("load").open().expect("open");
    ex.load_module(&blob).expect("load_module");
    assert!(matches!(ex.load_module(&blob), Err(pawnio::Error::AlreadyLoaded)));
}

#[test]
#[ignore = "needs PawnIO installed, admin and AMD Zen"]
fn p0_matches_mperf_rate() {
    let mut b = PawnioBackend::open(&module_dir()).expect("open backend");
    let lp = first_lp();
    let mut v = [0u64; 1];
    b.read_msrs_on(lp, &[MSR_PSTATE_0], &mut v).expect("pstate");
    let p0 = decode_pstate_mhz(platform::cached().cpu.family, v[0]).expect("P0 decodes");

    let _pin = platform::pin_current_thread_scoped(lp).expect("pin");
    let mut m0 = [0u64; 1];
    b.read_msrs_on(lp, &[MSR_MPERF_RO], &mut m0).expect("mperf 0");
    let t0 = Instant::now();
    let mut acc = 0u64;
    while t0.elapsed() < Duration::from_millis(200) {
        acc = std::hint::black_box(acc.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407));
    }
    let mut m1 = [0u64; 1];
    b.read_msrs_on(lp, &[MSR_MPERF_RO], &mut m1).expect("mperf 1");
    let dt_us = t0.elapsed().as_secs_f64() * 1e6;
    let rate = (m1[0] - m0[0]) as f64 / dt_us;
    eprintln!("P0 {p0} MHz, measured MPERF rate {rate:.1} MHz");
    assert!((rate - p0).abs() <= p0 * 0.10, "MPERF rate {rate} not within 10% of P0 {p0}");
}

#[test]
#[ignore = "needs PawnIO installed, admin and AMD Zen 9950X3D"]
fn provider_samples_sane() {
    let mut p = AmdZenProvider::open(&module_dir()).expect("open provider");
    eprintln!("{:?}", p.info());
    assert!(p.info().tctl, "tctl must be available");
    assert!(p.info().p0_mhz.is_some(), "P0 must decode");
    p.sample();
    let mut sample_ms = Vec::new();
    let mut last = Vec::new();
    for _ in 0..5 {
        std::thread::sleep(Duration::from_millis(200));
        last = p.sample();
        sample_ms.push(last.iter().find(|r| r.channel == "amd.sample_ms").map_or(f64::NAN, |r| r.value));
    }
    for r in &last {
        eprintln!("{:<28} {:>10.1}", r.channel, r.value);
    }
    let mut eff = 0;
    for r in &last {
        if r.channel.ends_with("_eff_clock") {
            eff += 1;
            assert!(r.value > 0.0 && r.value <= 7000.0, "{} = {}", r.channel, r.value);
        } else if r.channel.ends_with("_power") {
            assert!((0.0..=80.0).contains(&r.value), "{} = {}", r.channel, r.value);
        }
    }
    assert!(eff > 0, "no eff_clock readings");
    if p.info().family == 0x1A {
        assert!(p.info().hw_pstate, "hw_pstate must be available on Zen5");
        let (mut req, mut vid) = (0, 0);
        for r in &last {
            if r.channel.ends_with("_req_clock") {
                req += 1;
                assert!((400.0..=7000.0).contains(&r.value), "{} = {}", r.channel, r.value);
            } else if r.channel.ends_with("_vid") {
                vid += 1;
                assert!((0.5..=1.6).contains(&r.value), "{} = {}", r.channel, r.value);
            }
        }
        assert!(req > 0 && vid > 0, "missing req_clock ({req}) or vid ({vid}) readings");
    }
    let get = |id: &str| last.iter().find(|r| r.channel == id).unwrap_or_else(|| panic!("missing {id}")).value;
    assert!((3.0..=400.0).contains(&get("amd.package_power")));
    assert!((15.0..=110.0).contains(&get("amd.tctl")));
    assert_eq!(p.info().ccds, vec![0, 1], "expected CCD 0 and 1 on the 9950X3D");
    let tctl = get("amd.tctl");
    for id in ["amd.ccd0_temp", "amd.ccd1_temp"] {
        let c = get(id);
        eprintln!("{id} = {c:.1} C (Tctl {tctl:.1} C)");
        assert!((15.0..=110.0).contains(&c), "{id} = {c}");
        assert!((c - tctl).abs() <= 25.0, "{id} = {c} too far from Tctl {tctl}");
    }
    assert_eq!(p.info().smu_table, Some(0x0062_0205), "SMU channels must be active on the 9950X3D");
    let smu: Vec<f64> = [
        "amd.ppt_power_limit",
        "amd.tdc_current",
        "amd.tdc_current_limit",
        "amd.edc_current",
        "amd.edc_current_limit",
    ]
    .iter()
    .map(|id| {
        let v = get(id);
        eprintln!("SMU {id} = {v:.2}");
        v
    })
    .collect();
    assert!(smu[0].is_finite() && smu[0] > 0.0, "PPT limit {}", smu[0]);
    assert!(smu[2].is_finite() && smu[2] > 0.0, "TDC limit {}", smu[2]);
    assert!(smu[4].is_finite() && smu[4] > 0.0, "EDC limit {}", smu[4]);
    assert!((0.0..=smu[2]).contains(&smu[1]), "TDC {} vs limit {}", smu[1], smu[2]);
    assert!((0.0..=smu[4]).contains(&smu[3]), "EDC {} vs limit {}", smu[3], smu[4]);
    let mean = sample_ms.iter().sum::<f64>() / sample_ms.len() as f64;
    eprintln!("mean sample_ms {mean:.3}");
    assert!(mean < 10.0, "mean sample_ms {mean}");
}

use telemetry::hwerr::HwErrorSource;
use telemetry::hwerr::mca::McaPoller;

#[test]
#[ignore = "needs PawnIO installed, admin and AMD Zen"]
fn mca_open_and_baseline() {
    let mut m = McaPoller::open(&module_dir()).expect("open mca");
    assert!(m.banks() > 0);
    eprintln!("mca banks: {}", m.banks());
    let first = m.poll();
    eprintln!("baseline hits: {}", first.len());
    for e in &first {
        eprintln!("  raw={:#018x} bank={:?} lp={:?} preexisting={} {}", e.mci_status.unwrap_or(0), e.bank, e.lp, e.preexisting, e.detail);
        assert!(e.preexisting);
    }
}

#[test]
#[ignore = "needs PawnIO installed, admin and AMD Zen"]
fn mca_and_zen_provider_coexist() {
    let dir = module_dir();
    let mut zen = AmdZenProvider::open(&dir).expect("open zen");
    let mut mca = McaPoller::open(&dir).expect("open mca while zen is open");
    zen.sample();
    std::thread::sleep(Duration::from_millis(50));
    let r = zen.sample();
    assert!(r.iter().any(|x| x.channel == "amd.sample_ms"));
    let f = mca.finish();
    eprintln!("coexist ok; finish() returned {} events", f.len());
}

#[test]
#[ignore = "needs PawnIO installed, admin and AMD Zen"]
fn mca_finish_under_load() {
    let mut mca = McaPoller::open(&module_dir()).expect("open mca");
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    let spinners: Vec<_> = (0..n)
        .map(|_| {
            let s = stop.clone();
            std::thread::spawn(move || {
                let mut acc = 1u64;
                while !s.load(std::sync::atomic::Ordering::Relaxed) {
                    for _ in 0..10_000 {
                        acc = std::hint::black_box(acc.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407));
                    }
                }
                acc
            })
        })
        .collect();
    std::thread::sleep(Duration::from_millis(500));
    let mut ms = Vec::new();
    for _ in 0..10 {
        let t = Instant::now();
        let _ = mca.finish();
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    for s in spinners {
        let _ = s.join();
    }
    let min = ms.iter().copied().fold(f64::INFINITY, f64::min);
    let max = ms.iter().copied().fold(0.0, f64::max);
    eprintln!("MCA finish() under load: min {min:.2} ms, max {max:.2} ms, all {ms:?}");
}

#[test]
#[ignore = "needs PawnIO installed, admin and AMD Zen"]
fn smca_read_probe() {
    let dir = resolve_module_dir(Some(&match std::env::var_os(MODULE_DIR_ENV) {
        Some(v) if !v.is_empty() => PathBuf::from(v),
        _ => PathBuf::from("D:/Apps/release_0_2_12"),
    }));
    let mut b = PawnioBackend::open(&dir).expect("open backend");
    let lps: Vec<platform::LogicalProcessor> = platform::Topology::detect().expect("topology").cores.iter().flat_map(|c| c.lps.iter().copied()).collect();
    let mut caps = Vec::new();
    for &lp in &lps {
        let mut v = [0u64; 1];
        let r = b.read_msrs_on(lp, &[0x179], &mut v);
        caps.push((lp, r.ok().map(|_| v[0] & 0xFF)));
    }
    let line: Vec<String> = caps.iter().map(|(lp, c)| format!("{}:{}={}", lp.group, lp.number, c.map_or("err".to_string(), |c| c.to_string()))).collect();
    eprintln!("MCG_CAP count per LP: {}", line.join(" "));
    let mut picked = vec![lps[0]];
    for want in [32u64, 7] {
        if let Some((lp, _)) = caps.iter().find(|(_, c)| *c == Some(want))
            && !picked.contains(lp)
        {
            picked.push(*lp);
        }
    }
    let mut msrs: Vec<u32> = vec![0x10, 0x1B, 0x179, 0x17A, 0x17B, 0xC001_0015, 0x400, 0x401, 0x402, 0x403];
    for bank in [0u32, 1, 5, 15, 16, 31] {
        for off in [0u32, 1, 3, 4, 5, 6] {
            msrs.push(0xC000_2000 + 0x10 * bank + off);
        }
    }
    for lp in picked {
        eprintln!("--- LP {}:{} ---", lp.group, lp.number);
        for &m in &msrs {
            let mut v = [0u64; 1];
            match b.read_msrs_on(lp, &[m], &mut v) {
                Ok(_) => eprintln!("{}:{} msr {m:#x} -> Ok({:#x})", lp.group, lp.number, v[0]),
                Err(e) => eprintln!("{}:{} msr {m:#x} -> Err({e:?})", lp.group, lp.number),
            }
        }
        let mut a = [0u64; 1];
        let mut c = [0u64; 1];
        let _ = b.read_msrs_on(lp, &[0x10], &mut a);
        let _ = b.read_msrs_on(lp, &[0x10], &mut c);
        eprintln!("TSC twice: {:#x} -> {:#x} changed={}", a[0], c[0], a[0] != c[0]);
    }
}
