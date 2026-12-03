//! Dev probe (needs an elevated terminal and PawnIO): reads the AMD SMU PM table through the RyzenSMU module at
//! idle, one-thread and all-core load, and compares PPT/TDC/THM/EDC against RAPL and Tctl.
//! Usage: smu_pm_probe [--samples <n>] [--interval-ms <ms>] [--modules <dir>] [--csv <path>]
//! It sends only SMU query messages (version, table address, table transfer) and never writes registers or changes
//! any setting.
use std::error::Error;
use std::fs::File;
use std::hint::black_box;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use telemetry::amd_zen::{
    MSR_PKG_ENERGY_STAT, MSR_PWR_UNIT, PCI_MUTEX_NAME, PawnioBackend, SMN_THM_TCON_CUR_TMP, ZenBackend, decode_tctl,
    energy_delta, energy_unit_joules, resolve_module_dir,
};

const MODULE_FILE: &str = "RyzenSMU.bin";
const KNOWN_VERSION: u64 = 0x0062_0205;
const KNOWN_QWORDS: usize = 307;
const KNOWN_FLOATS: usize = 613;
const UNKNOWN_QWORDS: usize = 512;
const MIN_INTERVAL_MS: u64 = 250;
const BLOCKS: [usize; 5] = [301, 317, 333, 349, 365];

const PPT_LIM: usize = 2;
const PPT: usize = 3;
const TDC_LIM: usize = 8;
const TDC: usize = 9;
const THM_LIM: usize = 10;
const THM: usize = 11;
const SOCKET_PWR: usize = 20;
const EDC_LIM: usize = 63;
const EDC: usize = 64;

/// Read-only wrapper: only the five allowed ioctls are reachable.
struct Smu {
    exec: pawnio::Executor,
    pci: Option<platform::NamedMutex>,
}

impl Smu {
    fn open(module_dir: &Path) -> Result<Smu, Box<dyn Error>> {
        let lib = pawnio::Library::load()?;
        let mut exec = lib.open()?;
        let path = module_dir.join(MODULE_FILE);
        let blob = std::fs::read(&path).map_err(|e| format!("module file missing: {}: {e}", path.display()))?;
        exec.load_module(&blob)?;
        let pci = platform::NamedMutex::open_or_create(PCI_MUTEX_NAME).ok();
        if pci.is_none() {
            println!("warning: could not open the PCI mutex; SMU messages are sent without it");
        }
        Ok(Smu { exec, pci })
    }

    /// The only call site of `execute`; every caller passes one of the five allowed ioctl names.
    fn call(exec: &mut pawnio::Executor, name: &'static str, out: &mut [u64]) -> Result<usize, Box<dyn Error>> {
        Ok(exec.execute(name, &[], out)?)
    }

    fn code_name(&mut self) -> Result<i64, Box<dyn Error>> {
        let mut out = [0u64; 1];
        let n = Self::call(&mut self.exec, "ioctl_get_code_name", &mut out)?;
        if n < 1 {
            return Err("ioctl_get_code_name returned no value".into());
        }
        Ok(out[0] as i64)
    }

    fn smu_version(&mut self) -> Result<u64, Box<dyn Error>> {
        let _g = match &self.pci {
            Some(m) => Some(m.try_lock(Duration::from_millis(100)).ok_or("PCI mutex busy")?),
            None => None,
        };
        let mut out = [0u64; 1];
        let n = Self::call(&mut self.exec, "ioctl_get_smu_version", &mut out)?;
        if n < 1 {
            return Err("ioctl_get_smu_version returned no value".into());
        }
        Ok(out[0])
    }

    fn resolve(&mut self) -> Result<(u64, u64), Box<dyn Error>> {
        let _g = match &self.pci {
            Some(m) => Some(m.try_lock(Duration::from_millis(100)).ok_or("PCI mutex busy")?),
            None => None,
        };
        let mut out = [0u64; 2];
        let n = Self::call(&mut self.exec, "ioctl_resolve_pm_table", &mut out)?;
        if n < 2 {
            return Err(format!("ioctl_resolve_pm_table returned {n} values").into());
        }
        Ok((out[0], out[1]))
    }

    fn snapshot(&mut self, qwords: usize, known: bool) -> Result<Vec<f32>, Box<dyn Error>> {
        let _g = match &self.pci {
            Some(m) => Some(m.try_lock(Duration::from_millis(100)).ok_or("PCI mutex busy")?),
            None => None,
        };
        let mut none: [u64; 0] = [];
        Self::call(&mut self.exec, "ioctl_update_pm_table", &mut none)?;
        let mut out = vec![0u64; qwords];
        let n = Self::call(&mut self.exec, "ioctl_read_pm_table", &mut out)?.min(qwords);
        let mut v = Vec::with_capacity(2 * n);
        for q in &out[..n] {
            v.push(f32::from_bits(*q as u32));
            v.push(f32::from_bits((*q >> 32) as u32));
        }
        if known {
            v.truncate(KNOWN_FLOATS);
        }
        Ok(v)
    }
}

/// Spinning load; threads are always stopped and joined on drop.
struct Load {
    stop: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
}

impl Load {
    fn start(n: usize) -> Load {
        let stop = Arc::new(AtomicBool::new(false));
        let handles = (0..n)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut x = 1u64;
                    while !stop.load(Ordering::Relaxed) {
                        x = black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
                    }
                })
            })
            .collect();
        Load { stop, handles }
    }
}

impl Drop for Load {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

struct Row {
    rapl: f64,
    tctl: f64,
    d: Vec<f32>,
}

struct Phase {
    name: &'static str,
    rows: Vec<Row>,
    ok: u32,
    failed: u32,
    /// Wall time of each snapshot call (mutex + update + read), ms.
    snap_ms: Vec<f64>,
}

fn g(d: &[f32], i: usize) -> f64 {
    d.get(i).map_or(f64::NAN, |v| f64::from(*v))
}

fn mean(it: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = it.filter(|v| v.is_finite()).fold((0.0, 0u32), |(s, n), v| (s + v, n + 1));
    if n == 0 { f64::NAN } else { s / f64::from(n) }
}

fn min_max(it: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    it.filter(|v| v.is_finite()).fold(None, |a, v| match a {
        None => Some((v, v)),
        Some((lo, hi)) => Some((lo.min(v), hi.max(v))),
    })
}

fn pmean(p: &Phase, i: usize) -> f64 {
    mean(p.rows.iter().map(|r| g(&r.d, i)))
}

fn ok_warn(b: bool) -> &'static str {
    if b { "OK" } else { "WARN" }
}

fn rapl_watts(be: &mut PawnioBackend, lp: platform::LogicalProcessor, unit: f64, prev: &mut Option<(u64, Instant)>) -> f64 {
    let mut out = [0u64; 1];
    match be.read_msrs_on(lp, &[MSR_PKG_ENERGY_STAT], &mut out) {
        Ok(t) => {
            let w = prev.map_or(f64::NAN, |(p, pt)| {
                let dt = t.duration_since(pt).as_secs_f64();
                if dt > 0.0 { energy_delta(p, out[0]) as f64 * unit / dt } else { f64::NAN }
            });
            *prev = Some((out[0], t));
            w
        }
        Err(_) => f64::NAN,
    }
}

struct Ctx<'a> {
    smu: &'a mut Smu,
    be: &'a mut PawnioBackend,
    lp0: platform::LogicalProcessor,
    unit: f64,
    qwords: usize,
    known: bool,
    samples: u32,
    interval: Duration,
    csv: &'a mut Option<File>,
}

fn run_phase(cx: &mut Ctx<'_>, name: &'static str, threads: usize, warmup: Duration) -> Result<Phase, Box<dyn Error>> {
    println!("-- phase {name} (load threads: {threads})");
    let _load = if threads > 0 { Some(Load::start(threads)) } else { None };
    std::thread::sleep(warmup);
    let mut prev = None;
    rapl_watts(cx.be, cx.lp0, cx.unit, &mut prev);
    let mut ph = Phase { name, rows: Vec::new(), ok: 0, failed: 0, snap_ms: Vec::new() };
    let mut consecutive = 0;
    for k in 1..=cx.samples {
        std::thread::sleep(cx.interval);
        let rapl = rapl_watts(cx.be, cx.lp0, cx.unit, &mut prev);
        let t_snap = Instant::now();
        let snap = cx.smu.snapshot(cx.qwords, cx.known);
        ph.snap_ms.push(t_snap.elapsed().as_secs_f64() * 1e3);
        let d = match snap {
            Ok(d) => d,
            Err(e) => {
                println!("sample {k}: {e}");
                ph.failed += 1;
                consecutive += 1;
                if consecutive >= 3 {
                    return Err(format!("phase {name}: 3 consecutive snapshot failures").into());
                }
                continue;
            }
        };
        consecutive = 0;
        ph.ok += 1;
        let tctl = cx.be.read_smn(SMN_THM_TCON_CUR_TMP).map_or(f64::NAN, decode_tctl);
        let na = |v: f64| if v.is_finite() { format!("{v:.1}") } else { "n/a".to_string() };
        println!(
            "{name} {k}  PPT={:.1}/{:.1}W TDC={:.1}/{:.1}A THM={:.1}/{:.1}C EDC={:.1}/{:.1}A SOCK={:.1}  RAPL={} W  Tctl={} C",
            g(&d, PPT),
            g(&d, PPT_LIM),
            g(&d, TDC),
            g(&d, TDC_LIM),
            g(&d, THM),
            g(&d, THM_LIM),
            g(&d, EDC),
            g(&d, EDC_LIM),
            g(&d, SOCKET_PWR),
            na(rapl),
            na(tctl)
        );
        if let Some(f) = cx.csv.as_mut() {
            let cols: Vec<String> = d.iter().map(|v| v.to_string()).collect();
            writeln!(f, "{name},{k},{rapl},{tctl},{}", cols.join(","))?;
        }
        ph.rows.push(Row { rapl, tctl, d });
    }
    Ok(ph)
}

fn summarize(phases: &[Phase]) {
    println!("== summary");
    for p in phases {
        let (lo, hi) = min_max(p.snap_ms.iter().copied()).unwrap_or((f64::NAN, f64::NAN));
        let m = mean(p.snap_ms.iter().copied());
        println!("phase {}: ok={} failed={} snapshot ms min/mean/max = {lo:.2}/{m:.2}/{hi:.2}", p.name, p.ok, p.failed);
        println!(
            "  mean PPT={:.1} TDC={:.1} THM={:.1} EDC={:.1} SOCK={:.1} RAPL={:.1} Tctl={:.1}",
            pmean(p, PPT),
            pmean(p, TDC),
            pmean(p, THM),
            pmean(p, EDC),
            pmean(p, SOCKET_PWR),
            mean(p.rows.iter().map(|r| r.rapl)),
            mean(p.rows.iter().map(|r| r.tctl))
        );
    }

    println!("== checks");
    let all = |i: usize| phases.iter().flat_map(move |p| p.rows.iter().map(move |r| g(&r.d, i)));
    let consts: Vec<String> = [PPT_LIM, TDC_LIM, THM_LIM, EDC_LIM]
        .iter()
        .map(|&i| min_max(all(i)).map_or(f64::NAN, |(lo, hi)| hi - lo))
        .map(|s| format!("{s:.4}"))
        .collect();
    let const_ok = [PPT_LIM, TDC_LIM, THM_LIM, EDC_LIM].iter().all(|&i| min_max(all(i)).is_some_and(|(lo, hi)| hi - lo < 0.01));
    println!("{} limits constant (spread d2,d8,d10,d63 = {})", ok_warn(const_ok), consts.join(", "));
    for (i, exp, label) in [(PPT_LIM, 200.0, "PPT_LIM"), (TDC_LIM, 160.0, "TDC_LIM"), (THM_LIM, 95.0, "THM_LIM"), (EDC_LIM, 225.0, "EDC_LIM")] {
        let m = mean(all(i));
        let good = (m - exp).abs() <= 0.5;
        println!("{} {label} d{i} mean={m:.2} expected {exp}{}", ok_warn(good), if good { "" } else { "  (BIOS/PBO may differ)" });
    }
    for p in phases {
        let (a, b) = (pmean(p, PPT), mean(p.rows.iter().map(|r| r.rapl)));
        let good = (a - b).abs() <= (0.1 * b.abs()).max(5.0);
        println!("{} {}: PPT mean {a:.1} vs RAPL mean {b:.1}", ok_warn(good), p.name);
    }
    for p in phases {
        let (a, b) = (pmean(p, THM), mean(p.rows.iter().map(|r| r.tctl)));
        println!("{} {}: THM mean {a:.1} vs Tctl mean {b:.1}", ok_warn((a - b).abs() <= 3.0), p.name);
    }
    for (i, label) in [(PPT, "PPT d3"), (TDC, "TDC d9")] {
        let m: Vec<f64> = phases.iter().map(|p| pmean(p, i)).collect();
        let inc = m.len() == 3 && m[0] < m[1] && m[1] < m[2];
        println!("{} {label} increases idle < 1T < allcore ({m:.1?})", ok_warn(inc));
    }
    match min_max(all(EDC)) {
        Some((lo, hi)) if hi - lo < 1e-6 => println!("EDC d64 constant {lo:.2}: EDC value static -> not live"),
        Some((lo, hi)) => println!("EDC d64 range {lo:.2}..{hi:.2}: EDC value varies -> possibly live"),
        None => println!("EDC d64: no data"),
    }
    for p in phases {
        println!("d20 - d3 {}: {:.2}", p.name, pmean(p, SOCKET_PWR) - pmean(p, PPT));
    }

    println!("== discovery");
    let (Some(idle), Some(full)) = (phases.first(), phases.last()) else { return };
    let len = idle.rows.iter().chain(full.rows.iter()).map(|r| r.d.len()).max().unwrap_or(0);
    let changed: Vec<(usize, f64, f64)> = (0..len)
        .filter_map(|i| {
            let (a, b) = (pmean(idle, i), pmean(full, i));
            (a.is_finite() && b.is_finite() && (b - a).abs() > 0.5_f64.max(0.2 * a.abs())).then_some((i, a, b))
        })
        .collect();
    let mut s = 0;
    while s < changed.len() {
        let mut e = s;
        while e + 1 < changed.len() && changed[e + 1].0 == changed[e].0 + 1 {
            e += 1;
        }
        let head: Vec<String> = changed[s..=e].iter().take(4).map(|(i, a, b)| format!("d{i}: {a:.2}->{b:.2}")).collect();
        println!("[{}..={}] {}", changed[s].0, changed[e].0, head.join("  "));
        s = e + 1;
    }
    for b0 in BLOCKS {
        for p in [idle, full] {
            let vals = p.rows.iter().flat_map(|r| (b0..b0 + 16).map(move |i| g(&r.d, i)));
            match min_max(vals) {
                Some((lo, hi)) => {
                    let m = mean(p.rows.iter().flat_map(|r| (b0..b0 + 16).map(move |i| g(&r.d, i))));
                    println!("block {b0}..={} {}: min/mean/max = {lo:.2}/{m:.2}/{hi:.2}", b0 + 15, p.name);
                }
                None => println!("block {b0}..={} {}: no data", b0 + 15, p.name),
            }
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut samples = 12u32;
    let mut interval_ms = 500u64;
    let mut modules: Option<PathBuf> = None;
    let mut csv_path: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--samples" => samples = args.next().ok_or("--samples needs a value")?.parse()?,
            "--interval-ms" => interval_ms = args.next().ok_or("--interval-ms needs a value")?.parse()?,
            "--modules" => modules = Some(args.next().ok_or("--modules needs a value")?.into()),
            "--csv" => csv_path = Some(args.next().ok_or("--csv needs a value")?.into()),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    if interval_ms < MIN_INTERVAL_MS {
        println!("note: --interval-ms clamped to {MIN_INTERVAL_MS} (max 4 Hz polling)");
        interval_ms = MIN_INTERVAL_MS;
    }

    let cpu = &platform::cached().cpu;
    println!("cpu: {} / {} family={:#x} model={:#x}", cpu.vendor, cpu.brand, cpu.family, cpu.model);
    if cpu.vendor != "AuthenticAMD" || !(0x17..=0x1A).contains(&cpu.family) {
        println!("not an AMD Zen (family 0x17..=0x1A) CPU; nothing to probe");
        return Ok(());
    }

    let dir = resolve_module_dir(modules.as_deref());
    println!("module dir: {}", dir.display());
    let mut smu = Smu::open(&dir)?;
    let mut be = PawnioBackend::open(&dir)?;

    let code = smu.code_name()?;
    println!("code name: {code}");
    if code < 0 {
        println!("CPU_Undefined; not sending any SMU message");
        return Ok(());
    }
    let v = smu.smu_version()?;
    println!("smu version: {v:#010x} ({}.{}.{})", (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF);
    let (ver, base) = smu.resolve()?;
    println!("pm table version: {ver:#010x} base: {base:#x}");
    let known = ver == KNOWN_VERSION;
    let qwords = if known { KNOWN_QWORDS } else { UNKNOWN_QWORDS };
    if !known {
        println!("UNVERIFIED table version: named fields may be wrong");
    }

    let topo = platform::Topology::detect()?;
    let lp0 = topo.cores.first().and_then(|c| c.lps.first()).copied().ok_or("no logical processor found")?;
    let mut o = [0u64; 1];
    be.read_msrs_on(lp0, &[MSR_PWR_UNIT], &mut o)?;
    let unit = energy_unit_joules(o[0]);
    println!("rapl energy unit: {unit:e} J");

    let mut csv = match &csv_path {
        Some(p) => {
            let mut f = File::create(p)?;
            let cols: Vec<String> = (0..if known { KNOWN_FLOATS } else { 2 * qwords }).map(|i| format!("d{i}")).collect();
            writeln!(f, "phase,k,rapl_w,tctl_c,{}", cols.join(","))?;
            Some(f)
        }
        None => None,
    };
    let all_threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let mut cx = Ctx {
        smu: &mut smu,
        be: &mut be,
        lp0,
        unit,
        qwords,
        known,
        samples,
        interval: Duration::from_millis(interval_ms),
        csv: &mut csv,
    };
    let mut phases = Vec::new();
    for (name, threads, warm) in [("idle", 0, 2), ("1T", 1, 3), ("allcore", all_threads, 3)] {
        phases.push(run_phase(&mut cx, name, threads, Duration::from_secs(warm))?);
    }
    summarize(&phases);
    if phases.iter().any(|p| p.ok == 0) {
        return Err("a phase had no successful snapshots".into());
    }
    Ok(())
}
