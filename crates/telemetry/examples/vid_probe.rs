//! Dev probe (needs an elevated terminal and PawnIO): AMD per-core requested VID and SVI plane telemetry.
//! Usage: vid_probe [--samples <n>] [--interval-ms <ms>] [--modules <dir>]
use std::path::PathBuf;
use std::time::{Duration, Instant};
use telemetry::amd_zen::{MSR_PSTATE_0, PawnioBackend, ZenBackend, resolve_module_dir};

const MSR_PSTATE_CUR_REQ: u32 = 0xC001_0293;
const SMN_ADDRS: [u32; 4] = [0x5A008, 0x5A00C, 0x5A010, 0x5A014];

fn v_svi2(vid: u64) -> f64 {
    1.55 - 0.00625 * vid as f64
}

// SVI3 constants from irusanov/ZenStates-Core, Utils.cs `VidToVoltageSVI3`:
// https://raw.githubusercontent.com/irusanov/ZenStates-Core/master/Utils.cs  =>  Math.Round(0.245 + vid * 0.005, 3)
// (The 9-bit VID `(data >> 6) & 0x1FF` there is read from SMN 0x73014 in `GetCurrentHwVid`, not from a P-state MSR.)
fn v_svi3(vid: u64) -> f64 {
    ((0.245 + vid as f64 * 0.005) * 1000.0).round() / 1000.0
}

fn smn_v(r: u32) -> f64 {
    v_svi2(u64::from((r >> 16) & 0xFF))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut samples = 20u32;
    let mut interval_ms = 500u64;
    let mut modules: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--samples" => samples = args.next().ok_or("--samples needs a value")?.parse()?,
            "--interval-ms" => interval_ms = args.next().ok_or("--interval-ms needs a value")?.parse()?,
            "--modules" => modules = Some(args.next().ok_or("--modules needs a value")?.into()),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let cpu = &platform::cached().cpu;
    println!("cpu: {} / {} family={:#x} model={:#x}", cpu.vendor, cpu.brand, cpu.family, cpu.model);
    if cpu.vendor != "AuthenticAMD" || !(0x17..=0x1A).contains(&cpu.family) {
        println!("not an AMD Zen (family 0x17..=0x1A) CPU; nothing to probe");
        return Ok(());
    }

    let topo = platform::Topology::detect()?;
    let cores: Vec<(u32, platform::LogicalProcessor)> =
        topo.cores.iter().filter_map(|c| c.lps.first().map(|lp| (c.id, *lp))).collect();
    let dir = resolve_module_dir(modules.as_deref());
    println!("module dir: {}", dir.display());
    let mut be = PawnioBackend::open(&dir)?;

    println!("-- first sample ({} cores)", cores.len());
    for &(id, lp) in &cores {
        let mut vals = [None, None];
        for (i, msr) in [MSR_PSTATE_CUR_REQ, MSR_PSTATE_0].into_iter().enumerate() {
            let mut out = [0u64; 1];
            match be.read_msrs_on(lp, &[msr], &mut out) {
                Ok(_) => vals[i] = Some(out[0]),
                Err(e) => println!("core {id} msr {msr:#x}: {e}"),
            }
        }
        let fmt_v = |v: u64| {
            let vid = (v >> 14) & 0xFF;
            format!("vid={vid} V_svi2={:.3} V_svi3={:.3}", v_svi2(vid), v_svi3(vid))
        };
        if let Some(v) = vals[0] {
            println!("core {id} 0xC0010293 {v:#018x} {} fid8={} fid12={}", fmt_v(v), v & 0xFF, v & 0xFFF);
        }
        if let Some(v) = vals[1] {
            println!("core {id} P0 {v:#018x} {}", fmt_v(v));
        }
    }

    println!("-- SMN");
    for addr in SMN_ADDRS {
        match be.read_smn(addr) {
            Ok(r) if addr == 0x5A008 => println!("smn {addr:#x} = {r:#010x}"),
            Ok(r) => println!("smn {addr:#x} = {r:#010x} V={:.3} iddcor={}", smn_v(r), r & 0xFF),
            Err(e) => println!("smn {addr:#x}: {e}"),
        }
    }

    println!("-- samples");
    let start = Instant::now();
    for _ in 0..samples {
        std::thread::sleep(Duration::from_millis(interval_ms));
        let mut vids = Vec::new();
        let mut vids3 = Vec::new();
        for &(_, lp) in &cores {
            let mut out = [0u64; 1];
            if be.read_msrs_on(lp, &[MSR_PSTATE_CUR_REQ], &mut out).is_ok() {
                vids.push(v_svi2((out[0] >> 14) & 0xFF));
                vids3.push(v_svi3((out[0] >> 14) & 0xFF));
            }
        }
        let mn3 = vids3.iter().copied().fold(f64::MAX, f64::min);
        let mx3 = vids3.iter().copied().fold(f64::MIN, f64::max);
        let mut smn = |a: u32| be.read_smn(a).map_or_else(|_| "err".to_string(), |r| format!("{:.3}", smn_v(r)));
        let (s0c, s10, s14) = (smn(0x5A00C), smn(0x5A010), smn(0x5A014));
        let t = start.elapsed().as_secs_f64();
        if vids.is_empty() {
            println!("t={t:.1} no vid  smn 0c={s0c} 10={s10} 14={s14}");
            continue;
        }
        let min = vids.iter().copied().fold(f64::MAX, f64::min);
        let max = vids.iter().copied().fold(f64::MIN, f64::max);
        let avg = vids.iter().sum::<f64>() / vids.len() as f64;
        println!(
            "t={t:.1} vid min/avg/max V_svi2 = {min:.3}/{avg:.3}/{max:.3}  V_svi3 min/max = {mn3:.3}/{mx3:.3}  \
             smn 0c={s0c} 10={s10} 14={s14}"
        );
    }
    println!(
        "compare with HWiNFO 'Core VIDs' and 'CPU Core Voltage (SVI2 TFN)'/'VDDCR_CPU'; run a CPU load in another terminal to see VID move"
    );
    Ok(())
}
