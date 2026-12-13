use std::time::Duration;
use telemetry::TelemetryProvider;
use telemetry::nvml::NvmlProvider;

#[test]
#[ignore = "needs an NVIDIA GPU + driver"]
fn provider_samples_sane() {
    let mut p = NvmlProvider::open().expect("open provider");
    eprintln!("{:?}", p.info());
    let ids: Vec<String> = p.channels().into_iter().map(|c| c.id).collect();
    for want in [
        "graphics_clock",
        "power",
        "temp",
        "util",
        "pstate",
        "pcie_replay",
        "clock_reasons",
        "limit_power",
        "limit_thermal",
        "limit_hw",
        "limit_board",
        "limit_reliability",
    ] {
        let id = format!("nvml.gpu0_{want}");
        assert!(ids.contains(&id), "missing {id}; skipped: {:?}", p.info().skipped);
    }
    p.sample();
    let mut sample_ms = Vec::new();
    let mut last = Vec::new();
    for _ in 0..5 {
        std::thread::sleep(Duration::from_millis(200));
        last = p.sample();
        sample_ms.push(last.iter().find(|r| r.channel == "nvml.sample_ms").map_or(f64::NAN, |r| r.value));
    }
    for r in &last {
        eprintln!("{:<28} {:>10.1}", r.channel, r.value);
    }
    eprintln!("skipped: {:?}", p.info().skipped);
    let get = |id: &str| last.iter().find(|r| r.channel == id).unwrap_or_else(|| panic!("missing {id}")).value;
    let clk = get("nvml.gpu0_graphics_clock");
    assert!(clk > 0.0 && clk <= 4000.0, "graphics_clock {clk}");
    assert!((10.0..=110.0).contains(&get("nvml.gpu0_temp")));
    assert!((0.0..=1000.0).contains(&get("nvml.gpu0_power")));
    assert!((0.0..=100.0).contains(&get("nvml.gpu0_util")));
    let mean = sample_ms.iter().sum::<f64>() / sample_ms.len() as f64;
    eprintln!("mean sample_ms {mean:.3}");
    assert!(mean < 10.0, "mean sample_ms {mean}");
}
