use super::backend::reason_bits;
use super::*;
use nvml_wrapper::bitmasks::device::ThrottleReasons as T;
use nvml_wrapper::error::{Bits, NvmlError};
use std::collections::{HashMap, HashSet};

struct FakeBackend {
    count: Result<u32, String>,
    /// Devices whose `device()` call fails.
    bad_devices: HashSet<u32>,
    /// Per-(index, metric) result; missing = NotSupported.
    values: HashMap<(u32, GpuMetric), Result<f64, ReadError>>,
    /// Devices whose `read()` fails outright.
    outer_fail: HashSet<u32>,
    /// Per-index (max_gen, max_width, device_max_gen, device_max_width); missing = all None.
    caps: HashMap<u32, Caps>,
}

type Caps = (Option<u32>, Option<u32>, Option<u32>, Option<u32>);

impl FakeBackend {
    fn new(count: u32) -> Self {
        Self {
            count: Ok(count),
            bad_devices: HashSet::new(),
            values: HashMap::new(),
            outer_fail: HashSet::new(),
            caps: HashMap::new(),
        }
    }

    fn with_caps(mut self, index: u32, caps: Caps) -> Self {
        self.caps.insert(index, caps);
        self
    }

    fn with(mut self, index: u32, metric: GpuMetric, v: f64) -> Self {
        self.values.insert((index, metric), Ok(v));
        self
    }
}

impl NvmlBackend for FakeBackend {
    fn device_count(&mut self) -> Result<u32, NvmlOpenError> {
        self.count.clone().map_err(NvmlOpenError::Call)
    }

    fn device(&mut self, index: u32) -> Result<GpuDevice, NvmlOpenError> {
        if self.bad_devices.contains(&index) {
            return Err(NvmlOpenError::Call(format!("device {index} gone")));
        }
        let mut d = GpuDevice {
            index,
            name: format!("Fake GPU {index}"),
            pci_bus_id: format!("0000:0{index}:00.0"),
            ..Default::default()
        };
        if let Some(&(g, w, dg, dw)) = self.caps.get(&index) {
            (d.pcie_max_gen, d.pcie_max_width, d.pcie_device_max_gen, d.pcie_device_max_width) = (g, w, dg, dw);
        }
        Ok(d)
    }

    fn read(&mut self, index: u32, metrics: &[GpuMetric]) -> Result<Vec<Result<f64, ReadError>>, ReadError> {
        if self.outer_fail.contains(&index) {
            return Err(ReadError::Failed("GPU lost".into()));
        }
        Ok(metrics
            .iter()
            .map(|m| self.values.get(&(index, *m)).cloned().unwrap_or(Err(ReadError::NotSupported)))
            .collect())
    }
}

fn basic(index: u32, b: FakeBackend) -> FakeBackend {
    b.with(index, GpuMetric::GraphicsClock, 2700.0)
        .with(index, GpuMetric::Power, 250.5)
        .with(index, GpuMetric::Temperature, 61.0)
        .with(index, GpuMetric::ClockReasons, 0.0)
}

fn get(r: &[Reading], id: &str) -> Option<f64> {
    r.iter().find(|x| x.channel == id).map(|x| x.value)
}

#[test]
fn unsupported_and_failed_are_omitted_with_table_units() {
    let mut b = basic(0, FakeBackend::new(1));
    b.values.insert((0, GpuMetric::Fan), Err(ReadError::NotSupported));
    b.values.insert((0, GpuMetric::PcieGen), Err(ReadError::Failed("boom".into())));
    let p = NvmlProvider::with_backend(b).unwrap();
    let ch = p.channels();
    let find = |id: &str| ch.iter().find(|c| c.id == id);
    assert!(find("nvml.gpu0_fan").is_none());
    assert!(find("nvml.gpu0_pcie_gen").is_none());
    assert!(find("nvml.gpu0_sm_clock").is_none());
    let clk = find("nvml.gpu0_graphics_clock").unwrap();
    assert_eq!((clk.unit.as_str(), clk.kind), ("MHz", ChannelKind::ClockMhz));
    let pw = find("nvml.gpu0_power").unwrap();
    assert_eq!((pw.unit.as_str(), pw.kind), ("W", ChannelKind::PowerW));
    let t = find("nvml.gpu0_temp").unwrap();
    assert_eq!((t.unit.as_str(), t.kind), ("C", ChannelKind::TemperatureC));
    let sm = find("nvml.sample_ms").unwrap();
    assert_eq!((sm.unit.as_str(), sm.kind), ("ms", ChannelKind::Other));
    assert_eq!(ch.last().unwrap().id, "nvml.sample_ms");
    // ClockReasons kept: derived flags follow it directly.
    let pos = ch.iter().position(|c| c.id == "nvml.gpu0_clock_reasons").unwrap();
    assert_eq!(ch[pos + 1].id, "nvml.gpu0_limit_power");
    assert_eq!(ch[pos + 2].id, "nvml.gpu0_limit_thermal");
    assert_eq!(ch[pos + 3].id, "nvml.gpu0_limit_hw");
    assert_eq!(ch[pos + 4].id, "nvml.gpu0_limit_board");
    assert_eq!(ch[pos + 5].id, "nvml.gpu0_limit_reliability");
    assert_eq!(p.info().channels, ch.len() - 1);
    let skipped = &p.info().skipped;
    assert!(skipped.contains(&(0, GpuMetric::Fan, ReadError::NotSupported)));
    assert!(skipped.contains(&(0, GpuMetric::PcieGen, ReadError::Failed("boom".into()))));
    let text = p.info().skipped_summary().unwrap();
    assert!(text.contains("gpu0 fan (not supported)") && text.contains("gpu0 pcie_gen (boom)"), "{text}");
}

#[test]
fn channels_stable_and_samples_within_channels() {
    let mut p = NvmlProvider::with_backend(basic(1, basic(0, FakeBackend::new(2)))).unwrap();
    let before: Vec<String> = p.channels().iter().map(|c| c.id.clone()).collect();
    for _ in 0..3 {
        let r = p.sample();
        assert!(!r.is_empty());
        for x in &r {
            assert!(before.contains(&x.channel), "{} not in channels()", x.channel);
        }
    }
    let after: Vec<String> = p.channels().iter().map(|c| c.id.clone()).collect();
    assert_eq!(before, after);
}

#[test]
fn clock_reason_flags() {
    let cases = [(0x4 | 0x40, 1.0, 1.0, 0.0), (0x80, 1.0, 0.0, 0.0), (0, 0.0, 0.0, 0.0), (0x8, 0.0, 0.0, 1.0)];
    for (bits, power, thermal, hw) in cases {
        let b = FakeBackend::new(1).with(0, GpuMetric::GraphicsClock, 1.0).with(0, GpuMetric::ClockReasons, bits as f64);
        let mut p = NvmlProvider::with_backend(b).unwrap();
        let r = p.sample();
        assert_eq!(get(&r, "nvml.gpu0_clock_reasons"), Some(bits as f64));
        assert_eq!(get(&r, "nvml.gpu0_limit_power"), Some(power), "bits {bits:#x}");
        assert_eq!(get(&r, "nvml.gpu0_limit_thermal"), Some(thermal), "bits {bits:#x}");
        assert_eq!(get(&r, "nvml.gpu0_limit_hw"), Some(hw), "bits {bits:#x}");
    }
}

#[test]
fn values_pass_through() {
    let mut p = NvmlProvider::with_backend(basic(0, FakeBackend::new(1))).unwrap();
    let r = p.sample();
    assert_eq!(get(&r, "nvml.gpu0_power"), Some(250.5));
    assert_eq!(get(&r, "nvml.gpu0_graphics_clock"), Some(2700.0));
}

#[test]
fn sample_time_errors_are_local() {
    let mut p = NvmlProvider::with_backend(basic(1, basic(0, FakeBackend::new(2)))).unwrap();
    // Inner error: only that reading disappears.
    p.backend.values.insert((0, GpuMetric::Power), Err(ReadError::Failed("transient".into())));
    let r = p.sample();
    assert!(get(&r, "nvml.gpu0_power").is_none());
    assert!(get(&r, "nvml.gpu0_temp").is_some());
    assert!(get(&r, "nvml.gpu1_power").is_some());
    // Outer error: the whole device disappears; other device and sample_ms stay.
    p.backend.outer_fail.insert(0);
    let r = p.sample();
    assert!(r.iter().all(|x| !x.channel.starts_with("nvml.gpu0_")));
    assert!(get(&r, "nvml.gpu1_temp").is_some());
    assert!(get(&r, "nvml.sample_ms").is_some());
}

#[test]
fn open_failures() {
    assert!(matches!(NvmlProvider::with_backend(FakeBackend::new(0)), Err(NvmlOpenError::NoDevices)));
    // Every metric unsupported on every device.
    assert!(matches!(NvmlProvider::with_backend(FakeBackend::new(2)), Err(NvmlOpenError::NoDevices)));
    let mut b = FakeBackend::new(1);
    b.count = Err("driver gone".into());
    assert!(matches!(NvmlProvider::with_backend(b), Err(NvmlOpenError::Call(m)) if m == "driver gone"));
}

#[test]
fn bad_device_is_skipped_not_fatal() {
    let mut b = basic(0, FakeBackend::new(2));
    b.bad_devices.insert(1);
    let p = NvmlProvider::with_backend(b).unwrap();
    assert!(p.channels().iter().all(|c| !c.id.starts_with("nvml.gpu1_")));
    assert_eq!(p.info().skipped_devices.len(), 1);
    assert_eq!(p.info().skipped_devices[0].0, 1);
    assert!(p.info().skipped_devices[0].1.contains("device 1 gone"));
    assert_eq!(p.info().devices.len(), 1);

    // Probe-time outer failure skips the device too.
    let mut b = basic(0, FakeBackend::new(2));
    b.outer_fail.insert(1);
    let p = NvmlProvider::with_backend(b).unwrap();
    assert_eq!(p.info().skipped_devices.len(), 1);
    assert!(p.info().skipped_devices[0].1.contains("GPU lost"));
}

#[test]
fn two_devices_keep_order_and_prefixes() {
    let p = NvmlProvider::with_backend(basic(1, basic(0, FakeBackend::new(2)))).unwrap();
    let ids: Vec<String> = p.channels().into_iter().map(|c| c.id).collect();
    let first1 = ids.iter().position(|i| i.starts_with("nvml.gpu1_")).unwrap();
    let last0 = ids.iter().rposition(|i| i.starts_with("nvml.gpu0_")).unwrap();
    assert!(last0 < first1);
    assert!(ids[..first1].iter().all(|i| i.starts_with("nvml.gpu0_")));
    assert_eq!(p.info().devices.iter().map(|d| d.index).collect::<Vec<_>>(), vec![0, 1]);
    assert_eq!(p.name(), "nvml");
    assert!(p.info().summary().starts_with("2 GPU: Fake GPU 0, Fake GPU 1, "));
}

#[test]
fn devices_report_prefix_name_and_pci() {
    let b = basic(1, basic(0, FakeBackend::new(2)));
    let p = NvmlProvider::with_backend(b).unwrap();
    let d = p.devices();
    assert_eq!(d.len(), 2);
    assert_eq!(
        d[1],
        TelemetryDevice {
            provider: "nvml".into(),
            channel_prefix: "nvml.gpu1_".into(),
            name: "Fake GPU 1".into(),
            pci_bus_id: Some("0000:01:00.0".into()),
            pcie: None,
        }
    );
    assert_eq!(d[0].channel_prefix, "nvml.gpu0_");
    assert_eq!(d[0].pci_bus_id.as_deref(), Some("0000:00:00.0"));
}

#[test]
fn devices_map_pcie_caps() {
    let b = basic(1, basic(0, FakeBackend::new(2))).with_caps(0, (Some(4), Some(16), Some(5), Some(16)));
    let d = NvmlProvider::with_backend(b).unwrap().devices();
    assert_eq!(
        d[0].pcie,
        Some(PcieCaps { max_gen: Some(4), max_width: Some(16), device_max_gen: Some(5), device_max_width: Some(16) })
    );
    assert_eq!(d[1].pcie, None);
}

#[test]
fn parse_bus_id_forms() {
    assert_eq!(parse_bus_id("00000000:0A:00.0"), Some((0, 10, 0, 0)));
    assert_eq!(parse_bus_id("0000:01:00.0"), Some((0, 1, 0, 0)));
    assert_eq!(parse_bus_id("00000000:ff:1b.3"), Some((0, 255, 27, 3)));
    assert_eq!(parse_bus_id("garbage"), None);
    assert_eq!(parse_bus_id(""), None);
    assert_eq!(parse_bus_id("0000:zz:00.0"), None);
    assert_eq!(parse_bus_id_bdf("00000000:0A:00.0"), Some((10, 0, 0)));
}

#[test]
#[ignore]
fn live_pcie_links_reports_gpu() {
    let links = pcie_links();
    assert!(links.iter().any(|l| l.max_gen.is_some()), "{links:?}");
}

#[test]
fn core_voltage_channel_is_optional_and_drops_only_failed_samples() {
    // Absent without NVAPI: probe failure omits the channel, nothing else changes.
    let p = NvmlProvider::with_backend(basic(0, FakeBackend::new(1))).unwrap();
    assert!(p.channels().iter().all(|c| c.id != "nvml.gpu0_core_voltage"));
    // Present: V / VoltageV, right after the temperature channel.
    let mut p = NvmlProvider::with_backend(basic(0, FakeBackend::new(1)).with(0, GpuMetric::CoreVoltage, 0.845)).unwrap();
    let ch = p.channels();
    let v = ch.iter().find(|c| c.id == "nvml.gpu0_core_voltage").unwrap();
    assert_eq!((v.unit.as_str(), v.kind), ("V", ChannelKind::VoltageV));
    let pos = ch.iter().position(|c| c.id == "nvml.gpu0_temp").unwrap();
    assert_eq!(ch[pos + 1].id, "nvml.gpu0_core_voltage");
    assert_eq!(get(&p.sample(), "nvml.gpu0_core_voltage"), Some(0.845));
    // A read failing after the probe only drops that sample.
    p.backend.values.insert((0, GpuMetric::CoreVoltage), Err(ReadError::Failed("the driver reported 0 V".into())));
    let r = p.sample();
    assert!(get(&r, "nvml.gpu0_core_voltage").is_none());
    assert!(get(&r, "nvml.gpu0_temp").is_some());
    assert!(p.channels().iter().any(|c| c.id == "nvml.gpu0_core_voltage"));
}

#[test]
#[ignore = "needs an NVIDIA GPU + driver"]
fn live_core_voltage_channel_samples_in_range() {
    let mut p = NvmlProvider::open().expect("open provider");
    assert!(
        p.channels().iter().any(|c| c.id == "nvml.gpu0_core_voltage"),
        "nvml.gpu0_core_voltage missing; skipped: {:?}",
        p.info().skipped
    );
    let r = p.sample();
    let v = get(&r, "nvml.gpu0_core_voltage").expect("a core voltage sample");
    assert!((0.3..1.5).contains(&v), "core voltage {v} V");
}

#[test]
fn reason_bits_keeps_raw_mask() {
    assert_eq!(reason_bits(Ok(T::GPU_IDLE | T::SW_POWER_CAP)), Ok(0x5));
    assert_eq!(reason_bits(Err(NvmlError::IncorrectBits(Bits::U64(0x601)))), Ok(0x601));
    assert_eq!(reason_bits(Err(NvmlError::IncorrectBits(Bits::U32(0x200)))), Ok(0x200));
    assert_eq!(reason_bits(Err(NvmlError::NotSupported)), Err(ReadError::NotSupported));
    assert!(matches!(reason_bits(Err(NvmlError::GpuLost)), Err(ReadError::Failed(_))));
}

#[test]
fn board_and_reliability_flags_decode() {
    // (bits, power, thermal, hw, board, reliability)
    let cases = [
        (0x200u64, 0.0, 0.0, 0.0, 1.0, 0.0),
        (0x400, 0.0, 0.0, 0.0, 0.0, 1.0),
        (0x7FF, 1.0, 1.0, 1.0, 1.0, 1.0),
        (0x0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0x601, 0.0, 0.0, 0.0, 1.0, 1.0),
    ];
    for (bits, power, thermal, hw, board, rel) in cases {
        let b = FakeBackend::new(1).with(0, GpuMetric::GraphicsClock, 1.0).with(0, GpuMetric::ClockReasons, bits as f64);
        let mut p = NvmlProvider::with_backend(b).unwrap();
        let r = p.sample();
        assert_eq!(get(&r, "nvml.gpu0_clock_reasons"), Some(bits as f64), "bits {bits:#x}");
        let flags = ["limit_power", "limit_thermal", "limit_hw", "limit_board", "limit_reliability"];
        for (flag, want) in flags.iter().zip([power, thermal, hw, board, rel]) {
            assert_eq!(get(&r, &format!("nvml.gpu0_{flag}")), Some(want), "{flag} for bits {bits:#x}");
        }
    }
    let b = FakeBackend::new(1).with(0, GpuMetric::ClockReasons, 0x601 as f64);
    let r = NvmlProvider::with_backend(b).unwrap().sample();
    assert_eq!(get(&r, "nvml.gpu0_clock_reasons"), Some(1537.0));
}

#[test]
fn clock_reason_channels_keep_ids_units_and_kinds() {
    let p = NvmlProvider::with_backend(basic(0, FakeBackend::new(1))).unwrap();
    let ch = p.channels();
    let pos = ch.iter().position(|c| c.id == "nvml.gpu0_clock_reasons").unwrap();
    assert_eq!((ch[pos].unit.as_str(), ch[pos].kind), ("bits", ChannelKind::Other));
    for (k, flag) in ["limit_power", "limit_thermal", "limit_hw", "limit_board", "limit_reliability"].iter().enumerate() {
        let c = &ch[pos + 1 + k];
        assert_eq!(c.id, format!("nvml.gpu0_{flag}"));
        assert_eq!((c.unit.as_str(), c.kind), ("", ChannelKind::Other));
    }
}

#[test]
fn violation_counters_are_optional_and_quiet() {
    let mut b = basic(0, FakeBackend::new(1))
        .with(0, GpuMetric::ViolPower, 219.685)
        .with(0, GpuMetric::ViolBoardLimit, 0.0);
    b.values.insert((0, GpuMetric::ViolSyncBoost), Err(ReadError::Failed("boom".into())));
    let mut p = NvmlProvider::with_backend(b).unwrap();
    let ch = p.channels();
    for id in ["nvml.gpu0_viol_power", "nvml.gpu0_viol_board"] {
        let c = ch.iter().find(|c| c.id == id).unwrap_or_else(|| panic!("missing {id}"));
        assert_eq!((c.unit.as_str(), c.kind), ("ms", ChannelKind::Counter), "{id}");
    }
    for other in ["viol_thermal", "viol_sync_boost", "viol_low_util", "viol_reliability", "viol_total_app_clocks"] {
        assert!(ch.iter().all(|c| c.id != format!("nvml.gpu0_{other}")), "{other}");
    }
    let skipped = &p.info().skipped;
    assert!(skipped.contains(&(0, GpuMetric::ViolSyncBoost, ReadError::Failed("boom".into()))));
    assert!(skipped.iter().all(|(_, m, e)| !(m.is_violation() && *e == ReadError::NotSupported)));
    assert_eq!(get(&p.sample(), "nvml.gpu0_viol_power"), Some(219.685));
    // No Viol* id may end in "_limit" (GUI limit-line rule) or be a power channel (engine abort keys on PowerW).
    for c in ch.iter().filter(|c| c.id.contains("_viol_")) {
        assert!(!c.id.ends_with("_limit") && c.kind != ChannelKind::PowerW, "{}", c.id);
    }
}
