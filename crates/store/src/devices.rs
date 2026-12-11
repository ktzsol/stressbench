//! Interpretation of `runs.devices_json`: which GPU a run stressed and which telemetry device reads it.
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The GPU a run stressed, with the telemetry device it was matched to.
#[derive(Debug, Clone, PartialEq)]
pub struct StressedGpu {
    /// Device name as the workload saw it.
    pub name: String,
    /// Graphics API the workload used: "vulkan", "d3d12", ... (None in old rows: treat as Vulkan).
    pub api: Option<String>,
    /// GPU index as the `device` param counts it: DXGI high-performance order on Windows (software adapters
    /// skipped; the same GPU in both APIs), Vulkan enumeration order elsewhere.
    pub vulkan_index: Option<u32>,
    /// D3D12 adapter index (DXGI high-performance order, software adapters skipped).
    pub d3d12_index: Option<u32>,
    /// PCI address as the workload reported it.
    pub pci_bus_id: Option<String>,
    /// Device LUID (hex), recorded for a future DXGI/ADLX path.
    pub luid: Option<String>,
    /// Matched telemetry device channel prefix, e.g. "nvml.gpu0_".
    pub telemetry_prefix: Option<String>,
    /// "pci" or "name" when matched.
    pub matched_by: Option<&'static str>,
}

impl StressedGpu {
    /// ("D3D12", d3d12_index) when api == "d3d12", else ("Vulkan", vulkan_index); index "?" when absent.
    pub fn api_and_index(&self) -> (&'static str, String) {
        let idx = |i: Option<u32>| i.map_or("?".to_string(), |i| i.to_string());
        if self.api.as_deref() == Some("d3d12") { ("D3D12", idx(self.d3d12_index)) } else { ("Vulkan", idx(self.vulkan_index)) }
    }
}

/// True for GPU-class workload ids (the store has no class column): id starts with "gpu.", or is `bench.gpu`.
pub fn is_gpu_workload(workload_id: &str) -> bool {
    in_family(workload_id, "gpu.")
}

/// True when `workload_id` belongs to the workload family with the id prefix `prefix` (dot included, e.g. "cpu."): its
/// own id starts with it, or it is a benchmark of that family (`bench.cpu` is in "cpu.").
pub(crate) fn in_family(workload_id: &str, prefix: &str) -> bool {
    analysis::bench::family_prefix(workload_id) == prefix
}

/// "DDDD...:BB:DD.F" hex (any case, any domain width) -> (domain, bus, device, function).
pub(crate) fn parse_pci_bus_id(s: &str) -> Option<(u32, u32, u32, u32)> {
    let (rest, func) = s.trim().rsplit_once('.')?;
    let mut parts = rest.split(':');
    let (domain, bus, dev) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() {
        return None;
    }
    let hex = |t: &str| {
        if t.is_empty() || !t.bytes().all(|b| b.is_ascii_hexdigit()) {
            None
        } else {
            u32::from_str_radix(t, 16).ok()
        }
    };
    Some((hex(domain)?, hex(bus)?, hex(dev)?, hex(func)?))
}

/// One role of a composite (sys.*) run, from devices_json "workload"."roles"[] (workloads-sys describe(), lib.rs:482-506).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoleInfo {
    /// "gpu" | "mem" | "cpu".
    pub role: String,
    /// Sub-workload id.
    pub workload: String,
    /// First worker index running this role.
    pub first_worker: u32,
    /// Number of workers running this role.
    pub workers: u32,
    /// Unit of the role's ops.
    pub ops_unit: String,
    /// Resolved sub params (gpu: includes the injected "device").
    pub params: Value,
}

/// `devices` = devices_json object. Some(roles in stored order) iff "workload"."roles" is a non-empty array whose every
/// entry has string role/workload/ops_unit, u32 first_worker/workers, and any `params` (missing -> Value::Null).
/// Any malformed entry gives None (the whole parse fails). Extra keys (e.g. "version") are ignored.
pub fn roles_of(devices: &Value) -> Option<Vec<RoleInfo>> {
    let arr = devices.get("workload")?.get("roles")?.as_array()?;
    if arr.is_empty() {
        return None;
    }
    let u32_of = |e: &Value, k: &str| e.get(k).and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok());
    let str_of = |e: &Value, k: &str| e.get(k).and_then(Value::as_str).map(str::to_string);
    arr.iter()
        .map(|e| {
            Some(RoleInfo {
                role: str_of(e, "role")?,
                workload: str_of(e, "workload")?,
                first_worker: u32_of(e, "first_worker")?,
                workers: u32_of(e, "workers")?,
                ops_unit: str_of(e, "ops_unit")?,
                params: e.get("params").cloned().unwrap_or(Value::Null),
            })
        })
        .collect()
}

/// Parse `runs.devices_json` and call [`roles_of`]; NULL or a parse error gives None.
pub fn roles_of_json(devices_json: Option<&str>) -> Option<Vec<RoleInfo>> {
    let v: Value = serde_json::from_str(devices_json?).ok()?;
    roles_of(&v)
}

/// `devices` is the devices_json object {"telemetry": [TelemetryDevice..], "workload": {..}}.
/// None unless "workload"."kind" == "gpu"; for a composite (sys.*) workload (has "roles") the GPU role's description
/// ("workload"."info", worker 0 = the GPU worker) is used, and None when there is no GPU role. A benchmark (has
/// "parts", `bench.gpu`) carries the description of the GPU it stresses in "workload"."info" as well.
pub fn stressed_gpu(devices: &Value) -> Option<StressedGpu> {
    let wl = devices.get("workload")?;
    let w = if wl.get("roles").is_some() {
        if !roles_of(devices)?.iter().any(|r| r.role == "gpu") {
            return None;
        }
        wl.get("info")?.as_object()?
    } else if wl.get("parts").is_some() {
        wl.get("info")?.as_object()?
    } else {
        wl.as_object()?
    };
    if w.get("kind")?.as_str()? != "gpu" {
        return None;
    }
    let str_of = |k: &str| w.get(k).and_then(Value::as_str).map(str::to_string);
    let name = str_of("name").unwrap_or_default();
    let pci_bus_id = str_of("pci_bus_id");
    let index_of = |k: &str| w.get(k).and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok());
    let mut g = StressedGpu {
        name,
        api: str_of("api"),
        vulkan_index: index_of("vulkan_index"),
        d3d12_index: index_of("d3d12_index"),
        pci_bus_id,
        luid: str_of("luid"),
        telemetry_prefix: None,
        matched_by: None,
    };
    let candidates: Vec<&Value> = devices
        .get("telemetry")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter(|d| d.get("provider").and_then(Value::as_str) == Some("nvml")).collect())
        .unwrap_or_default();
    let prefix_of = |d: &Value| d.get("channel_prefix").and_then(Value::as_str).map(str::to_string);
    match g.pci_bus_id.as_deref().and_then(parse_pci_bus_id) {
        Some(want) => {
            // A valid PCI address that matches nothing means the stressed GPU has no telemetry: no name fallback.
            let hit = candidates.iter().find(|d| {
                d.get("pci_bus_id").and_then(Value::as_str).and_then(parse_pci_bus_id) == Some(want)
            });
            if let Some(p) = hit.and_then(|d| prefix_of(d)) {
                g.telemetry_prefix = Some(p);
                g.matched_by = Some("pci");
            }
        }
        None => {
            let wn = g.name.trim();
            let same: Vec<&&Value> = candidates
                .iter()
                .filter(|d| d.get("name").and_then(Value::as_str).is_some_and(|n| n.trim().eq_ignore_ascii_case(wn)))
                .collect();
            if let [only] = same.as_slice()
                && let Some(p) = prefix_of(only)
            {
                g.telemetry_prefix = Some(p);
                g.matched_by = Some("name");
            }
        }
    }
    Some(g)
}

/// Parse `runs.devices_json` and call [`stressed_gpu`]; parse errors give None.
pub fn stressed_gpu_json(devices_json: Option<&str>) -> Option<StressedGpu> {
    let v: Value = serde_json::from_str(devices_json?).ok()?;
    stressed_gpu(&v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tele(prefix: &str, name: &str, pci: Option<&str>) -> Value {
        json!({"provider": "nvml", "channel_prefix": prefix, "name": name, "pci_bus_id": pci})
    }

    fn dev(workload_pci: Option<&str>, name: &str, tele: Vec<Value>) -> Value {
        json!({
            "telemetry": tele,
            "workload": {"kind": "gpu", "name": name, "vulkan_index": 1, "pci_bus_id": workload_pci, "luid": null}
        })
    }

    #[test]
    fn parses_pci() {
        assert_eq!(parse_pci_bus_id("00000000:01:00.0"), Some((0, 1, 0, 0)));
        assert_eq!(parse_pci_bus_id("0000:01:00.0"), Some((0, 1, 0, 0)));
        assert_eq!(parse_pci_bus_id("00000000:0A:1F.7"), Some((0, 0xA, 0x1F, 7)));
        assert_eq!(parse_pci_bus_id("00000000:0a:1f.7"), Some((0, 0xA, 0x1F, 7)));
        assert_eq!(parse_pci_bus_id("garbage"), None);
        assert_eq!(parse_pci_bus_id("00:01.0"), None);
        assert_eq!(parse_pci_bus_id(""), None);
    }

    #[test]
    fn pci_match_picks_right_device_and_ignores_domain_width() {
        let d = dev(
            Some("00000000:0A:00.0"),
            "RTX",
            vec![tele("nvml.gpu0_", "RTX", Some("0000:01:00.0")), tele("nvml.gpu1_", "RTX", Some("0000:0a:00.0"))],
        );
        let g = stressed_gpu(&d).unwrap();
        assert_eq!(g.telemetry_prefix.as_deref(), Some("nvml.gpu1_"));
        assert_eq!(g.matched_by, Some("pci"));
        assert_eq!(g.vulkan_index, Some(1));
    }

    #[test]
    fn api_and_index_per_api() {
        let d = dev(Some("00000000:0A:00.0"), "RTX", vec![]);
        assert_eq!(stressed_gpu(&d).unwrap().api_and_index(), ("Vulkan", "1".to_string()));
        let d = json!({"telemetry": [], "workload": {"kind": "gpu", "name": "RTX", "api": "d3d12", "d3d12_index": 0}});
        let g = stressed_gpu(&d).unwrap();
        assert_eq!((g.api.as_deref(), g.vulkan_index, g.d3d12_index), (Some("d3d12"), None, Some(0)));
        assert_eq!(g.api_and_index(), ("D3D12", "0".to_string()));
        let d = json!({"telemetry": [], "workload": {"kind": "gpu", "name": "RTX", "api": "d3d12"}});
        assert_eq!(stressed_gpu(&d).unwrap().api_and_index(), ("D3D12", "?".to_string()));
        let d = json!({"telemetry": [], "workload": {"kind": "gpu", "name": "RTX", "api": "vulkan", "vulkan_index": 2}});
        assert_eq!(stressed_gpu(&d).unwrap().api_and_index(), ("Vulkan", "2".to_string()));
        let d = json!({"telemetry": [], "workload": {"kind": "gpu", "name": "RTX"}});
        assert_eq!(stressed_gpu(&d).unwrap().api_and_index(), ("Vulkan", "?".to_string()));
    }

    #[test]
    fn name_fallback_when_workload_pci_missing() {
        let d = dev(None, "RTX 5080", vec![tele("nvml.gpu0_", "rtx 5080 ", None), tele("nvml.gpu1_", "Other", None)]);
        let g = stressed_gpu(&d).unwrap();
        assert_eq!((g.telemetry_prefix.as_deref(), g.matched_by), (Some("nvml.gpu0_"), Some("name")));
    }

    #[test]
    fn ambiguous_name_is_unmatched() {
        let d = dev(None, "RTX", vec![tele("nvml.gpu0_", "RTX", None), tele("nvml.gpu1_", "RTX", None)]);
        let g = stressed_gpu(&d).unwrap();
        assert_eq!((g.telemetry_prefix, g.matched_by), (None, None));
    }

    #[test]
    fn valid_pci_without_match_does_not_fall_back_to_name() {
        let d = dev(Some("0000:05:00.0"), "RTX", vec![tele("nvml.gpu0_", "RTX", Some("0000:01:00.0"))]);
        let g = stressed_gpu(&d).unwrap();
        assert_eq!((g.telemetry_prefix, g.matched_by), (None, None));
    }

    #[test]
    fn non_gpu_kind_or_missing_workload_is_none() {
        assert!(stressed_gpu(&json!({"workload": {"kind": "mock"}})).is_none());
        assert!(stressed_gpu(&json!({"telemetry": []})).is_none());
        assert!(stressed_gpu_json(Some("not json")).is_none());
        assert!(stressed_gpu_json(None).is_none());
    }

    #[test]
    fn gpu_workload_ids() {
        assert!(is_gpu_workload("gpu.fp32"));
        assert!(!is_gpu_workload("cpu.int"));
    }

    #[test]
    fn benchmarks_are_in_their_family() {
        assert!(is_gpu_workload("bench.gpu"));
        for id in ["bench.cpu", "bench.memory", "bench.storage", "sys.power", "gpu"] {
            assert!(!is_gpu_workload(id), "{id}");
        }
        assert!(in_family("bench.cpu", "cpu.") && in_family("cpu.heat", "cpu.") && !in_family("bench.gpu", "cpu."));
        assert!(in_family("bench.storage", "storage.") && in_family("bench.memory", "mem."));
    }

    #[test]
    fn a_benchmark_description_hands_over_its_gpu_info_only_with_a_gpu() {
        let with = json!({"workload": {"parts": [], "info": {"kind": "gpu", "name": "RTX", "api": "d3d12", "d3d12_index": 1}}});
        let g = stressed_gpu(&with).expect("gpu");
        assert_eq!((g.name.as_str(), g.api_and_index()), ("RTX", ("D3D12", "1".to_string())));
        assert!(stressed_gpu(&json!({"workload": {"parts": [], "info": null}})).is_none());
        assert!(stressed_gpu(&json!({"workload": {"parts": []}})).is_none());
    }
}
