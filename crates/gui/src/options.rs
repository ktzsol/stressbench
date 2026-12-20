//! The options the run-setup screen shows per built-in workload. Every other param of a built-in workload is hidden
//! and always sent at its schema default (see `FormState::build_params_shown`).

/// How the GUI shows one workload param.
pub(crate) enum Widget {
    /// Enum param: (schema value, display name), in display order. Must list exactly the schema's enum values.
    Choice(&'static [(&'static str, &'static str)]),
    /// Integer/number param shown as a DragValue with this suffix ("" for none); range from the schema.
    Number(&'static str),
    /// Integer MiB param shown and edited in whole GiB (value = GiB x 1024).
    MibAsGib,
    /// Boolean param shown as a checkbox.
    Toggle,
    /// Storage folder param: the existing `volume_picker`.
    Drive,
    /// GPU index param (`device` / sys.power `gpu_device`): GPU-name drop-down, shown only with 2+ GPUs.
    Gpu,
}

/// One shown param: schema key, consumer label, widget.
pub(crate) struct Shown {
    pub key: &'static str,
    pub label: &'static str,
    pub widget: Widget,
}

const fn shown_entry(key: &'static str, label: &'static str, widget: Widget) -> Shown {
    Shown { key, label, widget }
}

const API: Widget = Widget::Choice(&[("d3d12", "D3D12"), ("vulkan", "Vulkan")]);
const RW: Widget = Widget::Choice(&[("read", "Read"), ("write", "Write")]);

static CPU_HEAT: [Shown; 1] = [shown_entry(
    "isa",
    "Instruction set",
    Widget::Choice(&[("auto", "Auto"), ("sse2", "SSE2"), ("avx2", "AVX2"), ("avx512", "AVX-512")]),
)];
static CPU_CLOCK: [Shown; 1] = [shown_entry(
    "method",
    "Load",
    Widget::Choice(&[("cycle", "Cycle"), ("hash", "Hash"), ("mix", "Mix"), ("sort", "Sort"), ("chase", "Chase")]),
)];
static MEM_BANDWIDTH: [Shown; 1] = [shown_entry(
    "kernel",
    "Access",
    Widget::Choice(&[
        ("read", "Read"),
        ("write", "Write"),
        ("copy", "Copy"),
        ("write_nt", "Write NT"),
        ("copy_nt", "Copy NT"),
    ]),
)];
static MEM_STABILITY: [Shown; 1] = [shown_entry("memory_pct", "Memory to test", Widget::Number(" %"))];
static STORAGE_THROUGHPUT: [Shown; 2] = [shown_entry("dir", "Drive to test", Widget::Drive), shown_entry("kernel", "Access", RW)];
static STORAGE_RESPONSIVENESS: [Shown; 2] = [
    shown_entry("dir", "Drive to test", Widget::Drive),
    shown_entry("kernel", "Access", Widget::Choice(&[("read", "Read"), ("write", "Write"), ("mixed", "Mixed")])),
];
static STORAGE_SUSTAINED: [Shown; 2] =
    [shown_entry("dir", "Drive to test", Widget::Drive), shown_entry("file_mib", "Amount to write", Widget::MibAsGib)];
static SYS_POWER: [Shown; 1] = [shown_entry("gpu_device", "GPU", Widget::Gpu)];
static GPU_COMPUTE: [Shown; 2] = [
    shown_entry("math", "Math", Widget::Choice(&[("fp32", "FP32"), ("fp16", "FP16"), ("int32", "INT32")])),
    shown_entry("device", "GPU", Widget::Gpu),
];
static GPU_HEAT: [Shown; 1] = [shown_entry("device", "GPU", Widget::Gpu)];
/// gpu.raster and gpu.ray share one option list.
static GPU_FRAME: [Shown; 3] = [
    shown_entry("api", "API", API),
    shown_entry("device", "GPU", Widget::Gpu),
    shown_entry("visible", "Show window", Widget::Toggle),
];
static GPU_VRAM: [Shown; 2] =
    [shown_entry("device", "GPU", Widget::Gpu), shown_entry("vram_pct", "VRAM to test", Widget::Number(" %"))];
static GPU_BANDWIDTH: [Shown; 1] = [shown_entry("device", "GPU", Widget::Gpu)];
static GPU_MIXED: [Shown; 1] = [shown_entry("device", "GPU", Widget::Gpu)];
static GPU_PCIE: [Shown; 1] = [shown_entry("device", "GPU", Widget::Gpu)];

/// The approved options of a built-in workload, in display order; None = not curated (plugins): show every field as
/// today.
pub(crate) fn shown(workload_id: &str) -> Option<&'static [Shown]> {
    Some(match workload_id {
        "cpu.heat" => &CPU_HEAT,
        "cpu.clock" => &CPU_CLOCK,
        "cpu.memory" => &[],
        "mem.bandwidth" => &MEM_BANDWIDTH,
        "mem.latency" => &[],
        "mem.stability" => &MEM_STABILITY,
        "storage.throughput" => &STORAGE_THROUGHPUT,
        "storage.responsiveness" => &STORAGE_RESPONSIVENESS,
        "storage.sustained" => &STORAGE_SUSTAINED,
        "sys.power" => &SYS_POWER,
        "gpu.compute" => &GPU_COMPUTE,
        "gpu.heat" => &GPU_HEAT,
        "gpu.raster" | "gpu.ray" => &GPU_FRAME,
        "gpu.vram" => &GPU_VRAM,
        "gpu.bandwidth" => &GPU_BANDWIDTH,
        "gpu.mixed" => &GPU_MIXED,
        "gpu.pcie" => &GPU_PCIE,
        // A fixed benchmark has no options on the Stress page.
        id if analysis::bench::is_benchmark(id) => &[],
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::{Widget, shown};
    use crate::controller::{RunController, default_registry};
    use std::collections::BTreeSet;

    #[test]
    fn every_builtin_workload_is_curated_and_matches_its_schema() {
        let all = RunController::new(default_registry().unwrap()).descriptors();
        let (benches, descriptors): (Vec<_>, Vec<_>) = all.into_iter().partition(|d| analysis::bench::is_benchmark(&d.id));
        assert_eq!(descriptors.len(), 18, "built-in workload count changed: curate the new one");
        assert_eq!(benches.len(), if cfg!(windows) { 4 } else { 3 }, "fixed benchmark count changed");
        for d in &descriptors {
            let list = shown(&d.id).unwrap_or_else(|| panic!("{} is not curated", d.id));
            let props = d.params_schema["properties"].as_object().expect("properties");
            for e in list {
                let p = props.get(e.key).unwrap_or_else(|| panic!("{}: no param {}", d.id, e.key));
                let ty = p["type"].as_str().unwrap_or("");
                match &e.widget {
                    Widget::Choice(opts) => {
                        let want: BTreeSet<&str> = p["enum"]
                            .as_array()
                            .unwrap_or_else(|| panic!("{}.{} has no enum", d.id, e.key))
                            .iter()
                            .map(|v| v.as_str().unwrap())
                            .collect();
                        let have: BTreeSet<&str> = opts.iter().map(|(v, _)| *v).collect();
                        assert_eq!(have.len(), opts.len(), "{}.{}: duplicate values", d.id, e.key);
                        assert_eq!(have, want, "{}.{}: enum values differ from the schema", d.id, e.key);
                    }
                    Widget::Number(_) => assert!(matches!(ty, "integer" | "number"), "{}.{}: {ty}", d.id, e.key),
                    Widget::MibAsGib => {
                        assert_eq!(ty, "integer", "{}.{}", d.id, e.key);
                        assert!(e.key.ends_with("_mib"), "{}.{}", d.id, e.key);
                    }
                    Widget::Toggle => assert_eq!(ty, "boolean", "{}.{}", d.id, e.key),
                    Widget::Drive => assert_eq!(ty, "string", "{}.{}", d.id, e.key),
                    Widget::Gpu => {
                        assert!(matches!(e.key, "device" | "gpu_device"), "{}.{}", d.id, e.key);
                        assert_eq!(ty, "integer", "{}.{}", d.id, e.key);
                    }
                }
            }
        }
        assert!(shown("cpu.example.plugin").is_none());
    }
}
