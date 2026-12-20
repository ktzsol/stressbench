//! Workload categories for the run setup picker and the History filter.

use std::collections::BTreeMap;
use workload_api::{Descriptor, WorkloadClass};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Category {
    Cpu,
    Memory,
    Gpu,
    Storage,
    System,
}

/// Display order of the categories.
pub(crate) const CATEGORIES: [Category; 5] =
    [Category::Cpu, Category::Memory, Category::Gpu, Category::Storage, Category::System];

/// Stress page order of the built-in workloads of each category: the dropdown lists them in this order and a Cycle runs
/// them in it. One line of reason per part:
/// - CPU: per-core boost clocks under changing load first, then the all-core heat maximum.
/// - Memory: the two measuring loads first, then the long pattern stability test on warmed-up memory.
/// - GPU: core loads from single units to combined to full power (compute, raster, ray, 3D mixed, heat), so the VRAM
///   tests (bandwidth, then pattern stability) run next to each other on a heat-soaked card; the PCIe Link test comes
///   last because it loads the bus between system RAM and the card, neither the core nor the VRAM.
/// - Storage: lightest first; sustained writes last because they exhaust the drive's write cache and heat it, which
///   would skew the others.
///
/// A built-in workload missing from this table still lists, after the listed ones of its category in registry order (a
/// test fails until it is placed); plugin workloads always come after all built-ins, in registry order.
pub(crate) const PART_ORDER: [(Category, &[&str]); 5] = [
    (Category::Cpu, &["cpu.clock", "cpu.heat"]),
    (Category::Memory, &["mem.bandwidth", "mem.latency", "mem.stability"]),
    (
        Category::Gpu,
        &[
            "gpu.compute",
            "gpu.raster",
            "gpu.ray",
            "gpu.mixed",
            "gpu.heat",
            "gpu.bandwidth",
            "gpu.vram",
            "gpu.pcie",
        ],
    ),
    (Category::Storage, &["storage.responsiveness", "storage.throughput", "storage.sustained"]),
    (Category::System, &["cpu.memory", "sys.power"]),
];

/// The built-in order of `cat` from `PART_ORDER` (empty when absent).
pub(crate) fn part_order(cat: Category) -> &'static [&'static str] {
    PART_ORDER.iter().find(|(c, _)| *c == cat).map(|(_, ids)| *ids).unwrap_or(&[])
}

impl Category {
    /// Short label: "CPU", "Memory", "GPU", "Storage", "System".
    pub(crate) fn label(self) -> &'static str {
        match self {
            Category::Cpu => "CPU",
            Category::Memory => "Memory",
            Category::Gpu => "GPU",
            Category::Storage => "Storage",
            Category::System => "System",
        }
    }

    /// Lowercase key used in settings and the cycle's suite name: "cpu", "memory", "gpu", "storage", "system".
    pub(crate) fn key(self) -> &'static str {
        match self {
            Category::Cpu => "cpu",
            Category::Memory => "memory",
            Category::Gpu => "gpu",
            Category::Storage => "storage",
            Category::System => "system",
        }
    }

    /// The category with this `key`; None for any other text.
    pub(crate) fn from_key(key: &str) -> Option<Category> {
        CATEGORIES.into_iter().find(|c| c.key() == key)
    }

    /// Hardware parts that get a Cycle entry: Cpu, Memory, Gpu, Storage. System (cpu.memory and sys.power span several
    /// parts) gets none.
    pub(crate) fn has_cycle(self) -> bool {
        !matches!(self, Category::System)
    }
}

/// Category of a workload from its id prefix (the text before the first '.', or the whole id without a '.'): "cpu" ->
/// Cpu, "mem" -> Memory, "gpu" -> Gpu, "storage" -> Storage, "sys" -> System. Any other prefix falls back to the
/// descriptor class, so such a workload still appears, in its class's category. The segment match is exact and
/// case-sensitive. The one exception is `cpu.memory`, which is listed under System.
pub(crate) fn workload_category(id: &str, class: WorkloadClass) -> Category {
    // CPU + Memory loads CPU and RAM together: listed with System Power (the id stays cpu.* so core selection and
    // per-core results apply).
    if id == "cpu.memory" {
        return Category::System;
    }
    match id.split('.').next().unwrap_or(id) {
        "cpu" => Category::Cpu,
        "mem" => Category::Memory,
        "gpu" => Category::Gpu,
        "storage" => Category::Storage,
        "sys" => Category::System,
        _ => match class {
            WorkloadClass::Cpu => Category::Cpu,
            WorkloadClass::Memory => Category::Memory,
            WorkloadClass::Gpu => Category::Gpu,
            WorkloadClass::Storage => Category::Storage,
        },
    }
}

/// Descriptor indices per category in `CATEGORIES` order; categories without workloads are omitted. Inside a category,
/// built-ins (ids not in `plugin_labels`) in `PART_ORDER` order (unplaced built-ins after them in registry order), then
/// plugin workloads in registry order. Every index appears exactly once, except the fixed benchmarks (`bench.*`), which
/// the Stress page does not list.
pub(crate) fn group_workloads(
    descriptors: &[Descriptor],
    plugin_labels: &BTreeMap<String, String>,
) -> Vec<(Category, Vec<usize>)> {
    let mut groups = Vec::new();
    for cat in CATEGORIES {
        let in_cat: Vec<usize> = (0..descriptors.len())
            .filter(|&i| !analysis::bench::is_benchmark(&descriptors[i].id))
            .filter(|&i| workload_category(&descriptors[i].id, descriptors[i].class) == cat)
            .collect();
        let (mut builtin, plugin): (Vec<usize>, Vec<usize>) =
            in_cat.into_iter().partition(|&i| !plugin_labels.contains_key(&descriptors[i].id));
        // Stable: built-ins missing from the table keep registry order after the placed ones.
        let order = part_order(cat);
        builtin.sort_by_key(|&i| order.iter().position(|id| *id == descriptors[i].id).unwrap_or(usize::MAX));
        let idxs: Vec<usize> = builtin.into_iter().chain(plugin).collect();
        if !idxs.is_empty() {
            groups.push((cat, idxs));
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controller::default_registry;

    fn registry() -> Vec<Descriptor> {
        default_registry().unwrap().list()
    }

    fn desc(template: &Descriptor, id: &str, name: &str, class: WorkloadClass) -> Descriptor {
        let mut d = template.clone();
        d.id = id.into();
        d.name = name.into();
        d.class = class;
        d
    }

    #[test]
    fn labels() {
        let got: Vec<&str> = CATEGORIES.iter().map(|c| c.label()).collect();
        assert_eq!(got, ["CPU", "Memory", "GPU", "Storage", "System"]);
    }

    #[test]
    fn cycle_keys_round_trip_and_system_has_no_cycle() {
        let keys: Vec<&str> = CATEGORIES.iter().map(|c| c.key()).collect();
        assert_eq!(keys, ["cpu", "memory", "gpu", "storage", "system"]);
        for c in CATEGORIES {
            assert_eq!(Category::from_key(c.key()), Some(c));
        }
        assert_eq!(Category::from_key("Cpu"), None);
        assert_eq!(Category::from_key(""), None);
        let with: Vec<&str> = CATEGORIES.iter().filter(|c| c.has_cycle()).map(|c| c.key()).collect();
        assert_eq!(with, ["cpu", "memory", "gpu", "storage"]);
    }

    #[test]
    fn category_from_prefix() {
        use Category::*;
        use WorkloadClass as W;
        assert_eq!(workload_category("cpu.a", W::Gpu), Cpu);
        assert_eq!(workload_category("mem.a", W::Cpu), Memory);
        assert_eq!(workload_category("gpu.a", W::Cpu), Gpu);
        assert_eq!(workload_category("storage.a", W::Cpu), Storage);
        assert_eq!(workload_category("sys.a", W::Cpu), System);
        assert_eq!(workload_category("cpu.v.x", W::Gpu), Cpu);
        assert_eq!(workload_category("gpu.v.x", W::Cpu), Gpu);
        assert_eq!(workload_category("storage.v.x", W::Cpu), Storage);
        assert_eq!(workload_category("sys.anything", W::Cpu), System);
        assert_eq!(workload_category("gpu", W::Cpu), Gpu);
        assert_eq!(workload_category("cpu.memory", W::Cpu), System);
    }

    #[test]
    fn unknown_prefix_falls_back_to_class() {
        use Category::*;
        use WorkloadClass as W;
        assert_eq!(workload_category("foo.bar", W::Memory), Memory);
        assert_eq!(workload_category("foo.bar", W::Gpu), Gpu);
        assert_eq!(workload_category("foo.bar", W::Cpu), Cpu);
        assert_eq!(workload_category("foo.bar", W::Storage), Storage);
        assert_eq!(workload_category("cpux.a", W::Storage), Storage);
        assert_eq!(workload_category("system.a", W::Cpu), Cpu);
        assert_eq!(workload_category("CPU.a", W::Gpu), Gpu);
    }

    #[test]
    fn synthetic_grouping_puts_plugins_last_and_omits_empty() {
        let reg = registry();
        let t = &reg[0];
        let ds = vec![
            desc(t, "cpu.b", "B", WorkloadClass::Cpu),
            desc(t, "cpu.v.plug", "Plug", WorkloadClass::Cpu),
            desc(t, "mem.a", "A", WorkloadClass::Memory),
            desc(t, "foo.x", "X", WorkloadClass::Storage),
            desc(t, "cpu.a", "A2", WorkloadClass::Cpu),
            desc(t, "sys.s", "S", WorkloadClass::Cpu),
        ];
        let mut labels = BTreeMap::new();
        labels.insert("cpu.v.plug".to_string(), "plugin".to_string());
        let want = vec![
            (Category::Cpu, vec![0, 4, 1]),
            (Category::Memory, vec![2]),
            (Category::Storage, vec![3]),
            (Category::System, vec![5]),
        ];
        assert_eq!(group_workloads(&ds, &labels), want);
    }

    #[test]
    fn real_registry_groups_cover_every_index_once() {
        let ds = registry();
        let groups = group_workloads(&ds, &BTreeMap::new());
        let mut seen: Vec<usize> = groups.iter().flat_map(|(_, v)| v.iter().copied()).collect();
        seen.sort_unstable();
        // Every workload once; the fixed benchmarks are not listed.
        let listed: Vec<usize> = (0..ds.len()).filter(|&i| !analysis::bench::is_benchmark(&ds[i].id)).collect();
        assert_eq!(listed.len(), 18);
        assert_eq!(seen, listed);
        let pos: Vec<usize> =
            groups.iter().map(|(c, _)| CATEGORIES.iter().position(|o| o == c).unwrap()).collect();
        assert!(pos.windows(2).all(|w| w[0] < w[1]), "{pos:?}");
        for (_, idxs) in &groups {
            assert!(!idxs.is_empty());
        }
    }

    #[test]
    fn real_registry_follows_part_order() {
        let ds = registry();
        let groups = group_workloads(&ds, &BTreeMap::new());
        let ids = |cat: Category| -> Vec<&str> {
            groups
                .iter()
                .filter(|(c, _)| *c == cat)
                .flat_map(|(_, idxs)| idxs.iter().map(|&i| ds[i].id.as_str()))
                .collect()
        };
        assert_eq!(ids(Category::Cpu), ["cpu.clock", "cpu.heat"]);
        assert_eq!(ids(Category::Memory), ["mem.bandwidth", "mem.latency", "mem.stability"]);
        assert_eq!(
            ids(Category::Gpu),
            [
                "gpu.compute",
                "gpu.raster",
                "gpu.ray",
                "gpu.mixed",
                "gpu.heat",
                "gpu.bandwidth",
                "gpu.vram",
                "gpu.pcie"
            ]
        );
        // workloads-storage registers nothing off Windows.
        let storage: Vec<&str> = if cfg!(windows) {
            vec!["storage.responsiveness", "storage.throughput", "storage.sustained"]
        } else {
            Vec::new()
        };
        assert_eq!(ids(Category::Storage), storage);
        assert_eq!(ids(Category::System), ["cpu.memory", "sys.power"]);
    }

    #[test]
    fn every_builtin_workload_is_placed_in_part_order() {
        let ds = registry();
        for d in ds.iter().filter(|d| !analysis::bench::is_benchmark(&d.id)) {
            let cat = workload_category(&d.id, d.class);
            assert!(
                part_order(cat).contains(&d.id.as_str()),
                "workload {} is not placed in PART_ORDER: add its id to the {} row of PART_ORDER in \
                 crates/gui/src/picker.rs",
                d.id,
                cat.label()
            );
        }
        let cats: Vec<Category> = PART_ORDER.iter().map(|(c, _)| *c).collect();
        assert_eq!(cats, CATEGORIES);
        let mut seen: Vec<&str> = Vec::new();
        for (cat, ids) in PART_ORDER {
            for id in ids {
                assert!(!seen.contains(id), "{id} appears twice in PART_ORDER");
                seen.push(id);
                let registered = ds.iter().find(|d| d.id == *id);
                // The class only matters for an unknown prefix; use the registered one when there is one.
                let class = registered.map_or(WorkloadClass::Cpu, |d| d.class);
                assert_eq!(workload_category(id, class), cat, "{id} sits in the wrong PART_ORDER row");
                assert!(
                    registered.is_some() || (id.starts_with("storage.") && !cfg!(windows)),
                    "{id} in PART_ORDER is not a registered workload"
                );
            }
        }
    }

    #[test]
    fn unplaced_builtins_follow_placed_ones_and_plugins_come_last() {
        let reg = registry();
        let t = &reg[0];
        let ds = vec![
            desc(t, "gpu.zzz", "Z", WorkloadClass::Gpu),
            desc(t, "gpu.vram", "V", WorkloadClass::Gpu),
            desc(t, "gpu.plug", "P", WorkloadClass::Gpu),
            desc(t, "gpu.compute", "C", WorkloadClass::Gpu),
        ];
        let mut labels = BTreeMap::new();
        labels.insert("gpu.plug".to_string(), "plugin".to_string());
        assert_eq!(group_workloads(&ds, &labels), vec![(Category::Gpu, vec![3, 1, 0, 2])]);
    }

    #[test]
    fn real_registry_lists_cpu_memory_under_system() {
        let ds = registry();
        let groups = group_workloads(&ds, &BTreeMap::new());
        let ids = |cat: Category| -> Vec<&str> {
            groups
                .iter()
                .filter(|(c, _)| *c == cat)
                .flat_map(|(_, idxs)| idxs.iter().map(|&i| ds[i].id.as_str()))
                .collect()
        };
        assert_eq!(ids(Category::System), ["cpu.memory", "sys.power"]);
        assert_eq!(ids(Category::Cpu), ["cpu.clock", "cpu.heat"]);
    }
}
