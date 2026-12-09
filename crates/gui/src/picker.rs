//! Workload categories for the run setup picker and the History filter.

use std::collections::BTreeMap;
use workload_api::{Descriptor, WorkloadClass};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
}

/// Category of a workload from its id prefix (the text before the first '.', or the whole id without a '.'): "cpu" ->
/// Cpu, "mem" -> Memory, "gpu" -> Gpu, "storage" -> Storage, "sys" -> System. Any other prefix falls back to the
/// descriptor class, so such a workload still appears, in its class's category. The segment match is exact and
/// case-sensitive.
pub(crate) fn workload_category(id: &str, class: WorkloadClass) -> Category {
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
/// built-ins (ids not in `plugin_labels`) come first, then plugin workloads, each part in registry order. Every index
/// appears exactly once.
pub(crate) fn group_workloads(
    descriptors: &[Descriptor],
    plugin_labels: &BTreeMap<String, String>,
) -> Vec<(Category, Vec<usize>)> {
    let mut groups = Vec::new();
    for cat in CATEGORIES {
        let in_cat: Vec<usize> = (0..descriptors.len())
            .filter(|&i| workload_category(&descriptors[i].id, descriptors[i].class) == cat)
            .collect();
        let (builtin, plugin): (Vec<usize>, Vec<usize>) =
            in_cat.into_iter().partition(|&i| !plugin_labels.contains_key(&descriptors[i].id));
        let idxs: Vec<usize> = builtin.into_iter().chain(plugin).collect();
        if !idxs.is_empty() {
            groups.push((cat, idxs));
        }
    }
    groups
}

/// First sentence of `text` (trimmed): up to and including the first '.', '!' or '?' that is followed by whitespace or
/// ends the text; the whole trimmed text when there is none.
pub(crate) fn first_sentence(text: &str) -> &str {
    let text = text.trim();
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if matches!(c, '.' | '!' | '?') && chars.peek().is_none_or(|&(_, n)| n.is_whitespace()) {
            return &text[..i + c.len_utf8()];
        }
    }
    text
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
        assert_eq!(seen, (0..ds.len()).collect::<Vec<_>>());
        let pos: Vec<usize> =
            groups.iter().map(|(c, _)| CATEGORIES.iter().position(|o| o == c).unwrap()).collect();
        assert!(pos.windows(2).all(|w| w[0] < w[1]), "{pos:?}");
        for (_, idxs) in &groups {
            assert!(!idxs.is_empty());
            assert!(idxs.windows(2).all(|w| w[0] < w[1]));
        }
    }

    #[test]
    fn first_sentence_cases() {
        assert_eq!(first_sentence("One thing. Another thing."), "One thing.");
        assert_eq!(first_sentence("Is it? Yes! Ok."), "Is it?");
        assert_eq!(first_sentence("No terminator"), "No terminator");
        assert_eq!(first_sentence("Uses e.g.x style. Then more"), "Uses e.g.x style.");
        assert_eq!(first_sentence("Ends here."), "Ends here.");
        assert_eq!(first_sentence("  padded text. More  "), "padded text.");
        assert_eq!(first_sentence("  padded only  "), "padded only");
        assert_eq!(first_sentence("Grüße. Zwei"), "Grüße.");
        assert_eq!(first_sentence("Zürich\u{2014}ü?"), "Zürich\u{2014}ü?");
        assert_eq!(first_sentence(""), "");
        assert_eq!(first_sentence("   "), "");
    }
}
