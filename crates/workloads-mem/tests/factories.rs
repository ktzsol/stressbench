//! Descriptor sanity checks for every memory factory.
use std::collections::HashSet;
use workload_api::{CONTRACT_VERSION, WorkloadClass};

#[test]
fn all_descriptors_are_valid() {
    let mut ids = HashSet::new();
    let factories = workloads_mem::factories();
    assert_eq!(factories.len(), 3);
    for f in factories {
        let d = f.descriptor();
        assert!(d.id.starts_with("mem."), "{}", d.id);
        assert_eq!(d.class, WorkloadClass::Memory, "{}", d.id);
        assert!(ids.insert(d.id.clone()), "duplicate id {}", d.id);
        assert_eq!(d.contract_version, CONTRACT_VERSION, "{}", d.id);
        assert!(d.default_params.is_object(), "{}", d.id);
        let validator = jsonschema::validator_for(&d.params_schema).unwrap_or_else(|e| panic!("{}: schema: {e}", d.id));
        let errs: Vec<String> = validator.iter_errors(&d.default_params).map(|e| e.to_string()).collect();
        assert!(errs.is_empty(), "{}: default_params invalid: {}", d.id, errs.join("; "));
    }
}

#[test]
fn lineup_ids_and_names() {
    let got: Vec<(String, String)> = workloads_mem::factories()
        .iter()
        .map(|f| {
            let d = f.descriptor();
            (d.id, d.name)
        })
        .collect();
    let want = [
        ("mem.bandwidth", "Memory Bandwidth"),
        ("mem.latency", "Memory Latency"),
        ("mem.stability", "Memory Stability"),
    ];
    assert_eq!(got, want.iter().map(|(i, n)| (i.to_string(), n.to_string())).collect::<Vec<_>>());
}

#[test]
fn removed_ids_do_not_exist() {
    let ids: Vec<String> = workloads_mem::factories().iter().map(|f| f.descriptor().id).collect();
    // Built from parts so the old id never appears as a literal in the tree.
    let gone = format!("mem.{}", "pattern");
    assert!(!ids.contains(&gone), "{gone} should have been removed");
}

#[test]
fn bandwidth_declares_its_kernel_variants() {
    let d = workloads_mem::factories()
        .iter()
        .map(|f| f.descriptor())
        .find(|d| d.id == "mem.bandwidth")
        .expect("bandwidth");
    let sel = d.variant_selector().expect("valid").expect("selector");
    assert_eq!(sel.param, "kernel");
    assert_eq!(sel.default, "read");
    let names: Vec<&str> = sel.variants.iter().map(|(v, _)| v.as_str()).collect();
    assert_eq!(names, ["read", "write", "copy", "write_nt", "copy_nt"]);
    assert!(sel.variants.iter().all(|(_, u)| u == "MiB"));
}
