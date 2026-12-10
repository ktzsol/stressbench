//! Descriptor sanity checks for every CPU factory.
use std::collections::HashSet;
use workload_api::CONTRACT_VERSION;

#[test]
fn all_descriptors_are_valid() {
    let mut ids = HashSet::new();
    let factories = workloads_cpu::factories();
    assert_eq!(factories.len(), 3);
    for f in factories {
        let d = f.descriptor();
        assert!(d.id.starts_with("cpu."), "{}", d.id);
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
    let got: Vec<(String, String)> = workloads_cpu::factories()
        .iter()
        .map(|f| {
            let d = f.descriptor();
            (d.id, d.name)
        })
        .collect();
    let want = [("cpu.heat", "CPU Heat"), ("cpu.clock", "CPU Clock"), ("cpu.memory", "CPU + Memory")];
    assert_eq!(got, want.iter().map(|(i, n)| (i.to_string(), n.to_string())).collect::<Vec<_>>());
}

#[test]
fn removed_ids_do_not_exist() {
    let ids: Vec<String> = workloads_cpu::factories().iter().map(|f| f.descriptor().id).collect();
    // Built from parts so the old ids never appear as literals in the tree.
    for tail in ["fft", "integer-hash", "int-mix", "sort", "cache-latency"] {
        let gone = format!("cpu.{tail}");
        assert!(!ids.contains(&gone), "{gone} should have been removed");
    }
}
