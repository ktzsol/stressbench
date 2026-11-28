//! Descriptor sanity checks for every GPU factory (no GPU needed).
use std::collections::HashSet;
use workload_api::{CONTRACT_VERSION, WorkloadClass};

#[test]
fn all_descriptors_are_valid() {
    let mut ids = HashSet::new();
    let factories = workloads_gpu::factories();
    assert_eq!(factories.len(), 1);
    for f in factories {
        let d = f.descriptor();
        assert!(d.id.starts_with("gpu."), "{}", d.id);
        assert_eq!(d.class, WorkloadClass::Gpu, "{}", d.id);
        assert!(ids.insert(d.id.clone()), "duplicate id {}", d.id);
        assert_eq!(d.contract_version, CONTRACT_VERSION, "{}", d.id);
        assert!(d.default_params.is_object(), "{}", d.id);
        let validator = jsonschema::validator_for(&d.params_schema).unwrap_or_else(|e| panic!("{}: schema: {e}", d.id));
        let errs: Vec<String> = validator.iter_errors(&d.default_params).map(|e| e.to_string()).collect();
        assert!(errs.is_empty(), "{}: default_params invalid: {}", d.id, errs.join("; "));
    }
}

#[test]
fn embedded_spirv_looks_valid() {
    let spv = workloads_gpu::fp32_spirv();
    assert_eq!(spv.len() % 4, 0);
    assert_eq!(u32::from_le_bytes([spv[0], spv[1], spv[2], spv[3]]), 0x0723_0203);
}

#[test]
fn fp32_device_param_schema() {
    let f = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == "gpu.fp32").expect("gpu.fp32");
    let d = f.descriptor();
    assert_eq!(d.version, "0.2.0");
    assert_eq!(d.params_schema["properties"]["device"]["default"], -1);
    assert_eq!(d.default_params["device"], -1);
    let v = jsonschema::validator_for(&d.params_schema).expect("schema");
    assert!(v.is_valid(&d.default_params));
    assert!(v.is_valid(&serde_json::json!({"device": 3})));
    assert!(!v.is_valid(&serde_json::json!({"device": -2})));
    assert!(!v.is_valid(&serde_json::json!({"device": 16})));
}
