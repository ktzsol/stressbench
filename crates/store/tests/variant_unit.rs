use engine::{RunEvent, RunSpec, SystemInfo};
use serde_json::{Value, json};
use store::Store;
use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

fn descriptor(declares_variant: bool) -> Descriptor {
    let mut schema = json!({
        "type": "object",
        "properties": {"math": {"type": "string", "enum": ["fp32", "int32"]}},
    });
    if declares_variant {
        schema["x-variant"] = json!({"param": "math", "units": {"int32": "IOP"}});
    }
    Descriptor {
        id: "test.variant".into(),
        version: "1".into(),
        class: WorkloadClass::Gpu,
        name: "mock".into(),
        description: "mock".into(),
        stresses: Vec::new(),
        params_schema: schema,
        default_params: json!({"math": "fp32"}),
        ops_unit: "FLOP".into(),
        requirements: Requirements::default(),
        contract_version: CONTRACT_VERSION,
    }
}

/// Records the start of a run and returns its stored ops unit.
fn stored_unit(store: &mut Store, descriptor: Descriptor, resolved_params: Value) -> Option<String> {
    let mut rec = store.recorder();
    let id = rec
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec: RunSpec::new("test.variant", Mode::Bench),
            descriptor,
            resolved_params,
            threads: 1,
            channels: Vec::new(),
            system: SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    rec.finish().expect("finish");
    store.get_runs(&[id]).expect("get_runs").remove(0).ops_unit
}

#[test]
fn ops_unit_is_resolved_per_variant_at_insert() {
    let mut store = Store::open_in_memory().expect("open");
    assert_eq!(stored_unit(&mut store, descriptor(true), json!({"math": "int32"})).as_deref(), Some("IOP"));
    assert_eq!(stored_unit(&mut store, descriptor(true), json!({"math": "fp32"})).as_deref(), Some("FLOP"));
    // The param absent resolves to the default variant.
    assert_eq!(stored_unit(&mut store, descriptor(true), json!({})).as_deref(), Some("FLOP"));
    // Without a selector the descriptor's unit is stored unchanged, whatever the params say.
    assert_eq!(stored_unit(&mut store, descriptor(false), json!({"math": "int32"})).as_deref(), Some("FLOP"));
}
