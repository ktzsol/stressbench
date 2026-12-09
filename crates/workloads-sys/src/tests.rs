use super::*;
use std::sync::Mutex;
use workload_api::{CancelToken, Metric};

// ---- fakes -------------------------------------------------------------------------------------------------------

#[derive(Default)]
struct Rec {
    prepares: Vec<(WorkerCtx, Value)>,
    teardowns: u32,
}

struct FakeFactory {
    id: &'static str,
    with_device: bool,
    fail_prepare: bool,
    fail_verify: bool,
    rec: Arc<Mutex<Rec>>,
}

struct Fake {
    id: &'static str,
    fail_prepare: bool,
    fail_verify: bool,
    rec: Arc<Mutex<Rec>>,
}

impl WorkloadFactory for FakeFactory {
    fn descriptor(&self) -> Descriptor {
        let mut props = json!({ "k": { "type": "integer" }, "j": { "type": "integer" } });
        let mut defaults = json!({ "k": 1, "j": 2 });
        if self.with_device {
            props["device"] = json!({ "type": "integer", "minimum": -1, "maximum": 15 });
            defaults["device"] = json!(-1);
        }
        Descriptor {
            id: self.id.into(),
            version: "1".into(),
            class: WorkloadClass::Cpu,
            name: "fake".into(),
            description: "fake".into(),
            stresses: Vec::new(),
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "properties": props
            }),
            default_params: defaults,
            ops_unit: format!("{}-unit", self.id),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Fake {
            id: self.id,
            fail_prepare: self.fail_prepare,
            fail_verify: self.fail_verify,
            rec: Arc::clone(&self.rec),
        })
    }
}

impl Workload for Fake {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        self.rec.lock().unwrap().prepares.push((ctx.clone(), params.clone()));
        if self.fail_prepare { Err(WlError::new(ErrorKind::Resource, "boom")) } else { Ok(()) }
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        Ok(IterationResult { ops: 7, bytes: 11, extra: vec![Metric { name: "x".into(), unit: "u".into(), value: 1.5 }] })
    }

    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        if self.fail_verify {
            VerifyOutcome::Fail { errors: 3, detail: "bad".into() }
        } else {
            VerifyOutcome::Pass
        }
    }

    fn teardown(&mut self) {
        self.rec.lock().unwrap().teardowns += 1;
    }

    fn describe(&self) -> Option<Value> {
        Some(json!({ "fake": self.id }))
    }
}

fn fake(id: &'static str, with_device: bool, fail_prepare: bool, fail_verify: bool) -> (Candidates, Arc<Mutex<Rec>>) {
    let rec = Arc::new(Mutex::new(Rec::default()));
    let f: Arc<dyn WorkloadFactory> = Arc::new(FakeFactory { id, with_device, fail_prepare, fail_verify, rec: rec.clone() });
    (vec![f], rec)
}

fn ctx(i: u32, n: u32) -> WorkerCtx {
    WorkerCtx { worker_index: i, worker_count: n, seed: 42, cancel: CancelToken::new() }
}

/// Defaults of `f` overlaid with `over`, like the engine does.
fn params_of(f: &CombinedFactory, over: Value) -> Value {
    merge(&f.descriptor().default_params, &over)
}

struct Rig {
    factory: CombinedFactory,
    cpu: Arc<Mutex<Rec>>,
    mem: Arc<Mutex<Rec>>,
    gpu: Arc<Mutex<Rec>>,
}

fn rig(gpu_device: bool, fail_prepare: bool, fail_verify: bool) -> Rig {
    let (cpu_l, cpu) = fake("cpu.t", false, fail_prepare, false);
    let (mem_l, mem) = fake("mem.t", false, false, fail_verify);
    let (gpu_l, gpu) = fake("gpu.t", gpu_device, false, false);
    Rig { factory: CombinedFactory::new(cpu_l, mem_l, gpu_l), cpu, mem, gpu }
}

fn err_kind(r: Result<(), WlError>) -> WlError {
    r.expect_err("expected an error")
}

// ---- layout ------------------------------------------------------------------------------------------------------

#[test]
fn layout_eight_workers_gpu_and_two_mem() {
    let l = layout(8, 2, true).unwrap();
    assert_eq!(l, Layout { gpu: 1, mem: 2, cpu: 5 });
    let slots: Vec<Slot> = (0..8).map(|i| l.slot(i)).collect();
    assert_eq!(slots[0], Slot { role: Role::Gpu, local: 0, count: 1 });
    assert_eq!(slots[1], Slot { role: Role::Mem, local: 0, count: 2 });
    assert_eq!(slots[2], Slot { role: Role::Mem, local: 1, count: 2 });
    for (n, s) in slots[3..].iter().enumerate() {
        assert_eq!(*s, Slot { role: Role::Cpu, local: n as u32, count: 5 });
    }
    assert_eq!(l.roles(), vec![(Role::Gpu, 0, 1), (Role::Mem, 1, 2), (Role::Cpu, 3, 5)]);
}

#[test]
fn layout_small_and_degenerate() {
    let e = layout(3, 2, true).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Config);
    assert!(e.message.contains("needs at least 4 workers"), "{}", e.message);
    let l = layout(1, 0, false).unwrap();
    assert_eq!(l.slot(0), Slot { role: Role::Cpu, local: 0, count: 1 });
    assert_eq!(l.roles(), vec![(Role::Cpu, 0, 1)]);
    let l = layout(3, 0, true).unwrap();
    assert_eq!(l.slot(0).role, Role::Gpu);
    assert_eq!(l.slot(1), Slot { role: Role::Cpu, local: 0, count: 2 });
    assert_eq!(l.slot(2), Slot { role: Role::Cpu, local: 1, count: 2 });
    assert_eq!(layout(0, 0, false).unwrap_err().kind, ErrorKind::Config);
}

#[test]
fn layout_extremes_do_not_panic() {
    let l = layout(u32::MAX, 256, true).unwrap();
    assert_eq!(l.cpu, u32::MAX - 257);
    assert_eq!(l.slot(u32::MAX - 1).role, Role::Cpu);
    assert_eq!(layout(2, u32::MAX, true).unwrap_err().kind, ErrorKind::Config);
}

// ---- descriptor and schema ---------------------------------------------------------------------------------------

#[test]
fn builtin_descriptor_is_sane() {
    let d = CombinedFactory::builtin().descriptor();
    assert_eq!(d.id, "sys.power");
    assert_eq!(d.class, WorkloadClass::Cpu);
    assert_eq!(d.ops_unit, "mixed");
    assert_eq!(d.contract_version, CONTRACT_VERSION);
    let validator = jsonschema::validator_for(&d.params_schema).expect("schema compiles");
    assert!(validator.is_valid(&d.default_params), "defaults must validate");
    assert_eq!(d.default_params["cpu_workload"], "cpu.heat");
    assert_eq!(d.default_params["mem_workload"], "mem.stability");
    assert_eq!(d.default_params["gpu_workload"], GPU_DEFAULT);
    assert_eq!(d.default_params["gpu_workload"], "gpu.heat");

    let enum_of = |k: &str| -> Vec<String> {
        d.params_schema["properties"][k]["enum"]
            .as_array()
            .unwrap_or_else(|| panic!("{k} has no enum"))
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect()
    };
    let (cpu, mem, gpu) = (enum_of("cpu_workload"), enum_of("mem_workload"), enum_of("gpu_workload"));
    for f in workloads_cpu::factories() {
        assert!(cpu.contains(&f.descriptor().id));
    }
    for f in workloads_mem::factories() {
        assert!(mem.contains(&f.descriptor().id));
    }
    for f in workloads_gpu::factories() {
        assert!(gpu.contains(&f.descriptor().id));
    }
    assert!(gpu.contains(&"none".to_string()));

    let text = serde_json::to_string(&d.params_schema).unwrap();
    assert!(!text.contains("\"$ref\""), "embedded schemas must not use $ref");
    assert_eq!(text.matches("\"$schema\"").count(), 1, "only the root carries $schema");
    assert!(d.requirements.cpu_features.windows(2).all(|w| w[0] < w[1]), "sorted, deduplicated");
}

#[test]
fn schema_conditionals_validate_sub_params() {
    let f = CombinedFactory::builtin();
    let d = f.descriptor();
    let validator = jsonschema::validator_for(&d.params_schema).expect("schema compiles");
    let valid = |over: Value| validator.is_valid(&params_of(&f, over));

    assert!(!valid(json!({ "cpu_params": { "rounds": 0 } })));
    assert!(valid(json!({ "cpu_params": { "size_log2": 10 } })));
    // cpu.clock has no size_log2 (only cpu.heat does)
    assert!(!valid(json!({ "cpu_workload": "cpu.clock", "cpu_params": { "size_log2": 10 } })));
    assert!(valid(json!({ "cpu_workload": "cpu.clock", "cpu_params": { "method": "sort", "sort_rounds": 2 } })));
    assert!(valid(json!({ "gpu_workload": "none", "gpu_params": {} })));
    assert!(!valid(json!({ "mem_threads": 300 })));
    assert!(valid(json!({ "mem_threads": 0 })));
    assert!(!valid(json!({ "gpu_params": { "device": 1 } })));
    assert!(valid(json!({ "gpu_device": 1 })));
    assert!(!valid(json!({ "gpu_device": 16 })));
    assert!(!valid(json!({ "surprise": 1 })));
    assert!(!valid(json!({ "mem_params": { "pages": "sometimes" } })));
    // The `required` guard: without cpu_workload in the instance the cpu_params branch does not apply.
    assert!(validator.is_valid(&json!({ "cpu_params": { "rounds": 0 } })));
}

#[test]
fn gpu_default_is_a_builtin_gpu_workload() {
    assert!(workloads_gpu::factories().iter().any(|f| f.descriptor().id == GPU_DEFAULT), "{GPU_DEFAULT}");
}

/// Each role's default id names a registered workload of that role, and the built-in descriptor defaults to it.
#[test]
fn default_role_ids_resolve() {
    let has = |fs: Candidates, id: &str| fs.iter().any(|f| f.descriptor().id == id);
    assert!(has(workloads_cpu::factories(), CPU_DEFAULT), "{CPU_DEFAULT}");
    assert!(has(workloads_mem::factories(), MEM_DEFAULT), "{MEM_DEFAULT}");
    assert!(has(workloads_gpu::factories(), GPU_DEFAULT), "{GPU_DEFAULT}");
    let d = CombinedFactory::builtin().descriptor();
    assert_eq!(d.default_params["cpu_workload"], CPU_DEFAULT);
    assert_eq!(d.default_params["mem_workload"], MEM_DEFAULT);
    assert_eq!(d.default_params["gpu_workload"], GPU_DEFAULT);
}

#[test]
fn lineup_ids_and_names() {
    let got: Vec<(String, String)> = factories()
        .iter()
        .map(|f| {
            let d = f.descriptor();
            (d.id, d.name)
        })
        .collect();
    assert_eq!(got, [("sys.power".to_string(), "System Power".to_string())]);
}

#[test]
fn removed_ids_do_not_exist() {
    let ids: Vec<String> = factories().iter().map(|f| f.descriptor().id).collect();
    // Built from parts so the old id never appears as a literal in the tree.
    let gone = format!("sys.{}", "combined");
    assert!(!ids.contains(&gone), "{gone} should have been removed");
}

/// A gpu.compute role reports the unit of its `math` variant (int32 counts IOP, the others FLOP).
#[test]
fn gpu_role_ops_unit_follows_the_variant() {
    let gpu = workloads_gpu::factories();
    let unit = |user: Value| resolve(Role::Gpu, "gpu.compute", &gpu, &user, -1).expect("resolve").ops_unit;
    assert_eq!(unit(json!({ "math": "int32" })), "IOP");
    assert_eq!(unit(json!({ "math": "fp16" })), "FLOP");
    assert_eq!(unit(json!({ "math": "fp32" })), "FLOP");
    assert_eq!(unit(json!({})), "FLOP");
    let heat = resolve(Role::Gpu, "gpu.heat", &gpu, &json!({}), -1).expect("resolve");
    assert_eq!(heat.ops_unit, "FLOP");
    // The device index is injected for every built-in GPU workload.
    assert_eq!(heat.params["device"], -1);
}

#[test]
fn default_ids_fall_back_to_the_first_candidate() {
    let (cpu, _) = fake("cpu.t", false, false, false);
    let (mem, _) = fake("mem.t", false, false, false);
    let f = CombinedFactory::new(cpu, mem, Vec::new());
    let d = f.descriptor();
    assert_eq!(d.default_params["cpu_workload"], "cpu.t");
    assert_eq!(d.default_params["mem_workload"], "mem.t");
    assert_eq!(d.default_params["gpu_workload"], "none");
    assert_eq!(d.params_schema["properties"]["gpu_workload"]["enum"], json!(["none"]));
    let validator = jsonschema::validator_for(&d.params_schema).expect("schema compiles");
    assert!(validator.is_valid(&d.default_params));
}

#[test]
#[should_panic(expected = "CPU sub-workload")]
fn new_rejects_an_empty_cpu_list() {
    let (mem, _) = fake("mem.t", false, false, false);
    let _ = CombinedFactory::new(Vec::new(), mem, Vec::new());
}

// ---- behaviour with fake sub-workloads ---------------------------------------------------------------------------

#[test]
fn roles_are_assigned_and_params_resolved() {
    let r = rig(true, false, false);
    let p = params_of(&r.factory, json!({ "mem_threads": 1, "cpu_params": { "k": 9 }, "gpu_device": 3 }));
    let mut workers: Vec<Box<dyn Workload>> = (0..4).map(|_| r.factory.create()).collect();
    for (i, w) in workers.iter_mut().enumerate() {
        w.prepare(&ctx(i as u32, 4), &p).expect("prepare");
    }

    let gpu = r.gpu.lock().unwrap();
    assert_eq!(gpu.prepares.len(), 1);
    let (c, sp) = &gpu.prepares[0];
    assert_eq!((c.worker_index, c.worker_count, c.seed), (0, 1, 42));
    assert_eq!(*sp, json!({ "k": 1, "j": 2, "device": 3 }));

    let mem = r.mem.lock().unwrap();
    assert_eq!(mem.prepares.len(), 1);
    assert_eq!((mem.prepares[0].0.worker_index, mem.prepares[0].0.worker_count), (0, 1));
    assert_eq!(mem.prepares[0].1, json!({ "k": 1, "j": 2 }));

    let cpu = r.cpu.lock().unwrap();
    let got: Vec<(u32, u32)> = cpu.prepares.iter().map(|(c, _)| (c.worker_index, c.worker_count)).collect();
    assert_eq!(got, [(0, 2), (1, 2)]);
    assert!(cpu.prepares.iter().all(|(c, sp)| c.seed == 42 && *sp == json!({ "k": 9, "j": 2 })));
    drop((gpu, mem, cpu));

    for w in &mut workers {
        let it = w.run_iteration(&ctx(0, 4)).expect("iteration");
        assert_eq!((it.ops, it.bytes), (7, 11));
        assert_eq!(it.extra.len(), 1);
        assert_eq!((it.extra[0].name.as_str(), it.extra[0].value), ("x", 1.5));
        assert_eq!(w.verify(&ctx(0, 4), VerifyLevel::Quick), VerifyOutcome::Pass);
    }
}

#[test]
fn describe_only_on_worker_zero_with_the_documented_shape() {
    let r = rig(true, false, false);
    let p = params_of(&r.factory, json!({ "mem_threads": 1, "gpu_device": 2 }));
    let mut workers: Vec<Box<dyn Workload>> = (0..4).map(|_| r.factory.create()).collect();
    for (i, w) in workers.iter_mut().enumerate() {
        w.prepare(&ctx(i as u32, 4), &p).expect("prepare");
    }
    assert!(workers[1..].iter().all(|w| w.describe().is_none()));
    let d = workers[0].describe().expect("worker 0 describes");
    assert_eq!(d["info"], json!({ "fake": "gpu.t" }));
    assert_eq!(
        d["roles"],
        json!([
            { "role": "gpu", "workload": "gpu.t", "version": "1", "first_worker": 0, "workers": 1, "ops_unit": "gpu.t-unit",
              "params": { "k": 1, "j": 2, "device": 2 } },
            { "role": "mem", "workload": "mem.t", "version": "1", "first_worker": 1, "workers": 1, "ops_unit": "mem.t-unit",
              "params": { "k": 1, "j": 2 } },
            { "role": "cpu", "workload": "cpu.t", "version": "1", "first_worker": 2, "workers": 2, "ops_unit": "cpu.t-unit",
              "params": { "k": 1, "j": 2 } },
        ])
    );
}

#[test]
fn disabled_roles_are_omitted_from_describe() {
    let r = rig(true, false, false);
    let p = params_of(&r.factory, json!({ "mem_threads": 0, "gpu_workload": "none" }));
    let mut w = r.factory.create();
    w.prepare(&ctx(0, 2), &p).expect("prepare");
    let d = w.describe().expect("describe");
    let roles = d["roles"].as_array().unwrap();
    assert_eq!(roles.len(), 1);
    assert_eq!((roles[0]["role"].as_str(), roles[0]["workers"].as_u64()), (Some("cpu"), Some(2)));
    assert!(roles[0]["version"].as_str().is_some_and(|v| !v.is_empty()), "{roles:?}");
    assert!(r.gpu.lock().unwrap().prepares.is_empty());
    assert!(r.mem.lock().unwrap().prepares.is_empty());
}

#[test]
fn gpu_without_device_parameter() {
    let r = rig(false, false, false);
    let mut w = r.factory.create();
    let bad = params_of(&r.factory, json!({ "gpu_device": 1 }));
    let e = err_kind(w.prepare(&ctx(0, 4), &bad));
    assert_eq!(e.kind, ErrorKind::Config);
    assert!(e.message.contains("gpu.t has no device parameter"), "{}", e.message);
    let ok = params_of(&r.factory, json!({}));
    w.prepare(&ctx(0, 4), &ok).expect("device -1 is fine without a device parameter");
    let gpu = r.gpu.lock().unwrap();
    assert_eq!(gpu.prepares[0].1, json!({ "k": 1, "j": 2 }));
}

#[test]
fn verify_failure_is_prefixed_and_teardown_runs_once() {
    let r = rig(true, false, true);
    let p = params_of(&r.factory, json!({ "mem_threads": 1 }));
    let mut mem_worker = r.factory.create();
    mem_worker.prepare(&ctx(1, 4), &p).expect("prepare");
    assert_eq!(
        mem_worker.verify(&ctx(1, 4), VerifyLevel::Full),
        VerifyOutcome::Fail { errors: 3, detail: "[mem mem.t] bad".into() }
    );
    mem_worker.teardown();
    mem_worker.teardown();
    assert_eq!(r.mem.lock().unwrap().teardowns, 1);
}

#[test]
fn prepare_failure_is_prefixed_and_tears_the_sub_down() {
    let r = rig(true, true, false);
    let p = params_of(&r.factory, json!({ "mem_threads": 0, "gpu_workload": "none" }));
    let mut w = r.factory.create();
    let e = err_kind(w.prepare(&ctx(0, 2), &p));
    assert_eq!(e.kind, ErrorKind::Resource);
    assert_eq!(e.message, "[cpu cpu.t] boom");
    assert_eq!(r.cpu.lock().unwrap().teardowns, 1);
    w.teardown();
    assert_eq!(r.cpu.lock().unwrap().teardowns, 1, "nothing left to tear down");
    assert!(w.describe().is_none());
}

#[test]
fn too_few_workers_is_a_config_error() {
    let r = rig(true, false, false);
    let p = params_of(&r.factory, json!({}));
    let mut w = r.factory.create();
    let e = err_kind(w.prepare(&ctx(0, 3), &p));
    assert_eq!(e.kind, ErrorKind::Config);
    assert!(e.message.contains("needs at least 4"), "{}", e.message);
    assert!(r.gpu.lock().unwrap().prepares.is_empty());
}

#[test]
fn bad_params_are_errors_not_panics() {
    let r = rig(true, false, false);
    let mut w = r.factory.create();
    assert_eq!(err_kind(w.prepare(&ctx(0, 4), &json!({}))).kind, ErrorKind::Config);
    let good = params_of(&r.factory, json!({}));
    for (k, v) in [
        ("cpu_workload", json!(1)),
        ("cpu_params", json!([])),
        ("mem_threads", json!("2")),
        ("mem_threads", json!(257)),
        ("gpu_device", json!(16)),
        ("cpu_workload", json!("cpu.nope")),
    ] {
        let mut p = good.clone();
        p[k] = v;
        assert_eq!(err_kind(w.prepare(&ctx(0, 4), &p)).kind, ErrorKind::Config, "{k}");
    }
    assert_eq!(err_kind(w.prepare(&ctx(4, 4), &good)).kind, ErrorKind::Config, "worker index past the count");
}

#[test]
fn unprepared_instance_is_safe() {
    let r = rig(true, false, false);
    let mut w = r.factory.create();
    assert_eq!(w.run_iteration(&ctx(0, 1)).unwrap_err().kind, ErrorKind::Internal);
    assert_eq!(w.verify(&ctx(0, 1), VerifyLevel::Quick), VerifyOutcome::Pass);
    w.teardown();
    assert!(w.describe().is_none());
}

#[test]
fn sub_cancel_token_is_linked() {
    let r = rig(true, false, false);
    let p = params_of(&r.factory, json!({ "mem_threads": 0, "gpu_workload": "none" }));
    let c = ctx(0, 1);
    let mut w = r.factory.create();
    w.prepare(&c, &p).expect("prepare");
    let sub_cancel = r.cpu.lock().unwrap().prepares[0].0.cancel.clone();
    assert!(!sub_cancel.is_cancelled());
    c.cancel.cancel();
    assert!(sub_cancel.is_cancelled());
}
