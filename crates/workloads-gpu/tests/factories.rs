//! Descriptor sanity checks for every GPU factory (no GPU needed).
use std::collections::HashSet;
use workload_api::{CONTRACT_VERSION, WorkloadClass};

const DEVICE_TEXT: &str = "GPU to use, in Windows high-performance order (-1 = the first GPU this workload can use)";

#[test]
fn all_descriptors_are_valid() {
    let mut ids = HashSet::new();
    let factories = workloads_gpu::factories();
    let order: Vec<String> = factories.iter().map(|f| f.descriptor().id).collect();
    // The same list on every platform: the D3D12 option of raster and ray is the `api` param, not a separate id.
    assert_eq!(
        order,
        ["gpu.compute", "gpu.heat", "gpu.raster", "gpu.ray", "gpu.vram", "gpu.bandwidth", "gpu.mixed", "gpu.pcie"]
    );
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
        // One device text, one range, for every workload.
        let dev = &d.params_schema["properties"]["device"];
        assert_eq!(dev["description"], DEVICE_TEXT, "{}", d.id);
        let range = (dev["minimum"].as_i64(), dev["maximum"].as_i64(), dev["default"].as_i64());
        assert_eq!(range, (Some(-1), Some(15), Some(-1)), "{}", d.id);
        assert_eq!(d.default_params["device"], -1, "{}", d.id);
        assert!(d.description.ends_with('.'), "{}: {}", d.id, d.description);
        assert!(!d.description.contains(". "), "{}: more than one sentence: {}", d.id, d.description);
        assert!(!d.description.contains("  "), "{}: double space in description", d.id);
    }
}

/// The ids this lineup replaced are gone for good (no aliases).
#[test]
fn removed_ids_do_not_exist() {
    let ids: Vec<String> = workloads_gpu::factories().iter().map(|f| f.descriptor().id).collect();
    for old in ["gpu.fp32", "gpu.fp16", "gpu.int", "gpu.power", "gpu.raster.d3d12", "gpu.rt", "gpu.rt.d3d12"] {
        assert!(!ids.iter().any(|i| i == old), "{old} must not exist");
    }
}

#[test]
fn names_versions_and_units() {
    let want = [
        ("gpu.compute", "GPU Compute", "0.3.0", "FLOP"),
        ("gpu.heat", "GPU Heat", "0.2.0", "FLOP"),
        ("gpu.raster", "GPU Raster", "0.2.0", "pixel"),
        ("gpu.ray", "GPU Ray", "0.2.0", "ray"),
        ("gpu.vram", "GPU VRAM Stability", "0.1.0", "MiB"),
        ("gpu.bandwidth", "GPU VRAM Bandwidth", "0.1.0", "MiB"),
        ("gpu.mixed", "GPU 3D Mixed", "0.1.0", "pixel"),
        ("gpu.pcie", "GPU PCIe Link", "0.1.0", "MiB"),
    ];
    for (id, name, version, unit) in want {
        let d = descriptor(id);
        assert_eq!((d.name.as_str(), d.version.as_str(), d.ops_unit.as_str()), (name, version, unit), "{id}");
    }
}

#[test]
fn embedded_spirv_looks_valid() {
    let all = workloads_gpu::all_spirv();
    assert_eq!(all.len(), 12);
    for (name, spv) in all {
        assert_eq!(spv.len() % 4, 0, "{name}");
        assert_eq!(u32::from_le_bytes([spv[0], spv[1], spv[2], spv[3]]), 0x0723_0203, "{name}");
    }
}

fn descriptor(id: &str) -> workload_api::Descriptor {
    workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == id).expect(id).descriptor()
}

#[test]
fn compute_schema() {
    let d = descriptor("gpu.compute");
    assert_eq!(d.stresses, ["GPU shader cores", "FP32, FP16 or INT32 math", "moderate GPU heat"]);
    assert_eq!(
        d.params_schema,
        serde_json::json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": false,
            "x-order": ["math", "elements", "inner_iters", "device", "target_ms"],
            "x-variant": { "param": "math", "units": { "fp32": "FLOP", "fp16": "FLOP", "int32": "IOP" } },
            "properties": {
                "math": {
                    "type": "string", "enum": ["fp32", "fp16", "int32"], "default": "fp32",
                    "description": "Math type",
                    "enumDescriptions": [
                        "32-bit float multiply-add",
                        "Packed half-precision multiply-add (needs shaderFloat16)",
                        "32-bit integer hash"
                    ]
                },
                "elements": {
                    "type": "integer", "minimum": 4096u64, "maximum": 33_554_432u64, "default": 4_194_304u64,
                    "description": "Work size in 32-bit values (fp16 packs two halves in each), a multiple of 1024"
                },
                "inner_iters": {
                    "type": "integer", "minimum": 1, "maximum": 65_536u64, "default": 1024u64,
                    "description": "Math steps per dispatch"
                },
                "target_ms": {
                    "type": "integer", "minimum": 10, "maximum": 250, "default": 50u64,
                    "description": "Target GPU time per batch, in ms"
                },
                "device": {
                    "type": "integer", "minimum": -1, "maximum": 15, "default": -1,
                    "description": DEVICE_TEXT
                }
            }
        })
    );
    assert_eq!(
        d.default_params,
        serde_json::json!({
            "math": "fp32", "elements": 4_194_304u64, "inner_iters": 1024u64, "target_ms": 50u64, "device": -1
        })
    );
    let sel = d.variant_selector().expect("well-formed").expect("declared");
    assert_eq!((sel.param.as_str(), sel.default.as_str()), ("math", "fp32"));
    assert_eq!(
        sel.variants,
        [("fp32".into(), "FLOP".into()), ("fp16".into(), "FLOP".into()), ("int32".into(), "IOP".into())]
    );
    assert_eq!(d.ops_unit_for(&serde_json::json!({ "math": "int32" })), "IOP");
    assert_eq!(d.ops_unit_for(&serde_json::json!({ "math": "fp16" })), "FLOP");
    assert_eq!(d.ops_unit_for(&serde_json::json!({})), "FLOP");
    let v = jsonschema::validator_for(&d.params_schema).expect("schema");
    assert!(v.is_valid(&d.default_params));
    for math in ["fp32", "fp16", "int32"] {
        assert!(v.is_valid(&serde_json::json!({ "math": math, "elements": 4096 })), "{math}");
    }
    assert!(!v.is_valid(&serde_json::json!({ "math": "fp64" })));
    assert!(!v.is_valid(&serde_json::json!({ "elements": 4095 })));
    assert!(!v.is_valid(&serde_json::json!({ "elements": 33_554_433u64 })));
    assert!(!v.is_valid(&serde_json::json!({ "device": -2 })));
    assert!(!v.is_valid(&serde_json::json!({ "device": 16 })));
}

#[test]
fn heat_schema() {
    let d = descriptor("gpu.heat");
    assert_eq!(d.version, "0.2.0");
    assert_eq!(d.name, "GPU Heat");
    assert_eq!(d.ops_unit, "FLOP");
    assert!(d.params_schema.get("x-variant").is_none());
    let props = &d.params_schema["properties"];
    let bounds = |k: &str| (props[k]["minimum"].clone(), props[k]["maximum"].clone(), props[k]["default"].clone());
    let j = |a: u64, b: u64, c: u64| (serde_json::json!(a), serde_json::json!(b), serde_json::json!(c));
    assert_eq!(bounds("lanes"), j(16_384, 16_777_216, 1_048_576));
    assert_eq!(bounds("inner_iters"), j(1, 65_536, 8));
    assert_eq!(bounds("alu_steps"), j(1, 4096, 1536));
    assert_eq!(bounds("vram_mib"), j(16, 2048, 512));
    assert_eq!(bounds("target_ms"), j(10, 250, 100));
    assert_eq!(props["device"]["default"], -1);
    assert!(props.get("threads").is_none(), "must not clash with the engine run-level threads");
    assert_eq!(props["lanes"]["description"], "GPU threads (a multiple of 256)");
    assert_eq!(
        d.default_params,
        serde_json::json!({
            "lanes": 1_048_576u64, "inner_iters": 8u64, "alu_steps": 1536u64, "vram_mib": 512u64,
            "target_ms": 100u64, "device": -1
        })
    );
    let v = jsonschema::validator_for(&d.params_schema).expect("schema");
    assert!(v.is_valid(&serde_json::json!({ "lanes": 16_384, "vram_mib": 16 })));
    assert!(!v.is_valid(&serde_json::json!({ "lanes": 1000 })));
    assert!(!v.is_valid(&serde_json::json!({ "vram_mib": 4096 })));
    assert!(!v.is_valid(&serde_json::json!({ "threads": 4 })));
}

#[test]
fn vram_schema() {
    let d = descriptor("gpu.vram");
    assert_eq!(d.version, "0.1.0");
    assert_eq!(d.name, "GPU VRAM Stability");
    assert_eq!(d.ops_unit, "MiB");
    let props = &d.params_schema["properties"];
    for k in ["test", "vram_pct", "size_mib", "device"] {
        assert!(props.get(k).is_some(), "missing {k}");
        assert!(d.default_params.get(k).is_some(), "default_params missing {k}");
    }
    assert!(props["test"]["enum"].as_array().expect("enum").iter().any(|v| v == "cycle"));
    assert_eq!(
        d.default_params,
        serde_json::json!({ "test": "cycle", "vram_pct": 80u64, "size_mib": 0u64, "device": -1 })
    );
    let v = jsonschema::validator_for(&d.params_schema).expect("schema");
    assert!(v.is_valid(&d.default_params));
    assert!(v.is_valid(&serde_json::json!({ "test": "walking", "size_mib": 64 })));
    assert!(!v.is_valid(&serde_json::json!({ "test": "foo" })));
    assert!(!v.is_valid(&serde_json::json!({ "vram_pct": 96 })));
    assert!(!v.is_valid(&serde_json::json!({ "size_mib": 262_145 })));
    assert!(!v.is_valid(&serde_json::json!({ "threads": 4 })));
}

/// What gpu.raster and gpu.ray share: `api` first, d3d12 by default, per-api units, no engine-level `threads`.
fn check_api_selector(d: &workload_api::Descriptor, unit: &str) {
    assert_eq!(d.params_schema["x-order"][0], "api", "{}", d.id);
    assert_eq!(
        d.params_schema["x-variant"],
        serde_json::json!({ "param": "api", "units": { "d3d12": unit, "vulkan": unit } }),
        "{}",
        d.id
    );
    let api = &d.params_schema["properties"]["api"];
    assert_eq!(api["type"], "string");
    assert_eq!(api["enum"], serde_json::json!(["d3d12", "vulkan"]));
    assert_eq!(api["default"], "d3d12");
    assert_eq!(api["description"], "Graphics API");
    assert_eq!(api["enumDescriptions"], serde_json::json!(["DirectX 12", "Vulkan"]));
    assert_eq!(d.default_params["api"], "d3d12");
    let sel = d.variant_selector().expect("well-formed").expect("declared");
    assert_eq!((sel.param.as_str(), sel.default.as_str()), ("api", "d3d12"));
    assert_eq!(sel.variants, [("d3d12".into(), unit.into()), ("vulkan".into(), unit.into())]);
    assert_eq!(d.ops_unit_for(&serde_json::json!({ "api": "vulkan" })), unit);
    let v = jsonschema::validator_for(&d.params_schema).expect("schema");
    assert!(v.is_valid(&serde_json::json!({ "api": "vulkan" })));
    assert!(v.is_valid(&serde_json::json!({ "api": "d3d12" })));
    assert!(!v.is_valid(&serde_json::json!({ "api": "both" })));
    assert!(!v.is_valid(&serde_json::json!({ "api": 1 })));
}

#[test]
fn raster_schema() {
    let d = descriptor("gpu.raster");
    check_api_selector(&d, "pixel");
    let props = &d.params_schema["properties"];
    let bounds = |k: &str| (props[k]["minimum"].clone(), props[k]["maximum"].clone(), props[k]["default"].clone());
    let j = |a: u64, b: u64, c: u64| (serde_json::json!(a), serde_json::json!(b), serde_json::json!(c));
    // 1920x1080; shade_iters 300 (about 60 FPS estimated on an RTX 4060, see docs/workloads.md).
    assert_eq!(bounds("width"), j(64, 7680, 1920));
    assert_eq!(bounds("height"), j(64, 4320, 1080));
    assert_eq!(bounds("objects"), j(1, 65_536, 1024));
    assert_eq!(bounds("detail"), j(3, 256, 48));
    assert_eq!(bounds("shade_iters"), j(0, 1024, 300));
    assert_eq!(bounds("target_ms"), j(10, 250, 100));
    assert!(props.get("threads").is_none(), "must not clash with the engine run-level threads");
    assert_eq!(
        d.default_params,
        serde_json::json!({
            "api": "d3d12", "width": 1920u64, "height": 1080u64, "objects": 1024u64, "detail": 48u64,
            "shade_iters": 300u64, "target_ms": 100u64, "device": -1, "visible": false
        })
    );
    let v = jsonschema::validator_for(&d.params_schema).expect("schema");
    assert!(v.is_valid(&d.default_params));
    assert!(v.is_valid(&serde_json::json!({ "width": 64, "height": 64, "shade_iters": 0 })));
    assert!(!v.is_valid(&serde_json::json!({ "width": 7681 })));
    assert!(!v.is_valid(&serde_json::json!({ "width": 63 })));
    assert!(!v.is_valid(&serde_json::json!({ "detail": 2 })));
    assert!(!v.is_valid(&serde_json::json!({ "threads": 4 })));
    check_visible(&d);
}

#[test]
fn ray_schema() {
    let d = descriptor("gpu.ray");
    check_api_selector(&d, "ray");
    assert_eq!(d.params_schema["additionalProperties"], false);
    let props = &d.params_schema["properties"];
    let bounds = |k: &str| (props[k]["minimum"].clone(), props[k]["maximum"].clone(), props[k]["default"].clone());
    let j = |a: u64, b: u64, c: u64| (serde_json::json!(a), serde_json::json!(b), serde_json::json!(c));
    assert_eq!(bounds("width"), j(64, 7680, 1920));
    assert_eq!(bounds("height"), j(64, 4320, 1080));
    assert_eq!(bounds("objects"), j(1, 262_144, 4096));
    assert_eq!(bounds("detail"), j(3, 512, 64));
    assert_eq!(bounds("rays"), j(1, 64, 15));
    assert_eq!(bounds("target_ms"), j(10, 2000, 100));
    assert!(props.get("threads").is_none(), "must not clash with the engine run-level threads");
    assert_eq!(
        d.default_params,
        serde_json::json!({
            "api": "d3d12", "width": 1920u64, "height": 1080u64, "objects": 4096u64, "detail": 64u64, "rays": 15u64,
            "target_ms": 100u64, "device": -1, "visible": false
        })
    );
    let v = jsonschema::validator_for(&d.params_schema).expect("schema");
    assert!(v.is_valid(&d.default_params));
    assert!(v.is_valid(&serde_json::json!({ "width": 64, "height": 64, "rays": 1 })));
    assert!(!v.is_valid(&serde_json::json!({ "width": 7681 })));
    assert!(!v.is_valid(&serde_json::json!({ "rays": 65 })));
    assert!(!v.is_valid(&serde_json::json!({ "objects": 262_145 })));
    assert!(!v.is_valid(&serde_json::json!({ "threads": 4 })));
    check_visible(&d);
}

/// The optional `visible` window of gpu.raster and gpu.ray: a boolean, off by default, last in the display order.
fn check_visible(d: &workload_api::Descriptor) {
    let p = &d.params_schema["properties"]["visible"];
    assert_eq!(p["type"], "boolean", "{}", d.id);
    assert_eq!(p["default"], false, "{}", d.id);
    assert_eq!(d.default_params["visible"], false, "{}", d.id);
    assert_eq!(d.params_schema["x-order"].as_array().and_then(|o| o.last()), Some(&serde_json::json!("visible")));
    let v = jsonschema::validator_for(&d.params_schema).expect("schema");
    assert!(v.is_valid(&serde_json::json!({ "visible": true })));
    assert!(v.is_valid(&serde_json::json!({ "visible": false })));
    assert!(!v.is_valid(&serde_json::json!({ "visible": 1 })));
    assert!(!v.is_valid(&serde_json::json!({ "visible": "yes" })));
}

/// A bad `api` is a Config error on every platform, before any GPU is touched.
#[test]
fn bad_api_is_a_config_error_without_a_gpu() {
    for id in ["gpu.raster", "gpu.ray"] {
        let f = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == id).expect(id);
        let ctx = workload_api::WorkerCtx {
            worker_index: 0,
            worker_count: 1,
            seed: 1,
            cancel: workload_api::CancelToken::new(),
        };
        let mut w = f.create();
        let mut params = f.descriptor().default_params;
        params["api"] = serde_json::json!("both");
        let e = w.prepare(&ctx, &params).expect_err("bad api");
        assert_eq!(e.kind, workload_api::ErrorKind::Config, "{id}: {e}");
    }
}
