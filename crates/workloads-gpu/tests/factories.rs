//! Descriptor sanity checks for every GPU factory (no GPU needed).
use std::collections::HashSet;
use workload_api::{CONTRACT_VERSION, WorkloadClass};

#[test]
fn all_descriptors_are_valid() {
    let mut ids = HashSet::new();
    let factories = workloads_gpu::factories();
    let order: Vec<String> = factories.iter().map(|f| f.descriptor().id).collect();
    #[allow(unused_mut)] // pushed to on Windows only
    let mut expected = vec!["gpu.fp32", "gpu.fp16", "gpu.int", "gpu.power", "gpu.vram", "gpu.pcie", "gpu.raster", "gpu.rt"];
    #[cfg(windows)]
    expected.extend(["gpu.raster.d3d12", "gpu.rt.d3d12"]);
    assert_eq!(order, expected);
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
    let all = workloads_gpu::all_spirv();
    assert_eq!(all.len(), 10);
    for (name, spv) in all {
        assert_eq!(spv.len() % 4, 0, "{name}");
        assert_eq!(u32::from_le_bytes([spv[0], spv[1], spv[2], spv[3]]), 0x0723_0203, "{name}");
    }
}

fn descriptor(id: &str) -> workload_api::Descriptor {
    workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == id).expect(id).descriptor()
}

#[test]
fn fp32_descriptor_unchanged() {
    let d = descriptor("gpu.fp32");
    assert_eq!(d.version, "0.2.0");
    assert_eq!(d.name, "GPU FP32 FMA");
    assert_eq!(d.ops_unit, "FLOP");
    assert_eq!(
        d.description,
        "Chaotic logistic-map FP32 multiply/FMA chains on the GPU (Vulkan compute). The result of every iteration is read back and compared bit-for-bit with a golden captured at prepare, which also checks that two identical runs agree. GPU workloads always run one worker."
    );
    assert_eq!(
        d.params_schema,
        serde_json::json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "elements": {
                    "type": "integer", "minimum": 4096u64, "maximum": 33_554_432u64, "default": 4_194_304u64,
                    "description": "Total floats (a multiple of 1024)"
                },
                "inner_iters": {
                    "type": "integer", "minimum": 1, "maximum": 65_536u64, "default": 1024u64,
                    "description": "Logistic-map steps per dispatch"
                },
                "target_ms": {
                    "type": "integer", "minimum": 10, "maximum": 250, "default": 50u64,
                    "description": "GPU time per submit, set by calibration"
                },
                "device": {
                    "type": "integer", "minimum": -1, "maximum": 15, "default": -1,
                    "description": "Vulkan device index in enumeration order (-1 = auto: first discrete GPU, else the first usable device)"
                }
            }
        })
    );
    assert_eq!(
        d.default_params,
        serde_json::json!({ "elements": 4_194_304u64, "inner_iters": 1024u64, "target_ms": 50u64, "device": -1 })
    );
}

#[test]
fn fp16_int_schema() {
    let h = descriptor("gpu.fp16");
    assert_eq!(h.params_schema["properties"]["elements"]["default"], 8_388_608u64);
    assert_eq!(h.params_schema["properties"]["elements"]["maximum"], 67_108_864u64);
    assert_eq!(h.params_schema["properties"]["elements"]["minimum"], 8192u64);
    assert_eq!(h.params_schema["properties"]["elements"]["description"], "Total half-precision values (a multiple of 2048)");
    assert_eq!(h.params_schema["properties"]["inner_iters"]["description"], "Coupled logistic-map steps per dispatch");
    assert_eq!(h.version, "0.1.0");
    let i = descriptor("gpu.int");
    assert_eq!(i.params_schema["properties"]["elements"]["default"], 4_194_304u64);
    assert_eq!(i.params_schema["properties"]["elements"]["maximum"], 33_554_432u64);
    assert_eq!(i.params_schema["properties"]["elements"]["description"], "Total 32-bit words (a multiple of 1024)");
    assert_eq!(i.params_schema["properties"]["inner_iters"]["description"], "Hash steps per dispatch");
    assert_eq!(i.ops_unit, "IOP");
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

#[test]
fn power_schema() {
    let d = descriptor("gpu.power");
    assert_eq!(d.version, "0.1.0");
    assert_eq!(d.name, "GPU power virus");
    assert_eq!(d.ops_unit, "FLOP");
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
    assert_eq!(props["lanes"]["description"], "GPU invocations (a multiple of 256); each owns 8 state words");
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
    assert_eq!(d.name, "GPU VRAM pattern test");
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

/// gpu.raster.d3d12 is the same workload over D3D12: identical schema and defaults except the `device` text.
#[cfg(windows)]
#[test]
fn raster_d3d12_schema() {
    let d = descriptor("gpu.raster.d3d12");
    let v = descriptor("gpu.raster");
    assert_eq!(d.version, "0.1.0");
    assert_eq!(d.class, WorkloadClass::Gpu);
    assert_eq!(d.name, "GPU raster scene (D3D12)");
    assert_eq!(d.ops_unit, "pixel");
    assert_eq!(d.default_params, v.default_params);
    let mut dp = d.params_schema.clone();
    let mut vp = v.params_schema.clone();
    let dev_d = dp["properties"]["device"]["description"].take();
    let dev_v = vp["properties"]["device"]["description"].take();
    assert_ne!(dev_d, dev_v);
    assert!(dev_d.as_str().unwrap().starts_with("D3D12 adapter index"));
    assert_eq!(dp, vp, "schema must match gpu.raster apart from the device description");
    assert!(d.description.contains("(Direct3D 12 graphics pipeline)"));
    assert!(d.description.contains("R8G8B8A8_UINT"));
    let validator = jsonschema::validator_for(&d.params_schema).expect("schema");
    assert!(validator.is_valid(&d.default_params));
}

#[test]
fn raster_schema() {
    let d = descriptor("gpu.raster");
    assert_eq!(d.version, "0.1.0");
    assert_eq!(d.name, "GPU raster scene");
    assert_eq!(d.ops_unit, "pixel");
    let props = &d.params_schema["properties"];
    let bounds = |k: &str| (props[k]["minimum"].clone(), props[k]["maximum"].clone(), props[k]["default"].clone());
    let j = |a: u64, b: u64, c: u64| (serde_json::json!(a), serde_json::json!(b), serde_json::json!(c));
    assert_eq!(bounds("width"), j(64, 7680, 1920));
    assert_eq!(bounds("height"), j(64, 4320, 1080));
    assert_eq!(bounds("objects"), j(1, 65_536, 1024));
    assert_eq!(bounds("detail"), j(3, 256, 48));
    assert_eq!(bounds("shade_iters"), j(0, 256, 16));
    assert_eq!(bounds("target_ms"), j(10, 250, 100));
    assert_eq!(props["device"]["default"], -1);
    assert!(props.get("threads").is_none(), "must not clash with the engine run-level threads");
    assert_eq!(
        d.default_params,
        serde_json::json!({
            "width": 1920u64, "height": 1080u64, "objects": 1024u64, "detail": 48u64, "shade_iters": 16u64,
            "target_ms": 100u64, "device": -1
        })
    );
    let v = jsonschema::validator_for(&d.params_schema).expect("schema");
    assert!(v.is_valid(&d.default_params));
    assert!(v.is_valid(&serde_json::json!({ "width": 64, "height": 64, "shade_iters": 0 })));
    assert!(!v.is_valid(&serde_json::json!({ "width": 7681 })));
    assert!(!v.is_valid(&serde_json::json!({ "width": 63 })));
    assert!(!v.is_valid(&serde_json::json!({ "detail": 2 })));
    assert!(!v.is_valid(&serde_json::json!({ "threads": 4 })));
}

#[test]
fn rt_schema() {
    let d = descriptor("gpu.rt");
    assert_eq!(d.version, "0.1.0");
    assert_eq!(d.name, "GPU ray query");
    assert_eq!(d.ops_unit, "ray");
    assert_eq!(d.params_schema["additionalProperties"], false);
    let props = &d.params_schema["properties"];
    let bounds = |k: &str| (props[k]["minimum"].clone(), props[k]["maximum"].clone(), props[k]["default"].clone());
    let j = |a: u64, b: u64, c: u64| (serde_json::json!(a), serde_json::json!(b), serde_json::json!(c));
    assert_eq!(bounds("width"), j(64, 7680, 1920));
    assert_eq!(bounds("height"), j(64, 4320, 1080));
    assert_eq!(bounds("objects"), j(1, 262_144, 4096));
    assert_eq!(bounds("detail"), j(3, 512, 64));
    assert_eq!(bounds("rays"), j(1, 64, 4));
    assert_eq!(bounds("target_ms"), j(10, 2000, 100));
    assert_eq!(props["device"]["default"], -1);
    assert!(props.get("threads").is_none(), "must not clash with the engine run-level threads");
    assert_eq!(
        d.default_params,
        serde_json::json!({
            "width": 1920u64, "height": 1080u64, "objects": 4096u64, "detail": 64u64, "rays": 4u64,
            "target_ms": 100u64, "device": -1
        })
    );
    let v = jsonschema::validator_for(&d.params_schema).expect("schema");
    assert!(v.is_valid(&d.default_params));
    assert!(v.is_valid(&serde_json::json!({ "width": 64, "height": 64, "rays": 1 })));
    assert!(!v.is_valid(&serde_json::json!({ "width": 7681 })));
    assert!(!v.is_valid(&serde_json::json!({ "rays": 65 })));
    assert!(!v.is_valid(&serde_json::json!({ "objects": 262_145 })));
    assert!(!v.is_valid(&serde_json::json!({ "threads": 4 })));
}

/// gpu.rt.d3d12 is the same workload over D3D12: identical schema and defaults except the `device` text.
#[cfg(windows)]
#[test]
fn rt_d3d12_schema() {
    let d = descriptor("gpu.rt.d3d12");
    let v = descriptor("gpu.rt");
    assert_eq!(d.version, "0.1.0");
    assert_eq!(d.class, WorkloadClass::Gpu);
    assert_eq!(d.name, "GPU ray query (D3D12)");
    assert_eq!(d.ops_unit, "ray");
    assert_eq!(d.default_params, v.default_params);
    let mut dp = d.params_schema.clone();
    let mut vp = v.params_schema.clone();
    let dev_d = dp["properties"]["device"]["description"].take();
    let dev_v = vp["properties"]["device"]["description"].take();
    assert_ne!(dev_d, dev_v);
    assert!(dev_d.as_str().unwrap().starts_with("D3D12 adapter index"));
    assert_eq!(dp, vp, "schema must match gpu.rt apart from the device description");
    assert!(d.description.contains("(DXR 1.1 inline ray queries in a compute shader, no window)"));
    assert!(!d.description.contains("VK_KHR_ray_query"));
    let validator = jsonschema::validator_for(&d.params_schema).expect("schema");
    assert!(validator.is_valid(&d.default_params));
}
