//! Host side of the Stressbench plugin ABI: loads a plugin DLL, validates it and adapts its workloads to
//! `workload_api::WorkloadFactory`. All `unsafe` lives in `ffi.rs` behind the default-on feature `dynamic`.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

#[cfg(feature = "dynamic")]
#[allow(unsafe_code)]
mod ffi;

mod discover;
pub use discover::{PluginLoad, PluginReport, PluginSource, exe_plugins_dir, load_into, load_into_with};

#[cfg(any(feature = "dynamic", test))]
use plugin_abi::SbPluginV1;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(any(feature = "dynamic", test))]
use workload_api::WorkloadClass;
use workload_api::WorkloadFactory;

/// Identity of a loaded plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginInfo {
    /// Plugin name.
    pub name: String,
    /// Plugin version.
    pub version: String,
    /// File name (not the full path) of the DLL.
    pub file_name: String,
    /// Ids of the workloads the plugin provides.
    pub workload_ids: Vec<String>,
}

/// Why a plugin could not be loaded.
#[derive(Debug, thiserror::Error)]
pub enum PluginError {
    /// Built without the `dynamic` feature.
    #[error("plugin support was not compiled in (cargo feature `dynamic`)")]
    Disabled,
    /// Relative path given.
    #[error("plugin path must be absolute: {0}")]
    NotAbsolute(PathBuf),
    /// The OS refused to load the DLL.
    #[error("cannot load plugin {path}: {message}")]
    Load {
        /// Path tried.
        path: PathBuf,
        /// OS message.
        message: String,
    },
    /// The DLL has no plugin entry export.
    #[error("{path} is not a Stressbench plugin (no stressbench_plugin_entry_v1 export)")]
    MissingEntry {
        /// Path tried.
        path: PathBuf,
    },
    /// The entry function returned null.
    #[error("plugin entry returned null")]
    NullTable,
    /// ABI version mismatch.
    #[error("plugin ABI version {found}, this build supports {expected}")]
    AbiVersion {
        /// Version reported by the plugin.
        found: u32,
        /// Version supported by this host.
        expected: u32,
    },
    /// ABI hash mismatch.
    #[error("plugin ABI hash {found:#018x} does not match {expected:#018x} (built against a different plugin-abi)")]
    AbiHash {
        /// Hash reported by the plugin.
        found: u64,
        /// Hash of this host.
        expected: u64,
    },
    /// Workload contract version mismatch.
    #[error("plugin workload contract version {found}, this build supports {expected}")]
    ContractVersion {
        /// Version reported by the plugin.
        found: u32,
        /// Version supported by this host.
        expected: u32,
    },
    /// A struct has the wrong size.
    #[error("{what}: struct_size {found}, expected {expected}")]
    StructSize {
        /// Which struct.
        what: &'static str,
        /// Size reported by the plugin.
        found: usize,
        /// Size expected by this host.
        expected: usize,
    },
    /// Workload count outside 1..=256.
    #[error("plugin declares {0} workloads (allowed 1..=256)")]
    WorkloadCount(usize),
    /// A required function pointer is null.
    #[error("workload #{index}: missing required function `{name}`")]
    MissingFunction {
        /// Workload index.
        index: usize,
        /// Function name.
        name: &'static str,
    },
    /// A plugin string is not valid.
    #[error("{what}: invalid string (null pointer with nonzero length or not UTF-8)")]
    BadString {
        /// Which string.
        what: String,
    },
    /// A workload descriptor is not valid.
    #[error("workload #{index}: bad descriptor: {reason}")]
    BadDescriptor {
        /// Workload index.
        index: usize,
        /// Reason.
        reason: String,
    },
    /// A plugin pointer is not aligned for the type it points to.
    #[error("{what}: pointer is not aligned")]
    Misaligned {
        /// Which pointer.
        what: &'static str,
    },
}

/// A validated plugin and its workload factories.
pub struct LoadedPlugin {
    /// Plugin identity.
    pub info: PluginInfo,
    factories: Vec<Arc<dyn WorkloadFactory>>,
}

impl LoadedPlugin {
    /// Clones of the workload factories.
    pub fn factories(&self) -> Vec<Arc<dyn WorkloadFactory>> {
        self.factories.clone()
    }
}

/// Loads `path` (must be absolute), validates it and never unloads it.
pub fn load_plugin(path: &Path) -> Result<LoadedPlugin, PluginError> {
    if !path.is_absolute() {
        return Err(PluginError::NotAbsolute(path.to_path_buf()));
    }
    #[cfg(feature = "dynamic")]
    {
        load_dynamic(path)
    }
    #[cfg(not(feature = "dynamic"))]
    {
        Err(PluginError::Disabled)
    }
}

/// Safe header validation used by ffi (unit-testable with a hand-built table).
#[cfg(any(feature = "dynamic", test))]
pub(crate) fn check_header(t: &SbPluginV1) -> Result<(), PluginError> {
    if t.abi_version != plugin_abi::ABI_VERSION {
        return Err(PluginError::AbiVersion { found: t.abi_version, expected: plugin_abi::ABI_VERSION });
    }
    if t.abi_hash != plugin_abi::ABI_HASH {
        return Err(PluginError::AbiHash { found: t.abi_hash, expected: plugin_abi::ABI_HASH });
    }
    if t.contract_version != workload_api::CONTRACT_VERSION {
        return Err(PluginError::ContractVersion { found: t.contract_version, expected: workload_api::CONTRACT_VERSION });
    }
    if t.struct_size != size_of::<SbPluginV1>() {
        return Err(PluginError::StructSize { what: "plugin table", found: t.struct_size, expected: size_of::<SbPluginV1>() });
    }
    if !(1..=256).contains(&t.workload_count) {
        return Err(PluginError::WorkloadCount(t.workload_count));
    }
    Ok(())
}

#[cfg(any(feature = "dynamic", test))]
fn check_id(id: &str, class: WorkloadClass) -> Result<(), String> {
    let segs: Vec<&str> = id.split('.').collect();
    if segs.len() < 3 {
        return Err("must have at least 3 dot-separated segments (<class>.<vendor>.<name>)".into());
    }
    if segs.iter().any(|s| s.is_empty() || !s.chars().all(|c| matches!(c, 'a'..='z' | '0'..='9' | '_' | '-'))) {
        return Err("segments must be non-empty and use only [a-z0-9_-]".into());
    }
    let expected = match class {
        WorkloadClass::Cpu => "cpu",
        WorkloadClass::Memory => "mem",
        WorkloadClass::Gpu => "gpu",
        WorkloadClass::Storage => "storage",
    };
    if segs[0] != expected {
        return Err(format!("id class segment `{}` does not match class `{}`", segs[0], expected));
    }
    if segs[1] == "stressbench" {
        return Err("vendor `stressbench` is reserved".into());
    }
    Ok(())
}

/// Parses descriptor JSON: an object of `Descriptor` fields; the host stamps `contract_version`.
#[cfg(any(feature = "dynamic", test))]
pub(crate) fn parse_descriptor(index: usize, json: &str) -> Result<workload_api::Descriptor, PluginError> {
    let bad = |reason: String| PluginError::BadDescriptor { index, reason };
    let mut v: serde_json::Value = serde_json::from_str(json).map_err(|e| bad(format!("invalid JSON: {e}")))?;
    let obj = v.as_object_mut().ok_or_else(|| bad("descriptor is not a JSON object".into()))?;
    obj.insert("contract_version".into(), serde_json::json!(workload_api::CONTRACT_VERSION));
    let d: workload_api::Descriptor = serde_json::from_value(v).map_err(|e| bad(e.to_string()))?;
    check_id(&d.id, d.class).map_err(|reason| bad(format!("id `{}`: {reason}", d.id)))?;
    Ok(d)
}

/// Maps a plugin error kind to the engine's; unknown values become `Internal`.
#[cfg(any(feature = "dynamic", test))]
pub(crate) fn map_kind(k: u32) -> workload_api::ErrorKind {
    use workload_api::ErrorKind;
    match k {
        plugin_abi::SB_KIND_CONFIG => ErrorKind::Config,
        plugin_abi::SB_KIND_RESOURCE => ErrorKind::Resource,
        plugin_abi::SB_KIND_HARDWARE_FAULT => ErrorKind::HardwareFault,
        plugin_abi::SB_KIND_UNSUPPORTED => ErrorKind::Unsupported,
        _ => ErrorKind::Internal,
    }
}

#[cfg(feature = "dynamic")]
fn load_dynamic(path: &Path) -> Result<LoadedPlugin, PluginError> {
    let raw = ffi::load_raw(path)?;
    let file_name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let provenance = Arc::new(serde_json::json!({"name": raw.name, "version": raw.version, "file": file_name}));
    let mut ids: Vec<String> = Vec::new();
    let mut factories: Vec<Arc<dyn WorkloadFactory>> = Vec::new();
    for (index, w) in raw.workloads.into_iter().enumerate() {
        let descriptor = parse_descriptor(index, &w.descriptor_json)?;
        if ids.contains(&descriptor.id) {
            return Err(PluginError::BadDescriptor { index, reason: format!("duplicate id {}", descriptor.id) });
        }
        ids.push(descriptor.id.clone());
        factories.push(Arc::new(adapter::PluginFactory { descriptor, raw: w, provenance: provenance.clone() }));
    }
    Ok(LoadedPlugin { info: PluginInfo { name: raw.name, version: raw.version, file_name, workload_ids: ids }, factories })
}

#[cfg(feature = "dynamic")]
mod adapter {
    use super::{ffi, map_kind};
    use plugin_abi::{SB_VERIFY_FULL, SB_VERIFY_QUICK};
    use serde_json::Value;
    use std::sync::Arc;
    use workload_api::{
        Descriptor, ErrorKind, IterationResult, Metric, VerifyLevel, VerifyOutcome, WlError, Workload, WorkloadFactory, WorkerCtx,
    };

    const CREATE_FAILED: &str = "plugin failed to create a workload instance";

    pub(super) struct PluginFactory {
        pub(super) descriptor: Descriptor,
        pub(super) raw: ffi::RawWorkload,
        pub(super) provenance: Arc<Value>,
    }

    impl WorkloadFactory for PluginFactory {
        fn descriptor(&self) -> Descriptor {
            self.descriptor.clone()
        }
        fn create(&self) -> Box<dyn Workload> {
            Box::new(PluginWorkload { inst: self.raw.create(), provenance: self.provenance.clone() })
        }
    }

    struct PluginWorkload {
        inst: Option<ffi::RawInstance>,
        provenance: Arc<Value>,
    }

    fn plugin_err((kind, msg): (u32, String)) -> WlError {
        let msg = if msg.is_empty() { "plugin error (no message)".to_owned() } else { msg };
        WlError::new(map_kind(kind), msg)
    }

    impl Workload for PluginWorkload {
        fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
            let Some(inst) = self.inst.as_mut() else {
                return Err(WlError::new(ErrorKind::Resource, CREATE_FAILED));
            };
            inst.prepare(ctx, &params.to_string()).map_err(plugin_err)
        }

        fn run_iteration(&mut self, ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
            let Some(inst) = self.inst.as_mut() else {
                return Err(WlError::new(ErrorKind::Resource, CREATE_FAILED));
            };
            let it = inst.run_iteration(ctx).map_err(plugin_err)?;
            let extra = if it.extra_json.is_empty() {
                Vec::new()
            } else {
                serde_json::from_str::<Vec<Metric>>(&it.extra_json)
                    .map_err(|e| WlError::new(ErrorKind::Internal, format!("plugin returned invalid metrics JSON: {e}")))?
            };
            Ok(IterationResult { ops: it.ops, bytes: it.bytes, extra })
        }

        fn verify(&mut self, ctx: &WorkerCtx, level: VerifyLevel) -> VerifyOutcome {
            let Some(inst) = self.inst.as_mut() else {
                return VerifyOutcome::Fail { errors: 1, detail: CREATE_FAILED.into() };
            };
            let lvl = match level {
                VerifyLevel::Quick => SB_VERIFY_QUICK,
                VerifyLevel::Full => SB_VERIFY_FULL,
            };
            let (outcome, errors, detail) = inst.verify(ctx, lvl);
            super::map_verify(outcome, errors, detail)
        }

        fn teardown(&mut self) {
            if let Some(inst) = self.inst.as_mut() {
                inst.teardown();
            }
        }

        fn describe(&self) -> Option<Value> {
            let mut obj = match self.inst.as_ref().and_then(|i| i.describe()).and_then(|s| serde_json::from_str::<Value>(&s).ok()) {
                Some(Value::Object(m)) => m,
                _ => serde_json::Map::new(),
            };
            obj.insert("plugin".into(), (*self.provenance).clone());
            Some(Value::Object(obj))
        }
    }
}

/// Maps a plugin verify outcome to the engine's; a failure always counts at least one error.
#[cfg(any(feature = "dynamic", test))]
pub(crate) fn map_verify(outcome: u32, errors: u64, detail: String) -> workload_api::VerifyOutcome {
    use workload_api::VerifyOutcome;
    match outcome {
        plugin_abi::SB_OUTCOME_PASS => VerifyOutcome::Pass,
        plugin_abi::SB_OUTCOME_FAIL => VerifyOutcome::Fail {
            errors: errors.max(1),
            detail: if detail.is_empty() { "plugin reported a verify failure without details".into() } else { detail },
        },
        n => VerifyOutcome::Fail { errors: errors.max(1), detail: format!("plugin returned unknown verify outcome {n}") },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plugin_abi::{ABI_HASH, ABI_VERSION, CONTRACT_VERSION, SbStr};

    #[test]
    fn verify_mapping() {
        use workload_api::VerifyOutcome as V;
        assert!(matches!(map_verify(plugin_abi::SB_OUTCOME_PASS, 0, String::new()), V::Pass));
        match map_verify(plugin_abi::SB_OUTCOME_FAIL, 0, String::new()) {
            V::Fail { errors, detail } => {
                assert_eq!(errors, 1);
                assert_eq!(detail, "plugin reported a verify failure without details");
            }
            _ => panic!("expected Fail"),
        }
        match map_verify(plugin_abi::SB_OUTCOME_FAIL, 5, "x".into()) {
            V::Fail { errors, detail } => assert_eq!((errors, detail.as_str()), (5, "x")),
            _ => panic!("expected Fail"),
        }
        match map_verify(7, 0, String::new()) {
            V::Fail { errors, detail } => {
                assert_eq!(errors, 1);
                assert!(detail.contains('7'));
            }
            _ => panic!("expected Fail"),
        }
    }

    fn good() -> SbPluginV1 {
        SbPluginV1 {
            struct_size: size_of::<SbPluginV1>(),
            abi_version: ABI_VERSION,
            abi_hash: ABI_HASH,
            contract_version: CONTRACT_VERSION,
            name: SbStr::EMPTY,
            version: SbStr::EMPTY,
            workload_count: 1,
            workloads: std::ptr::null(),
        }
    }

    #[test]
    fn header_checks() {
        assert!(check_header(&good()).is_ok());
        assert!(matches!(check_header(&SbPluginV1 { abi_version: 2, ..good() }), Err(PluginError::AbiVersion { found: 2, .. })));
        assert!(matches!(check_header(&SbPluginV1 { abi_hash: 1, ..good() }), Err(PluginError::AbiHash { found: 1, .. })));
        assert!(matches!(
            check_header(&SbPluginV1 { contract_version: 7, ..good() }),
            Err(PluginError::ContractVersion { found: 7, .. })
        ));
        assert!(matches!(check_header(&SbPluginV1 { struct_size: 3, ..good() }), Err(PluginError::StructSize { found: 3, .. })));
        assert!(matches!(check_header(&SbPluginV1 { workload_count: 0, ..good() }), Err(PluginError::WorkloadCount(0))));
        assert!(matches!(check_header(&SbPluginV1 { workload_count: 257, ..good() }), Err(PluginError::WorkloadCount(257))));
        assert!(check_header(&SbPluginV1 { workload_count: 256, ..good() }).is_ok());
    }

    fn desc(id: &str, class: &str) -> String {
        serde_json::json!({
            "id": id, "version": "1.0.0", "class": class, "name": "n", "description": "d",
            "params_schema": {"type": "object"}, "default_params": {}, "ops_unit": "ops",
            "requirements": {"needs_admin": false, "needs_pawnio": false, "cpu_features": []},
            "contract_version": 99
        })
        .to_string()
    }

    #[test]
    fn descriptor_parsing() {
        for (id, class) in [("cpu.a-b_c.d1", "cpu"), ("mem.acme.x", "memory"), ("gpu.acme.raster.v2", "gpu"), ("storage.acme.seq-test", "storage")] {
            let d = parse_descriptor(0, &desc(id, class)).expect(id);
            assert_eq!(d.id, id);
            assert_eq!(d.contract_version, workload_api::CONTRACT_VERSION);
        }
        let bad = [
            ("cpu.x", "cpu"),
            ("cpu..x", "cpu"),
            ("cpu.x.", "cpu"),
            (".cpu.x", "cpu"),
            ("cpu.Acme.x", "cpu"),
            ("cpu.a b.x", "cpu"),
            ("cpu.a.b.c.", "cpu"),
            ("gpu.acme.x", "cpu"),
            ("memory.acme.x", "memory"),
            ("plugin.acme.x", "cpu"),
            ("cpu.stressbench.x", "cpu"),
        ];
        for (id, class) in bad {
            assert!(matches!(parse_descriptor(3, &desc(id, class)), Err(PluginError::BadDescriptor { index: 3, .. })), "{id}");
        }
        assert!(matches!(parse_descriptor(0, "[1]"), Err(PluginError::BadDescriptor { .. })));
        assert!(matches!(parse_descriptor(0, "not json"), Err(PluginError::BadDescriptor { .. })));
        assert!(matches!(parse_descriptor(0, r#"{"id":"cpu.a.x"}"#), Err(PluginError::BadDescriptor { .. })));
    }

    #[test]
    fn class_segments_agree_with_abi() {
        let m = [
            (WorkloadClass::Cpu, "cpu"),
            (WorkloadClass::Memory, "mem"),
            (WorkloadClass::Gpu, "gpu"),
            (WorkloadClass::Storage, "storage"),
        ];
        for (class, seg) in m {
            assert!(plugin_abi::ID_CLASS_SEGMENTS.contains(&seg));
            assert!(check_id(&format!("{seg}.acme.x"), class).is_ok());
        }
        assert_eq!(m.len(), plugin_abi::ID_CLASS_SEGMENTS.len());
    }

    #[test]
    fn kinds() {
        use workload_api::ErrorKind as K;
        assert_eq!(map_kind(0), K::Config);
        assert_eq!(map_kind(1), K::Resource);
        assert_eq!(map_kind(2), K::HardwareFault);
        assert_eq!(map_kind(3), K::Unsupported);
        assert_eq!(map_kind(4), K::Internal);
        assert_eq!(map_kind(99), K::Internal);
    }
}
