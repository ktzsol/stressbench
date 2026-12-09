//! Versioned C ABI for Stressbench workload plugins.
//!
//! A plugin is a DLL exporting `stressbench_plugin_entry_v1` ([`ENTRY_SYMBOL`], type [`SbEntryV1`]). The host
//! loads it by absolute path and adapts each workload it declares. This crate holds types and constants only.
//!
//! # ABI contract
//!
//! - (a) The entry symbol may be called more than once per process (each load), from any thread, and must
//!   return an equivalent table each time.
//! - (b) Every pointer reachable from the returned [`SbPluginV1`] (strings, workloads array, `factory_data`,
//!   function pointers) stays valid for the process lifetime: the host never unloads plugins.
//! - (c) `create` and reading descriptors may happen concurrently from many threads; one instance is used by
//!   one thread at a time (possibly a different thread than the one that called `create`).
//! - (d) Plugins must NEVER unwind or panic across the boundary (wrap every export in `catch_unwind`; no C++
//!   exceptions).
//! - (e) Out-strings written by the plugin stay valid until the next call on the same instance or `destroy`;
//!   the host copies them immediately.
//! - (f) `ctx` and its cancel callback are valid only during the call.
//! - (g) `run_iteration` should take roughly 20-100 ms, must return a full iteration or an error (never a
//!   partial one), and may poll `is_cancelled`, but cancellation is enforced only between iterations.
//! - (h) `verify` reports faults since the previous verify, then resets.
//! - (i) Abandoned instances (stuck workers) are never torn down or destroyed.
//! - (j) All strings are UTF-8 and not NUL-terminated; `ptr` may be null only when `len == 0`.
//! - (k) `descriptor_json` is a JSON object of `workload_api::Descriptor` fields WITHOUT `contract_version`
//!   (the host stamps it); the id must be `<class>.<vendor>.<name>` where the class segment (cpu|mem|gpu|storage;
//!   memory → mem) matches the descriptor's class; vendor `stressbench` is reserved; an id equal to a built-in
//!   workload is rejected by the registry.
//! - (l) Lifecycle: `teardown` may be called after a failed `prepare`; `destroy` may be called without `prepare`
//!   or `teardown` having run (e.g. `create` succeeded, `prepare` never called) and is never called for abandoned
//!   instances; `describe` is called only after a successful `prepare` and may write instance-owned buffers;
//!   `create` returning null is reported as a Resource error.
//! - (m) Describe output (JSON object) is stored with the run. For class gpu it SHOULD contain "kind":"gpu", a
//!   non-empty "name", and either "pci_bus_id" ("DDDD:BB:DD.F" hex) or "api" ("vulkan"|"d3d12") with
//!   "vulkan_index"/"d3d12_index" (the GPU's position in the `device` order: DXGI high-performance order on
//!   Windows, software adapters skipped, for either API); without them runs compare as "unresolved" GPU identity.
//!   The key "plugin" is reserved (the host overwrites it).
#![forbid(unsafe_code)]

use core::ffi::c_void;

/// ABI version of this crate.
pub const ABI_VERSION: u32 = 1;
/// Workload-semantics version (mirrors `workload_api::CONTRACT_VERSION`; the host asserts equality in a test).
pub const CONTRACT_VERSION: u32 = 1;
/// NUL-terminated exported symbol name.
pub const ENTRY_SYMBOL: &[u8] = b"stressbench_plugin_entry_v1\0";
/// Workload ids are `<class>.<vendor>.<name>[.<more>]`; class segment per WorkloadClass: cpu, mem (memory), gpu, storage.
pub const ID_CLASS_SEGMENTS: [&str; 4] = ["cpu", "mem", "gpu", "storage"];

/// Status code returned by plugin functions.
pub type SbStatus = i32;
/// Success.
pub const SB_OK: SbStatus = 0;
/// Failure; the error out-parameter is filled.
pub const SB_ERR: SbStatus = 1;
/// describe: nothing to report.
pub const SB_NONE: SbStatus = 2;

/// Error kind: bad configuration.
pub const SB_KIND_CONFIG: u32 = 0;
/// Error kind: resource unavailable.
pub const SB_KIND_RESOURCE: u32 = 1;
/// Error kind: suspected hardware fault.
pub const SB_KIND_HARDWARE_FAULT: u32 = 2;
/// Error kind: unsupported on this machine.
pub const SB_KIND_UNSUPPORTED: u32 = 3;
/// Error kind: internal bug.
pub const SB_KIND_INTERNAL: u32 = 4;

/// Verify level: cheap check.
pub const SB_VERIFY_QUICK: u32 = 0;
/// Verify level: thorough check.
pub const SB_VERIFY_FULL: u32 = 1;
/// Verify outcome: no faults.
pub const SB_OUTCOME_PASS: u32 = 0;
/// Verify outcome: faults detected.
pub const SB_OUTCOME_FAIL: u32 = 1;

/// Borrowed UTF-8 string (not NUL-terminated).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SbStr {
    /// Start of the bytes; null only when `len == 0`.
    pub ptr: *const u8,
    /// Length in bytes.
    pub len: usize,
}

impl SbStr {
    /// The empty string.
    pub const EMPTY: SbStr = SbStr { ptr: core::ptr::null(), len: 0 };
    /// Borrow a str; the caller keeps it alive as long as the ABI requires.
    #[allow(clippy::should_implement_trait)]
    pub const fn from_str(s: &str) -> SbStr {
        SbStr { ptr: s.as_ptr(), len: s.len() }
    }
}

/// Host information passed to the entry function.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SbHostV1 {
    /// `size_of::<SbHostV1>()`.
    pub struct_size: usize,
    /// Host ABI version.
    pub abi_version: u32,
    /// Host version string.
    pub host_version: SbStr,
}

/// Per-call worker context.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SbWorkerCtxV1 {
    /// `size_of::<SbWorkerCtxV1>()`.
    pub struct_size: usize,
    /// Index of this worker.
    pub worker_index: u32,
    /// Total number of workers.
    pub worker_count: u32,
    /// Run seed.
    pub seed: u64,
    /// Opaque data for `is_cancelled`.
    pub cancel_data: *const c_void,
    /// Cancel poll callback. Returns C `bool`/`_Bool` (1 byte, 0 or 1).
    pub is_cancelled: Option<unsafe extern "C" fn(cancel_data: *const c_void) -> bool>,
}

/// Error out-parameter.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SbErrorV1 {
    /// One of the `SB_KIND_*` values.
    pub kind: u32,
    /// Message.
    pub message: SbStr,
}

/// Result of one iteration.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SbIterationV1 {
    /// Operations performed.
    pub ops: u64,
    /// Bytes processed.
    pub bytes: u64,
    /// JSON array of `{name,unit,value}`; empty = no metrics.
    pub extra_json: SbStr,
}

/// Result of a verify call.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SbVerifyV1 {
    /// One of the `SB_OUTCOME_*` values.
    pub outcome: u32,
    /// Number of faults.
    pub errors: u64,
    /// Human detail.
    pub detail: SbStr,
}

/// Create an instance; null = failure.
pub type SbCreateFn = unsafe extern "C" fn(factory_data: *const c_void) -> *mut c_void;
/// Destroy an instance.
pub type SbDestroyFn = unsafe extern "C" fn(inst: *mut c_void);
/// Prepare an instance.
pub type SbPrepareFn =
    unsafe extern "C" fn(inst: *mut c_void, ctx: *const SbWorkerCtxV1, params_json: SbStr, err: *mut SbErrorV1) -> SbStatus;
/// Run one iteration.
pub type SbRunIterationFn =
    unsafe extern "C" fn(inst: *mut c_void, ctx: *const SbWorkerCtxV1, out: *mut SbIterationV1, err: *mut SbErrorV1) -> SbStatus;
/// Verify.
pub type SbVerifyFn = unsafe extern "C" fn(inst: *mut c_void, ctx: *const SbWorkerCtxV1, level: u32, out: *mut SbVerifyV1);
/// Tear down (optional).
pub type SbTeardownFn = unsafe extern "C" fn(inst: *mut c_void);
/// Describe: SB_OK + JSON object, or SB_NONE.
pub type SbDescribeFn = unsafe extern "C" fn(inst: *mut c_void, out_json: *mut SbStr) -> SbStatus;

/// One workload declared by a plugin.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SbWorkloadV1 {
    /// `size_of::<SbWorkloadV1>()`.
    pub struct_size: usize,
    /// Descriptor JSON (see contract (k)).
    pub descriptor_json: SbStr,
    /// Passed to `create`.
    pub factory_data: *const c_void,
    /// Required.
    pub create: Option<SbCreateFn>,
    /// Required.
    pub destroy: Option<SbDestroyFn>,
    /// Required.
    pub prepare: Option<SbPrepareFn>,
    /// Required.
    pub run_iteration: Option<SbRunIterationFn>,
    /// Required.
    pub verify: Option<SbVerifyFn>,
    /// Optional.
    pub teardown: Option<SbTeardownFn>,
    /// Optional.
    pub describe: Option<SbDescribeFn>,
}

/// The table a plugin returns from its entry function.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SbPluginV1 {
    /// `size_of::<SbPluginV1>()`.
    pub struct_size: usize,
    /// Must equal [`ABI_VERSION`].
    pub abi_version: u32,
    /// Must equal [`ABI_HASH`].
    pub abi_hash: u64,
    /// Must equal [`CONTRACT_VERSION`].
    pub contract_version: u32,
    /// Plugin name.
    pub name: SbStr,
    /// Plugin version.
    pub version: SbStr,
    /// Number of entries in `workloads`.
    pub workload_count: usize,
    /// Array of `workload_count` workloads.
    pub workloads: *const SbWorkloadV1,
}

/// Type of the exported entry function.
pub type SbEntryV1 = unsafe extern "C" fn(host: *const SbHostV1) -> *const SbPluginV1;

/// Canonical hand-written description of every struct above, in declaration order. Changing any struct MUST
/// change this string.
pub const ABI_LAYOUT: &str = "\
SbStr{ptr:ptr,len:usize};\
SbHostV1{struct_size:usize,abi_version:u32,host_version:SbStr};\
SbWorkerCtxV1{struct_size:usize,worker_index:u32,worker_count:u32,seed:u64,cancel_data:ptr,is_cancelled:fnptr(cancel_data:ptr)->bool};\
SbErrorV1{kind:u32,message:SbStr};\
SbIterationV1{ops:u64,bytes:u64,extra_json:SbStr};\
SbVerifyV1{outcome:u32,errors:u64,detail:SbStr};\
SbCreateFn{factory_data:ptr}->ptr;\
SbDestroyFn{inst:ptr};\
SbPrepareFn{inst:ptr,ctx:ptr,params_json:SbStr,err:ptr}->i32;\
SbRunIterationFn{inst:ptr,ctx:ptr,out:ptr,err:ptr}->i32;\
SbVerifyFn{inst:ptr,ctx:ptr,level:u32,out:ptr};\
SbTeardownFn{inst:ptr};\
SbDescribeFn{inst:ptr,out_json:ptr}->i32;\
SbWorkloadV1{struct_size:usize,descriptor_json:SbStr,factory_data:ptr,create:fnptr,destroy:fnptr,prepare:fnptr,run_iteration:fnptr,verify:fnptr,teardown:fnptr,describe:fnptr};\
SbPluginV1{struct_size:usize,abi_version:u32,abi_hash:u64,contract_version:u32,name:SbStr,version:SbStr,workload_count:usize,workloads:ptr};\
SbEntryV1{host:ptr}->ptr;";

/// Standard FNV-1a 64-bit hash.
pub const fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h
}

/// Hash of [`ABI_LAYOUT`]; plugins report it so the host can reject mismatched builds.
pub const ABI_HASH: u64 = fnv1a64(ABI_LAYOUT.as_bytes());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv_vectors() {
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pinned_layout() {
        use core::mem::{offset_of, size_of};
        assert_eq!(size_of::<SbStr>(), 16);
        assert_eq!(size_of::<SbErrorV1>(), 24);
        assert_eq!(size_of::<SbIterationV1>(), 32);
        assert_eq!(size_of::<SbVerifyV1>(), 32);
        assert_eq!(size_of::<SbHostV1>(), 32);
        assert_eq!(size_of::<SbWorkerCtxV1>(), 40);
        assert_eq!(offset_of!(SbWorkerCtxV1, worker_index), 8);
        assert_eq!(offset_of!(SbWorkerCtxV1, worker_count), 12);
        assert_eq!(offset_of!(SbWorkerCtxV1, seed), 16);
        assert_eq!(offset_of!(SbWorkerCtxV1, cancel_data), 24);
        assert_eq!(offset_of!(SbWorkerCtxV1, is_cancelled), 32);
        assert_eq!(size_of::<SbPluginV1>(), 80);
        assert_eq!(offset_of!(SbPluginV1, abi_version), 8);
        assert_eq!(offset_of!(SbPluginV1, abi_hash), 16);
        assert_eq!(offset_of!(SbPluginV1, contract_version), 24);
        assert_eq!(offset_of!(SbPluginV1, name), 32);
        assert_eq!(offset_of!(SbPluginV1, version), 48);
        assert_eq!(offset_of!(SbPluginV1, workload_count), 64);
        assert_eq!(offset_of!(SbPluginV1, workloads), 72);
        assert_eq!(size_of::<SbWorkloadV1>(), 88);
        assert_eq!(offset_of!(SbWorkloadV1, descriptor_json), 8);
        assert_eq!(offset_of!(SbWorkloadV1, factory_data), 24);
        assert_eq!(offset_of!(SbWorkloadV1, create), 32);
        assert_eq!(offset_of!(SbWorkloadV1, describe), 80);
    }

    const HEADER: &str = include_str!("../include/stressbench_plugin.h");

    /// Value text of `#define NAME value`.
    fn define(name: &str) -> String {
        HEADER
            .lines()
            .find_map(|l| {
                let mut it = l.trim().splitn(3, char::is_whitespace);
                (it.next() == Some("#define") && it.next() == Some(name)).then(|| it.next().unwrap_or("").trim().to_owned())
            })
            .unwrap_or_else(|| panic!("header misses #define {name}"))
    }

    fn define_u64(name: &str) -> u64 {
        let v = define(name);
        let v = v.trim_end_matches(['u', 'U', 'l', 'L']);
        match v.strip_prefix("0x") {
            Some(h) => u64::from_str_radix(h, 16),
            None => v.parse(),
        }
        .unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    #[test]
    fn header_constants_match() {
        let u = [
            ("SB_ABI_VERSION", u64::from(ABI_VERSION)),
            ("SB_CONTRACT_VERSION", u64::from(CONTRACT_VERSION)),
            ("SB_ABI_HASH", ABI_HASH),
            ("SB_OK", SB_OK as u64),
            ("SB_ERR", SB_ERR as u64),
            ("SB_NONE", SB_NONE as u64),
            ("SB_KIND_CONFIG", u64::from(SB_KIND_CONFIG)),
            ("SB_KIND_RESOURCE", u64::from(SB_KIND_RESOURCE)),
            ("SB_KIND_HARDWARE_FAULT", u64::from(SB_KIND_HARDWARE_FAULT)),
            ("SB_KIND_UNSUPPORTED", u64::from(SB_KIND_UNSUPPORTED)),
            ("SB_KIND_INTERNAL", u64::from(SB_KIND_INTERNAL)),
            ("SB_VERIFY_QUICK", u64::from(SB_VERIFY_QUICK)),
            ("SB_VERIFY_FULL", u64::from(SB_VERIFY_FULL)),
            ("SB_OUTCOME_PASS", u64::from(SB_OUTCOME_PASS)),
            ("SB_OUTCOME_FAIL", u64::from(SB_OUTCOME_FAIL)),
        ];
        for (n, v) in u {
            assert_eq!(define_u64(n), v, "{n}");
        }
        let sym = ENTRY_SYMBOL.strip_suffix(b"\0").unwrap();
        assert_eq!(define("SB_ENTRY_SYMBOL"), format!("\"{}\"", core::str::from_utf8(sym).unwrap()));
    }

    /// C type text -> expected check for an ABI_LAYOUT type token.
    fn type_ok(layout: &str, c: &str) -> bool {
        let c = c.trim();
        match layout {
            "usize" => c == "size_t",
            "u32" => c == "uint32_t",
            "u64" => c == "uint64_t",
            "i32" => c == "int32_t" || c == "SbStatus",
            "bool" => c == "bool",
            "ptr" => c.contains('*'),
            "SbStr" => c == "SbStr",
            other => panic!("unmapped layout type {other}"),
        }
    }

    /// Splits at top-level commas (parentheses nest).
    fn split_top(s: &str) -> Vec<&str> {
        let (mut out, mut depth, mut start) = (Vec::new(), 0i32, 0);
        for (i, ch) in s.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => depth -= 1,
                ',' if depth == 0 => {
                    out.push(&s[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        if start < s.len() {
            out.push(&s[start..]);
        }
        out
    }

    /// `(type, name)` of a C declaration or parameter such as `const void* x` / `uint32_t level`.
    fn split_decl(d: &str) -> (String, String) {
        let d = d.trim();
        let at = d.rfind(|c: char| c == '*' || c.is_whitespace()).expect("declaration has a name");
        let (ty, name) = d.split_at(at + 1);
        (ty.trim().to_owned(), name.trim().to_owned())
    }

    #[test]
    fn header_structs_match_layout() {
        for entry in ABI_LAYOUT.split(';').filter(|e| !e.is_empty()) {
            let (name, rest) = entry.split_once('{').unwrap();
            if name.ends_with("Fn") || name == "SbEntryV1" {
                continue;
            }
            let (body, _) = rest.split_once('}').unwrap();
            let start = HEADER.find(&format!("struct {name} {{")).unwrap_or_else(|| panic!("header misses struct {name}"));
            let hbody = &HEADER[start..];
            let hbody = &hbody[hbody.find('{').unwrap() + 1..];
            let hbody = &hbody[..hbody.find('}').unwrap()];
            let decls: Vec<&str> = hbody.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with("/*")).collect();
            let fields = split_top(body);
            assert_eq!(decls.len(), fields.len(), "{name}: field count");
            for (f, d) in fields.iter().zip(decls) {
                let (fname, fty) = f.split_once(':').unwrap();
                let d = d.strip_suffix(';').unwrap_or_else(|| panic!("{name}.{fname}: one declaration per line"));
                if fty.starts_with("fnptr") {
                    assert!(d.contains(&format!("(*{fname})(")), "{name}.{fname}: fn pointer `{d}`");
                } else {
                    let (cty, cname) = split_decl(d);
                    assert_eq!(cname, fname, "{name}: field order/name");
                    assert!(type_ok(fty, &cty), "{name}.{fname}: layout `{fty}` vs C `{cty}`");
                }
            }
        }
    }

    #[test]
    fn header_fn_types_match_layout() {
        for entry in ABI_LAYOUT.split(';').filter(|e| !e.is_empty()) {
            let (name, rest) = entry.split_once('{').unwrap();
            if !(name.ends_with("Fn") || name == "SbEntryV1") {
                continue;
            }
            let (body, ret) = rest.split_once('}').unwrap();
            let line = HEADER
                .lines()
                .find(|l| l.starts_with("typedef ") && l.contains(&format!("(*{name})(")))
                .unwrap_or_else(|| panic!("header misses typedef for {name}"));
            let line = line.strip_prefix("typedef ").unwrap();
            let (cret, after) = line.split_once(&format!("(*{name})(")).unwrap();
            let params = after.strip_suffix(");").unwrap_or_else(|| panic!("{name}: typedef must end with `);`"));
            let cret = cret.trim();
            match ret.strip_prefix("->") {
                None => assert_eq!(cret, "void", "{name} return"),
                Some(r) => assert!(type_ok(r, cret), "{name} return: layout `{r}` vs C `{cret}`"),
            }
            let want = split_top(body);
            let have = split_top(params);
            assert_eq!(want.len(), have.len(), "{name}: parameter count");
            for (w, h) in want.iter().zip(have) {
                let (wname, wty) = w.split_once(':').unwrap();
                let (cty, cname) = split_decl(h);
                assert_eq!(cname, wname, "{name}: parameter name/order");
                assert!(type_ok(wty, &cty), "{name}.{wname}: layout `{wty}` vs C `{cty}`");
            }
        }
    }

    #[test]
    fn layout_names_every_field() {
        let fields = [
            "ptr", "len", "struct_size", "abi_version", "host_version", "worker_index", "worker_count", "seed",
            "cancel_data", "is_cancelled", "kind", "message", "ops", "bytes", "extra_json", "outcome", "errors",
            "detail", "factory_data", "inst", "ctx", "params_json", "err", "out", "level", "out_json", "host",
            "descriptor_json", "create", "destroy", "prepare", "run_iteration", "verify", "teardown", "describe",
            "abi_hash", "contract_version", "name", "version", "workload_count", "workloads",
        ];
        for f in fields {
            assert!(ABI_LAYOUT.contains(&format!("{f}:")), "ABI_LAYOUT misses field {f}");
        }
        for s in [
            "SbStr", "SbHostV1", "SbWorkerCtxV1", "SbErrorV1", "SbIterationV1", "SbVerifyV1", "SbWorkloadV1",
            "SbPluginV1",
        ] {
            assert!(ABI_LAYOUT.contains(&format!("{s}{{")), "ABI_LAYOUT misses struct {s}");
        }
    }
}
