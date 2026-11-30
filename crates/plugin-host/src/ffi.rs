//! All `unsafe` of the plugin host: DLL loading and calls through the plugin ABI.

use crate::PluginError;
use plugin_abi::{
    ABI_VERSION, ENTRY_SYMBOL, SB_ERR, SB_KIND_INTERNAL, SB_OK, SB_OUTCOME_FAIL, SbEntryV1, SbErrorV1, SbHostV1, SbIterationV1,
    SbPluginV1, SbStatus, SbStr, SbVerifyV1, SbWorkerCtxV1, SbWorkloadV1,
};
use std::ffi::c_void;
use std::path::Path;
use std::ptr::NonNull;
use workload_api::{CancelToken, WorkerCtx};

const INVALID_STRING: &str = "plugin returned an invalid string";

#[repr(transparent)]
struct SyncHost(SbHostV1);

// SAFETY: the table is immutable and its only pointer refers to a `'static` string literal.
unsafe impl Sync for SyncHost {}

static HOST: SyncHost = SyncHost(SbHostV1 {
    struct_size: size_of::<SbHostV1>(),
    abi_version: ABI_VERSION,
    host_version: SbStr::from_str(env!("CARGO_PKG_VERSION")),
});

/// A loaded plugin's validated, copied-out description.
pub(crate) struct RawPlugin {
    pub name: String,
    pub version: String,
    pub workloads: Vec<RawWorkload>,
}

/// One workload entry of a plugin table (the table lives for the whole process).
pub(crate) struct RawWorkload {
    pub descriptor_json: String,
    vt: &'static SbWorkloadV1,
}

// SAFETY: ABI contract (c): `create` and descriptor reads may happen concurrently from many threads, and the
// table is immutable and valid for the process lifetime (contract (b)).
unsafe impl Send for RawWorkload {}
// SAFETY: see above; the only operation through a shared reference is `create`, which the contract allows
// concurrently.
unsafe impl Sync for RawWorkload {}

impl RawWorkload {
    /// Create an instance; None when the plugin reports failure.
    pub fn create(&self) -> Option<RawInstance> {
        let f = self.vt.create?;
        // SAFETY: `f` was validated non-null from a table that stays valid for the process lifetime;
        // `factory_data` is what the plugin supplied for this very function.
        let p = unsafe { f(self.vt.factory_data) };
        NonNull::new(p).map(|ptr| RawInstance { vt: self.vt, ptr })
    }
}

/// One plugin workload instance, used by one thread at a time.
pub(crate) struct RawInstance {
    vt: &'static SbWorkloadV1,
    ptr: NonNull<c_void>,
}

// SAFETY: ABI contract (c): an instance is used by one thread at a time and may move between threads.
unsafe impl Send for RawInstance {}

/// Copied-out result of one iteration.
pub(crate) struct RawIteration {
    pub ops: u64,
    pub bytes: u64,
    pub extra_json: String,
}

/// Called by the plugin to poll cancellation. Cannot panic.
unsafe extern "C" fn host_is_cancelled(data: *const c_void) -> bool {
    if data.is_null() {
        return true;
    }
    // SAFETY: `data` was built from `&WorkerCtx.cancel` in `make_ctx` and the plugin only calls this during
    // the call that received the ctx (contract (f)), while that borrow is alive.
    unsafe { (*(data as *const CancelToken)).is_cancelled() }
}

fn make_ctx(ctx: &WorkerCtx) -> SbWorkerCtxV1 {
    SbWorkerCtxV1 {
        struct_size: size_of::<SbWorkerCtxV1>(),
        worker_index: ctx.worker_index,
        worker_count: ctx.worker_count,
        seed: ctx.seed,
        cancel_data: &ctx.cancel as *const CancelToken as *const c_void,
        is_cancelled: Some(host_is_cancelled),
    }
}

fn new_err() -> SbErrorV1 {
    SbErrorV1 { kind: SB_KIND_INTERNAL, message: SbStr::EMPTY }
}

/// Copy a plugin string; rejects null-with-length and non-UTF-8 input.
fn read_str(s: SbStr, what: impl Into<String>) -> Result<String, PluginError> {
    if s.len == 0 {
        return Ok(String::new());
    }
    if s.ptr.is_null() {
        return Err(PluginError::BadString { what: what.into() });
    }
    // SAFETY: the plugin promises `ptr` points at `len` readable bytes (contracts (e), (j)); we copy
    // immediately, before any further call on the instance.
    let bytes = unsafe { std::slice::from_raw_parts(s.ptr, s.len) };
    std::str::from_utf8(bytes).map(str::to_owned).map_err(|_| PluginError::BadString { what: what.into() })
}

fn status(st: SbStatus, err: &SbErrorV1) -> Result<(), (u32, String)> {
    match st {
        SB_OK => Ok(()),
        SB_ERR => match read_str(err.message, "error message") {
            Ok(m) => Err((err.kind, m)),
            Err(_) => Err((SB_KIND_INTERNAL, INVALID_STRING.to_owned())),
        },
        s => Err((SB_KIND_INTERNAL, format!("plugin returned unknown status {s}"))),
    }
}

fn missing(name: &str) -> (u32, String) {
    (SB_KIND_INTERNAL, format!("plugin function `{name}` is missing"))
}

impl RawInstance {
    pub fn prepare(&mut self, ctx: &WorkerCtx, params_json: &str) -> Result<(), (u32, String)> {
        let f = self.vt.prepare.ok_or_else(|| missing("prepare"))?;
        let c = make_ctx(ctx);
        let mut err = new_err();
        // SAFETY: `f` is a validated plugin function; `ptr` is a live instance owned by `self`; `c`, `err`
        // and the params string outlive the call.
        let st = unsafe { f(self.ptr.as_ptr(), &c, SbStr::from_str(params_json), &mut err) };
        status(st, &err)
    }

    pub fn run_iteration(&mut self, ctx: &WorkerCtx) -> Result<RawIteration, (u32, String)> {
        let f = self.vt.run_iteration.ok_or_else(|| missing("run_iteration"))?;
        let c = make_ctx(ctx);
        let mut err = new_err();
        let mut out = SbIterationV1 { ops: 0, bytes: 0, extra_json: SbStr::EMPTY };
        // SAFETY: as in `prepare`; `out` is a valid out pointer for the call.
        let st = unsafe { f(self.ptr.as_ptr(), &c, &mut out, &mut err) };
        status(st, &err)?;
        let extra_json = read_str(out.extra_json, "iteration metrics").map_err(|_| (SB_KIND_INTERNAL, INVALID_STRING.to_owned()))?;
        Ok(RawIteration { ops: out.ops, bytes: out.bytes, extra_json })
    }

    pub fn verify(&mut self, ctx: &WorkerCtx, level: u32) -> (u32, u64, String) {
        let Some(f) = self.vt.verify else {
            return (SB_OUTCOME_FAIL, 1, missing("verify").1);
        };
        let c = make_ctx(ctx);
        let mut out = SbVerifyV1 { outcome: SB_OUTCOME_FAIL, errors: 0, detail: SbStr::EMPTY };
        // SAFETY: as in `prepare`; `out` is a valid out pointer for the call.
        unsafe { f(self.ptr.as_ptr(), &c, level, &mut out) };
        let detail = read_str(out.detail, "verify detail").unwrap_or_else(|_| INVALID_STRING.to_owned());
        (out.outcome, out.errors, detail)
    }

    pub fn teardown(&mut self) {
        if let Some(f) = self.vt.teardown {
            // SAFETY: `f` is a validated plugin function and `ptr` is a live instance owned by `self`.
            unsafe { f(self.ptr.as_ptr()) };
        }
    }

    /// `&self` because `Workload::describe` is `&self`; sound since `RawInstance` is `Send` but not `Sync`,
    /// so no other thread can use the instance concurrently.
    pub fn describe(&self) -> Option<String> {
        let f = self.vt.describe?;
        let mut out = SbStr::EMPTY;
        // SAFETY: `f` is a plugin function; the instance is only reachable from the current thread (not
        // `Sync`); `out` is a valid out pointer.
        let st = unsafe { f(self.ptr.as_ptr(), &mut out) };
        if st != SB_OK {
            return None;
        }
        read_str(out, "describe").ok()
    }
}

impl Drop for RawInstance {
    fn drop(&mut self) {
        // SAFETY: `destroy` was validated non-null; `ptr` came from this table's `create` and is destroyed
        // exactly once, here.
        unsafe { (self.vt.destroy.expect("validated at load"))(self.ptr.as_ptr()) };
    }
}

/// Load a plugin DLL, call its entry function and copy out the validated table. Never unloads the DLL.
pub(crate) fn load_raw(path: &Path) -> Result<RawPlugin, PluginError> {
    use libloading::os::windows::{LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, Library as WinLib};
    let load_err = |e: libloading::Error| PluginError::Load { path: path.to_path_buf(), message: e.to_string() };
    // SAFETY: loading a DLL runs its DllMain; the path is absolute and the search flags restrict dependency
    // lookup to the DLL's own directory and System32 (no PATH search).
    let lib = unsafe { WinLib::load_with_flags(path, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) }
        .map_err(load_err)?;
    let lib: libloading::Library = lib.into();
    // SAFETY: the symbol is looked up by its documented name and typed per the ABI; the type is checked
    // later only by the ABI version/hash in the returned table.
    let entry: SbEntryV1 = match unsafe { lib.get::<SbEntryV1>(ENTRY_SYMBOL) } {
        Ok(sym) => *sym,
        Err(_) => return Err(PluginError::MissingEntry { path: path.to_path_buf() }),
    };
    // Plugins are never unloaded: tables, strings and abandoned instances must stay valid (contract (b), (i)).
    let _leaked: &'static libloading::Library = Box::leak(Box::new(lib));

    // SAFETY: `entry` is the plugin's exported entry function; `HOST` is a valid immutable table.
    let table = unsafe { entry(&HOST.0) };
    if table.is_null() {
        return Err(PluginError::NullTable);
    }
    // SAFETY: non-null table pointer from the plugin, valid for the process lifetime (contract (b)).
    let t: &'static SbPluginV1 = unsafe { &*table };
    crate::check_header(t)?;
    if t.workloads.is_null() {
        return Err(PluginError::WorkloadCount(0));
    }
    // SAFETY: `workloads` is non-null and the plugin promises `workload_count` valid entries for the process
    // lifetime; the count was bounded by `check_header`.
    let slice: &'static [SbWorkloadV1] = unsafe { std::slice::from_raw_parts(t.workloads, t.workload_count) };
    let name = read_str(t.name, "plugin name")?;
    let version = read_str(t.version, "plugin version")?;
    let mut workloads = Vec::with_capacity(slice.len());
    for (index, vt) in slice.iter().enumerate() {
        if vt.struct_size != size_of::<SbWorkloadV1>() {
            return Err(PluginError::StructSize { what: "workload", found: vt.struct_size, expected: size_of::<SbWorkloadV1>() });
        }
        let required = [
            ("create", vt.create.is_some()),
            ("destroy", vt.destroy.is_some()),
            ("prepare", vt.prepare.is_some()),
            ("run_iteration", vt.run_iteration.is_some()),
            ("verify", vt.verify.is_some()),
        ];
        if let Some((fname, _)) = required.iter().find(|(_, ok)| !ok) {
            return Err(PluginError::MissingFunction { index, name: fname });
        }
        let descriptor_json = read_str(vt.descriptor_json, format!("workload #{index} descriptor"))?;
        workloads.push(RawWorkload { descriptor_json, vt });
    }
    Ok(RawPlugin { name, version, workloads })
}
