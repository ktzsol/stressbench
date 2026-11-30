//! All `unsafe` of the sample plugin: the C ABI exports. Every export is panic-guarded.

use crate::{Sample, descriptor_json};
use plugin_abi::{
    ABI_HASH, ABI_VERSION, CONTRACT_VERSION, SB_ERR, SB_KIND_INTERNAL, SB_OK, SB_OUTCOME_FAIL, SbErrorV1, SbHostV1,
    SbIterationV1, SbPluginV1, SbStatus, SbStr, SbVerifyV1, SbWorkerCtxV1, SbWorkloadV1,
};
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;

const PANIC_MSG: &str = "sample plugin panicked";

struct Instance {
    sample: Sample,
    last_err: String,
    last_extra: String,
    last_detail: String,
    last_describe: String,
}

#[derive(Clone, Copy)]
struct TablePtr(*const SbPluginV1);

// SAFETY: the pointer refers to a leaked, immutable, process-lifetime table.
unsafe impl Send for TablePtr {}
// SAFETY: see above; the table is never mutated after construction.
unsafe impl Sync for TablePtr {}

static TABLE: OnceLock<TablePtr> = OnceLock::new();

fn build_table() -> TablePtr {
    let descriptor: &'static str = Box::leak(descriptor_json().into_boxed_str());
    let workloads: &'static [SbWorkloadV1] = Box::leak(Box::new([SbWorkloadV1 {
        struct_size: size_of::<SbWorkloadV1>(),
        descriptor_json: SbStr::from_str(descriptor),
        factory_data: std::ptr::null(),
        create: Some(create),
        destroy: Some(destroy),
        prepare: Some(prepare),
        run_iteration: Some(run_iteration),
        verify: Some(verify),
        teardown: Some(teardown),
        describe: Some(describe),
    }]));
    let table: &'static SbPluginV1 = Box::leak(Box::new(SbPluginV1 {
        struct_size: size_of::<SbPluginV1>(),
        abi_version: ABI_VERSION,
        abi_hash: ABI_HASH,
        contract_version: CONTRACT_VERSION,
        name: SbStr::from_str("stressbench-sample-plugin"),
        version: SbStr::from_str(env!("CARGO_PKG_VERSION")),
        workload_count: workloads.len(),
        workloads: workloads.as_ptr(),
    }));
    TablePtr(table)
}

/// Plugin entry point. Safe to call repeatedly from any thread; always returns the same table.
// SAFETY: the symbol name is the documented, unique entry export; the function is a plain `extern "C"` fn.
#[unsafe(no_mangle)]
pub extern "C" fn stressbench_plugin_entry_v1(host: *const SbHostV1) -> *const SbPluginV1 {
    catch_unwind(|| {
        // The host table is not needed by this plugin.
        let _ = host;
        TABLE.get_or_init(build_table).0
    })
    .unwrap_or(std::ptr::null())
}

/// # Safety
/// `p` must be a live `Instance` created by `create` and used by one thread at a time.
unsafe fn inst<'a>(p: *mut c_void) -> &'a mut Instance {
    // SAFETY: guaranteed by the caller (ABI contract (c)).
    unsafe { &mut *(p as *mut Instance) }
}

/// # Safety
/// `ctx` is null or valid for this call; its callback (if any) is valid for this call (contract (f)).
unsafe fn ctx_cancelled(ctx: *const SbWorkerCtxV1) -> bool {
    if ctx.is_null() {
        return false;
    }
    // SAFETY: non-null and valid per the caller.
    let c = unsafe { &*ctx };
    match c.is_cancelled {
        // SAFETY: the host-supplied callback with the host-supplied data pointer.
        Some(f) => unsafe { f(c.cancel_data) },
        None => false,
    }
}

/// # Safety
/// `s` must satisfy the ABI string rules (contract (j)).
unsafe fn read_str<'a>(s: SbStr) -> Option<&'a str> {
    if s.len == 0 {
        return Some("");
    }
    if s.ptr.is_null() {
        return None;
    }
    // SAFETY: non-null with `len` readable bytes per the caller.
    let b = unsafe { std::slice::from_raw_parts(s.ptr, s.len) };
    std::str::from_utf8(b).ok()
}

/// # Safety
/// `err` is null or a valid out pointer.
unsafe fn write_err(err: *mut SbErrorV1, kind: u32, message: SbStr) {
    if !err.is_null() {
        // SAFETY: non-null valid out pointer per the caller.
        unsafe { *err = SbErrorV1 { kind, message } };
    }
}

/// Run `f`, converting a panic into SB_ERR with an INTERNAL error.
///
/// # Safety
/// `err` is null or a valid out pointer.
unsafe fn guarded(err: *mut SbErrorV1, f: impl FnOnce() -> SbStatus) -> SbStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(s) => s,
        Err(_) => {
            // SAFETY: per the caller; the message is a `'static` literal.
            unsafe { write_err(err, SB_KIND_INTERNAL, SbStr::from_str(PANIC_MSG)) };
            SB_ERR
        }
    }
}

unsafe extern "C" fn create(_factory_data: *const c_void) -> *mut c_void {
    catch_unwind(|| {
        let i = Box::new(Instance {
            sample: Sample::new(),
            last_err: String::new(),
            last_extra: String::new(),
            last_detail: String::new(),
            last_describe: String::new(),
        });
        Box::into_raw(i) as *mut c_void
    })
    .unwrap_or(std::ptr::null_mut())
}

unsafe extern "C" fn destroy(p: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !p.is_null() {
            // SAFETY: `p` came from `create` (Box::into_raw) and is destroyed exactly once.
            drop(unsafe { Box::from_raw(p as *mut Instance) });
        }
    }));
}

unsafe extern "C" fn prepare(p: *mut c_void, ctx: *const SbWorkerCtxV1, params: SbStr, err: *mut SbErrorV1) -> SbStatus {
    // SAFETY: `err` is a valid out pointer per the ABI; the closure's derefs follow the ABI contract.
    unsafe {
        guarded(err, || {
            let i = inst(p);
            let Some(params) = read_str(params) else {
                i.last_err = "params are not valid UTF-8".into();
                write_err(err, plugin_abi::SB_KIND_CONFIG, SbStr::from_str(&i.last_err));
                return SB_ERR;
            };
            let seed = if ctx.is_null() { 0 } else { (*ctx).seed };
            let cancelled = ctx_cancelled(ctx);
            match i.sample.prepare(params, seed, cancelled) {
                Ok(()) => SB_OK,
                Err((kind, msg)) => {
                    i.last_err = msg;
                    write_err(err, kind, SbStr::from_str(&i.last_err));
                    SB_ERR
                }
            }
        })
    }
}

unsafe extern "C" fn run_iteration(p: *mut c_void, _ctx: *const SbWorkerCtxV1, out: *mut SbIterationV1, err: *mut SbErrorV1) -> SbStatus {
    // SAFETY: `err` and `out` are valid out pointers per the ABI; `p` is a live instance.
    unsafe {
        guarded(err, || {
            let i = inst(p);
            let it = i.sample.run_iteration();
            i.last_extra = it.extra_json;
            if !out.is_null() {
                *out = SbIterationV1 { ops: it.ops, bytes: it.bytes, extra_json: SbStr::from_str(&i.last_extra) };
            }
            SB_OK
        })
    }
}

unsafe extern "C" fn verify(p: *mut c_void, _ctx: *const SbWorkerCtxV1, _level: u32, out: *mut SbVerifyV1) {
    if out.is_null() {
        return;
    }
    let r = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `p` is a live instance used by one thread at a time (contract (c)).
        let i = unsafe { inst(p) };
        let (outcome, errors, detail) = i.sample.verify();
        i.last_detail = detail;
        SbVerifyV1 { outcome, errors, detail: SbStr::from_str(&i.last_detail) }
    }));
    let v = r.unwrap_or(SbVerifyV1 { outcome: SB_OUTCOME_FAIL, errors: 1, detail: SbStr::from_str(PANIC_MSG) });
    // SAFETY: `out` is non-null and a valid out pointer per the ABI.
    unsafe { *out = v };
}

unsafe extern "C" fn teardown(p: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `p` is a live instance used by one thread at a time.
        unsafe { inst(p) }.sample.teardown();
    }));
}

unsafe extern "C" fn describe(p: *mut c_void, out_json: *mut SbStr) -> SbStatus {
    if out_json.is_null() {
        return SB_ERR;
    }
    let r = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `p` is a live instance used by one thread at a time.
        let i = unsafe { inst(p) };
        i.last_describe = i.sample.describe_json();
        SbStr::from_str(&i.last_describe)
    }));
    match r {
        Ok(s) => {
            // SAFETY: `out_json` is non-null and a valid out pointer per the ABI.
            unsafe { *out_json = s };
            SB_OK
        }
        Err(_) => SB_ERR,
    }
}
