//! System workloads (`sys.*`): composites that load several components at once by delegating each engine worker to
//! an existing built-in sub-workload.
#![forbid(unsafe_code)]

use serde_json::{Map, Value, json};
use std::sync::Arc;
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Requirements, VerifyLevel, VerifyOutcome, WlError,
    Workload, WorkloadClass, WorkloadFactory, WorkerCtx,
};

#[cfg(test)]
mod tests;

const ID: &str = "sys.power";
const MAX_MEM_THREADS: u64 = 256;

/// All built-in system workloads (today only `sys.power`).
pub fn factories() -> Vec<Arc<dyn WorkloadFactory>> {
    vec![Arc::new(CombinedFactory::builtin())]
}

type Candidates = Vec<Arc<dyn WorkloadFactory>>;

/// Factory for `sys.power`: CPU + memory + GPU load in one run.
pub struct CombinedFactory {
    cpu: Candidates,
    mem: Candidates,
    gpu: Candidates,
    descriptor: Descriptor,
}

impl CombinedFactory {
    /// Sub-workload candidates are the built-in CPU, memory and GPU workloads.
    pub fn builtin() -> Self {
        Self::new(workloads_cpu::factories(), workloads_mem::factories(), workloads_gpu::factories())
    }

    /// Explicit candidate lists (for tests). Panics when the CPU or memory list is empty.
    pub fn new(cpu: Candidates, mem: Candidates, gpu: Candidates) -> Self {
        assert!(!cpu.is_empty(), "sys.power needs at least one CPU sub-workload");
        assert!(!mem.is_empty(), "sys.power needs at least one memory sub-workload");
        let descriptor = build_descriptor(&cpu, &mem, &gpu);
        Self { cpu, mem, gpu, descriptor }
    }
}

impl WorkloadFactory for CombinedFactory {
    fn descriptor(&self) -> Descriptor {
        self.descriptor.clone()
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Combined {
            cpu: self.cpu.clone(),
            mem: self.mem.clone(),
            gpu: self.gpu.clone(),
            worker_index: 0,
            roles: Vec::new(),
            sub: None,
        })
    }
}

/// The built-in CPU workload `sys.power` runs unless `cpu_workload` says otherwise.
const CPU_DEFAULT: &str = "cpu.heat";
/// The built-in memory workload `sys.power` runs unless `mem_workload` says otherwise.
const MEM_DEFAULT: &str = "mem.stability";
/// The built-in GPU workload `sys.power` runs unless `gpu_workload` says otherwise.
const GPU_DEFAULT: &str = "gpu.heat";

/// The preferred id when the list has it, else the first id of the list, else `fallback`.
fn default_id(descs: &[Descriptor], preferred: &str, fallback: &str) -> String {
    if descs.iter().any(|d| d.id == preferred) {
        preferred.to_string()
    } else {
        descs.first().map_or_else(|| fallback.to_string(), |d| d.id.clone())
    }
}

/// A candidate's params schema embedded under `<role>_params`: without `$schema`, and for GPU roles without `device`
/// (the device is set only through `gpu_device`).
fn embedded_schema(d: &Descriptor, strip_device: bool) -> Value {
    let mut s = d.params_schema.clone();
    if let Some(o) = s.as_object_mut() {
        o.remove("$schema");
        if strip_device && let Some(p) = o.get_mut("properties").and_then(Value::as_object_mut) {
            p.remove("device");
        }
    }
    s
}

fn build_descriptor(cpu: &Candidates, mem: &Candidates, gpu: &Candidates) -> Descriptor {
    let cd: Vec<Descriptor> = cpu.iter().map(|f| f.descriptor()).collect();
    let md: Vec<Descriptor> = mem.iter().map(|f| f.descriptor()).collect();
    let gd: Vec<Descriptor> = gpu.iter().map(|f| f.descriptor()).collect();
    let cpu_default = default_id(&cd, CPU_DEFAULT, "");
    let mem_default = default_id(&md, MEM_DEFAULT, "");
    let gpu_default = default_id(&gd, GPU_DEFAULT, "none");

    let mut gpu_ids: Vec<String> = gd.iter().map(|d| d.id.clone()).collect();
    gpu_ids.push("none".to_string());
    let ids = |v: &[Descriptor]| v.iter().map(|d| d.id.clone()).collect::<Vec<_>>();

    let mut all_of: Vec<Value> = Vec::new();
    for (role, descs, strip_device) in [("cpu", &cd, false), ("mem", &md, false), ("gpu", &gd, true)] {
        for d in descs {
            all_of.push(json!({
                "if": {
                    "required": [format!("{role}_workload")],
                    "properties": { format!("{role}_workload"): { "const": d.id } }
                },
                "then": { "properties": { format!("{role}_params"): embedded_schema(d, strip_device) } }
            }));
        }
    }

    let params_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": false,
        "x-order": [
            "cpu_workload", "mem_workload", "gpu_workload", "mem_threads", "gpu_device", "cpu_params", "mem_params",
            "gpu_params"
        ],
        "properties": {
            "cpu_workload": {
                "type": "string", "enum": ids(&cd), "default": cpu_default,
                "description": "CPU workload"
            },
            "cpu_params": {
                "type": "object", "default": {},
                "description": "CPU workload parameters; omitted keys use defaults"
            },
            "mem_workload": {
                "type": "string", "enum": ids(&md), "default": mem_default,
                "description": "Memory workload"
            },
            "mem_threads": {
                "type": "integer", "minimum": 0, "maximum": MAX_MEM_THREADS, "default": 2,
                "description": "Memory workload threads (0 = no memory load)"
            },
            "mem_params": {
                "type": "object", "default": {},
                "description": "Memory workload parameters; omitted keys use defaults"
            },
            "gpu_workload": {
                "type": "string", "enum": gpu_ids, "default": gpu_default,
                "description": "GPU workload (none = no GPU load)"
            },
            "gpu_device": {
                "type": "integer", "minimum": -1, "maximum": 15, "default": -1,
                "description": "GPU to use, in Windows high-performance order (-1 = auto)"
            },
            "gpu_params": {
                "type": "object", "default": {},
                "description": "GPU workload parameters, without device"
            }
        },
        "allOf": all_of
    });
    let default_params = json!({
        "cpu_workload": cpu_default, "cpu_params": {},
        "mem_workload": mem_default, "mem_threads": 2, "mem_params": {},
        "gpu_workload": gpu_default, "gpu_device": -1, "gpu_params": {}
    });

    // Requirements: union over the default sub-workloads.
    let mut req = Requirements::default();
    let mut features: Vec<String> = Vec::new();
    let defaults = [(&cd, &cpu_default), (&md, &mem_default), (&gd, &gpu_default)];
    for (descs, id) in defaults {
        if let Some(d) = descs.iter().find(|d| &d.id == id) {
            req.needs_admin |= d.requirements.needs_admin;
            req.needs_pawnio |= d.requirements.needs_pawnio;
            features.extend(d.requirements.cpu_features.iter().cloned());
        }
    }
    features.sort();
    features.dedup();
    req.cpu_features = features;

    Descriptor {
        id: ID.into(),
        version: "1.0.0".into(),
        class: WorkloadClass::Cpu,
        name: "System Power".into(),
        description: "Finds out whether the power supply and the board's VRMs hold with the CPU, RAM and GPU loaded \
                      at once. A crash, reboot or errors: run CPU Heat, Memory Stability and GPU Heat one at a time \
                      to isolate the part; if each passes alone, suspect the PSU. Splits the workers into concurrent \
                      roles: CPU (default CPU Heat), memory (default Memory Stability) and GPU (default GPU Heat); \
                      each role's workload and parameters can be changed. Not a benchmark (no score)."
            .into(),
        stresses: vec!["CPU cores".to_string(), "RAM".to_string(), "GPU".to_string(), "power supply (PSU)".to_string(), "maximum heat".to_string()],
        params_schema,
        default_params,
        ops_unit: "mixed".into(),
        requirements: req,
        contract_version: CONTRACT_VERSION,
    }
}

/// Role of a worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Gpu,
    Mem,
    Cpu,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Role::Gpu => "gpu",
            Role::Mem => "mem",
            Role::Cpu => "cpu",
        }
    }
}

/// Position of one worker within its role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slot {
    role: Role,
    local: u32,
    count: u32,
}

/// Number of workers per role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    gpu: u32,
    mem: u32,
    cpu: u32,
}

impl Layout {
    /// Role of global worker `i` (callers ensure `i < worker_count`).
    fn slot(&self, i: u32) -> Slot {
        if i < self.gpu {
            Slot { role: Role::Gpu, local: i, count: self.gpu }
        } else if i - self.gpu < self.mem {
            Slot { role: Role::Mem, local: i - self.gpu, count: self.mem }
        } else {
            Slot { role: Role::Cpu, local: i - self.gpu - self.mem, count: self.cpu }
        }
    }

    /// Enabled roles in worker order with their first global worker and worker count.
    fn roles(&self) -> Vec<(Role, u32, u32)> {
        let mut v = Vec::new();
        if self.gpu > 0 {
            v.push((Role::Gpu, 0, self.gpu));
        }
        if self.mem > 0 {
            v.push((Role::Mem, self.gpu, self.mem));
        }
        v.push((Role::Cpu, self.gpu + self.mem, self.cpu));
        v
    }
}

fn config_err(msg: impl Into<String>) -> WlError {
    WlError::new(ErrorKind::Config, msg)
}

/// Splits `worker_count` workers into GPU (0 or 1), `mem_threads` memory and the remaining CPU workers.
fn layout(worker_count: u32, mem_threads: u32, gpu: bool) -> Result<Layout, WlError> {
    let gpu_n = u32::from(gpu);
    let need = u64::from(gpu_n) + u64::from(mem_threads) + 1;
    if u64::from(worker_count) < need {
        return Err(config_err(format!(
            "sys.power needs at least {need} workers ({gpu_n} GPU + {mem_threads} memory + 1 CPU); the run has \
             {worker_count} — raise --threads or lower mem_threads"
        )));
    }
    // worker_count >= need, so neither subtraction can underflow.
    Ok(Layout { gpu: gpu_n, mem: mem_threads, cpu: worker_count - gpu_n - mem_threads })
}

/// Shallow overlay of `over` on `defaults`, like the engine does for the run params.
fn merge(defaults: &Value, over: &Value) -> Value {
    let mut out = defaults.as_object().cloned().unwrap_or_default();
    if let Some(o) = over.as_object() {
        for (k, v) in o {
            out.insert(k.clone(), v.clone());
        }
    }
    Value::Object(out)
}

/// The 8 top-level params.
struct Cfg {
    cpu_workload: String,
    cpu_params: Value,
    mem_workload: String,
    mem_threads: u32,
    mem_params: Value,
    gpu_workload: String,
    gpu_device: i64,
    gpu_params: Value,
}

fn key<'a>(p: &'a Value, k: &str) -> Result<&'a Value, WlError> {
    p.get(k).ok_or_else(|| config_err(format!("missing parameter {k}")))
}

fn key_str(p: &Value, k: &str) -> Result<String, WlError> {
    key(p, k)?.as_str().map(str::to_string).ok_or_else(|| config_err(format!("parameter {k} must be a string")))
}

fn key_object(p: &Value, k: &str) -> Result<Value, WlError> {
    let v = key(p, k)?;
    if v.is_object() { Ok(v.clone()) } else { Err(config_err(format!("parameter {k} must be an object"))) }
}

fn key_int(p: &Value, k: &str, min: i64, max: i64) -> Result<i64, WlError> {
    let v = key(p, k)?.as_i64().ok_or_else(|| config_err(format!("parameter {k} must be an integer")))?;
    if (min..=max).contains(&v) { Ok(v) } else { Err(config_err(format!("parameter {k} must be in {min}..={max}"))) }
}

impl Cfg {
    fn parse(p: &Value) -> Result<Self, WlError> {
        Ok(Self {
            cpu_workload: key_str(p, "cpu_workload")?,
            cpu_params: key_object(p, "cpu_params")?,
            mem_workload: key_str(p, "mem_workload")?,
            mem_threads: u32::try_from(key_int(p, "mem_threads", 0, MAX_MEM_THREADS as i64)?)
                .map_err(|_| config_err("parameter mem_threads out of range"))?,
            mem_params: key_object(p, "mem_params")?,
            gpu_workload: key_str(p, "gpu_workload")?,
            gpu_device: key_int(p, "gpu_device", -1, 15)?,
            gpu_params: key_object(p, "gpu_params")?,
        })
    }
}

/// One role's sub-workload with its resolved params.
struct Resolved {
    role: Role,
    id: String,
    version: String,
    ops_unit: String,
    params: Value,
    factory: Arc<dyn WorkloadFactory>,
}

fn resolve(
    role: Role,
    id: &str,
    candidates: &[Arc<dyn WorkloadFactory>],
    user: &Value,
    device: i64,
) -> Result<Resolved, WlError> {
    let (factory, d) = candidates
        .iter()
        .map(|f| (f, f.descriptor()))
        .find(|(_, d)| d.id == id)
        .ok_or_else(|| config_err(format!("unknown {}_workload '{id}'", role.name())))?;
    let mut params = merge(&d.default_params, user);
    if role == Role::Gpu {
        if d.params_schema.pointer("/properties/device").is_some() {
            if let Some(m) = params.as_object_mut() {
                m.insert("device".into(), json!(device));
            }
        } else if device != -1 {
            return Err(config_err(format!("{id} has no device parameter")));
        }
    }
    // Resolved per variant: a gpu.compute role with math=int32 counts IOP, not FLOP.
    let ops_unit = d.ops_unit_for(&params);
    Ok(Resolved { role, id: d.id, version: d.version, ops_unit, params, factory: Arc::clone(factory) })
}

/// `[<role> <id>] ` prefix of messages coming from a sub-workload.
fn tag(role: Role, id: &str) -> String {
    format!("[{} {id}] ", role.name())
}

fn prefixed(tag: &str, e: WlError) -> WlError {
    WlError::new(e.kind, format!("{tag}{}", e.message))
}

/// What `describe()` reports about one role.
struct RoleInfo {
    role: Role,
    id: String,
    version: String,
    first_worker: u32,
    workers: u32,
    ops_unit: String,
    params: Value,
}

/// The sub-workload of this worker.
struct Sub {
    w: Box<dyn Workload>,
    ctx: WorkerCtx,
    tag: String,
}

/// One instance per engine worker.
struct Combined {
    cpu: Candidates,
    mem: Candidates,
    gpu: Candidates,
    worker_index: u32,
    roles: Vec<RoleInfo>,
    sub: Option<Sub>,
}

impl Workload for Combined {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        self.teardown();
        self.roles.clear();
        self.worker_index = ctx.worker_index;
        let cfg = Cfg::parse(params)?;
        let gpu_on = cfg.gpu_workload != "none";
        let lay = layout(ctx.worker_count, cfg.mem_threads, gpu_on)?;
        if ctx.worker_index >= ctx.worker_count {
            return Err(config_err(format!(
                "worker index {} is outside the {} workers of the run",
                ctx.worker_index, ctx.worker_count
            )));
        }

        let mut resolved: Vec<Resolved> = Vec::new();
        for (role, _, _) in lay.roles() {
            resolved.push(match role {
                Role::Gpu => resolve(role, &cfg.gpu_workload, &self.gpu, &cfg.gpu_params, cfg.gpu_device)?,
                Role::Mem => resolve(role, &cfg.mem_workload, &self.mem, &cfg.mem_params, -1)?,
                Role::Cpu => resolve(role, &cfg.cpu_workload, &self.cpu, &cfg.cpu_params, -1)?,
            });
        }
        let mine = lay.slot(ctx.worker_index);
        let r = resolved.iter().find(|r| r.role == mine.role).ok_or_else(|| {
            WlError::new(ErrorKind::Internal, format!("sys.power: no {} role resolved", mine.role.name()))
        })?;

        let sub_ctx = WorkerCtx {
            worker_index: mine.local,
            worker_count: mine.count,
            seed: ctx.seed,
            cancel: ctx.cancel.clone(),
        };
        let tag = tag(r.role, &r.id);
        let mut w = r.factory.create();
        if let Err(e) = w.prepare(&sub_ctx, &r.params) {
            w.teardown();
            return Err(prefixed(&tag, e));
        }
        self.sub = Some(Sub { w, ctx: sub_ctx, tag });
        self.roles = lay
            .roles()
            .into_iter()
            .zip(resolved)
            .map(|((role, first_worker, workers), r)| RoleInfo {
                role,
                id: r.id,
                version: r.version,
                first_worker,
                workers,
                ops_unit: r.ops_unit,
                params: r.params,
            })
            .collect();
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let Some(s) = self.sub.as_mut() else {
            return Err(WlError::new(ErrorKind::Internal, "sys.power: run_iteration before a successful prepare"));
        };
        s.w.run_iteration(&s.ctx).map_err(|e| prefixed(&s.tag, e))
    }

    fn verify(&mut self, _ctx: &WorkerCtx, level: VerifyLevel) -> VerifyOutcome {
        let Some(s) = self.sub.as_mut() else {
            return VerifyOutcome::Pass;
        };
        match s.w.verify(&s.ctx, level) {
            VerifyOutcome::Fail { errors, detail } => VerifyOutcome::Fail { errors, detail: format!("{}{detail}", s.tag) },
            pass => pass,
        }
    }

    fn teardown(&mut self) {
        if let Some(mut s) = self.sub.take() {
            s.w.teardown();
        }
    }

    fn describe(&self) -> Option<Value> {
        if self.worker_index != 0 || self.roles.is_empty() {
            return None;
        }
        let roles: Vec<Value> = self
            .roles
            .iter()
            .map(|r| {
                json!({
                    "role": r.role.name(),
                    "workload": r.id,
                    "version": r.version,
                    "first_worker": r.first_worker,
                    "workers": r.workers,
                    "ops_unit": r.ops_unit,
                    "params": r.params,
                })
            })
            .collect();
        let info = self.sub.as_ref().and_then(|s| s.w.describe()).unwrap_or(Value::Null);
        let mut out = Map::new();
        out.insert("roles".into(), Value::Array(roles));
        out.insert("info".into(), info);
        Some(Value::Object(out))
    }
}
