//! Workload contract shared by the engine and all workload crates.
#![forbid(unsafe_code)]

pub mod frametime;

use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Version of this workload contract.
pub const CONTRACT_VERSION: u32 = 1;

/// Broad hardware class a workload exercises.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkloadClass {
    /// CPU compute.
    Cpu,
    /// Memory subsystem.
    Memory,
    /// GPU.
    Gpu,
    /// Storage.
    Storage,
}

/// Run mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Stability stress: stop on first error, single repeat.
    Stress,
    /// Benchmark: repeated measured runs.
    Bench,
}

/// Runtime requirements of a workload.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Requirements {
    /// Needs administrator rights.
    pub needs_admin: bool,
    /// Needs the PawnIO driver.
    pub needs_pawnio: bool,
    /// Required CPU feature names.
    pub cpu_features: Vec<String>,
}

/// Static description of a workload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Descriptor {
    /// Dotted id, e.g. "cpu.heat".
    pub id: String,
    /// Semver of the workload algorithm; bump when results change.
    pub version: String,
    /// Workload class.
    pub class: WorkloadClass,
    /// Human name.
    pub name: String,
    /// Human description.
    pub description: String,
    /// Short plain-language tags for what the workload loads hardest, most important first, ending with a heat
    /// level ("light|moderate|high|maximum [GPU|drive] heat"). Shown as "Stresses: a · b · c". Optional: plugins
    /// that omit it get an empty list.
    #[serde(default)]
    pub stresses: Vec<String>,
    /// JSON Schema (draft 2020-12), type "object".
    pub params_schema: serde_json::Value,
    /// Default params object; must validate against `params_schema`.
    pub default_params: serde_json::Value,
    /// Human unit for `IterationResult.ops`.
    pub ops_unit: String,
    /// Runtime requirements.
    pub requirements: Requirements,
    /// Equals `CONTRACT_VERSION`.
    pub contract_version: u32,
}

/// The params_schema keyword that declares a workload's variant selector (see [`Descriptor::variant_selector`]).
pub const VARIANT_KEYWORD: &str = "x-variant";

/// The variant selector a descriptor declares: one string param whose value picks a variant that is scored
/// against its own reference, in its own ops unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantSelector {
    /// Name of the selector param.
    pub param: String,
    /// The default variant (`default_params[param]`).
    pub default: String,
    /// Every declared variant (the property's `enum`, in order) with its ops unit.
    pub variants: Vec<(String, String)>,
}

impl VariantSelector {
    /// The ops unit of `variant`; None when it is not declared.
    pub fn unit(&self, variant: &str) -> Option<&str> {
        self.variants.iter().find(|(v, _)| v == variant).map(|(_, u)| u.as_str())
    }
}

impl Descriptor {
    /// The declared selector: Ok(None) without the keyword, Err(reason) when the declaration is malformed.
    pub fn variant_selector(&self) -> Result<Option<VariantSelector>, String> {
        let Some(decl) = self.params_schema.get(VARIANT_KEYWORD) else { return Ok(None) };
        let decl = decl.as_object().ok_or_else(|| format!("{VARIANT_KEYWORD} must be an object"))?;
        let param = decl
            .get("param")
            .and_then(|p| p.as_str())
            .ok_or_else(|| format!("{VARIANT_KEYWORD}.param must be a string"))?;
        let property = self
            .params_schema
            .get("properties")
            .and_then(|p| p.get(param))
            .ok_or_else(|| format!("{VARIANT_KEYWORD}.param \"{param}\" is not a property"))?;
        let values = property
            .get("enum")
            .and_then(|e| e.as_array())
            .filter(|e| !e.is_empty())
            .ok_or_else(|| format!("property \"{param}\" needs a non-empty enum"))?;
        let mut names: Vec<&str> = Vec::new();
        for v in values {
            let name = v.as_str().ok_or_else(|| format!("property \"{param}\" enum has a non-string value"))?;
            if names.contains(&name) {
                return Err(format!("property \"{param}\" enum lists \"{name}\" twice"));
            }
            names.push(name);
        }
        let default = self
            .default_params
            .get(param)
            .and_then(|d| d.as_str())
            .ok_or_else(|| format!("default_params.{param} must be a string"))?;
        if !names.contains(&default) {
            return Err(format!("default_params.{param} \"{default}\" is not in the enum"));
        }
        let units = match decl.get("units") {
            None => None,
            Some(u) => Some(u.as_object().ok_or_else(|| format!("{VARIANT_KEYWORD}.units must be an object"))?),
        };
        if let Some(units) = units {
            for (key, unit) in units {
                if !names.contains(&key.as_str()) {
                    return Err(format!("{VARIANT_KEYWORD}.units key \"{key}\" is not in the enum"));
                }
                if !unit.as_str().is_some_and(|u| !u.is_empty()) {
                    return Err(format!("{VARIANT_KEYWORD}.units \"{key}\" must be a non-empty string"));
                }
            }
        }
        let variants = names
            .iter()
            .map(|n| {
                let unit = units.and_then(|u| u.get(*n)).and_then(|u| u.as_str()).unwrap_or(&self.ops_unit);
                (n.to_string(), unit.to_string())
            })
            .collect();
        Ok(Some(VariantSelector { param: param.to_string(), default: default.to_string(), variants }))
    }

    /// The variant of a run with these resolved params: the selector param's string value, or the default when the
    /// param is absent. None without a (well-formed) selector, or when the value is not a string.
    pub fn variant_of(&self, params: &serde_json::Value) -> Option<String> {
        let sel = self.variant_selector().ok().flatten()?;
        sel.variant_in(params)
    }

    /// The ops unit of a run with these resolved params: the variant's unit, else `self.ops_unit` (no selector,
    /// malformed declaration, or a value that is not a declared variant).
    pub fn ops_unit_for(&self, params: &serde_json::Value) -> String {
        let unit = self.variant_selector().ok().flatten().and_then(|sel| {
            let variant = sel.variant_in(params)?;
            sel.unit(&variant).map(str::to_string)
        });
        unit.unwrap_or_else(|| self.ops_unit.clone())
    }
}

impl VariantSelector {
    /// The selector param's string value in `params`, the default when absent, None for any other JSON type.
    fn variant_in(&self, params: &serde_json::Value) -> Option<String> {
        match params.get(&self.param) {
            None => Some(self.default.clone()),
            Some(serde_json::Value::String(s)) => Some(s.clone()),
            Some(_) => None,
        }
    }
}

/// Shared cooperative cancellation flag, optionally linked to a parent.
#[derive(Debug, Clone, Default)]
pub struct CancelToken(Arc<CancelInner>);

#[derive(Debug, Default)]
struct CancelInner {
    flag: AtomicBool,
    parent: Option<CancelToken>,
}

impl CancelToken {
    /// Create an uncancelled token.
    pub fn new() -> Self {
        Self::default()
    }
    /// Cancelled when `parent` is cancelled or this token is. Cancelling the child never cancels the parent.
    pub fn child_of(parent: &CancelToken) -> Self {
        Self(Arc::new(CancelInner { flag: AtomicBool::new(false), parent: Some(parent.clone()) }))
    }
    /// Set this token's own cancelled flag (visible to all clones and children).
    pub fn cancel(&self) {
        self.0.flag.store(true, Ordering::Relaxed);
    }
    /// Whether cancellation was requested on this token or any ancestor.
    pub fn is_cancelled(&self) -> bool {
        self.0.flag.load(Ordering::Relaxed) || self.0.parent.as_ref().is_some_and(|p| p.is_cancelled())
    }
}

/// Per-worker context.
#[derive(Debug, Clone)]
pub struct WorkerCtx {
    /// Index of this worker.
    pub worker_index: u32,
    /// Total number of workers.
    pub worker_count: u32,
    /// Run seed.
    pub seed: u64,
    /// Run cancel token.
    pub cancel: CancelToken,
}

/// A named extra measurement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Metric {
    /// Metric name.
    pub name: String,
    /// Metric unit.
    pub unit: String,
    /// Metric value.
    pub value: f64,
}

/// Result of one completed iteration.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IterationResult {
    /// Operations performed.
    pub ops: u64,
    /// Bytes processed.
    pub bytes: u64,
    /// Extra metrics.
    pub extra: Vec<Metric>,
}

/// Depth of verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifyLevel {
    /// Cheap check.
    Quick,
    /// Thorough check.
    Full,
}

/// Result of a verify call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum VerifyOutcome {
    /// No faults since the previous verify.
    Pass,
    /// Faults were detected.
    Fail {
        /// Number of faults.
        errors: u64,
        /// Human detail.
        detail: String,
    },
}

/// Category of workload error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// Bad configuration.
    Config,
    /// Resource unavailable.
    Resource,
    /// Suspected hardware fault.
    HardwareFault,
    /// Unsupported on this machine.
    Unsupported,
    /// Internal bug or panic.
    Internal,
}

/// Error returned by workloads.
#[derive(Debug, Clone, thiserror::Error, Serialize, Deserialize)]
#[error("{kind:?}: {message}")]
pub struct WlError {
    /// Error category.
    pub kind: ErrorKind,
    /// Message.
    pub message: String,
}

impl WlError {
    /// Build an error.
    pub fn new(kind: ErrorKind, msg: impl Into<String>) -> Self {
        Self { kind, message: msg.into() }
    }
}

/// One instance per worker thread. The engine times `run_iteration` only; `verify` is outside the timed region.
///
/// Contract:
/// - `run_iteration` either completes a full iteration and returns Ok, or returns Err. It must never
///   return a partial or skipped iteration as Ok. Cancellation is handled by the engine between iterations.
/// - One iteration should take roughly 20-100 ms at default params on a modern core.
/// - A workload must not lose evidence of faults between verify calls. `verify` reports everything
///   since the previous verify, then resets. The engine always calls verify once after the final
///   iteration of each worker loop.
pub trait Workload: Send {
    /// Allocate and validate; called once before the start gate.
    fn prepare(&mut self, ctx: &WorkerCtx, params: &serde_json::Value) -> Result<(), WlError>;
    /// Run one full iteration.
    fn run_iteration(&mut self, ctx: &WorkerCtx) -> Result<IterationResult, WlError>;
    /// Report faults since the previous verify, then reset.
    fn verify(&mut self, ctx: &WorkerCtx, level: VerifyLevel) -> VerifyOutcome;
    /// Release resources.
    fn teardown(&mut self) {}
    /// Device/implementation facts discovered by `prepare` (called once per worker right after a successful prepare).
    /// Must be a JSON object; it is stored with the run (`runs.devices_json`, key "workload"). Default: nothing.
    fn describe(&self) -> Option<serde_json::Value> {
        None
    }
    /// Label of the part the most recent `run_iteration` call belonged to; None = not attributed to a part.
    fn part(&self) -> Option<&str> {
        None
    }
    /// True once the workload has no more work for this repeat; the engine then ends this worker's loop as if the
    /// repeat's deadline had been reached.
    fn finished(&self) -> bool {
        false
    }
    /// Labels of the parts this worker skipped in this repeat because the hardware does not support them (a part
    /// whose `prepare` failed with `ErrorKind::Unsupported`). The engine reads it once when the worker's loop ends.
    fn skipped_parts(&self) -> Vec<String> {
        Vec::new()
    }
    /// Display names of the parts that had not finished when the repeat's time limit ended this worker's loop; a part
    /// cut short while it was being measured is named with a note. The engine reads it once, only after such an exit
    /// with `finished()` false, and fails the run naming them. Default: none (a workload without parts simply runs
    /// until the deadline).
    fn unfinished_parts(&self) -> Vec<String> {
        Vec::new()
    }
}

/// Creates workload instances.
pub trait WorkloadFactory: Send + Sync {
    /// Static descriptor.
    fn descriptor(&self) -> Descriptor;
    /// Create a fresh per-worker instance.
    fn create(&self) -> Box<dyn Workload>;
    /// Checks, without allocating or touching hardware, that a run of `workers` workers with `params` fits this
    /// machine (enough RAM for the working sets, say). A composite benchmark calls it for every part before its
    /// first part runs, so a part that cannot run fails the benchmark at once. Default: accepts.
    fn preflight(&self, _params: &serde_json::Value, _workers: u32) -> Result<(), WlError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloned_token_observes_cancel() {
        let a = CancelToken::new();
        let b = a.clone();
        assert!(!b.is_cancelled());
        a.cancel();
        assert!(b.is_cancelled());
    }

    #[test]
    fn child_sees_parent_cancel() {
        let p = CancelToken::new();
        let c = CancelToken::child_of(&p);
        assert!(!c.is_cancelled());
        p.cancel();
        assert!(c.is_cancelled());
    }

    #[test]
    fn parent_does_not_see_child_cancel() {
        let p = CancelToken::new();
        let c = CancelToken::child_of(&p);
        c.cancel();
        assert!(c.is_cancelled());
        assert!(!p.is_cancelled());
    }

    #[test]
    fn default_is_uncancelled() {
        assert!(!CancelToken::default().is_cancelled());
    }

    /// A test-only descriptor: params_schema = `schema`, default params = `defaults`, ops_unit "FLOP".
    fn descriptor(schema: serde_json::Value, defaults: serde_json::Value) -> Descriptor {
        Descriptor {
            id: "x.variant".into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Gpu,
            name: "n".into(),
            description: "d".into(),
            stresses: Vec::new(),
            params_schema: schema,
            default_params: defaults,
            ops_unit: "FLOP".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn schema(decl: serde_json::Value, math_enum: serde_json::Value) -> serde_json::Value {
        let mut s = serde_json::json!({
            "type": "object",
            "properties": {"math": {"type": "string", "enum": math_enum}, "n": {"type": "integer"}},
        });
        if !decl.is_null() {
            s[VARIANT_KEYWORD] = decl;
        }
        s
    }

    fn selector_descriptor() -> Descriptor {
        descriptor(
            schema(
                serde_json::json!({"param": "math", "units": {"int32": "IOP"}}),
                serde_json::json!(["fp32", "fp16", "int32"]),
            ),
            serde_json::json!({"math": "fp32", "n": 1}),
        )
    }

    #[test]
    fn variant_selector_parses_declaration() {
        let sel = selector_descriptor().variant_selector().unwrap().unwrap();
        assert_eq!(sel.param, "math");
        assert_eq!(sel.default, "fp32");
        let want = [("fp32", "FLOP"), ("fp16", "FLOP"), ("int32", "IOP")];
        let want: Vec<(String, String)> = want.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        assert_eq!(sel.variants, want);
        assert_eq!(sel.unit("int32"), Some("IOP"));
        assert_eq!(sel.unit("fp16"), Some("FLOP"));
        assert_eq!(sel.unit("fp64"), None);
        // `units` is optional.
        let d = descriptor(
            schema(serde_json::json!({"param": "math"}), serde_json::json!(["fp32"])),
            serde_json::json!({"math": "fp32"}),
        );
        assert_eq!(d.variant_selector().unwrap().unwrap().variants, vec![("fp32".to_string(), "FLOP".to_string())]);
    }

    #[test]
    fn variant_selector_absent_is_none() {
        let d = descriptor(schema(serde_json::Value::Null, serde_json::json!(["fp32"])), serde_json::json!({}));
        assert_eq!(d.variant_selector(), Ok(None));
        let d = descriptor(serde_json::json!({"type": "object"}), serde_json::json!({}));
        assert_eq!(d.variant_selector(), Ok(None));
    }

    #[test]
    fn variant_selector_rejects_malformed() {
        use serde_json::json;
        let fp = || json!(["fp32", "int32"]);
        let ok_default = || json!({"math": "fp32"});
        let bad = |decl: serde_json::Value, math_enum: serde_json::Value, defaults: serde_json::Value| {
            descriptor(schema(decl, math_enum), defaults).variant_selector().unwrap_err()
        };
        // keyword not an object
        assert!(bad(json!("math"), fp(), ok_default()).contains("must be an object"));
        // param missing / not a string
        assert!(bad(json!({}), fp(), ok_default()).contains("param must be a string"));
        assert!(bad(json!({"param": 3}), fp(), ok_default()).contains("param must be a string"));
        // property missing
        assert!(bad(json!({"param": "nope"}), fp(), ok_default()).contains("not a property"));
        // enum missing, empty, non-string, duplicate
        let mut no_enum = descriptor(schema(json!({"param": "math"}), fp()), ok_default());
        no_enum.params_schema["properties"]["math"].as_object_mut().unwrap().remove("enum");
        assert!(no_enum.variant_selector().unwrap_err().contains("non-empty enum"));
        assert!(bad(json!({"param": "math"}), json!([]), ok_default()).contains("non-empty enum"));
        assert!(bad(json!({"param": "math"}), json!(["fp32", 3]), ok_default()).contains("non-string"));
        assert!(bad(json!({"param": "math"}), json!(["fp32", "fp32"]), ok_default()).contains("twice"));
        // default missing, not a string, not in the enum
        assert!(bad(json!({"param": "math"}), fp(), json!({})).contains("default_params.math must be a string"));
        assert!(bad(json!({"param": "math"}), fp(), json!({"math": 1})).contains("must be a string"));
        assert!(bad(json!({"param": "math"}), fp(), json!({"math": "fp64"})).contains("not in the enum"));
        // units not an object, key outside the enum, value not a non-empty string
        let units_list = bad(json!({"param": "math", "units": ["IOP"]}), fp(), ok_default());
        assert!(units_list.contains("units must be an object"));
        assert!(bad(json!({"param": "math", "units": {"fp64": "X"}}), fp(), ok_default()).contains("not in the enum"));
        assert!(bad(json!({"param": "math", "units": {"int32": ""}}), fp(), ok_default()).contains("non-empty string"));
        assert!(bad(json!({"param": "math", "units": {"int32": 4}}), fp(), ok_default()).contains("non-empty string"));
        // A malformed declaration resolves like no selector.
        let d = descriptor(schema(json!({"param": "nope"}), fp()), ok_default());
        assert_eq!(d.variant_of(&json!({"math": "int32"})), None);
        assert_eq!(d.ops_unit_for(&json!({"math": "int32"})), "FLOP");
    }

    #[test]
    fn ops_unit_for_resolves_per_variant() {
        use serde_json::json;
        let d = selector_descriptor();
        assert_eq!(d.ops_unit_for(&json!({"math": "int32"})), "IOP");
        // A variant without a units entry uses ops_unit.
        assert_eq!(d.ops_unit_for(&json!({"math": "fp16"})), "FLOP");
        // The param is absent: the default variant's unit.
        assert_eq!(d.ops_unit_for(&json!({"n": 2})), "FLOP");
        let mut int_default = selector_descriptor();
        int_default.default_params = json!({"math": "int32"});
        assert_eq!(int_default.ops_unit_for(&json!({})), "IOP");
        // Not a declared variant, or not a string: ops_unit.
        assert_eq!(d.ops_unit_for(&json!({"math": "fp64"})), "FLOP");
        assert_eq!(d.ops_unit_for(&json!({"math": 7})), "FLOP");
        // No selector: ops_unit.
        let plain = descriptor(json!({"type": "object"}), json!({}));
        assert_eq!(plain.ops_unit_for(&json!({"math": "int32"})), "FLOP");
    }

    #[test]
    fn variant_of_cases() {
        use serde_json::json;
        let d = selector_descriptor();
        assert_eq!(d.variant_of(&json!({"math": "int32"})), Some("int32".to_string()));
        // Any string is returned as is, declared or not.
        assert_eq!(d.variant_of(&json!({"math": "fp64"})), Some("fp64".to_string()));
        assert_eq!(d.variant_of(&json!({"n": 1})), Some("fp32".to_string()));
        assert_eq!(d.variant_of(&json!({"math": 7})), None);
        assert_eq!(d.variant_of(&json!({"math": null})), None);
        let plain = descriptor(json!({"type": "object"}), json!({}));
        assert_eq!(plain.variant_of(&json!({"math": "int32"})), None);
    }
}
