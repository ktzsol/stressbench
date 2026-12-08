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
    /// Dotted id, e.g. "cpu.integer-hash".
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
}

/// Creates workload instances.
pub trait WorkloadFactory: Send + Sync {
    /// Static descriptor.
    fn descriptor(&self) -> Descriptor;
    /// Create a fresh per-worker instance.
    fn create(&self) -> Box<dyn Workload>;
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
}
