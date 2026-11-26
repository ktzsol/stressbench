//! Helpers shared by the memory workloads.
use platform::{AllocError, MemBuffer, PageKind, PagePolicy, Residency};
use serde_json::Value;
use workload_api::{ErrorKind, Metric, WlError, WorkerCtx};

pub(crate) fn xorshift64star(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

pub(crate) fn param_u64(params: &Value, key: &str, default: u64, min: u64, max: u64) -> Result<u64, WlError> {
    match params.get(key) {
        None => Ok(default),
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| WlError::new(ErrorKind::Config, format!("{key} must be a non-negative integer")))?;
            if n < min || n > max {
                return Err(WlError::new(ErrorKind::Config, format!("{key} must be in {min}..={max}")));
            }
            Ok(n)
        }
    }
}

pub(crate) fn param_str<'a>(
    params: &'a Value,
    key: &str,
    default: &'a str,
    allowed: &[&str],
) -> Result<&'a str, WlError> {
    match params.get(key) {
        None => Ok(default),
        Some(v) => {
            let s = v.as_str().ok_or_else(|| WlError::new(ErrorKind::Config, format!("{key} must be a string")))?;
            if !allowed.contains(&s) {
                return Err(WlError::new(ErrorKind::Config, format!("{key} must be one of {}", allowed.join(", "))));
            }
            Ok(s)
        }
    }
}

pub(crate) fn worker_state(ctx: &WorkerCtx, salt: u64) -> u64 {
    let s = ctx.seed ^ salt ^ 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(u64::from(ctx.worker_index) + 1);
    if s == 0 { 0xD1B5_4A32_D192_ED03 } else { s }
}

/// The `pages` param: "auto" (default), "large" or "normal".
pub(crate) fn page_policy(params: &Value) -> Result<PagePolicy, WlError> {
    Ok(match param_str(params, "pages", "auto", &["auto", "large", "normal"])? {
        "large" => PagePolicy::Large,
        "normal" => PagePolicy::Normal,
        _ => PagePolicy::Auto,
    })
}

/// The `numa` param: where the buffer's physical pages should live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NumaMode {
    /// OS first-touch placement.
    Auto,
    /// The NUMA node of the worker CPU.
    Local,
    /// The next NUMA node after the worker CPU's.
    Remote,
}

pub(crate) fn numa_mode(params: &Value) -> Result<NumaMode, WlError> {
    Ok(match param_str(params, "numa", "auto", &["auto", "local", "remote"])? {
        "local" => NumaMode::Local,
        "remote" => NumaMode::Remote,
        _ => NumaMode::Auto,
    })
}

/// Resolved NUMA placement of one worker's buffer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Placement {
    pub cpu_node: Option<u16>,
    pub mem_node: Option<u16>,
}

/// Placement for the CPU this thread runs on (the pinned worker thread inside `prepare`).
pub(crate) fn placement(mode: NumaMode) -> Result<Placement, WlError> {
    let cpu_node = platform::numa_node_of(platform::current_processor());
    let mem_node = match mode {
        NumaMode::Auto => None,
        NumaMode::Local => cpu_node,
        NumaMode::Remote => {
            let count = platform::numa_node_count();
            if count < 2 {
                return Err(WlError::new(
                    ErrorKind::Unsupported,
                    format!("numa=remote needs at least 2 NUMA nodes; this system has {count}"),
                ));
            }
            // count <= 64 on Windows, so the cast is lossless.
            Some(((u32::from(cpu_node.unwrap_or(0)) + 1) % count) as u16)
        }
    };
    Ok(Placement { cpu_node, mem_node })
}

pub(crate) fn alloc_buffer(bytes: usize, policy: PagePolicy, node: Option<u16>) -> Result<MemBuffer, WlError> {
    MemBuffer::alloc_on(bytes, policy, node).map_err(|e| {
        let kind = match e {
            AllocError::InvalidSize(_) => ErrorKind::Config,
            AllocError::LargePagesUnsupported | AllocError::PrivilegeNotHeld => ErrorKind::Unsupported,
            _ => ErrorKind::Resource,
        };
        WlError::new(kind, e.to_string())
    })
}

/// Reject runs whose combined per-worker buffers exceed 75% of physical memory. Deterministic on purpose: available
/// memory would race with workers preparing concurrently.
pub(crate) fn check_budget(bytes_per_worker: u64, workers: u32, total_phys: Option<u64>) -> Result<(), WlError> {
    let Some(t) = total_phys else { return Ok(()) };
    let total = bytes_per_worker.saturating_mul(u64::from(workers));
    if total > t / 4 * 3 {
        const MIB: u64 = 1 << 20;
        return Err(WlError::new(
            ErrorKind::Resource,
            format!(
                "{workers} workers x {} MiB = {} MiB exceeds 75% of physical memory ({} MiB); lower size_mib or threads",
                bytes_per_worker / MIB,
                total / MIB,
                t / MIB
            ),
        ));
    }
    Ok(())
}

/// Per-worker buffer size in MiB for a `memory_pct` share of physical memory split across `workers`, clamped to
/// 1..=16384.
pub(crate) fn per_worker_mib(total_phys: Option<u64>, memory_pct: u64, workers: u32) -> Result<u64, WlError> {
    let t = total_phys.ok_or_else(|| WlError::new(ErrorKind::Config, "cannot determine physical memory; set size_mib"))?;
    Ok(((t >> 20) * memory_pct / 100 / u64::from(workers.max(1))).clamp(1, 16384))
}

pub(crate) fn large_pages_metric(buf: &MemBuffer) -> Metric {
    Metric {
        name: "large_pages".into(),
        unit: "bool".into(),
        value: if buf.kind() == PageKind::Large { 1.0 } else { 0.0 },
    }
}

/// Core-to-memory metrics from one sampled residency query; call once (in `prepare`) and cache the result.
pub(crate) fn numa_metrics(buf: &MemBuffer, p: &Placement) -> Vec<Metric> {
    let r: Option<Residency> = buf.residency(1024).ok();
    let mut out = Vec::new();
    if let Some(n) = p.cpu_node {
        out.push(Metric { name: "numa_node".into(), unit: "node".into(), value: f64::from(n) });
    }
    if let (Some(n), Some(r)) = (p.cpu_node, r.as_ref())
        && r.resident > 0
    {
        let local = r.nodes.iter().find(|(node, _)| *node == n).map_or(0, |(_, c)| *c);
        out.push(Metric {
            name: "numa_local_pct".into(),
            unit: "%".into(),
            value: 100.0 * f64::from(local) / f64::from(r.resident),
        });
    }
    if let Some(r) = r.as_ref() {
        out.push(Metric { name: "bad_pages".into(), unit: "pages".into(), value: f64::from(r.bad) });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_worker_mib_cases() {
        assert_eq!(per_worker_mib(None, 50, 4).expect_err("none").kind, ErrorKind::Config);
        assert_eq!(per_worker_mib(Some(32 << 30), 50, 32).unwrap(), 512);
        assert_eq!(per_worker_mib(Some(1 << 20), 1, 8).unwrap(), 1);
        assert_eq!(per_worker_mib(Some(1 << 40), 75, 1).unwrap(), 16384);
        assert_eq!(per_worker_mib(Some(32 << 30), 50, 0).unwrap(), 16384);
        assert_eq!(per_worker_mib(Some(8 << 30), 50, 0).unwrap(), 4096);
    }

    #[test]
    fn budget_boundaries() {
        assert!(check_budget(u64::MAX, 100, None).is_ok());
        // 75% of 1024 MiB = 768 MiB.
        let t = Some(1024u64 << 20);
        assert!(check_budget(256 << 20, 3, t).is_ok());
        assert_eq!(check_budget((256 << 20) + 1, 3, t).expect_err("over").kind, ErrorKind::Resource);
    }
}
