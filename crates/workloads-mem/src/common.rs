//! Helpers shared by the memory workloads.
use platform::{AllocError, MemBuffer, PageKind, PagePolicy};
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

#[allow(dead_code)]
pub(crate) fn fold(acc: u64, v: u64) -> u64 {
    (acc ^ v).wrapping_mul(0x100_0000_01B3) ^ (acc >> 29)
}

/// The `pages` param: "auto" (default), "large" or "normal".
pub(crate) fn page_policy(params: &Value) -> Result<PagePolicy, WlError> {
    Ok(match param_str(params, "pages", "auto", &["auto", "large", "normal"])? {
        "large" => PagePolicy::Large,
        "normal" => PagePolicy::Normal,
        _ => PagePolicy::Auto,
    })
}

pub(crate) fn alloc_buffer(bytes: usize, policy: PagePolicy) -> Result<MemBuffer, WlError> {
    MemBuffer::alloc(bytes, policy).map_err(|e| {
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

pub(crate) fn large_pages_metric(buf: &MemBuffer) -> Metric {
    Metric {
        name: "large_pages".into(),
        unit: "bool".into(),
        value: if buf.kind() == PageKind::Large { 1.0 } else { 0.0 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_boundaries() {
        assert!(check_budget(u64::MAX, 100, None).is_ok());
        // 75% of 1024 MiB = 768 MiB.
        let t = Some(1024u64 << 20);
        assert!(check_budget(256 << 20, 3, t).is_ok());
        assert_eq!(check_budget((256 << 20) + 1, 3, t).expect_err("over").kind, ErrorKind::Resource);
    }
}
