//! x2APIC ID discovery per logical processor (CPUID).
use crate::{LogicalProcessor, PlatformError, pin_current_thread_scoped};
use core::arch::x86_64::{__cpuid, __cpuid_count};

fn cpuid(leaf: u32, sub: u32) -> (u32, u32, u32, u32) {
    // CPUID is a safe intrinsic on this toolchain.
    let r = __cpuid_count(leaf, sub);
    (r.eax, r.ebx, r.ecx, r.edx)
}

/// The APIC ID of the processor the calling thread currently runs on.
fn current_apic_id() -> u32 {
    let max_leaf = __cpuid(0).eax;
    if max_leaf >= 0x1F {
        let (_, ebx, _, edx) = cpuid(0x1F, 0);
        if ebx != 0 {
            return edx;
        }
    }
    if max_leaf >= 0x0B {
        let (_, ebx, _, edx) = cpuid(0x0B, 0);
        if ebx != 0 {
            return edx;
        }
    }
    let (_, ebx, _, _) = cpuid(1, 0);
    ebx >> 24
}

/// x2APIC ID per logical processor: the thread is pinned to each LP in turn (affinity is restored per LP).
pub fn apic_ids(lps: &[LogicalProcessor]) -> Result<Vec<(LogicalProcessor, u32)>, PlatformError> {
    let mut out = Vec::with_capacity(lps.len());
    for &lp in lps {
        let _guard = pin_current_thread_scoped(lp)?;
        out.push((lp, current_apic_id()));
    }
    Ok(out)
}
