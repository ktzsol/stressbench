use platform::{LogicalProcessor, PlatformError, SystemInfo, Topology, current_processor, pin_current_thread};
use std::collections::HashSet;

#[test]
fn topology_is_consistent() {
    let t = Topology::detect().expect("detect");
    assert!(!t.cores.is_empty());
    let mut seen = HashSet::new();
    for c in &t.cores {
        for lp in &c.lps {
            assert!(seen.insert(*lp), "{lp:?} appears in more than one core");
        }
    }
    let active: usize = t.groups.iter().map(|g| g.active_lps as usize).sum();
    assert_eq!(t.logical_count(), active);
    assert_eq!(t.physical_first_order().len(), t.logical_count());
}

#[test]
fn pinning_takes_effect() {
    let t = Topology::detect().expect("detect");
    let order = t.physical_first_order();
    let n = order.len().min(4);
    std::thread::spawn(move || {
        for &lp in &order[..n] {
            pin_current_thread(lp).expect("pin");
            assert_eq!(current_processor(), lp);
            std::thread::yield_now();
            assert_eq!(current_processor(), lp);
        }
    })
    .join()
    .expect("thread");
}

#[test]
fn invalid_lps_are_rejected() {
    std::thread::spawn(|| {
        for lp in [LogicalProcessor { group: 0, number: 64 }, LogicalProcessor { group: 60, number: 0 }] {
            assert!(matches!(pin_current_thread(lp), Err(PlatformError::InvalidLp(l)) if l == lp));
        }
    })
    .join()
    .expect("thread");
}

#[test]
fn system_info_basics() {
    let s = SystemInfo::collect();
    assert!(!s.cpu.brand.is_empty());
    assert!(s.memory_total_bytes > 0);
    assert!(s.os.build >= 22000);
}
