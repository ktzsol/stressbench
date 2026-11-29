//! SLC-cache cliff detection over per-window write throughput (pure, no I/O).

/// Tracks first-pass window MiB/s and finds the first sustained drop below a fraction of the plateau.
///
/// The plateau is the maximum of the median of the last three windows, first set at the 3rd window; the first
/// comparison is at the 4th. A cliff inside the first three windows is therefore missed or reported one window late
/// (use a smaller `window_mib` for small caches).
pub(crate) struct CliffTracker {
    drop_pct: u32,
    confirm: u32,
    n: u64,
    last: [f64; 3],
    plateau: f64,
    below: u32,
    run_start: Option<u64>,
    run_sum: f64,
    run_n: u64,
    cliff: Option<u64>,
    post_sum: f64,
    post_n: u64,
}

impl CliffTracker {
    pub(crate) fn new(drop_pct: u32, confirm: u32) -> Self {
        CliffTracker {
            drop_pct,
            confirm: confirm.max(1),
            n: 0,
            last: [0.0; 3],
            plateau: 0.0,
            below: 0,
            run_start: None,
            run_sum: 0.0,
            run_n: 0,
            cliff: None,
            post_sum: 0.0,
            post_n: 0,
        }
    }

    /// One completed first-pass window: byte offset where it started, its MiB/s.
    pub(crate) fn push(&mut self, start_bytes: u64, mibs: f64) {
        self.n += 1;
        self.last = [self.last[1], self.last[2], mibs];
        if self.cliff.is_some() {
            self.post_sum += mibs;
            self.post_n += 1;
            return;
        }
        if self.n < 3 {
            return;
        }
        let mut sorted = self.last;
        sorted.sort_by(f64::total_cmp);
        let median = sorted[1];
        if self.plateau > 0.0 && mibs < f64::from(self.drop_pct) / 100.0 * self.plateau {
            self.below += 1;
            self.run_start = self.run_start.or(Some(start_bytes));
            self.run_sum += mibs;
            self.run_n += 1;
            if self.below >= self.confirm {
                self.cliff = self.run_start;
                self.post_sum = self.run_sum;
                self.post_n = self.run_n;
            }
        } else {
            self.below = 0;
            self.run_start = None;
            self.run_sum = 0.0;
            self.run_n = 0;
            self.plateau = self.plateau.max(median);
        }
    }

    /// Plateau MiB/s; 0 before the 3rd window.
    pub(crate) fn plateau_mibs(&self) -> f64 {
        self.plateau
    }

    /// Start offset of the first window of the confirmed run.
    pub(crate) fn cliff_bytes(&self) -> Option<u64> {
        self.cliff
    }

    /// Mean MiB/s of all windows from the cliff on.
    pub(crate) fn post_cliff_mibs(&self) -> Option<f64> {
        self.cliff.map(|_| self.post_sum / self.post_n as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: u64 = 1 << 30;

    fn feed(t: &mut CliffTracker, from: u64, vals: &[f64]) {
        for (i, v) in vals.iter().enumerate() {
            t.push((from + i as u64) * W, *v);
        }
    }

    fn near(a: f64, b: f64, pct: f64) -> bool {
        (a - b).abs() <= b * pct / 100.0
    }

    #[test]
    fn flat_with_noise_has_no_cliff() {
        let mut t = CliffTracker::new(70, 3);
        let v: Vec<f64> = (0..30).map(|i| 6600.0 * (1.0 + 0.05 * if i % 2 == 0 { 1.0 } else { -1.0 })).collect();
        feed(&mut t, 0, &v);
        assert_eq!(t.cliff_bytes(), None);
        assert!(near(t.plateau_mibs(), 6600.0, 5.0), "{}", t.plateau_mibs());
        assert_eq!(t.post_cliff_mibs(), None);
    }

    #[test]
    fn drop_after_20_windows_is_found() {
        let mut t = CliffTracker::new(70, 3);
        feed(&mut t, 0, &[6600.0; 20]);
        feed(&mut t, 20, &[1500.0; 10]);
        assert_eq!(t.cliff_bytes(), Some(20 * W));
        assert!(near(t.post_cliff_mibs().unwrap(), 1500.0, 1.0));
        assert!(near(t.plateau_mibs(), 6600.0, 1.0));
    }

    #[test]
    fn single_dip_is_not_a_cliff() {
        let mut t = CliffTracker::new(70, 3);
        feed(&mut t, 0, &[6600.0; 10]);
        feed(&mut t, 10, &[1500.0]);
        feed(&mut t, 11, &[6600.0; 10]);
        assert_eq!(t.cliff_bytes(), None);
    }

    #[test]
    fn low_warmup_does_not_pin_plateau() {
        let mut t = CliffTracker::new(70, 3);
        feed(&mut t, 0, &[2000.0, 2000.0]);
        feed(&mut t, 2, &[6600.0; 10]);
        assert_eq!(t.cliff_bytes(), None);
        assert!(near(t.plateau_mibs(), 6600.0, 1.0));
    }

    #[test]
    fn fast_first_window_does_not_pin_plateau() {
        let mut t = CliffTracker::new(70, 3);
        feed(&mut t, 0, &[10000.0]);
        feed(&mut t, 1, &[6600.0; 10]);
        assert_eq!(t.cliff_bytes(), None);
        assert!(near(t.plateau_mibs(), 6600.0, 1.0));
    }

    #[test]
    fn drop_from_window_two_is_not_a_cliff() {
        let mut t = CliffTracker::new(70, 3);
        feed(&mut t, 0, &[6600.0]);
        feed(&mut t, 1, &[1500.0; 8]);
        assert_eq!(t.cliff_bytes(), None);
        assert!(near(t.plateau_mibs(), 1500.0, 1.0));
    }

    #[test]
    fn drop_from_window_three_is_reported_one_window_late() {
        let mut t = CliffTracker::new(70, 3);
        feed(&mut t, 0, &[6600.0, 6600.0]);
        feed(&mut t, 2, &[1500.0; 8]);
        assert_eq!(t.cliff_bytes(), Some(3 * W));
    }

    #[test]
    fn spike_does_not_raise_plateau() {
        let mut t = CliffTracker::new(70, 3);
        feed(&mut t, 0, &[6600.0; 6]);
        feed(&mut t, 6, &[13200.0]);
        feed(&mut t, 7, &[6600.0; 6]);
        feed(&mut t, 13, &[6600.0 * 0.8; 8]);
        assert!(t.plateau_mibs() < 6700.0, "{}", t.plateau_mibs());
        assert_eq!(t.cliff_bytes(), None);
    }

    #[test]
    fn confirm_one_detects_single_dip() {
        let mut t = CliffTracker::new(70, 1);
        feed(&mut t, 0, &[6600.0; 6]);
        feed(&mut t, 6, &[1500.0]);
        assert_eq!(t.cliff_bytes(), Some(6 * W));
    }
}
