//! Progression analysis: walks labelled configurations in order and finds the first throughput regression
//! (classified by whether the reference clock held) and the peak before it.

use crate::{SampleStats, Welch, sample_stats, welch};
use serde::Serialize;

/// Thresholds of the progression analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct RegressionParams {
    /// A config is a throughput regression when ops/s is significantly (Welch 95 %) lower than the running peak
    /// by at least this many percent. Default 2.0.
    pub drop_pct: f64,
    /// Reference clock counts as "held" when it is no more than this many percent below the peak's clock. Default 1.0.
    pub clock_tol_pct: f64,
}

impl Default for RegressionParams {
    fn default() -> Self {
        Self { drop_pct: 2.0, clock_tol_pct: 1.0 }
    }
}

/// One config, per-repeat samples pooled over its runs (same pooling as compare): the runs sharing a label, or one
/// unlabelled run on its own.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ConfigSeries {
    /// Shared label (None = unlabelled).
    pub label: Option<String>,
    /// Display name: the label, or `#<run id>` for an unlabelled run.
    pub name: String,
    /// Runs of the config.
    pub run_ids: Vec<i64>,
    /// Ops/s of every repeat.
    pub ops_per_sec: Vec<f64>,
    /// Reference clock of the repeats that have one.
    pub clock_mhz: Vec<f64>,
    /// `ops_per_sec / clock_mhz` of the same repeats as `clock_mhz`.
    pub ops_per_mhz: Vec<f64>,
}

/// Why a config regressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RegressionKind {
    /// The reference clock held (or rose): the loss is not explained by frequency.
    SameClock,
    /// The reference clock dropped by more than the tolerance.
    ClockDrop,
    /// No reference clock to compare.
    ClockUnknown,
}

/// Classification of one config against the running peak.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// First config with ops stats (n >= 2).
    Baseline,
    /// Ops n < 2, or no earlier peak to compare against.
    InsufficientData,
    /// Ops/s significantly higher than the running peak.
    Improved,
    /// Nothing significant.
    NoSignificantChange,
    /// Not a throughput regression, but ops/MHz significantly lower than the peak's by >= `drop_pct`.
    EfficiencyDrop,
    /// Throughput regression.
    Regression(RegressionKind),
}

impl Verdict {
    /// Stable snake_case key, e.g. `regression_same_clock`.
    pub fn key(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::InsufficientData => "insufficient_data",
            Self::Improved => "improved",
            Self::NoSignificantChange => "no_significant_change",
            Self::EfficiencyDrop => "efficiency_drop",
            Self::Regression(RegressionKind::SameClock) => "regression_same_clock",
            Self::Regression(RegressionKind::ClockDrop) => "regression_clock_drop",
            Self::Regression(RegressionKind::ClockUnknown) => "regression_clock_unknown",
        }
    }
}

/// Analysis of one config.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ConfigVerdict {
    /// Shared label (None = unlabelled).
    pub label: Option<String>,
    /// Display name: the label, or `#<run id>` for an unlabelled run.
    pub name: String,
    /// Runs of the config.
    pub run_ids: Vec<i64>,
    /// Ops/s statistics.
    pub ops: Option<SampleStats>,
    /// Reference clock statistics.
    pub clock: Option<SampleStats>,
    /// Ops per MHz statistics.
    pub ops_per_mhz: Option<SampleStats>,
    /// (repeats with clock, repeats total).
    pub clock_coverage: (usize, usize),
    /// The running peak this config was compared with.
    pub peak_index: Option<usize>,
    /// `welch(peak.ops, this.ops)`.
    pub vs_peak: Option<Welch>,
    /// `(this.clock.mean - peak.clock.mean) / peak.clock.mean * 100`.
    pub clock_delta_pct: Option<f64>,
    /// `welch(peak.ops_per_mhz, this.ops_per_mhz)`.
    pub ops_per_mhz_vs_peak: Option<Welch>,
    /// Classification.
    pub verdict: Verdict,
}

/// Result of [`analyze_progression`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Progression {
    /// Same order as the input.
    pub configs: Vec<ConfigVerdict>,
    /// Argmax of the ops mean over configs with ops stats (n >= 2); first wins on ties.
    pub overall_peak: Option<usize>,
    /// First index whose verdict is `Regression(_)`.
    pub first_regression: Option<usize>,
    /// The running peak at `first_regression` (None if no regression).
    pub peak_before_regression: Option<usize>,
}

/// Stats usable for comparisons: n >= 2.
fn usable(s: Option<SampleStats>) -> Option<SampleStats> {
    s.filter(|s| s.n >= 2)
}

/// Walks `configs` in order, comparing each with the running throughput peak.
pub fn analyze_progression(configs: &[ConfigSeries], p: &RegressionParams) -> Progression {
    let mut out: Vec<ConfigVerdict> = Vec::with_capacity(configs.len());
    let mut peak: Option<usize> = None;
    for c in configs {
        let ops = sample_stats(&c.ops_per_sec);
        let clock = sample_stats(&c.clock_mhz);
        let ops_per_mhz = sample_stats(&c.ops_per_mhz);
        let mut v = ConfigVerdict {
            label: c.label.clone(),
            name: c.name.clone(),
            run_ids: c.run_ids.clone(),
            ops,
            clock,
            ops_per_mhz,
            clock_coverage: (c.clock_mhz.len(), c.ops_per_sec.len()),
            peak_index: None,
            vs_peak: None,
            clock_delta_pct: None,
            ops_per_mhz_vs_peak: None,
            verdict: Verdict::InsufficientData,
        };
        let i = out.len();
        if let Some(this_ops) = usable(ops) {
            match peak {
                None => {
                    v.verdict = Verdict::Baseline;
                    peak = Some(i);
                }
                Some(pi) => {
                    let pk = &out[pi];
                    let peak_ops = pk.ops.expect("peak has ops");
                    v.peak_index = Some(pi);
                    v.vs_peak = welch(&peak_ops, &this_ops);
                    v.clock_delta_pct = match (pk.clock, clock) {
                        (Some(pc), Some(tc)) if pc.mean > 0.0 => Some((tc.mean - pc.mean) / pc.mean * 100.0),
                        _ => None,
                    };
                    v.ops_per_mhz_vs_peak = match (usable(pk.ops_per_mhz), usable(ops_per_mhz)) {
                        (Some(a), Some(b)) => welch(&a, &b),
                        _ => None,
                    };
                    v.verdict = classify(&v, p);
                    if this_ops.mean > peak_ops.mean {
                        peak = Some(i);
                    }
                }
            }
        }
        out.push(v);
    }
    let first_regression = out.iter().position(|v| matches!(v.verdict, Verdict::Regression(_)));
    let peak_before_regression = first_regression.and_then(|i| out[i].peak_index);
    let mut overall_peak: Option<usize> = None;
    for (i, v) in out.iter().enumerate() {
        if let Some(s) = usable(v.ops)
            && overall_peak.is_none_or(|b| s.mean > out[b].ops.map_or(f64::NEG_INFINITY, |o| o.mean))
        {
            overall_peak = Some(i);
        }
    }
    Progression { configs: out, overall_peak, first_regression, peak_before_regression }
}

fn classify(v: &ConfigVerdict, p: &RegressionParams) -> Verdict {
    let Some(w) = v.vs_peak else { return Verdict::NoSignificantChange };
    if w.significant_95 && w.diff_pct <= -p.drop_pct {
        let kind = match v.clock_delta_pct {
            None => RegressionKind::ClockUnknown,
            Some(d) if d >= -p.clock_tol_pct => RegressionKind::SameClock,
            Some(_) => RegressionKind::ClockDrop,
        };
        return Verdict::Regression(kind);
    }
    if w.significant_95 && w.diff > 0.0 {
        return Verdict::Improved;
    }
    if let Some(o) = v.ops_per_mhz_vs_peak
        && o.significant_95
        && o.diff_pct <= -p.drop_pct
    {
        return Verdict::EfficiencyDrop;
    }
    Verdict::NoSignificantChange
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Config with ops values and a constant clock per repeat (None = no clock).
    fn cfg(label: &str, ops: &[f64], clock: Option<f64>) -> ConfigSeries {
        let (clock_mhz, ops_per_mhz) = match clock {
            Some(c) => (vec![c; ops.len()], ops.iter().map(|o| o / c).collect()),
            None => (Vec::new(), Vec::new()),
        };
        ConfigSeries {
            label: Some(label.into()),
            name: label.into(),
            run_ids: vec![1],
            ops_per_sec: ops.to_vec(),
            clock_mhz,
            ops_per_mhz,
        }
    }

    fn jitter(base: f64) -> Vec<f64> {
        vec![base - 0.5, base, base + 0.5]
    }

    #[test]
    fn rising_then_same_clock_drop() {
        let c = [
            cfg("a", &jitter(100.0), Some(4000.0)),
            cfg("b", &jitter(110.0), Some(4000.0)),
            cfg("c", &jitter(100.0), Some(4000.0)),
        ];
        let pr = analyze_progression(&c, &RegressionParams::default());
        assert_eq!(pr.configs[0].verdict, Verdict::Baseline);
        assert_eq!(pr.configs[1].verdict, Verdict::Improved);
        assert_eq!(pr.configs[2].verdict, Verdict::Regression(RegressionKind::SameClock));
        assert_eq!((pr.first_regression, pr.peak_before_regression, pr.overall_peak), (Some(2), Some(1), Some(1)));
        assert_eq!(pr.configs[2].clock_delta_pct, Some(0.0));
    }

    #[test]
    fn clock_drop_regression() {
        let c = [cfg("a", &jitter(100.0), Some(4000.0)), cfg("b", &jitter(90.0), Some(3600.0))];
        let pr = analyze_progression(&c, &RegressionParams::default());
        assert_eq!(pr.configs[1].verdict, Verdict::Regression(RegressionKind::ClockDrop));
        assert!((pr.configs[1].clock_delta_pct.unwrap() + 10.0).abs() < 1e-9);
        assert_eq!(pr.peak_before_regression, Some(0));
    }

    #[test]
    fn clock_unknown_when_no_clock() {
        let c = [cfg("a", &jitter(100.0), None), cfg("b", &jitter(90.0), None)];
        let pr = analyze_progression(&c, &RegressionParams::default());
        assert_eq!(pr.configs[1].verdict, Verdict::Regression(RegressionKind::ClockUnknown));
        assert_eq!(pr.configs[1].clock_coverage, (0, 3));
        assert!(pr.configs[1].clock_delta_pct.is_none());
    }

    #[test]
    fn noisy_overlap_is_not_significant() {
        let c = [cfg("a", &[100.0, 120.0, 80.0], Some(4000.0)), cfg("b", &[95.0, 118.0, 79.0], Some(4000.0))];
        let pr = analyze_progression(&c, &RegressionParams::default());
        assert_eq!(pr.configs[1].verdict, Verdict::NoSignificantChange);
        assert_eq!((pr.first_regression, pr.peak_before_regression), (None, None));
    }

    #[test]
    fn efficiency_drop_when_ops_flat_and_clock_up() {
        let c = [cfg("a", &jitter(100.0), Some(4000.0)), cfg("b", &jitter(100.0), Some(4200.0))];
        let pr = analyze_progression(&c, &RegressionParams::default());
        assert_eq!(pr.configs[1].verdict, Verdict::EfficiencyDrop);
        assert!(pr.configs[1].clock_delta_pct.unwrap() > 4.9);
        assert_eq!(pr.first_regression, None);
    }

    #[test]
    fn single_repeat_is_insufficient() {
        let c = [
            cfg("a", &[100.0], Some(4000.0)),
            cfg("b", &jitter(100.0), Some(4000.0)),
            cfg("c", &jitter(80.0), Some(4000.0)),
        ];
        let pr = analyze_progression(&c, &RegressionParams::default());
        assert_eq!(pr.configs[0].verdict, Verdict::InsufficientData);
        // the n=1 config never becomes the peak, so b is the baseline
        assert_eq!(pr.configs[1].verdict, Verdict::Baseline);
        assert_eq!(pr.configs[2].verdict, Verdict::Regression(RegressionKind::SameClock));
        assert_eq!(pr.peak_before_regression, Some(1));
        let empty = analyze_progression(&[], &RegressionParams::default());
        assert!(empty.configs.is_empty() && empty.overall_peak.is_none());
    }

    #[test]
    fn peak_moves_past_non_significant_higher_mean() {
        // b has a higher mean than a but is not significant; it still becomes the peak, so c is compared with b.
        let c = [
            cfg("a", &[90.0, 100.0, 110.0], Some(4000.0)),
            cfg("b", &[92.0, 102.0, 112.0], Some(4000.0)),
            cfg("c", &jitter(60.0), Some(4000.0)),
        ];
        let pr = analyze_progression(&c, &RegressionParams::default());
        assert_eq!(pr.configs[1].verdict, Verdict::NoSignificantChange);
        assert_eq!(pr.configs[2].peak_index, Some(1));
        assert_eq!(pr.peak_before_regression, Some(1));
        assert_eq!(pr.overall_peak, Some(1));
    }

    #[test]
    fn verdict_keys_and_params() {
        assert_eq!(Verdict::Regression(RegressionKind::ClockDrop).key(), "regression_clock_drop");
        assert_eq!(RegressionParams::default(), RegressionParams { drop_pct: 2.0, clock_tol_pct: 1.0 });
    }
}
