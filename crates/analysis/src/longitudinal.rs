//! Longitudinal analysis: one series of runs of the same configuration on the same hardware, spread over days.
//! Pure functions; the store builds the points.

use crate::drift::{DriftParams, DriftVerdict, Trend, classify, trend};
use serde::Serialize;

/// One run of a series.
#[derive(Debug, Clone, Serialize)]
pub struct Point {
    /// Run id.
    pub run_id: i64,
    /// Days since the first run of the series.
    pub days: f64,
    /// Mean ops/s of the run.
    pub ops_per_sec: f64,
    /// Mean reference clock over the repeats that have one.
    pub clock_mhz: Option<f64>,
    /// Mean ops/MHz over the repeats that have one.
    pub ops_per_mhz: Option<f64>,
    /// Mean clock stretch (percent below the requested clock) over the cores that have one.
    pub stretch_pct: Option<f64>,
}

/// Thresholds of the longitudinal analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct LongParams {
    /// Total throughput (and ops/MHz) change in percent that counts as drift.
    pub drop_pct: f64,
    /// Total reference-clock fall in percent above which a throughput drop is attributed to the clock.
    pub clock_tol_pct: f64,
    /// Total rise of the clock stretch, in percentage points, that counts as drift.
    pub stretch_pp: f64,
    /// Minimum number of runs (never below 3).
    pub min_points: usize,
    /// Minimum span of the series in days.
    pub min_span_days: f64,
    /// Total °C/W rise in percent that counts as cooling getting worse.
    pub cooling_pct: f64,
}

impl Default for LongParams {
    fn default() -> Self {
        LongParams {
            drop_pct: 2.0,
            clock_tol_pct: 1.0,
            stretch_pp: 1.0,
            min_points: 3,
            min_span_days: 1.0,
            cooling_pct: 10.0,
        }
    }
}

/// Trend and drift verdict of one metric.
#[derive(Debug, Clone, Serialize)]
pub struct Metric {
    /// Number of points that carry the metric.
    pub n: usize,
    /// Least-squares trend over days; None when there are too few points or no spread in time.
    pub trend: Option<Trend>,
    /// Verdict on the trend; None when there is no trend.
    pub verdict: Option<DriftVerdict>,
}

/// What a series says.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LongVerdict {
    /// Fewer runs than needed.
    Insufficient {
        /// Runs in the series.
        n: usize,
        /// Runs needed.
        need: usize,
    },
    /// The runs cover too few days.
    ShortSpan {
        /// Span of the series in days.
        days: f64,
        /// Span needed in days.
        need_days: f64,
    },
    /// Throughput falls while the clock holds.
    SameClockDrop,
    /// Throughput falls and the clock fell by more than the tolerance.
    ClockDrop,
    /// Throughput falls and the clock is unknown (missing or only partly present).
    ClockUnknownDrop,
    /// Ops per MHz falls.
    EfficiencyDrop,
    /// The clock stretch rises.
    StretchRising,
    /// Throughput rises, nothing else flagged.
    Improved,
    /// Nothing flagged.
    Stable,
    /// Only unconfirmed (not significant) drops.
    Unconfirmed,
    /// °C/W rising: cooling getting worse.
    CoolingDegrading,
    /// °C/W falling.
    CoolingImproved,
    /// A benchmark headline score falls (significant, >= drop_pct). Never produced by [`analyze`].
    ScoreFalling,
}

/// Result of [`analyze`].
#[derive(Debug, Clone, Serialize)]
pub struct SeriesAnalysis {
    /// Ops/s trend.
    pub ops: Metric,
    /// Reference clock trend.
    pub clock: Metric,
    /// Ops/MHz trend.
    pub ops_per_mhz: Metric,
    /// Trend of `100 - stretch_pct`; a Down verdict means the stretch is rising.
    pub stretch: Metric,
    /// Verdicts, several can apply.
    pub verdicts: Vec<LongVerdict>,
}

fn metric(pts: &[(f64, f64)], drop_pct: f64, min_points: usize) -> Metric {
    let params = DriftParams { drop_pct, clock_tol_pct: 0.0, min_points };
    let t = trend(pts, &params);
    let verdict = t.as_ref().map(|t| classify(t, &params));
    Metric { n: pts.len(), trend: t, verdict }
}

/// Analyses a series; `points` are in ascending `days` order.
pub fn analyze(points: &[Point], p: &LongParams) -> SeriesAnalysis {
    let need = p.min_points.max(3);
    let series = |f: &dyn Fn(&Point) -> Option<f64>| -> Vec<(f64, f64)> {
        points.iter().filter_map(|pt| f(pt).map(|y| (pt.days, y))).collect()
    };
    let ops = metric(&series(&|pt| Some(pt.ops_per_sec)), p.drop_pct, need);
    let clock = metric(&series(&|pt| pt.clock_mhz), p.clock_tol_pct, need);
    let ops_per_mhz = metric(&series(&|pt| pt.ops_per_mhz), p.drop_pct, need);
    // Effective clock as a percentage of the requested one stays positive near 100, which `trend` needs. A Down
    // verdict on this series therefore means the stretch is RISING.
    let stretch = metric(&series(&|pt| pt.stretch_pct.map(|s| 100.0 - s)), p.stretch_pp, need);

    let mut verdicts = Vec::new();
    if points.len() < need {
        verdicts.push(LongVerdict::Insufficient { n: points.len(), need });
    } else {
        let lo = points.iter().map(|pt| pt.days).fold(f64::INFINITY, f64::min);
        let hi = points.iter().map(|pt| pt.days).fold(f64::NEG_INFINITY, f64::max);
        if hi - lo < p.min_span_days {
            verdicts.push(LongVerdict::ShortSpan { days: hi - lo, need_days: p.min_span_days });
        } else {
            let mut same_clock = false;
            if ops.verdict == Some(DriftVerdict::Down) {
                // The clock decides by TOTAL CHANGE (like the within-run drift mapping), not by its own verdict, and
                // only when every run has a clock.
                let v = match clock.trend {
                    Some(t) if clock.n == ops.n => {
                        if t.total_pct >= -p.clock_tol_pct {
                            same_clock = true;
                            LongVerdict::SameClockDrop
                        } else {
                            LongVerdict::ClockDrop
                        }
                    }
                    _ => LongVerdict::ClockUnknownDrop,
                };
                verdicts.push(v);
            }
            if ops_per_mhz.verdict == Some(DriftVerdict::Down) && !same_clock {
                verdicts.push(LongVerdict::EfficiencyDrop);
            }
            if stretch.verdict == Some(DriftVerdict::Down) {
                verdicts.push(LongVerdict::StretchRising);
            }
            if verdicts.is_empty() {
                let unconfirmed = [&ops, &ops_per_mhz, &stretch].iter().any(|m| m.verdict == Some(DriftVerdict::DownUnconfirmed));
                if ops.verdict == Some(DriftVerdict::Up) {
                    verdicts.push(LongVerdict::Improved);
                } else if unconfirmed {
                    verdicts.push(LongVerdict::Unconfirmed);
                } else {
                    verdicts.push(LongVerdict::Stable);
                }
            }
        }
    }
    SeriesAnalysis { ops, clock, ops_per_mhz, stretch, verdicts }
}

/// Trend of one benchmark headline score; `points` = (days, score) in ascending days, only runs that have a score.
pub fn analyze_score(points: &[(f64, f64)], p: &LongParams) -> (Metric, LongVerdict) {
    let need = p.min_points.max(3);
    let m = metric(points, p.drop_pct, need);
    if points.len() < need {
        return (m, LongVerdict::Insufficient { n: points.len(), need });
    }
    let lo = points.iter().map(|pt| pt.0).fold(f64::INFINITY, f64::min);
    let hi = points.iter().map(|pt| pt.0).fold(f64::NEG_INFINITY, f64::max);
    if hi - lo < p.min_span_days {
        return (m, LongVerdict::ShortSpan { days: hi - lo, need_days: p.min_span_days });
    }
    let v = match m.verdict {
        Some(DriftVerdict::Down) => LongVerdict::ScoreFalling,
        Some(DriftVerdict::Up) => LongVerdict::Improved,
        Some(DriftVerdict::DownUnconfirmed) => LongVerdict::Unconfirmed,
        Some(DriftVerdict::UpUnconfirmed) | Some(DriftVerdict::Stable) | None => LongVerdict::Stable,
    };
    (m, v)
}

/// One run's steady-state thermal numbers for one subject.
#[derive(Debug, Clone, Serialize)]
pub struct ThermalPoint {
    /// Run id.
    pub run_id: i64,
    /// Days since the first run of the enclosing (workload) series — same x as `Point::days`.
    pub days: f64,
    /// Steady rise over the idle baseline per watt of added power (`ThermalFit::c_per_w`).
    pub c_per_w: f64,
    /// Steady temperature, °C.
    pub steady_temp_c: f64,
    /// Steady power, W.
    pub steady_power_w: Option<f64>,
    /// Seconds from load start to settling.
    pub time_to_steady_s: Option<f64>,
}

/// Result of [`analyze_thermal`].
#[derive(Debug, Clone, Serialize)]
pub struct ThermalAnalysis {
    /// °C/W trend; a rising trend (Up) means the cooling is getting worse.
    pub c_per_w: Metric,
    /// Verdicts.
    pub verdicts: Vec<LongVerdict>,
}

/// Analyses the °C/W series of one thermal subject; `points` are in ascending `days` order.
pub fn analyze_thermal(points: &[ThermalPoint], p: &LongParams) -> ThermalAnalysis {
    let need = p.min_points.max(3);
    let pts: Vec<(f64, f64)> = points.iter().map(|t| (t.days, t.c_per_w)).collect();
    // Higher °C/W is worse and the values are positive, so `trend` needs no negation.
    let c_per_w = metric(&pts, p.cooling_pct, need);
    let verdicts = if points.len() < need {
        vec![LongVerdict::Insufficient { n: points.len(), need }]
    } else {
        let lo = points.iter().map(|t| t.days).fold(f64::INFINITY, f64::min);
        let hi = points.iter().map(|t| t.days).fold(f64::NEG_INFINITY, f64::max);
        if hi - lo < p.min_span_days {
            vec![LongVerdict::ShortSpan { days: hi - lo, need_days: p.min_span_days }]
        } else {
            vec![match c_per_w.verdict {
                Some(DriftVerdict::Up) => LongVerdict::CoolingDegrading,
                Some(DriftVerdict::Down) => LongVerdict::CoolingImproved,
                Some(DriftVerdict::UpUnconfirmed) => LongVerdict::Unconfirmed,
                Some(DriftVerdict::DownUnconfirmed) | Some(DriftVerdict::Stable) | None => LongVerdict::Stable,
            }]
        }
    };
    ThermalAnalysis { c_per_w, verdicts }
}

/// One-line text of a verdict.
pub fn long_verdict_text(v: &LongVerdict) -> String {
    match v {
        LongVerdict::Insufficient { n, need } => format!("insufficient data: {n} runs, need {need}"),
        LongVerdict::ShortSpan { days, need_days } => format!("runs span only {days:.1} days, need {need_days}"),
        LongVerdict::SameClockDrop => "DEGRADATION: throughput falling at the same clock".into(),
        LongVerdict::ClockDrop => "throughput falling (clock dropped)".into(),
        LongVerdict::ClockUnknownDrop => "throughput falling (clock unknown)".into(),
        LongVerdict::EfficiencyDrop => "efficiency drop (ops/MHz falling)".into(),
        LongVerdict::StretchRising => "clock stretch rising".into(),
        LongVerdict::Improved => "improved".into(),
        LongVerdict::Stable => "stable".into(),
        LongVerdict::Unconfirmed => "possible drift (not significant yet)".into(),
        LongVerdict::CoolingDegrading => "COOLING DEGRADING: °C/W rising".into(),
        LongVerdict::CoolingImproved => "cooling improved: °C/W falling".into(),
        LongVerdict::ScoreFalling => "score falling".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOISE: [f64; 5] = [0.1, -0.1, 0.05, -0.05, 0.0];

    fn pt(i: usize, days: f64, ops: f64, clock: Option<f64>) -> Point {
        Point {
            run_id: i as i64,
            days,
            ops_per_sec: ops,
            clock_mhz: clock,
            ops_per_mhz: clock.map(|c| ops / c),
            stretch_pct: None,
        }
    }

    /// 5 weekly points; ops/clock follow `100 * (1 + k*weekly_pct/100)` plus small noise.
    fn weekly(ops_pct: f64, clock_pct: Option<f64>) -> Vec<Point> {
        (0..5)
            .map(|i| {
                let ops = 1000.0 * (1.0 + i as f64 * ops_pct / 100.0) + NOISE[i];
                let clock = clock_pct.map(|c| 5000.0 * (1.0 + i as f64 * c / 100.0) + NOISE[i]);
                pt(i, i as f64 * 7.0, ops, clock)
            })
            .collect()
    }

    fn has(a: &SeriesAnalysis, v: &LongVerdict) -> bool {
        a.verdicts.contains(v)
    }

    #[test]
    fn flat_is_stable() {
        let a = analyze(&weekly(0.0, Some(0.0)), &LongParams::default());
        assert_eq!(a.verdicts, vec![LongVerdict::Stable]);
    }

    #[test]
    fn ops_down_with_flat_clock_is_same_clock_drop() {
        let a = analyze(&weekly(-1.0, Some(0.0)), &LongParams::default());
        assert!(has(&a, &LongVerdict::SameClockDrop), "{:?}", a.verdicts);
        assert!(!has(&a, &LongVerdict::EfficiencyDrop));
    }

    #[test]
    fn ops_down_with_clock_down_is_clock_drop() {
        let a = analyze(&weekly(-1.5, Some(-1.5)), &LongParams::default());
        assert!(has(&a, &LongVerdict::ClockDrop), "{:?}", a.verdicts);
        assert!(!has(&a, &LongVerdict::SameClockDrop));
    }

    #[test]
    fn efficiency_drop_with_small_clock_drop() {
        // ops -10 % per 4 weeks overall, clock -1.2 % overall: clock fell more than the 1 % tolerance.
        let a = analyze(&weekly(-2.5, Some(-0.3)), &LongParams::default());
        assert!(has(&a, &LongVerdict::ClockDrop), "{:?}", a.verdicts);
        assert!(has(&a, &LongVerdict::EfficiencyDrop), "{:?}", a.verdicts);
    }

    #[test]
    fn short_span() {
        let pts: Vec<Point> = (0..4).map(|i| pt(i, i as f64 * 0.1, 1000.0, Some(5000.0))).collect();
        let a = analyze(&pts, &LongParams::default());
        assert!(matches!(a.verdicts.as_slice(), [LongVerdict::ShortSpan { .. }]), "{:?}", a.verdicts);
    }

    #[test]
    fn exactly_linear_does_not_panic() {
        let down: Vec<Point> = (0..5).map(|i| pt(i, i as f64 * 7.0, 1000.0 - 20.0 * i as f64, None)).collect();
        let a = analyze(&down, &LongParams::default());
        assert_eq!(a.ops.verdict, Some(DriftVerdict::Down));
        assert_eq!(a.verdicts, vec![LongVerdict::ClockUnknownDrop]);
        let up: Vec<Point> = (0..5).map(|i| pt(i, i as f64 * 7.0, 1000.0 + 20.0 * i as f64, None)).collect();
        let a = analyze(&up, &LongParams::default());
        assert_eq!(a.ops.verdict, Some(DriftVerdict::Up));
        assert_eq!(a.verdicts, vec![LongVerdict::Improved]);
    }

    #[test]
    fn no_clock_is_unknown_drop() {
        let a = analyze(&weekly(-1.0, None), &LongParams::default());
        assert_eq!(a.verdicts, vec![LongVerdict::ClockUnknownDrop]);
        assert_eq!(a.clock.n, 0);
        assert!(a.clock.verdict.is_none());
    }

    #[test]
    fn stretch_rising() {
        let pts: Vec<Point> = (0..5)
            .map(|i| {
                let mut p = pt(i, i as f64 * 7.0, 1000.0 + NOISE[i], Some(5000.0));
                p.stretch_pct = Some(0.2 + 0.45 * i as f64 + NOISE[i] * 0.1);
                p
            })
            .collect();
        let a = analyze(&pts, &LongParams::default());
        assert!(has(&a, &LongVerdict::StretchRising), "{:?}", a.verdicts);
    }

    #[test]
    fn two_points_insufficient() {
        let pts = vec![pt(0, 0.0, 1000.0, None), pt(1, 7.0, 900.0, None)];
        let a = analyze(&pts, &LongParams::default());
        assert_eq!(a.verdicts, vec![LongVerdict::Insufficient { n: 2, need: 3 }]);
    }

    #[test]
    fn same_day_points_only_short_span() {
        let pts: Vec<Point> = (0..4).map(|i| pt(i, 0.0, 1000.0 - 50.0 * i as f64, Some(5000.0))).collect();
        let a = analyze(&pts, &LongParams::default());
        assert!(matches!(a.verdicts.as_slice(), [LongVerdict::ShortSpan { .. }]), "{:?}", a.verdicts);
        assert!(a.ops.trend.is_none() && a.clock.trend.is_none());
    }

    #[test]
    fn partial_clock_coverage_is_unknown_drop() {
        let mut pts = weekly(-1.0, Some(0.0));
        pts[0].clock_mhz = None;
        pts[0].ops_per_mhz = None;
        pts[1].clock_mhz = None;
        pts[1].ops_per_mhz = None;
        let a = analyze(&pts, &LongParams::default());
        assert_eq!(a.clock.n, 3);
        assert!(has(&a, &LongVerdict::ClockUnknownDrop), "{:?}", a.verdicts);
        assert!(!has(&a, &LongVerdict::SameClockDrop));
    }

    #[test]
    fn text_is_never_empty() {
        let all = [
            LongVerdict::Insufficient { n: 1, need: 3 },
            LongVerdict::ShortSpan { days: 0.5, need_days: 1.0 },
            LongVerdict::SameClockDrop,
            LongVerdict::ClockDrop,
            LongVerdict::ClockUnknownDrop,
            LongVerdict::EfficiencyDrop,
            LongVerdict::StretchRising,
            LongVerdict::Improved,
            LongVerdict::Stable,
            LongVerdict::Unconfirmed,
            LongVerdict::CoolingDegrading,
            LongVerdict::CoolingImproved,
        ];
        for v in &all {
            assert!(!long_verdict_text(v).is_empty());
        }
    }

    fn tp(i: usize, days: f64, c: f64) -> ThermalPoint {
        ThermalPoint {
            run_id: i as i64,
            days,
            c_per_w: c,
            steady_temp_c: 40.0 + 100.0 * c,
            steady_power_w: Some(120.0),
            time_to_steady_s: Some(200.0),
        }
    }

    fn thermal(days: &[f64], cs: &[f64]) -> Vec<ThermalPoint> {
        days.iter().zip(cs).enumerate().map(|(i, (d, c))| tp(i, *d, *c)).collect()
    }

    #[test]
    fn thermal_rising_is_cooling_degrading() {
        let pts = thermal(&[0.0, 3.0, 6.0, 9.0], &[0.30, 0.33, 0.36, 0.40]);
        let a = analyze_thermal(&pts, &LongParams::default());
        assert_eq!(a.verdicts, vec![LongVerdict::CoolingDegrading], "{:?}", a.c_per_w);
        assert_eq!(a.c_per_w.n, 4);
    }

    #[test]
    fn thermal_flat_with_noise_is_stable() {
        let cs: Vec<f64> = NOISE.iter().map(|n| 0.30 + n * 0.01).collect();
        let pts = thermal(&[0.0, 3.0, 6.0, 9.0, 12.0], &cs);
        let a = analyze_thermal(&pts, &LongParams::default());
        assert_eq!(a.verdicts, vec![LongVerdict::Stable], "{:?}", a.c_per_w);
    }

    #[test]
    fn thermal_falling_is_cooling_improved() {
        let pts = thermal(&[0.0, 3.0, 6.0, 9.0], &[0.40, 0.36, 0.33, 0.30]);
        let a = analyze_thermal(&pts, &LongParams::default());
        assert_eq!(a.verdicts, vec![LongVerdict::CoolingImproved], "{:?}", a.c_per_w);
    }

    #[test]
    fn thermal_two_points_insufficient() {
        let pts = thermal(&[0.0, 9.0], &[0.30, 0.40]);
        let a = analyze_thermal(&pts, &LongParams::default());
        assert_eq!(a.verdicts, vec![LongVerdict::Insufficient { n: 2, need: 3 }]);
        assert_eq!(analyze_thermal(&[], &LongParams::default()).verdicts, vec![LongVerdict::Insufficient { n: 0, need: 3 }]);
    }

    #[test]
    fn thermal_same_day_is_short_span() {
        let pts = thermal(&[0.0, 0.2, 0.5], &[0.30, 0.35, 0.40]);
        let a = analyze_thermal(&pts, &LongParams::default());
        assert!(matches!(a.verdicts.as_slice(), [LongVerdict::ShortSpan { .. }]), "{:?}", a.verdicts);
    }

    #[test]
    fn thermal_rise_below_threshold_is_stable() {
        // +5 % overall is below the 10 % default.
        let pts = thermal(&[0.0, 3.0, 6.0, 9.0], &[0.300, 0.305, 0.310, 0.315]);
        let a = analyze_thermal(&pts, &LongParams::default());
        assert_eq!(a.verdicts, vec![LongVerdict::Stable], "{:?}", a.c_per_w);
    }

    #[test]
    fn analyze_output_is_unchanged_by_cooling_params() {
        let a = analyze(&weekly(-1.0, Some(0.0)), &LongParams { cooling_pct: 99.0, ..LongParams::default() });
        assert!(has(&a, &LongVerdict::SameClockDrop), "{:?}", a.verdicts);
    }

    /// 5 weekly (days, score) points following `10000 * (1 + k*weekly_pct/100)` plus small noise.
    fn scores(weekly_pct: f64, noise: f64) -> Vec<(f64, f64)> {
        (0..5).map(|i| (i as f64 * 7.0, 10_000.0 * (1.0 + i as f64 * weekly_pct / 100.0) + NOISE[i] * noise)).collect()
    }

    #[test]
    fn score_two_points_is_insufficient() {
        let (m, v) = analyze_score(&[(0.0, 10_000.0), (7.0, 9_000.0)], &LongParams::default());
        assert_eq!(v, LongVerdict::Insufficient { n: 2, need: 3 });
        assert_eq!(m.n, 2);
        assert_eq!(analyze_score(&[], &LongParams::default()).1, LongVerdict::Insufficient { n: 0, need: 3 });
    }

    #[test]
    fn score_same_day_is_short_span() {
        let pts = [(0.0, 10_000.0), (0.2, 9_900.0), (0.5, 9_800.0)];
        let (_, v) = analyze_score(&pts, &LongParams::default());
        assert!(matches!(v, LongVerdict::ShortSpan { .. }), "{v:?}");
    }

    #[test]
    fn score_falling_five_percent_is_score_falling() {
        // -5 % overall over 4 weeks (-1.25 % per week).
        let (m, v) = analyze_score(&scores(-1.25, 20.0), &LongParams::default());
        assert_eq!(v, LongVerdict::ScoreFalling, "{m:?}");
        assert_eq!(m.n, 5);
        assert_eq!(long_verdict_text(&v), "score falling");
    }

    #[test]
    fn score_rising_is_improved() {
        let (m, v) = analyze_score(&scores(1.25, 20.0), &LongParams::default());
        assert_eq!(v, LongVerdict::Improved, "{m:?}");
    }

    #[test]
    fn score_flat_is_stable() {
        let (m, v) = analyze_score(&scores(0.0, 20.0), &LongParams::default());
        assert_eq!(v, LongVerdict::Stable, "{m:?}");
    }

    #[test]
    fn score_noisy_small_fall_is_unconfirmed() {
        // -3 % overall under heavy noise: the drop passes the threshold but is not significant.
        let pts: Vec<(f64, f64)> = [10_000.0, 10_450.0, 9_700.0, 10_300.0, 9_700.0]
            .iter()
            .enumerate()
            .map(|(i, y)| (i as f64 * 7.0, *y))
            .collect();
        let (m, v) = analyze_score(&pts, &LongParams::default());
        assert_eq!(m.verdict, Some(DriftVerdict::DownUnconfirmed), "{m:?}");
        assert_eq!(v, LongVerdict::Unconfirmed);
    }
}
