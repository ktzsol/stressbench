//! Linear trend of a series (throughput or clock over the repeats of one run) and its drift verdict.

use crate::t_critical_one_sided_95;

/// Least-squares line through `(x, y)` points.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct Trend {
    /// Number of points used.
    pub n: usize,
    /// y units per x unit.
    pub slope: f64,
    /// `slope / mean(y) * 100`.
    pub slope_pct_per_step: f64,
    /// `(fit(x_max) - fit(x_min)) / fit(x_min) * 100`.
    pub total_pct: f64,
    /// `slope / se(slope)`; ±inf if the residuals are exactly 0 and slope != 0; 0 if slope == 0.
    pub t: f64,
    /// `n - 2`.
    pub df: f64,
}

/// Verdict on a throughput trend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DriftVerdict {
    /// `total_pct <= -drop_pct` and significant.
    Down,
    /// `total_pct <= -drop_pct` but not significant.
    DownUnconfirmed,
    /// `total_pct >= drop_pct` and significant.
    Up,
    /// `total_pct >= drop_pct` but not significant.
    UpUnconfirmed,
    /// `|total_pct| < drop_pct`.
    Stable,
}

impl DriftVerdict {
    /// Stable machine-readable name.
    pub fn key(self) -> &'static str {
        match self {
            DriftVerdict::Down => "down",
            DriftVerdict::DownUnconfirmed => "down_unconfirmed",
            DriftVerdict::Up => "up",
            DriftVerdict::UpUnconfirmed => "up_unconfirmed",
            DriftVerdict::Stable => "stable",
        }
    }
}

/// Thresholds of the drift analysis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriftParams {
    /// Minimum total change over the fitted range (percent) to count as drift.
    pub drop_pct: f64,
    /// Effective-clock fall (percent) above which a throughput drop is attributed to the clock.
    pub clock_tol_pct: f64,
    /// Minimum number of points (never below 3).
    pub min_points: usize,
}

impl Default for DriftParams {
    fn default() -> Self {
        DriftParams { drop_pct: 2.0, clock_tol_pct: 1.0, min_points: 3 }
    }
}

/// Least-squares trend of the finite points. None when fewer than `max(3, min_points)` finite points, Sxx == 0,
/// mean(y) == 0, or fit(x_min) <= 0.
pub fn trend(points: &[(f64, f64)], params: &DriftParams) -> Option<Trend> {
    let pts: Vec<(f64, f64)> = points.iter().copied().filter(|(x, y)| x.is_finite() && y.is_finite()).collect();
    let n = pts.len();
    if n < params.min_points.max(3) {
        return None;
    }
    let nf = n as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / nf;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / nf;
    let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    if sxx == 0.0 || my == 0.0 {
        return None;
    }
    let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let slope = sxy / sxx;
    let b = my - slope * mx;
    let x_min = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let x_max = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    let fit_min = b + slope * x_min;
    let fit_max = b + slope * x_max;
    if fit_min <= 0.0 {
        return None;
    }
    let ssr: f64 = pts.iter().map(|p| (p.1 - (b + slope * p.0)).powi(2)).sum();
    let df = nf - 2.0;
    let s2 = ssr / df;
    let t = if s2 <= 1e-300 {
        if slope == 0.0 {
            0.0
        } else if slope > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    } else {
        slope / (s2 / sxx).sqrt()
    };
    Some(Trend {
        n,
        slope,
        slope_pct_per_step: slope / my * 100.0,
        total_pct: (fit_max - fit_min) / fit_min * 100.0,
        t,
        df,
    })
}

/// Classify a trend: the size check comes first, then one-sided significance.
pub fn classify(t: &Trend, params: &DriftParams) -> DriftVerdict {
    let crit = t_critical_one_sided_95(t.df);
    if t.total_pct <= -params.drop_pct {
        if t.t < -crit { DriftVerdict::Down } else { DriftVerdict::DownUnconfirmed }
    } else if t.total_pct >= params.drop_pct {
        if t.t > crit { DriftVerdict::Up } else { DriftVerdict::UpUnconfirmed }
    } else {
        DriftVerdict::Stable
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pts(ys: &[f64]) -> Vec<(f64, f64)> {
        ys.iter().enumerate().map(|(i, y)| (i as f64, *y)).collect()
    }

    fn verdict(ys: &[f64]) -> (Trend, DriftVerdict) {
        let p = DriftParams::default();
        let t = trend(&pts(ys), &p).unwrap();
        (t, classify(&t, &p))
    }

    #[test]
    fn heat_soak_is_down() {
        let (t, v) = verdict(&[100.0, 97.0, 96.0, 95.7, 95.6]);
        assert!((t.slope + 1.01).abs() < 0.01, "{}", t.slope);
        assert!((t.t + 3.02).abs() < 0.05, "{}", t.t);
        assert!((t.total_pct + 4.1).abs() < 0.2, "{}", t.total_pct);
        assert_eq!(v, DriftVerdict::Down);
    }

    #[test]
    fn perfect_line_is_down_with_infinite_t() {
        let (t, v) = verdict(&[100.0, 98.0, 96.0, 94.0, 92.0]);
        assert_eq!(t.t, f64::NEG_INFINITY);
        assert_eq!(v, DriftVerdict::Down);
    }

    #[test]
    fn flat_noisy_is_stable() {
        assert_eq!(verdict(&[100.0, 101.0, 99.0, 100.0, 101.0, 99.0]).1, DriftVerdict::Stable);
    }

    #[test]
    fn three_points_unconfirmed() {
        let (t, v) = verdict(&[100.0, 95.0, 96.0]);
        assert!((t.t + 1.15).abs() < 0.05, "{}", t.t);
        assert!((t.total_pct + 4.0).abs() < 0.3, "{}", t.total_pct);
        assert_eq!(v, DriftVerdict::DownUnconfirmed);
    }

    #[test]
    fn rising_significant_is_up() {
        assert_eq!(verdict(&[100.0, 102.0, 104.0, 106.0, 108.0]).1, DriftVerdict::Up);
    }

    #[test]
    fn rising_noisy_is_unconfirmed() {
        assert_eq!(verdict(&[100.0, 108.0, 99.0, 109.0, 104.0]).1, DriftVerdict::UpUnconfirmed);
    }

    #[test]
    fn tiny_significant_drop_is_stable() {
        assert_eq!(verdict(&[100.0, 99.75, 99.5, 99.25, 99.0]).1, DriftVerdict::Stable);
    }

    #[test]
    fn degenerate_inputs_are_none() {
        let p = DriftParams::default();
        assert!(trend(&pts(&[100.0, 90.0]), &p).is_none());
        assert!(trend(&[(1.0, 1.0), (1.0, 2.0), (1.0, 3.0)], &p).is_none());
        assert!(trend(&pts(&[1.0, 0.0, -1.0]), &p).is_none());
    }

    #[test]
    fn x_gaps_are_used_as_given() {
        let p = DriftParams::default();
        let t = trend(&[(0.0, 100.0), (1.0, 98.0), (3.0, 94.0), (4.0, 92.0)], &p).unwrap();
        assert!((t.slope + 2.0).abs() < 1e-9);
        assert!((t.total_pct + 8.0).abs() < 1e-9);
    }

    #[test]
    fn non_finite_is_filtered() {
        let p = DriftParams::default();
        assert!(trend(&pts(&[100.0, f64::NAN, 98.0]), &p).is_none());
        let t = trend(&pts(&[100.0, f64::NAN, 98.0, 96.0]), &p).unwrap();
        assert_eq!(t.n, 3);
    }

    #[test]
    fn keys() {
        assert_eq!(DriftVerdict::DownUnconfirmed.key(), "down_unconfirmed");
        assert_eq!(DriftVerdict::Stable.key(), "stable");
    }
}
