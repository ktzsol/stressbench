//! Pure statistics for comparing benchmark runs: sample statistics, Welch's t-test, label grouping.
#![forbid(unsafe_code)]

use serde::Serialize;

pub mod bench;
pub mod drift;
pub mod fps;
pub mod longitudinal;
mod progression;
pub mod frametime;
pub mod score;
pub mod thermal;
pub mod units;
pub use progression::*;

/// Descriptive statistics of one sample.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SampleStats {
    /// Number of finite values.
    pub n: usize,
    /// Arithmetic mean.
    pub mean: f64,
    /// Sample standard deviation (n-1); 0.0 when n < 2.
    pub stddev: f64,
    /// `stddev / |mean| * 100`; 0.0 when the mean is 0.
    pub cv_pct: f64,
    /// Smallest value.
    pub min: f64,
    /// Largest value.
    pub max: f64,
    /// Half width of the 95% confidence interval of the mean; 0.0 when n < 2.
    pub ci95_half: f64,
    /// `mean - ci95_half`.
    pub ci95_low: f64,
    /// `mean + ci95_half`.
    pub ci95_high: f64,
}

/// Two-sided 95% Student-t critical values for df 1..=30.
const T95: [f64; 30] = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101,
    2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
];

/// Two-sided 95% Student-t critical value (0.975 quantile). `df < 1.0` gives NaN.
/// For `df <= 30` the table value at `floor(df)` is used (conservative); above 30 a Cornish-Fisher expansion.
pub fn t_critical_95(df: f64) -> f64 {
    if df.is_nan() || df < 1.0 {
        return f64::NAN;
    }
    if df <= 30.0 {
        return T95[df.floor() as usize - 1];
    }
    let z: f64 = 1.959_963_984_540_054;
    let z3 = z.powi(3);
    let z5 = z.powi(5);
    z + (z3 + z) / (4.0 * df) + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * df * df)
}

/// One-sided 95% Student-t critical values (= two-sided 90%) for df 1..=30.
const T95_ONE_SIDED: [f64; 30] = [
    6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812, 1.796, 1.782, 1.771, 1.761, 1.753, 1.746, 1.740, 1.734,
    1.729, 1.725, 1.721, 1.717, 1.714, 1.711, 1.708, 1.706, 1.703, 1.701, 1.699, 1.697,
];

/// One-sided 95% Student-t critical value. `df < 1.0` or non-finite gives infinity (nothing is significant).
/// For `df <= 30` the table value at `floor(df)` is used; above 30 a Cornish-Fisher expansion.
pub fn t_critical_one_sided_95(df: f64) -> f64 {
    if !df.is_finite() || df < 1.0 {
        return f64::INFINITY;
    }
    if df <= 30.0 {
        return T95_ONE_SIDED[df.floor() as usize - 1];
    }
    let z: f64 = 1.6449;
    z + (z.powi(3) + z) / (4.0 * df)
}

/// Statistics of the finite values of `xs`; non-finite values are dropped. None if nothing finite remains.
pub fn sample_stats(xs: &[f64]) -> Option<SampleStats> {
    let v: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    let n = v.len();
    let nf = n as f64;
    let mean = v.iter().sum::<f64>() / nf;
    let (stddev, ci95_half) = if n < 2 {
        (0.0, 0.0)
    } else {
        let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (nf - 1.0);
        let sd = var.sqrt();
        (sd, t_critical_95(nf - 1.0) * sd / nf.sqrt())
    };
    let cv_pct = if mean == 0.0 { 0.0 } else { stddev / mean.abs() * 100.0 };
    Some(SampleStats {
        n,
        mean,
        stddev,
        cv_pct,
        min: v.iter().copied().fold(f64::INFINITY, f64::min),
        max: v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ci95_half,
        ci95_low: mean - ci95_half,
        ci95_high: mean + ci95_half,
    })
}

/// Result of Welch's two-sample t-test of `b` against baseline `a`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Welch {
    /// `b.mean - a.mean`.
    pub diff: f64,
    /// `diff / |a.mean| * 100`; NaN when `a.mean == 0`.
    pub diff_pct: f64,
    /// t statistic.
    pub t: f64,
    /// Welch-Satterthwaite degrees of freedom.
    pub df: f64,
    /// True when the difference is significant at the two-sided 95% level.
    pub significant_95: bool,
}

/// Welch's t-test of `b` vs `a`. None if either side has fewer than 2 samples.
/// With zero variance on both sides, t is ±INF (or 0 when the means are equal) and significance is `diff != 0`.
pub fn welch(a: &SampleStats, b: &SampleStats) -> Option<Welch> {
    if a.n < 2 || b.n < 2 {
        return None;
    }
    let diff = b.mean - a.mean;
    let diff_pct = if a.mean == 0.0 { f64::NAN } else { diff / a.mean.abs() * 100.0 };
    if a.stddev == 0.0 && b.stddev == 0.0 {
        let t = if diff == 0.0 { 0.0 } else { f64::INFINITY.copysign(diff) };
        return Some(Welch { diff, diff_pct, t, df: (a.n + b.n - 2) as f64, significant_95: diff != 0.0 });
    }
    let (na, nb) = (a.n as f64, b.n as f64);
    let sa = a.stddev.powi(2) / na;
    let sb = b.stddev.powi(2) / nb;
    let t = diff / (sa + sb).sqrt();
    let df = (sa + sb).powi(2) / (sa * sa / (na - 1.0) + sb * sb / (nb - 1.0));
    Some(Welch { diff, diff_pct, t, df, significant_95: t.abs() > t_critical_95(df.max(1.0)) })
}

/// One configuration: runs sharing a label, or one unlabelled run on its own.
#[derive(Debug, Clone, Serialize)]
pub struct ConfigGroup {
    /// Shared label (None = unlabelled; a legacy blank label is kept as stored).
    pub label: Option<String>,
    /// Display name: the label, or `#<run id>` for an unlabelled run.
    pub name: String,
    /// Runs in the group, in input order.
    pub run_ids: Vec<i64>,
    /// Per-repeat ops/s pooled across the runs, in run order.
    pub samples: Vec<f64>,
    /// Statistics of `samples` (None when there are none).
    pub stats: Option<SampleStats>,
}

/// True when a stored label does not name a group: absent, or blank after trimming (legacy `""`/`"  "`).
pub fn is_unlabelled(label: Option<&str>) -> bool {
    label.is_none_or(|l| l.trim().is_empty())
}

/// Display name of a compare group / regression series: the label, or `#<run id>` for an unlabelled run.
pub fn group_name(label: Option<&str>, run_id: i64) -> String {
    match label {
        Some(l) if !is_unlabelled(Some(l)) => l.to_string(),
        _ => format!("#{run_id}"),
    }
}

/// Groups `(run_id, label, per-repeat samples)` by label, in order of first appearance of each label. An unlabelled
/// run (see [`is_unlabelled`]) never merges with another: it is always its own group named `#<run id>`.
pub fn group_by_label(runs: &[(i64, Option<String>, Vec<f64>)]) -> Vec<ConfigGroup> {
    let mut out: Vec<ConfigGroup> = Vec::new();
    for (id, label, samples) in runs {
        let i = match (!is_unlabelled(label.as_deref())).then(|| out.iter().position(|g| g.label == *label)).flatten() {
            Some(i) => i,
            None => {
                out.push(ConfigGroup {
                    label: label.clone(),
                    name: group_name(label.as_deref(), *id),
                    run_ids: Vec::new(),
                    samples: Vec::new(),
                    stats: None,
                });
                out.len() - 1
            }
        };
        out[i].run_ids.push(*id);
        out[i].samples.extend_from_slice(samples);
    }
    for g in &mut out {
        g.stats = sample_stats(&g.samples);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_sample() {
        let s = sample_stats(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        assert_eq!(s.n, 5);
        assert_eq!(s.mean, 3.0);
        assert!((s.stddev - 1.581_138_8).abs() < 1e-4);
        assert!((s.ci95_half - 1.96293).abs() < 1e-4);
        assert_eq!((s.min, s.max), (1.0, 5.0));
        assert!((s.cv_pct - 1.581_138_8 / 3.0 * 100.0).abs() < 1e-4);
        assert_eq!(s.ci95_low, s.mean - s.ci95_half);
        assert_eq!(s.ci95_high, s.mean + s.ci95_half);
    }

    #[test]
    fn single_sample() {
        let s = sample_stats(&[7.0]).unwrap();
        assert_eq!((s.n, s.stddev, s.ci95_half, s.cv_pct), (1, 0.0, 0.0, 0.0));
        assert_eq!((s.ci95_low, s.ci95_high), (7.0, 7.0));
    }

    #[test]
    fn empty_and_nan() {
        assert!(sample_stats(&[]).is_none());
        assert!(sample_stats(&[f64::NAN, f64::INFINITY]).is_none());
        let s = sample_stats(&[1.0, f64::NAN, 3.0]).unwrap();
        assert_eq!((s.n, s.mean), (2, 2.0));
    }

    #[test]
    fn zero_mean_cv() {
        let s = sample_stats(&[-1.0, 1.0]).unwrap();
        assert_eq!(s.cv_pct, 0.0);
    }

    #[test]
    fn t_one_sided_values() {
        assert_eq!(t_critical_one_sided_95(3.0), 2.353);
        assert_eq!(t_critical_one_sided_95(30.0), 1.697);
        assert!((t_critical_one_sided_95(1000.0) - 1.645).abs() < 0.01);
        assert!(t_critical_one_sided_95(0.5).is_infinite());
        assert!(t_critical_one_sided_95(f64::NAN).is_infinite());
    }

    #[test]
    fn t_values() {
        assert_eq!(t_critical_95(1.0), 12.706);
        assert_eq!(t_critical_95(30.0), 2.042);
        assert!((t_critical_95(31.0) - 2.040).abs() < 0.002);
        assert!((t_critical_95(1000.0) - 1.962).abs() < 0.001);
        assert!(t_critical_95(0.5).is_nan());
        assert!(t_critical_95(f64::NAN).is_nan());
    }

    #[test]
    fn welch_cases() {
        let a = sample_stats(&[100.0, 101.0, 99.0, 100.5, 99.5]).unwrap();
        let b = sample_stats(&[110.0, 111.0, 109.0, 110.5, 109.5]).unwrap();
        let w = welch(&a, &b).unwrap();
        assert!(w.significant_95);
        assert!((w.diff - 10.0).abs() < 1e-9);
        assert!((w.diff_pct - 10.0).abs() < 1e-9);
        assert!(!welch(&a, &a).unwrap().significant_95);
        let z1 = sample_stats(&[5.0, 5.0, 5.0]).unwrap();
        let z2 = sample_stats(&[5.0, 5.0]).unwrap();
        let z3 = sample_stats(&[6.0, 6.0]).unwrap();
        assert!(!welch(&z1, &z2).unwrap().significant_95);
        let w = welch(&z1, &z3).unwrap();
        assert!(w.significant_95 && w.t.is_infinite());
        assert_eq!(w.df, 3.0);
        let one = sample_stats(&[1.0]).unwrap();
        assert!(welch(&one, &a).is_none());
        assert!(welch(&a, &one).is_none());
    }

    #[test]
    fn grouping() {
        let runs = vec![
            (1, Some("b".to_string()), vec![1.0, 2.0]),
            (2, None, vec![3.0]),
            (3, Some("b".to_string()), vec![4.0]),
            (4, None, vec![]),
            (5, Some("c".to_string()), vec![]),
        ];
        let g = group_by_label(&runs);
        assert_eq!(g.len(), 4);
        assert_eq!(g[0].label.as_deref(), Some("b"));
        assert_eq!(g[0].name, "b");
        assert_eq!(g[0].run_ids, vec![1, 3]);
        assert_eq!(g[0].samples, vec![1.0, 2.0, 4.0]);
        // Unlabelled runs are never pooled: each is its own group named by its run number.
        assert_eq!((g[1].label.clone(), g[1].name.as_str(), g[1].run_ids.clone()), (None, "#2", vec![2]));
        assert_eq!((g[2].label.clone(), g[2].name.as_str(), g[2].run_ids.clone()), (None, "#4", vec![4]));
        assert_eq!(g[3].name, "c");
        assert!(g[3].stats.is_none());
        assert!(g[0].stats.is_some());
    }

    #[test]
    fn unlabelled_and_blank_never_merge() {
        let runs = vec![
            (7, None, vec![1.0]),
            (8, Some(String::new()), vec![2.0]),
            (9, Some("  ".to_string()), vec![3.0]),
            (10, None, vec![4.0]),
            (11, Some("#5".to_string()), vec![5.0]),
            (12, Some("#5".to_string()), vec![6.0]),
        ];
        let g = group_by_label(&runs);
        let names: Vec<&str> = g.iter().map(|g| g.name.as_str()).collect();
        assert_eq!(names, ["#7", "#8", "#9", "#10", "#5"]);
        // The raw stored label is kept; a legacy blank is not turned into None.
        assert_eq!(g[1].label.as_deref(), Some(""));
        assert_eq!(g[2].label.as_deref(), Some("  "));
        assert_eq!(g[4].run_ids, vec![11, 12]);
    }

    #[test]
    fn names() {
        assert_eq!(group_name(Some("stock"), 3), "stock");
        assert_eq!(group_name(None, 12), "#12");
        assert_eq!(group_name(Some(" "), 12), "#12");
        assert_eq!(group_name(Some("#5"), 12), "#5");
    }
}
