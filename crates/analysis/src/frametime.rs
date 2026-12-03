//! Frame-time statistics from a log-bucket histogram.
use serde::{Deserialize, Serialize};

/// One histogram bucket: frames with lo_ms <= t < hi_ms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bucket {
    pub lo_ms: f64,
    pub hi_ms: f64,
    pub count: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameTimeParams {
    /// A frame slower than stutter_factor × median is a stutter frame. Default 2.0.
    pub stutter_factor: f64,
    /// Data is resolvable iff p1 >= resolvable_ratio × p50. Default 0.5.
    pub resolvable_ratio: f64,
}

impl Default for FrameTimeParams {
    fn default() -> Self {
        Self { stutter_factor: 2.0, resolvable_ratio: 0.5 }
    }
}

/// If this gains f64 fields, extend store `derived_is_finite`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrameTimeStats {
    pub frames: u64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub mean_ms: f64,
    pub p1_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    /// 1000 / mean_ms.
    pub avg_fps: f64,
    /// 1000 / (mean of the slowest ceil(1% of frames) frames).
    pub low_1pct_fps: f64,
    /// stutter_factor × p50_ms.
    pub stutter_threshold_ms: f64,
    /// Frames in buckets whose lo_ms >= stutter_threshold_ms (conservative to one bucket).
    pub stutter_frames: u64,
    /// p1_ms >= resolvable_ratio × p50_ms.
    pub resolvable: bool,
}

/// The buckets with frames in them when the input is valid (see `analyze`), else None.
fn validated(buckets: &[Bucket], min_ms: f64, max_ms: f64) -> Option<Vec<Bucket>> {
    let ok = |v: f64| v.is_finite() && v >= 0.0;
    if !ok(min_ms) || !ok(max_ms) || min_ms > max_ms {
        return None;
    }
    let used: Vec<Bucket> = buckets.iter().copied().filter(|b| b.count > 0).collect();
    if used.is_empty() {
        return None;
    }
    if used.iter().any(|b| !ok(b.lo_ms) || !ok(b.hi_ms) || b.hi_ms < b.lo_ms) {
        return None;
    }
    if used.windows(2).any(|w| w[1].lo_ms <= w[0].lo_ms) {
        return None;
    }
    Some(used)
}

/// Representative frame time of a bucket: geometric centre clamped to the exact extremes.
fn rep(b: &Bucket, min_ms: f64, max_ms: f64) -> f64 {
    (b.lo_ms * b.hi_ms).sqrt().clamp(min_ms, max_ms)
}

fn total(used: &[Bucket]) -> u64 {
    used.iter().fold(0u64, |a, b| a.saturating_add(b.count))
}

fn percentile_of(used: &[Bucket], min_ms: f64, max_ms: f64, num: u64, den: u64) -> Option<f64> {
    if den == 0 || num == 0 || num > den {
        return None;
    }
    let n = total(used);
    let k = ((u128::from(num) * u128::from(n) + u128::from(den) - 1) / u128::from(den)).clamp(1, u128::from(n)) as u64;
    let mut cum = 0u64;
    for b in used {
        cum = cum.saturating_add(b.count);
        if cum >= k {
            return Some(rep(b, min_ms, max_ms));
        }
    }
    None
}

/// Nearest-rank percentile p = num/den (0 < num <= den): rank k = ceil(num × N / den) computed in INTEGER
/// arithmetic (u128: (num×N + den−1) / den), clamped to 1..=N over the cumulative counts; the value is rep(bucket
/// holding rank k). None when den == 0, num == 0, num > den, the buckets are invalid (see analyze) or hold no frame.
pub fn percentile(buckets: &[Bucket], min_ms: f64, max_ms: f64, num: u64, den: u64) -> Option<f64> {
    percentile_of(&validated(buckets, min_ms, max_ms)?, min_ms, max_ms, num, den)
}

/// None when: no bucket has count > 0; any lo_ms/hi_ms/min_ms/max_ms is non-finite or < 0; hi_ms < lo_ms; buckets
/// with count > 0 are not in strictly ascending lo_ms order; min_ms > max_ms; or mean_ms <= 0 (avg_fps would not be
/// finite). Buckets with count 0 are ignored.
pub fn analyze(buckets: &[Bucket], min_ms: f64, max_ms: f64, params: &FrameTimeParams) -> Option<FrameTimeStats> {
    let used = validated(buckets, min_ms, max_ms)?;
    let n = total(&used);
    let mean_ms = used.iter().map(|b| b.count as f64 * rep(b, min_ms, max_ms)).sum::<f64>() / n as f64;
    if mean_ms.is_nan() || mean_ms <= 0.0 {
        return None;
    }
    let pct = |num: u64, den: u64| percentile_of(&used, min_ms, max_ms, num, den);
    let (p1_ms, p50_ms, p95_ms, p99_ms) = (pct(1, 100)?, pct(1, 2)?, pct(95, 100)?, pct(99, 100)?);

    // Mean of the slowest ceil(1%) frames, from the highest bucket downwards.
    let mut left = ((u128::from(n) + 99) / 100).max(1) as u64;
    let want = left;
    let mut sum = 0.0;
    for b in used.iter().rev() {
        let take = left.min(b.count);
        sum += take as f64 * rep(b, min_ms, max_ms);
        left -= take;
        if left == 0 {
            break;
        }
    }
    let slow_mean = sum / want as f64;
    if slow_mean.is_nan() || slow_mean <= 0.0 {
        return None;
    }

    let stutter_threshold_ms = params.stutter_factor * p50_ms;
    let stutter_frames =
        used.iter().filter(|b| b.lo_ms >= stutter_threshold_ms).fold(0u64, |a, b| a.saturating_add(b.count));
    let stats = FrameTimeStats {
        frames: n,
        min_ms,
        max_ms,
        mean_ms,
        p1_ms,
        p50_ms,
        p95_ms,
        p99_ms,
        avg_fps: 1000.0 / mean_ms,
        low_1pct_fps: 1000.0 / slow_mean,
        stutter_threshold_ms,
        stutter_frames,
        resolvable: p1_ms >= params.resolvable_ratio * p50_ms,
    };
    let floats = [
        stats.min_ms,
        stats.max_ms,
        stats.mean_ms,
        stats.p1_ms,
        stats.p50_ms,
        stats.p95_ms,
        stats.p99_ms,
        stats.avg_fps,
        stats.low_1pct_fps,
        stats.stutter_threshold_ms,
    ];
    floats.iter().all(|v| v.is_finite()).then_some(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(lo: f64, count: u64) -> Bucket {
        Bucket { lo_ms: lo, hi_ms: lo * 1.1, count }
    }

    /// Three buckets at 1, 2 and 4 ms with the given counts.
    fn three(a: u64, bb: u64, c: u64) -> Vec<Bucket> {
        vec![b(1.0, a), b(2.0, bb), b(4.0, c)]
    }

    fn rep_of(x: &Bucket) -> f64 {
        (x.lo_ms * x.hi_ms).sqrt()
    }

    #[test]
    fn single_bucket_is_clamped_and_resolvable() {
        let s = analyze(&[b(1.0, 10)], 1.05, 1.06, &FrameTimeParams::default()).unwrap();
        assert_eq!(s.frames, 10);
        for v in [s.p1_ms, s.p50_ms, s.p95_ms, s.p99_ms, s.mean_ms] {
            assert_eq!(v, 1.05);
        }
        assert!((s.avg_fps - 1000.0 / 1.05).abs() < 1e-9);
        assert!((s.low_1pct_fps - 1000.0 / 1.05).abs() < 1e-9);
        assert!(s.resolvable);
        assert_eq!(s.stutter_frames, 0);
        assert_eq!((s.min_ms, s.max_ms), (1.05, 1.06));
    }

    #[test]
    fn percentile_is_nearest_rank() {
        let h = three(90, 9, 1);
        let r = |i: usize| rep_of(&h[i]);
        assert_eq!(percentile(&h, 0.0, 10.0, 1, 2), Some(r(0)));
        assert_eq!(percentile(&h, 0.0, 10.0, 95, 100), Some(r(1)));
        assert_eq!(percentile(&h, 0.0, 10.0, 99, 100), Some(r(1)));
        assert_eq!(percentile(&h, 0.0, 10.0, 1, 1), Some(r(2)));
        // Exact integer ranks: p95 of 95/4/1 is rank 95 = still the first bucket.
        let h = three(95, 4, 1);
        assert_eq!(percentile(&h, 0.0, 10.0, 95, 100), Some(rep_of(&h[0])));
        // p99 of 297/3 frames is rank 297 = the first bucket.
        let h = vec![b(1.0, 297), b(2.0, 3)];
        assert_eq!(percentile(&h, 0.0, 10.0, 99, 100), Some(rep_of(&h[0])));
        let h = three(90, 9, 1);
        assert_eq!(percentile(&h, 0.0, 10.0, 0, 1), None);
        assert_eq!(percentile(&h, 0.0, 10.0, 2, 1), None);
        assert_eq!(percentile(&h, 0.0, 10.0, 1, 0), None);
        assert_eq!(percentile(&[], 0.0, 10.0, 1, 2), None);
    }

    #[test]
    fn slowest_one_percent_takes_a_partial_bucket() {
        // N = 250 -> n = 3: the two frames of the top bucket and one of the middle one.
        let h = three(247, 1, 2);
        let s = analyze(&h, 0.0, 10.0, &FrameTimeParams::default()).unwrap();
        let mean = (2.0 * rep_of(&h[2]) + rep_of(&h[1])) / 3.0;
        assert!((s.low_1pct_fps - 1000.0 / mean).abs() < 1e-9, "{} vs {}", s.low_1pct_fps, 1000.0 / mean);
    }

    #[test]
    fn stutter_counts_buckets_from_twice_the_median() {
        let h = vec![b(1.0, 60), b(1.9, 30), b(2.2, 10)];
        let s = analyze(&h, 0.0, 10.0, &FrameTimeParams::default()).unwrap();
        assert_eq!(s.p50_ms, rep_of(&h[0]));
        assert_eq!(s.stutter_threshold_ms, 2.0 * rep_of(&h[0]));
        // 1.9 < 2.1 is below the threshold; 2.2 >= 2.1 is over it.
        assert_eq!(s.stutter_frames, 10);
    }

    #[test]
    fn fast_outliers_make_it_unresolvable() {
        let h = vec![b(0.1, 20), b(1.0, 980)];
        let s = analyze(&h, 0.0, 10.0, &FrameTimeParams::default()).unwrap();
        assert!(!s.resolvable, "p1 {} p50 {}", s.p1_ms, s.p50_ms);
        // 5 of 1000 are below 1%: still resolvable.
        let h = vec![b(0.1, 5), b(1.0, 995)];
        assert!(analyze(&h, 0.0, 10.0, &FrameTimeParams::default()).unwrap().resolvable);
    }

    #[test]
    fn invalid_input_is_none() {
        let p = FrameTimeParams::default();
        assert!(analyze(&[], 0.0, 1.0, &p).is_none());
        assert!(analyze(&[b(1.0, 0)], 0.0, 2.0, &p).is_none());
        assert!(analyze(&[b(2.0, 1), b(1.0, 1)], 0.0, 4.0, &p).is_none());
        assert!(analyze(&[b(1.0, 1), b(1.0, 1)], 0.0, 4.0, &p).is_none());
        assert!(analyze(&[Bucket { lo_ms: f64::NAN, hi_ms: 2.0, count: 1 }], 0.0, 4.0, &p).is_none());
        assert!(analyze(&[Bucket { lo_ms: 2.0, hi_ms: 1.0, count: 1 }], 0.0, 4.0, &p).is_none());
        assert!(analyze(&[b(1.0, 1)], 3.0, 2.0, &p).is_none());
        assert!(analyze(&[b(1.0, 1)], f64::NAN, 2.0, &p).is_none());
        assert!(analyze(&[b(1.0, 1)], 0.0, f64::INFINITY, &p).is_none());
        assert!(analyze(&[b(1.0, 1)], -1.0, 2.0, &p).is_none());
        // All frames at 0 ms: the mean is 0.
        assert!(analyze(&[Bucket { lo_ms: 0.0, hi_ms: 0.001, count: 5 }], 0.0, 0.0, &p).is_none());
        // Empty buckets between non-empty ones are ignored.
        assert!(analyze(&[b(1.0, 1), b(0.5, 0), b(2.0, 1)], 0.0, 4.0, &p).is_some());
    }
}
