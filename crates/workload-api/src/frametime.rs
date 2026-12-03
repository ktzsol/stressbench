//! Frame-time histogram carried in `IterationResult::extra` (M10f): exact min/max plus sparse log buckets.
//!
//! The scheme is a cross-crate contract: workloads encode it per iteration, the store decodes and merges it later;
//! analysis stays independent of this crate.

use crate::Metric;
use std::collections::BTreeMap;

/// Buckets per factor-of-two of frame time.
pub const BUCKETS_PER_OCTAVE: u32 = 8;
/// Lower bound of bucket 0 in ns (1 us); shorter frames count in bucket 0.
pub const BASE_NS: f64 = 1000.0;
/// Last bucket (upper bound 1 us * 2^24, about 16.8 s); longer frames count in it.
pub const MAX_BUCKET: u32 = 191;
/// Metric name of bucket i = HIST_PREFIX + i in decimal without padding ("ft_hist_79"), unit "count".
pub const HIST_PREFIX: &str = "ft_hist_";
/// Exact fastest frame, unit "ms".
pub const MIN_METRIC: &str = "ft_min_ms";
/// Exact slowest frame, unit "ms".
pub const MAX_METRIC: &str = "ft_max_ms";
/// GPU time of the batch's first frame (ms): it follows the submit gap and (raster) the colour clear, so a consumer
/// can analyse with and without it. It is ALSO counted in the HIST_PREFIX buckets.
pub const FIRST_METRIC: &str = "ft_first_ms";

/// floor(BUCKETS_PER_OCTAVE * log2(ns / BASE_NS)) clamped to 0..=MAX_BUCKET; ns <= BASE_NS -> 0. Caller passes finite
/// ns >= 0 only.
pub fn bucket_of(ns: f64) -> u32 {
    // NaN (incomparable) also maps to bucket 0.
    if ns.is_nan() || ns <= BASE_NS {
        return 0;
    }
    let b = (BUCKETS_PER_OCTAVE as f64 * (ns / BASE_NS).log2()).floor();
    // Float -> int casts saturate, so +inf and huge values land on MAX_BUCKET.
    (b as u32).min(MAX_BUCKET)
}

/// (lower, upper) ns of bucket i: BASE_NS * 2^(i/8), BASE_NS * 2^((i+1)/8). i > MAX_BUCKET is clamped.
pub fn bucket_bounds_ns(i: u32) -> (f64, f64) {
    let i = i.min(MAX_BUCKET);
    let per = BUCKETS_PER_OCTAVE as f64;
    (BASE_NS * (i as f64 / per).exp2(), BASE_NS * ((i + 1) as f64 / per).exp2())
}

fn usable(ns: f64) -> bool {
    ns.is_finite() && ns >= 0.0
}

/// Metrics of one iteration's frame times (ns): empty when no value is finite and >= 0 (others are skipped); else
/// [MIN_METRIC, MAX_METRIC (both ms over the kept values), FIRST_METRIC (ms of frame_ns[0], only if that value is
/// finite and >= 0), then one HIST_PREFIX metric per non-empty bucket in ascending index order, value = count].
pub fn encode(frame_ns: &[f64]) -> Vec<Metric> {
    let mut buckets: BTreeMap<u32, u64> = BTreeMap::new();
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &ns in frame_ns.iter().filter(|&&v| usable(v)) {
        min = min.min(ns);
        max = max.max(ns);
        *buckets.entry(bucket_of(ns)).or_insert(0) += 1;
    }
    if buckets.is_empty() {
        return Vec::new();
    }
    let metric = |name: String, unit: &str, value: f64| Metric { name, unit: unit.to_string(), value };
    let mut out = vec![metric(MIN_METRIC.into(), "ms", min / 1e6), metric(MAX_METRIC.into(), "ms", max / 1e6)];
    if let Some(&first) = frame_ns.first().filter(|&&v| usable(v)) {
        out.push(metric(FIRST_METRIC.into(), "ms", first / 1e6));
    }
    for (i, n) in buckets {
        out.push(metric(format!("{HIST_PREFIX}{i}"), "count", n as f64));
    }
    out
}

/// Merged frame-time histogram of one or more iterations.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FrameHist {
    /// bucket index -> frames.
    pub buckets: BTreeMap<u32, u64>,
    /// Exact over the merged iterations (ms).
    pub min_ms: f64,
    pub max_ms: f64,
    /// Sum of bucket counts.
    pub frames: u64,
    /// bucket_of(first frame) -> iterations (one entry per decoded iteration that had a finite FIRST_METRIC >= 0).
    pub first: BTreeMap<u32, u64>,
}

fn finite_metric(extra: &[Metric], name: &str) -> Option<f64> {
    extra.iter().find(|m| m.name == name && m.value.is_finite()).map(|m| m.value)
}

/// Histogram from one iteration's metrics; None when it has no valid HIST_PREFIX metric. A HIST_PREFIX metric is
/// valid when its suffix parses as u32 <= MAX_BUCKET and its value is finite, >= 1 and integral; invalid ones are
/// ignored; repeated indices add up. min_ms/max_ms come from MIN_METRIC/MAX_METRIC when finite, else from the lower
/// bound of the lowest / upper bound of the highest non-empty bucket (in ms). FIRST_METRIC (finite, >= 0) ->
/// first = {bucket_of(ms * 1e6): 1}, else first empty.
pub fn decode(extra: &[Metric]) -> Option<FrameHist> {
    let mut h = FrameHist::default();
    for m in extra {
        let Some(suffix) = m.name.strip_prefix(HIST_PREFIX) else { continue };
        let Ok(i) = suffix.parse::<u32>() else { continue };
        if i > MAX_BUCKET || !m.value.is_finite() || m.value < 1.0 || m.value.fract() != 0.0 {
            continue;
        }
        // Saturating float -> int cast; sums saturate too, so hostile input cannot panic.
        let n = m.value as u64;
        let slot = h.buckets.entry(i).or_insert(0);
        *slot = slot.saturating_add(n);
        h.frames = h.frames.saturating_add(n);
    }
    let (&lo, &hi) = (h.buckets.keys().next()?, h.buckets.keys().next_back()?);
    h.min_ms = finite_metric(extra, MIN_METRIC).unwrap_or_else(|| bucket_bounds_ns(lo).0 / 1e6);
    h.max_ms = finite_metric(extra, MAX_METRIC).unwrap_or_else(|| bucket_bounds_ns(hi).1 / 1e6);
    if let Some(ms) = finite_metric(extra, FIRST_METRIC).filter(|&v| v >= 0.0) {
        h.first.insert(bucket_of(ms * 1e6), 1);
    }
    Some(h)
}

impl FrameHist {
    /// Adds `o`'s buckets, first and frames; min_ms = min, max_ms = max. Merging into Default (frames == 0) takes o's
    /// min/max as is.
    pub fn merge(&mut self, o: &FrameHist) {
        if self.frames == 0 {
            self.min_ms = o.min_ms;
            self.max_ms = o.max_ms;
        } else {
            self.min_ms = self.min_ms.min(o.min_ms);
            self.max_ms = self.max_ms.max(o.max_ms);
        }
        for (&i, &n) in &o.buckets {
            let slot = self.buckets.entry(i).or_insert(0);
            *slot = slot.saturating_add(n);
        }
        for (&i, &n) in &o.first {
            let slot = self.first.entry(i).or_insert(0);
            *slot = slot.saturating_add(n);
        }
        self.frames = self.frames.saturating_add(o.frames);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(name: &str, value: f64) -> Metric {
        Metric { name: name.into(), unit: "count".into(), value }
    }

    fn get<'a>(v: &'a [Metric], name: &str) -> Option<&'a Metric> {
        v.iter().find(|m| m.name == name)
    }

    #[test]
    fn bucket_of_known_values() {
        assert_eq!(bucket_of(999.0), 0);
        assert_eq!(bucket_of(1000.0), 0);
        assert_eq!(bucket_of(2000.0), 8);
        assert_eq!(bucket_of(1e6), 79);
        assert_eq!(bucket_of(f64::MAX), MAX_BUCKET);
        assert_eq!(bucket_of(f64::INFINITY), MAX_BUCKET);
        assert_eq!(bucket_of(0.0), 0);
    }

    #[test]
    fn bounds_contain_value() {
        for v in [1.5e3, 7.3e5, 1.0e6, 1.6e7, 3.3e8] {
            let (lo, hi) = bucket_bounds_ns(bucket_of(v));
            assert!(lo * (1.0 - 1e-9) <= v && v < hi, "{v}: [{lo}, {hi})");
        }
        assert_eq!(bucket_bounds_ns(0).0, BASE_NS);
        assert_eq!(bucket_bounds_ns(1000), bucket_bounds_ns(MAX_BUCKET));
    }

    #[test]
    fn encode_empty_and_invalid() {
        assert!(encode(&[]).is_empty());
        assert!(encode(&[f64::NAN, -1.0]).is_empty());
        assert!(encode(&[f64::INFINITY]).is_empty());
    }

    #[test]
    fn encode_layout() {
        let e = encode(&[1e6, 1e6, 2e6, f64::NAN]);
        let names: Vec<&str> = e.iter().map(|m| m.name.as_str()).collect();
        let (b1, b2) = (bucket_of(1e6), bucket_of(2e6));
        let (h1, h2) = (format!("ft_hist_{b1}"), format!("ft_hist_{b2}"));
        assert_eq!(names, ["ft_min_ms", "ft_max_ms", "ft_first_ms", h1.as_str(), h2.as_str()]);
        assert_eq!((b1, b2), (79, 87));
        assert_eq!(get(&e, MIN_METRIC).unwrap().value, 1.0);
        assert_eq!(get(&e, MAX_METRIC).unwrap().value, 2.0);
        assert_eq!(get(&e, FIRST_METRIC).unwrap().value, 1.0);
        assert_eq!(get(&e, "ft_hist_79").unwrap().value, 2.0);
        assert_eq!(get(&e, "ft_hist_87").unwrap().value, 1.0);
        for mm in &e {
            let unit = if mm.name.starts_with(HIST_PREFIX) { "count" } else { "ms" };
            assert_eq!(mm.unit, unit, "{}", mm.name);
        }
    }

    #[test]
    fn encode_first_invalid_has_no_first() {
        let e = encode(&[f64::NAN, 2e6]);
        assert!(get(&e, FIRST_METRIC).is_none());
        assert_eq!(get(&e, MIN_METRIC).unwrap().value, 2.0);
        assert_eq!(decode(&e).unwrap().frames, 1);
    }

    #[test]
    fn round_trip() {
        let ns = [3.0e6, 1.3e6, 1.31e6, 9.0e6, 1.32e6, 500.0];
        let h = decode(&encode(&ns)).unwrap();
        assert_eq!(h.frames, ns.len() as u64);
        assert_eq!(h.buckets.values().sum::<u64>(), h.frames);
        assert_eq!(h.buckets[&0], 1);
        assert_eq!(h.buckets[&bucket_of(1.3e6)], 3);
        assert_eq!(h.min_ms, 500.0 / 1e6);
        assert_eq!(h.max_ms, 9.0);
        assert_eq!(h.first, BTreeMap::from([(bucket_of(3.0e6), 1)]));
    }

    #[test]
    fn decode_ignores_invalid_metrics() {
        let extra = [
            m("ft_hist_x", 4.0),
            m("ft_hist_999", 4.0),
            m("ft_hist_-1", 4.0),
            m("ft_hist_5", 0.5),
            m("ft_hist_6", f64::NAN),
            m("ft_hist_7", 0.0),
            m("ft_hist_8", 1.5),
            m("ft_hist_9", f64::INFINITY),
            m("ft_hist_80", 2.0),
            m("ft_hist_80", 3.0),
            m("ft_hist_191", 1.0),
            m("ft_hist_192", 1.0),
        ];
        let h = decode(&extra).unwrap();
        assert_eq!(h.buckets, BTreeMap::from([(80, 5), (191, 1)]));
        assert_eq!(h.frames, 6);
    }

    #[test]
    fn decode_min_max_fall_back_to_bucket_bounds() {
        let h = decode(&[m("ft_hist_80", 1.0), m("ft_hist_90", 1.0), m(MIN_METRIC, f64::NAN)]).unwrap();
        assert_eq!(h.min_ms, bucket_bounds_ns(80).0 / 1e6);
        assert_eq!(h.max_ms, bucket_bounds_ns(90).1 / 1e6);
        assert!(h.first.is_empty());
        let h = decode(&[m("ft_hist_80", 1.0), m(MIN_METRIC, 1.5), m(MAX_METRIC, 2.5)]).unwrap();
        assert_eq!((h.min_ms, h.max_ms), (1.5, 2.5));
    }

    #[test]
    fn decode_without_histogram_is_none() {
        assert!(decode(&[]).is_none());
        assert!(decode(&[m(MIN_METRIC, 1.0), m(MAX_METRIC, 2.0), m(FIRST_METRIC, 1.5)]).is_none());
        assert!(decode(&[m("ft_hist_x", 3.0)]).is_none());
    }

    #[test]
    fn merge_adds_and_takes_extremes() {
        let a = decode(&encode(&[1e6, 1e6, 4e6])).unwrap();
        let b = decode(&encode(&[0.5e6, 1e6])).unwrap();
        let mut s = a.clone();
        s.merge(&b);
        assert_eq!(s.frames, 5);
        assert_eq!(s.buckets[&79], 3);
        assert_eq!((s.min_ms, s.max_ms), (0.5, 4.0));
        assert_eq!(s.first.values().sum::<u64>(), 2);
        assert_eq!(s.first[&79], 1);
        assert_eq!(s.first[&bucket_of(0.5e6)], 1);
        let mut d = FrameHist::default();
        d.merge(&a);
        assert_eq!(d, a);
    }
}
