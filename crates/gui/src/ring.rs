//! Bounded, pre-allocated time-series ring buffer with min/max decimation.

/// Fixed-capacity ring of (t, v) samples, t non-decreasing. Allocates its full capacity once in `new`
/// and never reallocates afterwards.
pub struct RingSeries {
    buf: Vec<[f64; 2]>,
    head: usize,
    len: usize,
}

/// Running min/max of one pixel column.
struct Column {
    idx: usize,
    min: (usize, [f64; 2]),
    max: (usize, [f64; 2]),
}

fn flush(col: &mut Option<Column>, emit: &mut impl FnMut(f64, f64)) -> usize {
    let Some(c) = col.take() else { return 0 };
    if c.min.0 == c.max.0 {
        emit(c.min.1[0], c.min.1[1]);
        1
    } else {
        let (a, b) = if c.min.0 < c.max.0 {
            (c.min.1, c.max.1)
        } else {
            (c.max.1, c.min.1)
        };
        emit(a[0], a[1]);
        emit(b[0], b[1]);
        2
    }
}

impl RingSeries {
    /// Creates a ring holding up to `capacity` samples. Panics if `capacity == 0`.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "RingSeries capacity must be > 0");
        Self {
            buf: vec![[0.0; 2]; capacity],
            head: 0,
            len: 0,
        }
    }

    /// Maximum number of samples held.
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Number of samples currently held.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when no samples are held.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Appends; overwrites the oldest sample when full. A sample with t < last t, or a non-finite t, is dropped
    /// (returns false). A non-finite v (NaN) is stored as-is and skipped by decimation.
    pub fn push(&mut self, t: f64, v: f64) -> bool {
        if !t.is_finite() {
            return false;
        }
        if let Some(last) = self.last_t()
            && t < last
        {
            return false;
        }
        let cap = self.buf.len();
        if self.len < cap {
            self.buf[(self.head + self.len) % cap] = [t, v];
            self.len += 1;
        } else {
            self.buf[self.head] = [t, v];
            self.head = (self.head + 1) % cap;
        }
        true
    }

    /// Sample at logical index `i` (0 = oldest).
    pub fn get(&self, i: usize) -> Option<[f64; 2]> {
        (i < self.len).then(|| self.buf[(self.head + i) % self.buf.len()])
    }

    /// Time of the oldest sample.
    pub fn first_t(&self) -> Option<f64> {
        self.get(0).map(|s| s[0])
    }

    /// Time of the newest sample.
    pub fn last_t(&self) -> Option<f64> {
        self.len
            .checked_sub(1)
            .and_then(|i| self.get(i))
            .map(|s| s[0])
    }

    /// Removes all samples without releasing storage.
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    /// Touches every slot (non-zero write) so the OS pages the buffer in now, then empties the ring.
    pub fn prefault(&mut self) {
        for s in self.buf.iter_mut() {
            *s = [1.0, 1.0];
        }
        std::hint::black_box(&self.buf);
        self.clear();
    }

    fn t_at(&self, i: usize) -> f64 {
        self.buf[(self.head + i) % self.buf.len()][0]
    }

    /// First logical index in `0..len` for which `pred(t)` is false (`pred` must be monotone).
    fn partition(&self, pred: impl Fn(f64) -> bool) -> usize {
        let (mut lo, mut hi) = (0usize, self.len);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if pred(self.t_at(mid)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// The (at most two) contiguous physical slices covering logical range `a..b`.
    fn slices(&self, a: usize, b: usize) -> (&[[f64; 2]], &[[f64; 2]]) {
        let cap = self.buf.len();
        let n = b.saturating_sub(a);
        if n == 0 {
            return (&[], &[]);
        }
        let start = (self.head + a) % cap;
        let first = n.min(cap - start);
        (&self.buf[start..start + first], &self.buf[..n - first])
    }

    /// Emits a min/max-decimated view of samples in [x0, x1] for `columns` pixel columns, in time order.
    /// Returns the number of points emitted.
    pub fn decimate(
        &self,
        x0: f64,
        x1: f64,
        columns: usize,
        mut emit: impl FnMut(f64, f64),
    ) -> usize {
        if self.is_empty() || columns == 0 || !x0.is_finite() || !x1.is_finite() || x1 <= x0 {
            return 0;
        }
        let lo = self.partition(|t| t < x0);
        let hi = self.partition(|t| t <= x1);
        let a = lo.saturating_sub(1);
        let b = (hi + 1).min(self.len);
        let mut count = 0usize;

        if b - a <= 2 * columns {
            let (s1, s2) = self.slices(a, b);
            for s in s1.iter().chain(s2) {
                if !s[1].is_nan() {
                    emit(s[0], s[1]);
                    count += 1;
                }
            }
            return count;
        }

        // Left edge sample (outside the window), as-is.
        if lo > a
            && let Some(s) = self.get(a)
            && !s[1].is_nan()
        {
            emit(s[0], s[1]);
            count += 1;
        }
        let w = (x1 - x0) / columns as f64;
        let last_col = columns - 1;
        let mut cur: Option<Column> = None;
        let (s1, s2) = self.slices(lo, hi);
        for (seq, s) in s1.iter().chain(s2).enumerate() {
            let v = s[1];
            if v.is_nan() {
                continue;
            }
            let col = (((s[0] - x0) / w).floor().max(0.0) as usize).min(last_col);
            match cur.as_mut() {
                Some(c) if c.idx == col => {
                    if v < c.min.1[1] {
                        c.min = (seq, *s);
                    }
                    if v > c.max.1[1] {
                        c.max = (seq, *s);
                    }
                }
                _ => {
                    count += flush(&mut cur, &mut emit);
                    cur = Some(Column {
                        idx: col,
                        min: (seq, *s),
                        max: (seq, *s),
                    });
                }
            }
        }
        count += flush(&mut cur, &mut emit);
        // Right edge sample (outside the window), as-is.
        if b > hi
            && let Some(s) = self.get(hi)
            && !s[1].is_nan()
        {
            emit(s[0], s[1]);
            count += 1;
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(r: &RingSeries, x0: f64, x1: f64, cols: usize) -> Vec<[f64; 2]> {
        let mut out = Vec::new();
        let n = r.decimate(x0, x1, cols, |t, v| out.push([t, v]));
        assert_eq!(n, out.len());
        out
    }

    #[test]
    fn push_get_wraparound() {
        let mut r = RingSeries::new(4);
        assert!(r.is_empty());
        for i in 0..3 * 4 {
            assert!(r.push(i as f64, i as f64 * 2.0));
            assert_eq!(r.capacity(), 4);
        }
        assert_eq!(r.len(), 4);
        assert_eq!(r.get(0), Some([8.0, 16.0]));
        assert_eq!(r.get(3), Some([11.0, 22.0]));
        assert_eq!(r.get(4), None);
        assert_eq!(r.first_t(), Some(8.0));
        assert_eq!(r.last_t(), Some(11.0));
    }

    #[test]
    fn rejects_bad_t() {
        let mut r = RingSeries::new(8);
        assert!(r.push(1.0, 0.0));
        assert!(r.push(1.0, 0.0), "equal t allowed");
        assert!(!r.push(0.5, 0.0));
        assert!(!r.push(f64::NAN, 0.0));
        assert!(!r.push(f64::INFINITY, 0.0));
        assert_eq!(r.len(), 2);
    }

    #[test]
    fn prefault_empties() {
        let mut r = RingSeries::new(16);
        r.push(1.0, 1.0);
        r.prefault();
        assert!(r.is_empty());
        assert_eq!(r.capacity(), 16);
        assert!(r.push(0.0, 0.0));
    }

    #[test]
    fn decimate_degenerate() {
        let mut r = RingSeries::new(8);
        assert_eq!(r.decimate(0.0, 1.0, 10, |_, _| {}), 0);
        r.push(0.0, 1.0);
        assert_eq!(r.decimate(1.0, 1.0, 10, |_, _| {}), 0);
        assert_eq!(r.decimate(2.0, 1.0, 10, |_, _| {}), 0);
        assert_eq!(r.decimate(0.0, 1.0, 0, |_, _| {}), 0);
        assert_eq!(r.decimate(f64::NAN, 1.0, 10, |_, _| {}), 0);
    }

    #[test]
    fn raw_path_few_samples() {
        let mut r = RingSeries::new(16);
        for i in 0..5 {
            r.push(i as f64, i as f64);
        }
        let out = collect(&r, 0.0, 4.0, 10);
        assert_eq!(out.len(), 5);
    }

    #[test]
    fn sawtooth_min_max_present() {
        let mut r = RingSeries::new(1000);
        for i in 0..1000 {
            r.push(i as f64, (i % 10) as f64);
        }
        let out = collect(&r, 0.0, 999.0, 100);
        assert!(out.len() <= 202);
        let col_w = 999.0 / 100.0;
        let col_of = |t: f64| ((t / col_w).floor() as usize).min(99);
        for c in 0..100 {
            let vals: Vec<f64> = (0..1000)
                .filter(|&i| col_of(i as f64) == c)
                .map(|i| (i % 10) as f64)
                .collect();
            let mn = vals.iter().copied().fold(f64::MAX, f64::min);
            let mx = vals.iter().copied().fold(f64::MIN, f64::max);
            let in_col: Vec<_> = out.iter().filter(|s| col_of(s[0]) == c).collect();
            assert!(in_col.iter().any(|s| s[1] == mn), "col {c} min");
            assert!(in_col.iter().any(|s| s[1] == mx), "col {c} max");
        }
    }

    #[test]
    fn point_bound_and_monotonic() {
        let mut r = RingSeries::new(100_000);
        for i in 0..100_000 {
            r.push(i as f64, ((i * 7919) % 1000) as f64);
        }
        let out = collect(&r, 0.0, 99_999.0, 100);
        assert!(out.len() <= 202, "{}", out.len());
        assert!(out.windows(2).all(|w| w[0][0] <= w[1][0]));
    }

    #[test]
    fn edge_continuity() {
        let mut r = RingSeries::new(10_000);
        for i in 0..10_000 {
            r.push(i as f64, (i % 13) as f64);
        }
        let out = collect(&r, 1000.5, 8000.5, 50);
        assert!(out.first().unwrap()[0] < 1000.5);
        assert!(out.last().unwrap()[0] > 8000.5);
        let out = collect(&r, 1000.5, 1004.5, 50);
        assert!(out.first().unwrap()[0] < 1000.5);
        assert!(out.last().unwrap()[0] > 1004.5);
    }

    #[test]
    fn nan_values_skipped() {
        let mut r = RingSeries::new(10_000);
        for i in 0..10_000 {
            r.push(i as f64, if i % 3 == 0 { f64::NAN } else { i as f64 });
        }
        for cols in [10, 100_000] {
            let out = collect(&r, 0.0, 9999.0, cols);
            assert!(out.iter().all(|s| !s[1].is_nan()));
            assert!(!out.is_empty());
        }
    }

    #[test]
    fn wrapped_equals_unwrapped() {
        let n = 5000;
        let mut wrapped = RingSeries::new(n);
        for i in 0..n + 1234 {
            wrapped.push(i as f64, ((i * 31) % 97) as f64);
        }
        let mut flat = RingSeries::new(n + 2000);
        for i in 1234..n + 1234 {
            flat.push(i as f64, ((i * 31) % 97) as f64);
        }
        assert_eq!(wrapped.len(), flat.len());
        for (x0, x1, c) in [
            (1300.0, 6000.0, 40),
            (1234.0, 6233.0, 100_000),
            (2000.0, 2100.0, 7),
        ] {
            assert_eq!(collect(&wrapped, x0, x1, c), collect(&flat, x0, x1, c));
        }
    }
}
