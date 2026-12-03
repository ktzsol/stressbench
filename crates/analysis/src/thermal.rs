//! Thermal analysis of one stressed part (CPU package or GPU): baseline, steady state, rise, steadiness, time to
//! steady, °C/W and cooldown recovery, from a temperature series, an optional paired power series and the run's
//! idle / load / cooldown windows. Pure math: no I/O.
use serde::{Deserialize, Serialize};

/// Which reading the rise / °C/W / recovery is measured against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BaselineKind {
    /// Median over the soak idle-before phase.
    Idle,
    /// Median of the first `ThermalParams::load_start_samples` load samples (the part was probably already warm).
    LoadStart,
}

/// Time windows, nanoseconds since run start, each half-open [start, end).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalWindows {
    /// Soak idle-before phase; None without one.
    pub idle: Option<(i64, i64)>,
    /// The load (the repeats).
    pub load: (i64, i64),
    /// Soak cooldown phase; None without one.
    pub cooldown: Option<(i64, i64)>,
}

/// Thresholds of the analysis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalParams {
    /// Steady window = last max(frac * load, min(steady_min_s, load)).
    pub steady_frac: f64,
    /// See `steady_frac`, seconds.
    pub steady_min_s: f64,
    /// |OLS slope| over the steady window at or below this (°C/min) counts as steady.
    pub steady_slope_c_per_min: f64,
    /// Time-to-steady band around the steady temperature, °C.
    pub settle_band_c: f64,
    /// Trailing-median width for the time to steady, seconds.
    pub settle_median_s: f64,
    /// Cooldown "back within" band above the idle baseline, °C.
    pub recover_band_c: f64,
    /// °C/W needs at least this power rise, W.
    pub min_power_delta_w: f64,
    /// Samples of the load start that form the fallback baseline.
    pub load_start_samples: usize,
}

impl Default for ThermalParams {
    fn default() -> Self {
        ThermalParams {
            steady_frac: 0.2,
            steady_min_s: 120.0,
            steady_slope_c_per_min: 0.3,
            settle_band_c: 1.0,
            settle_median_s: 10.0,
            recover_band_c: 2.0,
            min_power_delta_w: 5.0,
            load_start_samples: 3,
        }
    }
}

/// Cooldown recovery after the load.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CooldownFit {
    /// Cooldown window length, s.
    pub window_s: f64,
    /// Last finite temperature sample in the cooldown window, °C.
    pub end_temp_c: f64,
    /// Seconds from cooldown start to the first sample <= baseline_temp_c + recover_band_c.
    /// None when the baseline is not Idle or the band was never reached.
    pub recovered_s: Option<f64>,
}

/// Thermal analysis of one temperature channel (with its optional paired power channel).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermalFit {
    /// What `baseline_temp_c` is.
    pub baseline_kind: BaselineKind,
    /// Baseline temperature, °C.
    pub baseline_temp_c: f64,
    /// Median idle power; None for LoadStart or no finite idle power sample.
    pub baseline_power_w: Option<f64>,
    /// Load window length, s.
    pub load_s: f64,
    /// Max finite temperature in the load window.
    pub peak_temp_c: f64,
    /// Steady window length, s.
    pub steady_window_s: f64,
    /// Median temperature over the steady window.
    pub steady_temp_c: f64,
    /// Median power over the steady window; None without finite power samples there.
    pub steady_power_w: Option<f64>,
    /// steady_temp_c - baseline_temp_c.
    pub rise_c: f64,
    /// OLS slope of temperature vs time over the steady window, °C/min; None if < 3 samples or zero time spread.
    pub slope_c_per_min: Option<f64>,
    /// slope_c_per_min is Some and |slope| <= steady_slope_c_per_min.
    pub steady: bool,
    /// Seconds from load start to settling; None when !steady or no settling index.
    pub time_to_steady_s: Option<f64>,
    /// rise_c / (steady_power_w - baseline_power_w); only with Idle baseline, both powers Some and delta >=
    /// min_power_delta_w.
    pub c_per_w: Option<f64>,
    /// Cooldown recovery; None without a cooldown window or sample.
    pub cooldown: Option<CooldownFit>,
    /// Room temperature the user entered for the run, °C.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambient_c: Option<f64>,
    /// steady_temp_c - ambient_c.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub over_ambient_c: Option<f64>,
}

impl ThermalFit {
    /// Sets `ambient_c` / `over_ambient_c` from the entered room temperature (both None when `ambient_c` is None or not
    /// finite).
    pub fn with_ambient(mut self, ambient_c: Option<f64>) -> Self {
        match ambient_c.filter(|a| a.is_finite()) {
            Some(a) => {
                self.ambient_c = Some(a);
                self.over_ambient_c = Some(self.steady_temp_c - a).filter(|d| d.is_finite());
            }
            None => {
                self.ambient_c = None;
                self.over_ambient_c = None;
            }
        }
        self
    }
}

fn secs(a: i64, b: i64) -> f64 {
    (b - a) as f64 / 1e9
}

/// Samples with start <= t < end.
fn in_win(xs: &[(i64, f64)], (start, end): (i64, i64)) -> Vec<(i64, f64)> {
    xs.iter().copied().filter(|(t, _)| *t >= start && *t < end).collect()
}

/// Median (even n: mean of the two middles); None for an empty slice.
fn median(xs: &[f64]) -> Option<f64> {
    if xs.is_empty() {
        return None;
    }
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    Some(if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 })
}

fn values(xs: &[(i64, f64)]) -> Vec<f64> {
    xs.iter().map(|(_, v)| *v).collect()
}

/// OLS slope of value vs time in minutes since `origin`; None if < 3 samples, no time spread or not finite.
fn ols_slope_per_min(xs: &[(i64, f64)], origin: i64) -> Option<f64> {
    if xs.len() < 3 {
        return None;
    }
    let n = xs.len() as f64;
    let x = |t: i64| (t - origin) as f64 / 60e9;
    let mx = xs.iter().map(|(t, _)| x(*t)).sum::<f64>() / n;
    let my = xs.iter().map(|(_, v)| *v).sum::<f64>() / n;
    let (mut sxx, mut sxy) = (0.0, 0.0);
    for (t, v) in xs {
        let dx = x(*t) - mx;
        sxx += dx * dx;
        sxy += dx * (v - my);
    }
    if sxx <= 0.0 {
        return None;
    }
    let slope = sxy / sxx;
    slope.is_finite().then_some(slope)
}

/// Seconds from the load start until the trailing median stays within the band around `steady_temp`; None when the
/// last median is outside the band.
fn time_to_steady(load_temps: &[(i64, f64)], load_start: i64, steady_temp: f64, p: &ThermalParams) -> Option<f64> {
    let width = ((p.settle_median_s * 1e9) as i64).max(1);
    let mut medians = Vec::with_capacity(load_temps.len());
    let mut win: Vec<f64> = Vec::new();
    let mut start = 0usize;
    for (i, (t, _)) in load_temps.iter().enumerate() {
        // Window (t - width, t]: the start index only moves forward.
        while load_temps[start].0 <= t.saturating_sub(width) {
            start += 1;
        }
        win.clear();
        win.extend(load_temps[start..=i].iter().map(|(_, v)| *v));
        win.sort_by(f64::total_cmp);
        let n = win.len();
        medians.push(if n % 2 == 1 { win[n / 2] } else { (win[n / 2 - 1] + win[n / 2]) / 2.0 });
    }
    let mut k = medians.len();
    for j in (0..medians.len()).rev() {
        if (medians[j] - steady_temp).abs() <= p.settle_band_c {
            k = j;
        } else {
            break;
        }
    }
    (k < medians.len()).then(|| secs(load_start, load_temps[k].0))
}

/// `temp` / `power`: (t_ns, value) samples sorted by t_ns (any non-finite value is dropped first).
/// None when the load window holds fewer than 3 finite temperature samples.
pub fn analyze(temp: &[(i64, f64)], power: &[(i64, f64)], w: &ThermalWindows, p: &ThermalParams) -> Option<ThermalFit> {
    let temp: Vec<(i64, f64)> = temp.iter().copied().filter(|(_, v)| v.is_finite()).collect();
    let power: Vec<(i64, f64)> = power.iter().copied().filter(|(_, v)| v.is_finite()).collect();
    let load_temps = in_win(&temp, w.load);
    if load_temps.len() < 3 {
        return None;
    }
    let load_s = secs(w.load.0, w.load.1);
    let peak_temp_c = load_temps.iter().map(|(_, v)| *v).fold(f64::NEG_INFINITY, f64::max);

    // Baseline: the idle phase when it holds a sample, else the first load samples.
    let idle_temps = w.idle.map(|i| in_win(&temp, i)).unwrap_or_default();
    let (baseline_kind, baseline_temp_c, baseline_power_w) = if let Some(b) = median(&values(&idle_temps)) {
        let idle_power = w.idle.map(|i| in_win(&power, i)).unwrap_or_default();
        (BaselineKind::Idle, b, median(&values(&idle_power)))
    } else {
        let first: Vec<f64> = load_temps.iter().take(p.load_start_samples.max(1)).map(|(_, v)| *v).collect();
        (BaselineKind::LoadStart, median(&first)?, None)
    };

    // Steady window: the end of the load.
    let load_len = w.load.1 - w.load.0;
    let frac_ns = (p.steady_frac * load_len as f64).round() as i64;
    let steady_len_ns = frac_ns.max(((p.steady_min_s * 1e9) as i64).min(load_len));
    let steady_start = w.load.1 - steady_len_ns;
    let steady_samples = in_win(&load_temps, (steady_start, w.load.1));
    let steady_window_s = steady_len_ns as f64 / 1e9;
    let steady_temp_c = median(&values(&steady_samples)).unwrap_or(load_temps[load_temps.len() - 1].1);
    let steady_power_w = median(&values(&in_win(&power, (steady_start, w.load.1))));
    let slope_c_per_min = ols_slope_per_min(&steady_samples, steady_start);
    let steady = slope_c_per_min.is_some_and(|s| s.abs() <= p.steady_slope_c_per_min);
    let rise_c = steady_temp_c - baseline_temp_c;
    let time_to_steady_s = if steady { time_to_steady(&load_temps, w.load.0, steady_temp_c, p) } else { None };

    let c_per_w = match (baseline_kind, baseline_power_w, steady_power_w) {
        (BaselineKind::Idle, Some(bp), Some(sp)) if sp - bp >= p.min_power_delta_w => {
            Some(rise_c / (sp - bp)).filter(|c| c.is_finite())
        }
        _ => None,
    };

    let cooldown = w.cooldown.and_then(|cw| {
        let cool = in_win(&temp, cw);
        let end_temp_c = cool.last()?.1;
        let recovered_s = (baseline_kind == BaselineKind::Idle)
            .then(|| cool.iter().find(|(_, v)| *v <= baseline_temp_c + p.recover_band_c).map(|(t, _)| secs(cw.0, *t)))
            .flatten();
        Some(CooldownFit { window_s: secs(cw.0, cw.1), end_temp_c, recovered_s })
    });

    Some(ThermalFit {
        baseline_kind,
        baseline_temp_c,
        baseline_power_w,
        load_s,
        peak_temp_c,
        steady_window_s,
        steady_temp_c,
        steady_power_w,
        rise_c,
        slope_c_per_min,
        steady,
        time_to_steady_s,
        c_per_w,
        cooldown,
        ambient_c: None,
        over_ambient_c: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: i64 = 1_000_000_000;

    type Series = Vec<(i64, f64)>;

    /// 1 Hz samples from `from_s` to `to_s` (exclusive) of `f(t_s)`.
    fn series(from_s: i64, to_s: i64, f: impl Fn(f64) -> f64) -> Vec<(i64, f64)> {
        (from_s..to_s).map(|t| (t * S, f((t - from_s) as f64))).collect()
    }

    /// Idle 60 s @ 40 °C / 20 W, load 600 s exponential rise 40 -> 80 (tau 60 s) @ 120 W, cooldown 120 s decay to 40.
    fn soak_series() -> (Series, Series, ThermalWindows) {
        let mut temp = series(0, 60, |_| 40.0);
        temp.extend(series(60, 660, |t| 80.0 - 40.0 * (-t / 60.0).exp()));
        temp.extend(series(660, 780, |t| 40.0 + 40.0 * (-t / 15.0).exp()));
        let mut power = series(0, 60, |_| 20.0);
        power.extend(series(60, 660, |_| 120.0));
        power.extend(series(660, 780, |_| 20.0));
        let w = ThermalWindows { idle: Some((0, 60 * S)), load: (60 * S, 660 * S), cooldown: Some((660 * S, 780 * S)) };
        (temp, power, w)
    }

    fn near(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn soak_run_with_idle_baseline() {
        let (temp, power, w) = soak_series();
        let f = analyze(&temp, &power, &w, &ThermalParams::default()).expect("fit");
        assert_eq!(f.baseline_kind, BaselineKind::Idle);
        assert!(near(f.baseline_temp_c, 40.0, 1e-9), "{f:?}");
        assert_eq!(f.baseline_power_w, Some(20.0));
        assert!(near(f.steady_temp_c, 80.0, 0.5), "{f:?}");
        assert!(near(f.peak_temp_c, 80.0, 0.5), "{f:?}");
        assert!(near(f.load_s, 600.0, 1e-9) && near(f.steady_window_s, 120.0, 1e-9));
        assert!(f.steady, "{f:?}");
        let t = f.time_to_steady_s.expect("time to steady");
        assert!((200.0..=400.0).contains(&t), "{t}");
        assert!(near(f.c_per_w.expect("c/w"), 0.4, 0.02), "{f:?}");
        let c = f.cooldown.expect("cooldown");
        assert!(near(c.window_s, 120.0, 1e-9));
        assert!(c.recovered_s.is_some_and(|r| (30.0..=60.0).contains(&r)), "{c:?}");
        assert!(c.end_temp_c < 41.0, "{c:?}");
    }

    #[test]
    fn ambient_is_applied_by_with_ambient_only() {
        let (temp, power, w) = soak_series();
        let f = analyze(&temp, &power, &w, &ThermalParams::default()).expect("fit");
        assert!(f.ambient_c.is_none() && f.over_ambient_c.is_none(), "{f:?}");
        let steady = f.steady_temp_c;
        let g = f.clone().with_ambient(Some(22.0));
        assert_eq!(g.ambient_c, Some(22.0));
        assert!(near(g.over_ambient_c.expect("over"), steady - 22.0, 1e-9), "{g:?}");
        for bad in [None, Some(f64::NAN), Some(f64::INFINITY)] {
            let h = g.clone().with_ambient(bad);
            assert!(h.ambient_c.is_none() && h.over_ambient_c.is_none(), "{h:?}");
        }
    }

    #[test]
    fn ramp_is_not_steady() {
        let temp = series(0, 300, |t| 40.0 + 2.0 * t / 60.0);
        let w = ThermalWindows { idle: None, load: (0, 300 * S), cooldown: None };
        let f = analyze(&temp, &[], &w, &ThermalParams::default()).expect("fit");
        assert!(!f.steady && f.time_to_steady_s.is_none(), "{f:?}");
        assert!(near(f.slope_c_per_min.expect("slope"), 2.0, 0.05), "{f:?}");
    }

    #[test]
    fn no_idle_falls_back_to_load_start() {
        let (mut temp, power, mut w) = soak_series();
        // Drop the idle phase; keep the cooldown window.
        temp.retain(|(t, _)| *t >= 60 * S);
        w.idle = None;
        let f = analyze(&temp, &power, &w, &ThermalParams::default()).expect("fit");
        assert_eq!(f.baseline_kind, BaselineKind::LoadStart);
        let first: Vec<f64> = temp.iter().take(3).map(|(_, v)| *v).collect();
        assert_eq!(f.baseline_temp_c, median(&first).unwrap());
        assert_eq!(f.baseline_power_w, None);
        assert_eq!(f.c_per_w, None);
        assert!(f.cooldown.expect("cooldown").recovered_s.is_none());
    }

    #[test]
    fn small_power_delta_has_no_resistance() {
        let (temp, _, w) = soak_series();
        let mut power = series(0, 60, |_| 20.0);
        power.extend(series(60, 660, |_| 23.0));
        let f = analyze(&temp, &power, &w, &ThermalParams::default()).expect("fit");
        assert_eq!(f.c_per_w, None);
        assert_eq!(f.steady_power_w, Some(23.0));
    }

    #[test]
    fn too_few_load_samples_is_none() {
        let temp = series(0, 2, |_| 50.0);
        let w = ThermalWindows { idle: None, load: (0, 10 * S), cooldown: None };
        assert!(analyze(&temp, &[], &w, &ThermalParams::default()).is_none());
        // Samples outside the load window do not count.
        let temp = series(0, 100, |_| 50.0);
        let w = ThermalWindows { idle: None, load: (98 * S, 200 * S), cooldown: None };
        assert!(analyze(&temp, &[], &w, &ThermalParams::default()).is_none());
    }

    #[test]
    fn nan_samples_are_dropped() {
        let (temp, power, w) = soak_series();
        let clean = analyze(&temp, &power, &w, &ThermalParams::default()).expect("fit");
        let mut dirty = temp.clone();
        let at = dirty.iter().position(|(t, _)| *t == 600 * S).unwrap();
        dirty.insert(at + 1, (600 * S + 1, f64::NAN));
        dirty.insert(at + 2, (600 * S + 2, f64::INFINITY));
        let mut dirty_power = power.clone();
        dirty_power.insert(at, (590 * S + 1, f64::NAN));
        assert_eq!(analyze(&dirty, &dirty_power, &w, &ThermalParams::default()), Some(clean));
    }

    #[test]
    fn short_load_uses_the_whole_load_as_steady_window() {
        let temp = series(0, 60, |_| 60.0);
        let w = ThermalWindows { idle: None, load: (0, 60 * S), cooldown: None };
        let f = analyze(&temp, &[], &w, &ThermalParams::default()).expect("fit");
        assert!(near(f.steady_window_s, 60.0, 1e-9), "{f:?}");
        assert!(f.steady && near(f.slope_c_per_min.unwrap(), 0.0, 1e-9), "{f:?}");
        assert_eq!(f.time_to_steady_s, Some(0.0));
    }
}
