//! Human-readable number and unit formatting shared by the CLI, reports and the GUI. Pure; std only.

const DASH: &str = "—";
const PREFIXES: [&str; 7] = ["", "k", "M", "G", "T", "P", "E"];

/// Decimals that give 3 significant digits for a magnitude below 1000.
fn decimals3(a: f64) -> usize {
    if a >= 100.0 {
        0
    } else if a >= 10.0 {
        1
    } else if a >= 1.0 {
        2
    } else {
        usize::try_from(2 - a.log10().floor() as i64).unwrap_or(2)
    }
}

/// 3 significant digits: 412.3 -> "412", 41.23 -> "41.2", 4.123 -> "4.12", 0.04123 -> "0.0412". `|x| >= 1000` gives a
/// rounded integer ("1024"), 0 gives "0", non-finite values give "—".
pub fn sig3(x: f64) -> String {
    if !x.is_finite() {
        return DASH.to_string();
    }
    if x == 0.0 {
        return "0".to_string();
    }
    let a = x.abs();
    if a >= 1000.0 {
        return format!("{x:.0}");
    }
    if a < 1e-9 {
        return format!("{x:.2e}");
    }
    let s = format!("{x:.*}", decimals3(a));
    // Rounding can cross a decade (99.96 -> "100.0"): redo with the decimals of the rounded value.
    match s.parse::<f64>() {
        Ok(r) if decimals3(r.abs()) != decimals3(a) => format!("{x:.*}", decimals3(r.abs())),
        _ => s,
    }
}

/// Scales `x` to [1, 1000) with the prefixes "", "k", "M", "G", "T", "P", "E"; `x < 1000` gives `(x, "")`.
pub fn si(x: f64) -> (f64, &'static str) {
    if !x.is_finite() || x < 1000.0 {
        return (x, "");
    }
    let mut v = x;
    let mut i = 0;
    while v >= 1000.0 && i < PREFIXES.len() - 1 {
        v /= 1000.0;
        i += 1;
    }
    (v, PREFIXES[i])
}

/// `si` over the magnitude (sign restored) with the rounding carry: a value that rounds to 1000 at 3 significant
/// digits moves to the next prefix. Returns the formatted number and the prefix.
fn si_text(x: f64) -> (String, &'static str) {
    let (mut v, mut p) = si(x.abs());
    if v < 1000.0 && p != "E" && sig3(v).parse::<f64>().is_ok_and(|r| r >= 1000.0) {
        v /= 1000.0;
        p = PREFIXES[PREFIXES.iter().position(|q| *q == p).unwrap_or(0) + 1];
    }
    let s = sig3(v);
    (if x < 0.0 { format!("-{s}") } else { s }, p)
}

/// `{number} {prefix}{suffix}` with the prefix attached to the suffix.
fn attached(x: f64, suffix: &str) -> String {
    let (s, p) = si_text(x);
    format!("{s} {p}{suffix}")
}

/// `{number} {prefix} {word}` with a separate prefix; no prefix leaves a single space.
fn spaced(x: f64, word: &str) -> String {
    let (s, p) = si_text(x);
    if p.is_empty() { format!("{s} {word}") } else { format!("{s} {p} {word}") }
}

/// A throughput of `per_sec` operations of `ops_unit` per second, e.g. "50.0 GiB/s", "412 GFLOP/s", "1.23 G ops/s".
pub fn fmt_rate(per_sec: f64, ops_unit: &str) -> String {
    if !per_sec.is_finite() {
        return DASH.to_string();
    }
    match ops_unit {
        "MiB" => {
            let a = per_sec.abs();
            if a < 1024.0 {
                format!("{} MiB/s", sig3(per_sec))
            } else if a < 1024.0 * 1024.0 {
                format!("{} GiB/s", sig3(per_sec / 1024.0))
            } else {
                format!("{} TiB/s", sig3(per_sec / (1024.0 * 1024.0)))
            }
        }
        "FLOP" | "flop" => attached(per_sec, "FLOP/s"),
        "IOP" => attached(per_sec, "IOP/s"),
        "IO" => spaced(per_sec, "IOPS"),
        "mixed" | "ops" | "" => spaced(per_sec, "ops/s"),
        u => spaced(per_sec, &format!("{u}/s")),
    }
}

/// An SI-prefixed number without a unit, the prefix attached: 412.3 -> "412", 1234 -> "1.23k", 999.96 -> "1.00k",
/// 5.632e11 -> "563G", -2500 -> "-2.50k", 0 -> "0"; non-finite values give "—".
pub fn fmt_compact(x: f64) -> String {
    if !x.is_finite() {
        return DASH.to_string();
    }
    let (s, p) = si_text(x);
    format!("{s}{p}")
}

/// A telemetry or summary value with its unit, e.g. "3.00 GHz", "65.3 °C", "0x1F".
pub fn fmt_value(v: f64, unit: &str) -> String {
    if !v.is_finite() {
        return DASH.to_string();
    }
    match unit {
        "MHz" => {
            if v.abs() < 1000.0 {
                format!("{v:.0} MHz")
            } else {
                format!("{:.2} GHz", v / 1000.0)
            }
        }
        "C" | "°C" => format!("{v:.1} °C"),
        "W" => {
            if v.abs() < 100.0 {
                format!("{v:.1} W")
            } else {
                format!("{v:.0} W")
            }
        }
        "V" => format!("{v:.3} V"),
        "A" => format!("{v:.1} A"),
        "%" => format!("{v:.0} %"),
        "ms" => {
            if v.abs() < 100.0 {
                format!("{v:.1} ms")
            } else {
                format!("{v:.0} ms")
            }
        }
        "ns" => format!("{v:.1} ns"),
        "GB/s" => format!("{v:.1} GB/s"),
        "MiB" => {
            if v.abs() < 1024.0 {
                format!("{} MiB", sig3(v))
            } else {
                format!("{} GiB", sig3(v / 1024.0))
            }
        }
        "bits" => format!("0x{:X}", v as u64),
        _ => {
            let n = if v.is_finite() && v.abs() < 1e15 && (v.fract() == 0.0 || v.abs() >= 1000.0) {
                group_thousands(v.round() as i64)
            } else {
                sig3(v)
            };
            if unit.is_empty() || unit == "count" { n } else { format!("{n} {unit}") }
        }
    }
}

/// A score rounded to an integer with thousands separators: 10412.6 -> "10,413"; non-finite gives "—".
pub fn fmt_score(score: f64) -> String {
    if !score.is_finite() {
        return DASH.to_string();
    }
    group_thousands(score.round() as i64)
}

/// Decimal digits grouped by thousands: -1234567 -> "-1,234,567".
pub fn group_thousands(n: i64) -> String {
    let digits = n.unsigned_abs().to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3 + 1);
    if n < 0 {
        out.push('-');
    }
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmt_value_fallback_groups_large_values() {
        assert_eq!(fmt_value(3000000.5, ""), "3,000,001");
        assert_eq!(fmt_value(1234.4, "count"), "1,234");
        assert_eq!(fmt_value(12.345, "x"), "12.3 x");
    }

    #[test]
    fn sig3_examples() {
        assert_eq!(sig3(412.3), "412");
        assert_eq!(sig3(41.23), "41.2");
        assert_eq!(sig3(4.123), "4.12");
        assert_eq!(sig3(0.04123), "0.0412");
        assert_eq!(sig3(0.5), "0.500");
        assert_eq!(sig3(1024.0), "1024");
        assert_eq!(sig3(1234567.6), "1234568");
        assert_eq!(sig3(0.0), "0");
        assert_eq!(sig3(-0.0), "0");
    }

    #[test]
    fn sig3_negative_and_non_finite() {
        assert_eq!(sig3(-412.3), "-412");
        assert_eq!(sig3(-4.123), "-4.12");
        assert_eq!(sig3(-2048.4), "-2048");
        assert_eq!(sig3(f64::NAN), "—");
        assert_eq!(sig3(f64::INFINITY), "—");
        assert_eq!(sig3(1e-12), "1.00e-12");
    }

    #[test]
    fn sig3_rounding_crosses_a_decade() {
        assert_eq!(sig3(99.96), "100");
        assert_eq!(sig3(9.996), "10.0");
        assert_eq!(sig3(0.9996), "1.00");
        assert_eq!(sig3(999.7), "1000");
    }

    #[test]
    fn si_scales() {
        assert_eq!(si(0.0), (0.0, ""));
        assert_eq!(si(999.0), (999.0, ""));
        assert_eq!(si(-5000.0), (-5000.0, ""));
        assert_eq!(si(1000.0), (1.0, "k"));
        assert_eq!(si(1.5e6), (1.5, "M"));
        assert_eq!(si(2.0e9).1, "G");
        assert_eq!(si(3.0e12).1, "T");
        assert_eq!(si(4.0e15).1, "P");
        let (v, p) = si(5.0e18);
        assert_eq!((v, p), (5.0, "E"));
        // Past E there is no larger prefix.
        let (v, p) = si(5.0e21);
        assert_eq!(p, "E");
        assert!((v - 5000.0).abs() < 1e-6);
        assert_eq!(si(f64::NAN).1, "");
    }

    #[test]
    fn group_thousands_cases() {
        assert_eq!(group_thousands(0), "0");
        assert_eq!(group_thousands(999), "999");
        assert_eq!(group_thousands(1000), "1,000");
        assert_eq!(group_thousands(-1234567), "-1,234,567");
        assert_eq!(group_thousands(100000), "100,000");
        assert_eq!(group_thousands(i64::MIN), "-9,223,372,036,854,775,808");
    }

    #[test]
    fn fmt_score_rounds_and_groups() {
        assert_eq!(fmt_score(10412.6), "10,413");
        assert_eq!(fmt_score(10000.0), "10,000");
        assert_eq!(fmt_score(0.4), "0");
        assert_eq!(fmt_score(999.5), "1,000");
        assert_eq!(fmt_score(-1500.2), "-1,500");
        assert_eq!(fmt_score(f64::NAN), "—");
    }

    #[test]
    fn compact_examples() {
        assert_eq!(fmt_compact(412.3), "412");
        assert_eq!(fmt_compact(1234.0), "1.23k");
        assert_eq!(fmt_compact(999.96), "1.00k");
        assert_eq!(fmt_compact(5.632e11), "563G");
        assert_eq!(fmt_compact(-2500.0), "-2.50k");
        assert_eq!(fmt_compact(0.0), "0");
        assert_eq!(fmt_compact(f64::NAN), "—");
        assert_eq!(fmt_compact(f64::INFINITY), "—");
    }

    #[test]
    fn rate_mib_switches_at_1024() {
        assert_eq!(fmt_rate(512.0, "MiB"), "512 MiB/s");
        assert_eq!(fmt_rate(1023.9, "MiB"), "1024 MiB/s");
        assert_eq!(fmt_rate(1024.0, "MiB"), "1.00 GiB/s");
        assert_eq!(fmt_rate(51234.0, "MiB"), "50.0 GiB/s");
        assert_eq!(fmt_rate(2.0 * 1024.0 * 1024.0, "MiB"), "2.00 TiB/s");
        assert_eq!(fmt_rate(0.0, "MiB"), "0 MiB/s");
        assert_eq!(fmt_rate(-512.0, "MiB"), "-512 MiB/s");
        assert_eq!(fmt_rate(-51234.0, "MiB"), "-50.0 GiB/s");
    }

    #[test]
    fn rate_flop_and_iop_attach_the_prefix() {
        assert_eq!(fmt_rate(4.12e11, "FLOP"), "412 GFLOP/s");
        assert_eq!(fmt_rate(4.12e11, "flop"), "412 GFLOP/s");
        assert_eq!(fmt_rate(4.5e13, "IOP"), "45.0 TIOP/s");
        assert_eq!(fmt_rate(412.0, "IOP"), "412 IOP/s");
        assert_eq!(fmt_rate(412.0, "FLOP"), "412 FLOP/s");
        assert_eq!(fmt_rate(0.0, "FLOP"), "0 FLOP/s");
    }

    #[test]
    fn rate_io_is_iops() {
        assert_eq!(fmt_rate(812_000.0, "IO"), "812 k IOPS");
        assert_eq!(fmt_rate(812.0, "IO"), "812 IOPS");
        assert_eq!(fmt_rate(2.01e5, "IO"), "201 k IOPS");
    }

    #[test]
    fn rate_generic_units() {
        assert_eq!(fmt_rate(1.23e9, "mixed"), "1.23 G ops/s");
        assert_eq!(fmt_rate(1.23e9, "ops"), "1.23 G ops/s");
        assert_eq!(fmt_rate(1.23e9, ""), "1.23 G ops/s");
        assert_eq!(fmt_rate(1.23e9, "loads"), "1.23 G loads/s");
        assert_eq!(fmt_rate(412.0, "loads"), "412 loads/s");
        assert_eq!(fmt_rate(8.8e9, "lane-steps"), "8.80 G lane-steps/s");
        assert_eq!(fmt_rate(2.64e9, "elements"), "2.64 G elements/s");
        assert_eq!(fmt_rate(4.61e9, "pixel"), "4.61 G pixel/s");
        assert_eq!(fmt_rate(-1.5e6, "words"), "-1.50 M words/s");
        assert_eq!(fmt_rate(0.0, "ray"), "0 ray/s");
    }

    #[test]
    fn rate_rounding_carry_bumps_the_prefix() {
        assert_eq!(fmt_rate(999.7e6, "ops"), "1.00 G ops/s");
        assert_eq!(fmt_rate(999.7, "ops"), "1.00 k ops/s");
        assert_eq!(fmt_rate(999.4e6, "ops"), "999 M ops/s");
        assert_eq!(fmt_rate(999.7e9, "FLOP"), "1.00 TFLOP/s");
        assert_eq!(fmt_rate(999.7e3, "IO"), "1.00 M IOPS");
    }

    #[test]
    fn rate_non_finite_is_a_dash() {
        assert_eq!(fmt_rate(f64::NAN, "ops"), "—");
        assert_eq!(fmt_rate(f64::INFINITY, "MiB"), "—");
        assert_eq!(fmt_rate(f64::NEG_INFINITY, "FLOP"), "—");
    }

    #[test]
    fn value_clock_power_and_friends() {
        assert_eq!(fmt_value(3000.0, "MHz"), "3.00 GHz");
        assert_eq!(fmt_value(950.0, "MHz"), "950 MHz");
        assert_eq!(fmt_value(65.34, "C"), "65.3 °C");
        assert_eq!(fmt_value(65.34, "°C"), "65.3 °C");
        assert_eq!(fmt_value(-5.0, "C"), "-5.0 °C");
        assert_eq!(fmt_value(65.34, "W"), "65.3 W");
        assert_eq!(fmt_value(142.6, "W"), "143 W");
        assert_eq!(fmt_value(1.2, "V"), "1.200 V");
        assert_eq!(fmt_value(12.34, "A"), "12.3 A");
        assert_eq!(fmt_value(97.6, "%"), "98 %");
        assert_eq!(fmt_value(12.34, "ms"), "12.3 ms");
        assert_eq!(fmt_value(123.4, "ms"), "123 ms");
        assert_eq!(fmt_value(81.26, "ns"), "81.3 ns");
        assert_eq!(fmt_value(63.04, "GB/s"), "63.0 GB/s");
    }

    #[test]
    fn value_mib_bits_and_fallback() {
        assert_eq!(fmt_value(512.0, "MiB"), "512 MiB");
        assert_eq!(fmt_value(2048.0, "MiB"), "2.00 GiB");
        assert_eq!(fmt_value(0.0, "MiB"), "0 MiB");
        assert_eq!(fmt_value(255.0, "bits"), "0xFF");
        assert_eq!(fmt_value(0.0, "bits"), "0x0");
        assert_eq!(fmt_value(1234567.0, "count"), "1,234,567");
        assert_eq!(fmt_value(1234567.0, ""), "1,234,567");
        assert_eq!(fmt_value(-1234.0, "count"), "-1,234");
        assert_eq!(fmt_value(0.0, "count"), "0");
        assert_eq!(fmt_value(1234.0, "RPM"), "1,234 RPM");
        assert_eq!(fmt_value(1.5, "x"), "1.50 x");
        assert_eq!(fmt_value(1e16, ""), "10000000000000000");
        assert_eq!(fmt_value(f64::NAN, "count"), "—");
        assert_eq!(fmt_value(f64::INFINITY, "W"), "—");
    }
}
