//! Derived frames per second of the GPU scene workloads (`gpu.raster`, `gpu.ray`).
//! One frame is one full render of the scene: width·height pixels (raster) or width·height·rays rays (ray).
//! FPS = ops/s ÷ ops per frame. Derived for display only: never stored, scored or compared.

use serde_json::Value;

/// Reads `key` as a non-zero JSON unsigned integer.
fn param(params: &Value, key: &str) -> Option<u64> {
    params.get(key)?.as_u64().filter(|&v| v > 0)
}

/// Ops of one full frame of `workload_id` rendered with its resolved `params`:
/// `gpu.raster` → width·height, `gpu.ray` → width·height·rays.
/// None for any other workload id (including plugin ids such as `gpu.acme.raster`), or when a needed
/// param is missing, not a JSON unsigned integer (`as_u64`), zero, or the product overflows (`checked_mul`).
/// Never falls back to a default value.
pub fn ops_per_frame(workload_id: &str, params: &Value) -> Option<u64> {
    match workload_id {
        "gpu.raster" => param(params, "width")?.checked_mul(param(params, "height")?),
        "gpu.ray" => param(params, "width")?
            .checked_mul(param(params, "height")?)?
            .checked_mul(param(params, "rays")?),
        _ => None,
    }
}

/// FPS of a run whose frame is `ops_per_frame` ops at `ops_per_sec`: None when `ops_per_frame` is None (or 0),
/// or `ops_per_sec` is not finite or not > 0. The one place the division and its guards live.
pub fn fps_of(ops_per_frame: Option<u64>, ops_per_sec: f64) -> Option<f64> {
    if !ops_per_sec.is_finite() || ops_per_sec <= 0.0 {
        return None;
    }
    let frame = ops_per_frame.filter(|&f| f > 0)?;
    Some(ops_per_sec / frame as f64)
}

/// Derived FPS = `ops_per_sec` ÷ `ops_per_frame(..)`. None when `params` is None, `ops_per_frame` is None,
/// or `ops_per_sec` is not finite or not > 0.
pub fn derived_fps(workload_id: &str, params: Option<&Value>, ops_per_sec: f64) -> Option<f64> {
    fps_of(params.and_then(|p| ops_per_frame(workload_id, p)), ops_per_sec)
}

/// The bare FPS number: `format!("{fps:.0}")` when fps >= 100.0, else 3 significant digits (`crate::units::sig3`).
pub fn fmt_fps_number(fps: f64) -> String {
    if fps >= 100.0 { format!("{fps:.0}") } else { crate::units::sig3(fps) }
}

/// Compact display text for tight rows: `"{n} FPS"` with `n` from [`fmt_fps_number`].
pub fn fmt_fps_compact(fps: f64) -> String {
    format!("{} FPS", fmt_fps_number(fps))
}

/// One-line legend for lists that use [`fmt_fps_compact`].
pub const FPS_LEGEND: &str = "FPS: derived wall-clock frames per second of a GPU Raster or GPU Ray run (display only)";

/// Display text: `"{n} FPS (wall clock)"` with `n` from [`fmt_fps_number`].
pub fn fmt_fps(fps: f64) -> String {
    format!("{} (wall clock)", fmt_fps_compact(fps))
}

/// `rate` unchanged when `fps` is None, else `format!("{rate} · {}", fmt_fps(fps))` (U+00B7 middle dot, spaces around).
pub fn with_fps(rate: String, fps: Option<f64>) -> String {
    match fps {
        Some(f) => format!("{rate} · {}", fmt_fps(f)),
        None => rate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn raster_frame_is_width_times_height_for_both_apis() {
        for api in ["d3d12", "vulkan"] {
            let p = json!({ "api": api, "width": 1000, "height": 500 });
            assert_eq!(ops_per_frame("gpu.raster", &p), Some(500_000));
            assert_eq!(derived_fps("gpu.raster", Some(&p), 1.0e9), Some(2000.0));
        }
    }

    #[test]
    fn ray_frame_is_width_times_height_times_rays_for_both_apis() {
        for api in ["d3d12", "vulkan"] {
            let p = json!({ "api": api, "width": 1000, "height": 500, "rays": 4 });
            assert_eq!(ops_per_frame("gpu.ray", &p), Some(2_000_000));
            assert_eq!(derived_fps("gpu.ray", Some(&p), 4.0e9), Some(2000.0));
        }
    }

    #[test]
    fn missing_params_give_none() {
        assert_eq!(derived_fps("gpu.raster", None, 1.0e9), None);
        assert_eq!(derived_fps("gpu.ray", None, 1.0e9), None);
        assert_eq!(ops_per_frame("gpu.raster", &json!({ "height": 500 })), None);
        assert_eq!(ops_per_frame("gpu.raster", &json!({ "width": 1000 })), None);
        assert_eq!(ops_per_frame("gpu.ray", &json!({ "height": 500, "rays": 4 })), None);
        assert_eq!(ops_per_frame("gpu.ray", &json!({ "width": 1000, "rays": 4 })), None);
        assert_eq!(ops_per_frame("gpu.ray", &json!({ "width": 1000, "height": 500 })), None);
        assert_eq!(ops_per_frame("gpu.raster", &json!({})), None);
        assert_eq!(ops_per_frame("gpu.raster", &Value::Null), None);
        // Raster ignores rays.
        assert_eq!(ops_per_frame("gpu.raster", &json!({ "width": 10, "height": 5 })), Some(50));
    }

    #[test]
    fn zero_params_give_none() {
        assert_eq!(ops_per_frame("gpu.raster", &json!({ "width": 0, "height": 500 })), None);
        assert_eq!(ops_per_frame("gpu.raster", &json!({ "width": 1000, "height": 0 })), None);
        assert_eq!(ops_per_frame("gpu.ray", &json!({ "width": 1000, "height": 500, "rays": 0 })), None);
        assert_eq!(ops_per_frame("gpu.ray", &json!({ "width": 0, "height": 500, "rays": 4 })), None);
    }

    #[test]
    fn non_unsigned_integer_params_give_none() {
        assert_eq!(ops_per_frame("gpu.raster", &json!({ "width": "1000", "height": 500 })), None);
        assert_eq!(ops_per_frame("gpu.raster", &json!({ "width": 1000.5, "height": 500 })), None);
        assert_eq!(ops_per_frame("gpu.raster", &json!({ "width": -1000, "height": 500 })), None);
        assert_eq!(ops_per_frame("gpu.ray", &json!({ "width": 10, "height": 5, "rays": "4" })), None);
        assert_eq!(ops_per_frame("gpu.ray", &json!({ "width": 10, "height": 5, "rays": -4 })), None);
    }

    #[test]
    fn overflow_gives_none() {
        let big = u64::MAX;
        assert_eq!(ops_per_frame("gpu.raster", &json!({ "width": big, "height": big })), None);
        assert_eq!(ops_per_frame("gpu.ray", &json!({ "width": big, "height": 2, "rays": 2 })), None);
        assert_eq!(ops_per_frame("gpu.ray", &json!({ "width": 2, "height": 2, "rays": big })), None);
    }

    #[test]
    fn unusable_rates_give_none() {
        let p = json!({ "width": 1000, "height": 500 });
        for v in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(derived_fps("gpu.raster", Some(&p), v), None, "{v}");
        }
    }

    #[test]
    fn other_workloads_give_none() {
        let p = json!({ "width": 1000, "height": 500, "rays": 4 });
        for id in ["gpu.compute", "cpu.heat", "sys.combined", "gpu.acme.raster", "gpu.raster.x", ""] {
            assert_eq!(ops_per_frame(id, &p), None, "{id}");
            assert_eq!(derived_fps(id, Some(&p), 1.0e9), None, "{id}");
        }
    }

    #[test]
    fn fps_text() {
        assert_eq!(fmt_fps(2214.4), "2214 FPS (wall clock)");
        assert_eq!(fmt_fps(12.345), format!("{} FPS (wall clock)", crate::units::sig3(12.345)));
        assert_eq!(fmt_fps_number(100.0), "100");
        assert_eq!(fmt_fps_number(99.96), crate::units::sig3(99.96));
    }

    #[test]
    fn fps_of_divides_and_guards() {
        assert_eq!(fps_of(Some(500_000), 1.0e9), Some(2000.0));
        assert_eq!(fps_of(None, 1.0e9), None);
        assert_eq!(fps_of(Some(0), 1.0e9), None);
        for v in [0.0, f64::NAN, -1.0, f64::INFINITY] {
            assert_eq!(fps_of(Some(10), v), None, "{v}");
        }
    }

    #[test]
    fn compact_fps_text() {
        assert_eq!(fmt_fps_compact(2214.4), "2214 FPS");
    }

    #[test]
    fn with_fps_appends_only_when_known() {
        assert_eq!(with_fps("5 G pixel/s".into(), None), "5 G pixel/s");
        assert_eq!(with_fps("5 G pixel/s".into(), Some(2214.4)), "5 G pixel/s · 2214 FPS (wall clock)");
    }
}
