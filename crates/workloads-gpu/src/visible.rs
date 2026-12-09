//! Safe helpers of the visible mode of `gpu.raster` and `gpu.ray`: the window fit, the FPS meter and the window titles.
//! No Win32 and no GPU code here (see `d3d12::window` and the backends' `present`).
use std::time::Instant;

/// Smallest client side the window is ever given.
#[cfg_attr(not(windows), allow(dead_code))] // only the Windows window code uses `fit_client`
const MIN_CLIENT: u32 = 64;

/// The client size of the window for a `w` x `h` frame on a work area of `work_w` x `work_h` pixels: the frame size
/// scaled down (never up) to at most 80% of the work area on each axis, keeping the aspect ratio, each side >= 64.
#[cfg_attr(not(windows), allow(dead_code))] // only the Windows window code uses it
pub(crate) fn fit_client(w: u32, h: u32, work_w: u32, work_h: u32) -> (u32, u32) {
    let (wf, hf) = (f64::from(w.max(1)), f64::from(h.max(1)));
    let scale = (0.8 * f64::from(work_w) / wf).min(0.8 * f64::from(work_h) / hf).min(1.0);
    let side = |v: f64| ((v * scale).round() as u32).max(MIN_CLIENT);
    (side(wf), side(hf))
}

/// Frames per second between two consecutive title updates.
pub(crate) struct FpsMeter {
    last: Option<Instant>,
}

impl FpsMeter {
    pub(crate) fn new() -> Self {
        FpsMeter { last: None }
    }

    /// `frames` / the seconds since the previous tick (the first tick: since `start`). Returns frames per second.
    pub(crate) fn tick(&mut self, start: Instant, frames: u32) -> f64 {
        self.tick_at(start, Instant::now(), frames)
    }

    /// `tick` with an explicit "now".
    fn tick_at(&mut self, start: Instant, now: Instant, frames: u32) -> f64 {
        let since = self.last.unwrap_or(start);
        self.last = Some(now);
        let secs = now.saturating_duration_since(since).as_secs_f64().max(1e-9);
        f64::from(frames) / secs
    }
}

/// The FPS part of a title: "{fps:.1} FPS", or "measuring FPS" before the first measurement.
fn fps_text(fps: Option<f64>) -> String {
    match fps {
        Some(f) => format!("{f:.1} FPS"),
        None => "measuring FPS".to_string(),
    }
}

/// Window title of gpu.raster.
pub(crate) fn raster_title(api: &str, w: u32, h: u32, fps: Option<f64>) -> String {
    format!("Stressbench \u{b7} GPU Raster ({api}) \u{b7} {w}\u{d7}{h} \u{b7} {}", fps_text(fps))
}

/// Window title of gpu.ray.
pub(crate) fn ray_title(api: &str, w: u32, h: u32, rays: u32, fps: Option<f64>) -> String {
    format!(
        "Stressbench \u{b7} GPU Ray ({api}) \u{b7} {w}\u{d7}{h} \u{b7} {rays} rays/pixel \u{b7} {}",
        fps_text(fps)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn fit_client_keeps_small_frames_and_shrinks_big_ones() {
        // Fits in 80% of the work area: unchanged.
        assert_eq!(fit_client(640, 360, 1920, 1080), (640, 360));
        assert_eq!(fit_client(1536, 864, 1920, 1080), (1536, 864));
        // 2560x1440 on a 1920x1080 work area: scale 0.6 (80% of 1920 / 2560).
        assert_eq!(fit_client(2560, 1440, 1920, 1080), (1536, 864));
        // The tighter axis decides; the aspect ratio is kept.
        assert_eq!(fit_client(1000, 1000, 2000, 500), (400, 400));
        // 8K on a small work area.
        let (w, h) = fit_client(7680, 4320, 1280, 720);
        assert_eq!((w, h), (1024, 576));
    }

    #[test]
    fn fit_client_never_goes_below_64() {
        assert_eq!(fit_client(64, 64, 10, 10), (64, 64));
        assert_eq!(fit_client(7680, 64, 100, 100), (80, 64));
        assert_eq!(fit_client(640, 360, 0, 0), (64, 64));
    }

    #[test]
    fn fps_meter_measures_since_start_then_since_previous_tick() {
        let t0 = Instant::now();
        let mut m = FpsMeter::new();
        // First tick: 30 frames over the 0.5 s since `start`.
        let f1 = m.tick_at(t0, t0 + Duration::from_millis(500), 30);
        assert!((f1 - 60.0).abs() < 1e-6, "{f1}");
        // Second tick: 10 frames over the 0.25 s since the previous tick.
        let f2 = m.tick_at(t0, t0 + Duration::from_millis(750), 10);
        assert!((f2 - 40.0).abs() < 1e-6, "{f2}");
        // A zero interval does not divide by zero.
        let f3 = m.tick_at(t0, t0 + Duration::from_millis(750), 5);
        assert!(f3.is_finite() && f3 > 0.0, "{f3}");
        // The public tick uses the real clock.
        let f4 = FpsMeter::new().tick(Instant::now(), 1);
        assert!(f4.is_finite() && f4 > 0.0);
    }

    #[test]
    fn raster_title_text() {
        assert_eq!(
            raster_title("Vulkan", 2560, 1440, Some(125.04)),
            "Stressbench \u{b7} GPU Raster (Vulkan) \u{b7} 2560\u{d7}1440 \u{b7} 125.0 FPS"
        );
        assert_eq!(
            raster_title("Direct3D 12", 640, 360, None),
            "Stressbench \u{b7} GPU Raster (Direct3D 12) \u{b7} 640\u{d7}360 \u{b7} measuring FPS"
        );
    }

    #[test]
    fn ray_title_text() {
        assert_eq!(
            ray_title("Direct3D 12", 2560, 1440, 26, Some(133.26)),
            "Stressbench \u{b7} GPU Ray (Direct3D 12) \u{b7} 2560\u{d7}1440 \u{b7} 26 rays/pixel \u{b7} 133.3 FPS"
        );
        assert_eq!(
            ray_title("Vulkan", 640, 360, 4, None),
            "Stressbench \u{b7} GPU Ray (Vulkan) \u{b7} 640\u{d7}360 \u{b7} 4 rays/pixel \u{b7} measuring FPS"
        );
    }
}
