//! Chart soak spike: 12 synthetic series at 10 Hz through egui_plot with a bounded ring buffer and
//! min/max decimation. Logs frame CPU time and process memory to CSV and prints a PASS/FAIL verdict.
#![forbid(unsafe_code)]

use std::fs::File;
use std::io::Write as _;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, bounded};
use eframe::egui;
use egui_plot::{Line, Plot, PlotBounds, PlotPoint, PlotPoints};
use gui::ring::RingSeries;

const USAGE: &str = "usage: chart-soak [--series N (1..=64)] [--rate-hz F] [--duration-secs S] \
[--window-secs S] [--fps F (default 60)] [--out PATH] [--no-exit]";
const ROW_INTERVAL_S: f64 = 10.0;
const HEADER: &str = "elapsed_s,samples_per_series,frames,fps,cpu_ms_p50,cpu_ms_p99,cpu_ms_max,decimate_ms_p99,\
egui_ms_p99,points_per_frame,working_set_mb,private_mb,peak_working_set_mb";

#[derive(Clone)]
struct Args {
    series: usize,
    rate_hz: f64,
    duration_secs: f64,
    window_secs: f64,
    out: String,
    no_exit: bool,
    fps: f64,
}

fn usage_exit(msg: &str) -> ! {
    eprintln!("{msg}\n{USAGE}");
    std::process::exit(2);
}

fn parse_args() -> Args {
    let unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut a = Args {
        series: 12,
        rate_hz: 10.0,
        duration_secs: 7200.0,
        window_secs: 60.0,
        out: format!("chart-soak-{unix}.csv"),
        no_exit: false,
        fps: 60.0,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        if flag == "--no-exit" {
            a.no_exit = true;
            continue;
        }
        if !matches!(
            flag.as_str(),
            "--series" | "--rate-hz" | "--duration-secs" | "--window-secs" | "--out" | "--fps"
        ) {
            usage_exit(&format!("unknown flag: {flag}"));
        }
        let Some(val) = it.next() else {
            usage_exit(&format!("missing value for {flag}"))
        };
        let num = |v: &str| v.parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.0);
        match flag.as_str() {
            "--series" => match val.parse::<usize>() {
                Ok(n) if (1..=64).contains(&n) => a.series = n,
                _ => usage_exit(&format!("bad value for --series: {val}")),
            },
            "--rate-hz" => a.rate_hz = num(&val).unwrap_or_else(|| usage_exit("bad --rate-hz")),
            "--duration-secs" => {
                a.duration_secs = num(&val).unwrap_or_else(|| usage_exit("bad --duration-secs"))
            }
            "--window-secs" => {
                a.window_secs = num(&val).unwrap_or_else(|| usage_exit("bad --window-secs"))
            }
            "--fps" => a.fps = num(&val).unwrap_or_else(|| usage_exit("bad --fps")),
            _ => a.out = val,
        }
    }
    a
}

// ---------------------------------------------------------------- synthetic data

struct Xorshift(u64);
impl Xorshift {
    fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Spawns the producer: one `(t, values)` message per tick, deadline-scheduled, bounded channel.
fn spawn_producer(a: &Args, start: Instant) -> Receiver<(f64, Vec<f64>)> {
    let (tx, rx) = bounded::<(f64, Vec<f64>)>(1024);
    let (n, period, duration) = (
        a.series,
        Duration::from_secs_f64(1.0 / a.rate_hz),
        a.duration_secs,
    );
    std::thread::spawn(move || {
        let mut rng = Xorshift(0x9E37_79B9_7F4A_7C15);
        let mut next = Instant::now();
        loop {
            let t = next.saturating_duration_since(start).as_secs_f64();
            if t > duration {
                break;
            }
            let values: Vec<f64> = (0..n)
                .map(|i| {
                    let (base, amp, per) =
                        (10.0 * i as f64, 3.0 + (i % 3) as f64, 20.0 + 7.0 * i as f64);
                    base + amp * (std::f64::consts::TAU * t / per).sin() + (rng.next_f64() - 0.5)
                })
                .collect();
            if tx.send((t, values)).is_err() {
                break;
            }
            next += period;
            std::thread::sleep(next.saturating_duration_since(Instant::now()));
        }
    });
    rx
}

// ---------------------------------------------------------------- metrics

fn percentile(v: &mut [f32], p: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f32::total_cmp);
    let rank = ((p * v.len() as f64).ceil() as usize).clamp(1, v.len());
    Some(v[rank - 1] as f64)
}

#[derive(Clone, Default)]
struct Row {
    elapsed_s: f64,
    samples: usize,
    frames: u64,
    fps: f64,
    cpu_p50: Option<f64>,
    cpu_p99: Option<f64>,
    cpu_max: Option<f64>,
    dec_p99: Option<f64>,
    egui_p99: Option<f64>,
    points_per_frame: f64,
    ws_mb: Option<f64>,
    private_mb: Option<f64>,
    peak_mb: Option<f64>,
}

fn opt(v: Option<f64>) -> String {
    v.map(|x| format!("{x:.3}")).unwrap_or_default()
}

impl Row {
    fn csv(&self) -> String {
        format!(
            "{:.1},{},{},{:.2},{},{},{},{},{},{:.1},{},{},{}",
            self.elapsed_s,
            self.samples,
            self.frames,
            self.fps,
            opt(self.cpu_p50),
            opt(self.cpu_p99),
            opt(self.cpu_max),
            opt(self.dec_p99),
            opt(self.egui_p99),
            self.points_per_frame,
            opt(self.ws_mb),
            opt(self.private_mb),
            opt(self.peak_mb)
        )
    }
}

fn med(rows: &[&Row], f: &dyn Fn(&Row) -> Option<f64>) -> Option<f64> {
    let mut v: Vec<f64> = rows.iter().filter_map(|r| f(r)).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    Some(v[v.len() / 2])
}

/// Builds the summary lines (the last one is the verdict) from all rows. Never panics.
fn summarize(rows: &[Row]) -> Vec<String> {
    let last = rows.last().map_or(0.0, |r| r.elapsed_s);
    let (warm, end): (Vec<&Row>, Vec<&Row>) = if last >= 1800.0 {
        (
            rows.iter()
                .filter(|r| (600.0..1200.0).contains(&r.elapsed_s))
                .collect(),
            rows.iter().filter(|r| r.elapsed_s > last - 600.0).collect(),
        )
    } else {
        let third = (rows.len() / 3).max(1).min(rows.len());
        (
            rows.iter().take(third).collect(),
            rows.iter().skip(rows.len() - third).collect(),
        )
    };
    let mut out = vec![format!(
        "SUMMARY: {} rows, warm-up span {} rows, end span {} rows",
        rows.len(),
        warm.len(),
        end.len()
    )];
    let usable = |s: &[&Row]| s.iter().any(|r| r.private_mb.is_some());
    if rows.is_empty() || !usable(&warm) || !usable(&end) {
        out.push("VERDICT: FAIL (no data)".into());
        return out;
    }
    let mut pair = |name: &str, f: &dyn Fn(&Row) -> Option<f64>| {
        let (w, e) = (med(&warm, f), med(&end, f));
        out.push(format!("  {name}: warm-up {} -> end {}", opt(w), opt(e)));
        (w, e)
    };
    pair("working_set_mb (info only)", &|r| r.ws_mb);
    let (pv_w, pv_e) = pair("private_mb", &|r| r.private_mb);
    let (_, cpu_e) = pair("cpu_ms_p99", &|r| r.cpu_p99);
    pair("decimate_ms_p99", &|r| r.dec_p99);
    let (eg_w, eg_e) = pair("egui_ms_p99", &|r| r.egui_p99);
    let mut reasons = Vec::new();
    if let (Some(w), Some(e)) = (pv_w, pv_e) {
        let g = e - w;
        out.push(format!(
            "  private growth: {g:.3} MB ({:.1}%)",
            if w > 0.0 { 100.0 * g / w } else { 0.0 }
        ));
        if g > 32.0 || g > 0.10 * w {
            reasons.push(format!("private growth {g:.1} MB"));
        }
    }
    match cpu_e {
        Some(e) if e > 8.0 => reasons.push(format!("cpu_ms_p99 {e:.2} > 8.0")),
        None => reasons.push("no cpu data".into()),
        _ => {}
    }
    if let (Some(w), Some(e)) = (eg_w, eg_e)
        && e > 1.5 * w
    {
        reasons.push(format!("egui_ms_p99 {e:.3} > 1.5x {w:.3}"));
    }
    out.push(if reasons.is_empty() {
        "VERDICT: PASS".into()
    } else {
        format!("VERDICT: FAIL ({})", reasons.join("; "))
    });
    out
}

// ---------------------------------------------------------------- app

#[derive(Default)]
struct Interval {
    cpu: Vec<f32>,
    dec: Vec<f32>,
    egui: Vec<f32>,
    frames: u64,
    points: u64,
}

struct SoakApp {
    args: Args,
    start: Instant,
    rx: Receiver<(f64, Vec<f64>)>,
    rings: Vec<RingSeries>,
    /// `scratch[plot][series]`: reusable decimation output buffers.
    scratch: [Vec<Vec<PlotPoint>>; 2],
    reserved_cols: usize,
    csv: File,
    iv: Interval,
    iv_start_s: f64,
    last_dec_ms: f32,
    last_points: u64,
    rows: Vec<Row>,
    overlay: String,
    finished: bool,
}

fn mb(b: u64) -> f64 {
    b as f64 / (1024.0 * 1024.0)
}

fn line_color(i: usize) -> egui::Color32 {
    egui::Color32::from(egui::ecolor::Hsva::new(
        (i as f32 * 0.137).fract(),
        0.8,
        0.9,
        1.0,
    ))
}

impl SoakApp {
    fn emit_row(&mut self, now_s: f64) {
        let span = (now_s - self.iv_start_s).max(1e-6);
        let iv = std::mem::take(&mut self.iv);
        let (mut cpu, mut dec, mut egui_v) = (iv.cpu, iv.dec, iv.egui);
        let mem = platform::process_memory().ok();
        let row = Row {
            elapsed_s: now_s,
            samples: self.rings.first().map_or(0, RingSeries::len),
            frames: iv.frames,
            fps: iv.frames as f64 / span,
            cpu_p50: percentile(&mut cpu, 0.50),
            cpu_p99: percentile(&mut cpu, 0.99),
            cpu_max: percentile(&mut cpu, 1.0),
            dec_p99: percentile(&mut dec, 0.99),
            egui_p99: percentile(&mut egui_v, 0.99),
            points_per_frame: if iv.frames > 0 {
                iv.points as f64 / iv.frames as f64
            } else {
                0.0
            },
            ws_mb: mem.map(|m| mb(m.working_set_bytes)),
            private_mb: mem.map(|m| mb(m.private_bytes)),
            peak_mb: mem.map(|m| mb(m.peak_working_set_bytes)),
        };
        let _ = writeln!(self.csv, "{}", row.csv());
        let _ = self.csv.flush();
        self.overlay = format!(
            "t={:.0}s fps={:.1} cpu p50/p99/max={}/{}/{} ms decimate p99={} ms egui p99={} ms pts/frame={:.0} \
             ws={} MB private={} MB",
            row.elapsed_s,
            row.fps,
            opt(row.cpu_p50),
            opt(row.cpu_p99),
            opt(row.cpu_max),
            opt(row.dec_p99),
            opt(row.egui_p99),
            row.points_per_frame,
            opt(row.ws_mb),
            opt(row.private_mb)
        );
        self.rows.push(row);
        self.iv_start_s = now_s;
    }

    fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        let now_s = self.start.elapsed().as_secs_f64();
        if now_s - self.iv_start_s >= 1.0 && self.iv.frames >= 1 {
            self.emit_row(now_s);
        }
        let lines = summarize(&self.rows);
        for l in &lines {
            println!("{l}");
            let _ = writeln!(self.csv, "# {l}");
        }
        let _ = self.csv.flush();
    }
}

impl eframe::App for SoakApp {
    fn logic(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        // Runs every frame, also while hidden/minimized: all bookkeeping lives here.
        ctx.request_repaint_after(Duration::from_secs(1));
        while let Ok((t, vals)) = self.rx.try_recv() {
            for (ring, v) in self.rings.iter_mut().zip(vals) {
                ring.push(t, v);
            }
        }
        if self.finished {
            return;
        }
        self.iv.frames += 1;
        self.iv.points += self.last_points;
        if let Some(cpu) = frame.info().cpu_usage {
            let cpu_ms = cpu * 1000.0;
            self.iv.cpu.push(cpu_ms);
            self.iv.dec.push(self.last_dec_ms);
            self.iv.egui.push((cpu_ms - self.last_dec_ms).max(0.0));
        }
        let now_s = self.start.elapsed().as_secs_f64();
        if now_s >= self.args.duration_secs {
            self.finish();
            if !self.args.no_exit {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        } else if now_s - self.iv_start_s >= ROW_INTERVAL_S {
            self.emit_row(now_s);
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        ctx.request_repaint_after(Duration::from_secs_f64(1.0 / self.args.fps));
        let ppp = ctx.pixels_per_point();
        egui::CentralPanel::default().show(ui, |ui| {
            ui.label(&self.overlay);
            let spacing = ui.spacing().item_spacing.y;
            let h = ((ui.available_height() - spacing) / 2.0).max(50.0);
            let columns = ((ui.available_width() * ppp) as usize).max(1);
            if columns != self.reserved_cols {
                self.reserved_cols = columns;
                for v in self.scratch.iter_mut().flatten() {
                    v.clear();
                    v.reserve(2 * columns + 2);
                }
            }
            let (first, last) = match (self.rings[0].first_t(), self.rings[0].last_t()) {
                (Some(f), Some(l)) => (f, l),
                _ => (0.0, 0.0),
            };
            let win = self.args.window_secs;
            let full = if last > first {
                (first, last)
            } else {
                (0.0, 1.0)
            };
            let windows = [full, (last - win, last)];
            let t0 = Instant::now();
            let mut points = 0u64;
            for (p, &(x0, x1)) in windows.iter().enumerate() {
                for (ring, sc) in self.rings.iter().zip(self.scratch[p].iter_mut()) {
                    sc.clear();
                    if x1 > x0 {
                        points += ring
                            .decimate(x0, x1, columns, |t, v| sc.push(PlotPoint::new(t, v)))
                            as u64;
                    }
                }
            }
            self.last_dec_ms = t0.elapsed().as_secs_f32() * 1000.0;
            self.last_points = points;
            let (ymin, ymax) = (-6.0, 10.0 * (self.rings.len() - 1) as f64 + 6.0);
            for (p, &(x0, x1)) in windows.iter().enumerate() {
                let sc = &self.scratch[p];
                Plot::new(if p == 0 { "full history" } else { "follow" })
                    .height(h)
                    .allow_drag(false)
                    .allow_zoom(false)
                    .allow_scroll(false)
                    .allow_boxed_zoom(false)
                    .allow_double_click_reset(false)
                    .show_x(false)
                    .show_y(false)
                    .show_crosshair(false)
                    .show(ui, move |plot_ui| {
                        plot_ui.set_plot_bounds(PlotBounds::from_min_max([x0, ymin], [x1, ymax]));
                        for (i, pts) in sc.iter().enumerate() {
                            // Borrowed points: no per-frame copy (only the small series-name String allocates).
                            plot_ui.line(
                                Line::new(format!("s{i}"), PlotPoints::Borrowed(pts))
                                    .color(line_color(i))
                                    .allow_hover(false),
                            );
                        }
                    });
            }
        });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.finish();
    }
}

fn main() {
    let args = parse_args();
    let csv = match File::create(&args.out) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("cannot create {}: {e}", args.out);
            std::process::exit(1);
        }
    };
    let start = Instant::now();
    let rx = spawn_producer(&args, start);
    let cap = (args.duration_secs * args.rate_hz * 1.1).ceil() as usize + 16;
    let mut rings: Vec<RingSeries> = (0..args.series).map(|_| RingSeries::new(cap)).collect();
    rings.iter_mut().for_each(RingSeries::prefault);
    let mut app = SoakApp {
        args: args.clone(),
        start,
        rx,
        rings,
        scratch: [
            (0..args.series).map(|_| Vec::new()).collect(),
            (0..args.series).map(|_| Vec::new()).collect(),
        ],
        reserved_cols: 0,
        csv,
        iv: Interval::default(),
        iv_start_s: 0.0,
        last_dec_ms: 0.0,
        last_points: 0,
        rows: Vec::new(),
        overlay: String::from("waiting for first row..."),
        finished: false,
    };
    if let Err(e) = writeln!(app.csv, "{HEADER}") {
        eprintln!("cannot write {}: {e}", args.out);
        std::process::exit(1);
    }
    let _ = app.csv.flush();
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1200.0, 800.0])
            .with_title("chart-soak"),
        ..Default::default()
    };
    if let Err(e) = eframe::run_native("chart-soak", opts, Box::new(move |cc| {
        for w in gui::fonts::install(&cc.egui_ctx) {
            eprintln!("{w}");
        }
        Ok(Box::new(app))
    })) {
        eprintln!("eframe error: {e}");
        std::process::exit(1);
    }
}
