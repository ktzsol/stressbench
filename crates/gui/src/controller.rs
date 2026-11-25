//! Run controller: owns the engine and the run handle, and drains events on a pump thread
//! so the UI never has to (a minimized window cannot let the unbounded channel grow).
use crate::live::{LiveRun, LiveStatus};
use engine::{Engine, Registry, RunEvent, RunHandle, RunSpec};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use telemetry::TelemetryProvider;
use telemetry::synthetic::SyntheticProvider;
use workload_api::Descriptor;

/// Live state shared between the pump thread and the UI.
pub type SharedLive = Arc<Mutex<LiveRun>>;

/// Starts, stops and observes runs.
pub struct RunController {
    engine: Engine,
    handle: Option<RunHandle>,
    pump: Option<JoinHandle<()>>,
    live: Option<SharedLive>,
}

/// Locks the live state, recovering from poisoning.
pub fn lock_live(l: &SharedLive) -> MutexGuard<'_, LiveRun> {
    l.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Registry with all built-in CPU workloads.
pub fn default_registry() -> Result<Registry, String> {
    let mut r = Registry::new();
    for f in workloads_cpu::factories() {
        r.register(f).map_err(|e| e.to_string())?;
    }
    Ok(r)
}

fn is_finished(ev: &RunEvent) -> bool {
    matches!(ev, RunEvent::Finished(_))
}

impl RunController {
    /// Controller over `registry`.
    pub fn new(registry: Registry) -> Self {
        Self {
            engine: Engine::new(registry),
            handle: None,
            pump: None,
            live: None,
        }
    }

    /// Descriptors of all registered workloads.
    pub fn descriptors(&self) -> Vec<Descriptor> {
        self.engine.registry().list()
    }

    /// True from `start` until the run has been reaped by `poll`/`shutdown`.
    pub fn is_running(&self) -> bool {
        self.handle.is_some()
    }

    /// Live state of the current or last run.
    pub fn live(&self) -> Option<SharedLive> {
        self.live.clone()
    }

    /// Starts a run with the synthetic telemetry provider.
    pub fn start(&mut self, spec: RunSpec) -> Result<(), String> {
        if self.is_running() {
            return Err("a run is already active".into());
        }
        let threads = if spec.threads == 0 {
            std::thread::available_parallelism().map_or(1, |n| u32::try_from(n.get()).unwrap_or(1))
        } else {
            spec.threads
        };
        let providers = vec![
            Box::new(SyntheticProvider::new(spec.seed, threads)) as Box<dyn TelemetryProvider>
        ];
        let handle = self
            .engine
            .start(spec, providers)
            .map_err(|e| e.to_string())?;
        let live: SharedLive = Arc::new(Mutex::new(LiveRun::new()));
        let rx = handle.events().clone();
        let pump_live = Arc::clone(&live);
        let pump = std::thread::Builder::new()
            .name("gui-event-pump".into())
            .spawn(move || {
                while let Ok(first) = rx.recv() {
                    let mut batch = vec![first];
                    while batch.len() < 4_096 && !batch.last().is_some_and(is_finished) {
                        match rx.try_recv() {
                            Ok(ev) => batch.push(ev),
                            Err(_) => break,
                        }
                    }
                    let done = batch.iter().any(is_finished);
                    {
                        let mut l = lock_live(&pump_live);
                        for ev in &batch {
                            l.apply(ev);
                        }
                    }
                    if done {
                        break;
                    }
                }
            });
        let pump = match pump {
            Ok(p) => p,
            Err(e) => {
                handle.cancel();
                // The coordinator is already running; reap it off-thread so the UI does not block.
                std::thread::spawn(move || drop(handle.join()));
                return Err(format!("failed to spawn event pump: {e}"));
            }
        };
        self.handle = Some(handle);
        self.pump = Some(pump);
        self.live = Some(live);
        Ok(())
    }

    /// Housekeeping: reaps the run once the pump has finished. Never drains events.
    pub fn poll(&mut self) {
        let finished = self.pump.as_ref().is_some_and(JoinHandle::is_finished);
        if !finished {
            return;
        }
        if let Some(p) = self.pump.take() {
            let _ = p.join();
        }
        let Some(handle) = self.handle.take() else {
            return;
        };
        let still_running = self
            .live
            .as_ref()
            .is_some_and(|l| matches!(lock_live(l).status, LiveStatus::Running));
        if still_running {
            // Channel disconnected without Finished: the coordinator is gone, so join returns at once.
            let summary = handle.join();
            if let Some(l) = &self.live {
                lock_live(l).apply(&RunEvent::Finished(summary));
            }
        } else {
            std::thread::spawn(move || drop(handle.join()));
        }
    }

    /// Requests cancellation of the active run.
    pub fn stop(&self) {
        if let Some(h) = &self.handle {
            h.cancel();
        }
    }

    /// Cancels and blocks until the run and the pump have finished.
    pub fn shutdown(&mut self) {
        let Some(handle) = self.handle.take() else {
            return;
        };
        handle.cancel();
        if let Some(p) = self.pump.take() {
            let _ = p.join();
        }
        let summary = handle.join();
        if let Some(l) = &self.live {
            let mut g = lock_live(l);
            if matches!(g.status, LiveStatus::Running) {
                g.apply(&RunEvent::Finished(summary));
            }
        }
    }
}
