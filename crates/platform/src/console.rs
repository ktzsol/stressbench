//! Console control events (Ctrl+C, Ctrl+Break, window close, logoff, shutdown).
use crate::PlatformError;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;
use windows::Win32::Foundation::FALSE;
use windows::Win32::System::Console::SetConsoleCtrlHandler;
use windows::core::BOOL;

/// The closure of the registered hook; the system's handler routine runs it.
static HOOK: Mutex<Option<Box<dyn FnMut() + Send>>> = Mutex::new(None);

/// Runs the registered closure, if any. A panic of the closure is dropped: it must not cross the `extern "system"`
/// boundary of the handler routine.
fn dispatch() {
    let mut hook = HOOK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(f) = hook.as_mut() {
        let _ = catch_unwind(AssertUnwindSafe(|| f()));
    }
}

/// The handler routine the system calls on its own thread for every console control event. Returning FALSE passes the
/// event on to the handlers registered earlier and finally to the default action, so the event ends the process
/// exactly as it would without the hook.
unsafe extern "system" fn routine(_ctrl_type: u32) -> BOOL {
    dispatch();
    FALSE
}

/// Runs a closure when the console delivers a control event (Ctrl+C, Ctrl+Break, window close, logoff, shutdown), on
/// the system's handler thread, before handlers registered earlier and before the default action (which ends the
/// process without unwinding). Unregistered on drop. One hook per process at a time.
///
/// The closure runs on a system thread while the rest of the process keeps running: it must be quick (the system ends
/// the process a few seconds after a close/logoff/shutdown event) and must not wait on a lock that the thread dropping
/// the hook holds.
pub struct ConsoleCtrlHook {
    _private: (),
}

impl ConsoleCtrlHook {
    /// Registers `f` as the process's console control hook. Fails when a hook is already registered or the system
    /// refuses the handler.
    pub fn register(f: impl FnMut() + Send + 'static) -> Result<ConsoleCtrlHook, PlatformError> {
        {
            let mut hook = HOOK.lock().unwrap_or_else(|e| e.into_inner());
            if hook.is_some() {
                return Err(PlatformError::win32("SetConsoleCtrlHandler", "a console control hook is already registered"));
            }
            *hook = Some(Box::new(f));
        }
        // SAFETY: `routine` has the signature the system expects and stays valid for the life of the process.
        if let Err(e) = unsafe { SetConsoleCtrlHandler(Some(routine), true) } {
            *HOOK.lock().unwrap_or_else(|e| e.into_inner()) = None;
            return Err(PlatformError::win32("SetConsoleCtrlHandler", e));
        }
        Ok(ConsoleCtrlHook { _private: () })
    }
}

impl Drop for ConsoleCtrlHook {
    fn drop(&mut self) {
        // SAFETY: removes the routine added by `register`; failure is ignored.
        let _ = unsafe { SetConsoleCtrlHandler(Some(routine), false) };
        // Waits for a handler that is running right now: after this returns the closure does not run again.
        *HOOK.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    // The hook is process-global: one test covers the whole life cycle. No real console event is generated (it would
    // reach the test runner).
    #[test]
    fn hook_runs_until_dropped_and_is_exclusive() {
        let n = Arc::new(AtomicU32::new(0));
        let n2 = Arc::clone(&n);
        let hook = ConsoleCtrlHook::register(move || {
            n2.fetch_add(1, Ordering::SeqCst);
        })
        .expect("register");
        dispatch();
        dispatch();
        assert_eq!(n.load(Ordering::SeqCst), 2);
        assert!(ConsoleCtrlHook::register(|| {}).is_err(), "a second hook while the first is alive");
        drop(hook);
        dispatch();
        assert_eq!(n.load(Ordering::SeqCst), 2, "no call after the hook was dropped");
        let again = ConsoleCtrlHook::register(|| panic!("a panic must not escape dispatch")).expect("register again");
        dispatch();
        drop(again);
    }
}
