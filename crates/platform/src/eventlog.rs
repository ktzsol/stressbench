//! Windows Event Log access: a pull subscription (signal event, no callback) and one-shot queries.
use crate::PlatformError;
use windows::Win32::Foundation::{CloseHandle, ERROR_INSUFFICIENT_BUFFER, ERROR_NO_MORE_ITEMS, ERROR_TIMEOUT, HANDLE, WAIT_OBJECT_0};
use windows::Win32::System::EventLog::{
    EVT_HANDLE, EvtClose, EvtNext, EvtQuery, EvtQueryChannelPath, EvtQueryReverseDirection, EvtRender, EvtRenderEventXml,
    EvtSubscribe, EvtSubscribeToFutureEvents,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{HRESULT, PCWSTR};

const BATCH: usize = 16;

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn is_end(e: &windows::core::Error) -> bool {
    // Empirically (burst and cap-path tests) EvtNext on an empty subscription queue, whether signalled or forced via
    // `pending`, yields ERROR_NO_MORE_ITEMS, never ERROR_INVALID_OPERATION, so no special case is needed.
    e.code() == HRESULT::from_win32(ERROR_NO_MORE_ITEMS.0) || e.code() == HRESULT::from_win32(ERROR_TIMEOUT.0)
}

/// Closes an event handle on drop.
struct EvtGuard(isize);

impl Drop for EvtGuard {
    fn drop(&mut self) {
        // SAFETY: the handle was returned by EvtNext/EvtSubscribe/EvtQuery and is closed exactly once; errors ignored.
        let _ = unsafe { EvtClose(EVT_HANDLE(self.0)) };
    }
}

fn render_xml(h: isize) -> Result<String, PlatformError> {
    let mut used = 0u32;
    let mut props = 0u32;
    // SAFETY: probing call with a zero-sized buffer; `used` and `props` are valid out pointers.
    let probe = unsafe { EvtRender(None, EVT_HANDLE(h), EvtRenderEventXml.0, 0, None, &mut used, &mut props) };
    match probe {
        Ok(()) => {}
        Err(e) if e.code() == HRESULT::from_win32(ERROR_INSUFFICIENT_BUFFER.0) => {}
        Err(e) => return Err(PlatformError::win32("EvtRender", e)),
    }
    let units = (used as usize).div_ceil(2).max(1);
    let mut buf = vec![0u16; units];
    let size = u32::try_from(buf.len() * 2).unwrap_or(u32::MAX);
    // SAFETY: `buf` is a valid writable allocation of `size` bytes; `used` and `props` are valid out pointers.
    unsafe { EvtRender(None, EVT_HANDLE(h), EvtRenderEventXml.0, size, Some(buf.as_mut_ptr().cast()), &mut used, &mut props) }
        .map_err(|e| PlatformError::win32("EvtRender", e))?;
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    Ok(String::from_utf16_lossy(&buf[..end]))
}

/// Pull batches from `result` (EvtNext) and render each event; render failures skip the event.
/// On Err, events pulled so far remain in `out`. Every returned handle is rendered (a batch may take `out` past `max`).
fn pull(result: isize, timeout_ms: u32, max: usize, out: &mut Vec<String>) -> Result<bool, PlatformError> {
    // Returns Ok(true) when the result set is exhausted (no more items / timeout), Ok(false) when `max` was reached.
    while out.len() < max {
        let mut handles = [0isize; BATCH];
        let mut returned = 0u32;
        // SAFETY: `handles` is a valid buffer of BATCH slots; `returned` is a valid out pointer.
        let r = unsafe { EvtNext(EVT_HANDLE(result), &mut handles, timeout_ms, 0, &mut returned) };
        let n = (returned as usize).min(BATCH);
        let guards: Vec<EvtGuard> = handles[..n].iter().map(|&h| EvtGuard(h)).collect();
        for g in &guards {
            if let Ok(x) = render_xml(g.0) {
                out.push(x);
            }
        }
        drop(guards);
        match r {
            Ok(()) => {}
            Err(e) if is_end(&e) => return Ok(true),
            Err(e) => return Err(PlatformError::win32("EvtNext", e)),
        }
    }
    Ok(false)
}

/// Pull subscription to an event channel (signal-event model, no callback).
pub struct EventSubscription {
    sub: EVT_HANDLE,
    signal: HANDLE,
    /// EvtNext must be called (a) once right after subscribing to arm the signal and (b) again whenever the last
    /// drain stopped at `max` (the signal was consumed but events may remain).
    pending: bool,
    /// A non-end EvtNext failure that happened after events were already pulled; returned by the next `drain`.
    deferred_err: Option<PlatformError>,
}

// SAFETY: EVT handles and kernel event handles are not thread-affine; the struct is only used through `&mut self`.
unsafe impl Send for EventSubscription {}

impl EventSubscription {
    /// Subscribe to future events of `channel` matching `xpath`.
    pub fn subscribe(channel: &str, xpath: &str) -> Result<Self, PlatformError> {
        // SAFETY: no security attributes and no name; auto-reset, initially non-signalled.
        let signal = unsafe { CreateEventW(None, false, false, PCWSTR::null()) }.map_err(|e| PlatformError::win32("CreateEventW", e))?;
        let (ch, q) = (wide(channel), wide(xpath));
        // SAFETY: `ch` and `q` are NUL-terminated UTF-16 strings that outlive the call; `signal` is a valid event
        // handle; no callback and no context are passed, so nothing outlives this call.
        let sub = unsafe {
            EvtSubscribe(None, Some(signal), PCWSTR(ch.as_ptr()), PCWSTR(q.as_ptr()), None, None, None, EvtSubscribeToFutureEvents.0)
        };
        match sub {
            Ok(sub) => Ok(Self { sub, signal, pending: true, deferred_err: None }),
            Err(e) => {
                // SAFETY: `signal` was created above and is closed exactly once.
                let _ = unsafe { CloseHandle(signal) };
                Err(PlatformError::win32("EvtSubscribe", e))
            }
        }
    }

    /// Non-blocking: render up to `max` queued events as XML.
    pub fn drain(&mut self, max: usize) -> Result<Vec<String>, PlatformError> {
        if let Some(e) = self.deferred_err.take() {
            self.pending = true;
            return Err(e);
        }
        // Gate on the auto-reset signal so idle polls skip the EvtNext call; `pending` forces a call when the signal
        // may have been consumed already (first call, or the last drain stopped at `max`). Empirically a forced call
        // on an empty queue returns ERROR_NO_MORE_ITEMS (see is_end), not ERROR_INVALID_OPERATION.
        // SAFETY: `signal` is a valid event handle owned by `self`; a zero timeout never blocks.
        let signalled = unsafe { WaitForSingleObject(self.signal, 0) } == WAIT_OBJECT_0;
        if !signalled && !self.pending {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        match pull(self.sub.0, 0, max, &mut out) {
            Ok(exhausted) => {
                self.pending = !exhausted;
                Ok(out)
            }
            Err(e) if out.is_empty() => {
                self.pending = true;
                Err(e)
            }
            Err(e) => {
                self.deferred_err = Some(e);
                self.pending = true;
                Ok(out)
            }
        }
    }
}

impl Drop for EventSubscription {
    fn drop(&mut self) {
        // SAFETY: both handles are valid and closed exactly once; errors ignored.
        unsafe {
            let _ = EvtClose(self.sub);
            let _ = CloseHandle(self.signal);
        }
    }
}

/// One-shot query of `channel` with `xpath`; at most `max` events as XML.
pub fn query_xml(channel: &str, xpath: &str, max: usize, newest_first: bool) -> Result<Vec<String>, PlatformError> {
    let (ch, q) = (wide(channel), wide(xpath));
    let mut flags = EvtQueryChannelPath.0;
    if newest_first {
        flags |= EvtQueryReverseDirection.0;
    }
    // SAFETY: `ch` and `q` are NUL-terminated UTF-16 strings that outlive the call.
    let h = unsafe { EvtQuery(None, PCWSTR(ch.as_ptr()), PCWSTR(q.as_ptr()), flags) }.map_err(|e| PlatformError::win32("EvtQuery", e))?;
    let guard = EvtGuard(h.0);
    let mut out = Vec::new();
    pull(guard.0, 1000, max, &mut out)?;
    out.truncate(max);
    Ok(out)
}
