//! Diagnostic switches for gpu.ray (env `STRESSBENCH_RAY_DIAG`, comma-separated tokens; unset = everything off).
//! Tokens: `log`, `dump`, `noshow`, `gfxq`, `noresize`, `regolden`, `nowarm`, `dispjob`,
//! `nodispatch`, `dump1`, `prime`. Temporary instrumentation for the
//! visible-mode Vulkan verify investigation; all output goes to stderr, every line starts with `RAYDIAG `.

use std::path::PathBuf;
use std::sync::OnceLock;

/// True when `token` is listed in STRESSBENCH_RAY_DIAG. Parsed once, tokens trimmed, case-sensitive.
pub(crate) fn on(token: &str) -> bool {
    static TOKENS: OnceLock<Vec<String>> = OnceLock::new();
    TOKENS
        .get_or_init(|| {
            std::env::var("STRESSBENCH_RAY_DIAG")
                .map(|v| v.split(',').map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect())
                .unwrap_or_default()
        })
        .iter()
        .any(|t| t == token)
}

/// Directory for dumps: env STRESSBENCH_RAY_DIAG_DIR, else the system temp dir.
pub(crate) fn dir() -> PathBuf {
    std::env::var_os("STRESSBENCH_RAY_DIAG_DIR").map_or_else(std::env::temp_dir, PathBuf::from)
}
