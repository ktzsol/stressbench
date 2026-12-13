//! Windows platform layer: CPU topology, thread pinning and per-run system information.
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

mod acl;
mod affinity;
mod apic;
mod console;
#[cfg(windows)]
mod eventlog;
mod gpu;
mod memory;
mod mutex;
pub mod nvapi;
#[cfg(windows)]
pub mod nvme;
#[cfg(windows)]
pub mod pcie;
mod numa;
mod process;
mod smbios;
#[cfg(windows)]
mod storage;
mod sysdir;
mod sysinfo;
mod topology;

pub use acl::{Ace, classify_writable, writable_by_non_admins};
pub use affinity::{AffinityGuard, current_processor, pin_current_thread, pin_current_thread_scoped, raise_current_thread_priority};
pub use apic::apic_ids;
pub use console::ConsoleCtrlHook;
#[cfg(windows)]
pub use eventlog::{EventSubscription, query_xml};
pub use memory::{
    AllocError, MemBuffer, PageKind, PagePolicy, enable_lock_memory_privilege, large_page_minimum, large_pages_status,
    total_physical_memory,
};
pub use mutex::{NamedMutex, NamedMutexGuard};
pub use numa::{Residency, numa_node_count, numa_node_of};
pub use process::{
    Liveness, ProcessIdentity, ProcessMemory, boot_time_filetime, current_process_identity, process_liveness, process_memory,
};
pub use smbios::parse_smbios;
#[cfg(windows)]
pub use storage::{
    IoFile, IoKind, IoQueue, IoReq, IoStats, OpenOpts, StorageError, VolumeEntry, VolumeInfo, list_volumes, volume_info,
};
pub use sysdir::system_directory;
pub use sysinfo::{CpuInfo, FirmwareInfo, GpuInfo, MemoryDevice, OsInfo, SystemInfo, cached, decode_family_model};
pub use topology::{CacheDomain, CacheKind, Core, GroupInfo, RawRecord, Topology, build_topology};

use serde::{Deserialize, Serialize};

/// One logical processor: processor group plus bit index within the group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LogicalProcessor {
    /// Processor group.
    pub group: u16,
    /// Bit index within the group (0..=63).
    pub number: u8,
}

/// Platform errors.
#[derive(Debug, thiserror::Error)]
pub enum PlatformError {
    /// A Win32 call failed.
    #[error("{call}: {msg}")]
    Win32 {
        /// Call name.
        call: &'static str,
        /// Error text.
        msg: String,
    },
    /// The logical processor does not exist.
    #[error("invalid logical processor {0:?}")]
    InvalidLp(LogicalProcessor),
}

impl PlatformError {
    pub(crate) fn win32(call: &'static str, e: impl std::fmt::Display) -> Self {
        PlatformError::Win32 { call, msg: e.to_string() }
    }
}
