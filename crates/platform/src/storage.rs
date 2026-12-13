//! Unbuffered, overlapped file I/O driven through an I/O completion port, for the storage workloads.
use crate::memory::{MemBuffer, PagePolicy, enable_manage_volume_privilege};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::time::Instant;
use windows::Win32::Foundation::{CloseHandle, ERROR_IO_PENDING, GENERIC_READ, GENERIC_WRITE, HANDLE};
use windows::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, CREATE_ALWAYS, CreateFileW, FILE_ALLOCATION_INFO, FILE_END_OF_FILE_INFO,
    FILE_FLAG_DELETE_ON_CLOSE, FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, FILE_FLAG_WRITE_THROUGH, FILE_FLAGS_AND_ATTRIBUTES,
    FILE_SHARE_NONE, FILE_STORAGE_INFO, FileAllocationInfo, FileEndOfFileInfo, FileStorageInfo, GetDiskFreeSpaceExW,
    GetDriveTypeW, GetFileInformationByHandle, GetFileInformationByHandleEx, GetLogicalDrives, GetVolumeInformationW,
    GetVolumePathNameW, ReadFile, SetFileInformationByHandle, SetFileValidData, WriteFile,
};
use windows::Win32::System::IO::{CancelIoEx, CreateIoCompletionPort, GetQueuedCompletionStatusEx, OVERLAPPED, OVERLAPPED_ENTRY};
use windows::core::{HRESULT, PCWSTR};

const ERROR_DISK_FULL: u32 = 0x70;
const ERROR_HANDLE_DISK_FULL: u32 = 0x27;
const INFINITE: u32 = u32::MAX;
const MAX_QD: u32 = 256;
const MAX_BLOCK: u32 = 64 << 20;
const MAX_BUFFER_BYTES: u64 = 1 << 30;
const ATTR_SPARSE: u32 = 0x200;
const ATTR_COMPRESSED: u32 = 0x800;
const ATTR_ENCRYPTED: u32 = 0x4000;

/// Which direction an I/O went.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IoKind {
    /// ReadFile.
    Read,
    /// WriteFile.
    Write,
}

/// Storage I/O errors.
#[derive(Debug, thiserror::Error)]
pub enum StorageError {
    /// Setup / submit-time failure. `disk_full` is true for ERROR_DISK_FULL / ERROR_HANDLE_DISK_FULL.
    #[error("{op}: {source}")]
    Win32 {
        /// Failing call.
        op: &'static str,
        /// OS error.
        source: windows::core::Error,
        /// The error is a disk-full condition.
        disk_full: bool,
    },
    /// A completed I/O reported a failure status.
    #[error("{kind:?} at offset {offset:#x}: {source}")]
    Io {
        /// Direction.
        kind: IoKind,
        /// File offset.
        offset: u64,
        /// OS error.
        source: windows::core::Error,
    },
    /// A completed I/O transferred fewer bytes than requested.
    #[error("{kind:?} at offset {offset:#x}: {got} of {want} bytes")]
    ShortTransfer {
        /// Direction.
        kind: IoKind,
        /// File offset.
        offset: u64,
        /// Bytes transferred.
        got: u32,
        /// Bytes requested.
        want: u32,
    },
    /// Caller bug: bad alignment, offset past EOF, queue limits, completion pointer outside the slot array.
    #[error("{0}")]
    Invalid(String),
}

fn is_code(e: &windows::core::Error, win32: u32) -> bool {
    e.code() == HRESULT::from_win32(win32)
}

fn win32_err(op: &'static str, source: windows::core::Error) -> StorageError {
    let disk_full = is_code(&source, ERROR_DISK_FULL) || is_code(&source, ERROR_HANDLE_DISK_FULL);
    StorageError::Win32 { op, source, disk_full }
}

fn wide(p: &Path) -> Vec<u16> {
    p.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
}

/// Options for [`IoFile::create`].
pub struct OpenOpts {
    /// Also set FILE_FLAG_WRITE_THROUGH (forced unit access).
    pub write_through: bool,
    /// SetFileValidData(size) after sizing (needs SeManageVolumePrivilege; best effort, see [`IoFile::valid_data_preset`]).
    ///
    /// Security: SetFileValidData skips zeroing, so not-yet-written ranges hold stale disk contents. While the process
    /// runs only this FILE_SHARE_NONE handle sees them and the workload never reads a block it did not write;
    /// DELETE_ON_CLOSE removes the file on any process exit, but after a BSOD or power loss the file survives in its
    /// folder (the temp folder by default, user-ACL'd) with stale data in its unwritten tail until the next storage
    /// run in that folder deletes it (workloads-storage sweeps leftover `stressbench-<pid>-<worker>.tmp` files before
    /// creating its own).
    pub preset_valid_data: bool,
}

/// A test file opened for unbuffered overlapped I/O; deleted when the handle closes.
pub struct IoFile {
    handle: HANDLE,
    path: PathBuf,
    size: u64,
    align: u32,
    valid_data_preset: bool,
}

// SAFETY: the HANDLE is owned exclusively by this value; file handles have no thread affinity.
unsafe impl Send for IoFile {}

impl IoFile {
    /// Create (or truncate) `path` with `size_bytes` preallocated.
    pub fn create(path: &Path, size_bytes: u64, opts: &OpenOpts) -> Result<IoFile, StorageError> {
        let name = wide(path);
        // The privilege must be enabled when the file is opened.
        let can_preset = opts.preset_valid_data && enable_manage_volume_privilege();
        let mut flags = FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_DELETE_ON_CLOSE;
        if opts.write_through {
            flags |= FILE_FLAG_WRITE_THROUGH;
        }
        // SAFETY: `name` is a NUL-terminated wide string that outlives the call; no security attributes or template.
        let handle = unsafe {
            CreateFileW(
                PCWSTR(name.as_ptr()),
                GENERIC_READ.0 | GENERIC_WRITE.0,
                FILE_SHARE_NONE,
                None,
                CREATE_ALWAYS,
                FILE_FLAGS_AND_ATTRIBUTES(flags.0),
                None,
            )
        }
        .map_err(|e| win32_err("CreateFileW", e))?;
        // From here on Drop closes the handle (and deletes the file) on any error.
        let mut f = IoFile { handle, path: path.to_path_buf(), size: size_bytes, align: 4096, valid_data_preset: false };
        let size = i64::try_from(size_bytes).map_err(|_| StorageError::Invalid(format!("file size {size_bytes} too large")))?;
        let alloc = FILE_ALLOCATION_INFO { AllocationSize: size };
        // SAFETY: valid open handle; `alloc` is a FILE_ALLOCATION_INFO and the size passed is its size.
        unsafe {
            SetFileInformationByHandle(
                f.handle,
                FileAllocationInfo,
                std::ptr::from_ref(&alloc).cast(),
                size_of::<FILE_ALLOCATION_INFO>() as u32,
            )
        }
        .map_err(|e| win32_err("SetFileInformationByHandle(allocation)", e))?;
        let eof = FILE_END_OF_FILE_INFO { EndOfFile: size };
        // SAFETY: as above with a FILE_END_OF_FILE_INFO.
        unsafe {
            SetFileInformationByHandle(
                f.handle,
                FileEndOfFileInfo,
                std::ptr::from_ref(&eof).cast(),
                size_of::<FILE_END_OF_FILE_INFO>() as u32,
            )
        }
        .map_err(|e| win32_err("SetFileInformationByHandle(end of file)", e))?;
        if can_preset {
            // SAFETY: valid open handle with GENERIC_WRITE; `size` equals the end of file just set. Failure (FAT, sparse,
            // compressed, ...) is not an error: the file simply keeps the normal zero-on-extend behaviour.
            f.valid_data_preset = unsafe { SetFileValidData(f.handle, size) }.is_ok();
        }
        let mut info = FILE_STORAGE_INFO::default();
        // SAFETY: valid open handle; `info` is a FILE_STORAGE_INFO and the size passed is its size.
        let q = unsafe {
            GetFileInformationByHandleEx(
                f.handle,
                FileStorageInfo,
                std::ptr::from_mut(&mut info).cast(),
                size_of::<FILE_STORAGE_INFO>() as u32,
            )
        };
        if q.is_ok() {
            f.align = info.PhysicalBytesPerSectorForPerformance.max(4096);
        }
        Ok(f)
    }

    /// True only if SetFileValidData succeeded (writes past the old valid length then skip synchronous zeroing).
    pub fn valid_data_preset(&self) -> bool {
        self.valid_data_preset
    }

    /// File size in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Required offset / length alignment: max(4096, physical sector size for performance).
    pub fn align(&self) -> u32 {
        self.align
    }

    /// (compressed, sparse, encrypted) attribute flags.
    pub fn attr_flags(&self) -> (bool, bool, bool) {
        let mut info = BY_HANDLE_FILE_INFORMATION::default();
        // SAFETY: valid open handle and a valid out pointer.
        if unsafe { GetFileInformationByHandle(self.handle, &mut info) }.is_err() {
            return (false, false, false);
        }
        let a = info.dwFileAttributes;
        (a & ATTR_COMPRESSED != 0, a & ATTR_SPARSE != 0, a & ATTR_ENCRYPTED != 0)
    }

    /// The file path.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for IoFile {
    fn drop(&mut self) {
        // SAFETY: the handle is open and closed exactly once; failure is ignored.
        let _ = unsafe { CloseHandle(self.handle) };
    }
}

/// One I/O request.
#[derive(Clone, Copy, Debug)]
pub struct IoReq {
    /// Direction.
    pub kind: IoKind,
    /// File offset in bytes.
    pub offset: u64,
}

/// Results of one [`IoQueue::run`].
#[derive(Default, Clone, Debug)]
pub struct IoStats {
    /// Completed reads.
    pub reads: u64,
    /// Completed writes.
    pub writes: u64,
    /// Bytes transferred.
    pub bytes: u64,
    /// One latency per completed op, in completion order.
    pub lat_ns: Vec<u64>,
    /// Submission was stopped early by the cancel callback.
    pub cancelled: bool,
}

#[repr(C)]
struct Slot {
    ov: OVERLAPPED,
    req: IoReq,
    t0: Instant,
}

fn new_slots(qd: u32) -> Box<[Slot]> {
    let now = Instant::now();
    (0..qd).map(|_| Slot { ov: OVERLAPPED::default(), req: IoReq { kind: IoKind::Read, offset: 0 }, t0: now }).collect()
}

fn check_geometry(file: &IoFile, qd: u32, block: u32) -> Result<(), StorageError> {
    if qd == 0 || qd > MAX_QD {
        return Err(StorageError::Invalid(format!("queue depth {qd} outside 1..={MAX_QD}")));
    }
    if block == 0 || block > MAX_BLOCK {
        return Err(StorageError::Invalid(format!("block size {block} outside 1..={MAX_BLOCK}")));
    }
    if !block.is_multiple_of(file.align()) {
        return Err(StorageError::Invalid(format!("block size {block} is not a multiple of the {} B alignment", file.align())));
    }
    if u64::from(qd) * u64::from(block) > MAX_BUFFER_BYTES {
        return Err(StorageError::Invalid(format!("qd {qd} x block {block} exceeds 1 GiB of I/O buffers")));
    }
    Ok(())
}

fn alloc_buffer(qd: u32, block: u32) -> Result<MemBuffer, StorageError> {
    MemBuffer::alloc((u64::from(qd) * u64::from(block)) as usize, PagePolicy::Normal)
        .map_err(|e| StorageError::Invalid(format!("I/O buffer allocation failed: {e}")))
}

/// `qd` page-aligned I/O buffers plus one completion port bound to the file.
pub struct IoQueue {
    iocp: HANDLE,
    // Field order matters: slots and buffer are freed before the file closes (the Drop body drains I/O first).
    slots: std::mem::ManuallyDrop<Box<[Slot]>>,
    buf: std::mem::ManuallyDrop<MemBuffer>,
    buf_ptr: *mut u8,
    entries: Vec<OVERLAPPED_ENTRY>,
    in_flight: u32,
    block: u32,
    qd: u32,
    file: IoFile,
}

// SAFETY: every raw pointer points into memory owned by this value (VirtualAlloc buffer, boxed slots); the completion
// port and file handles have no thread affinity and no I/O is left in flight when the value is moved or dropped.
unsafe impl Send for IoQueue {}

impl IoQueue {
    /// Bind `file` to a new completion port with `qd` buffers of `block` bytes.
    pub fn new(file: IoFile, qd: u32, block: u32) -> Result<IoQueue, StorageError> {
        check_geometry(&file, qd, block)?;
        let mut buf = alloc_buffer(qd, block)?;
        let buf_ptr = buf.as_mut_slice().as_mut_ptr().cast::<u8>();
        // SAFETY: valid open overlapped file handle, no existing port.
        let iocp = unsafe { CreateIoCompletionPort(file.handle, None, 0, 1) }.map_err(|e| win32_err("CreateIoCompletionPort", e))?;
        Ok(IoQueue {
            iocp,
            slots: std::mem::ManuallyDrop::new(new_slots(qd)),
            buf: std::mem::ManuallyDrop::new(buf),
            buf_ptr,
            entries: vec![OVERLAPPED_ENTRY::default(); qd as usize],
            in_flight: 0,
            block,
            qd,
            file,
        })
    }

    /// The file.
    pub fn file(&self) -> &IoFile {
        &self.file
    }

    /// Block size in bytes.
    pub fn block(&self) -> u32 {
        self.block
    }

    /// Queue depth.
    pub fn qd(&self) -> u32 {
        self.qd
    }

    fn ensure_idle(&self) -> Result<(), StorageError> {
        if self.in_flight != 0 {
            return Err(StorageError::Invalid(
                "queue has I/O in flight after a failed completion wait; it cannot be reused".into(),
            ));
        }
        Ok(())
    }

    /// Change queue depth / block size (reallocates slots and buffer).
    pub fn set_geometry(&mut self, qd: u32, block: u32) -> Result<(), StorageError> {
        self.ensure_idle()?;
        check_geometry(&self.file, qd, block)?;
        let mut buf = alloc_buffer(qd, block)?;
        let new_ptr = buf.as_mut_slice().as_mut_ptr().cast::<u8>();
        let new_slots = new_slots(qd);
        // SAFETY: in_flight == 0 (checked above), so the kernel owns neither old allocation; each field is dropped
        // once and immediately overwritten with a fresh value.
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.slots);
            std::mem::ManuallyDrop::drop(&mut self.buf);
        }
        self.slots = std::mem::ManuallyDrop::new(new_slots);
        self.buf = std::mem::ManuallyDrop::new(buf);
        self.buf_ptr = new_ptr;
        self.entries = vec![OVERLAPPED_ENTRY::default(); qd as usize];
        self.qd = qd;
        self.block = block;
        Ok(())
    }

    /// Dequeue one batch; returns the number of entries removed (in_flight is already adjusted).
    fn dequeue(&mut self) -> Result<usize, windows::core::Error> {
        let mut n = 0u32;
        // SAFETY: valid completion port; `entries` is a writable slice and `n` a valid out pointer.
        unsafe { GetQueuedCompletionStatusEx(self.iocp, &mut self.entries, &mut n, INFINITE, false) }?;
        let n = (n as usize).min(self.entries.len());
        self.in_flight = self.in_flight.saturating_sub(n as u32);
        Ok(n)
    }

    fn slot_ptr(&mut self, idx: usize) -> *mut Slot {
        debug_assert!(idx < self.slots.len());
        // SAFETY: idx is within the boxed slot array.
        unsafe { self.slots.as_mut_ptr().add(idx) }
    }

    fn buf_at(&self, idx: usize) -> *mut u8 {
        // SAFETY: idx < qd, so the offset stays inside the qd*block byte allocation.
        unsafe { self.buf_ptr.add(idx * self.block as usize) }
    }

    /// Map a completion's OVERLAPPED pointer back to a slot index.
    fn slot_index(&self, p: *mut OVERLAPPED) -> Option<usize> {
        let base = self.slots.as_ptr() as usize;
        let stride = size_of::<Slot>();
        let d = (p as usize).checked_sub(base)?;
        (d % stride == 0 && d / stride < self.slots.len()).then_some(d / stride)
    }

    /// Submit one request on slot `idx`. Ok = a completion packet will arrive.
    fn submit(&mut self, idx: usize, req: IoReq) -> Result<(), StorageError> {
        let block = self.block;
        let handle = self.file.handle;
        let data = self.buf_at(idx);
        let sp = self.slot_ptr(idx);
        // SAFETY: slot `idx` is not in flight, so nothing else touches it; the pointer is into the boxed slot array.
        unsafe {
            (*sp).ov = OVERLAPPED::default();
            (*sp).ov.Anonymous.Anonymous.Offset = req.offset as u32;
            (*sp).ov.Anonymous.Anonymous.OffsetHigh = (req.offset >> 32) as u32;
            (*sp).req = req;
            (*sp).t0 = Instant::now();
        }
        // SAFETY: `data` addresses `block` bytes of this slot's buffer region, not in flight until this call queues it;
        // `sp` points at the slot's OVERLAPPED, which lives in the boxed slot array and stays put until the completion
        // is dequeued (IoQueue never returns from run() or drops with I/O outstanding).
        let r = unsafe {
            let ov = std::ptr::addr_of_mut!((*sp).ov);
            match req.kind {
                IoKind::Read => ReadFile(handle, Some(std::slice::from_raw_parts_mut(data, block as usize)), None, Some(ov)),
                IoKind::Write => WriteFile(handle, Some(std::slice::from_raw_parts(data, block as usize)), None, Some(ov)),
            }
        };
        match r {
            Ok(()) => {
                self.in_flight += 1;
                Ok(())
            }
            Err(e) if is_code(&e, ERROR_IO_PENDING.0) => {
                self.in_flight += 1;
                Ok(())
            }
            Err(e) => Err(win32_err(if req.kind == IoKind::Read { "ReadFile" } else { "WriteFile" }, e)),
        }
    }

    /// Run every request keeping up to `qd` in flight; see the module contract. Never returns with I/O in flight
    /// (barring a failing completion port).
    pub fn run(
        &mut self,
        reqs: &mut dyn Iterator<Item = IoReq>,
        fill: &mut dyn FnMut(u64, &mut [u8]),
        check: &mut dyn FnMut(u64, &[u8]),
        cancel: &dyn Fn() -> bool,
    ) -> Result<IoStats, StorageError> {
        self.ensure_idle()?;
        let block = self.block as usize;
        let align = u64::from(self.file.align());
        let size = self.file.size();
        let mut stats = IoStats::default();
        let mut first_err: Option<StorageError> = None;
        let mut free: Vec<usize> = (0..self.qd as usize).rev().collect();
        let mut exhausted = false;
        loop {
            while first_err.is_none() && !exhausted && !free.is_empty() {
                if cancel() {
                    stats.cancelled = true;
                    exhausted = true;
                    break;
                }
                let Some(req) = reqs.next() else {
                    exhausted = true;
                    break;
                };
                if req.offset % align != 0 || req.offset.checked_add(u64::from(self.block)).is_none_or(|end| end > size) {
                    first_err = Some(StorageError::Invalid(format!(
                        "request offset {:#x} (block {}) is misaligned (align {align}) or past the {size} B file",
                        req.offset, self.block
                    )));
                    break;
                }
                let idx = free.pop().expect("free slot");
                if req.kind == IoKind::Write {
                    // SAFETY: slot `idx` is free (not in flight), so its buffer region is exclusively ours; the region
                    // is `block` bytes inside the allocation.
                    let b = unsafe { std::slice::from_raw_parts_mut(self.buf_at(idx), block) };
                    fill(req.offset, b);
                }
                match self.submit(idx, req) {
                    Ok(()) => {}
                    Err(e) => {
                        free.push(idx);
                        first_err = Some(e);
                    }
                }
            }
            if self.in_flight == 0 {
                break;
            }
            let n = match self.dequeue() {
                Ok(n) => n,
                Err(e) => {
                    first_err.get_or_insert(win32_err("GetQueuedCompletionStatusEx", e));
                    break;
                }
            };
            let now = Instant::now();
            for k in 0..n {
                let ovp = self.entries[k].lpOverlapped;
                let transferred = self.entries[k].dwNumberOfBytesTransferred;
                let Some(idx) = self.slot_index(ovp) else {
                    first_err.get_or_insert(StorageError::Invalid("completion pointer outside the slot array".into()));
                    continue;
                };
                let sp = self.slot_ptr(idx);
                // SAFETY: slot `idx` just completed, so the kernel no longer writes it; `sp` is within the slot array.
                let (req, t0, status) = unsafe { ((*sp).req, (*sp).t0, (*sp).ov.Internal) };
                free.push(idx);
                if first_err.is_some() {
                    continue;
                }
                if status != 0 {
                    let e = windows::core::Error::from(HRESULT::from_nt(status as i32));
                    first_err = Some(StorageError::Io { kind: req.kind, offset: req.offset, source: e });
                    continue;
                }
                if transferred != self.block {
                    first_err = Some(StorageError::ShortTransfer {
                        kind: req.kind,
                        offset: req.offset,
                        got: transferred,
                        want: self.block,
                    });
                    continue;
                }
                stats.bytes += u64::from(self.block);
                stats.lat_ns.push(u64::try_from(now.saturating_duration_since(t0).as_nanos()).unwrap_or(u64::MAX));
                match req.kind {
                    IoKind::Read => {
                        stats.reads += 1;
                        // SAFETY: the read into slot `idx` completed and the slot is not resubmitted until after this
                        // callback returns; region is `block` bytes inside the allocation.
                        let b = unsafe { std::slice::from_raw_parts(self.buf_at(idx), block) };
                        check(req.offset, b);
                    }
                    IoKind::Write => stats.writes += 1,
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(stats),
        }
    }
}

impl Drop for IoQueue {
    fn drop(&mut self) {
        if self.in_flight > 0 {
            // SAFETY: valid open handle; cancels all outstanding I/O on it. Failure is ignored: we drain regardless.
            let _ = unsafe { CancelIoEx(self.file.handle, None) };
            let mut failures = 0;
            while self.in_flight > 0 && failures < 100 {
                if self.dequeue().is_err() {
                    failures += 1;
                }
            }
        }
        if self.in_flight == 0 {
            // SAFETY: each field is dropped exactly once here (never touched afterwards) and no I/O is outstanding.
            unsafe {
                std::mem::ManuallyDrop::drop(&mut self.slots);
                std::mem::ManuallyDrop::drop(&mut self.buf);
            }
        }
        // else: the drain gave up with I/O still outstanding; the kernel may still write the OVERLAPPEDs and buffer,
        // so they are deliberately leaked rather than freed (use-after-free otherwise).
        // SAFETY: the port handle is open and closed exactly once; failure is ignored.
        let _ = unsafe { CloseHandle(self.iocp) };
    }
}

/// Free / total space and file system of the volume holding a directory.
pub struct VolumeInfo {
    /// Bytes available to the caller.
    pub free_bytes: u64,
    /// Total volume size in bytes.
    pub total_bytes: u64,
    /// File system name, e.g. "NTFS".
    pub fs_name: String,
    /// Volume root path, e.g. `C:\`.
    pub volume_root: String,
}

fn from_wide(b: &[u16]) -> String {
    let n = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf16_lossy(&b[..n])
}

/// Query the volume that contains `dir`.
pub fn volume_info(dir: &Path) -> Result<VolumeInfo, StorageError> {
    let d = wide(dir);
    let mut root = [0u16; 1024];
    // SAFETY: `d` is NUL-terminated; `root` is a writable buffer whose length is passed.
    unsafe { GetVolumePathNameW(PCWSTR(d.as_ptr()), &mut root) }.map_err(|e| win32_err("GetVolumePathNameW", e))?;
    let (mut free, mut total) = (0u64, 0u64);
    // SAFETY: `root` is NUL-terminated by the call above; out pointers are valid.
    unsafe { GetDiskFreeSpaceExW(PCWSTR(root.as_ptr()), Some(&mut free), Some(&mut total), None) }
        .map_err(|e| win32_err("GetDiskFreeSpaceExW", e))?;
    let mut fs = [0u16; 64];
    // SAFETY: `root` is NUL-terminated; `fs` is a writable buffer whose length is passed.
    unsafe { GetVolumeInformationW(PCWSTR(root.as_ptr()), None, None, None, None, Some(&mut fs)) }
        .map_err(|e| win32_err("GetVolumeInformationW", e))?;
    Ok(VolumeInfo { free_bytes: free, total_bytes: total, fs_name: from_wide(&fs), volume_root: from_wide(&root) })
}

// GetDriveTypeW results; the crate keeps these under Win32_System_WindowsProgramming (feature not enabled).
const DRIVE_REMOVABLE: u32 = 2;
const DRIVE_FIXED: u32 = 3;

/// A drive letter that can hold a storage test file.
pub struct VolumeEntry {
    /// Root path, e.g. `D:\`.
    pub root: String,
    /// Volume label ("" when none).
    pub label: String,
    /// File system name, e.g. "NTFS".
    pub fs_name: String,
    /// Bytes available to the caller.
    pub free_bytes: u64,
    /// Total volume size in bytes.
    pub total_bytes: u64,
    /// GetDriveTypeW == DRIVE_REMOVABLE.
    pub removable: bool,
    /// Physical drives backing the volume (several for spanned/Storage Spaces volumes); empty when the mapping
    /// failed.
    pub disks: Vec<crate::nvme::DriveInfo>,
}

fn volume_entry(letter: char) -> Option<VolumeEntry> {
    let root = format!("{letter}:\\");
    let w: Vec<u16> = root.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: `w` is a NUL-terminated wide string that outlives the call.
    let kind = unsafe { GetDriveTypeW(PCWSTR(w.as_ptr())) };
    if kind != DRIVE_FIXED && kind != DRIVE_REMOVABLE {
        return None;
    }
    let (mut free, mut total) = (0u64, 0u64);
    // SAFETY: `w` is NUL-terminated; out pointers are valid. Fails for a letter without media.
    unsafe { GetDiskFreeSpaceExW(PCWSTR(w.as_ptr()), Some(&mut free), Some(&mut total), None) }.ok()?;
    let (mut label, mut fs) = ([0u16; 64], [0u16; 64]);
    // SAFETY: `w` is NUL-terminated; both buffers are writable and their lengths are passed with the slices.
    unsafe { GetVolumeInformationW(PCWSTR(w.as_ptr()), Some(&mut label), None, None, None, Some(&mut fs)) }.ok()?;
    let disks = crate::nvme::disks_for_volume(&root)
        .map(|ix| ix.into_iter().filter_map(|i| crate::nvme::drive_info(i).ok()).collect())
        .unwrap_or_default();
    Some(VolumeEntry {
        root,
        label: from_wide(&label),
        fs_name: from_wide(&fs),
        free_bytes: free,
        total_bytes: total,
        removable: kind == DRIVE_REMOVABLE,
        disks,
    })
}

/// Fixed and removable drive letters with media, A..Z order; network, optical and RAM disks are skipped, as is any
/// letter whose free-space or volume query fails. Read-only queries.
pub fn list_volumes() -> Vec<VolumeEntry> {
    // SAFETY: no arguments; returns a bitmask of the logical drives.
    let mask = unsafe { GetLogicalDrives() };
    (0..26u8)
        .filter(|bit| mask & (1 << bit) != 0)
        .filter_map(|bit| volume_entry(char::from(b'A' + bit)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const FILE: u64 = 8 << 20;
    const BLK: u32 = 64 << 10;

    #[test]
    fn list_volumes_contains_the_temp_volume() {
        let t = std::env::temp_dir();
        let letter = t.to_string_lossy().chars().next().expect("temp dir path").to_ascii_uppercase();
        let vols = list_volumes();
        let roots: Vec<&String> = vols.iter().map(|v| &v.root).collect();
        let v = vols.iter().find(|v| v.root.starts_with(letter)).unwrap_or_else(|| panic!("no {letter}: in {roots:?}"));
        assert!(v.total_bytes > 0 && v.free_bytes <= v.total_bytes);
        assert!(!v.fs_name.is_empty());
        assert!(!v.disks.is_empty(), "no disks for {}: {:?}", v.root, crate::nvme::disks_for_volume(&v.root).err());
        assert!(!v.disks[0].model.is_empty(), "empty disk model for {}", v.root);
        assert!(vols.windows(2).all(|w| w[0].root < w[1].root), "A..Z order");
    }

    fn temp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("stressbench-platform-{}-{name}.tmp", std::process::id()))
    }

    fn open(name: &str) -> IoQueue {
        let f = IoFile::create(&temp(name), FILE, &OpenOpts { write_through: false, preset_valid_data: false }).expect("create");
        IoQueue::new(f, 4, BLK).expect("queue")
    }

    fn pat(off: u64, i: usize) -> u8 {
        (off >> 16).wrapping_mul(31).wrapping_add(i as u64 * 7) as u8
    }

    fn blocks(kind: IoKind) -> Vec<IoReq> {
        (0..FILE / u64::from(BLK)).map(|b| IoReq { kind, offset: b * u64::from(BLK) }).collect()
    }

    fn write_all(q: &mut IoQueue) {
        let mut it = blocks(IoKind::Write).into_iter();
        let s = q
            .run(
                &mut it,
                &mut |off, b| b.iter_mut().enumerate().for_each(|(i, x)| *x = pat(off, i)),
                &mut |_, _| {},
                &|| false,
            )
            .expect("write run");
        assert_eq!(s.writes, 128);
        assert_eq!(s.bytes, FILE);
        assert!(!s.cancelled);
    }

    #[test]
    fn write_then_random_read_back() {
        let mut q = open("rw");
        write_all(&mut q);
        q.set_geometry(8, BLK).expect("geometry");
        let mut reqs = blocks(IoKind::Read);
        reqs.reverse();
        reqs.rotate_left(37);
        let bad = AtomicUsize::new(0);
        let s = q
            .run(
                &mut reqs.into_iter(),
                &mut |_, _| panic!("no fill on reads"),
                &mut |off, b| {
                    if b.iter().enumerate().any(|(i, &x)| x != pat(off, i)) {
                        bad.fetch_add(1, Ordering::Relaxed);
                    }
                },
                &|| false,
            )
            .expect("read run");
        assert_eq!(s.reads, 128);
        assert_eq!(s.lat_ns.len(), 128);
        assert_eq!(bad.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn cancel_stops_submission_and_queue_stays_usable() {
        let mut q = open("cancel");
        write_all(&mut q);
        let calls = AtomicUsize::new(0);
        let s = q
            .run(&mut blocks(IoKind::Read).into_iter(), &mut |_, _| {}, &mut |_, _| {}, &|| {
                calls.fetch_add(1, Ordering::Relaxed) >= 10
            })
            .expect("cancelled run");
        assert!(s.cancelled);
        assert!(s.reads + s.writes <= 10, "{}", s.reads);
        let s = q.run(&mut blocks(IoKind::Read).into_iter(), &mut |_, _| {}, &mut |_, _| {}, &|| false).expect("rerun");
        assert_eq!(s.reads, 128);
        assert!(!s.cancelled);
    }

    #[test]
    fn panicking_check_then_drop_drains() {
        let path = temp("panic");
        let mut q = open("panic");
        write_all(&mut q);
        q.set_geometry(8, BLK).expect("geometry");
        let n = AtomicUsize::new(0);
        let r = catch_unwind(AssertUnwindSafe(|| {
            q.run(
                &mut blocks(IoKind::Read).into_iter(),
                &mut |_, _| {},
                &mut |_, _| {
                    if n.fetch_add(1, Ordering::Relaxed) == 2 {
                        panic!("check panic");
                    }
                },
                &|| false,
            )
        }));
        assert!(r.is_err());
        drop(q);
        assert!(!path.exists(), "file must be deleted after drop");
    }

    #[test]
    fn misaligned_offset_is_invalid_without_io() {
        let mut q = open("misaligned");
        let reqs = [IoReq { kind: IoKind::Write, offset: 512 }];
        let fills = AtomicUsize::new(0);
        let e = q
            .run(&mut reqs.into_iter(), &mut |_, _| _ = fills.fetch_add(1, Ordering::Relaxed), &mut |_, _| {}, &|| false)
            .expect_err("invalid");
        assert!(matches!(e, StorageError::Invalid(_)), "{e}");
        assert_eq!(fills.load(Ordering::Relaxed), 0);
        let past = [IoReq { kind: IoKind::Read, offset: FILE }];
        let e = q.run(&mut past.into_iter(), &mut |_, _| {}, &mut |_, _| {}, &|| false).expect_err("past eof");
        assert!(matches!(e, StorageError::Invalid(_)), "{e}");
    }

    #[test]
    fn file_removed_on_drop() {
        let path = temp("gone");
        let f = IoFile::create(&path, FILE, &OpenOpts { write_through: false, preset_valid_data: false }).expect("create");
        assert!(path.exists());
        assert_eq!(f.size(), FILE);
        assert!(f.align() >= 4096);
        let _ = f.attr_flags();
        drop(f);
        assert!(!path.exists());
    }

    #[test]
    fn geometry_limits() {
        let f = IoFile::create(&temp("geom"), FILE, &OpenOpts { write_through: false, preset_valid_data: false }).expect("create");
        assert!(matches!(IoQueue::new(f, 0, BLK), Err(StorageError::Invalid(_))));
        let f = IoFile::create(&temp("geom"), FILE, &OpenOpts { write_through: false, preset_valid_data: false }).expect("create");
        assert!(matches!(IoQueue::new(f, 257, 4096), Err(StorageError::Invalid(_))));
        let f = IoFile::create(&temp("geom"), FILE, &OpenOpts { write_through: false, preset_valid_data: false }).expect("create");
        assert!(matches!(IoQueue::new(f, 1, 4096 + 512), Err(StorageError::Invalid(_))));
        let f = IoFile::create(&temp("geom"), FILE, &OpenOpts { write_through: false, preset_valid_data: false }).expect("create");
        assert!(matches!(IoQueue::new(f, 256, 8 << 20), Err(StorageError::Invalid(_))));
    }

    #[test]
    fn preset_valid_data_write_read_ends() {
        let f = IoFile::create(&temp("preset"), FILE, &OpenOpts { write_through: false, preset_valid_data: true }).expect("create");
        println!("valid_data_preset = {}", f.valid_data_preset());
        let mut q = IoQueue::new(f, 4, BLK).expect("queue");
        let last = FILE - u64::from(BLK);
        for off in [last, 0] {
            let w = [IoReq { kind: IoKind::Write, offset: off }];
            let s = q
                .run(
                    &mut w.into_iter(),
                    &mut |o, b| b.iter_mut().enumerate().for_each(|(i, x)| *x = pat(o, i)),
                    &mut |_, _| {},
                    &|| false,
                )
                .expect("write");
            assert_eq!(s.writes, 1);
            let r = [IoReq { kind: IoKind::Read, offset: off }];
            let bad = AtomicUsize::new(0);
            let s = q
                .run(
                    &mut r.into_iter(),
                    &mut |_, _| {},
                    &mut |o, b| {
                        if b.iter().enumerate().any(|(i, &x)| x != pat(o, i)) {
                            bad.fetch_add(1, Ordering::Relaxed);
                        }
                    },
                    &|| false,
                )
                .expect("read");
            assert_eq!(s.reads, 1);
            assert_eq!(bad.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn volume_info_of_temp_dir() {
        let v = volume_info(&std::env::temp_dir()).expect("volume info");
        assert!(v.free_bytes > 0);
        assert!(v.total_bytes >= v.free_bytes);
        assert!(!v.fs_name.is_empty());
        assert!(!v.volume_root.is_empty());
    }
}
