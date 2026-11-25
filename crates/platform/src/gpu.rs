//! GPU enumeration through DXGI.
use crate::sysinfo::GpuInfo;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1};

pub(crate) fn enumerate() -> Result<Vec<GpuInfo>, String> {
    // SAFETY: CreateDXGIFactory1 has no preconditions; the returned COM object is owned and released on drop.
    let factory = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }.map_err(|e| format!("CreateDXGIFactory1: {e}"))?;
    let mut out = Vec::new();
    for i in 0.. {
        // SAFETY: valid factory; an index past the end returns DXGI_ERROR_NOT_FOUND.
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(i) }) else { break };
        // SAFETY: valid adapter interface.
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else { continue };
        if desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
            continue;
        }
        let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        out.push(GpuInfo {
            name: String::from_utf16_lossy(&desc.Description[..end]),
            vendor_id: desc.VendorId,
            device_id: desc.DeviceId,
            dedicated_vram_bytes: desc.DedicatedVideoMemory as u64,
        });
    }
    Ok(out)
}
