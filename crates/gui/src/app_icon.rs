//! Stressbench's application icon. Single source image: crates/gui/assets/app-icon.png
//! (copy of eframe 0.37.0 data/icon.png). The .ico embedded into the exes is derived from it
//! by `cargo run -p gui --example make_icon`; tests/app_icon.rs fails if the two drift apart.
use std::sync::Arc;

use eframe::egui::IconData;
use image::codecs::png::PngEncoder;
use image::imageops::{self, FilterType};
use image::{ExtendedColorType, ImageEncoder, ImageFormat, RgbaImage};

pub const SOURCE_PNG: &[u8] = include_bytes!("../assets/app-icon.png");

/// Sizes written into app-icon.ico, in this order.
pub const ICO_SIZES: [u32; 6] = [16, 24, 32, 48, 64, 256];

/// Window icon (title bar, taskbar button, Alt-Tab) decoded from SOURCE_PNG.
pub fn window_icon() -> Result<Arc<IconData>, String> {
    eframe::icon_data::from_png_bytes(SOURCE_PNG)
        .map(Arc::new)
        .map_err(|e| format!("cannot decode the embedded icon: {e}"))
}

/// Builds the .ico bytes from a source PNG. Deterministic: same input -> same bytes.
pub fn build_ico(source_png: &[u8]) -> Result<Vec<u8>, String> {
    let src = image::load_from_memory_with_format(source_png, ImageFormat::Png)
        .map_err(|e| format!("cannot decode the source PNG: {e}"))?
        .to_rgba8();
    let (w, h) = src.dimensions();
    if w != h {
        return Err(format!("source icon must be square, got {w}x{h}"));
    }
    let largest = ICO_SIZES[ICO_SIZES.len() - 1];
    if w < largest {
        return Err(format!("source icon must be at least {largest} px, got {w}x{h}"));
    }
    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(ICO_SIZES.len());
    for &s in &ICO_SIZES {
        let scaled = if s == w {
            src.clone()
        } else {
            imageops::resize(&src, s, s, FilterType::Lanczos3)
        };
        payloads.push(if s >= 256 { png_payload(&scaled)? } else { dib_payload(&scaled) });
    }
    let header_len = 6 + 16 * ICO_SIZES.len();
    let mut out: Vec<u8> = Vec::with_capacity(header_len + payloads.iter().map(Vec::len).sum::<usize>());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&(ICO_SIZES.len() as u16).to_le_bytes());
    let mut offset = header_len as u32;
    for (&s, payload) in ICO_SIZES.iter().zip(&payloads) {
        let dim = if s >= 256 { 0u8 } else { s as u8 };
        out.push(dim);
        out.push(dim);
        out.push(0); // colorCount
        out.push(0); // reserved
        out.extend_from_slice(&1u16.to_le_bytes()); // planes
        out.extend_from_slice(&32u16.to_le_bytes()); // bitCount
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += payload.len() as u32;
    }
    for payload in &payloads {
        out.extend_from_slice(payload);
    }
    Ok(out)
}

fn png_payload(img: &RgbaImage) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    PngEncoder::new(&mut buf)
        .write_image(img.as_raw(), img.width(), img.height(), ExtendedColorType::Rgba8)
        .map_err(|e| format!("cannot encode the 256 px PNG: {e}"))?;
    Ok(buf)
}

/// 32-bit DIB for an ICO entry: BITMAPINFOHEADER, bottom-up BGRA XOR pixels, bottom-up 1 bpp AND mask.
fn dib_payload(img: &RgbaImage) -> Vec<u8> {
    let s = img.width();
    let mask_stride = (s as usize).div_ceil(32) * 4;
    let mask_len = mask_stride * s as usize;
    let pixel_len = (s * s * 4) as usize;
    let mut out = Vec::with_capacity(40 + pixel_len + mask_len);
    out.extend_from_slice(&40u32.to_le_bytes()); // biSize
    out.extend_from_slice(&s.to_le_bytes()); // biWidth
    out.extend_from_slice(&(2 * s).to_le_bytes()); // biHeight (XOR + AND)
    out.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
    out.extend_from_slice(&32u16.to_le_bytes()); // biBitCount
    out.extend_from_slice(&0u32.to_le_bytes()); // biCompression = BI_RGB
    out.extend_from_slice(&((pixel_len + mask_len) as u32).to_le_bytes()); // biSizeImage
    out.extend_from_slice(&[0u8; 16]); // XPels, YPels, ClrUsed, ClrImportant
    for y in (0..s).rev() {
        for x in 0..s {
            let [r, g, b, a] = img.get_pixel(x, y).0;
            out.extend_from_slice(&[b, g, r, a]);
        }
    }
    for y in (0..s).rev() {
        let mut row = vec![0u8; mask_stride];
        for x in 0..s {
            if img.get_pixel(x, y).0[3] == 0 {
                row[(x / 8) as usize] |= 0x80 >> (x % 8);
            }
        }
        out.extend_from_slice(&row);
    }
    out
}
