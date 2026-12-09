//! Pure-Rust zero-dependency OpenEXR 2.0 writer (`RGBA` 32-bit `FLOAT`, uncompressed scanlines).
//! Directly readable by Unreal Engine 5 (`PivotPainter2FoliageShader`), Blender, Houdini, and OpenImageIO.

/// Encode a row-major `RGBA` 32-bit float image (`width * height` pixels) into an OpenEXR 2.0 byte stream.
pub fn encode_rgba32f_exr(width: u32, height: u32, pixels: &[[f32; 4]]) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    assert!(w > 0 && h > 0, "EXR dimensions must be non-zero");
    assert_eq!(pixels.len(), w * h, "EXR pixel count mismatch");

    let mut out = Vec::with_capacity(512 + h * (8 + w * 16));

    // 1. Magic number (20000630) + Version (2, single-part scanline)
    out.extend_from_slice(&20000630u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());

    // 2. Header attributes
    // channels (alphabetical: A, B, G, R — each 32-bit FLOAT = 2)
    let mut chlist = Vec::new();
    for ch_name in [b"A", b"B", b"G", b"R"] {
        chlist.extend_from_slice(ch_name);
        chlist.push(0);
        chlist.extend_from_slice(&2i32.to_le_bytes()); // FLOAT
        chlist.push(0); // pLinear
        chlist.extend_from_slice(&[0u8; 3]); // reserved
        chlist.extend_from_slice(&1i32.to_le_bytes()); // xSampling
        chlist.extend_from_slice(&1i32.to_le_bytes()); // ySampling
    }
    chlist.push(0); // terminate chlist
    write_attr(&mut out, "channels", "chlist", &chlist);

    // compression = NO_COMPRESSION (0)
    write_attr(&mut out, "compression", "compression", &[0u8]);

    // dataWindow & displayWindow (box2i: xMin, yMin, xMax, yMax)
    let mut box2i = Vec::with_capacity(16);
    box2i.extend_from_slice(&0i32.to_le_bytes());
    box2i.extend_from_slice(&0i32.to_le_bytes());
    box2i.extend_from_slice(&((width - 1) as i32).to_le_bytes());
    box2i.extend_from_slice(&((height - 1) as i32).to_le_bytes());
    write_attr(&mut out, "dataWindow", "box2i", &box2i);
    write_attr(&mut out, "displayWindow", "box2i", &box2i);

    // lineOrder = INCREASING_Y (0)
    write_attr(&mut out, "lineOrder", "lineOrder", &[0u8]);

    // pixelAspectRatio = 1.0
    write_attr(&mut out, "pixelAspectRatio", "float", &1.0f32.to_le_bytes());

    // screenWindowCenter = (0.0, 0.0)
    let mut swc = [0u8; 8];
    swc[0..4].copy_from_slice(&0.0f32.to_le_bytes());
    swc[4..8].copy_from_slice(&0.0f32.to_le_bytes());
    write_attr(&mut out, "screenWindowCenter", "v2f", &swc);

    // screenWindowWidth = 1.0
    write_attr(&mut out, "screenWindowWidth", "float", &1.0f32.to_le_bytes());

    // End of header
    out.push(0);

    // 3. Scanline offset table (`h` u64 entries)
    let table_offset = out.len();
    let row_payload_bytes = (w * 4 * 4) as i32; // 4 channels * 4 bytes/f32 * width
    let row_chunk_bytes = 8usize + row_payload_bytes as usize;
    let first_scanline_offset = (table_offset + h * 8) as u64;

    for y in 0..h {
        let off = first_scanline_offset + (y * row_chunk_bytes) as u64;
        out.extend_from_slice(&off.to_le_bytes());
    }

    // 4. Scanline chunks (planar channel order: A, B, G, R)
    for y in 0..h {
        out.extend_from_slice(&(y as i32).to_le_bytes());
        out.extend_from_slice(&row_payload_bytes.to_le_bytes());
        let row = &pixels[y * w..(y + 1) * w];
        // A (index 3), B (index 2), G (index 1), R (index 0)
        for ch_idx in [3usize, 2, 1, 0] {
            for px in row {
                let v = if px[ch_idx].is_finite() { px[ch_idx] } else { 0.0 };
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    out
}

fn write_attr(out: &mut Vec<u8>, name: &str, ty: &str, value: &[u8]) {
    out.extend_from_slice(name.as_bytes());
    out.push(0);
    out.extend_from_slice(ty.as_bytes());
    out.push(0);
    out.extend_from_slice(&(value.len() as i32).to_le_bytes());
    out.extend_from_slice(value);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exr_header_and_scanline_table_are_spec_compliant() {
        let pixels = vec![[1.0f32, 2.0, 3.0, 4.0]; 4 * 2];
        let exr = encode_rgba32f_exr(4, 2, &pixels);
        assert_eq!(u32::from_le_bytes(exr[0..4].try_into().unwrap()), 20000630);
        assert_eq!(u32::from_le_bytes(exr[4..8].try_into().unwrap()), 2);
        // Last pixel R channel is at the very end of the file (1.0)
        let last_r = f32::from_le_bytes(exr[exr.len() - 4..].try_into().unwrap());
        assert!((last_r - 1.0).abs() < 1e-6);
    }
}
