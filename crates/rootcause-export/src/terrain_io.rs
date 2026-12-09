//! Terrain export utilities: 32-bit float OpenEXR heightfield, RGBA splatmap PNG,
//! Chiba RRIM PNG, and 4-panel Terrain Studio Diagnostic PNG (Oblique 3D + RRIM +
//! Tarboton D-inf / Ripples + Zakšek SVF / Dune Horizon).

use crate::{encode_rgba_png, render_single_view_rgba};
use rootcause_core::FloraMesh;
use rootcause_terrain::{compute_dune_horizon_map, compute_rrim_rgba, GeomorphSuite, HeightField};

/// Encode a single-channel 32-bit IEEE float OpenEXR (`"Y"`) heightfield in canonical meters.
pub fn export_heightfield_exr(hf: &HeightField) -> Vec<u8> {
    let w = hf.width as u32;
    let h = hf.height as u32;
    let mut out = Vec::with_capacity((w * h * 4) as usize + 512);

    // Magic (20000630) + Version 2 (single-part scanline)
    out.extend_from_slice(&20000630u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());

    fn write_attr(buf: &mut Vec<u8>, name: &str, ty: &str, payload: &[u8]) {
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        buf.extend_from_slice(ty.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(payload);
    }

    // Channel list: single 32-bit FLOAT channel "Y"
    let mut ch = Vec::new();
    ch.extend_from_slice(b"Y\0");
    ch.extend_from_slice(&2u32.to_le_bytes()); // FLOAT = 2
    ch.push(0); // pLinear
    ch.extend_from_slice(&[0u8; 3]); // reserved
    ch.extend_from_slice(&1u32.to_le_bytes()); // xSampling
    ch.extend_from_slice(&1u32.to_le_bytes()); // ySampling
    ch.push(0); // terminator
    write_attr(&mut out, "channels", "chlist", &ch);

    write_attr(&mut out, "compression", "compression", &[0u8]); // NO_COMPRESSION

    let mut box2i = Vec::with_capacity(16);
    box2i.extend_from_slice(&0i32.to_le_bytes());
    box2i.extend_from_slice(&0i32.to_le_bytes());
    box2i.extend_from_slice(&((w as i32) - 1).to_le_bytes());
    box2i.extend_from_slice(&((h as i32) - 1).to_le_bytes());
    write_attr(&mut out, "dataWindow", "box2i", &box2i);
    write_attr(&mut out, "displayWindow", "box2i", &box2i);
    write_attr(&mut out, "lineOrder", "lineOrder", &[0u8]); // INCREASING_Y
    write_attr(&mut out, "pixelAspectRatio", "float", &1.0f32.to_le_bytes());
    write_attr(&mut out, "screenWindowCenter", "v2f", &[0u8; 8]);
    write_attr(&mut out, "screenWindowWidth", "float", &1.0f32.to_le_bytes());
    out.push(0); // end header

    // Offset table placeholder
    let table_pos = out.len();
    out.resize(table_pos + (h as usize) * 8, 0u8);

    let line_bytes = (w as usize) * 4;
    for y in 0..h {
        let offset = out.len() as u64;
        let tp = table_pos + (y as usize) * 8;
        out[tp..tp + 8].copy_from_slice(&offset.to_le_bytes());
        out.extend_from_slice(&(y as i32).to_le_bytes());
        out.extend_from_slice(&(line_bytes as u32).to_le_bytes());
        // Flip Y for top-down image display convention
        let src_y = (h - 1 - y) as usize;
        for x in 0..(w as usize) {
            out.extend_from_slice(&hf.get(x, src_y).to_le_bytes());
        }
    }
    out
}

/// Export packed RGBA terrain splatmap PNG:
/// - R = normalized slope (`0..60°`)
/// - G = normalized Tarboton $D_\infty$ log-flow area (or sand depth for deserts)
/// - B = Zakšek Sky-View Factor (`0..1`)
/// - A = normalized height (`0..1`)
pub fn export_terrain_splat_png(
    hf: &HeightField,
    geo: &GeomorphSuite,
    is_desert: bool,
) -> Vec<u8> {
    let w = hf.width;
    let h = hf.height;
    let st = hf.stats();
    let relief = st.relief_m.max(1e-3);
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        let src_y = h - 1 - y;
        for x in 0..w {
            let src = src_y * w + x;
            let dst = (y * w + x) * 4;
            let slope = (hf.slope_rad(x, src_y).to_degrees() / 60.0).clamp(0.0, 1.0);
            let green = if is_desert {
                hf.bedrock
                    .as_ref()
                    .map(|b| ((hf.elevations[src] - b[src]) / 8.0).clamp(0.0, 1.0))
                    .unwrap_or(0.5)
            } else {
                (geo.dinf.log_flow_area[src] / 6.0).clamp(0.0, 1.0)
            };
            let svf = geo.svf[src].clamp(0.0, 1.0);
            let hnorm = ((hf.elevations[src] - st.min_z_m) / relief).clamp(0.0, 1.0);
            rgba[dst] = (slope * 255.0).round() as u8;
            rgba[dst + 1] = (green * 255.0).round() as u8;
            rgba[dst + 2] = (svf * 255.0).round() as u8;
            rgba[dst + 3] = (hnorm * 255.0).round() as u8;
        }
    }
    encode_rgba_png(w as u32, h as u32, &rgba)
}

/// Export standalone Chiba (2008) Red Relief Image Map (RRIM) PNG.
pub fn export_terrain_rrim_png(hf: &HeightField, geo: &GeomorphSuite) -> Vec<u8> {
    let raw = compute_rrim_rgba(hf, &geo.openness);
    let w = hf.width;
    let h = hf.height;
    let mut flipped = vec![0u8; w * h * 4];
    for y in 0..h {
        let src_row = (h - 1 - y) * w * 4;
        let dst_row = y * w * 4;
        flipped[dst_row..dst_row + w * 4].copy_from_slice(&raw[src_row..src_row + w * 4]);
    }
    encode_rgba_png(w as u32, h as u32, &flipped)
}

/// Bilinearly scale an RGBA source image `(sw, sh)` into panel `(pw, ph)`.
fn scale_rgba_nearest_bilinear(src: &[u8], sw: usize, sh: usize, pw: usize, ph: usize) -> Vec<u8> {
    let mut out = vec![0u8; pw * ph * 4];
    for y in 0..ph {
        let fy = (y as f32 / (ph.max(2) - 1) as f32) * (sh.max(2) - 1) as f32;
        let y0 = (fy.floor() as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;
        // Flip vertical so +Y North is up in 2D map views
        let sy0 = sh - 1 - y0;
        let sy1 = sh - 1 - y1;
        for x in 0..pw {
            let fx = (x as f32 / (pw.max(2) - 1) as f32) * (sw.max(2) - 1) as f32;
            let x0 = (fx.floor() as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;
            let i00 = (sy0 * sw + x0) * 4;
            let i10 = (sy0 * sw + x1) * 4;
            let i01 = (sy1 * sw + x0) * 4;
            let i11 = (sy1 * sw + x1) * 4;
            let dst = (y * pw + x) * 4;
            for c in 0..4 {
                let top = src[i00 + c] as f32 * (1.0 - tx) + src[i10 + c] as f32 * tx;
                let bot = src[i01 + c] as f32 * (1.0 - tx) + src[i11 + c] as f32 * tx;
                out[dst + c] = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Render a 2×2 **Terrain Studio Diagnostic PNG**:
/// - Top-Left: 3D oblique hero shaded relief
/// - Top-Right: Chiba (2008) Red Relief Image Map (RRIM)
/// - Bottom-Left: Tarboton $D_\infty$ log-flow hydrology (or Swift–Hohenberg ripples / clay pan for desert)
/// - Bottom-Right: Zakšek 16-azimuth Sky-View Factor (or macro-dune horizon shadow map for desert)
pub fn render_terrain_diagnostic_png(
    hf: &HeightField,
    mesh: &FloraMesh,
    geo: &GeomorphSuite,
    is_desert: bool,
    panel_px: u32,
) -> Vec<u8> {
    let p = panel_px.clamp(128, 512) as usize;
    let w = hf.width;
    let h = hf.height;

    // Panel 0 (Top-Left): 3D oblique studio render of terrain mesh
    let p0 = render_single_view_rgba(mesh, p as u32, p as u32, -40.0, 32.0);

    // Panel 1 (Top-Right): Chiba RRIM
    let rrim_raw = compute_rrim_rgba(hf, &geo.openness);
    let p1 = scale_rgba_nearest_bilinear(&rrim_raw, w, h, p, p);

    // Panel 2 (Bottom-Left): D-inf dendritic rivers (alpine) or Ripples + Clay Pan (desert)
    let mut p2_raw = vec![0u8; w * h * 4];
    if is_desert {
        let ripples = hf.ripples.as_deref();
        let bedrock = hf.bedrock.as_deref();
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let r_val = ripples.map(|r| (r[idx] / 0.06) * 0.5 + 0.5).unwrap_or(0.5);
                let depth = bedrock
                    .map(|b| (hf.elevations[idx] - b[idx]).max(0.0))
                    .unwrap_or(2.0);
                let pan = 1.0 - (depth / 0.25).clamp(0.0, 1.0);
                let [gx, gy] = hf.gradient(x, y);
                let shade = (0.65 - gx * 0.45 + gy * 0.35).clamp(0.2, 1.15);
                let r = ((0.76 * r_val + 0.20) * shade * (1.0 - 0.35 * pan) + 0.32 * pan).clamp(0.0, 1.0);
                let g = ((0.58 * r_val + 0.16) * shade * (1.0 - 0.35 * pan) + 0.28 * pan).clamp(0.0, 1.0);
                let b = ((0.36 * r_val + 0.10) * shade * (1.0 - 0.20 * pan) + 0.24 * pan).clamp(0.0, 1.0);
                let o = idx * 4;
                p2_raw[o] = (r * 255.0).round() as u8;
                p2_raw[o + 1] = (g * 255.0).round() as u8;
                p2_raw[o + 2] = (b * 255.0).round() as u8;
                p2_raw[o + 3] = 255;
            }
        }
    } else {
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let [gx, gy] = hf.gradient(x, y);
                let hill = (0.68 - gx * 0.45 + gy * 0.38).clamp(0.18, 1.0);
                let river = ((geo.dinf.log_flow_area[idx] - 1.3) / 3.8).clamp(0.0, 1.0);
                let r = (hill * 0.32 * (1.0 - river) + 0.08 * river).clamp(0.0, 1.0);
                let g = (hill * 0.36 * (1.0 - river) + 0.56 * river).clamp(0.0, 1.0);
                let b = (hill * 0.34 * (1.0 - river) + 0.96 * river).clamp(0.0, 1.0);
                let o = idx * 4;
                p2_raw[o] = (r * 255.0).round() as u8;
                p2_raw[o + 1] = (g * 255.0).round() as u8;
                p2_raw[o + 2] = (b * 255.0).round() as u8;
                p2_raw[o + 3] = 255;
            }
        }
    }
    let p2 = scale_rgba_nearest_bilinear(&p2_raw, w, h, p, p);

    // Panel 3 (Bottom-Right): Zakšek SVF (alpine) or Macro-Dune Horizon Shadows (desert)
    let mut p3_raw = vec![0u8; w * h * 4];
    if is_desert {
        let horizon = compute_dune_horizon_map(hf, 215.0);
        let sun_elev = 18.0f32.to_radians();
        for idx in 0..(w * h) {
            let shadow = ((sun_elev - horizon[idx]) / 0.14).clamp(0.0, 1.0);
            let lit = 0.22 + 0.78 * shadow;
            let o = idx * 4;
            p3_raw[o] = (lit * 245.0).round() as u8;
            p3_raw[o + 1] = (lit * 206.0).round() as u8;
            p3_raw[o + 2] = (lit * 145.0).round() as u8;
            p3_raw[o + 3] = 255;
        }
    } else {
        for idx in 0..(w * h) {
            let s = ((geo.svf[idx] - 0.45) / 0.55).clamp(0.0, 1.0);
            let o = idx * 4;
            p3_raw[o] = (s * 238.0).round() as u8;
            p3_raw[o + 1] = (s * 244.0).round() as u8;
            p3_raw[o + 2] = ((0.12 + 0.88 * s) * 252.0).round() as u8;
            p3_raw[o + 3] = 255;
        }
    }
    let p3 = scale_rgba_nearest_bilinear(&p3_raw, w, h, p, p);

    // Compose 2×2 sheet with crisp 2px studio divider
    let out_w = p * 2;
    let out_h = p * 2;
    let mut out = vec![0u8; out_w * out_h * 4];
    let panels = [(&p0, 0, 0), (&p1, p, 0), (&p2, 0, p), (&p3, p, p)];
    for (src, ox, oy) in panels {
        for y in 0..p {
            let src_row = y * p * 4;
            let dst_row = ((oy + y) * out_w + ox) * 4;
            out[dst_row..dst_row + p * 4].copy_from_slice(&src[src_row..src_row + p * 4]);
        }
    }
    // 2px neutral divider cross
    for x in 0..out_w {
        for dy in 0..2 {
            let idx = ((p - 1 + dy) * out_w + x) * 4;
            out[idx..idx + 4].copy_from_slice(&[34, 38, 44, 255]);
        }
    }
    for y in 0..out_h {
        for dx in 0..2 {
            let idx = (y * out_w + (p - 1 + dx)) * 4;
            out[idx..idx + 4].copy_from_slice(&[34, 38, 44, 255]);
        }
    }

    encode_rgba_png(out_w as u32, out_h as u32, &out)
}
