//! World-scale diagnostic studio PNGs for Milestone 2.3 (`ecosystem`, `snow_field`, `neural_clouds`).

use crate::{encode_rgba_png, render_single_view_rgba};
use rootcause_atmo::{GeneratedNeuralClouds, GeneratedSnowField};
use rootcause_eco::EcoInstance;
use rootcause_geology::CliffAnchor;
use rootcause_terrain::{GeneratedWaterNetwork, GeomorphSuite, HeightField};

/// Render a 2D ecological map PNG: shaded relief + Tarboton $D_\infty$ rivers + cliff exclusion
/// anchors + color-coded canopy crowns scaled by real crown radius.
pub fn render_ecosystem_map_png(
    hf: &HeightField,
    geo: &GeomorphSuite,
    instances: &[EcoInstance],
    cliffs: &[CliffAnchor],
    size_px: u32,
) -> Vec<u8> {
    let s = size_px.clamp(256, 1024) as usize;
    let w = hf.width;
    let h = hf.height;
    let mut rgba = vec![0u8; s * s * 4];

    // 1. Background hillshade + dendritic river channels
    for py in 0..s {
        let fy = (1.0 - py as f32 / (s - 1) as f32) * (h - 1) as f32;
        let gy = (fy.round() as usize).min(h - 1);
        for px in 0..s {
            let fx = (px as f32 / (s - 1) as f32) * (w - 1) as f32;
            let gx = (fx.round() as usize).min(w - 1);
            let idx = gy * w + gx;
            let [dx, dy] = hf.gradient(gx, gy);
            let hill = (0.64 - dx * 0.42 + dy * 0.36).clamp(0.22, 1.0);
            let river = ((geo.dinf.log_flow_area[idx] - 1.5) / 3.5).clamp(0.0, 1.0);
            let svf = geo.svf[idx].clamp(0.4, 1.0);

            let r = (hill * 0.44 * svf * (1.0 - river) + 0.10 * river).clamp(0.0, 1.0);
            let g = (hill * 0.47 * svf * (1.0 - river) + 0.48 * river).clamp(0.0, 1.0);
            let b = (hill * 0.40 * svf * (1.0 - river) + 0.86 * river).clamp(0.0, 1.0);

            let o = (py * s + px) * 4;
            rgba[o] = (r * 255.0).round() as u8;
            rgba[o + 1] = (g * 255.0).round() as u8;
            rgba[o + 2] = (b * 255.0).round() as u8;
            rgba[o + 3] = 255;
        }
    }

    let [world_w, world_h] = hf.world_size_m();
    let px_per_m = s as f32 / world_w.max(1.0);

    let mut draw_disc = |wx: f32, wy: f32, rad_m: f32, col: [u8; 3], rim: [u8; 3]| {
        let u = ((wx - hf.origin_xy[0]) / world_w).clamp(0.0, 1.0);
        let v = ((wy - hf.origin_xy[1]) / world_h).clamp(0.0, 1.0);
        let cx = u * (s - 1) as f32;
        let cy = (1.0 - v) * (s - 1) as f32;
        let r_px = (rad_m * px_per_m).clamp(2.0, 32.0);
        let x0 = ((cx - r_px).floor() as isize).max(0) as usize;
        let x1 = ((cx + r_px).ceil() as isize).min((s - 1) as isize) as usize;
        let y0 = ((cy - r_px).floor() as isize).max(0) as usize;
        let y1 = ((cy + r_px).ceil() as isize).min((s - 1) as isize) as usize;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                if d <= r_px {
                    let o = (y * s + x) * 4;
                    let c = if d > r_px - 1.2 { rim } else { col };
                    rgba[o] = c[0];
                    rgba[o + 1] = c[1];
                    rgba[o + 2] = c[2];
                    rgba[o + 3] = 255;
                }
            }
        }
    };

    // 2. Draw cliff exclusion anchors in warm slate-ochre
    for c in cliffs {
        draw_disc(
            c.position_m[0],
            c.position_m[1],
            c.size_m * 0.45,
            [146, 132, 118],
            [72, 62, 54],
        );
    }

    // 3. Draw surviving ecological crowns sorted by height (tallest crowns on top)
    let mut order: Vec<usize> = (0..instances.len()).collect();
    order.sort_by(|&a, &b| instances[a].height_m.total_cmp(&instances[b].height_m));
    for idx in order {
        let inst = &instances[idx];
        let (col, rim) = match inst.species.as_str() {
            "scots_pine" => ([38, 96, 52], [20, 54, 28]),
            "european_beech" => ([74, 148, 62], [38, 86, 32]),
            "banana" => ([112, 186, 54], [62, 112, 26]),
            _ => ([116, 112, 108], [64, 62, 60]),
        };
        draw_disc(inst.position_m[0], inst.position_m[1], inst.crown_radius_m, col, rim);
    }

    encode_rgba_png(s as u32, s as u32, &rgba)
}

/// Render a 2-panel side-by-side Snow & Whiteout Studio Diagnostic PNG:
/// - Left: 3D oblique snow-draped massif shaded by Zakšek overcast sky visibility
/// - Right: Snowpack lee-drift depth heatmap (dark cliff rock -> crisp cyan-white deep lee drifts)
pub fn render_snow_diagnostic_png(
    hf: &HeightField,
    snow: &GeneratedSnowField,
    panel_px: u32,
) -> Vec<u8> {
    let p = panel_px.clamp(192, 512) as usize;
    let left = render_single_view_rgba(&snow.mesh, p as u32, p as u32, -40.0, 32.0);

    let w = hf.width;
    let h = hf.height;
    let max_d = snow.report.max_drift_depth_m.max(0.5);
    let mut right = vec![0u8; p * p * 4];
    for py in 0..p {
        let fy = (1.0 - py as f32 / (p - 1) as f32) * (h - 1) as f32;
        let gy = (fy.round() as usize).min(h - 1);
        for px in 0..p {
            let fx = (px as f32 / (p - 1) as f32) * (w - 1) as f32;
            let gx = (fx.round() as usize).min(w - 1);
            let idx = gy * w + gx;
            let d = snow.snow_depth_m[idx];
            let t = (d / max_d).clamp(0.0, 1.0);
            let o = (py * p + px) * 4;
            if d < 0.08 {
                // Exposed avalanche-shed cliff rock
                right[o] = 56;
                right[o + 1] = 54;
                right[o + 2] = 60;
            } else {
                // Shallow cold ice-blue -> deep crisp white lee drift
                right[o] = (92.0 + 160.0 * t).round().clamp(0.0, 255.0) as u8;
                right[o + 1] = (146.0 + 108.0 * t).round().clamp(0.0, 255.0) as u8;
                right[o + 2] = (206.0 + 49.0 * t).round().clamp(0.0, 255.0) as u8;
            }
            right[o + 3] = 255;
        }
    }

    let out_w = p * 2;
    let mut out = vec![0u8; out_w * p * 4];
    for y in 0..p {
        let src_row = y * p * 4;
        let dst_l = (y * out_w) * 4;
        let dst_r = (y * out_w + p) * 4;
        out[dst_l..dst_l + p * 4].copy_from_slice(&left[src_row..src_row + p * 4]);
        out[dst_r..dst_r + p * 4].copy_from_slice(&right[src_row..src_row + p * 4]);
    }
    for y in 0..p {
        let idx = (y * out_w + p) * 4;
        out[idx..idx + 4].copy_from_slice(&[34, 38, 44, 255]);
    }
    encode_rgba_png(out_w as u32, p as u32, &out)
}

/// Encode the zero-GPU raymarched 512-MAC Grassi Neural Volumetric Cloud sky preview to PNG.
pub fn render_neural_clouds_png(clouds: &GeneratedNeuralClouds, width: u32, height: u32) -> Vec<u8> {
    let rgba = clouds.render_sky_preview_rgba(width, height);
    encode_rgba_png(width.clamp(64, 512), height.clamp(64, 512), &rgba)
}

/// Render a 2-panel hydrological water diagnostic PNG:
/// - Left: shaded relief overlaid with Beer-Lambert depth lakes, turquoise rivers & whitewater cascades
/// - Right: 3D oblique studio preview of the extracted water surface mesh
pub fn render_water_diagnostic_png(
    hf: &HeightField,
    water: &GeneratedWaterNetwork,
    panel_px: u32,
) -> Vec<u8> {
    let p = panel_px.clamp(192, 512) as usize;
    let w = hf.width;
    let h = hf.height;
    let mut left = vec![0u8; p * p * 4];
    for py in 0..p {
        let fy = (1.0 - py as f32 / (p - 1) as f32) * (h - 1) as f32;
        let gy = (fy.round() as usize).min(h - 1);
        for px in 0..p {
            let fx = (px as f32 / (p - 1) as f32) * (w - 1) as f32;
            let gx = (fx.round() as usize).min(w - 1);
            let idx = gy * w + gx;
            let [dx, dy] = hf.gradient(gx, gy);
            let hill = (0.62 - dx * 0.44 + dy * 0.36).clamp(0.18, 1.0);
            let d = water.depth_m[idx];
            let f = water.foam[idx].clamp(0.0, 1.0);
            let o = (py * p + px) * 4;
            if d > 0.0 {
                let abs_t = (1.0 - (-d * 0.42).exp()).clamp(0.0, 1.0);
                let r = (0.14 * (1.0 - abs_t) + 0.04 * abs_t) * (1.0 - f) + 0.94 * f;
                let g = (0.56 * (1.0 - abs_t) + 0.19 * abs_t) * (1.0 - f) + 0.97 * f;
                let b = (0.64 * (1.0 - abs_t) + 0.38 * abs_t) * (1.0 - f) + 1.00 * f;
                left[o] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
                left[o + 1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
                left[o + 2] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
            } else {
                left[o] = (hill * 112.0).round().clamp(0.0, 255.0) as u8;
                left[o + 1] = (hill * 118.0).round().clamp(0.0, 255.0) as u8;
                left[o + 2] = (hill * 108.0).round().clamp(0.0, 255.0) as u8;
            }
            left[o + 3] = 255;
        }
    }

    let right = render_single_view_rgba(&water.mesh, p as u32, p as u32, -125.0, 32.0);
    let out_w = p * 2;
    let mut out = vec![0u8; out_w * p * 4];
    for y in 0..p {
        let src_row = y * p * 4;
        let dst_l = (y * out_w) * 4;
        let dst_r = (y * out_w + p) * 4;
        out[dst_l..dst_l + p * 4].copy_from_slice(&left[src_row..src_row + p * 4]);
        out[dst_r..dst_r + p * 4].copy_from_slice(&right[src_row..src_row + p * 4]);
    }
    for y in 0..p {
        let idx = (y * out_w + p) * 4;
        out[idx..idx + 4].copy_from_slice(&[34, 38, 44, 255]);
    }
    encode_rgba_png(out_w as u32, p as u32, &out)
}
