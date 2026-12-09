//! 6-Frame Blind-Critic Lookdev Sheet & Automated Visual Telemetry Audit
//! (inspired by `Whiteout Polar Station` fixed-camera agent lookdev loop).
//!
//! Renders 6 fixed diagnostic viewpoints (`HERO 3/4`, `LOW EYE`, `BACKLIT RIM`,
//! `HIGH OVERVIEW`, `LEFT PROFILE`, `OVERHEAD PLAN`) into a `3×2` contact sheet PNG
//! and audits silhouette fill, viewport edge clipping, tonal contrast, and shadow/highlight balance.

use crate::{encode_rgba_png, render_single_view_rgba};
use rootcause_core::FloraMesh;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LookdevFrameMetric {
    pub camera: String,
    pub azimuth_deg: f32,
    pub elevation_deg: f32,
    pub foreground_fill_pct: f32,
    pub edge_clip_pct: f32,
    pub mean_luma: f32,
    pub contrast_std: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LookdevAuditReport {
    pub frames: Vec<LookdevFrameMetric>,
    pub overall_pass: bool,
    /// Actionable physical lookdev giveaways (`empty` = clean lookdev pass!).
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub giveaways: Vec<String>,
}

const LOOKDEV_CAMERAS: [(&str, f32, f32); 6] = [
    ("HERO 3/4", 38.0, 20.0),
    ("LOW EYE", 12.0, 7.0),
    ("BACKLIT RIM", -142.0, 16.0),
    ("HIGH OVERVIEW", 48.0, 52.0),
    ("LEFT PROFILE", -90.0, 12.0),
    ("OVERHEAD PLAN", 0.0, 86.0),
];

fn measure_frame(
    camera: &'static str,
    az: f32,
    el: f32,
    rgba: &[u8],
    w: usize,
    h: usize,
) -> LookdevFrameMetric {
    let mut fg_pixels = 0usize;
    let mut border_fg = 0usize;
    let mut border_total = 0usize;
    let mut lumas: Vec<f32> = Vec::with_capacity(w * h / 4);

    // Studio background gradient is pale cool grey (~212..242 RGB, low chroma)
    for y in 0..h {
        let bg_r = 236.0 + (208.0 - 236.0) * (y as f32 / (h - 1).max(1) as f32);
        let bg_g = 240.0 + (216.0 - 240.0) * (y as f32 / (h - 1).max(1) as f32);
        let bg_b = 244.0 + (224.0 - 244.0) * (y as f32 / (h - 1).max(1) as f32);
        let on_border = y == 0 || y == h - 1;
        for x in 0..w {
            let o = (y * w + x) * 4;
            let dr = (rgba[o] as f32 - bg_r).abs();
            let dg = (rgba[o + 1] as f32 - bg_g).abs();
            let db = (rgba[o + 2] as f32 - bg_b).abs();
            let is_fg = (dr + dg + db) > 14.0;
            if is_fg {
                fg_pixels += 1;
                let luma =
                    (0.2126 * rgba[o] as f32 + 0.7152 * rgba[o + 1] as f32 + 0.0722 * rgba[o + 2] as f32)
                        / 255.0;
                lumas.push(luma);
            }
            if on_border || x == 0 || x == w - 1 {
                border_total += 1;
                if is_fg {
                    border_fg += 1;
                }
            }
        }
    }

    let fill_pct = (fg_pixels as f32 / (w * h).max(1) as f32) * 100.0;
    let clip_pct = (border_fg as f32 / border_total.max(1) as f32) * 100.0;
    let mean_luma = if lumas.is_empty() {
        0.0
    } else {
        lumas.iter().copied().sum::<f32>() / lumas.len() as f32
    };
    let var = if lumas.is_empty() {
        0.0
    } else {
        lumas
            .iter()
            .map(|&l| (l - mean_luma) * (l - mean_luma))
            .sum::<f32>()
            / lumas.len() as f32
    };

    LookdevFrameMetric {
        camera: camera.to_string(),
        azimuth_deg: az,
        elevation_deg: el,
        foreground_fill_pct: fill_pct,
        edge_clip_pct: clip_pct,
        mean_luma,
        contrast_std: var.sqrt(),
    }
}

/// Render a 6-frame (`3×2`) blind-critic lookdev PNG contact sheet and compute visual telemetry.
pub fn render_lookdev_6frame_sheet(
    mesh: &FloraMesh,
    cell_px: u32,
) -> (Vec<u8>, LookdevAuditReport) {
    let cell = cell_px.clamp(160, 448) as usize;
    let cols = 3usize;
    let rows = 2usize;
    let out_w = cell * cols;
    let out_h = cell * rows;
    let mut out = vec![0u8; out_w * out_h * 4];
    let mut metrics = Vec::with_capacity(6);
    let mut giveaways = Vec::new();

    for (idx, &(cam_name, az, el)) in LOOKDEV_CAMERAS.iter().enumerate() {
        let frame = render_single_view_rgba(mesh, cell as u32, cell as u32, az, el);
        let m = measure_frame(cam_name, az, el, &frame, cell, cell);
        if m.foreground_fill_pct < 3.0 {
            giveaways.push(format!(
                "{cam_name}: asset nearly invisible ({:.1}% fill)",
                m.foreground_fill_pct
            ));
        }
        if m.mean_luma > 0.92 {
            giveaways.push(format!(
                "{cam_name}: blown-out highlights (mean luma {:.2})",
                m.mean_luma
            ));
        } else if m.foreground_fill_pct >= 3.0 && m.mean_luma < 0.08 {
            giveaways.push(format!(
                "{cam_name}: crushed black silhouette (mean luma {:.2})",
                m.mean_luma
            ));
        }
        if m.foreground_fill_pct >= 5.0 && m.contrast_std < 0.025 {
            giveaways.push(format!(
                "{cam_name}: flat lighting / low tonal separation (std {:.3})",
                m.contrast_std
            ));
        }
        metrics.push(m);

        let gx = idx % cols;
        let gy = idx / cols;
        let ox = gx * cell;
        let oy = gy * cell;
        for y in 0..cell {
            let src_row = y * cell * 4;
            let dst_row = ((oy + y) * out_w + ox) * 4;
            out[dst_row..dst_row + cell * 4].copy_from_slice(&frame[src_row..src_row + cell * 4]);
        }
    }

    // Crisp 2px studio grid lines
    for c in 1..cols {
        let x = c * cell;
        for y in 0..out_h {
            let o = (y * out_w + x) * 4;
            out[o..o + 4].copy_from_slice(&[54, 60, 68, 255]);
        }
    }
    for r in 1..rows {
        let y = r * cell;
        for x in 0..out_w {
            let o = (y * out_w + x) * 4;
            out[o..o + 4].copy_from_slice(&[54, 60, 68, 255]);
        }
    }

    let report = LookdevAuditReport {
        frames: metrics,
        overall_pass: giveaways.is_empty(),
        giveaways,
    };
    let png = encode_rgba_png(out_w as u32, out_h as u32, &out);
    (png, report)
}
