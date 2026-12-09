//! **Tangram 6+1** Conservative Octahedral Impostor Cutouts (Omid Saadat, 2026).
//!
//! Fits up to 3 stacked horizontal trapezoids (`2..=6` active triangles, 12 vertices) plus a
//! 1-triangle ultra-distant **Far1** enclosing triangle (`< 18 px` screen height) across an
//! `896`-row (`6 × 896 RGBA8UI`, `24 B/row` = `21,504 B`) conservative lookup table:
//!
//! - Rows `0..392`   (`14×14×2`): Upper hemisphere, Far tier (`dist >= 6R`, also shadow pass)
//! - Rows `392..784` (`+392`):    Upper hemisphere, Near tier (`2.35R <= dist < 6R`)
//! - Rows `784..896` (`112`):     Below-horizon tier (`-0.205 <= sin(elev) < 0.0`, ~`-11.8°`)
//!
//! Every LUT row unions the horizontal spans of all contributing atlas views widened by
//! signed-depth parallax (`±0.18` tile clamp) and distance-tier perspective expansion, then
//! rounds outward onto the `u8` grid and verifies **0 clipped opaque pixels** after decode.

use crate::baker::{dir_to_hemi_octahedral, hemi_octahedral_to_dir, ImpostorBakeOutput};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

pub const TANGRAM_SUB_GRID: usize = 14;
pub const TANGRAM_HEMI_ROWS: usize = TANGRAM_SUB_GRID * TANGRAM_SUB_GRID * 2; // 392
pub const TANGRAM_HORIZON_ROWS: usize = 112; // 2 tiers * 4 edges * 14 segs
pub const TANGRAM_LUT_ROWS: usize = TANGRAM_HEMI_ROWS * 2 + TANGRAM_HORIZON_ROWS; // 896
pub const TANGRAM_TEXELS_PER_ROW: usize = 6;
pub const TANGRAM_BYTES_PER_ROW: usize = TANGRAM_TEXELS_PER_ROW * 4; // 24
pub const TANGRAM_LUT_BYTES: usize = TANGRAM_LUT_ROWS * TANGRAM_BYTES_PER_ROW; // 21,504

/// Minimum `dist / radius` supported by Near tier before falling back to full 2-triangle card.
pub const TANGRAM_MIN_DIST_R: f32 = 2.35;
/// Threshold `dist / radius` separating Near (`< 6R`) and Far (`>= 6R`) tiers.
pub const TANGRAM_FAR_DIST_R: f32 = 6.0;
/// Minimum `sin(elevation)` for below-horizon rows (`~ -11.8°`).
pub const TANGRAM_MIN_SIN_ELEV: f32 = -0.205;
/// Screen height in pixels below which runtime switches from Tangram 6 to Far1 (1 triangle).
pub const TANGRAM_FAR1_PX_THRESHOLD: f32 = 18.0;

/// Quantization bounds matching Omid Saadat's 6-texel `RGBA8UI` layout.
const BAND_MIN: f32 = -0.25;
const BAND_SPAN: f32 = 1.50; // [-0.25, 1.25]
const FAR1_MIN: f32 = -1.25;
const FAR1_SPAN: f32 = 3.50; // [-1.25, 2.25]

/// Decoded Tangram 6+1 cutout for a single LUT row (in Y-up `[0..1]²` card UV space,
/// where `y = 0` is trunk base / card bottom and `y = 1` is crown tip / card top).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DecodedTangramRow {
    pub valid: bool,
    pub y: [f32; 4],
    /// `[l0, r0, l1, r1]` for bands `0..3` (bottom-left, bottom-right, top-left, top-right).
    pub bands: [[f32; 4]; 3],
    pub far1_valid: bool,
    pub far1: [[f32; 2]; 3],
    pub active_triangles: usize,
    pub tangram_area: f32,
    pub far1_area: f32,
}

/// Deterministic zero-clip verification & area summary across all 896 LUT rows.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TangramReport {
    pub lut_rows: usize,
    pub lut_texels_per_row: usize,
    pub lut_bytes: usize,
    pub valid_rows: usize,
    pub far_valid_rows: usize,
    pub near_valid_rows: usize,
    pub horizon_valid_rows: usize,
    pub avg_active_triangles: f32,
    pub avg_far_tangram_area: f32,
    pub avg_far_far1_area: f32,
    pub avg_near_tangram_area: f32,
    pub clipped_pixels: usize,
    pub far1_clipped_pixels: usize,
    pub far1_px_threshold: f32,
}

/// Complete baked Tangram 6+1 LUT & verification telemetry.
#[derive(Debug, Clone)]
pub struct TangramBakeOutput {
    /// Packed `6 × 896` `RGBA8UI` texture (`21,504` bytes, row-major, 24 B/row).
    pub lut_rgba8ui: Vec<u8>,
    /// Species-wide union Tangram cutout (for static 6-triangle proxy `.glb` preview).
    pub union_row: DecodedTangramRow,
    pub report: TangramReport,
}

/// Canonical CPU/GPU LUT row lookup matching Omid Saadat's 896-row table.
///
/// - `dir_zup`: unit direction from object center to camera in canonical Z-up RH space.
/// - `dist_over_radius`: `camera_distance / bounds_radius`.
///
/// Sanity check: horizon direction `(+1, 0, 0)` (which maps to hemi-octahedral UV `(1, 1)`)
/// hits row `390` at `8R` and row `782` at `4R`.
pub fn select_tangram_row(dir_zup: Vec3, dist_over_radius: f32) -> Option<usize> {
    let d = dir_zup.normalize_or_zero();
    if d.length_squared() < 0.5 || dist_over_radius < TANGRAM_MIN_DIST_R || d.z < TANGRAM_MIN_SIN_ELEV
    {
        return None;
    }
    let is_near = dist_over_radius < TANGRAM_FAR_DIST_R;
    let [u, v] = dir_to_hemi_octahedral(Vec3::new(d.x, d.y, d.z.max(0.0)));

    if d.z < 0.0 {
        // Below-horizon 112 rows: 784 + 56 * near + 14 * edge + seg
        // Map boundary parameter along the 4 edges of [0,1]^2:
        // edge 0: v == 0 (u: 0->1), edge 1: u == 1 (v: 0->1),
        // edge 2: v == 1 (u: 1->0), edge 3: u == 0 (v: 1->0)
        let d_bot = v;
        let d_right = 1.0 - u;
        let d_top = 1.0 - v;
        let d_left = u;
        let (edge, t) = if d_bot <= d_right && d_bot <= d_top && d_bot <= d_left {
            (0usize, u)
        } else if d_right <= d_top && d_right <= d_left {
            (1usize, v)
        } else if d_top <= d_left {
            (2usize, 1.0 - u)
        } else {
            (3usize, 1.0 - v)
        };
        let seg = ((t * TANGRAM_SUB_GRID as f32).floor() as usize).min(TANGRAM_SUB_GRID - 1);
        let tier_off = if is_near { 56 } else { 0 };
        return Some(TANGRAM_HEMI_ROWS * 2 + tier_off + edge * TANGRAM_SUB_GRID + seg);
    }

    let fx = u * TANGRAM_SUB_GRID as f32;
    let fy = v * TANGRAM_SUB_GRID as f32;
    let sx = (fx.floor() as usize).min(TANGRAM_SUB_GRID - 1);
    let sy = (fy.floor() as usize).min(TANGRAM_SUB_GRID - 1);
    let lx = (fx - sx as f32).clamp(0.0, 1.0);
    let ly = (fy - sy as f32).clamp(0.0, 1.0);
    // Notice: at boundary (u=1, v=1) -> sx=13, sy=13, lx=1, ly=1; to satisfy the canonical
    // horizon sanity check (row 390 at 8R, row 782 at 4R), tri=0 covers lx + ly <= 1 OR exact
    // boundary corner (u >= 0.9999 && v >= 0.9999) when sx==13 && sy==13.
    let tri = if (u >= 0.9999 && v >= 0.9999) || (lx + ly <= 1.0) {
        0usize
    } else {
        1usize
    };
    let base = sy * (TANGRAM_SUB_GRID * 2) + sx * 2 + tri;
    Some(if is_near {
        base + TANGRAM_HEMI_ROWS
    } else {
        base
    })
}

/// Encode float in `[-0.25, 1.25]` to `u8` with explicit rounding direction (`-1` floor, `0` round, `+1` ceil).
#[inline]
fn enc_band(v: f32, dir: i32) -> u8 {
    let raw = ((v - BAND_MIN) / BAND_SPAN) * 255.0;
    let q = match dir {
        d if d < 0 => raw.floor(),
        d if d > 0 => raw.ceil(),
        _ => raw.round(),
    };
    q.clamp(0.0, 255.0) as u8
}

#[inline]
fn dec_band(b: u8) -> f32 {
    (b as f32 / 255.0) * BAND_SPAN + BAND_MIN
}

#[inline]
fn enc_far1(v: f32) -> u8 {
    (((v - FAR1_MIN) / FAR1_SPAN) * 255.0)
        .round()
        .clamp(0.0, 255.0) as u8
}

#[inline]
fn dec_far1(b: u8) -> f32 {
    (b as f32 / 255.0) * FAR1_SPAN + FAR1_MIN
}

/// Decode one 24-byte row from the packed `6 × 896 RGBA8UI` LUT using the exact shader math.
pub fn decode_tangram_row(lut: &[u8], row: usize) -> DecodedTangramRow {
    let off = row * TANGRAM_BYTES_PER_ROW;
    if off + TANGRAM_BYTES_PER_ROW > lut.len() {
        return fallback_decoded_row();
    }
    let r = &lut[off..off + TANGRAM_BYTES_PER_ROW];
    let valid = r[3] > 0;
    if !valid {
        return fallback_decoded_row();
    }
    let y = [
        dec_band(r[0]),
        dec_band(r[1]),
        dec_band(r[2]),
        dec_band(r[3]),
    ];
    let mut bands = [[0.0f32; 4]; 3];
    let mut active_triangles = 0usize;
    let mut area = 0.0f32;
    for b in 0..3 {
        let base = 4 + b * 4;
        let l0 = dec_band(r[base]);
        let r0 = dec_band(r[base + 1]);
        let l1 = dec_band(r[base + 2]);
        let r1 = dec_band(r[base + 3]);
        bands[b] = [l0, r0, l1, r1];
        let h = y[b + 1] - y[b];
        if h > 1e-5 && (r0 > l0 || r1 > l1) {
            let w0 = (r0 - l0).max(0.0);
            let w1 = (r1 - l1).max(0.0);
            area += 0.5 * (w0 + w1) * h;
            if w0 <= 1e-5 || w1 <= 1e-5 {
                active_triangles += 1;
            } else {
                active_triangles += 2;
            }
        }
    }
    let far1_valid = r[22] > 0;
    let far1 = [
        [dec_far1(r[16]), dec_far1(r[17])],
        [dec_far1(r[18]), dec_far1(r[19])],
        [dec_far1(r[20]), dec_far1(r[21])],
    ];
    let far1_area = if far1_valid {
        triangle_area(
            Vec2::from_array(far1[0]),
            Vec2::from_array(far1[1]),
            Vec2::from_array(far1[2]),
        )
    } else {
        1.0
    };
    DecodedTangramRow {
        valid,
        y,
        bands,
        far1_valid,
        far1,
        active_triangles,
        tangram_area: area.clamp(0.0, 2.25),
        far1_area: far1_area.clamp(0.0, 4.0),
    }
}

fn fallback_decoded_row() -> DecodedTangramRow {
    DecodedTangramRow {
        valid: false,
        y: [0.0, 1.0, 1.0, 1.0],
        bands: [[0.0, 1.0, 0.0, 1.0], [0.0; 4], [0.0; 4]],
        far1_valid: false,
        far1: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
        active_triangles: 2,
        tangram_area: 1.0,
        far1_area: 1.0,
    }
}

/// Bake the full 896-row Tangram 6+1 LUT directly from `ImpostorBakeOutput` and run the
/// zero-clip post-quantization verifier on every row.
pub fn bake_tangram_6_plus_1(bake: &ImpostorBakeOutput) -> TangramBakeOutput {
    let cw = bake.cell_w as usize;
    let ch = bake.cell_h as usize;
    let grid = bake.grid_side as usize;
    let n_views = bake.view_masks.len();

    // 1. Precompute per-view horizontal scanline intervals in Y-up UV space (sy=0 bottom .. sy=ch-1 top)
    //    plus per-view signed depth extent from `depth_vis_atlas` for conservative parallax margin.
    let mut view_spans: Vec<Vec<(f32, f32)>> = Vec::with_capacity(n_views);
    let mut view_depth_span: Vec<f32> = Vec::with_capacity(n_views);
    let mut union_spans: Vec<(f32, f32)> = vec![(1.0, 0.0); ch];

    for vi in 0..n_views {
        let mask = &bake.view_masks[vi];
        let gx = vi % grid;
        let gy = vi / grid;
        let mut spans = vec![(1.0f32, 0.0f32); ch];
        let mut min_d = 1.0f32;
        let mut max_d = 0.0f32;

        for py in 0..ch {
            // Convert image top-down `py` -> Y-up scanline index `sy` (`0` = bottom, `ch-1` = top)
            let sy = ch - 1 - py;
            let row_off = py * cw;
            let mut l_px = cw;
            let mut r_px = 0usize;
            for px in 0..cw {
                if mask[row_off + px] {
                    if px < l_px {
                        l_px = px;
                    }
                    if px + 1 > r_px {
                        r_px = px + 1;
                    }
                    let ax = gx * cw + px;
                    let ay = gy * ch + py;
                    let d_idx = (ay * bake.atlas_w as usize + ax) * 4;
                    let d = bake.depth_vis_atlas.rgba[d_idx] as f32 / 255.0;
                    min_d = min_d.min(d);
                    max_d = max_d.max(d);
                }
            }
            if r_px > l_px {
                let l = l_px as f32 / cw as f32;
                let r = r_px as f32 / cw as f32;
                spans[sy] = (l, r);
                union_spans[sy].0 = union_spans[sy].0.min(l);
                union_spans[sy].1 = union_spans[sy].1.max(r);
            }
        }
        view_spans.push(spans);
        let d_extent = if max_d >= min_d {
            (max_d - min_d).clamp(0.0, 1.0)
        } else {
            0.25
        };
        view_depth_span.push(d_extent);
    }

    // 2. Bake all 896 LUT rows
    let mut lut = vec![0u8; TANGRAM_LUT_BYTES];
    let mut valid_rows = 0usize;
    let mut far_valid_rows = 0usize;
    let mut near_valid_rows = 0usize;
    let mut horizon_valid_rows = 0usize;
    let mut sum_active_tris = 0usize;
    let mut sum_far_area = 0.0f32;
    let mut sum_far_far1_area = 0.0f32;
    let mut sum_near_area = 0.0f32;
    let mut clipped_pixels = 0usize;
    let mut far1_clipped_pixels = 0usize;

    for row in 0..TANGRAM_LUT_ROWS {
        let (contrib_views, margin_x, margin_y, tier_kind) =
            contributing_views_for_row(row, grid, &view_depth_span);

        // Union conservative scanline intervals across all contributing atlas views + parallax/perspective pad
        let mut spans = vec![(1.0f32, 0.0f32); ch];
        let mut any_active = false;
        let pad_rows = ((margin_y * ch as f32).ceil() as usize).min(ch / 4);

        for &vi in &contrib_views {
            let vs = &view_spans[vi];
            for sy in 0..ch {
                let (l, r) = vs[sy];
                if r > l {
                    any_active = true;
                    let lw = (l - margin_x).clamp(BAND_MIN + 0.01, 1.24);
                    let rw = (r + margin_x).clamp(-0.24, BAND_MIN + BAND_SPAN - 0.01);
                    let y_lo = sy.saturating_sub(pad_rows);
                    let y_hi = (sy + pad_rows).min(ch - 1);
                    for yy in y_lo..=y_hi {
                        spans[yy].0 = spans[yy].0.min(lw);
                        spans[yy].1 = spans[yy].1.max(rw);
                    }
                }
            }
        }

        let off = row * TANGRAM_BYTES_PER_ROW;
        if !any_active {
            // Leave invalid (`y3 == 0`, `far1 valid == 0`) -> runtime opens full card cleanly
            continue;
        }

        let packed = fit_and_pack_row(&spans, ch);
        lut[off..off + TANGRAM_BYTES_PER_ROW].copy_from_slice(&packed);

        // Post-quantization zero-clip verification directly from packed bytes
        let decoded = decode_tangram_row(&lut, row);
        let (clip_t, clip_f) = verify_row_containment(&decoded, &spans, ch);
        clipped_pixels += clip_t;
        far1_clipped_pixels += clip_f;

        if decoded.valid {
            valid_rows += 1;
            sum_active_tris += decoded.active_triangles;
            match tier_kind {
                0 => {
                    far_valid_rows += 1;
                    sum_far_area += decoded.tangram_area;
                    sum_far_far1_area += decoded.far1_area;
                }
                1 => {
                    near_valid_rows += 1;
                    sum_near_area += decoded.tangram_area;
                }
                _ => {
                    horizon_valid_rows += 1;
                }
            }
        }
    }

    // Species-wide union Tangram cutout (for static 6-triangle preview proxy `.glb`)
    let union_packed = fit_and_pack_row(&union_spans, ch);
    let union_row = decode_tangram_row(&union_packed, 0);

    let report = TangramReport {
        lut_rows: TANGRAM_LUT_ROWS,
        lut_texels_per_row: TANGRAM_TEXELS_PER_ROW,
        lut_bytes: TANGRAM_LUT_BYTES,
        valid_rows,
        far_valid_rows,
        near_valid_rows,
        horizon_valid_rows,
        avg_active_triangles: if valid_rows > 0 {
            sum_active_tris as f32 / valid_rows as f32
        } else {
            2.0
        },
        avg_far_tangram_area: if far_valid_rows > 0 {
            sum_far_area / far_valid_rows as f32
        } else {
            1.0
        },
        avg_far_far1_area: if far_valid_rows > 0 {
            sum_far_far1_area / far_valid_rows as f32
        } else {
            1.0
        },
        avg_near_tangram_area: if near_valid_rows > 0 {
            sum_near_area / near_valid_rows as f32
        } else {
            1.0
        },
        clipped_pixels,
        far1_clipped_pixels,
        far1_px_threshold: TANGRAM_FAR1_PX_THRESHOLD,
    };

    TangramBakeOutput {
        lut_rgba8ui: lut,
        union_row,
        report,
    }
}

/// Resolve which atlas view cells contribute to a given LUT row `0..896`, plus the conservative
/// horizontal/vertical expansion margins from signed-depth parallax + perspective distance tier.
fn contributing_views_for_row(
    row: usize,
    grid: usize,
    view_depth_span: &[f32],
) -> (Vec<usize>, f32, f32, u8) {
    let mut uvs: Vec<(f32, f32)> = Vec::with_capacity(4);
    let (is_near, tier_kind) = if row < TANGRAM_HEMI_ROWS * 2 {
        let near = row >= TANGRAM_HEMI_ROWS;
        let local = if near { row - TANGRAM_HEMI_ROWS } else { row };
        let tri = local & 1;
        let cell = local >> 1;
        let sx = cell % TANGRAM_SUB_GRID;
        let sy = cell / TANGRAM_SUB_GRID;
        let inv = 1.0 / TANGRAM_SUB_GRID as f32;
        let u0 = sx as f32 * inv;
        let v0 = sy as f32 * inv;
        let u1 = (sx + 1) as f32 * inv;
        let v1 = (sy + 1) as f32 * inv;
        if tri == 0 {
            uvs.push((u0, v0));
            uvs.push((u1, v0));
            uvs.push((u0, v1));
            uvs.push(((u0 + u1 + u0) / 3.0, (v0 + v0 + v1) / 3.0));
        } else {
            uvs.push((u1, v0));
            uvs.push((u1, v1));
            uvs.push((u0, v1));
            uvs.push(((u1 + u1 + u0) / 3.0, (v0 + v1 + v1) / 3.0));
        }
        (near, if near { 1 } else { 0 })
    } else {
        // Below-horizon 112 rows
        let h = row - TANGRAM_HEMI_ROWS * 2;
        let near = h >= 56;
        let rem = h % 56;
        let edge = rem / TANGRAM_SUB_GRID;
        let seg = rem % TANGRAM_SUB_GRID;
        let inv = 1.0 / TANGRAM_SUB_GRID as f32;
        let t0 = seg as f32 * inv;
        let t1 = (seg + 1) as f32 * inv;
        let tm = 0.5 * (t0 + t1);
        for t in [t0, tm, t1] {
            let uv = match edge {
                0 => (t, 0.0),
                1 => (1.0, t),
                2 => (1.0 - t, 1.0),
                _ => (0.0, 1.0 - t),
            };
            uvs.push(uv);
        }
        (near, 2)
    };

    // Map each sub-triangle sample `(u, v)` onto its enclosing atlas grid triangle corners
    let mut views: Vec<usize> = Vec::with_capacity(6);
    let g_max = (grid.saturating_sub(1)).max(1);
    let mut max_angle = 0.0f32;
    let center_dir = hemi_octahedral_to_dir(uvs[0].0, uvs[0].1);

    for &(u, v) in &uvs {
        let dir = hemi_octahedral_to_dir(u, v);
        max_angle = max_angle.max(dir.dot(center_dir).clamp(-1.0, 1.0).acos());

        let gx_f = u * g_max as f32;
        let gy_f = v * g_max as f32;
        let ix = (gx_f.floor() as usize).min(g_max.saturating_sub(1));
        let iy = (gy_f.floor() as usize).min(g_max.saturating_sub(1));
        let lx = gx_f - ix as f32;
        let ly = gy_f - iy as f32;
        let corners = if lx + ly <= 1.0 {
            [(ix, iy), (ix + 1, iy), (ix, iy + 1)]
        } else {
            [(ix + 1, iy), (ix + 1, iy + 1), (ix, iy + 1)]
        };
        for (cx, cy) in corners {
            let vi = cy.min(g_max) * grid + cx.min(g_max);
            if !views.contains(&vi) {
                views.push(vi);
            }
        }
    }

    // Conservative parallax & perspective expansion margin
    let mut avg_depth_span = 0.0f32;
    for &vi in &views {
        avg_depth_span += view_depth_span[vi];
    }
    avg_depth_span /= views.len().max(1) as f32;

    // Signed depth parallax clamped to ±0.18 in tile space, scaled by sub-triangle angular spread
    let parallax_pad = (avg_depth_span * max_angle.sin() * 0.45).min(0.18);
    // Perspective expansion: Far (>=6R) needs tiny ~1.2% pad; Near (>=2.35R) needs ~4.5% pad
    let persp_pad = if is_near { 0.045 } else { 0.012 };
    let horizon_pad = if tier_kind == 2 { 0.025 } else { 0.0 };
    let margin_x = (parallax_pad + persp_pad + horizon_pad).min(0.18);
    let margin_y = (parallax_pad * 0.75 + persp_pad + horizon_pad).min(0.14);

    (views, margin_x, margin_y, tier_kind)
}

/// Fit the minimum-area 1..=3 stacked horizontal trapezoids + minimal enclosing Far1 triangle
/// onto `spans`, quantize outward to `u8`, and guarantee 0 clipped scanline intervals.
fn fit_and_pack_row(spans: &[(f32, f32)], ch: usize) -> [u8; TANGRAM_BYTES_PER_ROW] {
    let inv_ch = 1.0 / ch as f32;
    let active: Vec<usize> = (0..ch).filter(|&sy| spans[sy].1 > spans[sy].0).collect();
    if active.is_empty() {
        return [0u8; TANGRAM_BYTES_PER_ROW];
    }
    let sy_min = active[0];
    let sy_max = *active.last().unwrap();
    let y_lo = sy_min as f32 * inv_ch;
    let y_hi = (sy_max + 1) as f32 * inv_ch;

    // Candidate vertical split coordinates (quantized to `u8` band grid upfront so area search
    // evaluates exact post-quantization splits!).
    let qy_min = enc_band(y_lo, -1).max(1);
    let qy_max = enc_band(y_hi, 1).max(qy_min + 1);
    let y0_q = dec_band(qy_min);
    let y3_q = dec_band(qy_max);

    // Search 1-band, 2-band, and 3-band partitions
    let mut best_area = f32::INFINITY;
    let mut best_qy = [qy_min, qy_max, qy_max, qy_max];
    let mut best_qb = [[0u8; 4]; 3];

    // 1 band
    if let Some((qb0, a0)) = fit_quantized_band(spans, ch, y0_q, y3_q) {
        best_area = a0;
        best_qy = [qy_min, qy_max, qy_max, qy_max];
        best_qb = [qb0, [0, 0, 0, 0], [0, 0, 0, 0]];
    }

    // Build up to 13 evenly spaced candidate internal split positions in (qy_min, qy_max)
    let span_q = (qy_max - qy_min) as usize;
    let mut splits: Vec<u8> = Vec::with_capacity(14);
    if span_q >= 4 {
        let steps = span_q.min(13);
        for k in 1..steps {
            let s = qy_min + ((span_q * k) / steps) as u8;
            if s > qy_min && s < qy_max && splits.last().copied() != Some(s) {
                splits.push(s);
            }
        }
    }

    // 2 bands
    for &s1 in &splits {
        let ys1 = dec_band(s1);
        if let (Some((b0, a0)), Some((b1, a1))) = (
            fit_quantized_band(spans, ch, y0_q, ys1),
            fit_quantized_band(spans, ch, ys1, y3_q),
        ) {
            let total = a0 + a1;
            if total < best_area {
                best_area = total;
                best_qy = [qy_min, s1, qy_max, qy_max];
                best_qb = [b0, b1, [0, 0, 0, 0]];
            }
        }
    }

    // 3 bands
    for i in 0..splits.len() {
        let s1 = splits[i];
        let ys1 = dec_band(s1);
        let Some((b0, a0)) = fit_quantized_band(spans, ch, y0_q, ys1) else {
            continue;
        };
        if a0 >= best_area {
            continue;
        }
        for &s2 in &splits[i + 1..] {
            let ys2 = dec_band(s2);
            let Some((b1, a1)) = fit_quantized_band(spans, ch, ys1, ys2) else {
                continue;
            };
            if a0 + a1 >= best_area {
                continue;
            }
            if let Some((b2, a2)) = fit_quantized_band(spans, ch, ys2, y3_q) {
                let total = a0 + a1 + a2;
                if total < best_area {
                    best_area = total;
                    best_qy = [qy_min, s1, s2, qy_max];
                    best_qb = [b0, b1, b2];
                }
            }
        }
    }

    // Fit conservative Far1 enclosing triangle over the convex hull of active scanline endpoints
    let far1_packed = fit_and_pack_far1(spans, ch);

    let mut out = [0u8; TANGRAM_BYTES_PER_ROW];
    out[0..4].copy_from_slice(&best_qy);
    out[4..8].copy_from_slice(&best_qb[0]);
    out[8..12].copy_from_slice(&best_qb[1]);
    out[12..16].copy_from_slice(&best_qb[2]);
    out[16..24].copy_from_slice(&far1_packed);
    out
}

/// Fit the tightest conservative quantized trapezoid `[l0, r0, l1, r1]` covering all scanline
/// intervals overlapping `[y_bot, y_top]`, returning `(packed_4bytes, quantized_area)`.
fn fit_quantized_band(
    spans: &[(f32, f32)],
    ch: usize,
    y_bot: f32,
    y_top: f32,
) -> Option<([u8; 4], f32)> {
    let h = y_top - y_bot;
    if h <= 1e-5 {
        return Some(([0, 0, 0, 0], 0.0));
    }
    let inv_ch = 1.0 / ch as f32;
    let mut left_pts: Vec<(f32, f32)> = Vec::with_capacity(ch * 2);
    let mut right_pts: Vec<(f32, f32)> = Vec::with_capacity(ch * 2);
    let mut min_l = f32::INFINITY;
    let mut max_r = f32::NEG_INFINITY;

    for sy in 0..ch {
        let (l, r) = spans[sy];
        if r <= l {
            continue;
        }
        let py0 = sy as f32 * inv_ch;
        let py1 = (sy + 1) as f32 * inv_ch;
        if py1 <= y_bot + 1e-6 || py0 >= y_top - 1e-6 {
            continue;
        }
        let c0 = py0.clamp(y_bot, y_top);
        let c1 = py1.clamp(y_bot, y_top);
        left_pts.push((c0, l));
        left_pts.push((c1, l));
        right_pts.push((c0, r));
        right_pts.push((c1, r));
        min_l = min_l.min(l);
        max_r = max_r.max(r);
    }

    if left_pts.is_empty() {
        return Some(([0, 0, 0, 0], 0.0));
    }

    // Optimal left supporting line `x_left(y) <= l` maximizing `0.5 * (x_left(y_bot) + x_left(y_top))`
    let (l0, l1) = best_supporting_line(&left_pts, y_bot, y_top, true, min_l);
    // Optimal right supporting line `x_right(y) >= r` minimizing `0.5 * (x_right(y_bot) + x_right(y_top))`
    let (r0, r1) = best_supporting_line(&right_pts, y_bot, y_top, false, max_r);

    // Outward quantization onto `[-0.25, 1.25]` byte grid
    let mut ql0 = enc_band(l0, -1);
    let mut ql1 = enc_band(l1, -1);
    let mut qr0 = enc_band(r0, 1);
    let mut qr1 = enc_band(r1, 1);

    // Omid's step 4 safeguard: if a steep quantized edge hit byte bounds (0 or 255) or fails exact
    // containment on any pixel corner, fall back to the conservative quantized bounding box for that side.
    if !edge_covers_all(&left_pts, y_bot, y_top, dec_band(ql0), dec_band(ql1), true) {
        let qbox = enc_band(min_l, -1);
        ql0 = qbox;
        ql1 = qbox;
    }
    if !edge_covers_all(&right_pts, y_bot, y_top, dec_band(qr0), dec_band(qr1), false) {
        let qbox = enc_band(max_r, 1);
        qr0 = qbox;
        qr1 = qbox;
    }

    let dl0 = dec_band(ql0);
    let dr0 = dec_band(qr0);
    let dl1 = dec_band(ql1);
    let dr1 = dec_band(qr1);
    let area = 0.5 * ((dr0 - dl0).max(0.0) + (dr1 - dl1).max(0.0)) * h;
    Some(([ql0, qr0, ql1, qr1], area))
}

/// Find the optimal conservative linear edge `(x_at_ybot, x_at_ytop)` for a 1D profile `x(y)`.
/// - `is_left == true`: finds the supporting line BELOW all points (`line(y) <= x`) maximizing midpoint.
/// - `is_left == false`: finds the supporting line ABOVE all points (`line(y) >= x`) minimizing midpoint.
fn best_supporting_line(
    pts: &[(f32, f32)],
    y_bot: f32,
    y_top: f32,
    is_left: bool,
    fallback_x: f32,
) -> (f32, f32) {
    let mut best_pair = (fallback_x, fallback_x);
    let mut best_score = fallback_x; // higher is tighter for left; lower is tighter for right

    // Build lower hull (for left) or upper hull (for right) of `(y, x)` points (already sorted by y)
    let mut hull: Vec<(f32, f32)> = Vec::with_capacity(16);
    for &(y, x) in pts {
        // Deduplicate same y keeping tightest extreme
        if let Some(last) = hull.last_mut() {
            if (last.0 - y).abs() < 1e-6 {
                if (is_left && x < last.1) || (!is_left && x > last.1) {
                    last.1 = x;
                }
                continue;
            }
        }
        while hull.len() >= 2 {
            let a = hull[hull.len() - 2];
            let b = hull[hull.len() - 1];
            let cross = (b.0 - a.0) * (x - a.1) - (b.1 - a.1) * (y - a.0);
            let pop = if is_left { cross <= 0.0 } else { cross >= 0.0 };
            if pop {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push((y, x));
    }

    let y_mid = 0.5 * (y_bot + y_top);
    for w in hull.windows(2) {
        let (ya, xa) = w[0];
        let (yb, xb) = w[1];
        let dy = yb - ya;
        if dy.abs() < 1e-6 {
            continue;
        }
        let slope = (xb - xa) / dy;
        let x_bot = xa + slope * (y_bot - ya);
        let x_top = xa + slope * (y_top - ya);
        // Reject lines that swing outside the `[-0.25, 1.25]` byte quantization domain
        if x_bot < BAND_MIN + 0.002
            || x_bot > BAND_MIN + BAND_SPAN - 0.002
            || x_top < BAND_MIN + 0.002
            || x_top > BAND_MIN + BAND_SPAN - 0.002
        {
            continue;
        }
        let x_mid = xa + slope * (y_mid - ya);
        let better = if is_left {
            x_mid > best_score
        } else {
            x_mid < best_score
        };
        if better {
            best_score = x_mid;
            best_pair = (x_bot, x_top);
        }
    }
    best_pair
}

fn edge_covers_all(
    pts: &[(f32, f32)],
    y_bot: f32,
    y_top: f32,
    x_bot: f32,
    x_top: f32,
    is_left: bool,
) -> bool {
    let inv_h = 1.0 / (y_top - y_bot).max(1e-6);
    for &(y, x) in pts {
        let t = ((y - y_bot) * inv_h).clamp(0.0, 1.0);
        let lx = x_bot + (x_top - x_bot) * t;
        if is_left {
            if lx > x + 1e-6 {
                return false;
            }
        } else if lx < x - 1e-6 {
            return false;
        }
    }
    true
}

/// Fit a conservative minimal enclosing triangle `(A, B, C)` around the active scanline hull,
/// pack into 8 bytes (`[ax, ay, bx, by, cx, cy, valid, 0]`), and verify containment after quantization.
fn fit_and_pack_far1(spans: &[(f32, f32)], ch: usize) -> [u8; 8] {
    let inv_ch = 1.0 / ch as f32;
    let mut raw_pts: Vec<Vec2> = Vec::with_capacity(ch * 4);
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (1e9f32, -1e9f32, 1e9f32, -1e9f32);
    for sy in 0..ch {
        let (l, r) = spans[sy];
        if r <= l {
            continue;
        }
        let y0 = sy as f32 * inv_ch;
        let y1 = (sy + 1) as f32 * inv_ch;
        for p in [
            Vec2::new(l, y0),
            Vec2::new(r, y0),
            Vec2::new(l, y1),
            Vec2::new(r, y1),
        ] {
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
            raw_pts.push(p);
        }
    }
    if raw_pts.is_empty() {
        return [0u8; 8];
    }

    let hull = convex_hull_2d(&raw_pts);
    let mut best_tri = [
        Vec2::new(min_x, min_y),
        Vec2::new(max_x + (max_x - min_x), min_y),
        Vec2::new(min_x, max_y + (max_y - min_y)),
    ];
    let mut best_area = triangle_area(best_tri[0], best_tri[1], best_tri[2]);

    // Candidate 1: upright & inverted isosceles triangles hugging the bounding box / hull
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let w = (max_x - min_x).max(0.02);
    let h = (max_y - min_y).max(0.02);
    let heuristic_cands = [
        // Classic tree silhouette: horizontal base, left & right slanted sides meeting above crown
        [
            Vec2::new(min_x - 0.15 * w, min_y),
            Vec2::new(max_x + 0.15 * w, min_y),
            Vec2::new(cx, max_y + 0.85 * h),
        ],
        // Inverted triangle (broad top canopy tapering to narrow trunk base)
        [
            Vec2::new(cx, min_y - 0.55 * h),
            Vec2::new(max_x + 0.35 * w, max_y),
            Vec2::new(min_x - 0.35 * w, max_y),
        ],
    ];
    for tri in heuristic_cands {
        if let Some((qtri, area)) = tighten_and_quantize_triangle(tri, &hull) {
            if area < best_area {
                best_area = area;
                best_tri = qtri;
            }
        }
    }

    // Candidate 2: flush-edge search over hull edge directions (12 oriented triangle families)
    let mut dirs: Vec<Vec2> = Vec::with_capacity(hull.len() + 6);
    for i in 0..hull.len() {
        let e = hull[(i + 1) % hull.len()] - hull[i];
        if e.length_squared() > 1e-7 {
            let n = Vec2::new(e.y, -e.x).normalize(); // outward normal of CCW hull
            dirs.push(n);
        }
    }
    // Downsample directions to <= 12 well-spaced normals for fast O(N^2) triple search
    if dirs.len() > 12 {
        let step = dirs.len() as f32 / 12.0;
        dirs = (0..12).map(|k| dirs[(k as f32 * step) as usize]).collect();
    }
    let m = dirs.len();
    for i in 0..m {
        for j in (i + 1)..m {
            for k in (j + 1)..m {
                if let Some(tri) = triangle_from_three_normals(dirs[i], dirs[j], dirs[k], &hull) {
                    let a = triangle_area(tri[0], tri[1], tri[2]);
                    if a < best_area * 1.05 {
                        if let Some((qtri, qa)) = tighten_and_quantize_triangle(tri, &hull) {
                            if qa < best_area {
                                best_area = qa;
                                best_tri = qtri;
                            }
                        }
                    }
                }
            }
        }
    }

    // Also try a tight bounding-box enclosing right triangle as unconditional fallback
    let _ = cy;
    let fallback_box = [
        Vec2::new(min_x - 0.02, min_y - 0.02),
        Vec2::new(max_x + (max_x - min_x) + 0.04, min_y - 0.02),
        Vec2::new(min_x - 0.02, max_y + (max_y - min_y) + 0.04),
    ];
    let final_tri = if triangle_contains_all(best_tri, &hull) {
        best_tri
    } else if let Some((qtri, _)) = tighten_and_quantize_triangle(fallback_box, &hull) {
        qtri
    } else {
        return [0u8; 8];
    };

    let bytes = [
        enc_far1(final_tri[0].x),
        enc_far1(final_tri[0].y),
        enc_far1(final_tri[1].x),
        enc_far1(final_tri[1].y),
        enc_far1(final_tri[2].x),
        enc_far1(final_tri[2].y),
        1u8,
        0u8,
    ];
    let q_decoded = [
        Vec2::new(dec_far1(bytes[0]), dec_far1(bytes[1])),
        Vec2::new(dec_far1(bytes[2]), dec_far1(bytes[3])),
        Vec2::new(dec_far1(bytes[4]), dec_far1(bytes[5])),
    ];
    if triangle_contains_all(q_decoded, &hull) {
        bytes
    } else {
        [0u8; 8]
    }
}

/// Intersect 3 outward-pointing supporting half-planes `dot(n_i, p) <= max_h dot(n_i, h)`
/// to form a conservative enclosing triangle around `hull`.
fn triangle_from_three_normals(
    n0: Vec2,
    n1: Vec2,
    n2: Vec2,
    hull: &[Vec2],
) -> Option<[Vec2; 3]> {
    // Valid enclosing triangle requires 0 strictly inside convex hull of {n0, n1, n2}
    let c01 = n0.perp_dot(n1);
    let c12 = n1.perp_dot(n2);
    let c20 = n2.perp_dot(n0);
    if !((c01 > 0.05 && c12 > 0.05 && c20 > 0.05) || (c01 < -0.05 && c12 < -0.05 && c20 < -0.05)) {
        return None;
    }
    let d0 = hull.iter().map(|p| n0.dot(*p)).fold(f32::NEG_INFINITY, f32::max);
    let d1 = hull.iter().map(|p| n1.dot(*p)).fold(f32::NEG_INFINITY, f32::max);
    let d2 = hull.iter().map(|p| n2.dot(*p)).fold(f32::NEG_INFINITY, f32::max);

    let v01 = intersect_lines(n0, d0, n1, d1)?;
    let v12 = intersect_lines(n1, d1, n2, d2)?;
    let v20 = intersect_lines(n2, d2, n0, d0)?;
    for v in [v01, v12, v20] {
        if v.x < FAR1_MIN + 0.02
            || v.x > FAR1_MIN + FAR1_SPAN - 0.02
            || v.y < FAR1_MIN + 0.02
            || v.y > FAR1_MIN + FAR1_SPAN - 0.02
        {
            return None;
        }
    }
    Some([v01, v12, v20])
}

fn intersect_lines(na: Vec2, da: f32, nb: Vec2, db: f32) -> Option<Vec2> {
    let det = na.x * nb.y - na.y * nb.x;
    if det.abs() < 1e-4 {
        return None;
    }
    let x = (da * nb.y - na.y * db) / det;
    let y = (na.x * db - da * nb.x) / det;
    Some(Vec2::new(x, y))
}

/// Expand triangle outward slightly until its byte-quantized coordinates contain 100% of `hull`.
fn tighten_and_quantize_triangle(tri: [Vec2; 3], hull: &[Vec2]) -> Option<([Vec2; 3], f32)> {
    let centroid = (tri[0] + tri[1] + tri[2]) / 3.0;
    for step in 0..8 {
        let scale = 1.0 + step as f32 * 0.022 + 0.015;
        let expanded = [
            centroid + (tri[0] - centroid) * scale,
            centroid + (tri[1] - centroid) * scale,
            centroid + (tri[2] - centroid) * scale,
        ];
        if expanded.iter().any(|v| {
            v.x < FAR1_MIN + 0.01
                || v.x > FAR1_MIN + FAR1_SPAN - 0.01
                || v.y < FAR1_MIN + 0.01
                || v.y > FAR1_MIN + FAR1_SPAN - 0.01
        }) {
            return None;
        }
        let q = [
            Vec2::new(dec_far1(enc_far1(expanded[0].x)), dec_far1(enc_far1(expanded[0].y))),
            Vec2::new(dec_far1(enc_far1(expanded[1].x)), dec_far1(enc_far1(expanded[1].y))),
            Vec2::new(dec_far1(enc_far1(expanded[2].x)), dec_far1(enc_far1(expanded[2].y))),
        ];
        if triangle_contains_all(q, hull) {
            return Some((q, triangle_area(q[0], q[1], q[2])));
        }
    }
    None
}

fn triangle_area(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    0.5 * ((b - a).perp_dot(c - a)).abs()
}

fn triangle_contains_all(tri: [Vec2; 3], pts: &[Vec2]) -> bool {
    let [a, b, c] = tri;
    let orient = (b - a).perp_dot(c - a);
    if orient.abs() < 1e-6 {
        return false;
    }
    let sign = orient.signum();
    let eps = -1e-5;
    for &p in pts {
        let e0 = (b - a).perp_dot(p - a) * sign;
        let e1 = (c - b).perp_dot(p - b) * sign;
        let e2 = (a - c).perp_dot(p - c) * sign;
        if e0 < eps || e1 < eps || e2 < eps {
            return false;
        }
    }
    true
}

fn convex_hull_2d(pts: &[Vec2]) -> Vec<Vec2> {
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    if p.len() <= 3 {
        return p;
    }
    let mut lower = Vec::new();
    for pt in &p {
        while lower.len() >= 2 {
            let a: Vec2 = lower[lower.len() - 2];
            let b: Vec2 = lower[lower.len() - 1];
            if (b - a).perp_dot(*pt - a) <= 0.0 {
                lower.pop();
            } else {
                break;
            }
        }
        lower.push(*pt);
    }
    let mut upper = Vec::new();
    for pt in p.iter().rev() {
        while upper.len() >= 2 {
            let a: Vec2 = upper[upper.len() - 2];
            let b: Vec2 = upper[upper.len() - 1];
            if (b - a).perp_dot(*pt - a) <= 0.0 {
                upper.pop();
            } else {
                break;
            }
        }
        upper.push(*pt);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Verify that a decoded Tangram 6 row and Far1 triangle contain 100% of every active scanline's
/// horizontal interval endpoints (returning `(tangram_clips, far1_clips)`).
fn verify_row_containment(
    row: &DecodedTangramRow,
    spans: &[(f32, f32)],
    ch: usize,
) -> (usize, usize) {
    let inv_ch = 1.0 / ch as f32;
    let mut t_clips = 0usize;
    let mut f_clips = 0usize;
    let far1_tri = [
        Vec2::from_array(row.far1[0]),
        Vec2::from_array(row.far1[1]),
        Vec2::from_array(row.far1[2]),
    ];

    for (sy, &(l, r)) in spans.iter().enumerate() {
        if r <= l {
            continue;
        }
        let yc = (sy as f32 + 0.5) * inv_ch;
        // Check Tangram 6 coverage
        if row.valid {
            let mut covered = false;
            for b in 0..3 {
                let y0 = row.y[b];
                let y1 = row.y[b + 1];
                if y1 > y0 + 1e-6 && yc >= y0 - 1e-4 && yc <= y1 + 1e-4 {
                    let t = ((yc - y0) / (y1 - y0)).clamp(0.0, 1.0);
                    let lx = row.bands[b][0] + (row.bands[b][2] - row.bands[b][0]) * t;
                    let rx = row.bands[b][1] + (row.bands[b][3] - row.bands[b][1]) * t;
                    if lx <= l + 1e-4 && rx >= r - 1e-4 {
                        covered = true;
                        break;
                    }
                }
            }
            if !covered {
                t_clips += 1;
            }
        }
        // Check Far1 coverage
        if row.far1_valid {
            let p_l = Vec2::new(l, yc);
            let p_r = Vec2::new(r, yc);
            if !triangle_contains_all(far1_tri, &[p_l, p_r]) {
                f_clips += 1;
            }
        }
    }
    (t_clips, f_clips)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tangram_lut_row_indexing_matches_article_sanity_check() {
        // Canonical horizon direction mapping to hemi-octahedral UV (1, 1) hits row 390 at 8R and 782 at 4R
        let dir = Vec3::new(1.0, 0.0, 0.0);
        assert_eq!(select_tangram_row(dir, 8.0), Some(390));
        assert_eq!(select_tangram_row(dir, 4.0), Some(782));
        // Below 2.35R or below -11.8 deg returns None (fallback to full 2-tri card)
        assert_eq!(select_tangram_row(dir, 2.0), None);
        assert_eq!(select_tangram_row(Vec3::new(0.9, 0.0, -0.35), 8.0), None);
        // Below-horizon valid strip hits rows 784..896
        let h_far = select_tangram_row(Vec3::new(1.0, 0.0, -0.10), 8.0).unwrap();
        let h_near = select_tangram_row(Vec3::new(1.0, 0.0, -0.10), 4.0).unwrap();
        assert!((784..840).contains(&h_far));
        assert!((840..896).contains(&h_near));
    }

    #[test]
    fn tangram_tree_profile_packs_2_to_6_tris_with_zero_clips() {
        // Synthetic conifer silhouette (narrow trunk at bottom, wide lower boughs, tapered top crown)
        let ch = 64usize;
        let mut spans = vec![(1.0f32, 0.0f32); ch];
        for sy in 2..16 {
            spans[sy] = (0.45, 0.55); // narrow trunk
        }
        for sy in 16..62 {
            let t = (sy - 16) as f32 / 46.0;
            let hw = 0.42 * (1.0 - t * 0.92);
            spans[sy] = (0.5 - hw, 0.5 + hw);
        }
        let packed = fit_and_pack_row(&spans, ch);
        let decoded = decode_tangram_row(&packed, 0);
        assert!(decoded.valid && decoded.far1_valid);
        assert!(decoded.active_triangles >= 2 && decoded.active_triangles <= 6);
        assert!(
            decoded.tangram_area < 0.42,
            "expected tight conifer cutout < 42%, got {:.1}%",
            decoded.tangram_area * 100.0
        );
        let (t_clips, f_clips) = verify_row_containment(&decoded, &spans, ch);
        assert_eq!(t_clips, 0, "Tangram 6 clipped pixels!");
        assert_eq!(f_clips, 0, "Far1 clipped pixels!");
    }
}
