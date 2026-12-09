//! Procedural zero-asset foliage textures (beech spray card + Scots pine needle pad),
//! alpha color-bleed dilation, channel-mean reflectance calibration, and folded 4-tri spray cards.

pub(crate) mod original;

use crate::{Season, SpeciesPreset};
use glam::Vec3;
use rootcause_core::{MeshPrimitive, TextureImage, Vertex};

/// Target sRGB channel means for European beech foliage by season (`akella/24-nest` summer calibration).
pub fn beech_target_mean_rgb(season: Season) -> [u8; 3] {
    match season {
        Season::Spring => [114, 146, 62],
        Season::Summer => [86, 104, 58],
        Season::Autumn => [178, 108, 42],
        Season::Winter => [112, 82, 52],
    }
}

/// An alternate beech spray with shallow undulations and a calibrated seasonal mean.
pub fn generate_beech_spray_texture(season: Season, target_mean_rgb: [u8; 3], seed: u64) -> TextureImage {
    original::shoot_texture(SpeciesPreset::EuropeanBeech, season, target_mean_rgb, seed)
}

/// A Scots pine shoot with pairs of needles attached along one common twig.
pub fn generate_pine_needle_texture(seed: u64) -> TextureImage {
    original::shoot_texture(SpeciesPreset::ScotsPine, Season::Summer, [68, 96, 56], seed)
}

/// Rescale opaque pixel RGB channels so their arithmetic mean locks tightly onto `target_mean_rgb`.
pub fn calibrate_mean_rgb(rgba: &mut [u8], target_mean_rgb: [u8; 3]) {
    for _ in 0..3 {
        let mut sum = [0.0f64; 3];
        let mut count = 0u64;
        for px in rgba.chunks_exact(4) {
            if px[3] >= 128 {
                sum[0] += px[0] as f64;
                sum[1] += px[1] as f64;
                sum[2] += px[2] as f64;
                count += 1;
            }
        }
        if count == 0 {
            return;
        }
        let scale = [
            if sum[0] > 1.0 {
                (target_mean_rgb[0] as f64 * count as f64) / sum[0]
            } else {
                1.0
            },
            if sum[1] > 1.0 {
                (target_mean_rgb[1] as f64 * count as f64) / sum[1]
            } else {
                1.0
            },
            if sum[2] > 1.0 {
                (target_mean_rgb[2] as f64 * count as f64) / sum[2]
            } else {
                1.0
            },
        ];
        for px in rgba.chunks_exact_mut(4) {
            if px[3] > 0 {
                for c in 0..3 {
                    px[c] = ((px[c] as f64 * scale[c]).round()).clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

/// Measure arithmetic mean RGB over opaque pixels (`alpha >= 128`).
pub fn measure_opaque_mean_rgb(rgba: &[u8]) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    let mut count = 0u64;
    for px in rgba.chunks_exact(4) {
        if px[3] >= 128 {
            sum[0] += px[0] as f64;
            sum[1] += px[1] as f64;
            sum[2] += px[2] as f64;
            count += 1;
        }
    }
    if count == 0 {
        return [0.0; 3];
    }
    [
        (sum[0] / count as f64) as f32,
        (sum[1] / count as f64) as f32,
        (sum[2] / count as f64) as f32,
    ]
}

/// Bleed opaque RGB into transparent pixels so bilinear filtering and mips never produce dark fringes.
pub fn bleed_transparent_rgb(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    fallback_rgb: [u8; 3],
    passes: usize,
) {
    let w = width as usize;
    let h = height as usize;
    let mut valid = vec![false; w * h];
    for i in 0..(w * h) {
        if rgba[i * 4 + 3] >= 64 {
            valid[i] = true;
        }
    }

    for _ in 0..passes {
        let prev_rgba = rgba.to_vec();
        let prev_valid = valid.clone();
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if prev_valid[idx] {
                    continue;
                }
                let mut r_sum = 0u32;
                let mut g_sum = 0u32;
                let mut b_sum = 0u32;
                let mut hits = 0u32;
                for dy in -1i32..=1 {
                    let ny = y as i32 + dy;
                    if ny < 0 || ny >= h as i32 {
                        continue;
                    }
                    for dx in -1i32..=1 {
                        let nx = x as i32 + dx;
                        if nx < 0 || nx >= w as i32 {
                            continue;
                        }
                        let nidx = ny as usize * w + nx as usize;
                        if prev_valid[nidx] {
                            r_sum += prev_rgba[nidx * 4] as u32;
                            g_sum += prev_rgba[nidx * 4 + 1] as u32;
                            b_sum += prev_rgba[nidx * 4 + 2] as u32;
                            hits += 1;
                        }
                    }
                }
                if hits > 0 {
                    rgba[idx * 4] = (r_sum / hits) as u8;
                    rgba[idx * 4 + 1] = (g_sum / hits) as u8;
                    rgba[idx * 4 + 2] = (b_sum / hits) as u8;
                    valid[idx] = true;
                }
            }
        }
    }

    // Fill any remaining distant transparent texels with the calibrated mean leaf RGB.
    for i in 0..(w * h) {
        if !valid[i] {
            rgba[i * 4] = fallback_rgb[0];
            rgba[i * 4 + 1] = fallback_rgb[1];
            rgba[i * 4 + 2] = fallback_rgb[2];
        }
    }
}

/// Append a 5-vertex, 4-triangle dihedral folded spray card (`S, R, T, L` corners around raised hub `H`).
/// Anchored at `origin` extending along `forward` with half-width `0.5 * width` and length `length`.
#[allow(clippy::too_many_arguments)]
pub fn append_folded_spray_card(
    prim: &mut MeshPrimitive,
    origin: Vec3,
    forward: Vec3,
    up_hint: Vec3,
    width: f32,
    length: f32,
    fold_depth: f32,
    tint: [f32; 4],
    joint_id: u16,
) {
    let fwd = forward.normalize_or_zero();
    if fwd.length_squared() < 0.5 {
        return;
    }
    let mut right = fwd.cross(up_hint).normalize_or_zero();
    if right.length_squared() < 0.5 {
        let alt = if fwd.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        right = fwd.cross(alt).normalize_or_zero();
    }
    let up = right.cross(fwd).normalize_or_zero();

    let hw = width * 0.5;
    let p_bl = origin - right * hw - up * (fold_depth * 0.35);
    let p_br = origin + right * hw - up * (fold_depth * 0.35);
    let p_tr = origin + fwd * length + right * hw - up * (fold_depth * 0.55);
    let p_tl = origin + fwd * length - right * hw - up * (fold_depth * 0.55);
    let p_hub = origin + fwd * (length * 0.50) + up * fold_depth;

    let n_left = (up + right * -0.28).normalize_or_zero();
    let n_right = (up + right * 0.28).normalize_or_zero();
    let n_hub = up;

    let base = prim.vertices.len() as u32;
    let joints = [joint_id, 0, 0, 0];
    let weights = [1.0, 0.0, 0.0, 0.0];

    // 0: hub, 1: BL (u=0,v=1), 2: BR (u=1,v=1), 3: TR (u=1,v=0), 4: TL (u=0,v=0)
    prim.vertices
        .push(Vertex::new(p_hub, n_hub, [0.5, 0.5], tint, joints, weights));
    prim.vertices
        .push(Vertex::new(p_bl, n_left, [0.0, 1.0], tint, joints, weights));
    prim.vertices
        .push(Vertex::new(p_br, n_right, [1.0, 1.0], tint, joints, weights));
    prim.vertices
        .push(Vertex::new(p_tr, n_right, [1.0, 0.0], tint, joints, weights));
    prim.vertices
        .push(Vertex::new(p_tl, n_left, [0.0, 0.0], tint, joints, weights));

    // 4 triangles around hub H with consistent +up winding
    prim.indices.extend_from_slice(&[
        base, base + 1, base + 2, // H - BL - BR
        base, base + 2, base + 3, // H - BR - TR
        base, base + 3, base + 4, // H - TR - TL
        base, base + 4, base + 1, // H - TL - BL
    ]);
}
