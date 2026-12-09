//! PALIMPSEST Cloth Simulation Filtering (Zhang et al. 2016) in pure Rust:
//! Inverts 3D LiDAR point clouds `(x, y, z)`, simulates a damped rigid cloth mesh settling onto
//! bare ground, classifies ground vs. non-ground canopy returns, and reconstructs both:
//! - Bare-earth DTM (`HeightField`)
//! - Canopy Height Model (`chm_m`: real tree height above bare earth per cell!)

use crate::HeightField;
use rootcause_core::DeterministicRng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CsfParams {
    /// Horizontal cloth particle spacing in meters (default `2.0`).
    pub cloth_resolution_m: f32,
    /// Cloth rigidity (`1` steep terrain, `2` relief, `3` flat — controls internal spring passes).
    pub rigidity: usize,
    /// Ground classification distance threshold in meters (default `0.45`).
    pub class_threshold_m: f32,
    /// Maximum cloth settling iterations (default `120`).
    pub max_iterations: usize,
}

impl Default for CsfParams {
    fn default() -> Self {
        Self {
            cloth_resolution_m: 2.0,
            rigidity: 2,
            class_threshold_m: 0.45,
            max_iterations: 120,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CsfReport {
    pub total_points: usize,
    pub ground_points: usize,
    pub canopy_points: usize,
    pub cloth_iterations: usize,
    pub max_chm_m: f32,
    pub mean_chm_m: f32,
}

#[derive(Debug, Clone)]
pub struct CsfResult {
    pub dtm: HeightField,
    /// Canopy Height Model (`chm_m[idx] >= 0.0`) aligned to `dtm.width × dtm.height`.
    pub chm_m: Vec<f32>,
    pub report: CsfReport,
}

/// Run Zhang et al. (2016) Cloth Simulation Filter on a 3D LiDAR point cloud `&[[x, y, z]]`
/// to extract a clean bare-earth DTM (`HeightField`) and Canopy Height Model (`chm_m`).
pub fn cloth_simulation_filter(
    points: &[[f32; 3]],
    params: &CsfParams,
    seed: u64,
) -> Result<CsfResult, String> {
    if points.len() < 16 {
        return Err("CSF requires at least 16 3D LiDAR points".to_string());
    }

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for p in points {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
        min_z = min_z.min(p[2]);
        max_z = max_z.max(p[2]);
    }

    let cs = params.cloth_resolution_m.clamp(0.5, 16.0);
    let w = (((max_x - min_x) / cs).ceil() as usize + 1).clamp(4, 160);
    let h = (((max_y - min_y) / cs).ceil() as usize + 1).clamp(4, 160);
    let n = w * h;

    // 1. Invert point cloud (`z_inv = -z`) and find the highest inverted surface (= lowest real return)
    //    at each cloth cell to serve as the collision floor for the falling cloth.
    let mut inv_floor = vec![f32::NEG_INFINITY; n];
    let mut max_real_z = vec![f32::NEG_INFINITY; n];
    for p in points {
        let gx = (((p[0] - min_x) / cs).round() as usize).min(w - 1);
        let gy = (((p[1] - min_y) / cs).round() as usize).min(h - 1);
        let idx = gy * w + gx;
        let z_inv = -p[2];
        if z_inv > inv_floor[idx] {
            inv_floor[idx] = z_inv;
        }
        if p[2] > max_real_z[idx] {
            max_real_z[idx] = p[2];
        }
    }

    // Fill empty cloth cells via iterative neighbor averaging so the floor is continuous
    let mut has_data: Vec<bool> = inv_floor.iter().map(|&v| v.is_finite()).collect();
    for _ in 0..(w.max(h) / 2).max(8) {
        let mut filled_any = false;
        let prev = inv_floor.clone();
        let prev_has = has_data.clone();
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if prev_has[idx] {
                    continue;
                }
                let mut sum = 0.0f32;
                let mut cnt = 0.0f32;
                for &(dx, dy) in &[(1isize, 0), (-1, 0), (0, 1), (0, -1)] {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                        let ni = ny as usize * w + nx as usize;
                        if prev_has[ni] {
                            sum += prev[ni];
                            cnt += 1.0;
                        }
                    }
                }
                if cnt > 0.0 {
                    inv_floor[idx] = sum / cnt;
                    has_data[idx] = true;
                    filled_any = true;
                }
            }
        }
        if !filled_any {
            break;
        }
    }
    let fallback_inv = -min_z;
    for v in &mut inv_floor {
        if !v.is_finite() {
            *v = fallback_inv;
        }
    }

    // 2. Initialize rigid cloth slightly above the highest inverted ground elevation (`-min_z + 2.0`)
    let init_cloth_z = -min_z + 2.0;
    let mut cur_z = vec![init_cloth_z; n];
    let mut prev_z = vec![init_cloth_z; n];
    let mut movable = vec![true; n];
    let mut next_z = vec![0.0f32; n];

    let gravity = 0.35f32;
    let damping = 0.15f32;
    let rigid_iters = params.rigidity.clamp(1, 3);
    let max_iters = params.max_iterations.clamp(20, 300);
    let mut iters_run = 0usize;

    for iter in 0..max_iters {
        iters_run = iter + 1;
        let mut max_delta = 0.0f32;

        // Gravity Verlet step for unpinned cloth particles
        for i in 0..n {
            if !movable[i] {
                continue;
            }
            let vel = (cur_z[i] - prev_z[i]) * (1.0 - damping);
            prev_z[i] = cur_z[i];
            cur_z[i] = cur_z[i] + vel - gravity;
            if cur_z[i] <= inv_floor[i] {
                cur_z[i] = inv_floor[i];
                prev_z[i] = inv_floor[i];
                movable[i] = false;
            }
            max_delta = max_delta.max((cur_z[i] - prev_z[i]).abs());
        }

        // Internal cloth spring constraint passes (rigidity = 1..3)
        for _ in 0..rigid_iters {
            next_z.copy_from_slice(&cur_z);
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    if !movable[idx] {
                        continue;
                    }
                    let mut sum = 0.0f32;
                    let mut cnt = 0.0f32;
                    for &(dx, dy) in &[(1isize, 0), (-1, 0), (0, 1), (0, -1)] {
                        let nx = x as isize + dx;
                        let ny = y as isize + dy;
                        if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                            sum += cur_z[ny as usize * w + nx as usize];
                            cnt += 1.0;
                        }
                    }
                    if cnt > 0.0 {
                        let avg = sum / cnt;
                        let pull = cur_z[idx] + (avg - cur_z[idx]) * 0.50;
                        next_z[idx] = pull.max(inv_floor[idx]);
                    }
                }
            }
            cur_z.copy_from_slice(&next_z);
        }

        if iter > 12 && max_delta < 1e-3 {
            break;
        }
    }

    // 3. Invert settled cloth back (`dtm_z = -cloth_z`) and build bare-earth `HeightField`
    let mut dtm = HeightField::new(w, h, cs, seed);
    dtm.origin_xy = [min_x, min_y];
    for i in 0..n {
        dtm.elevations[i] = -cur_z[i];
    }

    // 4. Classify LiDAR points into ground vs. canopy and build Canopy Height Model (CHM)
    let mut ground_points = 0usize;
    let mut canopy_points = 0usize;
    let mut chm_m = vec![0.0f32; n];
    for p in points {
        let z_bare = dtm.sample_bilinear(p[0], p[1]);
        let hag = p[2] - z_bare;
        if hag.abs() <= params.class_threshold_m {
            ground_points += 1;
        } else if hag > params.class_threshold_m {
            canopy_points += 1;
            let gx = (((p[0] - min_x) / cs).round() as usize).min(w - 1);
            let gy = (((p[1] - min_y) / cs).round() as usize).min(h - 1);
            let idx = gy * w + gx;
            if hag > chm_m[idx] {
                chm_m[idx] = hag;
            }
        }
    }

    let max_chm = chm_m.iter().copied().fold(0.0f32, f32::max);
    let mean_chm = chm_m.iter().copied().sum::<f32>() / n.max(1) as f32;

    Ok(CsfResult {
        dtm,
        chm_m,
        report: CsfReport {
            total_points: points.len(),
            ground_points,
            canopy_points,
            cloth_iterations: iters_run,
            max_chm_m: max_chm,
            mean_chm_m: mean_chm,
        },
    })
}

/// Synthesize a realistic benchmark LiDAR forest scan (bare-earth hill + ground returns +
/// multi-return tree canopy domes) for deterministic CSF demos and analytical oracle verification.
pub fn synthesize_demo_lidar_cloud(seed: u64) -> (Vec<[f32; 3]>, HeightField) {
    let mut rng = DeterministicRng::new(seed ^ 0x11DA_4C5F);
    let mut truth = HeightField::new(32, 32, 2.0, seed);
    for y in 0..truth.height {
        for x in 0..truth.width {
            let [wx, wy] = truth.world_xy(x, y);
            let hill = 18.0 * (-((wx * wx + wy * wy) / 900.0)).exp()
                + 3.5 * (wx * 0.08).sin() * (wy * 0.07).cos();
            truth.set(x, y, hill);
        }
    }

    let mut pts = Vec::with_capacity(4200);
    // Ground returns across the full tile
    for y in 0..truth.height {
        for x in 0..truth.width {
            let [wx, wy] = truth.world_xy(x, y);
            for _ in 0..2 {
                let jx = wx + rng.range_f32(-0.7, 0.7);
                let jy = wy + rng.range_f32(-0.7, 0.7);
                let jz = truth.sample_bilinear(jx, jy) + rng.range_f32(-0.04, 0.04);
                pts.push([jx, jy, jz]);
            }
        }
    }
    // 18 forested tree canopy domes (8..18m tall) generating non-ground LiDAR canopy returns
    for _ in 0..18 {
        let tx = rng.range_f32(-24.0, 24.0);
        let ty = rng.range_f32(-24.0, 24.0);
        let tz = truth.sample_bilinear(tx, ty);
        let h_tree = rng.range_f32(8.0, 17.5);
        let r_crown = rng.range_f32(2.6, 5.2);
        for _ in 0..75 {
            let ang = rng.range_f32(0.0, std::f32::consts::TAU);
            let rr = rng.range_f32(0.0, 1.0).sqrt() * r_crown;
            let px = tx + ang.cos() * rr;
            let py = ty + ang.sin() * rr;
            let dome = (1.0 - (rr / r_crown).powi(2)).max(0.0).sqrt();
            let pz = tz + h_tree * (0.45 + 0.55 * dome) + rng.range_f32(-0.4, 0.4);
            pts.push([px, py, pz]);
        }
    }
    (pts, truth)
}
