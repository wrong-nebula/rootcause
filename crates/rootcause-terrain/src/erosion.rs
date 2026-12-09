//! Tectonic uplift domain, Barnes (2014) Priority-Flood depression filling,
//! Braun–Willett / Tzathas (2024) implicit Stream-Power fluvial erosion, and
//! Roering et al. (1999) nonlinear slope-dependent soil-creep weathering PDE.

use crate::HeightField;
use glam::Vec3;
use rootcause_core::fbm3;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Parameters for tectonic uplift ridge / alpine massif generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpliftParams {
    pub width: usize,
    pub height: usize,
    pub cell_size_m: f32,
    pub peak_height_m: f32,
    pub ridge_azimuth_deg: f32,
    pub seed: u64,
}

impl Default for UpliftParams {
    fn default() -> Self {
        Self {
            width: 96,
            height: 96,
            cell_size_m: 8.0,
            peak_height_m: 260.0,
            ridge_azimuth_deg: 28.0,
            seed: 42,
        }
    }
}

/// Generate an initial tectonic uplift massif with anisotropic main ridge, secondary spurs,
/// and base-level drainage boundary (suitable for stream-power incision).
pub fn generate_uplift_ridge(params: &UpliftParams) -> (HeightField, Vec<f32>) {
    let mut hf = HeightField::new(params.width, params.height, params.cell_size_m, params.seed);
    let [sx, sy] = hf.world_size_m();
    let half_x = (sx * 0.5).max(1.0);
    let half_y = (sy * 0.5).max(1.0);
    let az = params.ridge_azimuth_deg.to_radians();
    let ca = az.cos();
    let sa = az.sin();

    let mut uplift_rate = vec![0.0f32; hf.width * hf.height];
    for y in 0..hf.height {
        for x in 0..hf.width {
            let [wx, wy] = hf.world_xy(x, y);
            let nx = wx / half_x;
            let ny = wy / half_y;

            // Rotated ridge coordinates
            let u = nx * ca + ny * sa;
            let v = -nx * sa + ny * ca;

            // Smooth domain-boundary drainage falloff (zero at edges -> clean base level)
            let edge_x = (1.0 - nx * nx).clamp(0.0, 1.0);
            let edge_y = (1.0 - ny * ny).clamp(0.0, 1.0);
            let border = (edge_x * edge_y).powf(0.55);

            // Primary curved tectonic spine + secondary transverse spurs
            let spine_bend = 0.22 * (u * 2.4).sin();
            let dist_spine = (v - spine_bend).abs();
            let main_ridge = (-dist_spine * 2.1).exp();
            let spur = 0.42 * (-(u + 0.35 * v).abs() * 2.6).exp();

            // Multi-octave ridged tectonic texture
            let p1 = Vec3::new(nx * 2.6 + 1.13, ny * 2.6 - 0.71, 0.42);
            let f1 = 1.0 - (2.0 * fbm3(p1, 4, params.seed ^ 0x7EC7) - 1.0).abs();
            let p2 = Vec3::new(nx * 5.8 - 2.4, ny * 5.8 + 1.9, 1.77);
            let f2 = fbm3(p2, 3, params.seed ^ 0x5904);

            let macro_shape = (0.62 * main_ridge + 0.25 * spur + 0.13) * (0.55 + 0.45 * f1);
            let z = params.peak_height_m * border * (0.82 * macro_shape + 0.18 * f2);

            let idx = hf.idx(x, y);
            hf.elevations[idx] = z.max(0.0);
            // Relative tectonic uplift field (m / Myr)
            uplift_rate[idx] = (border * (0.45 + 0.85 * macro_shape)).max(0.0);
        }
    }
    (hf, uplift_rate)
}

#[derive(Clone, Copy)]
struct HeapCell {
    z: f32,
    idx: usize,
}

impl PartialEq for HeapCell {
    fn eq(&self, other: &Self) -> bool {
        self.z.to_bits() == other.z.to_bits() && self.idx == other.idx
    }
}
impl Eq for HeapCell {}

impl Ord for HeapCell {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by elevation, tie-broken deterministically by cell index
        other
            .z
            .total_cmp(&self.z)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

impl PartialOrd for HeapCell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Output of Barnes (2014) Priority-Flood depression filling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PriorityFloodReport {
    pub sinks_filled: usize,
    pub max_lake_depth_m: f32,
    pub lake_depths_m: Vec<f32>,
}

const D8_OFFSETS: [(isize, isize); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

/// Barnes et al. (2014) $O(N \log N)$ Priority-Flood depression filling with tiny drainage epsilon.
/// Guarantees every interior cell has a strictly downhill path to the domain boundary.
pub fn priority_flood(hf: &mut HeightField, eps_slope: f32) -> PriorityFloodReport {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let mut closed = vec![false; n];
    let mut heap = BinaryHeap::with_capacity(n);
    let orig = hf.elevations.clone();

    // Seed all boundary cells
    for x in 0..w {
        for y in [0, h - 1] {
            let idx = y * w + x;
            if !closed[idx] {
                closed[idx] = true;
                heap.push(HeapCell {
                    z: hf.elevations[idx],
                    idx,
                });
            }
        }
    }
    for y in 1..(h - 1) {
        for x in [0, w - 1] {
            let idx = y * w + x;
            if !closed[idx] {
                closed[idx] = true;
                heap.push(HeapCell {
                    z: hf.elevations[idx],
                    idx,
                });
            }
        }
    }

    let eps = eps_slope.max(0.0);
    let mut sinks_filled = 0usize;
    let mut max_lake_depth = 0.0f32;

    while let Some(cur) = heap.pop() {
        let cx = (cur.idx % w) as isize;
        let cy = (cur.idx / w) as isize;
        for &(dx, dy) in &D8_OFFSETS {
            let nx = cx + dx;
            let ny = cy + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let nidx = ny as usize * w + nx as usize;
            if closed[nidx] {
                continue;
            }
            closed[nidx] = true;
            let dist = if dx != 0 && dy != 0 {
                std::f32::consts::SQRT_2
            } else {
                1.0
            };
            let min_z = cur.z + eps * dist;
            if hf.elevations[nidx] < min_z {
                let depth = min_z - hf.elevations[nidx];
                if depth > 1e-4 {
                    sinks_filled += 1;
                    max_lake_depth = max_lake_depth.max(depth);
                }
                hf.elevations[nidx] = min_z;
            }
            heap.push(HeapCell {
                z: hf.elevations[nidx],
                idx: nidx,
            });
        }
    }

    let lake_depths_m: Vec<f32> = hf
        .elevations
        .iter()
        .zip(orig.iter())
        .map(|(&filled, &o)| (filled - o).max(0.0))
        .collect();

    PriorityFloodReport {
        sinks_filled,
        max_lake_depth_m: max_lake_depth,
        lake_depths_m,
    }
}

/// Parameters for Braun–Willett / Tzathas (2024) implicit Stream-Power fluvial erosion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyticalErosionParams {
    /// Geological duration in millions of years (`0.05..2.0`, default `0.8`).
    pub time_myr: f32,
    /// Fluvial erodibility $K_e$ (`1e-4..2e-3`, default `4.5e-4`).
    pub erodibility: f32,
    /// Drainage area exponent $m$ (default `0.45`, classical $m/n \approx 0.45$).
    pub area_exp_m: f32,
    /// Slope exponent $n$ (default `1.0` — exact closed-form implicit step!).
    pub slope_exp_n: f32,
    /// Hillslope diffusivity $D$ in $\text{m}^2/\text{Myr}$ (default `0.025`).
    pub thermal_diffusivity: f32,
    /// Uplift scaling multiplier (default `120.0` m/Myr).
    pub uplift_scale_m_per_myr: f32,
    /// Number of implicit geological stages (default `18`).
    pub stages: usize,
}

impl Default for AnalyticalErosionParams {
    fn default() -> Self {
        Self {
            time_myr: 0.8,
            erodibility: 5.2e-4,
            area_exp_m: 0.45,
            slope_exp_n: 1.0,
            thermal_diffusivity: 0.03,
            uplift_scale_m_per_myr: 135.0,
            stages: 18,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErosionReport {
    pub stages_executed: usize,
    pub total_time_myr: f32,
    pub remaining_sinks: usize,
    pub max_channel_area_m2: f32,
    pub mean_incision_m: f32,
}

/// Count interior local minima (sinks) that have no strictly lower D8 neighbor.
pub fn count_interior_sinks(hf: &HeightField) -> usize {
    let w = hf.width;
    let h = hf.height;
    let mut sinks = 0usize;
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let z = hf.get(x, y);
            let mut has_lower = false;
            for &(dx, dy) in &D8_OFFSETS {
                let nz = hf.get((x as isize + dx) as usize, (y as isize + dy) as usize);
                if nz < z {
                    has_lower = true;
                    break;
                }
            }
            if !has_lower {
                sinks += 1;
            }
        }
    }
    sinks
}

/// Implicit Stream-Power fluvial incision + Priority-Flood drainage + gentle hillslope diffusion.
///
/// Uses Braun & Willett (2013) / Tzathas et al. (2024) exact implicit receiver-order sweep:
/// for $n = 1$, $h_i^{t+\Delta t} = \frac{h_i^t + \Delta t \cdot u_i + \beta_i h_{r(i)}^{t+\Delta t}}{1 + \beta_i}$
/// where $\beta_i = \Delta t \cdot K_e A_i^m / L_{i,r(i)}$ (and Newton iteration for $n \ne 1$).
pub fn erode_analytical(
    hf: &mut HeightField,
    uplift_rate: Option<&[f32]>,
    params: &AnalyticalErosionParams,
) -> ErosionReport {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let cs = hf.cell_size_m;
    let cell_area = cs * cs;
    let stages = params.stages.max(1);
    let dt = (params.time_myr.max(0.01)) / stages as f32;
    let start_mean = hf.stats().mean_z_m;

    let mut receiver = vec![usize::MAX; n];
    let mut rec_dist = vec![cs; n];
    let mut order = Vec::with_capacity(n);
    let mut area = vec![cell_area; n];
    let mut scratch = vec![0.0f32; n];
    let mut max_area = cell_area;

    for _stage in 0..stages {
        // 1. Guarantee sink-free drainage network via Priority-Flood
        priority_flood(hf, 1e-4 * cs);

        // 2. Build D8 steepest-descent receiver tree
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if x == 0 || y == 0 || x == w - 1 || y == h - 1 {
                    receiver[idx] = idx;
                    rec_dist[idx] = cs;
                    continue;
                }
                let z0 = hf.elevations[idx];
                let mut best_slope = 0.0f32;
                let mut best_rec = idx;
                let mut best_dist = cs;
                for &(dx, dy) in &D8_OFFSETS {
                    let nx = (x as isize + dx) as usize;
                    let ny = (y as isize + dy) as usize;
                    let nidx = ny * w + nx;
                    let d = if dx != 0 && dy != 0 {
                        cs * std::f32::consts::SQRT_2
                    } else {
                        cs
                    };
                    let s = (z0 - hf.elevations[nidx]) / d;
                    if s > best_slope {
                        best_slope = s;
                        best_rec = nidx;
                        best_dist = d;
                    }
                }
                receiver[idx] = best_rec;
                rec_dist[idx] = best_dist;
            }
        }

        // 3. Sort cells in ascending elevation order (downstream -> upstream)
        order.clear();
        order.extend(0..n);
        order.sort_by(|&a, &b| {
            hf.elevations[a]
                .total_cmp(&hf.elevations[b])
                .then_with(|| a.cmp(&b))
        });

        // 4. Accumulate upslope drainage area upstream -> downstream
        area.fill(cell_area);
        for &idx in order.iter().rev() {
            let rec = receiver[idx];
            if rec != idx {
                area[rec] += area[idx];
            }
        }
        max_area = area.iter().copied().fold(cell_area, f32::max);

        // 5. Implicit Braun-Willett stream-power update downstream -> upstream
        for &idx in &order {
            let rec = receiver[idx];
            if rec == idx {
                continue; // fixed base-level boundary
            }
            let u_val = uplift_rate
                .map(|u| u[idx] * params.uplift_scale_m_per_myr)
                .unwrap_or(0.0);
            let h_rec = hf.elevations[rec];
            let h_old = hf.elevations[idx];
            let coeff = dt * params.erodibility * area[idx].powf(params.area_exp_m);
            let dist = rec_dist[idx].max(1e-3);

            let h_new = if (params.slope_exp_n - 1.0).abs() < 1e-4 {
                let beta = coeff / dist;
                (h_old + dt * u_val + beta * h_rec) / (1.0 + beta)
            } else {
                // 4-step safeguarded Newton solve for F(h) = h - h_old - dt*u + coeff * ((h - h_rec)/dist)^n = 0
                let mut h_cur = (h_old + dt * u_val).max(h_rec + 1e-4);
                let n_exp = params.slope_exp_n.clamp(0.5, 2.0);
                for _ in 0..4 {
                    let dh = (h_cur - h_rec).max(1e-5);
                    let s = dh / dist;
                    let f = h_cur - h_old - dt * u_val + coeff * s.powf(n_exp);
                    let df = 1.0 + coeff * n_exp * s.powf(n_exp - 1.0) / dist;
                    h_cur = (h_cur - f / df.max(1e-5)).max(h_rec + 1e-5);
                }
                h_cur
            };
            hf.elevations[idx] = h_new.max(h_rec + 1e-4);
        }

        // 6. Gentle linear hillslope thermal diffusion to round ridge crests naturally
        let alpha = (params.thermal_diffusivity * dt * 1000.0 / (cs * cs)).clamp(0.0, 0.18);
        if alpha > 1e-6 {
            scratch.copy_from_slice(&hf.elevations);
            for y in 1..(h - 1) {
                for x in 1..(w - 1) {
                    let idx = y * w + x;
                    let lap = scratch[idx - 1]
                        + scratch[idx + 1]
                        + scratch[idx - w]
                        + scratch[idx + w]
                        - 4.0 * scratch[idx];
                    hf.elevations[idx] = (scratch[idx] + alpha * lap).max(0.0);
                }
            }
        }
    }

    // Final priority-flood guarantees strictly zero sinks on exit
    priority_flood(hf, 1e-4 * cs);
    let end_mean = hf.stats().mean_z_m;
    let remaining_sinks = count_interior_sinks(hf);

    ErosionReport {
        stages_executed: stages,
        total_time_myr: params.time_myr,
        remaining_sinks,
        max_channel_area_m2: max_area,
        mean_incision_m: (start_mean - end_mean).max(0.0),
    }
}

/// Parameters for Roering et al. (1999) nonlinear slope-dependent soil-creep PDE:
/// `q_s = -K * grad(z) / (1 - (|grad(z)| / S_c)^2)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoeringCreepParams {
    /// Diffusivity $K$ in $\text{m}^2/\text{yr}$ (default `0.015`).
    pub diffusivity_k: f32,
    /// Critical slope $S_c = \tan(\theta_c)$ (Roering 1999: `1.25`).
    pub critical_slope_sc: f32,
    /// Simulated weathering time in years (default `400.0`).
    pub duration_yr: f32,
    /// Max substeps cap (default `400`).
    pub max_steps: usize,
}

impl Default for RoeringCreepParams {
    fn default() -> Self {
        Self {
            diffusivity_k: 0.015,
            critical_slope_sc: 1.25,
            duration_yr: 400.0,
            max_steps: 400,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreepReport {
    pub substeps: usize,
    pub duration_yr: f32,
    pub max_nonlinear_gain: f32,
    pub mass_drift_m: f32,
}

/// Conservative finite-volume solver for Roering et al. (1999) nonlinear soil creep.
/// Uses zero-flux Neumann boundaries so total soil volume is conserved to machine precision!
pub fn roering_soil_creep(hf: &mut HeightField, params: &RoeringCreepParams) -> CreepReport {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let dx = hf.cell_size_m as f64;
    let k = params.diffusivity_k.max(0.0) as f64;
    let sc = params.critical_slope_sc.max(0.2) as f64;
    let total_t = params.duration_yr.max(0.0) as f64;

    if k <= 0.0 || total_t <= 0.0 {
        return CreepReport {
            substeps: 0,
            duration_yr: 0.0,
            max_nonlinear_gain: 1.0,
            mass_drift_m: 0.0,
        };
    }

    let mut z: Vec<f64> = hf.elevations.iter().map(|&v| v as f64).collect();
    let initial_mean: f64 = z.iter().sum::<f64>() / n as f64;
    let mut div = vec![0.0f64; n];

    let mut elapsed = 0.0f64;
    let mut substeps = 0usize;
    let mut max_gain = 1.0f64;

    while elapsed < total_t - 1e-9 && substeps < params.max_steps.max(1) {
        // Compute max effective diffusivity for CFL stability
        let mut max_keff = k;
        for y in 0..h {
            for x in 0..w {
                if x + 1 < w {
                    let gx = (z[y * w + x + 1] - z[y * w + x]) / dx;
                    let gy = if y > 0 && y + 1 < h {
                        0.25 * ((z[(y + 1) * w + x] - z[(y - 1) * w + x])
                            + (z[(y + 1) * w + x + 1] - z[(y - 1) * w + x + 1]))
                            / dx
                    } else {
                        0.0
                    };
                    let g2 = gx * gx + gy * gy;
                    let r2 = (g2 / (sc * sc)).min(0.85);
                    let denom = (1.0 - r2).max(0.15);
                    max_keff = max_keff.max(k / (denom * denom));
                }
                if y + 1 < h {
                    let gy = (z[(y + 1) * w + x] - z[y * w + x]) / dx;
                    let gx = if x > 0 && x + 1 < w {
                        0.25 * ((z[y * w + x + 1] - z[y * w + x - 1])
                            + (z[(y + 1) * w + x + 1] - z[(y + 1) * w + x - 1]))
                            / dx
                    } else {
                        0.0
                    };
                    let g2 = gx * gx + gy * gy;
                    let r2 = (g2 / (sc * sc)).min(0.85);
                    let denom = (1.0 - r2).max(0.15);
                    max_keff = max_keff.max(k / (denom * denom));
                }
            }
        }

        let dt_cfl = 0.22 * dx * dx / max_keff.max(1e-12);
        let dt = dt_cfl.min(total_t - elapsed);

        div.fill(0.0);

        // X-face conservative fluxes (interior faces -> exact zero-flux Neumann boundary!)
        for y in 0..h {
            for x in 0..(w - 1) {
                let i0 = y * w + x;
                let i1 = i0 + 1;
                let gx = (z[i1] - z[i0]) / dx;
                let gy = if y > 0 && y + 1 < h {
                    0.25 * ((z[i0 + w] - z[i0 - w]) + (z[i1 + w] - z[i1 - w])) / dx
                } else {
                    0.0
                };
                let r2 = ((gx * gx + gy * gy) / (sc * sc)).min(0.85);
                let gain = 1.0 / (1.0 - r2);
                max_gain = max_gain.max(gain);
                let qx = -k * gx * gain;
                div[i0] += qx / dx;
                div[i1] -= qx / dx;
            }
        }

        // Y-face conservative fluxes
        for y in 0..(h - 1) {
            for x in 0..w {
                let i0 = y * w + x;
                let i1 = i0 + w;
                let gy = (z[i1] - z[i0]) / dx;
                let gx = if x > 0 && x + 1 < w {
                    0.25 * ((z[i0 + 1] - z[i0 - 1]) + (z[i1 + 1] - z[i1 - 1])) / dx
                } else {
                    0.0
                };
                let r2 = ((gx * gx + gy * gy) / (sc * sc)).min(0.85);
                let gain = 1.0 / (1.0 - r2);
                max_gain = max_gain.max(gain);
                let qy = -k * gy * gain;
                div[i0] += qy / dx;
                div[i1] -= qy / dx;
            }
        }

        for i in 0..n {
            z[i] -= dt * div[i];
        }
        elapsed += dt;
        substeps += 1;
    }

    let final_mean: f64 = z.iter().sum::<f64>() / n as f64;
    for i in 0..n {
        hf.elevations[i] = z[i] as f32;
    }

    CreepReport {
        substeps,
        duration_yr: elapsed as f32,
        max_nonlinear_gain: max_gain as f32,
        mass_drift_m: (final_mean - initial_mean).abs() as f32,
    }
}
