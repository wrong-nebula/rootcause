//! High-Resolution Deterministic Hydraulic Droplet Erosion & Thermal Talus Scree Weathering.
//!
//! Designed for `256²`–`1024²` alpine terrains:
//! - Particle-based hydraulic droplets (Beyer / Mei-Decaudin-Hu style) carve fine dendritic
//!   V-shaped rills, couloirs, and alluvial deposition fans with rock-hardness resistance.
//! - Thermal talus weathering (`talus_angle ~ 37°`) fractures steep crags and slumps rubble
//!   downslope into concave scree aprons, outputting explicit `talus_depth`, `sediment_depth`,
//!   and `flow_wear` masks for 2K–4K terrain PBR shading.

use crate::HeightField;
use rootcause_core::DeterministicRng;
use serde::{Deserialize, Serialize};

/// Parameters controlling particle-based hydraulic gully & rill erosion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HydraulicDropletParams {
    /// Total simulated water droplets (scaled automatically if `0`, typical `80_000..400_000`).
    pub droplets: usize,
    /// Maximum integration steps per droplet (default `48`).
    pub max_lifetime: usize,
    /// Directional inertia (`0.05..0.5`, default `0.14` for crisp sinuous gullies).
    pub inertia: f32,
    /// Sediment carrying capacity factor (default `5.5`).
    pub sediment_capacity_factor: f32,
    /// Minimum slope floor for capacity (default `0.012`).
    pub min_slope: f32,
    /// Erosion rate (`0.1..0.8`, default `0.32`).
    pub erode_speed: f32,
    /// Deposition rate (`0.1..0.8`, default `0.28`).
    pub deposit_speed: f32,
    /// Water evaporation rate per step (default `0.025`).
    pub evaporate_speed: f32,
    /// Gravity acceleration scale (default `4.0`).
    pub gravity: f32,
    /// Erosion brush radius in cells (`1..=3`, default `2`).
    pub brush_radius: usize,
    pub seed: u64,
}

impl Default for HydraulicDropletParams {
    fn default() -> Self {
        Self {
            droplets: 120_000,
            max_lifetime: 48,
            inertia: 0.14,
            sediment_capacity_factor: 5.5,
            min_slope: 0.012,
            erode_speed: 0.32,
            deposit_speed: 0.28,
            evaporate_speed: 0.025,
            gravity: 4.0,
            brush_radius: 2,
            seed: 42,
        }
    }
}

/// Parameters controlling thermal cliff-fracturing & talus scree apron deposition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThermalTalusParams {
    /// Number of thermal relaxation passes (default `28`).
    pub iterations: usize,
    /// Angle of repose in degrees (`30..=44`, default `37.5°` for alpine granite scree).
    pub talus_angle_deg: f32,
    /// Fraction of excess slope transferred per step (`0.1..=0.5`, default `0.36`).
    pub transfer_rate: f32,
}

impl Default for ThermalTalusParams {
    fn default() -> Self {
        Self {
            iterations: 28,
            talus_angle_deg: 37.5,
            transfer_rate: 0.36,
        }
    }
}

/// Per-cell physical erosion masks emitted for 2K–4K multi-layer terrain PBR shading.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErosionMasks {
    /// Accumulated hydraulic incision depth per cell (meters, `>= 0`).
    pub flow_wear: Vec<f32>,
    /// Accumulated alluvial sediment deposited in gullies & fans (meters, `>= 0`).
    pub sediment_depth: Vec<f32>,
    /// Accumulated thermal scree/talus rubble apron thickness (meters, `>= 0`).
    pub talus_depth: Vec<f32>,
    /// Mean terrain height change during erosion (mass audit).
    pub mean_delta_m: f32,
    /// Maximum gully incision depth (meters).
    pub max_wear_m: f32,
    /// Maximum talus apron thickness (meters).
    pub max_talus_m: f32,
}

/// Carve dendritic V-shaped hydraulic gullies & deposit alluvial sediment fans on `hf`.
/// Optional `hardness` slice (`0.1..1.0`, higher = harder rock) modulates incision resistance
/// to produce realistic stratified ledges and resistant granite ribs.
pub fn erode_hydraulic_droplets(
    hf: &mut HeightField,
    hardness: Option<&[f32]>,
    params: &HydraulicDropletParams,
) -> (Vec<f32>, Vec<f32>) {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 6 || h < 6 || params.droplets == 0 {
        return (vec![0.0; n], vec![0.0; n]);
    }

    let mut flow_wear = vec![0.0f32; n];
    let mut sediment_depth = vec![0.0f32; n];

    // Precompute radial erosion brush offsets & normalized weights
    let r = params.brush_radius.clamp(1, 3) as isize;
    let mut brush_offsets: Vec<(isize, isize, f32)> = Vec::new();
    let mut w_sum = 0.0f32;
    for dy in -r..=r {
        for dx in -r..=r {
            let d = ((dx * dx + dy * dy) as f32).sqrt();
            if d < (r as f32 + 0.5) {
                let wt = ((r as f32 + 0.5) - d).max(0.0);
                brush_offsets.push((dx, dy, wt));
                w_sum += wt;
            }
        }
    }
    for item in &mut brush_offsets {
        item.2 /= w_sum.max(1e-6);
    }

    let mut rng = DeterministicRng::new(params.seed ^ 0xD409_1E75);
    let max_x = (w - 3) as f32;
    let max_y = (h - 3) as f32;
    let cs = hf.cell_size_m.max(0.25);

    for _ in 0..params.droplets {
        let mut px = rng.range_f32(1.5, max_x);
        let mut py = rng.range_f32(1.5, max_y);
        let mut dir_x = 0.0f32;
        let mut dir_y = 0.0f32;
        let mut speed = 1.0f32;
        let mut water = 1.0f32;
        let mut sediment = 0.0f32;

        for _step in 0..params.max_lifetime {
            let ix = px as usize;
            let iy = py as usize;
            if ix < 1 || ix >= w - 2 || iy < 1 || iy >= h - 2 {
                break;
            }
            let fx = px - ix as f32;
            let fy = py - iy as f32;
            let i00 = iy * w + ix;
            let i10 = i00 + 1;
            let i01 = i00 + w;
            let i11 = i01 + 1;

            let z00 = hf.elevations[i00];
            let z10 = hf.elevations[i10];
            let z01 = hf.elevations[i01];
            let z11 = hf.elevations[i11];

            // Bilinear height & analytical gradient (in height-units per cell)
            let gx = (z10 - z00) * (1.0 - fy) + (z11 - z01) * fy;
            let gy = (z01 - z00) * (1.0 - fx) + (z11 - z10) * fx;
            let z_old = (z00 * (1.0 - fx) + z10 * fx) * (1.0 - fy)
                + (z01 * (1.0 - fx) + z11 * fx) * fy;

            dir_x = dir_x * params.inertia - gx * (1.0 - params.inertia);
            dir_y = dir_y * params.inertia - gy * (1.0 - params.inertia);
            let len = (dir_x * dir_x + dir_y * dir_y).sqrt();
            if len < 1e-6 {
                let ang = rng.range_f32(0.0, std::f32::consts::TAU);
                dir_x = ang.cos();
                dir_y = ang.sin();
            } else {
                dir_x /= len;
                dir_y /= len;
            }

            let npx = px + dir_x;
            let npy = py + dir_y;
            if npx < 1.0 || npx >= max_x || npy < 1.0 || npy >= max_y {
                break;
            }

            let nix = npx as usize;
            let niy = npy as usize;
            let nfx = npx - nix as f32;
            let nfy = npy - niy as f32;
            let ni00 = niy * w + nix;
            let z_new = (hf.elevations[ni00] * (1.0 - nfx) + hf.elevations[ni00 + 1] * nfx)
                * (1.0 - nfy)
                + (hf.elevations[ni00 + w] * (1.0 - nfx) + hf.elevations[ni00 + w + 1] * nfx) * nfy;

            let dz = z_new - z_old;
            let slope_norm = (-dz / cs).max(params.min_slope);
            let capacity = slope_norm * speed * water * params.sediment_capacity_factor * cs * 0.22;

            if sediment > capacity || dz > 0.0 {
                // Deposit excess sediment (or fill uphill step)
                let deposit = if dz > 0.0 {
                    dz.min(sediment)
                } else {
                    (sediment - capacity) * params.deposit_speed
                };
                sediment -= deposit;
                let w00 = (1.0 - fx) * (1.0 - fy);
                let w10 = fx * (1.0 - fy);
                let w01 = (1.0 - fx) * fy;
                let w11 = fx * fy;
                hf.elevations[i00] += deposit * w00;
                hf.elevations[i10] += deposit * w10;
                hf.elevations[i01] += deposit * w01;
                hf.elevations[i11] += deposit * w11;
                sediment_depth[i00] += deposit * w00;
                sediment_depth[i10] += deposit * w10;
                sediment_depth[i01] += deposit * w01;
                sediment_depth[i11] += deposit * w11;
            } else {
                // Erode weighted brush scaled by inverse rock hardness
                let hard = hardness
                    .and_then(|arr| arr.get(i00).copied())
                    .unwrap_or(0.35)
                    .clamp(0.05, 0.96);
                let erodibility = 1.0 - hard * 0.78;
                let amount = ((capacity - sediment) * params.erode_speed * erodibility)
                    .min((-dz).max(0.0) * 0.95);
                if amount > 1e-6 {
                    for &(dx, dy, wt) in &brush_offsets {
                        let bx = ix as isize + dx;
                        let by = iy as isize + dy;
                        if bx >= 1 && bx < (w as isize - 1) && by >= 1 && by < (h as isize - 1) {
                            let bi = by as usize * w + bx as usize;
                            let delta = (amount * wt).min(hf.elevations[bi].max(0.0));
                            hf.elevations[bi] -= delta;
                            flow_wear[bi] += delta;
                            sediment += delta;
                        }
                    }
                }
            }

            speed = (speed * speed + (-dz / cs) * params.gravity).max(0.04).sqrt().min(12.0);
            water *= 1.0 - params.evaporate_speed;
            px = npx;
            py = npy;
            if water < 0.02 {
                break;
            }
        }
    }

    (flow_wear, sediment_depth)
}

/// Apply thermal weathering & talus scree apron deposition where slopes exceed `talus_angle_deg`.
/// Resistant rock ridges (`hardness > 0.7`) retain steeper cliff angles up to `talus_angle + 16°`
/// while shedding debris into smooth concave talus skirts below them.
pub fn erode_thermal_talus(
    hf: &mut HeightField,
    hardness: Option<&[f32]>,
    params: &ThermalTalusParams,
) -> Vec<f32> {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let cs = hf.cell_size_m.max(0.25);
    let mut talus_depth = vec![0.0f32; n];
    if w < 4 || h < 4 || params.iterations == 0 {
        return talus_depth;
    }

    let base_tan = params.talus_angle_deg.clamp(26.0, 50.0).to_radians().tan();
    let rate = params.transfer_rate.clamp(0.05, 0.48);

    const NBRS: [(isize, isize, f32); 8] = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, 1.414_213_5),
        (1, -1, 1.414_213_5),
        (-1, 1, 1.414_213_5),
        (-1, -1, 1.414_213_5),
    ];

    let mut delta = vec![0.0f32; n];
    for _ in 0..params.iterations {
        delta.fill(0.0);
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let idx = y * w + x;
                let z0 = hf.elevations[idx];
                let hard = hardness
                    .and_then(|a| a.get(idx).copied())
                    .unwrap_or(0.35)
                    .clamp(0.0, 1.0);
                // Hard exposed granite crags hold steeper slopes than soft weathered slopes
                let local_tan = base_tan * (1.0 + hard * 0.45);

                let mut max_excess = 0.0f32;
                let mut sum_excess = 0.0f32;
                let mut ex = [0.0f32; 8];
                for (k, &(dx, dy, dist_m)) in NBRS.iter().enumerate() {
                    let ni = (y as isize + dy) as usize * w + (x as isize + dx) as usize;
                    let dz = z0 - hf.elevations[ni];
                    let max_dz = local_tan * dist_m * cs;
                    let e = dz - max_dz;
                    if e > 0.0 {
                        ex[k] = e;
                        sum_excess += e;
                        if e > max_excess {
                            max_excess = e;
                        }
                    }
                }
                if sum_excess > 1e-5 {
                    let move_total = max_excess * rate * 0.5;
                    delta[idx] -= move_total;
                    for (k, &(dx, dy, _)) in NBRS.iter().enumerate() {
                        if ex[k] > 0.0 {
                            let ni = (y as isize + dy) as usize * w + (x as isize + dx) as usize;
                            let share = move_total * (ex[k] / sum_excess);
                            delta[ni] += share;
                            talus_depth[ni] += share;
                        }
                    }
                }
            }
        }
        for i in 0..n {
            hf.elevations[i] = (hf.elevations[i] + delta[i]).max(0.0);
        }
    }

    talus_depth
}

/// Run coupled hydraulic droplet incision + thermal scree talus weathering and return `ErosionMasks`.
pub fn erode_alpine_coupled(
    hf: &mut HeightField,
    hardness: Option<&[f32]>,
    hydro: &HydraulicDropletParams,
    talus: &ThermalTalusParams,
) -> ErosionMasks {
    let mean_before: f64 = hf.elevations.iter().map(|&z| z as f64).sum::<f64>()
        / hf.elevations.len().max(1) as f64;
    let (flow_wear, sediment_depth) = erode_hydraulic_droplets(hf, hardness, hydro);
    let talus_depth = erode_thermal_talus(hf, hardness, talus);
    let mean_after: f64 = hf.elevations.iter().map(|&z| z as f64).sum::<f64>()
        / hf.elevations.len().max(1) as f64;

    let max_wear_m = flow_wear.iter().copied().fold(0.0f32, f32::max);
    let max_talus_m = talus_depth.iter().copied().fold(0.0f32, f32::max);

    ErosionMasks {
        flow_wear,
        sediment_depth,
        talus_depth,
        mean_delta_m: (mean_after - mean_before) as f32,
        max_wear_m,
        max_talus_m,
    }
}
