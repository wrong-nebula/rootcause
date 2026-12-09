//! Feature-Film / World-Creator-Grade Alpine Massif & Glacial Geomorphology (`alpine_massif`).
//!
//! Synthesizes naturally proportioned, grounded alpine mountain ranges (25°–38° sweeping foothills,
//! 40°–55° faceted pyramidal glacial arêtes, broad sweeping U-shaped snow cirques, wide-shouldered
//! snow-capped volcanic domes, and rolling emerald highland crags) with coupled hydraulic droplet
//! rills, thermal talus scree aprons, and cliff-shedding snow masks at `128²`–`1024²` resolution.

use crate::hydraulic::{
    erode_alpine_coupled, ErosionMasks, HydraulicDropletParams, ThermalTalusParams,
};
use crate::HeightField;
use glam::Vec3;
use rootcause_core::fbm3;
use serde::{Deserialize, Serialize};

/// Geomorphological archetype for hero alpine mountains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlpinePreset {
    /// Broad grounded alpine range with faceted pyramidal peaks, sweeping glacial snow bowls & lush foothills.
    JaggedPeaks,
    /// Broad wide-shouldered snow-capped volcanic/alpine massif with sweeping snow tongues & dark cliff scarps.
    VolcanicRidge,
    /// Rolling emerald highland hills pierced by pale fractured granite summit crags & a foreground rocky knoll.
    EmeraldCrags,
}

impl AlpinePreset {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "jagged" | "jagged_peaks" | "alps" | "dolomites" | "peaks" => Some(Self::JaggedPeaks),
            "volcanic" | "volcanic_ridge" | "massif" | "snow_peak" => Some(Self::VolcanicRidge),
            "emerald" | "emerald_crags" | "highlands" | "crags" => Some(Self::EmeraldCrags),
            _ => None,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::JaggedPeaks => "jagged_peaks",
            Self::VolcanicRidge => "volcanic_ridge",
            Self::EmeraldCrags => "emerald_crags",
        }
    }
}

/// Parameters controlling hero `alpine_massif(...)` generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlpineMassifParams {
    pub preset: AlpinePreset,
    /// Grid resolution (`64..=1024`; `128` fast interactive, `256`–`512` hero, `1024` cinema).
    pub size: usize,
    /// Horizontal world size in meters (default `1200.0` m; cell_size = world_size / (size - 1)).
    pub world_size_m: f32,
    /// Maximum peak relief in meters.
    pub peak_height_m: f32,
    /// Normalized snowline height (`0.15..=1.1`, preset-tuned default).
    pub snowline: f32,
    /// Snow avalanche cliff shedding cutoff in degrees.
    pub snow_max_slope_deg: f32,
    /// Hydraulic droplet count (`0` = auto-scaled to grid size).
    pub droplets: usize,
    /// Thermal talus relaxation passes.
    pub talus_iters: usize,
    pub seed: u64,
}

impl AlpineMassifParams {
    pub fn for_preset(preset: AlpinePreset, size: usize, seed: u64) -> Self {
        match preset {
            AlpinePreset::JaggedPeaks => Self {
                preset,
                size,
                world_size_m: 1240.0,
                peak_height_m: 268.0,
                snowline: 0.38,
                snow_max_slope_deg: 41.0,
                droplets: 0,
                talus_iters: 22,
                seed,
            },
            AlpinePreset::VolcanicRidge => Self {
                preset,
                size,
                world_size_m: 1320.0,
                peak_height_m: 245.0,
                snowline: 0.24,
                snow_max_slope_deg: 39.0,
                droplets: 0,
                talus_iters: 22,
                seed,
            },
            AlpinePreset::EmeraldCrags => Self {
                preset,
                size,
                world_size_m: 1080.0,
                peak_height_m: 195.0,
                snowline: 0.98, // snow-free lush emerald highland crags
                snow_max_slope_deg: 42.0,
                droplets: 0,
                talus_iters: 18,
                seed,
            },
        }
    }
}

/// Complete hero alpine massif output with physical geomorphology masks ready for 2K–4K PBR baking.
#[derive(Debug, Clone)]
pub struct GeneratedAlpineMassif {
    pub preset: AlpinePreset,
    pub heightfield: HeightField,
    /// Structural rock hardness (`0..1`) controlling stratified crag exposure.
    pub rock_hardness: Vec<f32>,
    /// Multi-scale Laplacian curvature (`< 0` concave couloir/gully, `> 0` convex ridge/arête).
    pub curvature: Vec<f32>,
    /// Coupled hydraulic gully wear, alluvial sediment & thermal talus scree masks.
    pub erosion: ErosionMasks,
    /// Explicit crisp snowpack thickness (`0..1`) respecting concavity, drift & cliff avalanche shedding.
    pub snow_mask: Vec<f32>,
}

/// Sharp multi-octave ridged multifractal (`0..1`) with feedback weighting (Musgrave hybrid)
/// so secondary crags concentrate along steep ridges while valleys stay clean and smooth.
#[inline]
fn sharp_ridged_mf(x: f32, y: f32, octaves: u32, seed: u64) -> f32 {
    let mut sum = 0.0f32;
    let mut freq = 1.0f32;
    let mut amp = 0.56f32;
    let mut weight = 1.0f32;
    let mut norm = 0.0f32;
    for o in 0..octaves {
        let s = seed.wrapping_add((o as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let n = fbm3(Vec3::new(x * freq, y * freq, o as f32 * 1.37), 1, s);
        let mut signal = 1.0 - n.abs();
        signal = signal * signal * weight;
        weight = (signal * 1.85).clamp(0.10, 1.0);
        sum += signal * amp;
        norm += amp;
        freq *= 2.04;
        amp *= 0.47;
    }
    (sum / norm.max(1e-6)).clamp(0.0, 1.0)
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Distance from `(px, py)` to line segment `(ax, ay) -> (bx, by)` plus param `t in [0, 1]`.
#[inline]
fn dist_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> (f32, f32) {
    let vx = bx - ax;
    let vy = by - ay;
    let l2 = (vx * vx + vy * vy).max(1e-6);
    let t = (((px - ax) * vx + (py - ay) * vy) / l2).clamp(0.0, 1.0);
    let dx = px - (ax + vx * t);
    let dy = py - (ay + vy * t);
    ((dx * dx + dy * dy).sqrt(), t)
}

/// Smooth soft-max union for merging natural tectonic ridge chains without sharp creases.
#[inline]
fn smin_max(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k.max(1e-5);
    a.max(b) + h * h * k * 0.25
}

/// Generate a high-resolution photorealistic alpine massif with naturally grounded slopes,
/// faceted pyramidal glacial arêtes, sweeping snow cirques, hydraulic rills, thermal talus aprons,
/// and crisp snow masks.
pub fn generate_alpine_massif(params: &AlpineMassifParams) -> GeneratedAlpineMassif {
    let n = params.size.clamp(64, 1024);
    let cs = (params.world_size_m / (n - 1) as f32).max(0.25);
    let mut hf = HeightField::new(n, n, cs, params.seed);
    let half = 0.5 * (n - 1) as f32 * cs;
    let total = n * n;
    let mut rock_hardness = vec![0.35f32; total];

    let seed = params.seed;
    for y in 0..n {
        for x in 0..n {
            let [wx, wy] = hf.world_xy(x, y);
            let nx = wx / half.max(1.0); // [-1, 1]
            let ny = wy / half.max(1.0); // [-1, 1]
            let idx = y * n + x;

            // Organic tectonic domain warp so ridge spines bend naturally
            let wx1 = fbm3(Vec3::new(nx * 1.35, ny * 1.35, 0.7), 3, seed ^ 0x101) * 0.22;
            let wy1 = fbm3(Vec3::new(nx * 1.35, ny * 1.35, 4.3), 3, seed ^ 0x202) * 0.22;
            let ux = nx + wx1;
            let uy = ny + wy1;
            let wx2 = fbm3(Vec3::new(ux * 3.0, uy * 3.0, 2.2), 2, seed ^ 0x155) * 0.06;
            let wy2 = fbm3(Vec3::new(ux * 3.0, uy * 3.0, 7.1), 2, seed ^ 0x266) * 0.06;
            let qx = ux + wx2;
            let qy = uy + wy2;

            let r_center = (nx * nx + ny * ny).sqrt();
            let edge_damp = 1.0 - smoothstep(0.76, 1.12, r_center);

            let (z_norm, hard) = match params.preset {
                AlpinePreset::JaggedPeaks => {
                    // Grounded, broad-based triangular alpine range (Reference Images 8 & 9):
                    // Wide sweeping foothills (18–28°), broad pyramidal central + companion peaks
                    // tapering smoothly outward toward left/right shoulders, sweeping upper snow
                    // saddle & chutes, and low organic rocky crag swells in the foreground.
                    let broad_ridge = |ax: f32,
                                       ay: f32,
                                       bx: f32,
                                       by: f32,
                                       width: f32,
                                       ha: f32,
                                       hb: f32,
                                       power: f32|
                     -> f32 {
                        let (d, t) = dist_to_segment(ux, uy, ax, ay, bx, by);
                        let h_along = ha + (hb - ha) * t;
                        let profile = (1.0 - (d / width).clamp(0.0, 1.0)).powf(power);
                        profile * h_along
                    };

                    // Broad grounded alpine base pedestal spanning 80% of the tile so slopes
                    // sweep gradually upward from the meadow instead of jutting straight up!
                    let base_d =
                        (((nx - 0.02) / 0.88).powi(2) + ((ny - 0.08) / 0.72).powi(2)).sqrt();
                    let pedestal = (1.0 - base_d.clamp(0.0, 1.0)).powf(1.30) * 0.42;

                    // Main triangular alpine ridge spine: dominant center-right summit peak,
                    // sweeping snow col, secondary left-rear twin peak, and tapering outer wings
                    let wing_w = broad_ridge(-0.76, -0.04, -0.34, 0.14, 0.44, 0.24, 0.78, 1.35);
                    let col_mid = broad_ridge(-0.34, 0.14, 0.14, 0.22, 0.48, 0.78, 0.96, 1.30);
                    let wing_e = broad_ridge(0.14, 0.22, 0.74, -0.06, 0.46, 0.96, 0.26, 1.35);
                    // Broad diagonal front buttress spurs descending naturally into the meadows
                    let spur_e = broad_ridge(0.14, 0.22, 0.44, -0.26, 0.36, 0.74, 0.16, 1.40);
                    let spur_w = broad_ridge(-0.34, 0.14, -0.46, -0.24, 0.34, 0.66, 0.15, 1.40);

                    let mut massif = smin_max(pedestal, wing_w, 0.16);
                    massif = smin_max(massif, col_mid, 0.18);
                    massif = smin_max(massif, wing_e, 0.16);
                    massif = smin_max(massif, spur_e, 0.14);
                    massif = smin_max(massif, spur_w, 0.14);

                    // Wide U-shaped glacial snow cirque ramp sweeping smoothly down the front saddle
                    let cirque_d =
                        (((nx + 0.04) / 0.44).powi(2) + ((ny + 0.02) / 0.36).powi(2)).sqrt();
                    let cirque_cut = (1.0 - cirque_d.clamp(0.0, 1.0)).powf(1.6) * 0.14;
                    let massif_carved = (massif - cirque_cut * smoothstep(0.25, 0.65, massif)).max(0.0);

                    // Faceted alpine rock ribs (broad, natural 35–55° mountain faces — ZERO vertical spikes!)
                    let crag_macro = sharp_ridged_mf(qx * 2.3, qy * 2.3, 6, seed ^ 0x303);
                    let crag_fine = sharp_ridged_mf(qx * 6.5, qy * 6.5, 4, seed ^ 0x404);
                    let massif_env = smoothstep(0.14, 0.52, massif_carved);

                    // Low, grounded foreground rocky crag outcrops nestled in the green foothills
                    let foothill_ring = smoothstep(0.36, 0.54, r_center)
                        * (1.0 - smoothstep(0.74, 0.94, r_center))
                        * smoothstep(-0.75, 0.10, -ny);
                    let outcrops = smoothstep(0.56, 0.82, crag_macro) * foothill_ring * 0.16;

                    // Gentle rolling highland meadows across the foreground apron
                    let meadow = (0.5
                        + 0.5 * fbm3(Vec3::new(nx * 1.4, ny * 1.4, 2.1), 4, seed ^ 0x505))
                        * 0.085;

                    let rock_ribs = (crag_macro * 0.75 + crag_fine * 0.25)
                        * (0.22 * massif_env + 0.10 * smoothstep(0.02, 0.12, outcrops));

                    let combined = (massif_carved * 0.80 + rock_ribs + outcrops + meadow)
                        * (0.38 + 0.62 * edge_damp);

                    let strata = 0.5 + 0.5 * ((nx * 4.5 + ny * 2.8 + combined * 10.0) * 2.0).sin();
                    let h_val =
                        (0.24 + 0.54 * crag_macro * massif_env + 0.22 * strata).clamp(0.1, 0.98);
                    (combined, h_val)
                }
                AlpinePreset::VolcanicRidge => {
                    // Broad, wide-shouldered snow-capped volcanic/alpine massif occupying
                    // 78% of the tile: smooth glacial summit plateau & wide sweeping snow slopes
                    // broken by dramatic dark fractured cliff bluffs (Reference Images 5 & 6).
                    let dx = (nx + wx1 * 0.40) / 0.88;
                    let dy = (ny + wy1 * 0.40 + 0.04) / 0.80;
                    let d = (dx * dx + dy * dy).sqrt();
                    let shield = (1.0 - (d / 1.08).clamp(0.0, 1.0)).powf(1.22);
                    let crown = shield.min(0.85) + (shield - 0.85).max(0.0) * 0.32;

                    let flank_e = (1.0
                        - (((ux - 0.36) / 0.64).powi(2) + ((uy + 0.08) / 0.54).powi(2))
                            .sqrt()
                            .clamp(0.0, 1.0))
                    .powf(1.32)
                        * 0.58;
                    let flank_w = (1.0
                        - (((ux + 0.38) / 0.58).powi(2) + ((uy - 0.06) / 0.48).powi(2))
                            .sqrt()
                            .clamp(0.0, 1.0))
                    .powf(1.38)
                        * 0.54;
                    let mut massif = smin_max(crown, flank_e, 0.18);
                    massif = smin_max(massif, flank_w, 0.18);

                    let macro_ribs = sharp_ridged_mf(ux * 1.85, uy * 1.85, 5, seed ^ 0x606);
                    let fine_rock = sharp_ridged_mf(qx * 6.0, qy * 6.0, 4, seed ^ 0x707);

                    let bluff_zone = (1.0
                        - (((ux + 0.06) / 0.44).powi(2) + ((uy + 0.32) / 0.22).powi(2))
                            .sqrt()
                            .clamp(0.0, 1.0))
                    .powf(1.1);
                    let bluff_ledge = smoothstep(0.18, 0.34, bluff_zone) * 0.19;
                    massif = smin_max(massif, bluff_ledge, 0.05);

                    let tundra = (0.5
                        + 0.5 * fbm3(Vec3::new(nx * 1.6, ny * 1.6, 3.2), 4, seed ^ 0x808))
                        * 0.08;

                    let scarp_rough = smoothstep(0.18, 0.40, bluff_zone) * 0.10
                        + smoothstep(0.55, 0.85, macro_ribs) * smoothstep(0.20, 0.55, massif) * 0.09;
                    let combined = massif * (0.86 + 0.14 * macro_ribs)
                        + fine_rock * scarp_rough
                        + tundra * (1.0 - massif * 0.65);
                    let h_val =
                        (0.24 + 0.50 * fine_rock * smoothstep(0.15, 0.50, massif) + 0.26 * massif)
                            .clamp(0.1, 0.96);
                    (combined, h_val)
                }
                AlpinePreset::EmeraldCrags => {
                    // Lush undulating emerald-green highland hills filling the ENTIRE tile, with
                    // organic pale-grey fractured granite crags emerging cleanly along the central
                    // curved ridge crest & foreground knoll (Reference Image 7).
                    let (d_crest, t_crest) = dist_to_segment(qx, qy, -0.58, -0.10, 0.44, 0.26);
                    let crest_h = 0.46 + 0.48 * (t_crest * std::f32::consts::PI).sin();
                    let main_crest = (1.0 - (d_crest / 0.60).clamp(0.0, 1.0)).powf(1.32) * crest_h;

                    let rear_peak = (1.0
                        - (((qx - 0.34) / 0.36).powi(2) + ((qy - 0.34) / 0.32).powi(2))
                            .sqrt()
                            .clamp(0.0, 1.0))
                    .powf(1.42)
                        * 0.64;
                    let fore_knoll = (1.0
                        - (((qx - 0.04) / 0.30).powi(2) + ((qy + 0.32) / 0.26).powi(2))
                            .sqrt()
                            .clamp(0.0, 1.0))
                    .powf(1.45)
                        * 0.44;

                    let mut ridge = smin_max(main_crest, rear_peak, 0.15);
                    ridge = smin_max(ridge, fore_knoll, 0.13);

                    let hills = (0.5
                        + 0.5 * fbm3(Vec3::new(ux * 1.55, uy * 1.55, 1.1), 4, seed ^ 0x909))
                        * 0.27
                        + (0.5 + 0.5 * fbm3(Vec3::new(nx * 2.8, ny * 2.8, 5.3), 3, seed ^ 0x919))
                            * 0.05;

                    let crag_mask = smoothstep(0.32, 0.64, ridge);
                    let crags = sharp_ridged_mf(qx * 3.2, qy * 3.2, 5, seed ^ 0xA0A);
                    let fine_rock = sharp_ridged_mf(qx * 8.5, qy * 8.5, 4, seed ^ 0xB0B);

                    let combined = hills * (0.68 + 0.32 * (1.0 - ridge * 0.35))
                        + ridge * (0.74 + 0.26 * crags)
                        + fine_rock * crag_mask * 0.12;
                    let h_val = (0.20 + 0.58 * crags * crag_mask + 0.22 * fine_rock * crag_mask)
                        .clamp(0.1, 0.96);
                    (combined, h_val)
                }
            };

            hf.set(x, y, (z_norm * params.peak_height_m).max(0.0));
            rock_hardness[idx] = hard;
        }
    }

    // 2. Coupled particle hydraulic rills + thermal talus scree aprons
    let auto_droplets = if params.droplets > 0 {
        params.droplets
    } else {
        ((n * n) as f32 * 0.50).round().clamp(16_000.0, 280_000.0) as usize
    };
    let erosion = erode_alpine_coupled(
        &mut hf,
        Some(&rock_hardness),
        &HydraulicDropletParams {
            droplets: auto_droplets,
            max_lifetime: if n >= 512 { 60 } else { 44 },
            erode_speed: 0.26,
            deposit_speed: 0.22,
            brush_radius: if n >= 384 { 2 } else { 1 },
            seed: params.seed ^ 0xE205,
            ..HydraulicDropletParams::default()
        },
        &ThermalTalusParams {
            iterations: params.talus_iters,
            talus_angle_deg: 38.5,
            transfer_rate: 0.32,
        },
    );

    // 3. Multi-scale Laplacian curvature & sweeping, razor-sharp glacial snowpack mask
    let mut curvature = vec![0.0f32; total];
    let mut snow_mask = vec![0.0f32; total];
    let stats = hf.stats();
    let relief = stats.relief_m.max(1.0);
    let r_c = (n / 64).clamp(1, 6) as isize;

    for y in 0..n {
        for x in 0..n {
            let idx = y * n + x;
            let z0 = hf.get(x, y);
            let z_l = hf.get_clamped(x as isize - 1, y as isize);
            let z_r = hf.get_clamped(x as isize + 1, y as isize);
            let z_d = hf.get_clamped(x as isize, y as isize - 1);
            let z_u = hf.get_clamped(x as isize, y as isize + 1);
            let lap1 = (z0 - 0.25 * (z_l + z_r + z_d + z_u)) / cs;

            let z_l2 = hf.get_clamped(x as isize - r_c, y as isize);
            let z_r2 = hf.get_clamped(x as isize + r_c, y as isize);
            let z_d2 = hf.get_clamped(x as isize, y as isize - r_c);
            let z_u2 = hf.get_clamped(x as isize, y as isize + r_c);
            let lap2 = (z0 - 0.25 * (z_l2 + z_r2 + z_d2 + z_u2)) / (cs * r_c as f32);

            let curv = (lap1 * 0.55 + lap2 * 0.45).clamp(-1.5, 1.5);
            curvature[idx] = curv;

            let h_norm = ((z0 - stats.min_z_m) / relief).clamp(0.0, 1.0);
            let normal = hf.normal_at(x, y);
            let slope_deg = normal.z.clamp(-1.0, 1.0).acos().to_degrees();
            let [wx, wy] = hf.world_xy(x, y);

            // Organic macro + mid meltline noise so snow tongues snake naturally down glacial valleys
            let melt_noise =
                fbm3(Vec3::new(wx * 0.0065, wy * 0.0065, 2.7), 4, seed ^ 0x540B) * 0.14
                    + fbm3(Vec3::new(wx * 0.025, wy * 0.025, 6.1), 3, seed ^ 0x540C) * 0.05;
            let lee_bias = (-normal.x * 0.04 + normal.y * 0.05).clamp(-0.06, 0.06);
            // Concave glacial cirques & hydraulic couloirs trap deep snow tongues downslope,
            // gated near the snowline so warm green foothill alluvial fans stay snow-free!
            let snow_zone = smoothstep(params.snowline - 0.14, params.snowline + 0.02, h_norm);
            let gully_trap =
                ((-curv).max(0.0) * 0.72 + (erosion.flow_wear[idx] / 4.5).min(0.24)) * snow_zone;
            let ridge_scour = curv.max(0.0) * 0.44;

            let elev_score =
                h_norm - params.snowline + melt_noise + lee_bias + gully_trap - ridge_scour;
            let elev_s = smoothstep(-0.02, 0.03, elev_score);

            // Hard cliff-avalanche shedding cutoff: steep rocky faces (> cliff_cut) shed snow
            // completely to bare dark fractured granite, while gentler cirques & upper slopes
            // hold luminous unbroken snow!
            let cliff_cut = (params.snow_max_slope_deg + melt_noise * 12.0).clamp(30.0, 52.0);
            let slope_s = 1.0 - smoothstep(cliff_cut - 3.5, cliff_cut + 4.5, slope_deg);

            snow_mask[idx] = (elev_s * slope_s).clamp(0.0, 1.0);
        }
    }

    GeneratedAlpineMassif {
        preset: params.preset,
        heightfield: hf,
        rock_hardness,
        curvature,
        erosion,
        snow_mask,
    }
}
