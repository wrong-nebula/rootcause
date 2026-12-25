//! 3D Strike/Dip structural geology & lithology presets (`conductor/snow` + `loverocks`).

use glam::Vec3;
use rootcause_core::fbm3;
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

/// Geologically distinct rock & cliff lithology presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RockPreset {
    Granite,
    Sandstone,
    Limestone,
    Basalt,
    Slate,
    FjordOverhang,
}

impl RockPreset {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "granite" => Some(Self::Granite),
            "sandstone" => Some(Self::Sandstone),
            "limestone" => Some(Self::Limestone),
            "basalt" | "columnar_basalt" => Some(Self::Basalt),
            "slate" | "gneiss" | "schist" => Some(Self::Slate),
            "fjord_overhang" | "fjord" | "overhang" => Some(Self::FjordOverhang),
            _ => None,
        }
    }

    pub fn slug(&self) -> &'static str {
        match self {
            Self::Granite => "granite",
            Self::Sandstone => "sandstone",
            Self::Limestone => "limestone",
            Self::Basalt => "basalt",
            Self::Slate => "slate",
            Self::FjordOverhang => "fjord_overhang",
        }
    }
}

/// Regional 3D structural geology parameters (strike/dip bedding & foliation).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrataConfig {
    /// Geological strike azimuth in degrees clockwise from +Y North (`0..360`).
    pub strike_deg: f32,
    /// Dip angle from horizontal in degrees (`0..89`, e.g., `34°` Helvetic limestone, `68°` Aar gneiss).
    pub dip_deg: f32,
    /// Characteristic bed / foliation spacing in meters.
    pub bed_thickness_m: f32,
    /// Recessed soft-bed undercut depth multiplier (`0..1`).
    pub undercut_strength: f32,
    /// Gentle tectonic folding amplitude in meters.
    pub fold_amplitude_m: f32,
}

impl StrataConfig {
    pub fn for_preset(preset: RockPreset) -> Self {
        match preset {
            RockPreset::Granite => Self {
                strike_deg: 22.0,
                dip_deg: 18.0,
                bed_thickness_m: 1.6,
                undercut_strength: 0.14,
                fold_amplitude_m: 0.25,
            },
            RockPreset::Sandstone => Self {
                strike_deg: 42.0,
                dip_deg: 11.0,
                bed_thickness_m: 0.42,
                undercut_strength: 0.78,
                fold_amplitude_m: 0.18,
            },
            RockPreset::Limestone => Self {
                // Helvetic Malm/Quinten limestone dipping 34 deg SSE with snow-holding marl ledges
                strike_deg: 65.0,
                dip_deg: 34.0,
                bed_thickness_m: 0.62,
                undercut_strength: 0.58,
                fold_amplitude_m: 0.28,
            },
            RockPreset::Basalt => Self {
                strike_deg: 0.0,
                dip_deg: 4.0,
                bed_thickness_m: 0.55,
                undercut_strength: 0.22,
                fold_amplitude_m: 0.06,
            },
            RockPreset::Slate => Self {
                // Aar Massif crystalline gneiss/slate dipping 68 deg SE
                strike_deg: 45.0,
                dip_deg: 68.0,
                bed_thickness_m: 0.26,
                undercut_strength: 0.44,
                fold_amplitude_m: 0.22,
            },
            RockPreset::FjordOverhang => Self {
                strike_deg: 30.0,
                dip_deg: 24.0,
                bed_thickness_m: 0.85,
                undercut_strength: 0.48,
                fold_amplitude_m: 0.30,
            },
        }
    }

    /// Unit normal perpendicular to the dipping bedding/foliation plane in canonical Z-up RH.
    /// Strike is clockwise from +Y North; dip direction is +90° clockwise from strike (right-hand rule).
    pub fn bedding_normal(&self) -> Vec3 {
        let dip_az = (self.strike_deg + 90.0).to_radians();
        let dip = self.dip_deg.clamp(0.0, 89.0).to_radians();
        // Azimuth clockwise from +Y North: x = sin(az), y = cos(az)
        Vec3::new(dip.sin() * dip_az.sin(), dip.sin() * dip_az.cos(), dip.cos()).normalize()
    }

    /// Unit vector pointing along geological strike.
    pub fn strike_dir(&self) -> Vec3 {
        let s = self.strike_deg.to_radians();
        Vec3::new(s.sin(), s.cos(), 0.0).normalize()
    }
}

/// Output of evaluating 3D structural strata at a point `p`.
#[derive(Debug, Clone, Copy)]
pub struct StrataSample {
    /// Signed surface relief offset in meters (negative = carved soft marl undercut, positive = hard ledge).
    pub displacement_m: f32,
    /// Relative rock hardness `[0..1]` (`0` = soft marl/recess, `1` = hard quartzitic/granitic band).
    pub hardness: f32,
    /// Linear RGB base lithology color at `p`.
    pub albedo_rgb: [f32; 3],
}

/// Sweeping anisotropic ridged rock sheet (eliminates cellular bubble-wrap noise).
#[inline]
fn alpine_sheet_noise(p: Vec3, strike: Vec3, bed_n: Vec3, seed: u64) -> f32 {
    let dip_dir = bed_n.cross(strike).normalize_or_zero();
    // Stretch 3.5x along strike, 1.8x along dip, compressed across bedding normal
    let u = p.dot(strike) * 0.28;
    let v = p.dot(dip_dir) * 0.52;
    let w = p.dot(bed_n) * 1.45;
    let f = fbm3(Vec3::new(u, v, w), 3, seed);
    1.0 - (2.0 * f - 1.0).abs()
}

/// Evaluate hexagonal Voronoi prism column field in XY for columnar basalt.
/// Returns `(dist_to_column_wall, column_id_hash, stepped_top_offset)`.
pub fn basalt_column_field(x: f32, y: f32, col_spacing: f32, seed: u64) -> (f32, f32, f32) {
    let s = col_spacing.max(0.15);
    let gx = x / s;
    let gy = y / s;
    let ix = gx.floor() as i32;
    let iy = gy.floor() as i32;

    let mut d1 = f32::INFINITY;
    let mut d2 = f32::INFINITY;
    let mut best_hash = 0.0f32;

    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            // Hex-offset jittered lattice -> crisp 5/6-sided basalt columns
            let h1 = hash_2i(cx, cy, seed ^ 0xBA5A_1701);
            let h2 = hash_2i(cx, cy, seed ^ 0xBA5A_1702);
            let hex_x = if (cy & 1) != 0 { 0.5 } else { 0.0 };
            let px = cx as f32 + hex_x + (h1 - 0.5) * 0.30;
            let py = cy as f32 * 0.8660254 + (h2 - 0.5) * 0.30;
            let dist = ((gx - px).powi(2) + (gy * 0.8660254 - py).powi(2)).sqrt();
            if dist < d1 {
                d2 = d1;
                d1 = dist;
                best_hash = hash_2i(cx, cy, seed ^ 0xBA5A_1703);
            } else if dist < d2 {
                d2 = dist;
            }
        }
    }
    // Distance to nearest Voronoi cell bisector (column seam)
    let edge_dist = (d2 - d1) * s * 0.5;
    let step_offset = (best_hash - 0.5) * 0.55;
    (edge_dist, best_hash, step_offset)
}

#[inline]
fn hash_2i(x: i32, y: i32, seed: u64) -> f32 {
    let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ seed;
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    ((h >> 40) as f32) / ((1u64 << 24) as f32)
}

/// Evaluate 3D structural strata relief, hardness, and lithology albedo at canonical world point `p`.
pub fn eval_strata(p: Vec3, cfg: &StrataConfig, preset: RockPreset, seed: u64) -> StrataSample {
    let bed_n = cfg.bedding_normal();
    let strike = cfg.strike_dir();
    let fold = (fbm3(p * 0.25, 3, seed ^ 0xF01D) - 0.5) * 2.0 * cfg.fold_amplitude_m;
    let strat_coord = p.dot(bed_n) + fold;
    // lateral bed-thickness variation + per-bed hash: uniform beds made
    // sandstone read as identical stacked pancake layers
    let bed_var = fbm3(p * 0.85, 2, seed ^ 0xB3D5);
    let bed_thick = cfg.bed_thickness_m.max(0.08) * (0.78 + 0.44 * bed_var);
    let phase = strat_coord / bed_thick;
    let bed_hash = hash_2i(phase.floor() as i32, 0, seed ^ 0x5ED1);
    let sheet = alpine_sheet_noise(p, strike, bed_n, seed ^ 0x54EE);

    // Sawtooth-stepped sedimentary hardness profile (sharp overhang tops + undercut soft marl bases)
    let f = phase.fract().rem_euclid(1.0);
    let harmonic = 0.55 * (phase * TAU).sin() + 0.30 * (phase * TAU * 2.17 + 1.1).cos();
    let bed_step = if f < 0.22 {
        // Soft marl recess
        -1.0 + (f / 0.22) * 0.6
    } else {
        // Resistant rock ledge
        0.15 + 0.85 * ((f - 0.22) / 0.78).powf(0.45)
    };
    let hardness = (0.5 + 0.35 * bed_step + 0.15 * harmonic).clamp(0.0, 1.0);

    let (disp, albedo) = match preset {
        RockPreset::Granite => {
            let grain = fbm3(p * 3.8, 3, seed ^ 0x64A4);
            let disp = (sheet - 0.5) * 0.14 + (grain - 0.5) * 0.05;
            let speckle = (grain - 0.5) * 0.10;
            let rgb = [
                (0.46 + speckle + 0.04 * hardness).clamp(0.08, 0.92),
                (0.44 + speckle + 0.03 * hardness).clamp(0.08, 0.92),
                (0.42 + speckle + 0.02 * hardness).clamp(0.08, 0.92),
            ];
            (disp, rgb)
        }
        RockPreset::Sandstone => {
            // Pronounced horizontal/tilted undercut cross-beds in warm ochre/
            // terracotta; per-bed depth variation + pitting breaks the uniform
            // stacked-slab look into uneven eroded ledges
            let cross = (p.dot(strike) * 1.4 + strat_coord * 2.8).sin() * 0.15;
            let bed_amp = 0.55 + 0.90 * bed_hash;
            let pit = fbm3(p * 4.2, 3, seed ^ 0x9175) - 0.5;
            let disp = (bed_step * 0.20 * bed_amp + cross * 0.05) * cfg.undercut_strength
                + (sheet - 0.5) * 0.10
                + pit * 0.06;
            let band_tint = (phase * 0.73).sin() * 0.5 + 0.5;
            let rgb = [
                (0.58 + 0.16 * band_tint - 0.10 * (1.0 - hardness)).clamp(0.10, 0.92),
                (0.39 + 0.12 * band_tint - 0.09 * (1.0 - hardness)).clamp(0.08, 0.88),
                (0.24 + 0.07 * band_tint - 0.06 * (1.0 - hardness)).clamp(0.06, 0.80),
            ];
            (disp, rgb)
        }
        RockPreset::Limestone => {
            // Pale alpine grey-buff beds dipping 34 deg with recessed dark marl seams
            let disp = bed_step * 0.16 * cfg.undercut_strength + (sheet - 0.5) * 0.12;
            let rgb = [
                (0.50 + 0.14 * hardness).clamp(0.12, 0.90),
                (0.49 + 0.13 * hardness).clamp(0.12, 0.90),
                (0.46 + 0.11 * hardness).clamp(0.12, 0.88),
            ];
            (disp, rgb)
        }
        RockPreset::Basalt => {
            let (edge_dist, col_h, _step) = basalt_column_field(p.x, p.y, 0.72, seed);
            // Sharp V-grooves between hexagonal basalt columns + transverse cooling joints
            let col_groove = if edge_dist < 0.075 {
                -((0.075 - edge_dist) / 0.075).powf(1.4) * 0.14
            } else {
                0.0
            };
            let cross_joint = if f < 0.08 { -0.055 } else { 0.0 };
            let disp = col_groove + cross_joint + (sheet - 0.5) * 0.03;
            let shade = 0.16 + 0.07 * col_h;
            let rgb = [shade, shade * 1.03, shade * 1.12];
            (disp, rgb)
        }
        RockPreset::Slate => {
            // Steeply dipping metamorphic cleavage sheets with dark blue-grey sheen
            let disp =
                (bed_step * 0.12 * cfg.undercut_strength) + (sheet - 0.5) * 0.16;
            let rgb = [
                (0.24 + 0.08 * hardness).clamp(0.08, 0.80),
                (0.27 + 0.09 * hardness).clamp(0.08, 0.82),
                (0.32 + 0.10 * hardness).clamp(0.10, 0.86),
            ];
            (disp, rgb)
        }
        RockPreset::FjordOverhang => {
            // Glacial fjord gneiss: sweeping dark-grey ledges with warm lichen-tinted upper faces
            let disp = bed_step * 0.14 * cfg.undercut_strength + (sheet - 0.5) * 0.16;
            let rgb = [
                (0.32 + 0.10 * hardness).clamp(0.08, 0.86),
                (0.33 + 0.10 * hardness).clamp(0.08, 0.86),
                (0.34 + 0.09 * hardness).clamp(0.08, 0.86),
            ];
            (disp, rgb)
        }
    };

    StrataSample {
        displacement_m: disp,
        hardness,
        albedo_rgb: albedo,
    }
}
