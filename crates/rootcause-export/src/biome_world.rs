//! Unified 14-WWF-Biome World Generator, `directed-games/directed-desert` Two-Scale Aeolian Erg
//! + Journey Sand Optics, Paved Zero-Bleed Highways & Coastal Causeways, Coherent Biome PBR Baker,
//! Composed 3D `.glb` World Assembler, **Real 3D `FloraMesh` + `512×512` 3D Sun Shadow-Map** Dual
//! `Street | Air` Physical Renderer, and 4-Weather Reflective Fjord Renderer.
//!
//! Pure Rust, zero external C/C++ dependencies, bit-exact deterministic across native & `wasm32`.

use crate::{
    encode_rcsi_instances, encode_rgba_png, height_lerp_pbr, tint_pbr_albedo, PbrMaterialLibrary,
    PbrMaterialSlot, PbrSample, PrebakedTerrainPbr,
};
use glam::{Vec2, Vec3};
use std::f32::consts::PI;
use std::sync::Arc;
use rootcause_atmo::{
    aces_filmic, albedo_to_linear, apply_hdr_bloom, decode_display, film_grain_delta,
    sky_edge_pixels, AerialPerspective, BloomParams, SkyState, SurfaceLighting, WeatherPreset,
    WorldWeather, DEFAULT_FILM_GRAIN, SKY_AA_OFFSETS, SUN_ANGULAR_RADIUS,
};
use rootcause_core::{
    fbm3, AlphaMode, DeterministicRng, FloraMesh, MaterialSpec, MeshPrimitive,
    TextureImage, Vertex,
};
use rootcause_eco::{
    biome_profile, sample_sub_biome_woody_mask, simulate_wwf_biome_scatter, BiomeProfile,
    BiomeSpeciesRule, DesertSubBiome, EcoInstance, EcosystemSummary, WwfBiome,
};
use rootcause_flora::{generate_flora, Season, SpeciesPreset, TreeParams};
use rootcause_geology::{generate_rock, RockParams, RockPreset};
use rootcause_impostor::{
    bake_smart_impostor_aabb, intersect_ray_aabb, march_smart_impostor_shadow,
    raymarch_smart_impostor, SmartImposterBake,
};
use rootcause_terrain::{
    generate_directed_desert_erg, DirectedDesertErg, DunePreset, GeomorphSuite, HeightField,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

// ─────────────────────────────────────────────────────────────────────────────
// Fast Deterministic Math, Cellular Noise & `directed-desert` Procedural Primitives
// ─────────────────────────────────────────────────────────────────────────────

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    if (e1 - e0).abs() < 1e-6 {
        return if x >= e1 { 1.0 } else { 0.0 };
    }
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn to_u8(x: f32) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn hash21(x: f32, y: f32, seed: u64) -> f32 {
    let ix = (x.floor() as i32 as u32) as u64;
    let iy = (y.floor() as i32 as u32) as u64;
    let mut h = ix
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ iy.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ seed;
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    ((h >> 40) as u32) as f32 / ((1u32 << 24) as f32)
}

#[inline]
fn value_noise2(x: f32, y: f32, seed: u64) -> f32 {
    let ix = x.floor();
    let iy = y.floor();
    let fx = x - ix;
    let fy = y - iy;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash21(ix, iy, seed);
    let b = hash21(ix + 1.0, iy, seed);
    let c = hash21(ix, iy + 1.0, seed);
    let d = hash21(ix + 1.0, iy + 1.0, seed);
    lerp(lerp(a, b, ux), lerp(c, d, ux), uy)
}

#[inline]
fn fbm2(x: f32, y: f32, octaves: u32, seed: u64) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    let mut norm = 0.0f32;
    for o in 0..octaves {
        let s = seed.wrapping_add((o as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        sum += amp * value_noise2(x * freq, y * freq, s);
        norm += amp;
        freq *= 2.04;
        amp *= 0.5;
    }
    sum / norm.max(1e-6)
}

#[inline]
fn ridged_fbm(p: Vec3, octaves: u32, seed: u64) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.55f32;
    let mut freq = 1.0f32;
    let mut norm = 0.0f32;
    for o in 0..octaves {
        let s = seed.wrapping_add((o as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
        let n = fbm3(p * freq, 1, s);
        let r = 1.0 - n.abs();
        sum += amp * r * r;
        norm += amp;
        freq *= 2.08;
        amp *= 0.48;
    }
    (sum / norm.max(1e-6)).clamp(0.0, 1.0)
}

/// 2D jittered Voronoi returning `(dist_to_center, cell_id, dx_norm, dy_norm)`.
#[inline]
fn voronoi_crown(x: f32, y: f32, seed: u64) -> (f32, f32, f32, f32) {
    let ix = x.floor();
    let iy = y.floor();
    let mut best_d2 = 9.0f32;
    let mut best_id = 0.5f32;
    let mut best_dx = 0.0f32;
    let mut best_dy = 0.0f32;
    for oy in -1..=1 {
        for ox in -1..=1 {
            let cx = ix + ox as f32;
            let cy = iy + oy as f32;
            let jx = 0.14 + 0.72 * hash21(cx, cy, seed);
            let jy = 0.14 + 0.72 * hash21(cx, cy, seed ^ 0x55AA_1234);
            let dx = (cx + jx) - x;
            let dy = (cy + jy) - y;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best_id = hash21(cx, cy, seed ^ 0xC001_CAFE);
                best_dx = -dx;
                best_dy = -dy;
            }
        }
    }
    (best_d2.sqrt(), best_id, best_dx, best_dy)
}

/// `directed-desert` Voronoi cracked-clay pan (`cracks()`): returns `(edge_dist, plate_id)`.
#[inline]
fn desert_clay_cracks(x: f32, y: f32, seed: u64) -> (f32, f32) {
    let ix = x.floor();
    let iy = y.floor();
    let fx = x - ix;
    let fy = y - iy;
    let mut d1 = 9.0f32;
    let mut d2 = 9.0f32;
    let mut id = 0.5f32;
    let mut r1 = Vec2::ZERO;
    let mut r2 = Vec2::X;
    for oy in -1..=1 {
        for ox in -1..=1 {
            let cx = ix + ox as f32;
            let cy = iy + oy as f32;
            let jx = 0.12 + 0.76 * hash21(cx, cy, seed);
            let jy = 0.12 + 0.76 * hash21(cx, cy, seed ^ 0x1731);
            let r = Vec2::new(ox as f32 + jx - fx, oy as f32 + jy - fy);
            let d = r.length_squared();
            if d < d1 {
                d2 = d1;
                r2 = r1;
                d1 = d;
                r1 = r;
                id = hash21(cx, cy, seed ^ 0x417F);
            } else if d < d2 {
                d2 = d;
                r2 = r;
            }
        }
    }
    let n = (r2 - r1).normalize_or_zero();
    let edge_d = ((r1 + r2) * 0.5).dot(n).max(0.0);
    (edge_d, id)
}

/// `directed-desert` + Journey (GDC 2013) procedural sand micro-optics:
/// - 3-octave interfering forked wind ripples (fading smoothly with pixel footprint `dist_m`)
/// - Downslope 34° avalanche slip-face streaks
/// - Voronoi cracked-clay pan (`sand_depth < 0.45 m`) + loose wind-drifted sand sheets + pebbles
/// Returns `(albedo_mod_rgb, normal_perturb_xy, glint_mask, is_bare_pan)`.
#[inline]
fn eval_directed_desert_sand_optics(
    base_sand: [f32; 3],
    pan_rgb: [f32; 3],
    wx: f32,
    wy: f32,
    dist_m: f32,
    sand_depth_m: f32,
    slip_face: f32,
    ripple_mask: f32,
    wind_xy: [f32; 2],
    seed: u64,
) -> ([f32; 3], [f32; 2], f32, f32) {
    // Wind-aligned coordinate frame (`u` downwind, `v` crosswind along ripple crests)
    let u_w = wx * wind_xy[0] + wy * wind_xy[1];
    let v_w = -wx * wind_xy[1] + wy * wind_xy[0];

    // 3-octave forked interfering wind ripples (`directed-desert` ripples + megaripples + sand waves)
    // Silky, natural wind-swept amplitude (avoids harsh corduroy banding!) and suppressed on 34° slip faces!
    let fade_fine = 1.0 - smoothstep(14.0, 58.0, dist_m);
    let fade_mega = 1.0 - smoothstep(42.0, 195.0, dist_m);
    let fade_wave = 1.0 - smoothstep(150.0, 620.0, dist_m);

    let fork1 = (fbm2(wx * 0.28, wy * 0.28, 2, seed ^ 0x2191) - 0.5) * 4.2;
    let r_fine_a = ((u_w * 5.2 + v_w * 0.55 + fork1).sin() * 0.5 + 0.5) * 2.0 - 1.0;
    let r_fine_b = ((u_w * 4.8 - v_w * 0.48 - fork1 * 0.7).sin() * 0.5 + 0.5) * 2.0 - 1.0;
    let fine_grad = (r_fine_a * 0.6 + r_fine_b * 0.4) * fade_fine * 0.115;

    let fork2 = (fbm2(wx * 0.06, wy * 0.06, 2, seed ^ 0x2192) - 0.5) * 3.0;
    let mega_grad = (u_w * 1.05 + fork2).sin() * fade_mega * 0.062;

    let wave_grad = (u_w * 0.22 + v_w * 0.04).sin() * fade_wave * 0.032;

    let rip_total = (fine_grad + mega_grad + wave_grad) * ripple_mask;

    // Downslope avalanche slip-face streaks on steep 34° leeward faces (replaces ripples!)
    let streak_n = (fbm2(u_w * 0.14, v_w * 1.65, 3, seed ^ 0x5119) - 0.5) * 2.0;
    let streak_grad = streak_n * slip_face * 0.09;

    let nx_p = wind_xy[0] * rip_total - wind_xy[1] * streak_grad;
    let ny_p = wind_xy[1] * rip_total + wind_xy[0] * streak_grad;

    // Subtle tonal contrast: windward ripples slightly warmer, slip face slightly deeper ochre
    let mut sand_col = base_sand;
    let slip_tint = [base_sand[0] * 0.90, base_sand[1] * 0.86, base_sand[2] * 0.82];
    sand_col = lerp3(sand_col, slip_tint, slip_face * 0.55);
    let rip_shade = rip_total * 0.14 + streak_n * slip_face * 0.038;
    for c in 0..3 {
        sand_col[c] = (sand_col[c] + rip_shade).clamp(0.03, 0.98);
    }

    // Bare gravelly/cracked-clay/alkali/red-rock pan where `sand_depth_m < 0.48 m` (`directed-desert` clayPan!)
    // Fine irregular organic desert grit + subtle hair-cracks + pebbles (zero giant bathroom-tile polygons!)
    let bare_t = 1.0 - smoothstep(0.06, 0.48, sand_depth_m);
    let mut col = sand_col;
    let mut nxy = [nx_p, ny_p];
    if bare_t > 0.01 {
        let drift = smoothstep(0.42, 0.68, fbm2(wx * 0.055, wy * 0.055, 3, seed ^ 0xD21F));
        let pan_vis = bare_t * (1.0 - drift * 0.62);
        let grit_fade = 1.0 - smoothstep(10.0, 75.0, dist_m);
        let warp_x = (fbm2(wx * 1.4, wy * 1.4, 2, seed ^ 0xC4A1) - 0.5) * 0.45;
        let warp_y = (fbm2(wx * 1.4 + 7.1, wy * 1.4 + 3.3, 2, seed ^ 0xC4A2) - 0.5) * 0.45;
        let (ed, pid) = desert_clay_cracks(wx * 2.6 + warp_x, wy * 2.6 + warp_y, seed ^ 0xC1A9);
        let crack_mask = (1.0 - smoothstep(0.02, 0.065, ed)) * grit_fade * 0.45;
        let grit_c = fbm2(wx * 6.5, wy * 6.5, 3, seed ^ 0x6817) - 0.5;
        let grit_f = fbm2(wx * 22.0, wy * 22.0, 2, seed ^ 0x6818) - 0.5;
        let soil_var = (pid - 0.5) * 0.05 + grit_c * 0.14 * grit_fade + grit_f * 0.11 * grit_fade;
        let mut pcol = [
            (pan_rgb[0] + soil_var).clamp(0.04, 0.96),
            (pan_rgb[1] + soil_var * 0.92).clamp(0.04, 0.96),
            (pan_rgb[2] + soil_var * 0.84).clamp(0.04, 0.96),
        ];
        // Loose sand collects inside fine micro-cracks
        pcol = lerp3(pcol, [sand_col[0] * 0.78, sand_col[1] * 0.74, sand_col[2] * 0.68], crack_mask);
        // Scattered coarse desert gravel & pebbles (`directed-desert` stones())
        let stone_h = hash21((wx * 7.5).floor(), (wy * 7.5).floor(), seed ^ 0x570E);
        if stone_h > 0.80 && dist_m < 38.0 {
            let st_col = [pan_rgb[0] * 0.66, pan_rgb[1] * 0.62, pan_rgb[2] * 0.58];
            pcol = lerp3(pcol, st_col, 0.55 * (1.0 - dist_m / 38.0));
        }
        col = lerp3(sand_col, pcol, pan_vis);
        nxy[0] = lerp(nxy[0], grit_f * 0.24 * grit_fade, pan_vis * 0.85);
        nxy[1] = lerp(nxy[1], grit_c * 0.20 * grit_fade, pan_vis * 0.85);
    }

    // Journey (GDC 2013) quartz sand-grain sparkle mask (world-locked, subtle sun-facing shimmer, shadow-gated!)
    let glint_fade = 1.0 - smoothstep(8.0, 46.0, dist_m);
    let g_cell = hash21((wx * 16.0).floor(), (wy * 16.0).floor(), seed ^ 0x6117);
    let glint = smoothstep(0.978, 0.998, g_cell) * glint_fade * (1.0 - bare_t * 0.90);

    (col, nxy, glint, bare_t)
}

// ─────────────────────────────────────────────────────────────────────────────
// Paved Highway / Coastal Causeway Geometry & Zero-Bleed Signed Distance
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiomeHighway {
    pub enabled: bool,
    pub is_causeway: bool,
    pub half_width_m: f32,
    pub shoulder_width_m: f32,
    pub center_x_m: f32,
    pub amp_x_m: f32,
    pub freq_y: f32,
    pub phase: f32,
    pub yellow_centerline: bool,
    pub diagonal_slope: f32,
}

impl BiomeHighway {
    pub fn for_profile(profile: &BiomeProfile, enable_override: Option<bool>) -> Self {
        let enabled = enable_override.unwrap_or(profile.has_highway);
        let ws = profile.world_size_m;
        match profile.biome {
            WwfBiome::Mediterranean => Self {
                enabled,
                is_causeway: false,
                half_width_m: 4.3,
                shoulder_width_m: 3.0,
                center_x_m: 0.0,
                amp_x_m: 32.0,
                freq_y: 0.0085,
                phase: 0.25,
                yellow_centerline: false,
                diagonal_slope: 0.0,
            },
            WwfBiome::Mangroves => Self {
                enabled,
                is_causeway: true,
                half_width_m: 4.5,
                shoulder_width_m: 2.8,
                center_x_m: 0.0,
                amp_x_m: 7.0,
                freq_y: 0.0032,
                phase: 0.0,
                yellow_centerline: true,
                diagonal_slope: 0.0,
            },
            WwfBiome::FloodedGrassland => Self {
                enabled,
                is_causeway: true,
                half_width_m: 4.2,
                shoulder_width_m: 2.6,
                center_x_m: 65.0,
                amp_x_m: 44.0,
                freq_y: 0.0048,
                phase: 0.7,
                yellow_centerline: false,
                diagonal_slope: -0.18,
            },
            WwfBiome::TemperateGrassland => Self {
                enabled,
                is_causeway: false,
                half_width_m: 4.0,
                shoulder_width_m: 2.4,
                center_x_m: 130.0,
                amp_x_m: 4.0,
                freq_y: 0.002,
                phase: 0.2,
                yellow_centerline: false,
                diagonal_slope: -0.34,
            },
            WwfBiome::Desert => Self {
                enabled,
                is_causeway: false,
                half_width_m: 3.8,
                shoulder_width_m: 2.5,
                center_x_m: 40.0,
                amp_x_m: 72.0,
                freq_y: 0.0042,
                phase: 0.5,
                yellow_centerline: true,
                diagonal_slope: -0.45,
            },
            _ => Self {
                enabled,
                is_causeway: false,
                half_width_m: 4.0,
                shoulder_width_m: 2.5,
                center_x_m: 0.0,
                amp_x_m: ws * 0.04,
                freq_y: 0.004,
                phase: 0.2,
                yellow_centerline: false,
                diagonal_slope: 0.0,
            },
        }
    }

    #[inline]
    pub fn centerline_x(&self, wy: f32) -> f32 {
        self.center_x_m
            + wy * self.diagonal_slope
            + (wy * self.freq_y + self.phase).sin() * self.amp_x_m
            + (wy * self.freq_y * 0.47 - 0.6).cos() * self.amp_x_m * 0.28
    }

    #[inline]
    pub fn centerline_dx_dy(&self, wy: f32) -> f32 {
        self.diagonal_slope
            + (wy * self.freq_y + self.phase).cos() * self.amp_x_m * self.freq_y
            - (wy * self.freq_y * 0.47 - 0.6).sin() * self.amp_x_m * 0.28 * self.freq_y * 0.47
    }

    #[inline]
    pub fn lateral_dist_m(&self, wx: f32, wy: f32) -> f32 {
        if !self.enabled {
            return 1.0e6;
        }
        let cx = self.centerline_x(wy);
        let dx_dy = self.centerline_dx_dy(wy);
        let inv_cos = (1.0 + dx_dy * dx_dy).sqrt();
        (wx - cx).abs() / inv_cos
    }

    #[inline]
    pub fn clearance_dist_m(&self, wx: f32, wy: f32) -> f32 {
        if !self.enabled {
            return 1.0e6;
        }
        self.lateral_dist_m(wx, wy) - (self.half_width_m + self.shoulder_width_m)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Composed Biome World Bundle
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct GeneratedBiomeWorld {
    pub profile: BiomeProfile,
    pub weather: WorldWeather,
    pub highway: BiomeHighway,
    pub desert_erg: Option<DirectedDesertErg>,
    pub heightfield: HeightField,
    pub geomorph: GeomorphSuite,
    pub instances: Vec<EcoInstance>,
    pub eco_summary: EcosystemSummary,
    pub pbr: PrebakedTerrainPbr,
    pub pbr_materials: Arc<PbrMaterialLibrary>,
    pub mesh: FloraMesh,
    pub rcsi_bytes: Vec<u8>,
    pub rcsi_species: Vec<String>,
    pub water_z_m: Option<f32>,
    pub seed: u64,
}

#[derive(Debug, Clone)]
pub struct BiomeWorldParams {
    pub biome: WwfBiome,
    pub desert_sub: DesertSubBiome,
    pub weather_preset: WeatherPreset,
    pub wind_mps_override: Option<f32>,
    pub snow_load_override: Option<f32>,
    /// Solar elevation in degrees (`-12..=89`); negative values give twilight.
    pub sun_elev_override: Option<f32>,
    /// Solar azimuth in degrees.
    pub sun_az_override: Option<f32>,
    /// Low cloud cover (`0..=1`).
    pub cloud_cover_override: Option<f32>,
    /// Mid-level altocumulus cover (`0..=1`).
    pub mid_cover_override: Option<f32>,
    /// High cirrus cover (`0..=1`).
    pub high_cover_override: Option<f32>,
    /// Aerosol amount (`1` = standard clear day).
    pub haze_override: Option<f32>,
    /// Scene time in seconds: clouds drift and evolve.
    pub time_s: f32,
    pub grid_size: usize,
    pub tex_res: u32,
    pub density: f32,
    pub road_override: Option<bool>,
    /// Optional override directory for scanned CC0 PBR material packs (`<dir>/<slot>/*.png`).
    pub pbr_dir: Option<String>,
    pub seed: u64,
}

impl Default for BiomeWorldParams {
    fn default() -> Self {
        Self {
            biome: WwfBiome::TemperateConifer,
            desert_sub: DesertSubBiome::Scrub,
            weather_preset: WeatherPreset::Fair,
            wind_mps_override: None,
            snow_load_override: None,
            sun_elev_override: None,
            sun_az_override: None,
            cloud_cover_override: None,
            mid_cover_override: None,
            high_cover_override: None,
            haze_override: None,
            time_s: 0.0,
            grid_size: 129,
            tex_res: 512,
            density: 1.0,
            road_override: None,
            pbr_dir: None,
            seed: 42,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Continuous Infinite Biome Landform Evaluator (with `directed-desert` Erg!)
// ─────────────────────────────────────────────────────────────────────────────

#[inline]
fn eval_biome_base_height(
    profile: &BiomeProfile,
    desert_erg: Option<&DirectedDesertErg>,
    wx: f32,
    wy: f32,
    seed: u64,
) -> f32 {
    let s_biome = seed ^ ((profile.biome.index() as u64) << 17) ^ ((profile.desert_sub as u64) << 9);
    let half = profile.world_size_m * 0.5;
    let nx = wx / half;
    let ny = wy / half;

    match profile.biome {
        WwfBiome::TropicalMoist => {
            let p = Vec3::new(wx * 0.0020, wy * 0.0020, 1.1);
            let f1 = 0.5 + 0.5 * fbm3(p, 5, s_biome);
            let r1 = ridged_fbm(p * 1.15, 4, s_biome ^ 0xA11);
            let swell = 0.5 + 0.5 * (wx * 0.0038 + (wy * 0.0026).sin() * 1.4).sin();
            (f1 * 0.46 + r1 * 0.38 + swell * 0.16) * profile.relief_m * 1.48
        }
        WwfBiome::TropicalDry => fbm2(wx * 0.0018, wy * 0.0018, 4, s_biome) * profile.relief_m,
        WwfBiome::TropicalConifer => {
            let p = Vec3::new(wx * 0.0018, wy * 0.0018, 3.1);
            let f = 0.5 + 0.5 * fbm3(p, 5, s_biome);
            let r = ridged_fbm(p * 1.1, 3, s_biome ^ 0x331);
            (f * 0.56 + r * 0.44) * profile.relief_m
        }
        WwfBiome::TemperateBroadleaf => {
            let f = fbm2(wx * 0.0018, wy * 0.0018, 4, s_biome);
            let swell = 0.5 + 0.5 * (wx * 0.0024 + wy * 0.0016).sin();
            (f * 0.72 + swell * 0.28) * profile.relief_m
        }
        WwfBiome::TemperateConifer => {
            let p = Vec3::new(wx * 0.0013, wy * 0.0013, 5.1);
            let r = ridged_fbm(p, 5, s_biome);
            let f = 0.5 + 0.5 * fbm3(p * 1.5, 4, s_biome ^ 0x551);
            let fg_meadow = 1.0 - smoothstep(0.16, 0.52, (nx * 0.75).hypot(ny + 0.32));
            let far_peaks = smoothstep(0.06, 1.25, ny) * 1.05;
            let raw = (r * 0.58 + f * 0.42 + far_peaks) * (1.0 - fg_meadow * 0.62) + fg_meadow * 0.22;
            raw * profile.relief_m
        }
        WwfBiome::BorealTaiga => {
            let base = 0.52 + 0.24 * (fbm2(wx * 0.0022, wy * 0.0022, 4, s_biome) - 0.5) * 2.0;
            let lx = wx * 0.0022 + wy * 0.0013;
            let ly = -wx * 0.0013 + wy * 0.0022;
            let lake_n = fbm2(lx * 1.85, ly * 0.65, 3, s_biome ^ 0x661);
            let carve = smoothstep(0.61, 0.74, lake_n) * 0.65;
            (base - carve).clamp(0.0, 1.0) * profile.relief_m
        }
        WwfBiome::Savanna => fbm2(wx * 0.0015, wy * 0.0015, 4, s_biome) * profile.relief_m,
        WwfBiome::TemperateGrassland => {
            let f = fbm2(wx * 0.0017, wy * 0.0017, 4, s_biome);
            let swell = 0.5 + 0.5 * (wy * 0.004 + wx * 0.0015).cos();
            (f * 0.68 + swell * 0.32) * profile.relief_m
        }
        WwfBiome::FloodedGrassland => {
            let f = fbm2(wx * 0.0028, wy * 0.0028, 4, s_biome);
            let chan = fbm2(wx * 0.0016, wy * 0.0016, 3, s_biome ^ 0x991).powf(1.2);
            let fg_pool = 1.0 - smoothstep(12.0, 62.0, (wx + 125.0).hypot(wy + 150.0));
            ((f * 0.45 + chan * 0.55) * (1.0 - fg_pool * 0.52)) * profile.relief_m
        }
        WwfBiome::MontaneGrassland => {
            let p = Vec3::new(wx * 0.0015, wy * 0.0015, 10.1);
            let r = ridged_fbm(p, 5, s_biome);
            let f = fbm2(wx * 0.0022, wy * 0.0022, 4, s_biome ^ 0xA10);
            let diag = smoothstep(-1.1, 1.1, -nx * 0.78 + ny * 0.25) * 0.56;
            (r * 0.44 + f * 0.22 + diag * 0.58) * profile.relief_m
        }
        WwfBiome::Tundra => {
            let base = 0.56 + 0.18 * (fbm2(wx * 0.0022, wy * 0.0022, 4, s_biome) - 0.5) * 2.0;
            let lake_n = fbm2(wx * 0.0046, wy * 0.0040, 3, s_biome ^ 0xB11);
            let thaw_basin = smoothstep(0.57, 0.65, lake_n) * 0.62;
            (base - thaw_basin).clamp(0.0, 1.0) * profile.relief_m
        }
        WwfBiome::Mediterranean => {
            let p = Vec3::new(wx * 0.0020, wy * 0.0020, 12.1);
            let f = 0.5 + 0.5 * fbm3(p, 5, s_biome);
            let r = ridged_fbm(p * 1.15, 4, s_biome ^ 0xC12);
            let valley = smoothstep(0.06, 0.72, (nx - 0.12 * (ny * 2.4).sin()).abs()) * 0.52;
            let raw = (f * 0.44 + r * 0.34 + valley) * profile.relief_m;
            let step_h = 8.5;
            let terraced = (raw / step_h).floor() * step_h
                + smoothstep(0.18, 0.82, (raw / step_h).fract()) * step_h;
            lerp(raw, terraced, 0.22)
        }
        WwfBiome::Desert => {
            // `directed-games/directed-desert` two-scale wind-physics continuum erg!
            let erg_h = desert_erg
                .map(|erg| erg.sample_surface(wx, wy).0)
                .unwrap_or(0.0);
            match profile.desert_sub {
                DesertSubBiome::SaharaDunes => {
                    // Pure sweeping Kroy–Sauermann–Herrmann wind-sculpted erg + distant hazy escarpment!
                    let escarp = smoothstep(1.35, 2.35, ny)
                        * (18.0 + ridged_fbm(Vec3::new(wx * 0.0016, wy * 0.0016, 13.8), 4, s_biome ^ 0xE5CA) * 65.0);
                    erg_h + escarp
                }
                DesertSubBiome::OasisErg => {
                    // Wind-sculpted barchan/erg dunes cradling an authentic recessed palm oasis bowl + sweeping tall dune backdrop!
                    let hollow = 1.0 - smoothstep(0.04, 0.24, nx.hypot(ny + 0.18)) * 0.68;
                    let back_dune = smoothstep(-0.08, 0.35, ny)
                        * (14.0 + 10.0 * (wx * 0.018 + (wy * 0.014).sin()).sin().abs());
                    let escarp = smoothstep(1.15, 2.15, ny)
                        * (14.0 + ridged_fbm(Vec3::new(wx * 0.0018, wy * 0.0018, 13.7), 4, s_biome ^ 0xE5CB) * 58.0);
                    erg_h * hollow + back_dune + escarp
                }
                _ => {
                    // Cracked-clay & thin wind-drifted desert basin + broad bajada rising into layered sandstone mesas/mountains!
                    let floor = fbm2(wx * 0.0020, wy * 0.0020, 4, s_biome) * 3.2 + erg_h * 0.22;
                    let mt_mask = smoothstep(0.28, 1.05, ny);
                    let mt_ridge =
                        ridged_fbm(Vec3::new(wx * 0.0020, wy * 0.0020, 13.3), 5, s_biome ^ 0xD33);
                    // Layered desert mesa benches
                    let mt_raw = mt_mask * (10.0 + mt_ridge * profile.relief_m * 2.7);
                    let mesa = (mt_raw / 14.0).floor() * 14.0
                        + smoothstep(0.15, 0.85, (mt_raw / 14.0).fract()) * 14.0;
                    floor + lerp(mt_raw, mesa, 0.32)
                }
            }
        }
        WwfBiome::Mangroves => {
            let island_n = fbm2(wx * 0.0028, wy * 0.0028, 4, s_biome);
            let fine_n = fbm2(wx * 0.0075, wy * 0.0075, 3, s_biome ^ 0xE14);
            let pen = (1.0 - smoothstep(0.05, 0.28, (nx - 0.06 * (ny * 2.0).sin()).abs())) * 0.28;
            let raw = (island_n * 0.74 + fine_n * 0.26 + pen).clamp(0.0, 1.25);
            raw * profile.relief_m
        }
        WwfBiome::CoastalHeadland => {
            // Sweeping dry-grass foreground headland with rolling coastal hills, craggy basalt
            // sea cliffs plunging into a foaming rocky cove, and a misty ridged cape on the left horizon.
            let smin = |a: f32, b: f32, k: f32| -> f32 {
                let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
                lerp(b, a, h) - k * h * (1.0 - h)
            };
            let seabed = 2.0 + fbm2(wx * 0.0020, wy * 0.0020, 2, s_biome ^ 0x5EA1) * 4.5;
            let w1x = (fbm2(wx * 0.0022 + 3.1, wy * 0.0022 - 1.7, 3, s_biome ^ 0xC0A1) - 0.5) * 145.0;
            let w1y = (fbm2(wx * 0.0022 - 5.2, wy * 0.0022 + 2.9, 3, s_biome ^ 0xC0A3) - 0.5) * 145.0;
            let w2x = (fbm2(wx * 0.011 + 1.3, wy * 0.011 - 2.7, 2, s_biome ^ 0xC0A2) - 0.5) * 34.0;
            let w2y = (fbm2(wx * 0.011 - 3.9, wy * 0.011 + 1.1, 2, s_biome ^ 0xC0A4) - 0.5) * 34.0;
            let cx = wx + w1x + w2x;
            let cy = wy + w1y + w2y;

            // Smooth-unioned headland massif + forward rocky promontory (no hard ellipse seam).
            let d_main = ((cx + 310.0) / 420.0).hypot((cy + 340.0) / 420.0);
            let d_point = ((cx - 10.0) / 170.0).hypot((cy + 30.0) / 185.0);
            let d_head = smin(d_main, d_point, 0.30);

            let shoal = (1.0 - smoothstep(0.92, 1.42, d_head)) * 18.2;
            let cliff_wall = 1.0 - smoothstep(0.84, 1.04, d_head);
            let slope_roll = 1.0 - smoothstep(0.16, 0.96, d_head);
            let head_h = if cliff_wall > 1e-4 || slope_roll > 1e-4 {
                let hill_ridge = ridged_fbm(
                    Vec3::new(wx * 0.0026, wy * 0.0026, 2.3),
                    4,
                    s_biome ^ 0x67A5,
                );
                let turf_undul = fbm2(wx * 0.0075, wy * 0.0075, 3, s_biome ^ 0x67A6);
                let cliff_band = smoothstep(0.76, 0.95, d_head) * (1.0 - smoothstep(0.95, 1.12, d_head));
                let crags = if cliff_band > 1e-3 {
                    (ridged_fbm(Vec3::new(wx * 0.022, wy * 0.022, 7.1), 3, s_biome ^ 0xC4A6) - 0.30)
                        .max(0.0)
                        * cliff_band
                        * 16.0
                } else {
                    0.0
                };
                cliff_wall * (19.0 + turf_undul * 10.0)
                    + slope_roll * (16.0 + hill_ridge * 46.0)
                    + crags
            } else {
                0.0
            };

            // Distant ridged coastal cape across the left horizon (~1.0–1.7 km away).
            let d_cape = ((cx + 660.0) / 560.0).hypot((cy - 1060.0) / 290.0);
            let cape_shoal = (1.0 - smoothstep(0.94, 1.28, d_cape)) * 16.0;
            let cape_wall = 1.0 - smoothstep(0.76, 1.05, d_cape);
            let cape_h = if cape_wall > 1e-4 {
                let cape_ridge = ridged_fbm(
                    Vec3::new(wx * 0.0024, wy * 0.0024, 4.7),
                    4,
                    s_biome ^ 0xCA9E,
                );
                let cape_roll = 1.0 - smoothstep(0.0, 0.94, d_cape);
                cape_wall * 16.0 + cape_roll * (18.0 + cape_ridge * 64.0)
            } else {
                0.0
            };

            seabed + shoal.max(cape_shoal) + head_h.max(cape_h)
        }
    }
}

#[inline]
fn eval_biome_graded_height(
    profile: &BiomeProfile,
    desert_erg: Option<&DirectedDesertErg>,
    highway: &BiomeHighway,
    water_z: Option<f32>,
    wx: f32,
    wy: f32,
    seed: u64,
) -> f32 {
    let base = eval_biome_base_height(profile, desert_erg, wx, wy, seed);
    if !highway.enabled {
        return base;
    }
    let d = highway.lateral_dist_m(wx, wy);
    let inner = highway.half_width_m + highway.shoulder_width_m;
    let outer = inner + 14.0;
    if d >= outer {
        return base;
    }
    let cx = highway.centerline_x(wy);
    let rz_raw = (eval_biome_base_height(profile, desert_erg, cx, wy - 12.0, seed)
        + 2.0 * eval_biome_base_height(profile, desert_erg, cx, wy, seed)
        + eval_biome_base_height(profile, desert_erg, cx, wy + 12.0, seed))
        * 0.25;
    let rz = if highway.is_causeway {
        if let Some(wl) = water_z {
            rz_raw.max(wl + 1.45)
        } else {
            rz_raw
        }
    } else {
        rz_raw
    };
    let t = 1.0 - smoothstep(inner, outer, d);
    lerp(base, rz, t)
}

pub fn generate_biome_heightfield(
    profile: &BiomeProfile,
    desert_erg: Option<&DirectedDesertErg>,
    highway: &BiomeHighway,
    grid_size: usize,
    seed: u64,
) -> (HeightField, Option<f32>) {
    let n = grid_size.clamp(49, 257);
    let cell = profile.world_size_m / (n - 1) as f32;
    let half = profile.world_size_m * 0.5;
    let mut hf = HeightField::new(n, n, cell, seed);
    hf.origin_xy = [-half, -half];

    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for y in 0..n {
        let wy = hf.origin_xy[1] + y as f32 * cell;
        for x in 0..n {
            let wx = hf.origin_xy[0] + x as f32 * cell;
            let h = eval_biome_base_height(profile, desert_erg, wx, wy, seed);
            min_z = min_z.min(h);
            max_z = max_z.max(h);
            hf.set(x, y, h);
        }
    }
    let relief = (max_z - min_z).max(1.0);
    let water_z = profile.water_level_norm.map(|wn| min_z + wn * relief);

    if highway.enabled {
        for y in 0..n {
            let wy = hf.origin_xy[1] + y as f32 * cell;
            for x in 0..n {
                let wx = hf.origin_xy[0] + x as f32 * cell;
                let h = eval_biome_graded_height(profile, desert_erg, highway, water_z, wx, wy, seed);
                hf.set(x, y, h);
            }
        }
    }

    (hf, water_z)
}

// ─────────────────────────────────────────────────────────────────────────────
// Two-Scale Aerial Volumetric-Relief Canopy Evaluator (Emergent + Mid-Canopy!)
// ─────────────────────────────────────────────────────────────────────────────

#[inline]
fn eval_aerial_canopy_relief(
    profile: &BiomeProfile,
    highway: &BiomeHighway,
    weather: &WorldWeather,
    wx: f32,
    wy: f32,
    wz: f32,
    slope_deg: f32,
    water_z: Option<f32>,
    seed: u64,
) -> (f32, [f32; 3], f32, [f32; 2]) {
    if profile.species.is_empty() {
        return (0.0, [0.0; 3], 0.0, [0.0, 0.0]);
    }
    if highway.enabled && highway.clearance_dist_m(wx, wy) < 2.2 {
        return (0.0, [0.0; 3], 0.0, [0.0, 0.0]);
    }
    if let Some(wl) = water_z {
        let min_above = if profile.biome == WwfBiome::Mangroves {
            -0.05
        } else if profile.biome == WwfBiome::FloodedGrassland {
            0.05
        } else {
            0.65
        };
        if wz < wl + min_above {
            return (0.0, [0.0; 3], 0.0, [0.0, 0.0]);
        }
    }

    let woody = sample_sub_biome_woody_mask(wx, wy, profile.world_size_m, profile.clearing_freq, seed);

    let (cell_m, base_h, radius_frac, is_conifer, density_bias, col_a, col_b) = match profile.biome {
        WwfBiome::TropicalMoist => (
            13.0,
            26.0,
            0.84,
            false,
            1.0,
            [0.19, 0.44, 0.08],
            [0.44, 0.68, 0.14],
        ),
        WwfBiome::TropicalDry => (
            10.5,
            10.5,
            0.52,
            false,
            0.70,
            [0.24, 0.41, 0.12],
            [0.40, 0.53, 0.17],
        ),
        WwfBiome::TropicalConifer => (
            9.5,
            18.5,
            0.68,
            true,
            0.88,
            [0.13, 0.27, 0.11],
            [0.26, 0.41, 0.15],
        ),
        WwfBiome::TemperateBroadleaf => (
            11.0,
            22.0,
            0.82,
            false,
            0.99,
            [0.42, 0.64, 0.12],
            [0.66, 0.80, 0.19],
        ),
        WwfBiome::TemperateConifer => (
            9.0,
            22.0,
            0.68,
            true,
            0.95,
            [0.10, 0.21, 0.10],
            [0.22, 0.34, 0.13],
        ),
        WwfBiome::BorealTaiga => (
            8.0,
            19.0,
            0.68,
            true,
            0.94,
            [0.13, 0.23, 0.11],
            [0.24, 0.34, 0.15],
        ),
        WwfBiome::Savanna => {
            let river_n = (fbm2(wx * 0.0045, wy * 0.0045, 3, seed ^ 0x771) - 0.5).abs();
            let strip = 1.0 - smoothstep(0.02, 0.08, river_n);
            (
                14.0,
                7.5,
                0.28 + strip * 0.34,
                false,
                0.22 + strip * 0.65,
                [0.22, 0.26, 0.12],
                [0.32, 0.36, 0.16],
            )
        }
        WwfBiome::TemperateGrassland => (
            11.0,
            11.0,
            0.56,
            false,
            0.85,
            [0.24, 0.38, 0.14],
            [0.34, 0.46, 0.18],
        ),
        WwfBiome::FloodedGrassland => (
            9.0,
            8.5,
            0.54,
            false,
            0.78,
            [0.18, 0.35, 0.12],
            [0.32, 0.48, 0.17],
        ),
        WwfBiome::MontaneGrassland | WwfBiome::Tundra | WwfBiome::CoastalHeadland => {
            return (0.0, [0.0; 3], 0.0, [0.0, 0.0]);
        }
        WwfBiome::Mediterranean => (
            7.6,
            6.8,
            0.50,
            false,
            0.85,
            [0.18, 0.29, 0.11],
            [0.31, 0.42, 0.15],
        ),
        WwfBiome::Desert => match profile.desert_sub {
            DesertSubBiome::SaharaDunes => return (0.0, [0.0; 3], 0.0, [0.0, 0.0]),
            DesertSubBiome::OasisErg => (
                9.0,
                11.0,
                0.38,
                false,
                0.36,
                [0.19, 0.37, 0.12],
                [0.32, 0.48, 0.17],
            ),
            _ => (
                6.2,
                1.7,
                0.30,
                false,
                0.50,
                [0.26, 0.34, 0.17],
                [0.36, 0.44, 0.21],
            ),
        },
        WwfBiome::Mangroves => (
            8.6,
            13.5,
            0.76,
            false,
            0.98,
            [0.17, 0.38, 0.11],
            [0.32, 0.53, 0.16],
        ),
    };

    let slope_fade = 1.0 - smoothstep(32.0, 48.0, slope_deg);
    let clearing_mask = smoothstep(
        (profile.clearing_threshold - 0.05).max(0.0),
        (profile.clearing_threshold + 0.07).min(1.0),
        woody,
    );
    let presence = clearing_mask * slope_fade * density_bias;
    if presence < 0.02 {
        return (0.0, [0.0; 3], 0.0, [0.0, 0.0]);
    }

    // 2-scale nested canopy (emergent giants + mid-layer dense crowns) eliminates uniform polka-dot grids!
    let (d1, cid1, dx1, dy1) = voronoi_crown(wx / cell_m, wy / cell_m, seed ^ 0xCA10_9911);
    let (d2, cid2, dx2, dy2) =
        voronoi_crown(wx / (cell_m * 0.56) + 7.3, wy / (cell_m * 0.56) - 4.1, seed ^ 0xCA20_5512);
    let leaf_n = fbm2(wx * 0.55, wy * 0.55, 3, seed ^ 0x1EAF);

    let mut best_h = 0.0f32;
    let mut best_mask = 0.0f32;
    let mut best_cid = 0.5f32;
    let mut best_nxy = [0.0f32; 2];

    for &(d, cid, dx, dy, h_mul, r_mul) in &[
        (d1, cid1, dx1, dy1, 1.05f32, 1.0f32),
        (d2, cid2, dx2, dy2, 0.72f32, 0.88f32),
    ] {
        if cid > presence {
            continue;
        }
        let rad = radius_frac * r_mul * (0.72 + 0.46 * hash21(cid * 97.0, wy * 0.05, seed));
        if d >= rad {
            continue;
        }
        let u = (d / rad).clamp(0.0, 1.0);
        let prof = if is_conifer {
            (1.0 - u).powf(0.75) * (0.76 + 0.46 * leaf_n)
        } else {
            (1.0 - u * u).sqrt() * (0.74 + 0.48 * leaf_n)
        };
        let h_m = base_h * h_mul * (0.64 + 0.58 * cid) * prof;
        if h_m > best_h {
            best_h = h_m;
            best_mask = smoothstep(rad, rad * 0.58, d);
            best_cid = cid;
            let n_scale = if is_conifer { 1.45 } else { 1.08 };
            best_nxy = [(dx / rad) * n_scale, (dy / rad) * n_scale];
        }
    }

    if best_mask < 0.01 {
        return (0.0, [0.0; 3], 0.0, [0.0, 0.0]);
    }
    let prof_norm = (best_h / base_h.max(1.0)).clamp(0.0, 1.0);
    let mut rgb = lerp3(col_a, col_b, (best_cid * 0.62 + leaf_n * 0.58).clamp(0.0, 1.0));
    let crevice_ao = (0.38 + 0.62 * prof_norm).clamp(0.30, 1.0);
    for c in 0..3 {
        rgb[c] *= crevice_ao;
    }
    if weather.snow_load > 0.12 && is_conifer && prof_norm > 0.25 {
        let sn = (weather.snow_load * prof_norm * (0.55 + 0.55 * leaf_n)).clamp(0.0, 0.94);
        rgb = lerp3(rgb, [0.93, 0.96, 0.99], sn);
    }
    (best_h, rgb, best_mask, best_nxy)
}

// ─────────────────────────────────────────────────────────────────────────────
// Coherent Biome Ground, Road & `directed-desert` Sand Material Evaluator
// ─────────────────────────────────────────────────────────────────────────────

/// Evaluated textured PBR biome ground/cliff/road/snow surface sample.
#[derive(Debug, Clone, Copy)]
struct BiomeSurfaceSample {
    albedo_srgb: [f32; 3],
    normal_world: Vec3,
    roughness: f32,
    micro_ao: f32,
    snow_amt: f32,
    glint_mask: f32,
    brink_plume: f32,
}

/// Map each WWF biome to its primary ground and cliff PBR slots plus chromatic transfer strengths.
#[inline]
const fn biome_pbr_slots(biome: WwfBiome) -> (PbrMaterialSlot, PbrMaterialSlot, f32, f32) {
    match biome {
        WwfBiome::CoastalHeadland => (
            PbrMaterialSlot::CoastalDryGrass,
            PbrMaterialSlot::AlpineGranite,
            0.55,
            0.86,
        ),
        WwfBiome::TemperateGrassland | WwfBiome::MontaneGrassland | WwfBiome::FloodedGrassland => (
            PbrMaterialSlot::MeadowGrass,
            PbrMaterialSlot::AlpineGranite,
            0.50,
            0.38,
        ),
        WwfBiome::Savanna | WwfBiome::Mediterranean | WwfBiome::Tundra => (
            PbrMaterialSlot::CoastalDryGrass,
            PbrMaterialSlot::AlpineGranite,
            0.55,
            0.40,
        ),
        WwfBiome::Desert => (
            PbrMaterialSlot::DesertSand,
            PbrMaterialSlot::AlpineGranite,
            0.68,
            0.42,
        ),
        WwfBiome::TemperateBroadleaf
        | WwfBiome::TemperateConifer
        | WwfBiome::BorealTaiga
        | WwfBiome::TropicalMoist
        | WwfBiome::TropicalDry
        | WwfBiome::TropicalConifer
        | WwfBiome::Mangroves => (
            PbrMaterialSlot::ForestFloor,
            PbrMaterialSlot::AlpineGranite,
            0.52,
            0.38,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_biome_surface_rgb_rough(
    profile: &BiomeProfile,
    desert_erg: Option<&DirectedDesertErg>,
    highway: &BiomeHighway,
    weather: &WorldWeather,
    pbr: &PbrMaterialLibrary,
    wx: f32,
    wy: f32,
    wz: f32,
    world_normal: Vec3,
    dist_m: f32,
    footprint_m: f32,
    slope_rad: f32,
    water_z: Option<f32>,
    height_norm: f32,
    seed: u64,
) -> BiomeSurfaceSample {
    let wn = world_normal.normalize_or(Vec3::Z);

    // 1. Paved 2-lane asphalt highway + crisp white/yellow lane markings + zero-bleed gravel shoulder
    if highway.enabled {
        let d = highway.lateral_dist_m(wx, wy);
        let hw = highway.half_width_m;
        let sw = highway.shoulder_width_m;
        if d <= hw + sw {
            let road_fade = 1.0 - smoothstep(12.0, 85.0, dist_m);
            if d <= hw {
                let asphalt_set = pbr.get(PbrMaterialSlot::AsphaltRoad);
                let mut s = asphalt_set.sample_triplanar(wx, wy, wz, wn, footprint_m);
                // Keep sunlit weathered aggregate tone readable (never glossy dark plastic)
                s.albedo_lin = tint_pbr_albedo(
                    s.albedo_lin,
                    asphalt_set.mean_albedo_lin(),
                    albedo_to_linear([0.46, 0.46, 0.47]),
                    0.32,
                );
                let mut col = s.albedo_srgb();
                let lane_d = (d - hw * 0.48).abs();
                let wear = (1.0 - smoothstep(0.15, 0.95, lane_d)) * 0.055;
                for c in &mut col {
                    *c = (*c - wear).clamp(0.02, 0.98);
                }
                // Anti-aliased solid white edge stripes
                let edge_w = (0.16 + dist_m * 0.0018).min(0.45);
                let edge_t = 1.0 - smoothstep(edge_w * 0.6, edge_w, (d - (hw - 0.36)).abs());
                col = lerp3(col, [0.91, 0.91, 0.89], edge_t);
                // Anti-aliased dashed centerline
                let c_w = (0.14 + dist_m * 0.0014).min(0.38);
                let dash = (wy * 0.13).rem_euclid(1.0);
                if dash < 0.44 {
                    let c_t = 1.0 - smoothstep(c_w * 0.55, c_w, d);
                    let line_c = if highway.yellow_centerline {
                        [0.92, 0.78, 0.26]
                    } else {
                        [0.91, 0.91, 0.89]
                    };
                    col = lerp3(col, line_c, c_t);
                }
                let wet_dark = 1.0 - weather.wetness * 0.36;
                for c in &mut col {
                    *c *= wet_dark;
                }
                return BiomeSurfaceSample {
                    albedo_srgb: col,
                    normal_world: s.normal_world,
                    roughness: lerp(s.roughness.clamp(0.60, 0.94), 0.20, weather.wetness),
                    micro_ao: s.ao,
                    snow_amt: 0.0,
                    glint_mask: 0.0,
                    brink_plume: 0.0,
                };
            } else {
                let sh_t = ((d - hw) / sw.max(0.1)).clamp(0.0, 1.0);
                let curb = (1.0 - smoothstep(0.0, 0.34, d - hw)) * road_fade;
                let gravel_set = pbr.get(PbrMaterialSlot::BasaltCliff);
                let mut s = gravel_set.sample_triplanar(wx, wy, wz, wn, footprint_m);
                let target_sh = lerp3(
                    [0.66, 0.62, 0.54],
                    profile.ground_clearing_rgb,
                    smoothstep(0.55, 1.0, sh_t) * 0.52,
                );
                s.albedo_lin = tint_pbr_albedo(
                    s.albedo_lin,
                    gravel_set.mean_albedo_lin(),
                    albedo_to_linear(target_sh),
                    0.78,
                );
                let mut col = s.albedo_srgb();
                // Crisp weathered stone/concrete curb edge & dark drainage seam right beside asphalt
                col = lerp3(col, [0.76, 0.74, 0.70], curb * 0.42);
                let seam = (1.0 - smoothstep(0.02, 0.12, (d - hw - 0.06).abs())) * road_fade;
                for c in &mut col {
                    *c *= 1.0 - seam * 0.24;
                }
                return BiomeSurfaceSample {
                    albedo_srgb: col,
                    normal_world: s.normal_world,
                    roughness: s.roughness.clamp(0.75, 0.96),
                    micro_ao: s.ao,
                    snow_amt: 0.0,
                    glint_mask: 0.0,
                    brink_plume: 0.0,
                };
            }
        }
    }

    // 2. `directed-desert` Dedicated Physical Sand + Clay Pan + Glints + Brink Plume + Scanned Sand PBR
    if profile.biome == WwfBiome::Desert {
        let (_, sand_depth, slip_face, ripple_mask, brink_plume) = desert_erg
            .map(|erg| erg.sample_surface(wx, wy))
            .unwrap_or((0.0, 1.0, 0.0, 0.8, 0.0));
        let wind_xy = desert_erg.map(|e| e.wind_dir_xy).unwrap_or([0.34, 0.94]);
        let eff_depth = match profile.desert_sub {
            DesertSubBiome::SaharaDunes => sand_depth.max(2.0),
            DesertSubBiome::OasisErg => sand_depth.max(0.55),
            _ => (sand_depth * 0.14).clamp(0.0, 0.55), // exposes cracked clay/alkali/red-rock pan!
        };
        let (mut macro_col, nxy, glint, _bare) = eval_directed_desert_sand_optics(
            profile.ground_primary_rgb,
            profile.ground_secondary_rgb,
            wx,
            wy,
            dist_m,
            eff_depth,
            slip_face,
            ripple_mask,
            wind_xy,
            seed,
        );
        // Pale sandy wash ribbons in Scrub / Gypsum / RedOutback
        if !matches!(
            profile.desert_sub,
            DesertSubBiome::SaharaDunes | DesertSubBiome::OasisErg
        ) {
            let wash = smoothstep(0.58, 0.74, fbm2(wx * 0.008, wy * 0.018, 3, seed ^ 0x5A1D));
            macro_col = lerp3(macro_col, profile.ground_clearing_rgb, wash * 0.52);
        }

        let sand_set = pbr.get(PbrMaterialSlot::DesertSand);
        let mut sand_s = sand_set.sample_triplanar(wx, wy, wz, wn, footprint_m);
        sand_s.albedo_lin = tint_pbr_albedo(
            sand_s.albedo_lin,
            sand_set.mean_albedo_lin(),
            albedo_to_linear(macro_col),
            0.74,
        );
        sand_s.normal_world =
            (sand_s.normal_world + Vec3::new(nxy[0], nxy[1], 0.0)).normalize_or(wn);

        let rock_t = smoothstep(32.0, 50.0, slope_rad.to_degrees());
        let surf = if rock_t > 0.005 {
            let rock_set = pbr.get(PbrMaterialSlot::AlpineGranite);
            let mut rock_s = rock_set.sample_triplanar(wx, wy, wz, wn, footprint_m);
            rock_s.albedo_lin = tint_pbr_albedo(
                rock_s.albedo_lin,
                rock_set.mean_albedo_lin(),
                albedo_to_linear(profile.ground_rock_rgb),
                0.42,
            );
            height_lerp_pbr(sand_s, rock_s, rock_t * 0.85, 0.20)
        } else {
            sand_s
        };

        return BiomeSurfaceSample {
            albedo_srgb: surf.albedo_srgb(),
            normal_world: surf.normal_world,
            roughness: surf.roughness.clamp(0.68, 0.94),
            micro_ao: surf.ao,
            snow_amt: 0.0,
            glint_mask: glint * (1.0 - rock_t),
            brink_plume,
        };
    }

    // 3. Natural non-desert biomes: macro biome color grading + scanned PBR triplanar + height-lerp
    let woody = sample_sub_biome_woody_mask(wx, wy, profile.world_size_m, profile.clearing_freq, seed);
    let n_macro = fbm2(wx * 0.012, wy * 0.012, 4, seed ^ 0x600D);
    let n_med = fbm2(wx * 0.058, wy * 0.058, 3, seed ^ 0x600E);

    let mut col = lerp3(profile.ground_primary_rgb, profile.ground_secondary_rgb, n_macro);

    let clearing_t = 1.0 - smoothstep(
        (profile.clearing_threshold - 0.08).max(0.0),
        (profile.clearing_threshold + 0.08).min(1.0),
        woody,
    );
    col = lerp3(col, profile.ground_clearing_rgb, clearing_t * 0.88);

    match profile.biome {
        WwfBiome::Mediterranean => {
            let pink = smoothstep(0.54, 0.80, n_macro);
            col = lerp3(col, [0.84, 0.76, 0.65], pink * 0.48);
        }
        WwfBiome::TemperateBroadleaf => {
            let litter = smoothstep(0.22, 0.78, n_med * 0.65 + n_macro * 0.35);
            col = lerp3([0.32, 0.21, 0.07], [0.56, 0.39, 0.13], litter);
        }
        WwfBiome::BorealTaiga | WwfBiome::TemperateConifer => {
            if let Some(wl) = water_z {
                let bog = 1.0 - smoothstep(0.2, 2.8, (wz - wl).max(0.0));
                col = lerp3(col, [0.46, 0.52, 0.21], bog * 0.78);
            }
            if profile.biome == WwfBiome::BorealTaiga {
                col = lerp3(col, [0.48, 0.54, 0.22], clearing_t * 0.55);
            }
        }
        WwfBiome::TemperateGrassland => {
            col = lerp3(col, [0.62, 0.60, 0.26], smoothstep(0.38, 0.74, n_med) * 0.52);
        }
        WwfBiome::Mangroves => {
            if let Some(wl) = water_z {
                let bank = 1.0 - smoothstep(0.0, 1.1, (wz - wl).max(0.0));
                col = lerp3(col, [0.48, 0.46, 0.31], bank * 0.65);
            }
        }
        WwfBiome::CoastalHeadland => {
            // Wind-cured golden-ochre coastal headland patches + sheltered emerald-olive turf hollows
            col = lerp3(col, [0.70, 0.58, 0.26], smoothstep(0.38, 0.72, n_med) * 0.58);
            col = lerp3(col, [0.22, 0.34, 0.12], smoothstep(0.46, 0.78, 1.0 - n_macro) * 0.62);
        }
        _ => {}
    }

    let slope_deg = slope_rad.to_degrees();
    let rock_t = if profile.biome == WwfBiome::CoastalHeadland {
        // Expose fractured dark basalt ledges along cliff brows (15°..32°) and near sea spray
        let sea_cliff = water_z
            .map(|wl| (1.0 - smoothstep(4.0, 18.0, (wz - wl).max(0.0))) * 0.55)
            .unwrap_or(0.0);
        (smoothstep(15.0, 32.0, slope_deg) + sea_cliff * smoothstep(8.0, 22.0, slope_deg))
            .clamp(0.0, 1.0)
    } else {
        smoothstep(26.0, 46.0, slope_deg)
    };
    let rock_col = if profile.biome == WwfBiome::CoastalHeadland {
        // Cool dark coastal basalt/slate strata with weathered pale grey-lichen & quartz seams
        let strata = fbm2(wx * 0.045, wz * 0.18, 3, seed ^ 0x57AA);
        lerp3([0.16, 0.18, 0.21], [0.35, 0.36, 0.35], smoothstep(0.45, 0.80, strata) * 0.64)
    } else {
        profile.ground_rock_rgb
    };

    // Snow pack mask (Tundra olive-moss thaw patches OR WinterSnow alpine ridges & drifts)
    let mut snow_amt = 0.0f32;
    if profile.snow_cover > 0.05 {
        let thaw_n = fbm2(wx * 0.0044, wy * 0.0044, 4, seed ^ 0x510F);
        let thaw_d = fbm2(wx * 0.024, wy * 0.024, 2, seed ^ 0x510E);
        let mask = thaw_n * 0.80 + thaw_d * 0.20;
        let thresh = lerp(0.66, 0.34, profile.snow_cover);
        snow_amt = smoothstep(thresh - 0.035, thresh + 0.035, mask);
        let street_snow = 1.0 - smoothstep(28.0, 95.0, wx.hypot(wy + 165.0));
        snow_amt = snow_amt.max(street_snow);
    }
    if weather.snow_load > 0.05 {
        let elev_snow = smoothstep(0.38, 0.62, height_norm + (n_macro - 0.5) * 0.16);
        let drift_snow = smoothstep(0.42, 0.58, n_macro) * weather.snow_load;
        let slope_shed = 1.0 - smoothstep(34.0, 52.0, slope_deg);
        snow_amt = snow_amt.max(
            (elev_snow.max(drift_snow * 0.90) * weather.snow_load * slope_shed).clamp(0.0, 1.0),
        );
        let ridge_snow = 1.0 - smoothstep(26.0, 95.0, (wx + 44.0).hypot(wy + 315.0));
        snow_amt = snow_amt.max(ridge_snow * weather.snow_load);
    }

    let (base_ground_slot, rock_slot, ground_tint_s, rock_tint_s) = biome_pbr_slots(profile.biome);
    // Smooth clearing blend weight between ForestFloor understory and MeadowGrass open clearings
    let meadow_blend = if base_ground_slot == PbrMaterialSlot::ForestFloor {
        smoothstep(0.36, 0.68, clearing_t)
    } else {
        0.0
    };

    // Sample only active layers so flat meadows and sheer cliff walls stay fast
    let mut surf = if snow_amt >= 0.995 {
        pbr.get(PbrMaterialSlot::SnowPack)
            .sample_triplanar(wx, wy, wz, wn, footprint_m)
    } else {
        let ground_s = if rock_t < 0.995 {
            let target_lin = albedo_to_linear(col);
            let g = if meadow_blend >= 0.99 {
                let m_set = pbr.get(PbrMaterialSlot::MeadowGrass);
                let mut m = m_set.sample_triplanar(wx, wy, wz, wn, footprint_m);
                m.albedo_lin = tint_pbr_albedo(m.albedo_lin, m_set.mean_albedo_lin(), target_lin, ground_tint_s);
                m
            } else if meadow_blend <= 0.01 {
                let g_set = pbr.get(base_ground_slot);
                let mut f = g_set.sample_triplanar(wx, wy, wz, wn, footprint_m);
                f.albedo_lin = tint_pbr_albedo(f.albedo_lin, g_set.mean_albedo_lin(), target_lin, ground_tint_s);
                f
            } else {
                let g_set = pbr.get(base_ground_slot);
                let mut f = g_set.sample_triplanar(wx, wy, wz, wn, footprint_m);
                f.albedo_lin = tint_pbr_albedo(f.albedo_lin, g_set.mean_albedo_lin(), target_lin, ground_tint_s);
                let m_set = pbr.get(PbrMaterialSlot::MeadowGrass);
                let mut m = m_set.sample_triplanar(wx, wy, wz, wn, footprint_m);
                m.albedo_lin = tint_pbr_albedo(m.albedo_lin, m_set.mean_albedo_lin(), target_lin, ground_tint_s);
                height_lerp_pbr(f, m, meadow_blend, 0.18)
            };
            Some(g)
        } else {
            None
        };
        let rock_s = if rock_t > 0.005 {
            let r_set = pbr.get(rock_slot);
            let mut r = r_set.sample_triplanar(wx, wy, wz, wn, footprint_m);
            r.albedo_lin = tint_pbr_albedo(
                r.albedo_lin,
                r_set.mean_albedo_lin(),
                albedo_to_linear(rock_col),
                rock_tint_s,
            );
            Some(r)
        } else {
            None
        };
        let rock_contrast = if profile.biome == WwfBiome::CoastalHeadland {
            0.14
        } else {
            0.20
        };
        match (ground_s, rock_s) {
            (Some(g), Some(r)) => height_lerp_pbr(g, r, rock_t, rock_contrast),
            (Some(g), None) => g,
            (None, Some(r)) => r,
            (None, None) => PbrSample {
                albedo_lin: albedo_to_linear(col),
                normal_world: wn,
                roughness: 0.86,
                ao: 1.0,
                height: 0.5,
            },
        }
    };

    // Coastal wet splash zone (darkened wet basalt & specular sheen 0..4 m above sea level)
    let splash_wet = if profile.biome == WwfBiome::CoastalHeadland {
        water_z
            .map(|wl| 1.0 - smoothstep(0.0, 4.0, (wz - wl).max(0.0)))
            .unwrap_or(0.0)
    } else {
        0.0
    };
    if splash_wet > 0.01 {
        surf.albedo_lin *= lerp(1.0, 0.36, splash_wet);
        surf.roughness = lerp(surf.roughness, 0.16, splash_wet * 0.92);
    }

    // Height-lerped scanned SnowPack overlay (collects in rock cracks & hollows first)
    if snow_amt > 0.01 && snow_amt < 0.995 {
        let snow_s = pbr
            .get(PbrMaterialSlot::SnowPack)
            .sample_triplanar(wx, wy, wz, wn, footprint_m);
        surf = height_lerp_pbr(surf, snow_s, snow_amt, 0.16);
    }

    // Weather rain/mist darkening + wet sheen in linear reflectance
    if weather.wetness > 0.01 {
        surf.albedo_lin *= 1.0 - weather.wetness * 0.30;
        surf.roughness = lerp(surf.roughness, 0.24, weather.wetness * 0.65);
    }

    BiomeSurfaceSample {
        albedo_srgb: surf.albedo_srgb(),
        normal_world: surf.normal_world,
        roughness: surf.roughness.clamp(0.14, 0.98),
        micro_ao: surf.ao.clamp(0.20, 1.0),
        snow_amt,
        glint_mask: 0.0,
        brink_plume: 0.0,
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Multi-Threaded Coherent Biome Terrain PBR Baker (for `.glb` & `jolteon`)
// ─────────────────────────────────────────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
pub fn bake_biome_terrain_pbr(
    profile: &BiomeProfile,
    desert_erg: Option<&DirectedDesertErg>,
    highway: &BiomeHighway,
    weather: &WorldWeather,
    hf: &HeightField,
    water_z: Option<f32>,
    tex_res: u32,
    seed: u64,
) -> PrebakedTerrainPbr {
    let pbr_materials = PbrMaterialLibrary::default_shared();
    bake_biome_terrain_pbr_with_materials(
        profile,
        desert_erg,
        highway,
        weather,
        hf,
        water_z,
        tex_res,
        seed,
        &pbr_materials,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn bake_biome_terrain_pbr_with_materials(
    profile: &BiomeProfile,
    desert_erg: Option<&DirectedDesertErg>,
    highway: &BiomeHighway,
    weather: &WorldWeather,
    hf: &HeightField,
    water_z: Option<f32>,
    tex_res: u32,
    seed: u64,
    pbr_materials: &PbrMaterialLibrary,
) -> PrebakedTerrainPbr {
    let res = (tex_res as usize).clamp(128, 2048);
    let mut albedo = vec![0u8; res * res * 4];
    let mut normal = vec![0u8; res * res * 4];
    let mut mr = vec![0u8; res * res * 4];
    let mut splat = vec![0u8; res * res * 4];

    let stats = hf.stats();
    let relief = stats.relief_m.max(1.0);
    let [world_w, world_h] = hf.world_size_m();
    let eps = (world_w / res as f32).max(0.5);
    let footprint_m = (world_w / res as f32).max(0.05);

    let eval_row = |py: usize, a_row: &mut [u8], n_row: &mut [u8], m_row: &mut [u8], s_row: &mut [u8]| {
        let v = py as f32 / (res - 1).max(1) as f32;
        let wy = hf.origin_xy[1] + v * world_h;
        for px in 0..res {
            let u = px as f32 / (res - 1).max(1) as f32;
            let wx = hf.origin_xy[0] + u * world_w;
            let wz = hf.sample_bilinear(wx, wy);
            let hx = (hf.sample_bilinear(wx + eps, wy) - hf.sample_bilinear(wx - eps, wy)) / (2.0 * eps);
            let hy = (hf.sample_bilinear(wx, wy + eps) - hf.sample_bilinear(wx, wy - eps)) / (2.0 * eps);
            let macro_n = Vec3::new(-hx, -hy, 1.0).normalize();
            let slope_rad = macro_n.z.clamp(0.0, 1.0).acos();
            let h_norm = ((wz - stats.min_z_m) / relief).clamp(0.0, 1.0);

            let surf = eval_biome_surface_rgb_rough(
                profile,
                desert_erg,
                highway,
                weather,
                pbr_materials,
                wx,
                wy,
                wz,
                macro_n,
                16.0,
                footprint_m,
                slope_rad,
                water_z,
                h_norm,
                seed,
            );
            let mut rgb = surf.albedo_srgb;
            let nrm = surf.normal_world;
            let rough = surf.roughness;
            let snow_amt = surf.snow_amt;
            let (_, crgb, cmask, _) = eval_aerial_canopy_relief(
                profile,
                highway,
                weather,
                wx,
                wy,
                wz,
                slope_rad.to_degrees(),
                water_z,
                seed,
            );
            if cmask > 0.05 {
                rgb = lerp3(rgb, crgb, cmask * 0.45);
            }

            let off = px * 4;
            a_row[off] = to_u8(rgb[0]);
            a_row[off + 1] = to_u8(rgb[1]);
            a_row[off + 2] = to_u8(rgb[2]);
            a_row[off + 3] = 255;

            n_row[off] = to_u8(nrm.x * 0.5 + 0.5);
            n_row[off + 1] = to_u8(nrm.y * 0.5 + 0.5);
            n_row[off + 2] = to_u8(nrm.z * 0.5 + 0.5);
            n_row[off + 3] = 255;

            m_row[off] = to_u8(surf.micro_ao);
            m_row[off + 1] = to_u8(rough);
            m_row[off + 2] = 0;
            m_row[off + 3] = 255;

            let rock_w = smoothstep(26.0, 46.0, slope_rad.to_degrees());
            let road_w = if highway.enabled && highway.lateral_dist_m(wx, wy) <= highway.half_width_m {
                1.0
            } else {
                0.0
            };
            s_row[off] = to_u8(rock_w);
            s_row[off + 1] = to_u8((1.0 - rock_w - snow_amt - road_w).clamp(0.0, 1.0));
            s_row[off + 2] = to_u8(road_w);
            s_row[off + 3] = to_u8(snow_amt);
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = std::thread::available_parallelism()
            .map(|p| p.get().clamp(1, 8))
            .unwrap_or(4);
        let chunk_rows = (res + threads - 1) / threads;
        let stride = res * 4;
        std::thread::scope(|sc| {
            let mut a_rest = albedo.as_mut_slice();
            let mut n_rest = normal.as_mut_slice();
            let mut m_rest = mr.as_mut_slice();
            let mut s_rest = splat.as_mut_slice();
            let mut y_start = 0usize;
            while y_start < res {
                let rows_here = chunk_rows.min(res - y_start);
                let bytes = rows_here * stride;
                let (ac, ar) = a_rest.split_at_mut(bytes);
                let (nc, nr) = n_rest.split_at_mut(bytes);
                let (mc, mr_rem) = m_rest.split_at_mut(bytes);
                let (sc_buf, sr) = s_rest.split_at_mut(bytes);
                a_rest = ar;
                n_rest = nr;
                m_rest = mr_rem;
                s_rest = sr;
                let ys = y_start;
                sc.spawn(move || {
                    for dy in 0..rows_here {
                        let lo = dy * stride;
                        let hi = lo + stride;
                        eval_row(
                            ys + dy,
                            &mut ac[lo..hi],
                            &mut nc[lo..hi],
                            &mut mc[lo..hi],
                            &mut sc_buf[lo..hi],
                        );
                    }
                });
                y_start += rows_here;
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        let stride = res * 4;
        for py in 0..res {
            let lo = py * stride;
            let hi = lo + stride;
            eval_row(
                py,
                &mut albedo[lo..hi],
                &mut normal[lo..hi],
                &mut mr[lo..hi],
                &mut splat[lo..hi],
            );
        }
    }

    let slug = profile.biome.slug();
    PrebakedTerrainPbr {
        albedo: TextureImage {
            name: format!("{slug}_albedo"),
            width: res as u32,
            height: res as u32,
            rgba: albedo,
        },
        normal: TextureImage {
            name: format!("{slug}_normal"),
            width: res as u32,
            height: res as u32,
            rgba: normal,
        },
        metallic_roughness: TextureImage {
            name: format!("{slug}_mr"),
            width: res as u32,
            height: res as u32,
            rgba: mr,
        },
        splat: TextureImage {
            name: format!("{slug}_splat"),
            width: res as u32,
            height: res as u32,
            rgba: splat,
        },
        normal_scale: 1.0,
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Composed 3D Biome World Builder
// ─────────────────────────────────────────────────────────────────────────────

pub fn build_composed_biome_world(name: &str, params: &BiomeWorldParams) -> GeneratedBiomeWorld {
    let profile = biome_profile(params.biome, params.desert_sub);
    let mut weather = WorldWeather::from_preset(params.weather_preset, params.seed);
    if params.biome == WwfBiome::Desert && params.weather_preset == WeatherPreset::Fair {
        match params.desert_sub {
            DesertSubBiome::SaharaDunes => {
                weather.cloud_cover = 0.08;
                weather.sun_elev_deg = 24.5; // luminous Sahara gold crests + crisp warm 34° slip-face shadows (Ref 6!)
                weather.sun_az_deg = 118.0;
                weather.haze = 0.7; // dry desert air: deep cobalt zenith
            }
            DesertSubBiome::OasisErg => {
                weather.cloud_cover = 0.14;
                weather.sun_elev_deg = 22.0; // casts long crisp 3D palm-frond shadows across wind-rippled tan dunes!
                weather.sun_az_deg = 222.0;
                weather.haze = 0.7;
            }
            DesertSubBiome::Gypsum | DesertSubBiome::RedOutback => {
                weather.cloud_cover = 0.16;
                weather.haze = 0.8;
            }
            DesertSubBiome::Scrub => {
                weather.cloud_cover = 0.52;
            }
        }
    }
    if params.biome == WwfBiome::MontaneGrassland && params.weather_preset == WeatherPreset::Fair {
        weather.cloud_cover = 0.06;
        weather.haze = 0.6; // thin, clean high-altitude air
    }
    if params.biome == WwfBiome::BorealTaiga && params.weather_preset == WeatherPreset::Cloudy {
        // Reference Image 2: low sun casting long spruce shadows across olive clearings under moody cumulus deck!
        weather.sun_elev_deg = 23.0;
        weather.sun_strength = 0.86;
        weather.ambient_strength = 0.54;
        weather.cloud_cover = 0.74;
        weather.cloud_ceiling = 0.28;
    }
    if params.biome == WwfBiome::CoastalHeadland && params.weather_preset == WeatherPreset::Fair {
        // Coastal dry-grass headland overlook: low sun over open ocean, layered fair clouds, brisk sea breeze.
        weather.sun_elev_deg = 16.0;
        weather.sun_az_deg = 70.0;
        weather.cloud_cover = 0.20;
        weather.mid_cloud_cover = 0.28;
        weather.high_cloud_cover = 0.55;
        weather.haze = 0.65;
        weather.wind_mps = 6.8;
    }
    if let Some(w) = params.wind_mps_override {
        weather.wind_mps = w.clamp(0.5, 25.0);
    }
    if let Some(sl) = params.snow_load_override {
        weather.snow_load = sl.clamp(0.0, 1.0);
    }
    if let Some(e) = params.sun_elev_override {
        weather.sun_elev_deg = e.clamp(-12.0, 89.0);
    }
    if let Some(a) = params.sun_az_override {
        weather.sun_az_deg = a.rem_euclid(360.0);
    }
    if let Some(c) = params.cloud_cover_override {
        weather.cloud_cover = c.clamp(0.0, 1.0);
    }
    if let Some(c) = params.mid_cover_override {
        weather.mid_cloud_cover = c.clamp(0.0, 1.0);
    }
    if let Some(c) = params.high_cover_override {
        weather.high_cloud_cover = c.clamp(0.0, 1.0);
    }
    if let Some(h) = params.haze_override {
        weather.haze = h.clamp(0.1, 12.0);
    }
    weather.time_s = params.time_s.max(0.0);
    // Re-meter exposure and re-derive the display palette from the physical sky after overrides.
    weather.refresh_physical_sky();
    let highway = BiomeHighway::for_profile(&profile, params.road_override);

    // Build real two-scale `directed-desert` Kroy–Sauermann–Herrmann wind-physics erg for Desert biomes!
    let desert_erg = if params.biome == WwfBiome::Desert {
        let (preset, sand_m, relief_sc, d_gain) = match params.desert_sub {
            DesertSubBiome::SaharaDunes => (DunePreset::Transverse, 8.5, 3.0, 1.45),
            DesertSubBiome::OasisErg => (DunePreset::Barchan, 5.2, 2.3, 1.15),
            _ => (DunePreset::Barchan, 1.8, 0.85, 0.45),
        };
        Some(generate_directed_desert_erg(
            preset,
            sand_m,
            68.0,
            relief_sc,
            d_gain,
            params.seed,
        ))
    } else {
        None
    };

    let (hf, water_z) = generate_biome_heightfield(
        &profile,
        desert_erg.as_ref(),
        &highway,
        params.grid_size,
        params.seed,
    );
    let geomorph = GeomorphSuite::compute(&hf);
    let (instances, eco_summary) = simulate_wwf_biome_scatter(
        &profile,
        &hf,
        &geomorph,
        params.density,
        10_000,
        params.seed,
        |wx, wy| highway.clearance_dist_m(wx, wy),
    );
    let pbr_materials = PbrMaterialLibrary::load_for_dir(params.pbr_dir.as_deref());
    let pbr = bake_biome_terrain_pbr_with_materials(
        &profile,
        desert_erg.as_ref(),
        &highway,
        &weather,
        &hf,
        water_z,
        params.tex_res,
        params.seed,
        &pbr_materials,
    );

    let mut world_mesh = hf.to_flora_mesh(
        name,
        Some(&geomorph.dinf.log_flow_area),
        Some(&geomorph.svf),
        params.biome == WwfBiome::Desert,
    );
    if let Some(mat) = world_mesh.materials.first_mut() {
        mat.base_color = [1.0, 1.0, 1.0, 1.0];
        mat.roughness = 0.88;
    }

    if let Some(wl) = water_z {
        let water_mat_idx = world_mesh.materials.len();
        let wc = lerp3(profile.water_shallow_rgb, profile.water_deep_rgb, 0.55);
        world_mesh.materials.push(MaterialSpec {
            name: format!("{name}_water"),
            base_color: [wc[0], wc[1], wc[2], 1.0],
            roughness: weather.water_roughness(),
            metallic: 0.12,
            alpha_mode: AlphaMode::Opaque,
            double_sided: true,
            texture_index: None,
        });
        let [ww, wh] = hf.world_size_m();
        let x0 = hf.origin_xy[0];
        let y0 = hf.origin_xy[1];
        let mut wprim = MeshPrimitive::new("water_plane", water_mat_idx, false);
        let wcol = [wc[0], wc[1], wc[2], 1.0];
        wprim.vertices = vec![
            Vertex::new(Vec3::new(x0, y0, wl), Vec3::Z, [0.0, 0.0], wcol, [0; 4], [1.0, 0.0, 0.0, 0.0]),
            Vertex::new(Vec3::new(x0 + ww, y0, wl), Vec3::Z, [1.0, 0.0], wcol, [0; 4], [1.0, 0.0, 0.0, 0.0]),
            Vertex::new(Vec3::new(x0 + ww, y0 + wh, wl), Vec3::Z, [1.0, 1.0], wcol, [0; 4], [1.0, 0.0, 0.0, 0.0]),
            Vertex::new(Vec3::new(x0, y0 + wh, wl), Vec3::Z, [0.0, 1.0], wcol, [0; 4], [1.0, 0.0, 0.0, 0.0]),
        ];
        wprim.indices = vec![0, 1, 2, 0, 2, 3];
        world_mesh.primitives.push(wprim);
    }

    // Stamp curated real 3D flora onto exported GLB for `jolteon` / Blender / Three.js
    let mut prototypes: Vec<(String, FloraMesh)> = Vec::new();
    for rule in profile
        .species
        .iter()
        .filter(|r| r.stratum == "canopy" || r.stratum == "subcanopy")
        .take(2)
    {
        if let Some(sp) = SpeciesPreset::parse(rule.species) {
            let mut tp = TreeParams::preset(sp, params.seed ^ 0xF104);
            tp.age = 0.72;
            tp.snow_load = weather.snow_load;
            if params.biome == WwfBiome::TemperateBroadleaf {
                tp.season = Season::Summer;
            }
            let gen = generate_flora(&tp);
            let raw_tris = gen.mesh.total_triangles();
            let stamped_mesh = if raw_tris > 4_500 {
                let ratio = (4_500.0 / raw_tris as f32).clamp(0.08, 0.95);
                rootcause_core::decimate_flora_mesh(&gen.mesh, ratio)
            } else {
                gen.mesh
            };
            prototypes.push((rule.species.to_string(), stamped_mesh));
        }
    }

    if !prototypes.is_empty() {
        let mut placed_3d = 0usize;
        let mut stamped_tris = 0usize;
        let max_3d_trees = 64usize;
        let max_stamped_tris = 240_000usize;
        let mut proto_mat_offsets: Vec<usize> = Vec::new();
        for (_, pm) in &prototypes {
            let off = world_mesh.materials.len();
            world_mesh.materials.extend(pm.materials.clone());
            proto_mat_offsets.push(off);
        }
        let mut merged_prims: Vec<MeshPrimitive> = Vec::new();
        let mut mat_to_prim: BTreeMap<(usize, bool), usize> = BTreeMap::new();

        // Prioritize trees along the canonical street overlook corridor (`y in [-0.30*ws .. +0.25*ws], |x| < 0.25*ws`)
        // first so inside-world Metal 3 `jolteon eval` / Blender / Three.js street cameras frame lush 3D flora!
        let mut woody_ordered: Vec<&EcoInstance> = instances
            .iter()
            .filter(|i| i.stratum == "canopy" || i.stratum == "subcanopy")
            .collect();
        let ws_f = profile.world_size_m;
        woody_ordered.sort_by(|a, b| {
            let in_view = |p: [f32; 3]| {
                p[0].abs() < ws_f * 0.22 && p[1] > -ws_f * 0.28 && p[1] < ws_f * 0.22
            };
            in_view(b.position_m).cmp(&in_view(a.position_m))
        });

        for inst in woody_ordered {
            if placed_3d >= max_3d_trees || stamped_tris >= max_stamped_tris {
                break;
            }
            if inst.position_m[0].abs() > profile.world_size_m * 0.34
                || inst.position_m[1].abs() > profile.world_size_m * 0.34
            {
                continue;
            }
            let Some((p_idx, (_, proto))) = prototypes
                .iter()
                .enumerate()
                .find(|(_, (s, _))| s == &inst.species)
            else {
                continue;
            };
            let proto_tris = proto.total_triangles();
            if placed_3d > 0 && stamped_tris + proto_tris > max_stamped_tris {
                continue;
            }
            stamped_tris += proto_tris;
            let mat_off = proto_mat_offsets[p_idx];
            let yaw = inst.yaw_deg.to_radians();
            let (sy, cy) = yaw.sin_cos();
            let paabb = proto.aabb();
            let proto_h = (paabb.max.z - paabb.min.z).max(1.0);
            let sc = (inst.height_m / proto_h).clamp(0.35, 2.4);
            let tx = inst.position_m[0];
            let ty = inst.position_m[1];
            let tz = inst.position_m[2] - paabb.min.z * sc;

            for prim in &proto.primitives {
                let m_idx = mat_off + prim.material_index;
                let key = (m_idx, prim.is_foliage);
                let out_idx = *mat_to_prim.entry(key).or_insert_with(|| {
                    let id = merged_prims.len();
                    merged_prims.push(MeshPrimitive::new(
                        format!("flora_mat_{m_idx}"),
                        m_idx,
                        prim.is_foliage,
                    ));
                    id
                });
                let dst = &mut merged_prims[out_idx];
                let v_base = dst.vertices.len() as u32;
                for v in &prim.vertices {
                    let p = v.position;
                    let n = v.normal;
                    let mut nv = *v;
                    nv.position = [
                        (p[0] * cy - p[1] * sy) * sc + tx,
                        (p[0] * sy + p[1] * cy) * sc + ty,
                        p[2] * sc + tz,
                    ];
                    nv.normal = [n[0] * cy - n[1] * sy, n[0] * sy + n[1] * cy, n[2]];
                    dst.vertices.push(nv);
                }
                for &idx in &prim.indices {
                    dst.indices.push(v_base + idx);
                }
            }
            placed_3d += 1;
        }
        world_mesh.primitives.extend(merged_prims);
    }

    let (rcsi_bytes, rcsi_species) = encode_rcsi_instances(&instances, 55.0, weather.snow_load);

    GeneratedBiomeWorld {
        profile,
        weather,
        highway,
        desert_erg,
        heightfield: hf,
        geomorph,
        instances,
        eco_summary,
        pbr,
        pbr_materials,
        mesh: world_mesh,
        rcsi_bytes,
        rcsi_species,
        water_z_m: water_z,
        seed: params.seed,
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Real 3D Orthographic Sun Shadow Map (Exact 3D Branch, Leaf & Frond Shadows!)
// ─────────────────────────────────────────────────────────────────────────────

struct SunShadowMap {
    size: usize,
    origin: Vec3,
    right: Vec3,
    up: Vec3,
    sun_dir: Vec3,
    half_extent_m: f32,
    depth: Vec<f32>,
}

impl SunShadowMap {
    fn new(center: Vec3, sun_dir: Vec3, half_extent_m: f32, size: usize) -> Self {
        let up_ref = if sun_dir.z.abs() > 0.96 { Vec3::Y } else { Vec3::Z };
        let right = up_ref.cross(sun_dir).normalize_or_zero();
        let up = sun_dir.cross(right).normalize_or_zero();
        Self {
            size,
            origin: center,
            right,
            up,
            sun_dir,
            half_extent_m,
            depth: vec![f32::NEG_INFINITY; size * size],
        }
    }

    #[inline]
    fn project(&self, p: Vec3) -> (f32, f32, f32) {
        let rel = p - self.origin;
        let u = (rel.dot(self.right) / self.half_extent_m * 0.5 + 0.5) * self.size as f32;
        let v = (rel.dot(self.up) / self.half_extent_m * 0.5 + 0.5) * self.size as f32;
        // Larger `z` = closer to the sun!
        let z = rel.dot(self.sun_dir);
        (u, v, z)
    }

    /// Rasterize a single 3D instanced `FloraMesh` prototype into the orthographic sun shadow map!
    fn rasterize_instance(
        &mut self,
        mesh: &FloraMesh,
        pos: Vec3,
        yaw_rad: f32,
        scale: f32,
        min_z_offset: f32,
    ) {
        let (sy, cy) = yaw_rad.sin_cos();
        let s_i = self.size as isize;
        let xform = |p: [f32; 3]| -> Vec3 {
            Vec3::new(
                (p[0] * cy - p[1] * sy) * scale + pos.x,
                (p[0] * sy + p[1] * cy) * scale + pos.y,
                (p[2] - min_z_offset) * scale + pos.z,
            )
        };
        for prim in &mesh.primitives {
            let mat = mesh.materials.get(prim.material_index);
            let tex = mat.and_then(|m| m.texture_index).and_then(|ti| mesh.textures.get(ti));
            let cutoff = match mat.map(|m| m.alpha_mode) {
                Some(AlphaMode::Mask { cutoff }) => cutoff,
                _ => 0.0,
            };
            let tris = prim.indices.len() / 3;
            for t in 0..tris {
                let v0 = &prim.vertices[prim.indices[t * 3] as usize];
                let v1 = &prim.vertices[prim.indices[t * 3 + 1] as usize];
                let v2 = &prim.vertices[prim.indices[t * 3 + 2] as usize];
                let (x0, y0, z0) = self.project(xform(v0.position));
                let (x1, y1, z1) = self.project(xform(v1.position));
                let (x2, y2, z2) = self.project(xform(v2.position));
                if !(x0.is_finite()
                    && y0.is_finite()
                    && x1.is_finite()
                    && y1.is_finite()
                    && x2.is_finite()
                    && y2.is_finite())
                {
                    continue;
                }
                let min_x = x0.min(x1).min(x2).floor().max(0.0) as isize;
                let max_x = x0.max(x1).max(x2).ceil().min((s_i - 1) as f32) as isize;
                let min_y = y0.min(y1).min(y2).floor().max(0.0) as isize;
                let max_y = y0.max(y1).max(y2).ceil().min((s_i - 1) as f32) as isize;
                if min_x > max_x || min_y > max_y {
                    continue;
                }
                let area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
                if area.abs() < 1e-4 {
                    continue;
                }
                let inv_a = 1.0 / area;
                for py in min_y..=max_y {
                    let fy = py as f32 + 0.5;
                    for px in min_x..=max_x {
                        let fx = px as f32 + 0.5;
                        let w0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * inv_a;
                        let w1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * inv_a;
                        let w2 = 1.0 - w0 - w1;
                        if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                            continue;
                        }
                        if cutoff > 0.0 {
                            if let Some(tex_img) = tex {
                                let u = v0.uv[0] * w0 + v1.uv[0] * w1 + v2.uv[0] * w2;
                                let v = v0.uv[1] * w0 + v1.uv[1] * w1 + v2.uv[1] * w2;
                                if tex_img.sample_rgba(u, v)[3] < cutoff {
                                    continue;
                                }
                            }
                        }
                        let z = z0 * w0 + z1 * w1 + z2 * w2;
                        let idx = py as usize * self.size + px as usize;
                        if z > self.depth[idx] {
                            self.depth[idx] = z;
                        }
                    }
                }
            }
        }
    }

    /// Smooth bilinear-interpolated 3×3 PCF soft shadow lookup (`0.36` shadowed .. `1.0` fully lit)
    /// — completely eliminates blocky shadow texels on roads & forest floors!
    #[inline]
    fn sample_pcf(&self, p: Vec3, bias_m: f32) -> f32 {
        let (u, v, z) = self.project(p);
        let max_c = (self.size - 3) as f32;
        if u < 2.0 || v < 2.0 || u >= max_c || v >= max_c {
            return 1.0;
        }
        // Smooth edge fade over outer 6% of shadow map so no hard boundary line ever appears
        let edge_m = (u.min(v).min(max_c - u).min(max_c - v) / (self.size as f32 * 0.06)).clamp(0.0, 1.0);

        let fu = u - 0.5;
        let fv = v - 0.5;
        let ix = fu.floor() as isize;
        let iy = fv.floor() as isize;
        let tx = fu - ix as f32;
        let ty = fv - iy as f32;

        // Bilinear 2×2 shadow tap helper at integer cell `(cx, cy)`
        let tap = |cx: isize, cy: isize| -> f32 {
            let x0 = cx.clamp(0, (self.size - 2) as isize) as usize;
            let y0 = cy.clamp(0, (self.size - 2) as isize) as usize;
            let s00 = if self.depth[y0 * self.size + x0] <= z + bias_m { 1.0 } else { 0.0 };
            let s10 = if self.depth[y0 * self.size + x0 + 1] <= z + bias_m { 1.0 } else { 0.0 };
            let s01 = if self.depth[(y0 + 1) * self.size + x0] <= z + bias_m { 1.0 } else { 0.0 };
            let s11 = if self.depth[(y0 + 1) * self.size + x0 + 1] <= z + bias_m { 1.0 } else { 0.0 };
            let top = s00 + (s10 - s00) * tx;
            let bot = s01 + (s11 - s01) * tx;
            top + (bot - top) * ty
        };

        // Soft 3×3 Gaussian-weighted bilinear PCF kernel (zero blocky square edges!)
        let lit = (tap(ix, iy) * 4.0
            + (tap(ix - 1, iy) + tap(ix + 1, iy) + tap(ix, iy - 1) + tap(ix, iy + 1)) * 2.0
            + (tap(ix - 1, iy - 1) + tap(ix + 1, iy - 1) + tap(ix - 1, iy + 1) + tap(ix + 1, iy + 1)))
            * (1.0 / 16.0);
        lerp(1.0, 0.36 + 0.64 * lit, edge_m)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Photoreal Perspective Camera + Infinite Terrain / Water / `directed-desert` Raymarcher
// ─────────────────────────────────────────────────────────────────────────────

struct RenderCam {
    pos: Vec3,
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    fov_y_rad: f32,
    is_aerial: bool,
    max_dist: f32,
}

impl RenderCam {
    fn look_at(pos: Vec3, target: Vec3, fov_y_deg: f32, is_aerial: bool, max_dist: f32) -> Self {
        let forward = (target - pos).normalize_or_zero();
        let right = forward.cross(Vec3::Z).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        Self {
            pos,
            forward,
            right,
            up,
            fov_y_rad: fov_y_deg.to_radians(),
            is_aerial,
            max_dist,
        }
    }

    #[inline]
    fn ray_dir(&self, ndc_x: f32, ndc_y: f32, aspect: f32) -> Vec3 {
        let half_h = (self.fov_y_rad * 0.5).tan();
        let half_w = half_h * aspect;
        (self.forward + self.right * (ndc_x * half_w) + self.up * (ndc_y * half_h)).normalize()
    }

    /// Transform world point into camera space `(cam_x, cam_y, cam_z_forward)`.
    #[inline]
    fn world_to_cam(&self, p: Vec3) -> Vec3 {
        let rel = p - self.pos;
        Vec3::new(rel.dot(self.right), rel.dot(self.up), rel.dot(self.forward))
    }

    /// Project camera-space point `(z > 0)` to pixel `(px, py)`.
    #[inline]
    fn cam_to_screen(&self, cp: Vec3, w: usize, h: usize) -> (f32, f32) {
        let aspect = w as f32 / h as f32;
        let half_h = (self.fov_y_rad * 0.5).tan();
        let half_w = half_h * aspect;
        let nx = cp.x / (cp.z * half_w);
        let ny = cp.y / (cp.z * half_h);
        ((nx * 0.5 + 0.5) * w as f32, (0.5 - ny * 0.5) * h as f32)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sample_infinite_height(
    profile: &BiomeProfile,
    desert_erg: Option<&DirectedDesertErg>,
    highway: &BiomeHighway,
    hf: &HeightField,
    water_z: Option<f32>,
    wx: f32,
    wy: f32,
    seed: u64,
    is_fjord: bool,
) -> f32 {
    if is_fjord {
        let [ww, wh] = hf.world_size_m();
        let sx = wx.clamp(hf.origin_xy[0] + 0.5, hf.origin_xy[0] + ww - 0.5);
        let sy = wy.clamp(hf.origin_xy[1] + 0.5, hf.origin_xy[1] + wh - 0.5);
        return hf.sample_bilinear(sx, sy);
    }
    // For Desert ergs and CoastalHeadland cliffs, sample exact analytical height everywhere so
    // dune crests, sea-cliff edges, and shoreline bathymetry stay crisp at sub-meter scale.
    if (profile.biome == WwfBiome::Desert && desert_erg.is_some() && !highway.enabled)
        || (profile.biome == WwfBiome::CoastalHeadland && !highway.enabled)
    {
        return eval_biome_base_height(profile, desert_erg, wx, wy, seed);
    }
    let [ww, wh] = hf.world_size_m();
    let x0 = hf.origin_xy[0];
    let y0 = hf.origin_xy[1];
    if wx >= x0 + 2.0 && wx <= x0 + ww - 2.0 && wy >= y0 + 2.0 && wy <= y0 + wh - 2.0 {
        hf.sample_bilinear(wx, wy)
    } else {
        eval_biome_graded_height(profile, desert_erg, highway, water_z, wx, wy, seed)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sample_infinite_normal(
    profile: &BiomeProfile,
    desert_erg: Option<&DirectedDesertErg>,
    highway: &BiomeHighway,
    hf: &HeightField,
    water_z: Option<f32>,
    wx: f32,
    wy: f32,
    eps: f32,
    seed: u64,
    is_fjord: bool,
) -> Vec3 {
    let hx = (sample_infinite_height(profile, desert_erg, highway, hf, water_z, wx + eps, wy, seed, is_fjord)
        - sample_infinite_height(profile, desert_erg, highway, hf, water_z, wx - eps, wy, seed, is_fjord))
        / (2.0 * eps);
    let hy = (sample_infinite_height(profile, desert_erg, highway, hf, water_z, wx, wy + eps, seed, is_fjord)
        - sample_infinite_height(profile, desert_erg, highway, hf, water_z, wx, wy - eps, seed, is_fjord))
        / (2.0 * eps);
    Vec3::new(-hx, -hy, 1.0).normalize()
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn raymarch_infinite(
    profile: &BiomeProfile,
    desert_erg: Option<&DirectedDesertErg>,
    highway: &BiomeHighway,
    weather: &WorldWeather,
    hf: &HeightField,
    water_z: Option<f32>,
    ro: Vec3,
    rd: Vec3,
    t_min: f32,
    t_max: f32,
    include_canopy: bool,
    seed: u64,
    is_fjord: bool,
) -> Option<(f32, Vec3)> {
    let mut t = t_min;
    let mut prev_t = t;
    let steps = if include_canopy { 145 } else { 170 };
    let max_canopy_h = if include_canopy { 28.0 } else { 0.0 };
    let max_possible_z = (profile.relief_m * 3.8 + 180.0).max(ro.z + 80.0);

    for _ in 0..steps {
        if t > t_max {
            break;
        }
        let p = ro + rd * t;
        if rd.z > 0.01 && p.z > max_possible_z {
            break;
        }
        let mut hz = sample_infinite_height(
            profile, desert_erg, highway, hf, water_z, p.x, p.y, seed, is_fjord,
        );
        if include_canopy && p.z - hz < max_canopy_h {
            let (ch, _, _, _) =
                eval_aerial_canopy_relief(profile, highway, weather, p.x, p.y, hz, 12.0, water_z, seed);
            hz += ch;
        }
        let diff = p.z - hz;
        if diff <= 0.0 {
            let mut lo = prev_t;
            let mut hi = t;
            for _ in 0..6 {
                let mid = 0.5 * (lo + hi);
                let mp = ro + rd * mid;
                let mut mhz = sample_infinite_height(
                    profile, desert_erg, highway, hf, water_z, mp.x, mp.y, seed, is_fjord,
                );
                if include_canopy {
                    let (ch, _, _, _) = eval_aerial_canopy_relief(
                        profile, highway, weather, mp.x, mp.y, mhz, 12.0, water_z, seed,
                    );
                    mhz += ch;
                }
                if mp.z - mhz <= 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let hit_t = 0.5 * (lo + hi);
            return Some((hit_t, ro + rd * hit_t));
        }
        prev_t = t;
        let step_factor = if include_canopy && diff < 32.0 { 0.30 } else { 0.46 };
        let step = (diff * step_factor).max(1.0 + t * 0.017).min(52.0);
        t += step;
    }
    None
}

/// Physical soft sun shadow on terrain from the finite solar disk (`SUN_ANGULAR_RADIUS`).
///
/// Tracks the minimum visible fraction of the circular solar disk above surrounding ridges along
/// the sun ray: crisp shadows near occluders, physically widening penumbra with distance, and
/// full umbra (`0.0`) behind mountains and dune crests.
#[allow(clippy::too_many_arguments)]
#[inline]
fn terrain_sun_shadow_inf(
    profile: &BiomeProfile,
    desert_erg: Option<&DirectedDesertErg>,
    highway: &BiomeHighway,
    weather: &WorldWeather,
    hf: &HeightField,
    water_z: Option<f32>,
    p: Vec3,
    sun: Vec3,
    include_canopy: bool,
    jitter: f32,
    seed: u64,
    is_fjord: bool,
) -> f32 {
    if sun.z <= 0.0 {
        return 0.0;
    }
    let cos_el = (1.0 - sun.z * sun.z).max(0.0).sqrt().max(0.05);
    let inv_disk = cos_el / SUN_ANGULAR_RADIUS;
    let mut t = 2.4 * (0.82 + 0.36 * jitter);
    let mut min_vis = 1.0f32;
    let max_i = if profile.biome == WwfBiome::Desert { 17 } else { 13 };
    for _ in 0..max_i {
        let q = p + sun * t;
        let mut hz = sample_infinite_height(
            profile, desert_erg, highway, hf, water_z, q.x, q.y, seed, is_fjord,
        );
        if include_canopy {
            let (ch, _, _, _) =
                eval_aerial_canopy_relief(profile, highway, weather, q.x, q.y, hz, 12.0, water_z, seed);
            hz += ch;
        }
        let u = (hz - q.z) * inv_disk / t;
        if u > -1.0 {
            let vis = 1.0 - smoothstep(-1.0, 1.0, u);
            min_vis = min_vis.min(vis);
            if min_vis <= 0.005 {
                return 0.0;
            }
        }
        t *= 1.44;
    }
    min_vis
}

/// World-space horizon-based ambient occlusion (cosine-weighted upper-hemisphere visibility above
/// the macro tangent plane) sampled across 4 rotated azimuths and 3 exponential radii.
#[allow(clippy::too_many_arguments)]
#[inline]
fn terrain_horizon_ao(
    profile: &BiomeProfile,
    desert_erg: Option<&DirectedDesertErg>,
    highway: &BiomeHighway,
    hf: &HeightField,
    water_z: Option<f32>,
    p: Vec3,
    nrm_geo: Vec3,
    dist_m: f32,
    rot_rad: f32,
    seed: u64,
    is_fjord: bool,
) -> f32 {
    let scale = 1.0 + dist_m * 0.0008;
    let radii = [6.0 * scale, 22.0 * scale, 72.0 * scale];
    let mut vis_sum = 0.0f32;
    for k in 0..4usize {
        let ang = rot_rad + (k as f32) * std::f32::consts::FRAC_PI_2;
        let (sa, ca) = ang.sin_cos();
        let mut max_sin = 0.0f32;
        for r in radii {
            let dx = ca * r;
            let dy = sa * r;
            let hz = sample_infinite_height(
                profile,
                desert_erg,
                highway,
                hf,
                water_z,
                p.x + dx,
                p.y + dy,
                seed,
                is_fjord,
            );
            let v = Vec3::new(dx, dy, hz - p.z);
            let sin_a = (v.dot(nrm_geo) / v.length().max(1e-4)).clamp(0.0, 1.0);
            max_sin = max_sin.max(sin_a);
        }
        vis_sum += 1.0 - max_sin * max_sin;
    }
    (vis_sum * 0.25).clamp(0.28, 1.0)
}

/// Energy-conserving physically based terrain BRDF: Lambert diffuse + height-correlated Smith GGX
/// direct-sun specular + rough grazing Fresnel sky sheen, modulated by horizon-based `sky_ao`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn terrain_pbr_radiance(
    alb_lin: Vec3,
    rough: f32,
    nrm: Vec3,
    view: Vec3,
    sun: Vec3,
    rd: Vec3,
    e_sun: Vec3,
    shadow: f32,
    lighting: &SurfaceLighting,
    sky_ao: f32,
) -> Vec3 {
    const F0: f32 = 0.04;
    let r = rough.clamp(0.18, 0.98);
    let alpha = (r * r).max(0.032);
    let a2 = alpha * alpha;
    let ndv = nrm.dot(view).clamp(1e-3, 1.0);
    let ndl = nrm.dot(sun).max(0.0);

    let (diff_sun, spec_sun) = if ndl > 0.0 && shadow > 0.0 {
        let half_v = (sun + view).normalize_or(nrm);
        let ndh = nrm.dot(half_v).max(0.0);
        let vdh = view.dot(half_v).max(0.0);
        let denom = ndh * ndh * (a2 - 1.0) + 1.0;
        let d = a2 / (PI * denom * denom);
        let vis_v = ndl * (ndv * ndv * (1.0 - a2) + a2).sqrt();
        let vis_l = ndv * (ndl * ndl * (1.0 - a2) + a2).sqrt();
        let vis = 0.5 / (vis_v + vis_l).max(1e-5);
        let f = F0 + (1.0 - F0) * (1.0 - vdh).powi(5);
        let sun_e = e_sun * (ndl * shadow);
        (alb_lin * (sun_e * ((1.0 - f) / PI)), sun_e * (f * d * vis))
    } else {
        (Vec3::ZERO, Vec3::ZERO)
    };

    let f_env = F0 + ((1.0 - r).max(F0) - F0) * (1.0 - ndv).powi(5);
    let diff_sky = alb_lin * (lighting.sky_irradiance(nrm) * (sky_ao * (1.0 - f_env) / PI));
    let refl_n = (rd - nrm * (2.0 * rd.dot(nrm))).normalize_or(Vec3::Z);
    let spec_sky = lighting.sky_irradiance(refl_n) * (f_env * sky_ao / PI);
    diff_sun + spec_sun + diff_sky + spec_sky
}

/// Transmittance of the weather's cloud layers toward the sun at ground point `(wx, wy)`:
/// the shadows of the clouds that are actually in the sky.
#[inline]
fn cloud_ground_shadow(lighting: &SurfaceLighting, wx: f32, wy: f32) -> f32 {
    lighting.cloud_shadow(wx, wy)
}

/// Evaluated open-ocean wave state at a water-surface point `(wx, wy)`.
struct OceanWaveSample {
    /// Analytical wave surface displacement in meters (`> 0` on crests).
    height_m: f32,
    /// Distance-filtered wave + capillary surface normal (Z-up, unit length).
    normal: Vec3,
    /// Open-water wind whitecap + shoreline surf foam coverage in `[0, 1]`.
    foam: f32,
}

/// 6-band directional Gerstner/trochoidal open-ocean wave spectrum with deep-water dispersion
/// (`ω = sqrt(g·k)`), distance anti-aliasing, wind-driven whitecaps, and animated shoreline surf.
#[inline]
#[must_use]
fn eval_ocean_surface(
    wx: f32,
    wy: f32,
    dist_m: f32,
    depth_m: f32,
    weather: &WorldWeather,
    seed: u64,
) -> OceanWaveSample {
    const G: f32 = 9.81;
    // (wavelength_m, rel_angle_rad, base_steepness, phase_offset)
    // Broad directional spreading + non-harmonic ratios prevent uniform corduroy stripes.
    const BANDS: [(f32, f32, f32, f32); 6] = [
        (61.0, -0.12, 0.092, 0.4),
        (34.7, 0.48, 0.088, 1.9),
        (19.3, -0.62, 0.084, 3.7),
        (10.9, 0.86, 0.076, 5.1),
        (5.8, -0.98, 0.064, 2.6),
        (3.1, 0.24, 0.052, 4.3),
    ];

    let wind_rad = weather.wind_az_deg.to_radians();
    let wind_dir = Vec2::new(wind_rad.cos(), wind_rad.sin());
    let wind_scale = (weather.wind_mps / 6.8).clamp(0.45, 2.1);
    let t = weather.time_s;

    // Spatial wave-group envelope & gentle domain warp break up periodic swell trains into
    // organic wind-sea sets across the open ocean.
    let group_env = 0.58 + 0.68 * fbm2(wx * 0.0055 - wind_dir.x * t * 0.04, wy * 0.0055 - wind_dir.y * t * 0.04, 2, seed ^ 0x0CEA_0010);
    let phase_warp = (fbm2(wx * 0.009, wy * 0.009, 2, seed ^ 0x0CEA_0011) - 0.5) * 2.4;

    // Near-shore wave shoaling steepens waves over 0.6..8 m depth, tapering cleanly at the wet edge.
    let shoal_fade = smoothstep(0.18, 1.1, depth_m);
    let shoal_steep = 1.0 + 0.35 * (1.0 - smoothstep(0.8, 8.5, depth_m)) * shoal_fade;

    let mut h_sum = 0.0f32;
    let mut dh_dx = 0.0f32;
    let mut dh_dy = 0.0f32;
    let mut crest_j = 0.0f32;

    for &(lambda, ang_off, steep0, ph0) in &BANDS {
        // Distance anti-aliasing: smoothly fade sub-pixel waves into GGX micro-roughness.
        let dist_aa = 1.0 / (1.0 + dist_m / (lambda * 20.0));
        if dist_aa < 0.015 {
            continue;
        }
        let k = std::f32::consts::TAU / lambda;
        let omega = (G * k).sqrt();
        let ang = wind_rad + ang_off;
        let dx = ang.cos();
        let dy = ang.sin();
        let phase = k * (wx * dx + wy * dy) - omega * t + ph0 + phase_warp;
        let s = phase.sin();
        let c = phase.cos();

        let ak = (steep0 * wind_scale * group_env * shoal_steep * dist_aa * shoal_fade).min(0.28);
        let amp = ak / k;
        // Trochoidal sharpening: slightly sharper crests and flatter troughs.
        let sharp = 0.5 * (1.0 + s);
        h_sum += amp * (s + 0.22 * (sharp * sharp - 0.375));
        let slope = ak * (c + 0.22 * sharp * c);
        dh_dx += slope * dx;
        dh_dy += slope * dy;
        crest_j += ak * sharp.powi(2);
    }

    // Animated capillary ripples (distance-filtered) for crisp foreground sparkle.
    let cap_aa = 1.0 / (1.0 + dist_m * 0.0040);
    if cap_aa > 0.02 {
        let adv_x = wx - wind_dir.x * t * 1.4;
        let adv_y = wy - wind_dir.y * t * 1.4;
        let c1 = fbm2(adv_x * 0.45, adv_y * 0.65, 2, seed ^ 0x0CEA_0101) - 0.5;
        let c2 = fbm2(adv_x * 1.45 + 4.3, adv_y * 1.95 - 2.1, 2, seed ^ 0x0CEA_0102) - 0.5;
        let cap_amp = (0.045 + 0.095 * weather.water_roughness()) * cap_aa * shoal_fade;
        dh_dx += (c1 * 1.6 + c2 * 0.9) * cap_amp;
        dh_dy += (c1 * 1.2 - c2 * 1.3) * cap_amp;
    }

    let normal = Vec3::new(-dh_dx, -dh_dy, 1.0).normalize();

    // Open-water wind whitecaps on steep breaking crests + lacy foam breakup.
    let wind_cap = smoothstep(3.0, 10.5, weather.wind_mps);
    let mut foam = 0.0f32;
    if wind_cap > 0.01 && crest_j > 0.06 && dist_m < 4200.0 {
        let adv_x = wx - wind_dir.x * t * 0.85;
        let adv_y = wy - wind_dir.y * t * 0.85;
        let lacy = fbm2(adv_x * 0.19, adv_y * 0.19, 3, seed ^ 0xF0A1);
        let streak = fbm2(adv_x * 0.55, adv_y * 0.55, 2, seed ^ 0xF0A2);
        let cap_fade = 1.0 - smoothstep(1400.0, 4200.0, dist_m);
        let crest_t = smoothstep(0.11, 0.28, crest_j + (lacy - 0.5) * 0.16);
        foam = foam.max(crest_t * smoothstep(0.32, 0.68, lacy * 0.62 + streak * 0.38) * wind_cap * cap_fade * 0.86);
    }

    // Shoreline surf & rolling shoreward breaker bands around sea cliffs & rocky coves.
    if depth_m < 8.5 && dist_m < 3400.0 {
        let surf_n1 = fbm2(wx * 0.075, wy * 0.075, 3, seed ^ 0x50AF_01);
        let surf_n2 = fbm2(wx * 0.30 + 3.7, wy * 0.30 - 2.1, 2, seed ^ 0x50AF_02);
        let surf_fade = 1.0 - smoothstep(1400.0, 3400.0, dist_m);

        // Inner rocky wash hugging the wet cliff edge.
        let edge_depth = depth_m + (surf_n1 - 0.5) * 1.4;
        let edge_wash = (1.0 - smoothstep(0.20, 2.2, edge_depth)) * smoothstep(0.20, 0.64, surf_n2 + 0.28);

        // Rolling shoreward surf lines over shallow shelf (depth 0.5..7.5 m).
        let wave_phase = depth_m * 1.45 + t * 1.40 + surf_n1 * 4.5;
        let breaker_band = (0.5 + 0.5 * wave_phase.sin()).powi(4);
        let shelf_env = smoothstep(0.25, 1.3, depth_m) * (1.0 - smoothstep(3.5, 8.0, depth_m));
        let lace_web = smoothstep(0.26, 0.68, surf_n1 * 0.52 + surf_n2 * 0.48);
        let surf = (edge_wash * 0.94).max(breaker_band * shelf_env * lace_web * 0.92) * surf_fade;
        foam = foam.max(surf);
    }

    OceanWaveSample {
        height_m: h_sum,
        normal,
        foam: foam.clamp(0.0, 1.0),
    }
}

#[allow(clippy::too_many_arguments)]
fn render_terrain_and_water_pass(
    profile: &BiomeProfile,
    desert_erg: Option<&DirectedDesertErg>,
    highway: &BiomeHighway,
    weather: &WorldWeather,
    pbr_materials: &PbrMaterialLibrary,
    hf: &HeightField,
    water_z: Option<f32>,
    shadow_map: Option<&SunShadowMap>,
    smart_forest: Option<&SmartImposterForest>,
    imp_species: &[SmartImposterSpecies],
    cam: &RenderCam,
    width: usize,
    height: usize,
    seed: u64,
    is_fjord_mode: bool,
) -> (Vec<[f32; 3]>, Vec<f32>) {
    let mut color_buf = vec![[0.0f32; 3]; width * height];
    let mut depth_buf = vec![cam.max_dist; width * height];
    let stats = hf.stats();
    let relief = stats.relief_m.max(1.0);
    let sun = weather.sun_dir();
    let sky = weather.sky();
    let lighting = weather.surface_lighting();
    let lighting = lighting.as_ref();
    let aerial = scene_aerial(weather, &sky, lighting, false);
    let desert_dust = matches!(profile.biome, WwfBiome::Desert) && weather.preset == WeatherPreset::Fair;
    let aerial_ter = scene_aerial(weather, &sky, lighting, desert_dust);
    let refl_sky = water_z.map(|_| weather.reflection_sky());
    let refl_sky = refl_sky.as_deref();
    let aspect = width as f32 / height as f32;
    let has_smart_trees = smart_forest.map(|sf| !sf.instances.is_empty()).unwrap_or(false);
    // When real 10,000+ SmartImposter 1-box trees cover the landscape, keep the terrain crisp
    // beneath them (zero blobby Voronoi bumps) and fade canopy tint smoothly into the ultra-far horizon!
    let include_canopy = cam.is_aerial && !is_fjord_mode && !has_smart_trees;

    let shade_row = |py: usize, c_row: &mut [[f32; 3]], d_row: &mut [f32]| {
        let ndc_y = 1.0 - 2.0 * (py as f32 + 0.5) / height as f32;
        for px in 0..width {
            let ndc_x = 2.0 * (px as f32 + 0.5) / width as f32 - 1.0;
            let rd = cam.ray_dir(ndc_x, ndc_y, aspect);

            let t_hit_ter = raymarch_infinite(
                profile,
                desert_erg,
                highway,
                weather,
                hf,
                water_z,
                cam.pos,
                rd,
                0.6,
                cam.max_dist,
                include_canopy,
                seed,
                is_fjord_mode,
            );
            let is_ocean = profile.biome == WwfBiome::CoastalHeadland && !is_fjord_mode;
            let t_hit_water = water_z.and_then(|wl| {
                if is_ocean {
                    if rd.z < -1e-5 && cam.pos.z > wl {
                        let tw = ((wl - cam.pos.z) / rd.z).min(80_000.0);
                        if tw > 0.6 {
                            Some(tw)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else if rd.z < -1e-4 && cam.pos.z > wl {
                    let tw = (wl - cam.pos.z) / rd.z;
                    if tw > 0.6 && tw < cam.max_dist {
                        Some(tw)
                    } else {
                        None
                    }
                } else {
                    None
                }
            });

            let hit_water = match (t_hit_water, t_hit_ter) {
                (Some(tw), Some((tt, _))) => tw < tt,
                (Some(_), None) => true,
                _ => false,
            };

            if hit_water {
                let tw = t_hit_water.unwrap();
                let wl = water_z.unwrap();
                let wp = cam.pos + rd * tw;
                let depth_m = if is_ocean && tw > 2600.0 {
                    45.0
                } else {
                    let bed_z = sample_infinite_height(
                        profile,
                        desert_erg,
                        highway,
                        hf,
                        water_z,
                        wp.x,
                        wp.y,
                        seed,
                        is_fjord_mode,
                    );
                    (wl - bed_z).max(0.0)
                };

                let w_rough = weather.water_roughness();
                let (wn, ocean_h, ocean_foam) = if is_ocean {
                    let ow = eval_ocean_surface(wp.x, wp.y, tw, depth_m, weather, seed);
                    (ow.normal, ow.height_m, ow.foam)
                } else {
                    let wave_amp = (0.013 + w_rough * 0.13) * (1.0 / (1.0 + tw * 0.0020));
                    let wn1 = fbm2(wp.x * 0.38, wp.y * 0.72, 3, seed ^ 0x7A7E) - 0.5;
                    let wn2 = fbm2(wp.x * 1.35, wp.y * 2.40, 2, seed ^ 0x7A7F) - 0.5;
                    let n = Vec3::new(wn1 * wave_amp * 2.0, wn2 * wave_amp * 2.4, 1.0).normalize();
                    (n, 0.0, 0.0)
                };

                // Physically based water in linear light: Schlick Fresnel (F0 = 0.02) over the HDR
                // sky, a GGX sun-glitter lobe with Cox–Munk wind slopes, and upwelling body colour.
                let view = -rd;
                let ndv = wn.dot(view).clamp(1e-3, 1.0);
                let fresnel = 0.02 + 0.98 * (1.0 - ndv).powi(5);
                let refl_dir = (rd - wn * (2.0 * rd.dot(wn))).normalize();
                let refl_up = Vec3::new(refl_dir.x, refl_dir.y, refl_dir.z.abs().max(0.012)).normalize();
                let mut refl_lin = refl_sky
                    .map(|rs| rs.sample(refl_up))
                    .unwrap_or_else(|| weather.sky_radiance_reflection_at(&sky, refl_up))
                    * weather.exposure;
                let c_sh = cloud_ground_shadow(lighting, wp.x, wp.y);

                if is_fjord_mode
                    || (is_ocean && tw < 1400.0)
                    || matches!(
                        profile.biome,
                        WwfBiome::BorealTaiga
                            | WwfBiome::Mangroves
                            | WwfBiome::FloodedGrassland
                            | WwfBiome::Tundra
                    )
                {
                    let refl_max = if is_fjord_mode {
                        cam.max_dist * 0.92
                    } else if is_ocean {
                        520.0
                    } else {
                        (cam.max_dist * 0.35).min(420.0)
                    };
                    if let Some((rt, rp)) = raymarch_infinite(
                        profile,
                        desert_erg,
                        highway,
                        weather,
                        hf,
                        water_z,
                        wp + Vec3::Z * 0.45,
                        Vec3::new(refl_dir.x, refl_dir.y, refl_dir.z.max(0.005)).normalize(),
                        3.0,
                        refl_max,
                        false,
                        seed,
                        is_fjord_mode,
                    ) {
                        let rn = sample_infinite_normal(
                            profile,
                            desert_erg,
                            highway,
                            hf,
                            water_z,
                            rp.x,
                            rp.y,
                            3.0,
                            seed,
                            is_fjord_mode,
                        );
                        // Mean albedo of what the ray hits: the fjord headlands' canopy, or the biome's
                        // shore vegetation / sea cliffs.
                        let base_m = match profile.biome {
                            _ if is_fjord_mode => [0.27, 0.42, 0.14],
                            WwfBiome::Tundra => [0.76, 0.80, 0.84],
                            WwfBiome::Mangroves => [0.16, 0.34, 0.11],
                            WwfBiome::FloodedGrassland => [0.22, 0.34, 0.14],
                            WwfBiome::CoastalHeadland => {
                                if rn.z < 0.82 { [0.21, 0.21, 0.20] } else { [0.50, 0.43, 0.23] }
                            }
                            _ => [0.18, 0.30, 0.14],
                        };
                        let ndl = rn.dot(sun).max(0.0) * cloud_ground_shadow(lighting, rp.x, rp.y);
                        let lit = lighting.lambert(albedo_to_linear(base_m), rn, ndl, 1.0);
                        let refl_ray = Vec3::new(refl_dir.x, refl_dir.y, refl_dir.z.max(0.005)).normalize();
                        let m_lin = aerial.apply(lit, wp, refl_ray, rt + tw * 0.35, wl, &sky, lighting);
                        // Wind ripples blur the mirror image toward the sky it also reflects.
                        refl_lin = m_lin.lerp(refl_lin, (w_rough * 1.4).clamp(0.14, 0.62));
                    }
                }

                let absorb = if profile.biome == WwfBiome::Mangroves {
                    0.90
                } else if is_ocean {
                    0.28
                } else {
                    0.45
                };
                let depth_t = 1.0 - (-depth_m * absorb).exp();
                let mut body_rgb = lerp3(profile.water_shallow_rgb, profile.water_deep_rgb, depth_t);
                if is_fjord_mode {
                    // Fjord water reads as pewter grey under cloud (less sun reaching into the body).
                    let cloud_desat = (1.0 - c_sh * lighting.mean_cloud_transmittance.max(c_sh)).clamp(0.0, 1.0) * 0.86;
                    body_rgb = lerp3(body_rgb, [0.22, 0.24, 0.26], cloud_desat);
                }
                let shoal_glow = if profile.biome == WwfBiome::Mangroves {
                    (1.0 - smoothstep(0.05, 1.55, depth_m)) * 0.65
                } else if is_ocean {
                    (1.0 - smoothstep(0.2, 4.5, depth_m)) * 0.22
                } else {
                    0.0
                };
                let body_alb = albedo_to_linear([
                    body_rgb[0] + shoal_glow * 0.10,
                    body_rgb[1] + shoal_glow * 0.44,
                    body_rgb[2] + shoal_glow * 0.36,
                ]);
                // Light refracted into the water: sun and sky, less what the surface reflects.
                let e_in = lighting.sun_irradiance * (sun.z.max(0.0) * c_sh) + lighting.sky_irradiance(Vec3::Z);
                let mut body_lin = body_alb * (e_in * ((1.0 - 0.06) / PI));

                // Subsurface turquoise scatter through backlit/sunlit open-ocean wave crests.
                if is_ocean && ocean_h > 0.04 && tw < 2600.0 {
                    let crest_t = smoothstep(0.04, 0.48, ocean_h);
                    let backlit = (rd.dot(sun).max(0.0).powi(3) * 0.85 + 0.22) * sun.z.max(0.0);
                    let sss_fade = 1.0 / (1.0 + tw * 0.0022);
                    body_lin += Vec3::new(0.025, 0.24, 0.22)
                        * (lighting.sun_irradiance * (crest_t * backlit * c_sh * sss_fade * 0.48 / PI));
                }

                // Sun glitter: GGX with the Cox–Munk slope variance σ² = 0.003 + 0.00512 U.
                let sigma2 = 0.003 + 0.00512 * weather.wind_mps.max(0.0);
                let a2 = (2.0 * sigma2).clamp(1e-4, 0.5);
                let ndl = wn.dot(sun);
                let spec = if ndl > 0.0 {
                    let h = (sun + view).normalize();
                    let ndh = wn.dot(h).max(0.0);
                    let d = a2 / (PI * (ndh * ndh * (a2 - 1.0) + 1.0).powi(2));
                    let k = a2.sqrt() * 0.5;
                    let g = (ndl / (ndl * (1.0 - k) + k)) * (ndv / (ndv * (1.0 - k) + k));
                    let f_h = 0.02 + 0.98 * (1.0 - view.dot(h).max(0.0)).powi(5);
                    lighting.sun_irradiance * (f_h * d * g / (4.0 * ndv) * c_sh)
                } else {
                    Vec3::ZERO
                };
                let mut water_lin = body_lin * (1.0 - fresnel) + refl_lin * fresnel + spec;

                // Physically shaded sea foam (whitecaps + shoreline surf): diffuse under sun & sky
                // so foam reads crisp white in daylight and rose-amber under twilight skies.
                if ocean_foam > 0.005 {
                    let foam_nrm = (wn * 0.35 + Vec3::Z * 0.65).normalize();
                    let foam_ndl = foam_nrm.dot(sun).max(0.0) * c_sh;
                    let foam_alb = albedo_to_linear([0.84, 0.87, 0.89]);
                    let foam_lin = lighting.lambert(foam_alb, foam_nrm, foam_ndl, 1.0);
                    water_lin = water_lin.lerp(foam_lin, ocean_foam);
                }

                c_row[px] = aerial.apply(water_lin, cam.pos, rd, tw, wl, &sky, lighting).to_array();
                // Convert ray distance `tw` to forward camera-space depth `z` so 3D triangle rasterizer Z-tests cleanly!
                d_row[px] = (wp - cam.pos).dot(cam.forward).min(cam.max_dist);
            } else if let Some((tt, hp)) = t_hit_ter {
                let eps = (1.2 + tt * 0.0035).clamp(1.2, 7.5);
                let mut nrm = sample_infinite_normal(
                    profile,
                    desert_erg,
                    highway,
                    hf,
                    water_z,
                    hp.x,
                    hp.y,
                    eps,
                    seed,
                    is_fjord_mode,
                );
                let base_z = sample_infinite_height(
                    profile,
                    desert_erg,
                    highway,
                    hf,
                    water_z,
                    hp.x,
                    hp.y,
                    seed,
                    is_fjord_mode,
                );
                let slope_rad = nrm.z.clamp(0.0, 1.0).acos();
                let h_norm = ((base_z - stats.min_z_m) / relief).clamp(0.0, 1.0);

                let nrm_geo = nrm;
                let surf = if is_fjord_mode {
                    let (d, cid, dx, dy) = voronoi_crown(hp.x / 10.5, hp.y / 10.5, seed ^ 0xF107);
                    let leaf_n = fbm2(hp.x * 0.35, hp.y * 0.35, 3, seed ^ 0xF108);
                    let canopy_bump = (1.0 - (d / 0.72).clamp(0.0, 1.0)).powf(0.8);
                    // Cool dark slate-pine headlands under Cloudy/Overcast vs sunlit olive-emerald under Fair Cumulus (Ref 1!)
                    let sunny_t = if matches!(
                        weather.preset,
                        WeatherPreset::Cloudy | WeatherPreset::Overcast | WeatherPreset::FogWhiteout
                    ) {
                        0.0
                    } else {
                        smoothstep(0.32, 0.78, weather.sun_strength)
                    };
                    let col_lo = lerp3([0.11, 0.17, 0.14], [0.16, 0.32, 0.10], sunny_t);
                    let col_hi = lerp3([0.19, 0.25, 0.20], [0.40, 0.54, 0.17], sunny_t);
                    let canopy = lerp3(
                        col_lo,
                        col_hi,
                        (cid * 0.55 + leaf_n * 0.55).clamp(0.0, 1.0),
                    );
                    let rock = [0.25, 0.28, 0.30];
                    let rt = smoothstep(38.0, 56.0, slope_rad.to_degrees());
                    let fjord_nrm = (nrm + Vec3::new(dx * 0.45, dy * 0.45, 0.0) * (1.0 - rt)).normalize();
                    let col = lerp3(
                        [
                            canopy[0] * (0.55 + 0.45 * canopy_bump),
                            canopy[1] * (0.55 + 0.45 * canopy_bump),
                            canopy[2] * (0.55 + 0.45 * canopy_bump),
                        ],
                        rock,
                        rt * 0.65,
                    );
                    BiomeSurfaceSample {
                        albedo_srgb: col,
                        normal_world: fjord_nrm,
                        roughness: 0.86,
                        micro_ao: 1.0,
                        snow_amt: 0.0,
                        glint_mask: 0.0,
                        brink_plume: 0.0,
                    }
                } else {
                    let footprint_m = (tt * 0.0024).clamp(0.02, 12.0);
                    eval_biome_surface_rgb_rough(
                        profile,
                        desert_erg,
                        highway,
                        weather,
                        pbr_materials,
                        hp.x,
                        hp.y,
                        base_z,
                        nrm_geo,
                        tt,
                        footprint_m,
                        slope_rad,
                        water_z,
                        h_norm,
                        seed,
                    )
                };

                let mut alb = surf.albedo_srgb;
                let rough = surf.roughness;
                let snow_amt = surf.snow_amt;
                let glint = surf.glint_mask;
                let brink_plume = surf.brink_plume;
                nrm = surf.normal_world;

                if include_canopy {
                    let (_, crgb, cmask, cnxy) = eval_aerial_canopy_relief(
                        profile,
                        highway,
                        weather,
                        hp.x,
                        hp.y,
                        base_z,
                        slope_rad.to_degrees(),
                        water_z,
                        seed,
                    );
                    if cmask > 0.02 {
                        alb = lerp3(alb, crgb, cmask);
                        nrm = (nrm + Vec3::new(cnxy[0] * cmask, cnxy[1] * cmask, 0.0)).normalize();
                    }
                } else if !is_fjord_mode {
                    let far_start = if let Some(sf) = smart_forest {
                        if !sf.instances.is_empty() {
                            sf.max_cover_dist_m * 0.78
                        } else {
                            110.0
                        }
                    } else {
                        110.0
                    };
                    let far_end = far_start + 260.0;
                    if tt > far_start {
                        let (_, crgb, cmask, cnxy) = eval_aerial_canopy_relief(
                            profile,
                            highway,
                            weather,
                            hp.x,
                            hp.y,
                            base_z,
                            slope_rad.to_degrees(),
                            water_z,
                            seed,
                        );
                        if cmask > 0.05 {
                            let dist_w = smoothstep(far_start, far_end, tt) * cmask;
                            alb = lerp3(alb, crgb, dist_w);
                            nrm = (nrm + Vec3::new(cnxy[0] * dist_w * 0.6, cnxy[1] * dist_w * 0.6, 0.0))
                                .normalize();
                        }
                    }
                }

                let ndl = nrm.dot(sun).max(0.0);
                let ign = (52.982_918 * (0.067_110_56 * px as f32 + 0.005_837_15 * py as f32).fract()).fract();
                let sh_ter = terrain_sun_shadow_inf(
                    profile,
                    desert_erg,
                    highway,
                    weather,
                    hf,
                    water_z,
                    hp + nrm_geo * (0.35 + eps * 0.15),
                    sun,
                    include_canopy,
                    ign,
                    seed,
                    is_fjord_mode,
                );
                let sky_ao = (terrain_horizon_ao(
                    profile,
                    desert_erg,
                    highway,
                    hf,
                    water_z,
                    hp,
                    nrm_geo,
                    tt,
                    ign * std::f32::consts::FRAC_PI_2,
                    seed,
                    is_fjord_mode,
                ) * lerp(1.0, surf.micro_ao, 0.78))
                .clamp(0.12, 1.0);
                // Real 3D FloraMesh sun shadow map! Casts exact 3D branch, palm-frond & leaf shadows onto terrain!
                let sh_3d = shadow_map
                    .map(|sm| sm.sample_pcf(hp + Vec3::Z * 0.18, 0.45))
                    .unwrap_or(1.0);
                // Crisp 1-Box SmartImposter sun shadow rays from 10,000+ aerial & mid/far forest trees!
                let sh_imp = smart_forest
                    .map(|sf| sf.trace_sun_shadow(imp_species, hp + Vec3::Z * 0.35, sun, None, 0.14))
                    .unwrap_or(1.0);
                let c_sh = cloud_ground_shadow(lighting, hp.x, hp.y);
                let shadow = sh_ter * sh_3d * sh_imp * c_sh;

                if snow_amt > 0.2 {
                    alb[2] = (alb[2] + 0.02 * snow_amt).min(1.0);
                }

                // `directed-desert` warm amber bounce light inside dune trough shadows + Journey glints + backlit brink plume!
                // (Sun-lit sand around the trough re-radiates a fraction of the direct sun.)
                let desert_bounce = if profile.biome == WwfBiome::Desert {
                    (1.0 - shadow * ndl.clamp(0.0, 1.0)) * 0.16 * c_sh
                } else {
                    0.0
                };
                let view = -rd;
                let half_v = (sun + view).normalize();
                let glint_spec = if glint > 0.001 {
                    let s_pow = nrm.dot(half_v).max(0.0).powf(48.0);
                    glint * (0.14 + 0.95 * s_pow) * shadow
                } else {
                    0.0
                };
                let plume_glow = if brink_plume > 0.05 && profile.biome == WwfBiome::Desert {
                    let rim = (1.0 - nrm.dot(view).clamp(0.0, 1.0)).powf(2.0);
                    brink_plume * rim * (0.28 + 0.42 * rd.dot(sun).max(0.0)) * c_sh
                } else {
                    0.0
                };

                // Linear light: physically based Lambert + GGX rough specular + grazing sky sheen
                // with horizon-based AO, plus the desert's warm trough bounce and glints / plume.
                let alb_lin = albedo_to_linear(alb);
                let e_sun = lighting.sun_irradiance;
                let lin = terrain_pbr_radiance(alb_lin, rough, nrm, view, sun, rd, e_sun, shadow, lighting, sky_ao)
                    + alb_lin * e_sun * Vec3::new(1.0, 0.68, 0.38) * (desert_bounce / PI)
                    + e_sun * ((glint_spec + plume_glow) * 0.35);

                let final_lin = aerial_ter.apply(lin, cam.pos, rd, tt, stats.min_z_m, &sky, lighting);
                c_row[px] = final_lin.to_array();
                d_row[px] = (hp - cam.pos).dot(cam.forward);
            } else if rd.z < 0.0 && !is_fjord_mode && !is_ocean {
                // Beyond the modelled terrain: continue it as a plane of the biome's ground at its
                // lowest height, under the same cloud shadows and physical aerial perspective, so
                // the world edge dissolves seamlessly into the sky.
                let t_g = (cam.pos.z - stats.min_z_m).max(1.0) / -rd.z;
                let gp = cam.pos + rd * t_g;
                let far_alb = lerp3(profile.ground_primary_rgb, profile.ground_secondary_rgb, 0.45);
                let alb = if t_g < 10_000.0 {
                    let footprint_m = (t_g * 0.0024).clamp(0.25, 24.0);
                    let s = eval_biome_surface_rgb_rough(
                        profile,
                        desert_erg,
                        highway,
                        weather,
                        pbr_materials,
                        gp.x,
                        gp.y,
                        stats.min_z_m,
                        Vec3::Z,
                        t_g,
                        footprint_m,
                        0.0,
                        water_z,
                        0.15,
                        seed,
                    );
                    lerp3(s.albedo_srgb, far_alb, smoothstep(2500.0, 9000.0, t_g))
                } else {
                    far_alb
                };
                let g = albedo_to_linear(alb);
                let c_sh = cloud_ground_shadow(lighting, gp.x, gp.y);
                let lit = lighting.lambert(g, Vec3::Z, sun.z.max(0.0) * c_sh, 1.0);
                c_row[px] = aerial_ter.apply(lit, cam.pos, rd, t_g, stats.min_z_m, &sky, lighting).to_array();
                d_row[px] = cam.max_dist;
            } else {
                c_row[px] = weather.evaluate_sky_linear_with(&sky, rd).to_array();
                d_row[px] = cam.max_dist;
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = std::thread::available_parallelism()
            .map(|p| p.get().clamp(1, 8))
            .unwrap_or(4);
        let chunk = (height + threads - 1) / threads;
        std::thread::scope(|sc| {
            let mut c_rem = color_buf.as_mut_slice();
            let mut d_rem = depth_buf.as_mut_slice();
            let mut y0 = 0usize;
            while y0 < height {
                let rh = chunk.min(height - y0);
                let n_px = rh * width;
                let (cc, cr) = c_rem.split_at_mut(n_px);
                let (dc, dr) = d_rem.split_at_mut(n_px);
                c_rem = cr;
                d_rem = dr;
                let ys = y0;
                sc.spawn(move || {
                    for dy in 0..rh {
                        let lo = dy * width;
                        let hi = lo + width;
                        shade_row(ys + dy, &mut cc[lo..hi], &mut dc[lo..hi]);
                    }
                });
                y0 += rh;
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        for py in 0..height {
            let lo = py * width;
            let hi = lo + width;
            shade_row(py, &mut color_buf[lo..hi], &mut depth_buf[lo..hi]);
        }
    }

    antialias_sky_edges(weather, &sky, cam, aspect, width, height, is_fjord_mode, &mut color_buf, &depth_buf);
    (color_buf, depth_buf)
}

/// Supersample the sky where it has sharp detail (cloud silhouettes): sky pixels whose display
/// luminance differs from a neighbour's get four more rotated-grid samples, averaged in linear
/// light. Terrain pixels are left to the renderer's own SSAA.
#[allow(clippy::too_many_arguments)]
fn antialias_sky_edges(
    weather: &WorldWeather,
    sky: &SkyState,
    cam: &RenderCam,
    aspect: f32,
    width: usize,
    height: usize,
    is_fjord_mode: bool,
    color_buf: &mut [[f32; 3]],
    depth_buf: &[f32],
) {
    const EDGE_THRESHOLD: f32 = 0.12;
    let ray = |x: f32, y: f32| {
        cam.ray_dir(2.0 * x / width as f32 - 1.0, 1.0 - 2.0 * y / height as f32, aspect)
    };
    let centre = |i: usize| ((i % width) as f32 + 0.5, (i / width) as f32 + 0.5);
    let is_sky: Vec<bool> = (0..width * height)
        .map(|i| {
            let (x, y) = centre(i);
            depth_buf[i] >= cam.max_dist && (is_fjord_mode || ray(x, y).z >= 0.0)
        })
        .collect();
    let value: Vec<f32> = color_buf
        .iter()
        .map(|&c| {
            let t = aces_filmic(c);
            (0.2126 * t[0] + 0.7152 * t[1] + 0.0722 * t[2]).max(0.0).powf(1.0 / 2.2)
        })
        .collect();
    let picked = sky_edge_pixels(width, height, &value, &is_sky, EDGE_THRESHOLD);
    if picked.is_empty() {
        return;
    }
    let resample = |i: usize, c: [f32; 3]| {
        let (x, y) = centre(i);
        let mut acc = Vec3::from_array(c);
        for (ox, oy) in SKY_AA_OFFSETS {
            acc += weather.evaluate_sky_linear_with(sky, ray(x + ox, y + oy));
        }
        (acc / 5.0).to_array()
    };
    #[cfg(not(target_arch = "wasm32"))]
    let results: Vec<(usize, [f32; 3])> = {
        let threads = std::thread::available_parallelism().map(|p| p.get().clamp(1, 8)).unwrap_or(4);
        let per = picked.len().div_ceil(threads);
        let colors = &*color_buf;
        std::thread::scope(|sc| {
            let handles: Vec<_> = picked
                .chunks(per)
                .map(|part| {
                    let resample = &resample;
                    sc.spawn(move || part.iter().map(|&i| (i, resample(i, colors[i]))).collect::<Vec<_>>())
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        })
    };
    #[cfg(target_arch = "wasm32")]
    let results: Vec<(usize, [f32; 3])> = picked.iter().map(|&i| (i, resample(i, color_buf[i]))).collect();
    for (i, c) in results {
        color_buf[i] = c;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Real 3D Perspective-Correct `FloraMesh` Triangle Rasterizer (ZERO 2D Sprites!)
// ─────────────────────────────────────────────────────────────────────────────

struct MeshProto {
    mesh: FloraMesh,
    min_z: f32,
    height_m: f32,
    radius_m: f32,
    is_birch: bool,
    is_conifer: bool,
}

#[derive(Clone, Copy)]
struct ClipVert {
    cam_p: Vec3,
    world_p: Vec3,
    normal: Vec3,
    uv: [f32; 2],
    color: [f32; 3],
}

impl ClipVert {
    #[inline]
    fn lerp(a: Self, b: Self, t: f32) -> Self {
        Self {
            cam_p: a.cam_p.lerp(b.cam_p, t),
            world_p: a.world_p.lerp(b.world_p, t),
            normal: a.normal.lerp(b.normal, t).normalize_or_zero(),
            uv: [lerp(a.uv[0], b.uv[0], t), lerp(a.uv[1], b.uv[1], t)],
            color: lerp3(a.color, b.color, t),
        }
    }
}

/// Clip a 3D triangle against the camera near plane `z >= z_near` (returns 0, 1, or 2 triangles).
#[inline]
fn clip_triangle_near(
    tri: [ClipVert; 3],
    z_near: f32,
    out: &mut [[ClipVert; 3]; 2],
) -> usize {
    let mut inside = [tri[0]; 3];
    let mut outside = [tri[0]; 3];
    let mut ni = 0usize;
    let mut no = 0usize;
    for v in tri {
        if v.cam_p.z >= z_near {
            inside[ni] = v;
            ni += 1;
        } else {
            outside[no] = v;
            no += 1;
        }
    }
    match ni {
        0 => 0,
        3 => {
            out[0] = tri;
            1
        }
        1 => {
            let a = inside[0];
            let t1 = (z_near - a.cam_p.z) / (outside[0].cam_p.z - a.cam_p.z);
            let t2 = (z_near - a.cam_p.z) / (outside[1].cam_p.z - a.cam_p.z);
            out[0] = [a, ClipVert::lerp(a, outside[0], t1), ClipVert::lerp(a, outside[1], t2)];
            1
        }
        2 => {
            let a = inside[0];
            let b = inside[1];
            let c = outside[0];
            let ta = (z_near - a.cam_p.z) / (c.cam_p.z - a.cam_p.z);
            let tb = (z_near - b.cam_p.z) / (c.cam_p.z - b.cam_p.z);
            let ac = ClipVert::lerp(a, c, ta);
            let bc = ClipVert::lerp(b, c, tb);
            out[0] = [a, b, ac];
            out[1] = [b, bc, ac];
            2
        }
        _ => 0,
    }
}

/// Rasterize a real 3D instanced `FloraMesh` (wood branches + alpha-cutout textured leaf cards +
/// backlit leaf translucency + fibrous/birch bark + 3D shadow map + conifer snow load + aerial fog!).
#[allow(clippy::too_many_arguments)]
fn rasterize_3d_flora_instance(
    color_buf: &mut [[f32; 3]],
    depth_buf: &mut [f32],
    width: usize,
    height: usize,
    cam: &RenderCam,
    weather: &WorldWeather,
    shadow_map: &SunShadowMap,
    proto: &MeshProto,
    pos: Vec3,
    yaw_rad: f32,
    scale: f32,
    tint: [f32; 3],
    ground_bounce_rgb: [f32; 3],
    cuticle_spec: f32,
    inst_seed: u64,
    is_desert_fog: bool,
) {
    // Fast 3D bounding-sphere frustum cull before touching a single triangle!
    let center_w = pos + Vec3::Z * (proto.height_m * scale * 0.5);
    let center_c = cam.world_to_cam(center_w);
    let bound_r = (proto.radius_m.max(proto.height_m * 0.55)) * scale * 1.25;
    if center_c.z + bound_r < 0.28 || center_c.z - bound_r > cam.max_dist {
        return;
    }
    let aspect = width as f32 / height as f32;
    let half_h = (cam.fov_y_rad * 0.5).tan();
    let half_w = half_h * aspect;
    if center_c.x.abs() - bound_r > (center_c.z + bound_r) * half_w * 1.15
        || center_c.y.abs() - bound_r > (center_c.z + bound_r) * half_h * 1.15
    {
        return;
    }

    let (sy, cy) = yaw_rad.sin_cos();
    let sun = weather.sun_dir();
    let lighting = weather.surface_lighting();
    let lighting = lighting.as_ref();
    let c_sh = cloud_ground_shadow(lighting, pos.x, pos.y);
    let ground_lin = albedo_to_linear(ground_bounce_rgb);
    let sky = weather.sky();
    let desert_fog_tint = is_desert_fog && weather.preset == WeatherPreset::Fair;
    let aerial = scene_aerial(weather, &sky, lighting, desert_fog_tint);
    let w_f = (width - 1) as f32;
    let h_f = (height - 1) as f32;
    let z_near = 0.28f32;
    let tree_h_world = (proto.height_m * scale).max(0.25);

    for prim in &proto.mesh.primitives {
        let mat = proto.mesh.materials.get(prim.material_index);
        let tex = mat
            .and_then(|m| m.texture_index)
            .and_then(|ti| proto.mesh.textures.get(ti));
        let base_c = mat.map(|m| m.base_color).unwrap_or([1.0, 1.0, 1.0, 1.0]);
        let cutoff = match mat.map(|m| m.alpha_mode) {
            Some(AlphaMode::Mask { cutoff }) => cutoff.max(0.50),
            _ => 0.0,
        };
        let is_fol = prim.is_foliage;

        let tris = prim.indices.len() / 3;
        for t in 0..tris {
            let mut raw = [ClipVert {
                cam_p: Vec3::ZERO,
                world_p: Vec3::ZERO,
                normal: Vec3::Z,
                uv: [0.0, 0.0],
                color: [1.0; 3],
            }; 3];
            for k in 0..3 {
                let v = &prim.vertices[prim.indices[t * 3 + k] as usize];
                let p = v.position;
                let n = v.normal;
                // Anchor tall tree root flares cleanly into soil (`-0.28 m`) so zero root spikes float above ground!
                let bury = if proto.is_birch || proto.is_conifer || proto.height_m > 4.0 {
                    0.28 * scale
                } else {
                    0.04
                };
                let wp = Vec3::new(
                    (p[0] * cy - p[1] * sy) * scale + pos.x,
                    (p[0] * sy + p[1] * cy) * scale + pos.y,
                    (p[2] - proto.min_z) * scale + pos.z - bury,
                );
                let wn = Vec3::new(n[0] * cy - n[1] * sy, n[0] * sy + n[1] * cy, n[2]).normalize_or_zero();
                // Convert glTF 2.0 LINEAR `Vertex.color * Material.base_color` -> sRGB albedo space!
                // (Prevents double-darkening 3D bark, birch, pine trunks, rainforest leaves & grass!)
                let sr = (v.color[0] * base_c[0]).max(0.0).powf(1.0 / 2.2) * tint[0];
                let sg = (v.color[1] * base_c[1]).max(0.0).powf(1.0 / 2.2) * tint[1];
                let sb = (v.color[2] * base_c[2]).max(0.0).powf(1.0 / 2.2) * tint[2];
                raw[k] = ClipVert {
                    cam_p: cam.world_to_cam(wp),
                    world_p: wp,
                    normal: wn,
                    uv: v.uv,
                    color: [sr.clamp(0.0, 1.35), sg.clamp(0.0, 1.35), sb.clamp(0.0, 1.35)],
                };
            }

            let mut clipped = [raw; 2];
            let n_tri = clip_triangle_near(raw, z_near, &mut clipped);
            for ct in &clipped[..n_tri] {
                let (x0, y0) = cam.cam_to_screen(ct[0].cam_p, width, height);
                let (x1, y1) = cam.cam_to_screen(ct[1].cam_p, width, height);
                let (x2, y2) = cam.cam_to_screen(ct[2].cam_p, width, height);
                if !(x0.is_finite()
                    && y0.is_finite()
                    && x1.is_finite()
                    && y1.is_finite()
                    && x2.is_finite()
                    && y2.is_finite())
                {
                    continue;
                }

                let min_x = x0.min(x1).min(x2).floor().max(0.0) as isize;
                let max_x = x0.max(x1).max(x2).ceil().min(w_f) as isize;
                let min_y = y0.min(y1).min(y2).floor().max(0.0) as isize;
                let max_y = y0.max(y1).max(y2).ceil().min(h_f) as isize;
                if min_x > max_x || min_y > max_y {
                    continue;
                }
                let area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
                if !area.is_finite() || area.abs() < 1e-4 {
                    continue;
                }
                let inv_a = 1.0 / area;
                let iz0 = 1.0 / ct[0].cam_p.z;
                let iz1 = 1.0 / ct[1].cam_p.z;
                let iz2 = 1.0 / ct[2].cam_p.z;

                for py in min_y..=max_y {
                    let fy = py as f32 + 0.5;
                    for px in min_x..=max_x {
                        let fx = px as f32 + 0.5;
                        let e0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * inv_a;
                        let e1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * inv_a;
                        let e2 = 1.0 - e0 - e1;
                        if e0 < -1e-4 || e1 < -1e-4 || e2 < -1e-4 {
                            continue;
                        }
                        let inv_z = e0 * iz0 + e1 * iz1 + e2 * iz2;
                        let z = 1.0 / inv_z;
                        let idx = py as usize * width + px as usize;
                        if z >= depth_buf[idx] {
                            continue;
                        }

                        // Perspective-correct interpolation weights
                        let b0 = e0 * iz0 * z;
                        let b1 = e1 * iz1 * z;
                        let b2 = e2 * iz2 * z;

                        let u = ct[0].uv[0] * b0 + ct[1].uv[0] * b1 + ct[2].uv[0] * b2;
                        let v = ct[0].uv[1] * b0 + ct[1].uv[1] * b1 + ct[2].uv[1] * b2;

                        let mut alb = [
                            ct[0].color[0] * b0 + ct[1].color[0] * b1 + ct[2].color[0] * b2,
                            ct[0].color[1] * b0 + ct[1].color[1] * b1 + ct[2].color[1] * b2,
                            ct[0].color[2] * b0 + ct[1].color[2] * b1 + ct[2].color[2] * b2,
                        ];

                        if let Some(tex_img) = tex {
                            let rgba = tex_img.sample_rgba(u, v);
                            if cutoff > 0.0 && rgba[3] < cutoff {
                                continue;
                            }
                            alb[0] *= rgba[0];
                            alb[1] *= rgba[1];
                            alb[2] *= rgba[2];
                        }

                        let wp = ct[0].world_p * b0 + ct[1].world_p * b1 + ct[2].world_p * b2;
                        let mut wn = (ct[0].normal * b0 + ct[1].normal * b1 + ct[2].normal * b2)
                            .normalize_or_zero();

                        let rel_h = ((wp.z - pos.z) / tree_h_world).clamp(0.0, 1.0);

                        // Procedural high-frequency furrowed bark relief on 3D trunks (crisp vertical plates + papery birch lenticels!)
                        if !is_fol {
                            if proto.is_birch {
                                let lent = fbm2(wp.x * 2.8 + wp.y * 2.8, wp.z * 16.0, 2, inst_seed ^ 0xB18C);
                                let fine_l = fbm2(wp.x * 11.0 + wp.y * 11.0, wp.z * 32.0, 1, inst_seed ^ 0xB18E);
                                let band = smoothstep(0.70, 0.82, lent);
                                let knot = smoothstep(0.82, 0.90, fbm2(wp.x * 2.8, wp.z * 3.2, 2, inst_seed ^ 0xB18D));
                                alb = lerp3([0.92, 0.91, 0.88], [0.18, 0.17, 0.16], (band * 0.50 + knot * 0.42 + fine_l * 0.08).clamp(0.0, 0.76));
                            } else {
                                let furrow = fbm2(wp.x * 13.0 + wp.y * 13.0, wp.z * 2.4, 3, inst_seed ^ 0xBA8C);
                                let plate = fbm2(wp.x * 26.0 + wp.y * 26.0, wp.z * 6.5, 2, inst_seed ^ 0xBA8D);
                                let k = 0.52 + 0.58 * furrow + 0.24 * (plate - 0.5);
                                let (r_m, g_m, b_m) = if proto.is_conifer {
                                    (0.96, 0.66, 0.46)
                                } else {
                                    (0.84, 0.74, 0.60)
                                };
                                alb[0] = (alb[0] * r_m * k).clamp(0.07, 0.74);
                                alb[1] = (alb[1] * g_m * k).clamp(0.05, 0.58);
                                alb[2] = (alb[2] * b_m * k).clamp(0.03, 0.46);
                            }
                        }

                        let view = (cam.pos - wp).normalize_or_zero();
                        if is_fol && wn.dot(view) < 0.0 {
                            wn = -wn;
                        }

                        let sh = shadow_map.sample_pcf(wp + sun * 0.25, 0.70) * c_sh;
                        let alb_lin = albedo_to_linear(alb);
                        let e_sun = lighting.sun_irradiance;
                        let col;
                        if is_fol {
                            // Wrapped foliage N·L, back-lit leaf translucency, sky light from the leaf's
                            // side blended with the open sky above (thin leaves see both), and a
                            // waxy cuticle glint.
                            let ndl_wrap = ((wn.dot(sun) + 0.42) / 1.42).clamp(0.0, 1.0);
                            let back = (-wn.dot(sun)).max(0.0) * 0.48
                                + ((-view).dot(sun).max(0.0)).powf(3.5) * 0.40;
                            let crown_ao = 0.64 + 0.36 * rel_h;
                            let leaf_spec = if cuticle_spec > 0.01 && sh > 0.25 {
                                let half_v = (sun + view).normalize_or_zero();
                                wn.dot(half_v).max(0.0).powf(26.0) * cuticle_spec * sh
                            } else {
                                0.0
                            };
                            let e_sky = (lighting.irradiance_over(wn, ground_lin) * 0.7
                                + lighting.irradiance_over(Vec3::Z, ground_lin) * 0.3)
                                * crown_ao;
                            let mut lin = alb_lin
                                * ((e_sun * (ndl_wrap * sh) + e_sun * Vec3::new(0.74, 0.96, 0.22) * (back * sh) + e_sky) / PI)
                                + e_sun * (leaf_spec * 0.3);
                            if proto.is_conifer && weather.snow_load > 0.12 && wn.z > 0.34 {
                                let sn = smoothstep(0.34, 0.78, wn.z) * weather.snow_load * 0.82;
                                let snow = lighting.lambert(Vec3::new(0.85, 0.88, 0.92), wn, ndl_wrap * sh, crown_ao);
                                lin = lin.lerp(snow, sn);
                            }
                            col = lin;
                        } else {
                            let ndl = wn.dot(sun).max(0.0);
                            let trunk_ao = 0.76 + 0.24 * rel_h;
                            let e = e_sun * (ndl * sh) + lighting.irradiance_over(wn, ground_lin) * trunk_ao;
                            col = alb_lin * (e / PI);
                        }

                        let ray_w = wp - cam.pos;
                        let dist = ray_w.length();
                        let ray_dir = ray_w / dist.max(1e-4);
                        color_buf[idx] = aerial.apply(col, cam.pos, ray_dir, dist, pos.z, &sky, lighting).to_array();
                        depth_buf[idx] = z;
                    }
                }
            }
        }
    }
}

/// Build calibrated `(street_cam, air_cam)` framing matching Reference Images 2–8 for every biome.
fn biome_street_and_air_cameras(world: &GeneratedBiomeWorld) -> (RenderCam, RenderCam) {
    let hf = &world.heightfield;
    let ws = world.profile.world_size_m;
    let wl = world.water_z_m.unwrap_or(-1000.0);
    let sample_h = |x: f32, y: f32| {
        sample_infinite_height(
            &world.profile,
            world.desert_erg.as_ref(),
            &world.highway,
            hf,
            world.water_z_m,
            x,
            y,
            world.seed,
            false,
        )
    };

    let street_cam = match world.profile.biome {
        WwfBiome::Mediterranean | WwfBiome::Mangroves if world.highway.enabled => {
            let sy = -ws * 0.22;
            let sx = world.highway.centerline_x(sy);
            let sz = sample_h(sx, sy).max(wl + 1.2) + 2.2;
            let ty = sy + 95.0;
            let tx = world.highway.centerline_x(ty);
            let tz = sample_h(tx, ty).max(wl + 1.2) + 2.0;
            RenderCam::look_at(Vec3::new(sx, sy, sz), Vec3::new(tx, ty, tz), 50.0, false, 1600.0)
        }
        WwfBiome::MontaneGrassland => {
            let sx = -ws * 0.08;
            let sy = -ws * 0.14;
            let sz = sample_h(sx, sy) + 2.2;
            let tx = sx + 75.0;
            let ty = sy + 52.0;
            let tz = sample_h(tx, ty) + 2.5;
            RenderCam::look_at(Vec3::new(sx, sy, sz), Vec3::new(tx, ty, tz), 50.0, false, 1800.0)
        }
        WwfBiome::TemperateConifer => {
            if world.weather.snow_load > 0.3 {
                // Exact Reference Image 8 overlook: low on bright snowbank crest with tall seedhead grass,
                // snow-dusted conifers flanking left/right, open olive valley & panoramic snowy mountain range!
                let sx = -ws * 0.04;
                let sy = -ws * 0.30;
                let sz = sample_h(sx, sy) + 1.85;
                let ty = sy + 260.0;
                let tz = sample_h(sx, ty) + 4.0;
                RenderCam::look_at(Vec3::new(sx, sy, sz), Vec3::new(sx, ty, tz), 48.0, false, 2600.0)
            } else {
                let sx = 0.0;
                let sy = -ws * 0.25;
                let sz = sample_h(sx, sy) + 2.0;
                let ty = sy + 160.0;
                let tz = sample_h(sx, ty) + 20.0;
                RenderCam::look_at(Vec3::new(sx, sy, sz), Vec3::new(sx, ty, tz), 48.0, false, 2400.0)
            }
        }
        WwfBiome::FloodedGrassland => {
            // Reference 09: sunlit grassy foreground bank looking out over shallow olive floodplain + leafy trees!
            let sx = -ws * 0.06;
            let sy = -ws * 0.16;
            let sz = sample_h(sx, sy).max(wl + 0.55) + 1.85;
            let ty = sy + 120.0;
            let tz = wl + 2.2;
            RenderCam::look_at(Vec3::new(sx, sy, sz), Vec3::new(sx + 8.0, ty, tz), 50.0, false, 1800.0)
        }
        WwfBiome::Desert => match world.profile.desert_sub {
            DesertSubBiome::SaharaDunes => {
                // Iconic `directed-desert` low-morning dune-sea perspective showing sunlit crests + shadowed troughs!
                let sx = 24.0;
                let sy = -180.0;
                let sz = sample_h(sx, sy) + 14.0;
                let ty = sy + 210.0;
                let tz = sample_h(sx + 12.0, ty) + 4.0;
                RenderCam::look_at(Vec3::new(sx, sy, sz), Vec3::new(sx + 12.0, ty, tz), 46.0, false, 2800.0)
            }
            DesertSubBiome::OasisErg => {
                let sx = 0.0;
                let sy = -135.0;
                let sz = sample_h(sx, sy) + 3.8;
                let ty = sy + 135.0;
                let tz = sample_h(sx, ty) + 5.5;
                RenderCam::look_at(Vec3::new(sx, sy, sz), Vec3::new(sx, ty, tz), 48.0, false, 2600.0)
            }
            _ => {
                let sx = if world.highway.enabled {
                    world.highway.centerline_x(-ws * 0.18) + 32.0
                } else {
                    0.0
                };
                let sy = -ws * 0.18;
                let sz = sample_h(sx, sy) + 2.1;
                let ty = sy + 150.0;
                let tz = sample_h(sx, ty) + 5.0;
                RenderCam::look_at(Vec3::new(sx, sy, sz), Vec3::new(sx, ty, tz), 50.0, false, 2600.0)
            }
        },
        WwfBiome::CoastalHeadland => {
            // Walk outward from the grassy headland toward the sea cliff to locate the exact
            // cliff rim for any seed, then stand on the sloping bluff ~36 m back overlooking the
            // jagged sea cliffs, foaming cove, distant cape, open ocean, and ~52% physical sky.
            let start = Vec2::new(-80.0, -140.0);
            let dir = Vec2::new(0.60, 0.80).normalize();
            let mut edge_d = 120.0f32;
            for step in 0..80 {
                let d = step as f32 * 4.0;
                let p = start + dir * d;
                if sample_h(p.x, p.y) < wl + 15.0 {
                    edge_d = d;
                    break;
                }
            }
            let cam_xy = start + dir * (edge_d - 38.0).max(0.0);
            let sz = sample_h(cam_xy.x, cam_xy.y).max(wl + 18.0) + 2.5;
            // Look slightly east of north across the cliff edge, surf cove, distant cape, and open sea.
            let look_dir = Vec2::new(0.28, 0.96).normalize();
            let tgt_xy = cam_xy + look_dir * 380.0;
            let tz = sz - 5.5;
            RenderCam::look_at(
                Vec3::new(cam_xy.x, cam_xy.y, sz),
                Vec3::new(tgt_xy.x, tgt_xy.y, tz),
                52.0,
                false,
                2600.0,
            )
        }
        _ => {
            let sx = if world.highway.enabled {
                world.highway.centerline_x(-ws * 0.16) + 34.0
            } else {
                0.0
            };
            let sy = -ws * 0.16;
            let sz = sample_h(sx, sy).max(wl + 0.9) + 2.1;
            let ty = sy + 95.0;
            let tz = sample_h(sx, ty).max(wl + 0.9) + 2.6;
            RenderCam::look_at(Vec3::new(sx, sy, sz), Vec3::new(sx, ty, tz), 50.0, false, 1800.0)
        }
    };

    let air_alt = (world.profile.relief_m * 1.35 + 145.0).clamp(155.0, 290.0);
    let air_sy = -ws * 0.34;
    let air_sx = if matches!(world.profile.biome, WwfBiome::Mangroves) {
        22.0
    } else {
        -ws * 0.05
    };
    let air_z = sample_h(air_sx, air_sy).max(wl) + air_alt;
    let mut air_tgt_z = sample_h(0.0, ws * 0.22).max(wl);
    if world.profile.biome == WwfBiome::BorealTaiga && world.weather.preset == WeatherPreset::Cloudy {
        // Reference Image 2: pitch aerial view gently upward so dramatic stratocumulus ceiling fills top 38%!
        air_tgt_z = air_z - 92.0;
    }
    let air_cam = if world.profile.biome == WwfBiome::CoastalHeadland {
        // Elevated coastal flight path looking back along the cliffs, surf line, bay, and open sea.
        let ax = 240.0;
        let ay = -340.0;
        let az = wl + 145.0;
        RenderCam::look_at(
            Vec3::new(ax, ay, az),
            Vec3::new(-95.0, 140.0, wl + 18.0),
            50.0,
            true,
            3200.0,
        )
    } else {
        RenderCam::look_at(
            Vec3::new(air_sx, air_sy, air_z),
            Vec3::new(0.0, ws * 0.24, air_tgt_z),
            48.0,
            true,
            2800.0,
        )
    };

    (street_cam, air_cam)
}

/// Export calibrated inside-world `(street_pos, street_target, street_fov_deg, air_pos, air_target, air_fov_deg)`
/// in canonical Z-up meters for external Apple Metal 3 `jolteon eval` & Blender/engine cameras.
pub fn biome_world_eval_cameras(
    world: &GeneratedBiomeWorld,
) -> ([f32; 3], [f32; 3], f32, [f32; 3], [f32; 3], f32) {
    let (s, a) = biome_street_and_air_cameras(world);
    let s_tgt = s.pos + s.forward * 120.0;
    let a_tgt = a.pos + a.forward * 280.0;
    (
        s.pos.to_array(),
        s_tgt.to_array(),
        s.fov_y_rad.to_degrees(),
        a.pos.to_array(),
        a_tgt.to_array(),
        a.fov_y_rad.to_degrees(),
    )
}

/// Bleed opaque leaf/frond RGB outward into transparent pixels (4 passes) so bilinear UV
/// filtering NEVER samples `[0, 0, 0]` black halo fringes around palm fronds, ferns, or leaf cards!
fn dilate_texture_rgb_bleed(tex: &mut TextureImage) {
    let w = tex.width as usize;
    let h = tex.height as usize;
    if w < 2 || h < 2 || tex.rgba.len() != w * h * 4 {
        return;
    }
    let mut filled = vec![false; w * h];
    for i in 0..w * h {
        filled[i] = tex.rgba[i * 4 + 3] >= 96;
    }
    for _pass in 0..4 {
        let prev = tex.rgba.clone();
        let prev_filled = filled.clone();
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if prev_filled[idx] {
                    continue;
                }
                let mut r_sum = 0u32;
                let mut g_sum = 0u32;
                let mut b_sum = 0u32;
                let mut cnt = 0u32;
                for dy in -1isize..=1 {
                    let ny = y as isize + dy;
                    if ny < 0 || ny >= h as isize {
                        continue;
                    }
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x as isize + dx;
                        if nx < 0 || nx >= w as isize {
                            continue;
                        }
                        let nidx = ny as usize * w + nx as usize;
                        if prev_filled[nidx] {
                            r_sum += prev[nidx * 4] as u32;
                            g_sum += prev[nidx * 4 + 1] as u32;
                            b_sum += prev[nidx * 4 + 2] as u32;
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    tex.rgba[idx * 4] = (r_sum / cnt) as u8;
                    tex.rgba[idx * 4 + 1] = (g_sum / cnt) as u8;
                    tex.rgba[idx * 4 + 2] = (b_sum / cnt) as u8;
                    filled[idx] = true;
                }
            }
        }
    }
}

/// Universal connected-component foliage card expander: scales every alpha-masked leaf/needle
/// cluster (whether 4-vert quad, 5-vert folded dihedral card, or multi-vert conifer shoot!) around
/// its own local centroid so EVERY conifer, spruce, pine & broadleaf tree forms a lush full crown!
fn inflate_foliage_cards(mesh: &mut FloraMesh, factor: f32) {
    if (factor - 1.0).abs() < 0.01 {
        return;
    }
    for prim in &mut mesh.primitives {
        if !prim.is_foliage || prim.vertices.is_empty() {
            continue;
        }
        let is_masked = mesh
            .materials
            .get(prim.material_index)
            .map(|m| matches!(m.alpha_mode, AlphaMode::Mask { .. }))
            .unwrap_or(false);
        if !is_masked {
            continue;
        }
        let nv = prim.vertices.len();
        let mut parent: Vec<usize> = (0..nv).collect();
        let find = |parent: &mut [usize], mut x: usize| -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };
        for tri in prim.indices.chunks_exact(3) {
            let a = find(&mut parent, tri[0] as usize);
            let b = find(&mut parent, tri[1] as usize);
            let c = find(&mut parent, tri[2] as usize);
            if a != b {
                parent[b] = a;
            }
            if a != c {
                parent[c] = a;
            }
        }
        let mut sum = vec![Vec3::ZERO; nv];
        let mut cnt = vec![0u32; nv];
        for i in 0..nv {
            let r = find(&mut parent, i);
            sum[r] += Vec3::from(prim.vertices[i].position);
            cnt[r] += 1;
        }
        for i in 0..nv {
            let r = find(&mut parent, i);
            let c_n = cnt[r];
            // Only expand individual leaf/needle cards (3..=36 verts per card), never a whole welded tree
            if (3..=36).contains(&c_n) {
                let cen = sum[r] / c_n as f32;
                let p = Vec3::from(prim.vertices[i].position);
                prim.vertices[i].position = (cen + (p - cen) * factor).to_array();
            }
        }
    }
}

/// Gracefully slim overly wide woodland prototypes horizontally (`x, y *= xy_scale`) keeping all
/// branches and foliage 100% attached for tall slender birch, pine, spruce & rainforest columns!
fn slim_tree_xy(mesh: &mut FloraMesh, xy_scale: f32) {
    if (xy_scale - 1.0).abs() < 0.01 {
        return;
    }
    for prim in &mut mesh.primitives {
        for v in &mut prim.vertices {
            v.position[0] *= xy_scale;
            v.position[1] *= xy_scale;
        }
    }
}

/// Build the real 3D `FloraMesh` prototype cache for a biome (plus a 3D `rootcause-geology` rock!).
fn build_biome_3d_prototypes(world: &GeneratedBiomeWorld) -> (BTreeMap<String, MeshProto>, Option<MeshProto>) {
    let mut map: BTreeMap<String, MeshProto> = BTreeMap::new();
    for rule in &world.profile.species {
        if map.contains_key(rule.species) {
            continue;
        }
        let Some(sp) = SpeciesPreset::parse(rule.species) else {
            continue;
        };
        let mut tp = TreeParams::preset(sp, world.seed ^ 0x3D00 ^ (map.len() as u64 * 97));
        tp.age = 0.80;
        // Generate at true biome target height so McMahon allometry yields anatomically slender trunks (never fat 2.3× scaled saplings!)
        tp.height_m = Some(0.5 * (rule.min_height_m + rule.max_height_m));
        tp.snow_load = world.weather.snow_load;
        if world.profile.biome == WwfBiome::TemperateBroadleaf {
            tp.season = Season::Summer;
        }
        let gen = generate_flora(&tp);
        // Preserve 100% of foliage cards! Never strip leaves via QEM decimation on canopy trees!
        let mut mesh = gen.mesh;
        // Graceful slender trunks for tall forest columns (silver birch, boreal pine/spruce, redwood, rainforest!)
        if matches!(
            sp,
            SpeciesPreset::SilverBirch
                | SpeciesPreset::ScotsPine
                | SpeciesPreset::NorwaySpruce
                | SpeciesPreset::CoastalRedwood
                | SpeciesPreset::EuropeanLarch
                | SpeciesPreset::TropicalBroadleaf
        ) {
            let slim = match sp {
                SpeciesPreset::SilverBirch => 0.56,
                SpeciesPreset::TropicalBroadleaf | SpeciesPreset::ScotsPine | SpeciesPreset::NorwaySpruce => 0.66,
                _ => 0.72,
            };
            slim_tree_xy(&mut mesh, slim);
        }
        // Skip artificial card inflation on natively high-density species (`norway_spruce`, `scots_pine`,
        // `mangrove_stilt` now emit lush multi-spray feathery needles & fine coastal leaf clusters!)
        if matches!(rule.stratum, "canopy" | "subcanopy")
            && !matches!(
                sp,
                SpeciesPreset::NorwaySpruce
                    | SpeciesPreset::ScotsPine
                    | SpeciesPreset::MangroveStilt
                    | SpeciesPreset::TropicalPalm
                    | SpeciesPreset::Banana
                    | SpeciesPreset::SaguaroCactus
                    | SpeciesPreset::JoshuaYucca
            )
        {
            let inflate = if rule.shape_kind == 1 { 1.55 } else { 1.48 };
            inflate_foliage_cards(&mut mesh, inflate);
        }
        // Eliminate alpha-border black halos on every leaf/frond card texture before rasterization!
        for tex in &mut mesh.textures {
            dilate_texture_rgb_bleed(tex);
        }
        let aabb = mesh.aabb();
        let h_m = (aabb.max.z - aabb.min.z).max(0.2);
        let r_m = (aabb.max.x - aabb.min.x)
            .max(aabb.max.y - aabb.min.y)
            .max(0.2)
            * 0.5;
        map.insert(
            rule.species.to_string(),
            MeshProto {
                mesh,
                min_z: aabb.min.z,
                height_m: h_m,
                radius_m: r_m,
                is_birch: rule.shape_kind == 7
                    || (world.profile.biome == WwfBiome::TemperateBroadleaf && rule.stratum == "canopy"),
                is_conifer: rule.shape_kind == 1,
            },
        );
    }

    // Real 3D rock prototype for rocky/arid/alpine/tundra/coastal biomes (`directed-desert` rocks + sea-cliff boulders!)
    let rock_proto = match world.profile.biome {
        WwfBiome::Tundra
        | WwfBiome::MontaneGrassland
        | WwfBiome::Mediterranean
        | WwfBiome::Desert
        | WwfBiome::CoastalHeadland => {
            if world.profile.biome == WwfBiome::Desert
                && matches!(
                    world.profile.desert_sub,
                    DesertSubBiome::SaharaDunes | DesertSubBiome::OasisErg
                )
            {
                None
            } else {
                let preset = match world.profile.biome {
                    WwfBiome::Desert => RockPreset::Sandstone,
                    WwfBiome::Mediterranean => RockPreset::Limestone,
                    _ => RockPreset::Granite,
                };
                let mut rp = RockParams::preset(preset, world.seed ^ 0x80CC);
                rp.size_m = 1.6;
                rp.resolution = 16;
                rp.moss = if world.profile.biome == WwfBiome::Desert { 0.0 } else { 0.15 };
                let rock = generate_rock("boulder", &rp);
                let aabb = rock.mesh.aabb();
                Some(MeshProto {
                    mesh: rock.mesh,
                    min_z: aabb.min.z,
                    height_m: (aabb.max.z - aabb.min.z).max(0.3),
                    radius_m: (aabb.max.x - aabb.min.x).max(0.3) * 0.5,
                    is_birch: false,
                    is_conifer: false,
                })
            }
        }
        _ => None,
    };

    (map, rock_proto)
}

// ─────────────────────────────────────────────────────────────────────────────
// SmartImposter 1-Box Raymarched Forest (10,000–25,000+ Mid/Far & Aerial Trees
// + 2D Spatial-Grid Crisp Directional Tree Shadows!)
// ─────────────────────────────────────────────────────────────────────────────

struct SmartImposterSpecies {
    bake: SmartImposterBake,
    min_z: f32,
    height_m: f32,
    min_h: f32,
    max_h: f32,
    is_birch: bool,
    is_conifer: bool,
    is_shrub: bool,
}

#[derive(Clone, Copy)]
struct SmartImposterInst {
    species_idx: u16,
    origin_w: Vec3,
    sin_yaw: f32,
    cos_yaw: f32,
    scale: f32,
    inv_scale: f32,
    aabb_min_w: Vec3,
    aabb_max_w: Vec3,
    crown_center_w: Vec3,
    tint: [f32; 3],
}

struct SmartImposterShadowGrid {
    min_x: f32,
    min_y: f32,
    cell_m: f32,
    inv_cell: f32,
    nx: usize,
    ny: usize,
    offsets: Vec<u32>,
    indices: Vec<u32>,
    max_tree_h: f32,
}

struct SmartImposterForest {
    instances: Vec<SmartImposterInst>,
    shadow_grid: SmartImposterShadowGrid,
    max_cover_dist_m: f32,
}

impl SmartImposterShadowGrid {
    fn empty() -> Self {
        Self {
            min_x: 0.0,
            min_y: 0.0,
            cell_m: 16.0,
            inv_cell: 1.0 / 16.0,
            nx: 0,
            ny: 0,
            offsets: vec![0],
            indices: Vec::new(),
            max_tree_h: 0.0,
        }
    }

    fn build(instances: &[SmartImposterInst], cell_m: f32) -> Self {
        if instances.is_empty() {
            return Self::empty();
        }
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut max_h = 4.0f32;
        for inst in instances {
            min_x = min_x.min(inst.aabb_min_w.x);
            min_y = min_y.min(inst.aabb_min_w.y);
            max_x = max_x.max(inst.aabb_max_w.x);
            max_y = max_y.max(inst.aabb_max_w.y);
            max_h = max_h.max(inst.aabb_max_w.z - inst.aabb_min_w.z);
        }
        let inv_cell = 1.0 / cell_m;
        let nx = (((max_x - min_x) * inv_cell).ceil() as usize + 1).clamp(1, 256);
        let ny = (((max_y - min_y) * inv_cell).ceil() as usize + 1).clamp(1, 256);
        let n_cells = nx * ny;
        let mut counts = vec![0u32; n_cells];

        for inst in instances {
            let x0 = (((inst.aabb_min_w.x - min_x) * inv_cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let x1 = (((inst.aabb_max_w.x - min_x) * inv_cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let y0 = (((inst.aabb_min_w.y - min_y) * inv_cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let y1 = (((inst.aabb_max_w.y - min_y) * inv_cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            for cy in y0..=y1 {
                let row = cy * nx;
                for cx in x0..=x1 {
                    counts[row + cx] += 1;
                }
            }
        }

        let mut offsets = vec![0u32; n_cells + 1];
        for c in 0..n_cells {
            offsets[c + 1] = offsets[c] + counts[c];
        }
        let total = offsets[n_cells] as usize;
        let mut indices = vec![0u32; total];
        let mut cursor = offsets[..n_cells].to_vec();

        for (idx, inst) in instances.iter().enumerate() {
            let x0 = (((inst.aabb_min_w.x - min_x) * inv_cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let x1 = (((inst.aabb_max_w.x - min_x) * inv_cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let y0 = (((inst.aabb_min_w.y - min_y) * inv_cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let y1 = (((inst.aabb_max_w.y - min_y) * inv_cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            for cy in y0..=y1 {
                let row = cy * nx;
                for cx in x0..=x1 {
                    let c = row + cx;
                    indices[cursor[c] as usize] = idx as u32;
                    cursor[c] += 1;
                }
            }
        }

        Self {
            min_x,
            min_y,
            cell_m,
            inv_cell,
            nx,
            ny,
            offsets,
            indices,
            max_tree_h: max_h,
        }
    }
}

impl SmartImposterForest {
    fn empty() -> Self {
        Self {
            instances: Vec::new(),
            shadow_grid: SmartImposterShadowGrid::empty(),
            max_cover_dist_m: 0.0,
        }
    }

    /// Trace a crisp directional sun shadow ray through the 2D CSR spatial grid of 10,000+
    /// 1-Box SmartImposter trees (`shadow_val` when occluded, `1.0` when sunlit).
    #[inline]
    fn trace_sun_shadow(
        &self,
        species: &[SmartImposterSpecies],
        p: Vec3,
        sun: Vec3,
        skip_idx: Option<usize>,
        shadow_val: f32,
    ) -> f32 {
        if self.instances.is_empty() || sun.z <= 0.06 {
            return 1.0;
        }
        let g = &self.shadow_grid;
        let max_t = (g.max_tree_h / sun.z.max(0.18)).clamp(14.0, 62.0);
        let step_t = (g.cell_m * 0.72).max(6.0);
        let mut t = 0.0f32;
        let mut last_cell = usize::MAX;

        while t <= max_t {
            let q = p + sun * t;
            let cx_i = ((q.x - g.min_x) * g.inv_cell).floor() as isize;
            let cy_i = ((q.y - g.min_y) * g.inv_cell).floor() as isize;
            if cx_i >= 0 && cy_i >= 0 && (cx_i as usize) < g.nx && (cy_i as usize) < g.ny {
                let c = cy_i as usize * g.nx + cx_i as usize;
                if c != last_cell {
                    last_cell = c;
                    let lo = g.offsets[c] as usize;
                    let hi = g.offsets[c + 1] as usize;
                    for &id_u32 in &g.indices[lo..hi] {
                        let id = id_u32 as usize;
                        if Some(id) == skip_idx {
                            continue;
                        }
                        let inst = &self.instances[id];
                        let Some((t0, t1)) = intersect_ray_aabb(p, sun, inst.aabb_min_w, inst.aabb_max_w) else {
                            continue;
                        };
                        if t1 <= 0.08 || t0 > max_t {
                            continue;
                        }
                        let sp = &species[inst.species_idx as usize];
                        let rel = p - inst.origin_w;
                        let ro_l = Vec3::new(
                            (rel.x * inst.cos_yaw + rel.y * inst.sin_yaw) * inst.inv_scale,
                            (-rel.x * inst.sin_yaw + rel.y * inst.cos_yaw) * inst.inv_scale,
                            rel.z * inst.inv_scale,
                        );
                        let rd_l = Vec3::new(
                            sun.x * inst.cos_yaw + sun.y * inst.sin_yaw,
                            -sun.x * inst.sin_yaw + sun.y * inst.cos_yaw,
                            sun.z,
                        );
                        if march_smart_impostor_shadow(&sp.bake, ro_l, rd_l, 12) < 0.5 {
                            return shadow_val;
                        }
                    }
                }
            }
            t += step_t;
        }
        1.0
    }
}

/// Bake compact `6×6` (`36`-view, `56×56` px/cell) `SmartImposterBake` atlases directly from
/// each biome's real 3D woody `FloraMesh` prototypes (reused across both `street` and `air` views!).
fn build_smart_imposter_species(
    world: &GeneratedBiomeWorld,
    protos: &BTreeMap<String, MeshProto>,
) -> Vec<SmartImposterSpecies> {
    if matches!(
        world.profile.biome,
        WwfBiome::MontaneGrassland | WwfBiome::Tundra | WwfBiome::CoastalHeadland
    ) || (world.profile.biome == WwfBiome::Desert
        && world.profile.desert_sub == DesertSubBiome::SaharaDunes)
    {
        return Vec::new();
    }

    let allow_shrub = matches!(
        world.profile.biome,
        WwfBiome::Desert | WwfBiome::Mediterranean | WwfBiome::Savanna | WwfBiome::FloodedGrassland
    );
    let mut seen: BTreeMap<&'static str, bool> = BTreeMap::new();
    let mut out = Vec::new();

    for rule in &world.profile.species {
        if rule.stratum == "ground" {
            continue;
        }
        if rule.stratum == "shrub" && !allow_shrub {
            continue;
        }
        if seen.contains_key(rule.species) {
            continue;
        }
        let Some(proto) = protos.get(rule.species) else {
            continue;
        };
        seen.insert(rule.species, true);
        let bake = bake_smart_impostor_aabb(&proto.mesh, 6, 56);
        out.push(SmartImposterSpecies {
            bake,
            min_z: proto.min_z,
            height_m: proto.height_m,
            min_h: rule.min_height_m,
            max_h: rule.max_height_m,
            is_birch: proto.is_birch,
            is_conifer: proto.is_conifer,
            is_shrub: rule.stratum == "shrub",
        });
    }

    out
}

/// Compute tight world-space rotated AABB for an instanced `SmartImposterBake`.
#[inline]
fn rotated_world_aabb(
    aabb_min: Vec3,
    aabb_max: Vec3,
    origin_w: Vec3,
    sin_yaw: f32,
    cos_yaw: f32,
    scale: f32,
) -> (Vec3, Vec3) {
    let xs = [aabb_min.x * scale, aabb_max.x * scale];
    let ys = [aabb_min.y * scale, aabb_max.y * scale];
    let mut mn_x = f32::INFINITY;
    let mut mx_x = f32::NEG_INFINITY;
    let mut mn_y = f32::INFINITY;
    let mut mx_y = f32::NEG_INFINITY;
    for &lx in &xs {
        for &ly in &ys {
            let rx = lx * cos_yaw - ly * sin_yaw + origin_w.x;
            let ry = lx * sin_yaw + ly * cos_yaw + origin_w.y;
            mn_x = mn_x.min(rx);
            mx_x = mx_x.max(rx);
            mn_y = mn_y.min(ry);
            mx_y = mx_y.max(ry);
        }
    }
    (
        Vec3::new(mn_x, mn_y, origin_w.z + aabb_min.z * scale),
        Vec3::new(mx_x, mx_y, origin_w.z + aabb_max.z * scale),
    )
}

/// Populate a deterministic, frustum-culled `10,000–25,000+` tree `SmartImposterForest`
/// covering receding mid/far landscapes (`street`) or the full aerial panorama (`air`).
fn build_smart_imposter_forest(
    world: &GeneratedBiomeWorld,
    species: &[SmartImposterSpecies],
    cam: &RenderCam,
    mesh_handoff_m: f32,
) -> SmartImposterForest {
    if species.is_empty() {
        return SmartImposterForest::empty();
    }

    let profile = &world.profile;
    let ws = profile.world_size_m;
    let half_ws = ws * 0.5;
    let stats = world.heightfield.stats();
    let relief = stats.relief_m.max(1.0);
    let seed = world.seed;
    let is_winter_hero =
        profile.biome == WwfBiome::TemperateConifer && world.weather.snow_load > 0.3;

    // Biome-calibrated world spacing (`cell_m`), coverage density & max slope
    let (cell_m, density_bias, max_slope, max_cover_dist_m) = match profile.biome {
        WwfBiome::TropicalMoist => (9.6, 0.96, 48.0, 1280.0),
        WwfBiome::TropicalDry => (9.4, 0.78, 44.0, 1280.0),
        WwfBiome::TropicalConifer => (8.8, 0.92, 46.0, 1300.0),
        WwfBiome::TemperateBroadleaf => (8.6, 0.97, 44.0, 1280.0),
        WwfBiome::TemperateConifer => (8.2, 0.95, 46.0, 1400.0),
        WwfBiome::BorealTaiga => (7.8, 0.97, 42.0, 1380.0),
        WwfBiome::Savanna => (12.8, 0.85, 36.0, 1280.0),
        WwfBiome::TemperateGrassland => (8.8, 0.92, 34.0, 1260.0),
        WwfBiome::FloodedGrassland => (9.0, 0.84, 34.0, 1240.0),
        WwfBiome::Mediterranean => (7.8, 0.88, 43.0, 1260.0),
        WwfBiome::Desert => match profile.desert_sub {
            DesertSubBiome::OasisErg => (13.5, 0.56, 26.0, 520.0),
            _ => (10.5, 0.44, 24.0, 980.0),
        },
        WwfBiome::Mangroves => (7.6, 0.97, 36.0, 1260.0),
        _ => return SmartImposterForest::empty(),
    };

    let fwd_xy = Vec2::new(cam.forward.x, cam.forward.y).normalize_or_zero();
    let right_xy = Vec2::new(cam.right.x, cam.right.y).normalize_or_zero();
    let half_h = (cam.fov_y_rad * 0.5).tan();
    let half_w = half_h * 1.65; // generous wide-panel aspect margin

    // Compute world XY bounding rectangle of the camera frustum + sunward shadow-caster margin
    let sun_xy = Vec2::new(world.weather.sun_dir().x, world.weather.sun_dir().y);
    let cam_xy = Vec2::new(cam.pos.x, cam.pos.y);
    let min_d = if cam.is_aerial { -30.0 } else { mesh_handoff_m };
    let corners = [
        cam_xy + fwd_xy * min_d - right_xy * (min_d.abs() * half_w + 95.0),
        cam_xy + fwd_xy * min_d + right_xy * (min_d.abs() * half_w + 95.0),
        cam_xy + fwd_xy * max_cover_dist_m - right_xy * (max_cover_dist_m * half_w + 95.0),
        cam_xy + fwd_xy * max_cover_dist_m + right_xy * (max_cover_dist_m * half_w + 95.0),
    ];
    let mut b_min_x = f32::INFINITY;
    let mut b_max_x = f32::NEG_INFINITY;
    let mut b_min_y = f32::INFINITY;
    let mut b_max_y = f32::NEG_INFINITY;
    for c in corners {
        b_min_x = b_min_x.min(c.x).min(c.x + sun_xy.x * 48.0);
        b_max_x = b_max_x.max(c.x).max(c.x + sun_xy.x * 48.0);
        b_min_y = b_min_y.min(c.y).min(c.y + sun_xy.y * 48.0);
        b_max_y = b_max_y.max(c.y).max(c.y + sun_xy.y * 48.0);
    }

    let gx0 = (b_min_x / cell_m).floor() as i32;
    let gx1 = (b_max_x / cell_m).ceil() as i32;
    let gy0 = (b_min_y / cell_m).floor() as i32;
    let gy1 = (b_max_y / cell_m).ceil() as i32;

    let canopy_ids: Vec<usize> = species
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.is_shrub)
        .map(|(i, _)| i)
        .collect();
    let shrub_ids: Vec<usize> = species
        .iter()
        .enumerate()
        .filter(|(_, s)| s.is_shrub)
        .map(|(i, _)| i)
        .collect();

    let wl = world.water_z_m.unwrap_or(-1000.0);
    let min_above_water = match profile.biome {
        WwfBiome::Mangroves => -0.08,
        WwfBiome::FloodedGrassland => 0.08,
        _ => 0.62,
    };

    let mut instances = Vec::with_capacity(28_000);
    let max_instances = 46_000usize;

    for gy in gy0..=gy1 {
        let gy_f = gy as f32;
        for gx in gx0..=gx1 {
            if instances.len() >= max_instances {
                break;
            }
            let gx_f = gx as f32;
            let jx = 0.10 + 0.80 * hash21(gx_f, gy_f, seed ^ 0x51A1_0001);
            let jy = 0.10 + 0.80 * hash21(gx_f, gy_f, seed ^ 0x51A1_0002);
            let wx = (gx_f + jx) * cell_m;
            let wy = (gy_f + jy) * cell_m;

            let rel = Vec2::new(wx - cam.pos.x, wy - cam.pos.y);
            let fwd_d = rel.dot(fwd_xy);
            if fwd_d < min_d || fwd_d > max_cover_dist_m {
                continue;
            }
            let lat = rel.dot(right_xy).abs();
            let max_lat = fwd_d.max(20.0) * half_w + if cam.is_aerial { 110.0 } else { 42.0 };
            if lat > max_lat {
                continue;
            }

            if world.highway.enabled && world.highway.clearance_dist_m(wx, wy) < 2.2 {
                continue;
            }

            // Desert OasisErg: organic fbm-warped wadi oasis nestled in the dune hollow (zero circular cookie-cutter!)
            if profile.biome == WwfBiome::Desert && profile.desert_sub == DesertSubBiome::OasisErg {
                let nx = wx / half_ws;
                let ny = wy / half_ws;
                let warp = (fbm2(wx * 0.014, wy * 0.014, 3, seed ^ 0x0A51) - 0.5) * 0.14;
                let oval_d = (nx * 0.72).hypot((ny + 0.18) * 1.25) + warp;
                if oval_d > 0.21 {
                    continue;
                }
            }

            // Keep winter overlook foreground snowbank & sunlit central olive valley open (Ref Image 8!)
            if is_winter_hero && !cam.is_aerial && fwd_d < 210.0 && lat < 44.0 {
                continue;
            }

            let wz = sample_infinite_height(
                profile,
                world.desert_erg.as_ref(),
                &world.highway,
                &world.heightfield,
                world.water_z_m,
                wx,
                wy,
                seed,
                false,
            );
            if world.water_z_m.is_some() && wz < wl + min_above_water {
                continue;
            }

            // Alpine timberline above snowy mountain peaks in winter conifer hero
            if is_winter_hero {
                let h_norm = ((wz - stats.min_z_m) / relief).clamp(0.0, 1.0);
                if h_norm > 0.67 {
                    continue;
                }
            }

            let nrm = sample_infinite_normal(
                profile,
                world.desert_erg.as_ref(),
                &world.highway,
                &world.heightfield,
                world.water_z_m,
                wx,
                wy,
                3.5,
                seed,
                false,
            );
            let slope_deg = nrm.z.clamp(0.0, 1.0).acos().to_degrees();
            if slope_deg >= max_slope {
                continue;
            }

            let woody =
                sample_sub_biome_woody_mask(wx, wy, ws, profile.clearing_freq, seed);
            let clear_thresh = if profile.biome == WwfBiome::TemperateGrassland {
                (profile.clearing_threshold - 0.11).max(0.55)
            } else {
                profile.clearing_threshold
            };
            let clearing_mask = smoothstep(
                (clear_thresh - 0.05).max(0.0),
                (clear_thresh + 0.07).min(1.0),
                woody,
            );
            let slope_fade = 1.0 - smoothstep((max_slope - 10.0).max(8.0), max_slope, slope_deg);

            let presence = if profile.biome == WwfBiome::Savanna {
                let river_n = (fbm2(wx * 0.0045, wy * 0.0045, 3, seed ^ 0x771) - 0.5).abs();
                let strip = 1.0 - smoothstep(0.02, 0.08, river_n);
                (0.11 + strip * 0.68) * slope_fade
            } else if profile.biome == WwfBiome::Desert && profile.desert_sub == DesertSubBiome::OasisErg {
                0.34 * slope_fade
            } else if profile.biome == WwfBiome::Desert {
                (0.28 + 0.42 * woody) * slope_fade * density_bias
            } else {
                clearing_mask * slope_fade * density_bias
            };
            if presence < 0.02 {
                continue;
            }

            let h_prob = hash21(gx_f, gy_f, seed ^ 0x51A1_0003);
            if h_prob > presence {
                continue;
            }

            // Pick species deterministically
            let h_sp = hash21(gx_f, gy_f, seed ^ 0x51A1_0004);
            let sp_idx = if profile.biome == WwfBiome::Desert
                && profile.desert_sub != DesertSubBiome::OasisErg
                && !shrub_ids.is_empty()
            {
                if h_sp < 0.78 || canopy_ids.is_empty() {
                    shrub_ids[((h_sp * 97.0) as usize) % shrub_ids.len()]
                } else {
                    canopy_ids[((h_sp * 53.0) as usize) % canopy_ids.len()]
                }
            } else if !canopy_ids.is_empty() && (shrub_ids.is_empty() || h_sp < 0.80) {
                canopy_ids[((h_sp * 97.0) as usize) % canopy_ids.len()]
            } else if !shrub_ids.is_empty() {
                shrub_ids[((h_sp * 97.0) as usize) % shrub_ids.len()]
            } else {
                0
            };

            let sp = &species[sp_idx];
            let h_sz = hash21(gx_f, gy_f, seed ^ 0x51A1_0005);
            let h_yaw = hash21(gx_f, gy_f, seed ^ 0x51A1_0006);
            let h_col = hash21(gx_f, gy_f, seed ^ 0x51A1_0007);
            let patch_v = fbm2(wx * 0.012, wy * 0.012, 2, seed ^ 0x51A1_0008);

            let target_h = lerp(sp.min_h, sp.max_h, h_sz) * (0.86 + 0.30 * patch_v);
            let scale = (target_h / sp.height_m.max(0.25)).clamp(0.42, 1.90);
            let yaw = h_yaw * std::f32::consts::TAU;
            let (sin_yaw, cos_yaw) = yaw.sin_cos();
            let bury = if sp.is_shrub { 0.08 } else { 0.35 * scale };
            let origin_w = Vec3::new(wx, wy, wz - sp.min_z * scale - bury);
            let (aabb_min_w, aabb_max_w) = rotated_world_aabb(
                sp.bake.aabb_min,
                sp.bake.aabb_max,
                origin_w,
                sin_yaw,
                cos_yaw,
                scale,
            );
            let crown_center_w = Vec3::new(
                0.5 * (aabb_min_w.x + aabb_max_w.x),
                0.5 * (aabb_min_w.y + aabb_max_w.y),
                lerp(aabb_min_w.z, aabb_max_w.z, 0.58),
            );

            // Natural per-tree chlorophyll + sunlit-crown tint variation calibrated per biome
            let v = (h_col - 0.5) * 0.22 + (patch_v - 0.5) * 0.16;
            let base_tint = match profile.biome {
                WwfBiome::TemperateBroadleaf if cam.is_aerial => [0.96, 1.08, 0.56],
                WwfBiome::TropicalMoist => [0.76, 0.94, 0.64],
                WwfBiome::TropicalDry => [0.80, 0.90, 0.68],
                WwfBiome::TropicalConifer => [0.74, 0.86, 0.72],
                WwfBiome::Mangroves => [0.88, 1.04, 0.76],
                WwfBiome::BorealTaiga => [0.70, 0.80, 0.68],
                WwfBiome::TemperateConifer => [0.72, 0.82, 0.70],
                WwfBiome::Mediterranean => [0.78, 0.86, 0.68],
                WwfBiome::TemperateGrassland => [0.74, 0.86, 0.66],
                WwfBiome::Desert if profile.desert_sub != DesertSubBiome::OasisErg => [0.76, 0.78, 0.56],
                _ => [0.88, 0.92, 0.84],
            };
            let tint = [
                (base_tint[0] * (1.0 + v * 0.90)).clamp(0.45, 1.25),
                (base_tint[1] * (1.0 + v * 0.82)).clamp(0.48, 1.28),
                (base_tint[2] * (1.0 + v * 0.50)).clamp(0.38, 1.15),
            ];

            instances.push(SmartImposterInst {
                species_idx: sp_idx as u16,
                origin_w,
                sin_yaw,
                cos_yaw,
                scale,
                inv_scale: 1.0 / scale,
                aabb_min_w,
                aabb_max_w,
                crown_center_w,
                tint,
            });
        }
    }

    let shadow_grid = SmartImposterShadowGrid::build(&instances, 16.0);
    SmartImposterForest {
        instances,
        shadow_grid,
        max_cover_dist_m,
    }
}

/// Parallel screen-banded 1-Box SmartImposter raymarching pass (renders 10,000–25,000+ trees
/// front-to-back with early-Z rejection, exact volumetric crown normals, backlit SSS,
/// inter-tree + cloud shadows, conifer snow caps, and aerial perspective!).
#[allow(clippy::too_many_arguments)]
fn render_smart_imposter_forest_pass(
    color_buf: &mut [[f32; 3]],
    depth_buf: &mut [f32],
    width: usize,
    height: usize,
    cam: &RenderCam,
    weather: &WorldWeather,
    species: &[SmartImposterSpecies],
    forest: &SmartImposterForest,
    ground_bounce_rgb: [f32; 3],
    min_z_m: f32,
    is_desert_fog: bool,
) {
    if forest.instances.is_empty() || species.is_empty() {
        return;
    }

    #[derive(Clone, Copy)]
    struct ScreenImpBox {
        inst_idx: u32,
        min_x: u16,
        max_x: u16,
        min_y: u16,
        max_y: u16,
        min_cam_z: f32,
    }

    let w_f = (width - 1) as f32;
    let h_f = (height - 1) as f32;
    let mut visible: Vec<ScreenImpBox> = Vec::with_capacity(forest.instances.len());

    for (idx, inst) in forest.instances.iter().enumerate() {
        let mn = inst.aabb_min_w;
        let mx = inst.aabb_max_w;
        let xs = [mn.x, mx.x];
        let ys = [mn.y, mx.y];
        let zs = [mn.z, mx.z];

        let mut sx_min = f32::INFINITY;
        let mut sx_max = f32::NEG_INFINITY;
        let mut sy_min = f32::INFINITY;
        let mut sy_max = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;

        for &x in &xs {
            for &y in &ys {
                for &z in &zs {
                    let cp = cam.world_to_cam(Vec3::new(x, y, z));
                    min_z = min_z.min(cp.z);
                    max_z = max_z.max(cp.z);
                    if cp.z > 0.35 {
                        let (sx, sy) = cam.cam_to_screen(cp, width, height);
                        sx_min = sx_min.min(sx);
                        sx_max = sx_max.max(sx);
                        sy_min = sy_min.min(sy);
                        sy_max = sy_max.max(sy);
                    }
                }
            }
        }
        if max_z <= 0.35 || min_z >= cam.max_dist || !sx_min.is_finite() {
            continue;
        }
        let ix0 = sx_min.floor().max(0.0) as isize;
        let ix1 = sx_max.ceil().min(w_f) as isize;
        let iy0 = sy_min.floor().max(0.0) as isize;
        let iy1 = sy_max.ceil().min(h_f) as isize;
        if ix0 > ix1 || iy0 > iy1 {
            continue;
        }
        visible.push(ScreenImpBox {
            inst_idx: idx as u32,
            min_x: ix0 as u16,
            max_x: ix1 as u16,
            min_y: iy0 as u16,
            max_y: iy1 as u16,
            min_cam_z: min_z.max(0.35),
        });
    }

    // Front-to-back sort maximizes early-Z rejection across overlapping forest canopies!
    visible.sort_by(|a, b| a.min_cam_z.total_cmp(&b.min_cam_z));

    let sun = weather.sun_dir();
    let aspect = width as f32 / height as f32;
    let lighting = weather.surface_lighting();
    let lighting = lighting.as_ref();
    let ground_lin = albedo_to_linear(ground_bounce_rgb);
    let sky = weather.sky();
    let desert_fog_tint = is_desert_fog && weather.preset == WeatherPreset::Fair;
    let aerial = scene_aerial(weather, &sky, lighting, desert_fog_tint);
    let visible_slice = visible.as_slice();

    let shade_band = |y0: usize, y1: usize, c_band: &mut [[f32; 3]], d_band: &mut [f32]| {
        for b in visible_slice {
            let by0 = b.min_y as usize;
            let by1 = b.max_y as usize;
            if by1 < y0 || by0 >= y1 {
                continue;
            }
            let py_lo = by0.max(y0);
            let py_hi = by1.min(y1 - 1);
            let px_lo = b.min_x as usize;
            let px_hi = b.max_x as usize;

            let inst_idx = b.inst_idx as usize;
            let inst = &forest.instances[inst_idx];
            let sp = &species[inst.species_idx as usize];
            let steps = if b.min_cam_z < 180.0 { 16 } else { 12 };
            let c_sh = cloud_ground_shadow(lighting, inst.origin_w.x, inst.origin_w.y);

            // Transform camera origin into instance local space ONCE per box!
            let rel_o = cam.pos - inst.origin_w;
            let ro_l = Vec3::new(
                (rel_o.x * inst.cos_yaw + rel_o.y * inst.sin_yaw) * inst.inv_scale,
                (-rel_o.x * inst.sin_yaw + rel_o.y * inst.cos_yaw) * inst.inv_scale,
                rel_o.z * inst.inv_scale,
            );

            for py in py_lo..=py_hi {
                let ndc_y = 1.0 - 2.0 * (py as f32 + 0.5) / height as f32;
                let row_off = (py - y0) * width;
                for px in px_lo..=px_hi {
                    let idx_local = row_off + px;
                    if d_band[idx_local] <= b.min_cam_z {
                        continue;
                    }
                    let ndc_x = 2.0 * (px as f32 + 0.5) / width as f32 - 1.0;
                    let rd = cam.ray_dir(ndc_x, ndc_y, aspect);
                    let rd_l = Vec3::new(
                        rd.x * inst.cos_yaw + rd.y * inst.sin_yaw,
                        -rd.x * inst.sin_yaw + rd.y * inst.cos_yaw,
                        rd.z,
                    );

                    let Some(hit) = raymarch_smart_impostor(&sp.bake, ro_l, rd_l, steps) else {
                        continue;
                    };
                    let t_world = hit.t * inst.scale;
                    let wp = cam.pos + rd * t_world;
                    let z_cam = (wp - cam.pos).dot(cam.forward);
                    if z_cam >= d_band[idx_local] {
                        continue;
                    }

                    // Rotate baked world normal + blend with macro crown-dome normal for rich, noise-free 3D volume!
                    let n_rot = Vec3::new(
                        hit.normal.x * inst.cos_yaw - hit.normal.y * inst.sin_yaw,
                        hit.normal.x * inst.sin_yaw + hit.normal.y * inst.cos_yaw,
                        hit.normal.z,
                    )
                    .normalize_or_zero();
                    let dome_n = (wp - inst.crown_center_w).normalize_or_zero();
                    let far_dome_w = lerp(0.44, 0.74, smoothstep(80.0, 260.0, t_world));
                    let mut wn = (n_rot * (1.0 - far_dome_w) + dome_n * far_dome_w).normalize_or_zero();
                    let view = -rd;
                    let is_fol = hit.translucency > 0.15;
                    if is_fol && wn.dot(view) < 0.0 {
                        wn = -wn;
                    }

                    // Inter-tree canopy shadow ray + volumetric cloud ground shadow!
                    let sh_nb =
                        forest.trace_sun_shadow(species, wp + sun * 0.65, sun, Some(inst_idx), 0.22);
                    let sh = sh_nb * c_sh;

                    let mut alb = [
                        (hit.albedo_srgb[0] * inst.tint[0]).clamp(0.02, 1.10),
                        (hit.albedo_srgb[1] * inst.tint[1]).clamp(0.02, 1.12),
                        (hit.albedo_srgb[2] * inst.tint[2]).clamp(0.02, 1.05),
                    ];
                    if !is_fol && sp.is_birch {
                        alb = lerp3(alb, [0.88, 0.87, 0.84], 0.65);
                    }

                    let alb_lin = albedo_to_linear(alb);
                    let e_sun = lighting.sun_irradiance;
                    let col;
                    if is_fol {
                        let ndl_wrap = ((wn.dot(sun) + 0.34) / 1.34).clamp(0.0, 1.0);
                        let back = (-wn.dot(sun)).max(0.0) * 0.24
                            + ((-view).dot(sun).max(0.0)).powf(4.0) * 0.18;
                        let crown_ao = 0.34 + 0.66 * hit.sky_vis;
                        let e_sky = (lighting.irradiance_over(wn, ground_lin) * 0.7
                            + lighting.irradiance_over(Vec3::Z, ground_lin) * 0.3)
                            * crown_ao;
                        let mut lin = alb_lin
                            * ((e_sun * (ndl_wrap * sh)
                                + e_sun * Vec3::new(0.68, 0.90, 0.18) * (back * sh * hit.translucency)
                                + e_sky)
                                / PI);
                        if sp.is_conifer && weather.snow_load > 0.12 && hit.snow_mask > 0.42 {
                            // Subtle snowy bough-tip dusting — keeps distant alpine conifer belts rich dark green.
                            let sn = smoothstep(0.42, 0.86, hit.snow_mask) * weather.snow_load * 0.44;
                            let snow = lighting.lambert(Vec3::new(0.82, 0.85, 0.90), wn, ndl_wrap * sh, crown_ao);
                            lin = lin.lerp(snow, sn);
                        }
                        col = lin;
                    } else {
                        let ndl = wn.dot(sun).max(0.0);
                        let trunk_ao = 0.58 + 0.42 * hit.sky_vis;
                        let e = e_sun * (ndl * sh) + lighting.irradiance_over(wn, ground_lin) * trunk_ao;
                        col = alb_lin * (e / PI);
                    }

                    let ray_dir = (wp - cam.pos).normalize_or(Vec3::X);
                    c_band[idx_local] = aerial.apply(col, cam.pos, ray_dir, t_world, min_z_m, &sky, lighting).to_array();
                    d_band[idx_local] = z_cam;
                }
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = std::thread::available_parallelism()
            .map(|p| p.get().clamp(1, 8))
            .unwrap_or(4);
        let chunk = (height + threads - 1) / threads;
        std::thread::scope(|sc| {
            let mut c_rem = color_buf;
            let mut d_rem = depth_buf;
            let mut y0 = 0usize;
            while y0 < height {
                let rh = chunk.min(height - y0);
                let n_px = rh * width;
                let (cc, cr) = c_rem.split_at_mut(n_px);
                let (dc, dr) = d_rem.split_at_mut(n_px);
                c_rem = cr;
                d_rem = dr;
                let ys = y0;
                let ye = y0 + rh;
                sc.spawn(move || {
                    shade_band(ys, ye, cc, dc);
                });
                y0 = ye;
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        shade_band(0, height, color_buf, depth_buf);
    }
}

/// Parallel 2-ring Horizon Contact SSAO + 1-Bounce Screen-Space Canopy/Ground GI (`SSGI`).
///
/// Uses Jimenez (2014) Interleaved Gradient Noise per-pixel rotation across a tight contact ring
/// (`r = 2.4 * ssaa`) and a medium canopy/crevice bounce ring (`r = 7.5 * ssaa`), range-gated
/// against distant silhouettes so foreground trees never create dark halos against sky or valleys.
/// When combined with `2×2` SSAA, each final pixel integrates 32 rotated horizon + GI directions!
fn apply_contact_ssao_and_bounced_gi(
    color_buf: &[[f32; 3]],
    depth_buf: &[f32],
    width: usize,
    height: usize,
    cam: &RenderCam,
    ssaa_scale: usize,
) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; width * height];
    let w_i = width as isize;
    let h_i = height as isize;
    let r_tight = 2.4 * ssaa_scale as f32;
    let r_wide = 7.4 * ssaa_scale as f32;
    let sky_z = cam.max_dist * 0.96;
    let base_ao_str = if cam.is_aerial { 0.42 } else { 0.54 };
    let base_gi_str = if cam.is_aerial { 0.14 } else { 0.22 };

    let shade_row = |py: usize, out_row: &mut [[f32; 3]]| {
        let row_off = py * width;
        for px in 0..width {
            let idx = row_off + px;
            let c0 = color_buf[idx];
            let z0 = depth_buf[idx];
            if z0 >= sky_z || !z0.is_finite() {
                out_row[px] = c0;
                continue;
            }

            let ign = (52.982_918 * (0.067_110_56 * px as f32 + 0.005_837_15 * py as f32).fract()).fract();
            let base_ang = ign * std::f32::consts::TAU;
            let ao_range = (0.68 + z0 * 0.036).clamp(0.68, 9.5);
            let ao_bias = 0.045 + z0 * 0.003;
            let gi_range = (2.4 + z0 * 0.095).clamp(2.4, 24.0);

            let mut occ_sum = 0.0f32;
            let mut gi_sum = [0.0f32; 3];
            let mut gi_w = 0.0f32;

            for k in 0..8usize {
                let (rad, ang) = if k < 4 {
                    (r_tight, base_ang + (k as f32) * std::f32::consts::FRAC_PI_2)
                } else {
                    (
                        r_wide,
                        base_ang + std::f32::consts::FRAC_PI_4 + ((k - 4) as f32) * std::f32::consts::FRAC_PI_2,
                    )
                };
                let (sa, ca) = ang.sin_cos();
                let qx = (px as isize + (ca * rad).round() as isize).clamp(0, w_i - 1) as usize;
                let qy = (py as isize + (sa * rad).round() as isize).clamp(0, h_i - 1) as usize;
                let nidx = qy * width + qx;
                let zn = depth_buf[nidx];
                if zn >= sky_z || !zn.is_finite() {
                    continue;
                }
                let dz = z0 - zn;
                if dz > ao_bias && dz < ao_range {
                    let w = smoothstep(ao_bias, ao_range * 0.34, dz)
                        * (1.0 - smoothstep(ao_range * 0.46, ao_range, dz));
                    occ_sum += if k < 4 { w * 1.15 } else { w * 0.85 };
                }
                let adz = dz.abs();
                if adz < gi_range {
                    let gw = 1.0 - smoothstep(gi_range * 0.25, gi_range, adz);
                    let cn = color_buf[nidx];
                    // Soft-cap neighbor bounce energy so HDR specular spikes don't bleed halos into crevices.
                    gi_sum[0] += cn[0].clamp(0.0, 2.0) * gw;
                    gi_sum[1] += cn[1].clamp(0.0, 2.0) * gw;
                    gi_sum[2] += cn[2].clamp(0.0, 2.0) * gw;
                    gi_w += gw;
                }
            }

            let dist_fade = 1.0 - smoothstep(140.0, 540.0, z0);
            let ao_str = base_ao_str * (0.45 + 0.55 * dist_fade);
            let ao = (1.0 - (occ_sum / 8.0) * ao_str).clamp(0.48, 1.0);
            let ao_lin = ao.powf(2.2);

            let gi_str = base_gi_str * dist_fade;
            let luma0 = (0.2126 * c0[0] + 0.7152 * c0[1] + 0.0722 * c0[2]).max(0.0);
            // Energy-conserving bounce room in linear HDR: shadowed crevices receive rich indirect
            // color bleed while bright highlights and specular glitter pass through unclamped.
            let gi_room = 1.0 / (1.0 + luma0 * 1.4);
            let inv_gi = if gi_w > 1e-4 { 1.0 / gi_w } else { 0.0 };

            let mut res = [0.0f32; 3];
            for c in 0..3 {
                let bounce = gi_sum[c] * inv_gi;
                res[c] = (c0[c] * ao_lin + bounce * (0.20 + 0.80 * c0[c].min(1.0)) * gi_str * gi_room).max(0.0);
            }
            out_row[px] = res;
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = std::thread::available_parallelism()
            .map(|p| p.get().clamp(1, 8))
            .unwrap_or(4);
        let chunk = (height + threads - 1) / threads;
        std::thread::scope(|sc| {
            let mut rem = out.as_mut_slice();
            let mut y0 = 0usize;
            while y0 < height {
                let rh = chunk.min(height - y0);
                let (band, rest) = rem.split_at_mut(rh * width);
                rem = rest;
                let ys = y0;
                sc.spawn(move || {
                    for dy in 0..rh {
                        let lo = dy * width;
                        shade_row(ys + dy, &mut band[lo..lo + width]);
                    }
                });
                y0 += rh;
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        for py in 0..height {
            let lo = py * width;
            shade_row(py, &mut out[lo..lo + width]);
        }
    }

    out
}

/// Render a single view of a `GeneratedBiomeWorld` (infinite raymarched terrain/water + real 3D
/// `FloraMesh` foreground + `768×768` 3D sun shadow map + `10,000+` 1-box `SmartImposter` mid/far
/// & aerial forest raymarching + crisp spatial-grid directional tree shadows + Contact SSAO & SSGI!).
#[allow(clippy::too_many_arguments)]
fn render_biome_single_view(
    world: &GeneratedBiomeWorld,
    protos: &BTreeMap<String, MeshProto>,
    rock_proto: Option<&MeshProto>,
    imp_species: &[SmartImposterSpecies],
    cam: &RenderCam,
    width: usize,
    height: usize,
    ssaa_scale: usize,
) -> Vec<[f32; 3]> {
    let is_desert = world.profile.biome == WwfBiome::Desert;
    let stats = world.heightfield.stats();
    let ground_bounce_rgb = if world.weather.snow_load > 0.35 || world.profile.snow_cover > 0.5 {
        [0.82, 0.87, 0.94]
    } else {
        lerp3(world.profile.ground_primary_rgb, world.profile.ground_clearing_rgb, 0.45)
    };

    // ── Aerial View: Full 10,000–25,000+ SmartImposter 1-Box Forest + Crisp Directional Tree Shadows! ──
    if cam.is_aerial {
        let smart_forest = build_smart_imposter_forest(world, imp_species, cam, 0.0);
        let sf_opt = if smart_forest.instances.is_empty() {
            None
        } else {
            Some(&smart_forest)
        };
        let (mut color_buf, mut depth_buf) = render_terrain_and_water_pass(
            &world.profile,
            world.desert_erg.as_ref(),
            &world.highway,
            &world.weather,
            &world.pbr_materials,
            &world.heightfield,
            world.water_z_m,
            None,
            sf_opt,
            imp_species,
            cam,
            width,
            height,
            world.seed,
            false,
        );
        if !smart_forest.instances.is_empty() {
            render_smart_imposter_forest_pass(
                &mut color_buf,
                &mut depth_buf,
                width,
                height,
                cam,
                &world.weather,
                imp_species,
                &smart_forest,
                ground_bounce_rgb,
                stats.min_z_m,
                is_desert,
            );
        }
        return apply_contact_ssao_and_bounced_gi(&color_buf, &depth_buf, width, height, cam, ssaa_scale);
    }

    // ── Street / Eye-Level Hybrid: Real 3D `FloraMesh` (Near) + `10,000+` 1-Box `SmartImposter` (Mid/Far)! ──
    let is_winter_hero =
        world.profile.biome == WwfBiome::TemperateConifer && world.weather.snow_load > 0.3;
    let mesh_handoff_m = if is_winter_hero {
        76.0
    } else if world.profile.biome == WwfBiome::Desert {
        if world.profile.desert_sub == DesertSubBiome::OasisErg {
            50.0
        } else {
            56.0
        }
    } else if world.profile.biome == WwfBiome::Savanna {
        66.0
    } else {
        60.0
    };
    let sample_h = |x: f32, y: f32| {
        sample_infinite_height(
            &world.profile,
            world.desert_erg.as_ref(),
            &world.highway,
            &world.heightfield,
            world.water_z_m,
            x,
            y,
            world.seed,
            false,
        )
    };

    struct Inst3D<'a> {
        proto: &'a MeshProto,
        pos: Vec3,
        yaw_rad: f32,
        scale: f32,
        tint: [f32; 3],
        dist: f32,
        seed: u64,
        cast_shadow: bool,
    }
    let mut draws: Vec<Inst3D<'_>> = Vec::with_capacity(420);

    // 1. Pull real scattered ecosystem instances inside the near 3D hero zone (`2.4 .. mesh_handoff_m`)
    let max_3d_d = if imp_species.is_empty() {
        140.0
    } else {
        mesh_handoff_m + 4.0
    };
    for inst in &world.instances {
        let pos = Vec3::from(inst.position_m);
        let d = (pos - cam.pos).dot(cam.forward);
        if d <= 2.4 || d > max_3d_d {
            continue;
        }
        let lat = (pos - cam.pos).dot(cam.right).abs();
        if lat > d * 0.92 + 10.0 {
            continue;
        }
        // Never let a single canopy trunk fill the center of the lens
        if (inst.stratum == "canopy" || inst.stratum == "subcanopy") && d < 12.5 && lat < 4.8 {
            continue;
        }
        if matches!(
            world.profile.biome,
            WwfBiome::TropicalMoist | WwfBiome::TropicalConifer | WwfBiome::BorealTaiga
        ) && (inst.stratum == "canopy" || inst.stratum == "subcanopy")
            && (d < 15.5 || (world.profile.biome == WwfBiome::TropicalConifer && inst.species == "live_oak" && d < 28.0))
        {
            continue;
        }
        if world.profile.biome == WwfBiome::Desert
            && world.profile.desert_sub == DesertSubBiome::OasisErg
            && (d < 14.0 || inst.species == "fern")
        {
            continue;
        }
        if world.profile.biome == WwfBiome::TemperateConifer
            && (inst.stratum == "canopy" || inst.stratum == "subcanopy")
            && (d < 34.0
                || (world.weather.snow_load <= 0.3 && d < 52.0 && lat < 10.0)
                || (world.weather.snow_load > 0.3 && (d < 34.0 || lat < 20.0)))
        {
            continue;
        }
        if world.profile.biome == WwfBiome::TemperateGrassland
            && (inst.stratum == "canopy" || inst.stratum == "subcanopy")
        {
            continue;
        }
        if world.profile.biome == WwfBiome::FloodedGrassland
            && ((d < 38.0 && inst.stratum == "canopy") || inst.stratum == "subcanopy")
        {
            continue;
        }
        if world.profile.biome == WwfBiome::Savanna
            && d < 42.0
            && (inst.stratum == "canopy" || inst.stratum == "subcanopy")
        {
            continue;
        }
        if world.profile.biome == WwfBiome::MontaneGrassland && inst.stratum != "ground" {
            continue;
        }
        if world.profile.biome == WwfBiome::Desert
            && world.profile.desert_sub != DesertSubBiome::OasisErg
            && d < 18.0
            && inst.species == "saguaro_cactus"
        {
            continue;
        }
        if let Some(proto) = protos.get(&inst.species) {
            let v = (hash21(pos.x, pos.y, inst.seed) - 0.5) * 0.16;
            let sp_tint = if world.profile.biome == WwfBiome::Desert
                && world.profile.desert_sub != DesertSubBiome::OasisErg
                && inst.stratum == "shrub"
            {
                [0.76, 0.80, 0.58]
            } else {
                [1.0, 1.0, 1.0]
            };
            draws.push(Inst3D {
                proto,
                pos,
                yaw_rad: inst.yaw_deg.to_radians(),
                scale: (inst.height_m / proto.height_m).clamp(0.35, 2.2),
                tint: [
                    (1.0 + v) * sp_tint[0],
                    (1.0 + v * 0.8) * sp_tint[1],
                    (1.0 + v * 0.5) * sp_tint[2],
                ],
                dist: d,
                seed: inst.seed,
                cast_shadow: inst.stratum != "ground",
            });
            if draws.len() >= 220 {
                break;
            }
        }
    }

    // 2. Curated biome-authentic near-camera 3D flora & 3D boulder placement!
    if !world.profile.species.is_empty() {
        let mut rng = DeterministicRng::new(world.seed ^ 0x3D_F02E);
        let wl = world.water_z_m.unwrap_or(-1000.0);
        let fwd_xy = Vec2::new(cam.forward.x, cam.forward.y).normalize_or_zero();
        let right_xy = Vec2::new(cam.right.x, cam.right.y).normalize_or_zero();
        let is_winter_hero =
            world.profile.biome == WwfBiome::TemperateConifer && world.weather.snow_load > 0.3;

        let pick_stratum = |st: &str, idx: usize| -> Option<&BiomeSpeciesRule> {
            let m: Vec<&BiomeSpeciesRule> = world
                .profile
                .species
                .iter()
                .filter(|r| r.stratum == st)
                .collect();
            if m.is_empty() {
                None
            } else {
                Some(m[idx % m.len()])
            }
        };

        let fg_count = match world.profile.biome {
            WwfBiome::Desert if world.profile.desert_sub == DesertSubBiome::SaharaDunes => 0,
            WwfBiome::Desert if world.profile.desert_sub == DesertSubBiome::OasisErg => 18,
            WwfBiome::Desert => 175, // dense foreground desert grass + muted sage creosote + saguaro + yucca (Ref 6!)
            WwfBiome::Tundra => 92,
            WwfBiome::TemperateGrassland => 340, // dense low rolling sunlit prairie sea (Ref 08!)
            WwfBiome::MontaneGrassland => 250, // dense silvery tussocks on steep mountain slope (Ref 10!)
            WwfBiome::TropicalMoist => 92, // dappled fern understory + dark humus floor + tall slender trunks (Ref 01!)
            WwfBiome::TropicalConifer => 95, // open sunlit grassy slope + tall slender upright highland pines (Ref 03!)
            WwfBiome::TemperateBroadleaf => 68,
            WwfBiome::BorealTaiga => 52, // well-spaced slender pine/spruce columns with blue sky breaks (Ref 06!)
            WwfBiome::TemperateConifer if is_winter_hero => 78,
            WwfBiome::TemperateConifer => 95, // open sunlit meadow foreground + forest edge & blue sky/ridge (Ref 05!)
            WwfBiome::Savanna => 210, // lush dry savanna grass + compact bushes + horizon acacias (Ref 07!)
            WwfBiome::FloodedGrassland => 115, // grassy bank + open olive wetland + compact distant trees (Ref 09!)
            WwfBiome::CoastalHeadland => 170, // windswept dry coastal grass tufts & low headland scrub
            _ => 85,
        };

        for i in 0..fg_count {
            let is_oasis = world.profile.biome == WwfBiome::Desert
                && world.profile.desert_sub == DesertSubBiome::OasisErg;
            let min_d = if is_winter_hero && i < 42 {
                1.9 // tall golden seedhead grass right on the snowy foreground crest (Ref 8!)
            } else if is_winter_hero {
                34.0
            } else if is_oasis {
                16.0
            } else if world.profile.biome == WwfBiome::TropicalMoist && i < 42 {
                4.2 // dappled foreground rainforest fern & shrub floor (Ref 01!)
            } else if world.profile.biome == WwfBiome::TropicalConifer && i < 56 {
                3.6 // dappled sunny highland grass carpet (Ref 03!)
            } else if world.profile.biome == WwfBiome::TemperateConifer && !is_winter_hero && i < 52 {
                3.2 // open sunlit alpine meadow foreground (Ref 05!)
            } else if world.profile.biome == WwfBiome::TemperateConifer && !is_winter_hero {
                35.0
            } else if matches!(
                world.profile.biome,
                WwfBiome::TemperateGrassland
                    | WwfBiome::Savanna
                    | WwfBiome::MontaneGrassland
                    | WwfBiome::CoastalHeadland
            ) {
                2.6
            } else if world.profile.biome == WwfBiome::Desert && i >= 12 {
                3.2
            } else if matches!(
                world.profile.biome,
                WwfBiome::TropicalMoist | WwfBiome::TropicalConifer | WwfBiome::BorealTaiga
            ) {
                14.5
            } else if matches!(
                world.profile.biome,
                WwfBiome::TropicalDry | WwfBiome::TemperateBroadleaf
            ) {
                10.5
            } else {
                5.5
            };
            let max_d = if is_winter_hero && i < 42 {
                6.2
            } else if is_winter_hero {
                105.0
            } else if is_oasis {
                48.0
            } else if world.profile.biome == WwfBiome::TropicalMoist && i < 42 {
                26.0
            } else if world.profile.biome == WwfBiome::TropicalConifer && i < 56 {
                32.0
            } else if world.profile.biome == WwfBiome::TemperateConifer && !is_winter_hero && i < 52 {
                30.0
            } else if world.profile.biome == WwfBiome::TemperateGrassland {
                48.0
            } else {
                68.0
            };
            let fwd_d = rng.range_f32(min_d, max_d);
            let mut lat = rng.range_f32(-fwd_d * 0.82, fwd_d * 0.82);
            // Keep wide panoramic olive valley & snowy mountain range open on Reference Image 8 winter overlook!
            if is_winter_hero && i >= 42 && lat.abs() < 20.0 {
                lat = if i % 2 == 0 { 20.0 + lat.abs() } else { -20.0 - lat.abs() };
            }
            // Keep left-side sky & distant mountain ridge visible on Reference 05 temperate conifer meadow!
            if world.profile.biome == WwfBiome::TemperateConifer
                && !is_winter_hero
                && i >= 52
                && lat < -6.0
                && fwd_d < 52.0
            {
                lat = lat.abs() + 4.0;
            }
            let p_xy = Vec2::new(cam.pos.x, cam.pos.y) + fwd_xy * fwd_d + right_xy * lat;

            if world.highway.clearance_dist_m(p_xy.x, p_xy.y) < 0.3 {
                continue;
            }
            let z = sample_h(p_xy.x, p_xy.y);
            if world.water_z_m.is_some()
                && z < wl
                    + if matches!(
                        world.profile.biome,
                        WwfBiome::Mangroves | WwfBiome::FloodedGrassland
                    ) {
                        -0.12
                    } else if world.profile.biome == WwfBiome::CoastalHeadland {
                        5.5
                    } else {
                        0.35
                    }
            {
                continue;
            }
            if world.profile.biome == WwfBiome::CoastalHeadland {
                let n_chk = sample_infinite_normal(
                    &world.profile,
                    world.desert_erg.as_ref(),
                    &world.highway,
                    &world.heightfield,
                    world.water_z_m,
                    p_xy.x,
                    p_xy.y,
                    2.5,
                    world.seed,
                    false,
                );
                if n_chk.z < 0.87 {
                    continue; // keep grass/scrub off steep exposed basalt sea cliffs
                }
            }

            let rule_opt = match world.profile.biome {
                WwfBiome::TropicalMoist => {
                    if i < 28 {
                        pick_stratum("shrub", i) // dappled rainforest fern clusters with dark humus between (Ref 01!)
                    } else if i < 42 {
                        pick_stratum("ground", i)
                    } else if i < 48 {
                        pick_stratum("subcanopy", 0) // banana accent fronds
                    } else {
                        pick_stratum("canopy", i)
                    }
                }
                WwfBiome::TropicalConifer => {
                    if i < 56 {
                        pick_stratum("ground", i) // open sunlit highland grass slope (Ref 03!)
                    } else {
                        // Tall slender upright pines — zero low gnarled oak blocking the lens!
                        world.profile.species.iter().find(|r| r.species == "scots_pine")
                    }
                }
                WwfBiome::TemperateGrassland | WwfBiome::MontaneGrassland => pick_stratum("ground", i),
                WwfBiome::Tundra => {
                    if i % 8 == 0 {
                        pick_stratum("shrub", i)
                    } else {
                        pick_stratum("ground", i)
                    }
                }
                WwfBiome::Savanna => {
                    if fwd_d > 42.0 && i % 24 == 0 {
                        pick_stratum("canopy", i) // distant flat-topped horizon acacias (Ref 07!)
                    } else if i % 9 == 0 {
                        pick_stratum("shrub", i)
                    } else {
                        pick_stratum("ground", i)
                    }
                }
                WwfBiome::TemperateConifer => {
                    if is_winter_hero && i < 42 {
                        pick_stratum("ground", i)
                    } else if !is_winter_hero && i < 52 {
                        pick_stratum("ground", i) // sunlit foreground meadow tufts (Ref 05!)
                    } else {
                        pick_stratum("canopy", i)
                    }
                }
                WwfBiome::FloodedGrassland => {
                    if fwd_d < 22.0 {
                        pick_stratum("ground", i) // open grassy marsh bank & sedges (Ref 09!)
                    } else if fwd_d > 38.0 && i % 3 == 0 {
                        pick_stratum("canopy", i) // compact rounded wetland trees in mid-distance!
                    } else if i % 5 == 0 {
                        pick_stratum("shrub", i)
                    } else {
                        pick_stratum("ground", i)
                    }
                }
                WwfBiome::Desert => match world.profile.desert_sub {
                    DesertSubBiome::OasisErg => {
                        if i < 10 {
                            pick_stratum("canopy", 0) // slender 3D desert oasis palms casting crisp sand shadows (Ref 6!)
                        } else {
                            pick_stratum("ground", i) // low subtle desert grass tufts (zero giant star-ferns!)
                        }
                    }
                    _ => {
                        let n_sag = if world.profile.desert_sub == DesertSubBiome::Gypsum { 4 } else { 2 };
                        if i < n_sag {
                            world.profile.species.iter().find(|r| r.species == "saguaro_cactus")
                        } else if i < n_sag + 5 {
                            world.profile.species.iter().find(|r| r.species == "joshua_yucca")
                        } else if i % 3 == 0 {
                            pick_stratum("shrub", i)
                        } else {
                            pick_stratum("ground", i)
                        }
                    }
                },
                WwfBiome::TemperateBroadleaf => {
                    if i % 8 == 0 && fwd_d > 14.0 {
                        pick_stratum("shrub", i)
                    } else {
                        pick_stratum("canopy", i)
                    }
                }
                WwfBiome::BorealTaiga => {
                    if i % 3 == 0 {
                        pick_stratum("ground", i)
                    } else {
                        pick_stratum("canopy", i)
                    }
                }
                WwfBiome::Mangroves => {
                    if i % 3 == 0 {
                        pick_stratum("subcanopy", i)
                    } else {
                        pick_stratum("canopy", i)
                    }
                }
                WwfBiome::CoastalHeadland => {
                    if i % 14 == 0 && fwd_d > 10.0 {
                        pick_stratum("shrub", i)
                    } else {
                        pick_stratum("ground", i)
                    }
                }
                _ => Some(&world.profile.species[i % world.profile.species.len()]),
            };
            let Some(rule) = rule_opt else {
                continue;
            };
            if world.highway.enabled
                && (rule.stratum == "canopy" || rule.stratum == "subcanopy")
                && world.highway.clearance_dist_m(p_xy.x, p_xy.y) < 3.4
            {
                continue;
            }
            let Some(proto) = protos.get(rule.species) else {
                continue;
            };

            let age = rng.range_f32(0.55, 1.0);
            let mut h = lerp(rule.min_height_m, rule.max_height_m, age);
            let mut pz = z;
            let mut extra_tint = [1.0f32, 1.0, 1.0];
            if is_winter_hero && i < 42 {
                // Tall delicate warm golden-straw seedhead grass rising across the snowbank lens (Ref 8!)
                pz = z;
                h = rng.range_f32(0.95, 1.65);
                extra_tint = [1.24, 1.08, 0.66];
            } else if world.profile.biome == WwfBiome::TemperateGrassland {
                // Low-to-medium soft sunlit golden-green meadow turf (Ref 08 — never giant dark spiky fans!)
                h = rng.range_f32(0.32, 0.68);
                extra_tint = [1.14, 1.16, 0.78];
            } else if world.profile.biome == WwfBiome::Savanna && rule.stratum == "ground" {
                h = rng.range_f32(0.28, 0.62);
                extra_tint = [1.18, 1.08, 0.76];
            } else if world.profile.biome == WwfBiome::MontaneGrassland {
                // Pale silvery-sage feathery alpine tussock grass (Ref 10!)
                h = rng.range_f32(0.32, 0.65);
                extra_tint = [1.14, 1.18, 1.06];
            } else if world.profile.biome == WwfBiome::Tundra && rule.stratum == "ground" {
                // Warm golden-straw arctic sedges poking through undulating snow (Ref 11!)
                extra_tint = [1.16, 1.12, 0.80];
            } else if world.profile.biome == WwfBiome::Desert && rule.stratum == "shrub" {
                // Authentic muted olive-sage desert creosote & sagebrush (Ref 6!)
                h *= rng.range_f32(1.05, 1.38);
                extra_tint = [0.76, 0.80, 0.58];
            } else if world.profile.biome == WwfBiome::Desert && rule.stratum == "ground" {
                h = rng.range_f32(0.24, 0.54);
                extra_tint = [1.18, 1.08, 0.74];
            } else if world.profile.biome == WwfBiome::TropicalMoist && rule.stratum == "shrub" {
                // Deep shaded rainforest emerald ferns so floor looks natural and dappled (Ref 01!)
                h *= rng.range_f32(0.70, 1.05);
                extra_tint = [0.68, 0.80, 0.60];
            } else if world.profile.biome == WwfBiome::Mangroves {
                extra_tint = [1.08, 1.24, 0.94];
            } else if world.profile.biome == WwfBiome::CoastalHeadland {
                if rule.stratum == "shrub" {
                    h = rng.range_f32(0.42, 0.82);
                    extra_tint = [0.76, 0.78, 0.54];
                } else {
                    h = rng.range_f32(0.24, 0.58);
                    extra_tint = [1.38, 1.15, 0.62];
                }
            }
            let v = rng.range_f32(-0.08, 0.08);
            draws.push(Inst3D {
                proto,
                pos: Vec3::new(p_xy.x, p_xy.y, pz),
                yaw_rad: rng.range_f32(0.0, std::f32::consts::TAU),
                scale: (h / proto.height_m).clamp(0.32, 2.6),
                tint: [
                    (1.0 + v) * extra_tint[0],
                    (1.0 + v * 0.8) * extra_tint[1],
                    (1.0 + v * 0.5) * extra_tint[2],
                ],
                dist: fwd_d,
                seed: rng.next_u64(),
                cast_shadow: rule.stratum != "ground",
            });
        }

        // Scatter real 3D geology boulders on rocky biomes (Tundra, Montane, Mediterranean, Desert pans!)
        if let Some(rproto) = rock_proto {
            let is_tundra = world.profile.biome == WwfBiome::Tundra;
            let n_rocks = if is_tundra { 10 } else { 14 };
            for r in 0..n_rocks {
                let fd = rng.range_f32(8.0, 52.0);
                let lat = rng.range_f32(-fd * 0.65, fd * 0.65);
                let p_xy = Vec2::new(cam.pos.x, cam.pos.y) + fwd_xy * fd + right_xy * lat;
                if world.highway.clearance_dist_m(p_xy.x, p_xy.y) < 1.2 {
                    continue;
                }
                let z = sample_h(p_xy.x, p_xy.y);
                if world.profile.biome == WwfBiome::CoastalHeadland && z < wl + 4.5 {
                    continue;
                }
                let sc = if is_tundra {
                    rng.range_f32(0.11, 0.26)
                } else {
                    rng.range_f32(0.22, 0.58)
                };
                let sink = if is_tundra {
                    0.42 * sc
                } else if world.profile.biome == WwfBiome::CoastalHeadland {
                    0.36 * sc
                } else {
                    0.20 * sc
                };
                let r_tint = if is_tundra {
                    [1.15, 1.18, 1.22]
                } else if world.profile.biome == WwfBiome::CoastalHeadland {
                    [0.56, 0.56, 0.55]
                } else {
                    [1.0, 1.0, 1.0]
                };
                draws.push(Inst3D {
                    proto: rproto,
                    pos: Vec3::new(p_xy.x, p_xy.y, z - sink),
                    yaw_rad: rng.range_f32(0.0, std::f32::consts::TAU),
                    scale: sc,
                    tint: r_tint,
                    dist: fd,
                    seed: world.seed ^ 0x80CC ^ (r as u64 * 131),
                    cast_shadow: true,
                });
            }
        }
    }

    // 3. Build crisp high-res `768 × 768` 3D Sun Shadow Map (near hero flora) + `10,000+` Mid/Far SmartImposter Forest!
    let shadow_center = cam.pos + Vec3::new(cam.forward.x, cam.forward.y, 0.0).normalize_or_zero() * 36.0;
    let mut shadow_map = SunShadowMap::new(shadow_center, world.weather.sun_dir(), 52.0, 768);
    for d in &draws {
        if d.cast_shadow {
            shadow_map.rasterize_instance(d.proto.mesh_ref(), d.pos, d.yaw_rad, d.scale, d.proto.min_z);
        }
    }
    let smart_forest = build_smart_imposter_forest(world, imp_species, cam, mesh_handoff_m);
    let sf_opt = if smart_forest.instances.is_empty() {
        None
    } else {
        Some(&smart_forest)
    };

    // 4. Raymarch terrain + reflective water WITH near 3D shadow map AND mid/far SmartImposter shadows!
    let (mut color_buf, mut depth_buf) = render_terrain_and_water_pass(
        &world.profile,
        world.desert_erg.as_ref(),
        &world.highway,
        &world.weather,
        &world.pbr_materials,
        &world.heightfield,
        world.water_z_m,
        Some(&shadow_map),
        sf_opt,
        imp_species,
        cam,
        width,
        height,
        world.seed,
        false,
    );

    // 5. Sort near-to-far for early-Z rejection & rasterize EVERY real 3D `FloraMesh` foreground instance!
    draws.sort_by(|a, b| a.dist.total_cmp(&b.dist));
    let cuticle_spec = match world.profile.biome {
        WwfBiome::TropicalMoist | WwfBiome::TropicalDry | WwfBiome::Mangroves => 0.18,
        WwfBiome::TemperateBroadleaf | WwfBiome::FloodedGrassland => 0.10,
        _ => 0.04,
    };
    for d in &draws {
        rasterize_3d_flora_instance(
            &mut color_buf,
            &mut depth_buf,
            width,
            height,
            cam,
            &world.weather,
            &shadow_map,
            d.proto,
            d.pos,
            d.yaw_rad,
            d.scale,
            d.tint,
            ground_bounce_rgb,
            cuticle_spec,
            d.seed,
            is_desert,
        );
    }

    // 6. Raymarch `10,000+` mid/far receding 1-Box SmartImposter forest trees cleanly behind near 3D flora!
    if !smart_forest.instances.is_empty() {
        render_smart_imposter_forest_pass(
            &mut color_buf,
            &mut depth_buf,
            width,
            height,
            cam,
            &world.weather,
            imp_species,
            &smart_forest,
            ground_bounce_rgb,
            stats.min_z_m,
            is_desert,
        );
    }

    // 7. Horizon Contact SSAO + 1-Bounce Screen-Space Canopy/Ground GI!
    apply_contact_ssao_and_bounced_gi(&color_buf, &depth_buf, width, height, cam, ssaa_scale)
}

impl MeshProto {
    #[inline]
    fn mesh_ref(&self) -> &FloraMesh {
        &self.mesh
    }
}

/// Build per-frame physical LUT aerial perspective with cloud-shadow light shafts, optionally
/// adding low-altitude Saharan/desert dust aerosol for arid fair-weather scenes.
#[inline]
fn scene_aerial(
    weather: &WorldWeather,
    sky: &SkyState,
    lighting: &SurfaceLighting,
    desert_dust: bool,
) -> AerialPerspective {
    let ap = weather.aerial_perspective(sky, lighting);
    if desert_dust {
        ap.with_ground_dust(0.14, decode_display([0.91, 0.85, 0.74]))
    } else {
        ap
    }
}

/// Lens vignette strength: linear light at the panel corners is scaled by `1 - LENS_VIGNETTE`.
const LENS_VIGNETTE: f32 = 0.45;

/// Vignette factor for pixel `(px, py)` of a `w × h` panel, falling off with the squared radius.
#[inline]
fn lens_vignette(px: usize, py: usize, w: usize, h: usize) -> f32 {
    let nx = 2.0 * (px as f32 + 0.5) / w.max(1) as f32 - 1.0;
    let ny = 2.0 * (py as f32 + 0.5) / h.max(1) as f32 - 1.0;
    1.0 - LENS_VIGNETTE * 0.5 * (nx * nx + ny * ny)
}

/// Linear HDR RGB to display bytes through the shared ACES fit (desaturates bright saturated
/// colours like Unreal's filmic tonemapper), gamma 2.2, and subtle deterministic film grain.
#[inline]
fn filmic_tonemap_rgb_u8(lin: Vec3, vignette: f32, px: usize, py: usize, dst: &mut [u8]) {
    let t = aces_filmic((lin * vignette).to_array());
    let g = [
        t[0].max(0.0).powf(1.0 / 2.2),
        t[1].max(0.0).powf(1.0 / 2.2),
        t[2].max(0.0).powf(1.0 / 2.2),
    ];
    let luma = 0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2];
    let grain = film_grain_delta(px, py, luma, DEFAULT_FILM_GRAIN);
    for c in 0..3 {
        dst[c] = ((g[c] + grain).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    }
}

/// Resolve an internal `(pw * ssaa) × (ph * ssaa)` linear HDR buffer into `pw × ph` sRGB RGBA
/// pixels: `2×2` linear supersample box filter, energy-conserving multi-scale HDR bloom, lens
/// vignette, ACES filmic tonemap, gamma 2.2, and subtle photographic grain.
fn blit_ssaa_filmic(
    buf: &[[f32; 3]],
    src_w: usize,
    ssaa: usize,
    dst_rgba: &mut [u8],
    dst_w: usize,
    dst_x0: usize,
    dst_y0: usize,
    panel_w: usize,
    panel_h: usize,
) {
    let mut resolved = vec![Vec3::ZERO; panel_w * panel_h];
    if ssaa <= 1 {
        for py in 0..panel_h {
            let s_row = py * src_w;
            let p_row = py * panel_w;
            for px in 0..panel_w {
                resolved[p_row + px] = Vec3::from_array(buf[s_row + px]).max(Vec3::ZERO);
            }
        }
    } else {
        for py in 0..panel_h {
            let sy0 = py * 2;
            let r0 = sy0 * src_w;
            let r1 = (sy0 + 1) * src_w;
            let p_row = py * panel_w;
            for px in 0..panel_w {
                let sx0 = px * 2;
                let c00 = Vec3::from_array(buf[r0 + sx0]).max(Vec3::ZERO);
                let c10 = Vec3::from_array(buf[r0 + sx0 + 1]).max(Vec3::ZERO);
                let c01 = Vec3::from_array(buf[r1 + sx0]).max(Vec3::ZERO);
                let c11 = Vec3::from_array(buf[r1 + sx0 + 1]).max(Vec3::ZERO);
                resolved[p_row + px] = (c00 + c10 + c01 + c11) * 0.25;
            }
        }
    }

    apply_hdr_bloom(&mut resolved, panel_w, panel_h, BloomParams::default());

    for py in 0..panel_h {
        let p_row = py * panel_w;
        let d_row = (dst_y0 + py) * dst_w + dst_x0;
        for px in 0..panel_w {
            let off = (d_row + px) * 4;
            let v = lens_vignette(px, py, panel_w, panel_h);
            filmic_tonemap_rgb_u8(resolved[p_row + px], v, px, py, &mut dst_rgba[off..off + 3]);
        }
    }
}

fn draw_label_pill(rgba: &mut [u8], img_w: usize, img_h: usize, x0: usize, y0: usize, text: &str) {
    let char_w = 6usize;
    let pill_w = (text.len() * char_w + 8).min(img_w.saturating_sub(x0));
    let pill_h = 13usize.min(img_h.saturating_sub(y0));
    for py in y0..y0 + pill_h {
        for px in x0..x0 + pill_w {
            let off = (py * img_w + px) * 4;
            rgba[off] = (rgba[off] as u16 * 3 / 10) as u8;
            rgba[off + 1] = (rgba[off + 1] as u16 * 3 / 10) as u8;
            rgba[off + 2] = (rgba[off + 2] as u16 * 3 / 10) as u8;
        }
    }
    for (ci, ch) in text.bytes().enumerate() {
        let gx = x0 + 4 + ci * char_w;
        if gx + 5 >= img_w {
            break;
        }
        let rows = glyph_5x7(ch.to_ascii_uppercase());
        for (ry, &bits) in rows.iter().enumerate() {
            let py = y0 + 3 + ry;
            if py >= img_h {
                break;
            }
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 != 0 {
                    let off = (py * img_w + gx + rx) * 4;
                    rgba[off] = 240;
                    rgba[off + 1] = 232;
                    rgba[off + 2] = 96;
                    rgba[off + 3] = 255;
                }
            }
        }
    }
}

fn glyph_5x7(c: u8) -> [u8; 7] {
    match c {
        b'0' => [14, 17, 19, 21, 25, 17, 14],
        b'1' => [4, 12, 4, 4, 4, 4, 14],
        b'2' => [14, 17, 1, 6, 8, 16, 31],
        b'3' => [30, 1, 1, 14, 1, 1, 30],
        b'4' => [2, 6, 10, 18, 31, 2, 2],
        b'5' => [31, 16, 30, 1, 1, 17, 14],
        b'6' => [14, 16, 30, 17, 17, 17, 14],
        b'7' => [31, 1, 2, 4, 8, 8, 8],
        b'8' => [14, 17, 17, 14, 17, 17, 14],
        b'9' => [14, 17, 17, 15, 1, 1, 14],
        b'A' => [14, 17, 17, 31, 17, 17, 17],
        b'B' => [30, 17, 17, 30, 17, 17, 30],
        b'C' => [14, 17, 16, 16, 16, 17, 14],
        b'D' => [30, 17, 17, 17, 17, 17, 30],
        b'E' => [31, 16, 16, 30, 16, 16, 31],
        b'F' => [31, 16, 16, 30, 16, 16, 16],
        b'G' => [14, 17, 16, 23, 17, 17, 14],
        b'H' => [17, 17, 17, 31, 17, 17, 17],
        b'I' => [14, 4, 4, 4, 4, 4, 14],
        b'J' => [7, 2, 2, 2, 18, 18, 12],
        b'K' => [17, 18, 20, 24, 20, 18, 17],
        b'L' => [16, 16, 16, 16, 16, 16, 31],
        b'M' => [17, 27, 21, 17, 17, 17, 17],
        b'N' => [17, 25, 21, 19, 17, 17, 17],
        b'O' => [14, 17, 17, 17, 17, 17, 14],
        b'P' => [30, 17, 17, 30, 16, 16, 16],
        b'R' => [30, 17, 17, 30, 20, 18, 17],
        b'S' => [15, 16, 16, 14, 1, 1, 30],
        b'T' => [31, 4, 4, 4, 4, 4, 4],
        b'U' => [17, 17, 17, 17, 17, 17, 14],
        b'V' => [17, 17, 17, 17, 17, 10, 4],
        b'W' => [17, 17, 17, 17, 21, 27, 17],
        b'X' => [17, 17, 10, 4, 10, 17, 17],
        b'Y' => [17, 17, 10, 4, 4, 4, 4],
        b'Z' => [31, 1, 2, 4, 8, 16, 31],
        b'_' => [0, 0, 0, 0, 0, 0, 31],
        b'-' => [0, 0, 0, 31, 0, 0, 0],
        b'|' => [4, 4, 4, 4, 4, 4, 4],
        b':' => [0, 4, 4, 0, 4, 4, 0],
        _ => [0; 7],
    }
}

/// Render a dual side-by-side `Street (1.8 m eye-level, REAL 3D FloraMesh + SmartImposter Mid/Far) | Air (180 m aerial, 10k+ SmartImposter + Shadows)` PNG
/// with true linear-space `2×2` SSAA (`4×` supersampling), Horizon Contact SSAO, and 1-Bounce SSGI!
pub fn render_biome_street_air_png(
    world: &GeneratedBiomeWorld,
    panel_w: usize,
    panel_h: usize,
) -> Vec<u8> {
    let pw = panel_w.clamp(240, 960);
    let ph = panel_h.clamp(160, 640);
    // Use full 2×2 linear SSAA for production/preview renders (> 260 px); keep unit-test thumbs fast at 1×!
    let ssaa = if pw > 260 && pw <= 640 { 2usize } else { 1usize };
    let rw = pw * ssaa;
    let rh = ph * ssaa;
    let (street_cam, air_cam) = biome_street_and_air_cameras(world);

    // Build real 3D prototypes + SmartImposter 6×6×56px species atlases ONCE and share across Street & Air!
    let (protos, rock_proto) = build_biome_3d_prototypes(world);
    let imp_species = build_smart_imposter_species(world, &protos);

    let left = render_biome_single_view(
        world,
        &protos,
        rock_proto.as_ref(),
        &imp_species,
        &street_cam,
        rw,
        rh,
        ssaa,
    );
    let right = render_biome_single_view(
        world,
        &protos,
        rock_proto.as_ref(),
        &imp_species,
        &air_cam,
        rw,
        rh,
        ssaa,
    );

    let total_w = pw * 2;
    let mut rgba = vec![255u8; total_w * ph * 4];
    blit_ssaa_filmic(&left, rw, ssaa, &mut rgba, total_w, 0, 0, pw, ph);
    blit_ssaa_filmic(&right, rw, ssaa, &mut rgba, total_w, pw, 0, pw, ph);

    let tag = if world.profile.biome == WwfBiome::Desert {
        format!(
            "{} {} | street",
            world.profile.biome.slug(),
            world.profile.desert_sub.slug()
        )
    } else {
        format!("{} | street", world.profile.biome.slug())
    };
    draw_label_pill(&mut rgba, total_w, ph, 6, 6, &tag);
    draw_label_pill(&mut rgba, total_w, ph, pw + 6, 6, "air");

    encode_rgba_png(total_w as u32, ph as u32, &rgba)
}

/// Render the `2×2` 4-Weather Reflective Fjord sheet (`Cloudy | Fair Cumulus` / `Fog Whiteout | Overcast`).
pub fn render_weather_fjord_4way_png(cell_w: usize, cell_h: usize, seed: u64) -> Vec<u8> {
    let cw = cell_w.clamp(240, 720);
    let ch = cell_h.clamp(160, 440);

    let n = 129usize;
    let ws = 1400.0f32;
    let cell = ws / (n - 1) as f32;
    let half = ws * 0.5;
    let mut hf = HeightField::new(n, n, cell, seed);
    hf.origin_xy = [-half, -half];

    for y in 0..n {
        let wy = hf.origin_xy[1] + y as f32 * cell;
        let ny = wy / half;
        for x in 0..n {
            let wx = hf.origin_xy[0] + x as f32 * cell;
            let nx = wx / half;
            let channel_w =
                0.22 + 0.18 * (1.0 - smoothstep(-0.4, 0.45, ny)) + 0.06 * (ny * 2.2).sin();
            let bank_t = smoothstep(channel_w, channel_w + 0.45, nx.abs());
            let r = ridged_fbm(Vec3::new(wx * 0.0024, wy * 0.0024, 2.7), 5, seed ^ 0xF108);
            let f = fbm2(wx * 0.0018, wy * 0.0018, 4, seed ^ 0xF109);
            let far_side = smoothstep(0.55, 0.96, ny)
                * smoothstep(0.08, 0.34, nx.abs())
                * (0.4 + 0.5 * r)
                * 75.0;
            let headland = bank_t * (0.42 + 0.58 * (r * 0.65 + f * 0.35)) * 185.0;
            let bed = (1.0 - bank_t) * (-18.0);
            hf.set(x, y, (headland + far_side + bed).max(-18.0));
        }
    }

    let profile = biome_profile(WwfBiome::TemperateConifer, DesertSubBiome::Scrub);
    let highway = BiomeHighway::for_profile(&profile, Some(false));
    let water_z = Some(0.0f32);
    let cam = RenderCam::look_at(
        Vec3::new(0.0, -half * 0.72, 16.0),
        Vec3::new(0.0, half * 0.55, 22.0),
        46.0,
        false,
        ws * 1.45,
    );

    let presets = [
        (WeatherPreset::Cloudy, "CLOUDY"),
        (WeatherPreset::Fair, "FAIR CUMULUS"),
        (WeatherPreset::FogWhiteout, "FOG WHITEOUT"),
        (WeatherPreset::Overcast, "OVERCAST"),
    ];

    let total_w = cw * 2;
    let total_h = ch * 2;
    let ssaa = if cw > 260 && cw <= 560 { 2usize } else { 1usize };
    let rw = cw * ssaa;
    let rh = ch * ssaa;
    let mut rgba = vec![255u8; total_w * total_h * 4];

    let fjord_pbr = PbrMaterialLibrary::default_shared();
    for (qi, (preset, label)) in presets.iter().enumerate() {
        let mut weather = WorldWeather::from_preset(*preset, seed);
        if *preset == WeatherPreset::Fair {
            weather.cloud_cover = 0.68;
            weather.cloud_ceiling = 0.30;
            weather.fog_density = 0.00035;
        }
        let (buf, _) = render_terrain_and_water_pass(
            &profile,
            None,
            &highway,
            &weather,
            &fjord_pbr,
            &hf,
            water_z,
            None,
            None,
            &[],
            &cam,
            rw,
            rh,
            seed,
            true,
        );
        let qx = (qi % 2) * cw;
        let qy = (qi / 2) * ch;
        blit_ssaa_filmic(&buf, rw, ssaa, &mut rgba, total_w, qx, qy, cw, ch);
        draw_label_pill(&mut rgba, total_w, total_h, qx + 8, qy + 8, label);
    }

    encode_rgba_png(total_w as u32, total_h as u32, &rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn biome_world_builds_renders_and_exports_zero_bleed_highway_and_fjord() {
        let world = build_composed_biome_world(
            "med_test",
            &BiomeWorldParams {
                biome: WwfBiome::Mediterranean,
                grid_size: 65,
                tex_res: 256,
                density: 0.4,
                seed: 42,
                ..BiomeWorldParams::default()
            },
        );
        assert!(world.highway.enabled);
        assert!(world.instances.len() > 200);
        for inst in &world.instances {
            assert!(
                world.highway.clearance_dist_m(inst.position_m[0], inst.position_m[1]) >= -1e-3,
                "vegetation bled onto paved highway"
            );
        }
        let png = render_biome_street_air_png(&world, 256, 160);
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(png.len() > 4096);

        let desert = build_composed_biome_world(
            "sahara_test",
            &BiomeWorldParams {
                biome: WwfBiome::Desert,
                desert_sub: DesertSubBiome::SaharaDunes,
                grid_size: 65,
                tex_res: 256,
                density: 0.3,
                seed: 42,
                ..BiomeWorldParams::default()
            },
        );
        assert!(desert.desert_erg.is_some());
        let dpng = render_biome_street_air_png(&desert, 256, 160);
        assert_eq!(&dpng[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        let fjord = render_weather_fjord_4way_png(240, 160, 42);
        assert_eq!(&fjord[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(fjord.len() > 4096);
    }

    #[test]
    fn terrain_pbr_horizon_ao_and_soft_sun_shadows_behave_physically() {
        let weather = WorldWeather::from_preset(WeatherPreset::Fair, 42);
        let lighting = weather.surface_lighting();
        let nrm = Vec3::Z;
        let sun = Vec3::new(0.8, 0.0, 0.6).normalize();
        let view = Vec3::new(-0.8, 0.0, 0.6).normalize(); // mirror reflection angle
        let rd = -view;
        let alb = Vec3::splat(0.18);

        // 1. Rough GGX specular: smoother wet ground reflects a stronger specular peak than matte turf.
        let smooth_lit = terrain_pbr_radiance(
            alb, 0.35, nrm, view, sun, rd, lighting.sun_irradiance, 1.0, &lighting, 1.0,
        );
        let matte_lit = terrain_pbr_radiance(
            alb, 0.88, nrm, view, sun, rd, lighting.sun_irradiance, 1.0, &lighting, 1.0,
        );
        assert!(
            smooth_lit.x > matte_lit.x * 1.15,
            "wet/smooth terrain must have stronger specular highlight: smooth={smooth_lit:?}, matte={matte_lit:?}"
        );

        // Shadowed terrain scales linearly with sky_ao (horizon AO).
        let open_sh = terrain_pbr_radiance(
            alb, 0.85, nrm, view, sun, rd, lighting.sun_irradiance, 0.0, &lighting, 1.0,
        );
        let valley_sh = terrain_pbr_radiance(
            alb, 0.85, nrm, view, sun, rd, lighting.sun_irradiance, 0.0, &lighting, 0.5,
        );
        assert!((valley_sh.x / open_sh.x - 0.5).abs() < 1e-4);

        // 2. Horizon AO: flat heightfield gives 1.0, deep bowl gives < 0.75.
        let profile = biome_profile(WwfBiome::TemperateConifer, DesertSubBiome::Scrub);
        let highway = BiomeHighway::for_profile(&profile, Some(false));
        let n = 65usize;
        let cell = 8.0f32;
        let half = cell * (n - 1) as f32 * 0.5;
        let mut flat_hf = HeightField::new(n, n, cell, 1);
        flat_hf.origin_xy = [-half, -half];
        let ao_flat = terrain_horizon_ao(
            &profile, None, &highway, &flat_hf, None, Vec3::ZERO, Vec3::Z, 50.0, 0.0, 1, true,
        );
        assert!((ao_flat - 1.0).abs() < 1e-4, "flat plane should have ao=1.0, got {ao_flat}");

        let mut bowl_hf = HeightField::new(n, n, cell, 1);
        bowl_hf.origin_xy = [-half, -half];
        for y in 0..n {
            for x in 0..n {
                let wx = -half + x as f32 * cell;
                let wy = -half + y as f32 * cell;
                let r = wx.hypot(wy);
                bowl_hf.set(x, y, (r * 0.75).min(120.0));
            }
        }
        let ao_bowl = terrain_horizon_ao(
            &profile, None, &highway, &bowl_hf, None, Vec3::ZERO, Vec3::Z, 50.0, 0.0, 1, true,
        );
        assert!(ao_bowl < 0.75, "deep bowl should be strongly horizon-occluded, got {ao_bowl}");

        // 3. Soft sun shadows: ridge well above sun ray casts full umbra (0.0), open flat gives 1.0.
        let sh_open = terrain_sun_shadow_inf(
            &profile, None, &highway, &weather, &flat_hf, None, Vec3::new(0.0, 0.0, 1.0), sun, false, 0.5, 1, true,
        );
        assert!((sh_open - 1.0).abs() < 1e-4, "flat terrain should be fully lit: {sh_open}");
        let low_sun = Vec3::new(1.0, 0.0, 0.3).normalize();
        let sh_umbra = terrain_sun_shadow_inf(
            &profile, None, &highway, &weather, &bowl_hf, None, Vec3::new(0.0, 0.0, 1.0), low_sun, false, 0.5, 1, true,
        );
        assert!(sh_umbra < 0.02, "steep bowl wall blocking low sun should cast full umbra: {sh_umbra}");
    }

    #[test]
    fn coastal_headland_biome_renders_open_ocean_waves_and_animates() {
        assert_eq!(WwfBiome::parse("15_coastal_headland"), Some(WwfBiome::CoastalHeadland));
        assert_eq!(WwfBiome::parse("headland"), Some(WwfBiome::CoastalHeadland));

        let mut w0 = WorldWeather::from_preset(WeatherPreset::Fair, 42);
        w0.wind_mps = 8.5;
        w0.time_s = 0.0;
        let mut w1 = w0.clone();
        w1.time_s = 12.0;

        // Wave spectrum moves over time, produces unit normals, and generates surf foam in shallows.
        let s0 = eval_ocean_surface(120.0, 220.0, 180.0, 22.0, &w0, 42);
        let s1 = eval_ocean_surface(120.0, 220.0, 180.0, 22.0, &w1, 42);
        assert!((s0.normal.length() - 1.0).abs() < 1e-4);
        assert!(
            (s0.height_m - s1.height_m).abs() > 0.01 || (s0.normal - s1.normal).length() > 0.01,
            "ocean wave spectrum must animate with time_s"
        );
        let surf = eval_ocean_surface(42.0, 10.0, 120.0, 0.5, &w0, 42);
        assert!(surf.foam > 0.1, "shallow shoreline must generate surf foam, got {}", surf.foam);

        // Full biome world builds cleanly with water_z and renders a valid street+air PNG.
        let params = BiomeWorldParams {
            biome: WwfBiome::CoastalHeadland,
            weather_preset: WeatherPreset::Fair,
            grid_size: 65,
            tex_res: 128,
            seed: 42,
            ..Default::default()
        };
        let world = build_composed_biome_world("headland_test", &params);
        assert!(world.water_z_m.is_some(), "CoastalHeadland must have ocean water_z_m");
        let png = render_biome_street_air_png(&world, 128, 72);
        assert!(png.len() > 2000 && &png[0..4] == b"\x89PNG");
    }
}
