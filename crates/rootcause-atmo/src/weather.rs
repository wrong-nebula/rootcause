//! Coupled Global Weather, Sun Ephemeris, Cloud Deck, Height Fog & Water-Ripple Parameters.
//!
//! Drives sky Rayleigh/Mie scattering, cumulus vs. stratocumulus cloud decks, exponential
//! aerial perspective haze, fog whiteout extinction, wind-driven water capillary roughness,
//! ground wetness, and conifer canopy snow load from a single deterministic `WorldWeather` state.

use crate::atmosphere::{
    henyey_greenstein, mie_phase, ray_sphere, rayleigh_phase, sky_state, SkyState, EARTH_RADIUS_KM,
    VIEW_ALTITUDE_KM,
};
use glam::Vec3;
use rootcause_core::fbm3;
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

/// Canonical dynamic weather archetypes (matching 4-way fjord & winter alpine benchmarks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeatherPreset {
    /// Crisp blue Rayleigh sky, scattered sunlit cumulus clouds, sharp reflections & shadows.
    Fair,
    /// Heavy broken stratocumulus ceiling with occasional blue breaks and dramatic cloud shadows.
    Cloudy,
    /// Full silver-grey overcast stratus deck, soft diffused lighting, misty distant headlands.
    Overcast,
    /// Dense low-visibility advection fog / whiteout obscuring mountains into uniform silver mist.
    FogWhiteout,
    /// Dark storm cloud deck, wet darkened ground/asphalt roughness, choppy wind-rippled water.
    RainStorm,
    /// Crisp cold clear sky with high snow cover, frosted conifers & blue aerial mountain haze.
    WinterSnow,
}

impl WeatherPreset {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fair" | "clear" | "sunny" => Some(Self::Fair),
            "cloudy" | "partly_cloudy" | "stratocumulus" => Some(Self::Cloudy),
            "overcast" | "grey" | "gray" => Some(Self::Overcast),
            "fog" | "fog_whiteout" | "whiteout" | "mist" => Some(Self::FogWhiteout),
            "rain" | "rain_storm" | "storm" => Some(Self::RainStorm),
            "winter" | "winter_snow" | "snow" => Some(Self::WinterSnow),
            _ => None,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Fair => "fair",
            Self::Cloudy => "cloudy",
            Self::Overcast => "overcast",
            Self::FogWhiteout => "fog_whiteout",
            Self::RainStorm => "rain_storm",
            Self::WinterSnow => "winter_snow",
        }
    }
}

/// Complete coupled physical atmosphere & surface-weather state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldWeather {
    pub preset: WeatherPreset,
    /// Wind speed in m/s (`0.5..=25.0`, drives both foliage sway & water capillary roughness).
    pub wind_mps: f32,
    /// Cloud deck fraction (`0.0..=1.0`).
    pub cloud_cover: f32,
    /// Cloud base height normalized (`0.12` low stratocumulus ceiling → `0.55` high fair cumulus).
    pub cloud_ceiling: f32,
    /// Exponential distance fog / aerial haze extinction coefficient (`1/m`).
    pub fog_density: f32,
    /// Height-fog scale height in meters (lower = hugs valleys & fjords tightly).
    pub fog_height_m: f32,
    /// Surface rain wetness (`0.0..=1.0`, darkens soil/asphalt & drops roughness).
    pub wetness: f32,
    /// Snow cover & conifer canopy snow load (`0.0..=1.0`).
    pub snow_load: f32,
    /// Solar elevation angle in degrees (`-12°..=89°`; below `0°` is twilight).
    pub sun_elev_deg: f32,
    /// Solar azimuth angle in degrees (`0°..=360°`).
    pub sun_az_deg: f32,
    /// Zenith sky sRGB color.
    pub sky_zenith_rgb: [f32; 3],
    /// Horizon sky / aerial perspective mist sRGB color.
    pub sky_horizon_rgb: [f32; 3],
    /// Direct sunlight sRGB color & intensity multiplier.
    pub sun_rgb: [f32; 3],
    pub sun_strength: f32,
    /// Ambient hemisphere sky fill strength.
    pub ambient_strength: f32,
    /// Aerosol (Mie) density relative to a standard clear day (`1.0`); dusty or humid air is higher.
    #[serde(default = "default_haze")]
    pub haze: f32,
    /// Camera exposure applied to HDR sky radiance, metered by `refresh_physical_sky`.
    #[serde(default = "default_exposure")]
    pub exposure: f32,
    /// Light reaching the air relative to a clear sky (`1.0`); dims distance fog under cloud decks.
    #[serde(default = "default_fog_light")]
    pub fog_light: f32,
    /// Display-encoded sky fill for diffuse surfaces: the metered (clouded) sky irradiance,
    /// so it follows the sky's colour and brightness from noon to twilight.
    #[serde(default = "default_ambient_rgb")]
    pub ambient_rgb: [f32; 3],
    /// Mid-level altocumulus cover (`0..=1`), a layer of small cells at about 4 km.
    #[serde(default)]
    pub mid_cloud_cover: f32,
    /// High cirrus cover (`0..=1`), fibrous ice streaks at about 8.5 km.
    #[serde(default)]
    pub high_cloud_cover: f32,
    /// Fraction of the solar disk not hidden by cloud, metered by `refresh_physical_sky`;
    /// scales the camera glare around the sun.
    #[serde(default = "default_fog_light")]
    pub sun_visibility: f32,
    /// Direction the upper-air wind blows toward, degrees from +X toward +Y. Orients cirrus
    /// fibres, altocumulus streets and stratiform stretching.
    #[serde(default = "default_wind_az")]
    pub wind_az_deg: f32,
    /// Seconds since the scene's start: clouds drift with each layer's wind (`cloud_wind_mps`)
    /// and slowly change shape.
    #[serde(default)]
    pub time_s: f32,
    pub seed: u64,
}

fn default_wind_az() -> f32 {
    70.0
}

fn default_ambient_rgb() -> [f32; 3] {
    [0.45, 0.63, 0.86]
}

fn default_fog_light() -> f32 {
    1.0
}

fn default_haze() -> f32 {
    1.0
}

fn default_exposure() -> f32 {
    4.6
}

const EXPOSURE_KEY: f32 = 2.3;
const EXPOSURE_REF_ILLUMINANCE: f32 = 0.6;
/// Partial adaptation: `1.0` would expose twilight like noon, `0.0` would not adapt at all.
const EXPOSURE_ADAPTATION: f32 = 0.4;

/// Scales irradiance-derived ambient so a clear noon matches the renderer's tuned sky fill.
const AMBIENT_GAIN: f32 = 1.0;

/// Shape evolution, as drift of the noise domain per second (km-equivalent for the low layer:
/// about one cloud size per 15 minutes; altocumulus cells about ten minutes).
const LOW_EVOLVE_PER_S: f32 = 1.0e-3;
/// Cumulus: cell spacing, billow size, life span of one cloud, and presence per unit cover.
const CU_CELL_KM: f32 = 1.8;
const CU_BILLOW_KM: f32 = 0.25;
const CU_LIFETIME_S: f32 = 1200.0;
const CU_PRESENCE_GAIN: f32 = 2.6;
const LOW_DETAIL_CHURN_PER_S: f32 = 1.5e-3;
const ALTO_EVOLVE_PER_S: f32 = 0.8e-3;

const GLARE_CORE: f32 = 2.0;
const GLARE_CORE_RAD: f32 = 0.045;
const GLARE_TAIL: f32 = 0.05;
const GLARE_TAIL_RAD: f32 = 0.12;

/// Upper-hemisphere sky light in clouds, including its multiple scattering (`0.5` = single).
pub(crate) const AMBIENT_MS: f32 = 0.9;

pub(crate) const CLOUD_G_FORWARD: f32 = 0.8;
pub(crate) const CLOUD_G_BACK: f32 = -0.3;
pub(crate) const CLOUD_LOBE_BLEND: f32 = 0.7;
pub(crate) const CLOUD_OCTAVES: usize = 4;
pub(crate) const CLOUD_MS_EXTINCTION: f32 = 0.4;
pub(crate) const CLOUD_MS_SCATTERING: f32 = 0.7;
pub(crate) const CLOUD_MS_PHASE: f32 = 0.5;
/// Asymmetry of cloud droplet scattering used for diffusion (Mie, visible).
pub(crate) const CLOUD_DIFFUSE_G: f32 = 0.85;
// Sun-shadow sample positions as fractions of the light path: dense near the point so billows a
// few tens of metres across shade each other, sparse further in.
pub(crate) const CLOUD_SHADOW_TAPS: [f32; 8] = [0.012, 0.03, 0.06, 0.11, 0.19, 0.32, 0.52, 0.85];
/// Coarser sun-shadow taps for the fast reflection march (same total optical path).
const REFL_SHADOW_TAPS: [f32; 4] = [0.04, 0.14, 0.38, 0.85];
/// Upper-hemisphere reflection sky LUT resolution (sub-degree azimuth and near-horizon elevation).
const REFL_SKY_W: usize = 384;
const REFL_SKY_H: usize = 96;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CloudKind {
    /// Low cumulus or stratocumulus deck driven by `cloud_cover`.
    Low,
    /// Mid-level altocumulus floccus: patches and streets of small cells.
    Altocumulus,
    /// High cirrus: thin fibrous ice streaks along the wind.
    Cirrus,
}

pub(crate) struct CloudLayer {
    pub(crate) kind: CloudKind,
    pub(crate) base_km: f32,
    pub(crate) thick_km: f32,
    /// Extinction at density 1, per km.
    pub(crate) sigma_t: f32,
    pub(crate) cumulus: bool,
    /// Area fraction requested for the layer (`0..=1`).
    pub(crate) cover: f32,
    pub(crate) threshold: f32,
    pub(crate) scale: f32,
}

struct CloudHit {
    scattered: Vec3,
    transmittance: f32,
    depth_km: f32,
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Shape-field threshold that leaves `cover` of the layer cloudy. The field
/// (`macro·w + lobes·(1−w)`) is close to normal, mean 0.51, σ ≈ 0.08; these are its measured
/// quantiles at `1 − cover` = 2, 10, 25, 50, 75, 90 and 98 %.
fn coverage_threshold(cover: f32) -> f32 {
    const P: [f32; 7] = [0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98];
    const Q: [f32; 7] = [0.34, 0.40, 0.452, 0.51, 0.57, 0.624, 0.69];
    let p = 1.0 - cover.clamp(0.0, 1.0);
    if p <= P[0] {
        return Q[0] - (P[0] - p) * 3.0;
    }
    if p >= P[6] {
        return Q[6] + (p - P[6]) * 3.0;
    }
    let mut i = 0;
    while p > P[i + 1] {
        i += 1;
    }
    let t = (p - P[i]) / (P[i + 1] - P[i]);
    Q[i] + (Q[i + 1] - Q[i]) * t
}

/// Hash of an integer cell `(i, j)` and cycle `k` (splitmix64 finaliser).
#[inline]
fn cell_hash(i: i32, j: i32, k: i32, seed: u64) -> u64 {
    let mut h = (i as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (j as u32 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (k as u32 as u64).wrapping_mul(0x1656_67B1_9E37_79F9)
        ^ seed;
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

/// The `slot`-th 16-bit field of a hash as a value in `[0, 1]`.
#[inline]
fn hash_unit(h: u64, slot: u32) -> f32 {
    ((h >> (slot * 16)) & 0xFFFF) as f32 / 65535.0
}

/// Diffuse transmission through a scattering slab of optical depth `tau` (asymmetry `g = 0.85`).
#[inline]
pub(crate) fn diffuse_transmission(tau: f32) -> f32 {
    1.0 / (1.0 + 0.75 * (1.0 - CLOUD_DIFFUSE_G) * tau.max(0.0))
}

/// Solar and sky-ambient illumination at cloud sample `p` (planet radius `r_p`).
///
/// In daylight (`luma(sun) >= 0.25`) this is exact unscattered `sun_at(p)` plus `amb_up`.
/// At grazing twilight, point-sampled 3-channel Beer–Lambert over-saturates the direct sun
/// toward monochromatic red while ground-level `amb_up` sits deep in Earth's shadow; blending
/// broadband/forward-scattered twilight fill into grazing `sun_light` and scaling `amb_up` by
/// the altitude-local multiple-scattering ratio `ms(r_p, mu_p) / ms_view` yields realistic muted
/// dusty-pink dusk altocumulus.
#[inline]
fn cloud_twilight_light(sky: &SkyState, p: Vec3, r_p: f32, amb_up: Vec3) -> (Vec3, Vec3) {
    let sun_direct = sky.sun_at(p);
    let l_s = luminance(sun_direct);
    let graze = (1.0 - (l_s * 4.0).clamp(0.0, 1.0)).powi(2);
    if graze <= 1e-4 {
        return (sun_direct, amb_up);
    }
    let mu_p = p.dot(sky.sun_dir) / r_p.max(1.0);
    let ms_p = sky.luts.ms_lookup(r_p, mu_p);
    // Altitude-local twilight skylight is brighter and cooler/bluer at 4–9 km than at shadowed ground.
    let ms_ratio = (luminance(ms_p) / luminance(sky.ms_view).max(1e-6)).clamp(1.0, 3.0);
    let amb_local = amb_up * (1.0 + (ms_ratio - 1.0) * graze * 0.85)
        + ms_p * (graze * 0.28);
    // Broadband spectral overlap + forward-scattered twilight aureole mute monochromatic grazing red
    // into soft rose-pink without shifting daylight clouds.
    let broadband = Vec3::splat(l_s) * Vec3::new(1.12, 0.94, 0.98);
    let sun_light = sun_direct.lerp(broadband, graze * 0.45);
    (sun_light, amb_local)
}

/// Weight for lateral solar-horizon sky illumination on clouds: gentle in daylight so cumulus
/// bases stay shaded grey, rising into civil twilight when the glowing horizon band and overhead
/// pink afterglow (`Purpurlicht`) illuminate clouds inside Earth's shadow. Clouds closer to the
/// sunset direction and lower toward the horizon scatter brighter, more saturated warm rose-pink;
/// higher/closer overhead clouds viewed from underneath stay darker moody plum.
#[inline]
fn twilight_horizon_fill(sky: &SkyState, rd: Vec3, cos_t: f32, cloud_cover: f32) -> Vec3 {
    let twi = 1.0 - smoothstep(-0.04, 0.12, sky.sun_dir.z);
    let sun_prox = ((cos_t + 0.25) / 1.25).clamp(0.0, 1.0);
    let sun_lobe = sun_prox * sun_prox;
    let low_band = 1.0 - smoothstep(0.04, 0.34, rd.z.max(0.0));
    let dir_scale = 0.42 + 0.65 * sun_lobe + 0.55 * low_band * (0.35 + 0.65 * sun_prox);
    // Closer to the sun: warmer, more saturated coral-pink; higher/away: cooler, darker dusty plum.
    let plum_tint = Vec3::new(0.95, 0.68, 1.40);
    let coral_tint = Vec3::new(1.38, 0.66, 1.18);
    let twi_tint = plum_tint.lerp(coral_tint, sun_lobe * (0.4 + 0.6 * low_band));
    let tint = Vec3::ONE.lerp(twi_tint, twi);
    let gain = 0.18 + 0.38 * twi * dir_scale;
    sky.horizon_sun_radiance * tint * (gain * (1.0 - 0.5 * cloud_cover))
}

#[inline]
fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// Rotated-grid sub-pixel offsets, in pixels from the pixel centre, for supersampling the sky
/// pixels `sky_edge_pixels` picks. Four samples on a rotated grid resolve near-horizontal and
/// near-vertical edges to quarter-pixel steps.
pub const SKY_AA_OFFSETS: [(f32, f32); 4] = [(-0.125, -0.375), (0.375, -0.125), (0.125, 0.375), (-0.375, 0.125)];

/// Sky pixels worth supersampling: those whose `value` (a perceptual brightness, such as display
/// luminance) differs from a 4-neighbour's by more than `threshold`, the silhouettes of clouds
/// and other sharp detail. Both pixels across an edge are picked. Returns row-major indices.
pub fn sky_edge_pixels(width: usize, height: usize, value: &[f32], is_sky: &[bool], threshold: f32) -> Vec<usize> {
    let mut pick = vec![false; width * height];
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            for (nx, ny) in [(x + 1, y), (x, y + 1)] {
                if nx >= width || ny >= height {
                    continue;
                }
                let j = ny * width + nx;
                if (value[i] - value[j]).abs() > threshold {
                    pick[i] |= is_sky[i];
                    pick[j] |= is_sky[j];
                }
            }
        }
    }
    (0..width * height).filter(|&i| pick[i]).collect()
}

/// ACES filmic tonemap (Stephen Hill's RRT+ODT fit with the sRGB↔AP1 matrices), linear in,
/// linear display out. Unlike a per-channel curve it desaturates bright saturated colours, as
/// Unreal's filmic tonemapper does. Input is pre-scaled by `1.67` so mid-tones match the
/// Narkowicz curve this replaced.
pub fn aces_filmic(c: [f32; 3]) -> [f32; 3] {
    const IN: [[f32; 3]; 3] = [[0.59719, 0.35458, 0.04823], [0.07600, 0.90834, 0.01566], [0.02840, 0.13383, 0.83777]];
    const OUT: [[f32; 3]; 3] = [[1.60475, -0.53108, -0.07367], [-0.10208, 1.10813, -0.00605], [-0.00327, -0.07276, 1.07602]];
    let mv = |m: &[[f32; 3]; 3], v: [f32; 3]| -> [f32; 3] {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    };
    let fit = |v: f32| (v * (v + 0.024_578_6) - 0.000_090_537) / (v * (0.983_729 * v + 0.432_951) + 0.238_081);
    let a = mv(&IN, [c[0].max(0.0) * 1.67, c[1].max(0.0) * 1.67, c[2].max(0.0) * 1.67]);
    let o = mv(&OUT, [fit(a[0]), fit(a[1]), fit(a[2])]);
    [o[0].clamp(0.0, 1.0), o[1].clamp(0.0, 1.0), o[2].clamp(0.0, 1.0)]
}

/// Display-encoded albedo (the renderer's material colours) to linear reflectance.
#[inline]
pub fn albedo_to_linear(c: [f32; 3]) -> Vec3 {
    Vec3::new(c[0].max(0.0).powf(2.2), c[1].max(0.0).powf(2.2), c[2].max(0.0).powf(2.2))
}

/// Inverse of `encode_display`: the linear (exposed) radiance a display-encoded value stands for.
#[inline]
pub fn decode_display(c: [f32; 3]) -> Vec3 {
    albedo_to_linear(c) * 1.18
}

/// Physically based lighting for opaque surfaces under a `WorldWeather`, in exposed linear
/// radiance units (what `encode_display` takes). Built from the same atmosphere and cloud layers
/// as the sky, so terrain lighting, sky colour and cloud shadows agree.
#[derive(Debug, Clone)]
pub struct SurfaceLighting {
    /// Direction toward the sun (Z-up).
    pub sun_dir: Vec3,
    /// Exposed solar irradiance on a plane facing the sun, before cloud and terrain shadowing.
    pub sun_irradiance: Vec3,
    /// Second-order spherical harmonics of exposed sky radiance over the upper hemisphere
    /// (clouds included, no solar disk; zero below the horizon).
    sh: [Vec3; 9],
    /// Exposed horizontal irradiance on the ground (sky plus mean cloud-shadowed sun).
    pub ground_irradiance: Vec3,
    /// Albedo of the ground assumed by `sky_irradiance`.
    pub ground_albedo: f32,
    /// Cloud transmittance toward the sun on a ground grid centred on the world origin.
    shadow: Vec<f32>,
    shadow_res: usize,
    shadow_half_m: f32,
    /// Mean of `shadow`; used outside the grid.
    pub mean_cloud_transmittance: f32,
}

const SH_C0: f32 = 0.282_095;
const SH_C1: f32 = 0.488_603;
const SH_C2: f32 = 1.092_548;
const SH_C3: f32 = 0.315_392;
const SH_C4: f32 = 0.546_274;

#[inline]
fn sh9(d: Vec3) -> [f32; 9] {
    [
        SH_C0,
        SH_C1 * d.y,
        SH_C1 * d.z,
        SH_C1 * d.x,
        SH_C2 * d.x * d.y,
        SH_C2 * d.y * d.z,
        SH_C3 * (3.0 * d.z * d.z - 1.0),
        SH_C2 * d.x * d.z,
        SH_C4 * (d.x * d.x - d.y * d.y),
    ]
}

impl SurfaceLighting {
    /// Exposed irradiance from sky and ground on a surface with normal `n`, for a ground of the
    /// default albedo.
    pub fn sky_irradiance(&self, n: Vec3) -> Vec3 {
        self.irradiance_over(n, Vec3::splat(self.ground_albedo))
    }

    /// Exposed irradiance on a surface with normal `n` above a Lambertian ground of linear
    /// `ground_albedo`: the sky through Ramamoorthi and Hanrahan's clamped-cosine convolution of
    /// its radiance SH, plus the ground's exact view factor `(1 − n_z) / 2`.
    pub fn irradiance_over(&self, n: Vec3, ground_albedo: Vec3) -> Vec3 {
        const A: [f32; 9] = [PI, 2.0 * PI / 3.0, 2.0 * PI / 3.0, 2.0 * PI / 3.0, PI / 4.0, PI / 4.0, PI / 4.0, PI / 4.0, PI / 4.0];
        let n = n.normalize_or(Vec3::Z);
        let y = sh9(n);
        let mut e = Vec3::ZERO;
        for i in 0..9 {
            e += self.sh[i] * (A[i] * y[i]);
        }
        e.max(Vec3::ZERO) + ground_albedo * self.ground_irradiance * (0.5 * (1.0 - n.z))
    }

    /// Transmittance of the cloud layers toward the sun from ground point `(x_m, y_m)` (metres,
    /// world origin under the viewer).
    pub fn cloud_shadow(&self, x_m: f32, y_m: f32) -> f32 {
        let n = self.shadow_res;
        if n == 0 {
            return self.mean_cloud_transmittance;
        }
        let u = (x_m / self.shadow_half_m * 0.5 + 0.5) * (n - 1) as f32;
        let v = (y_m / self.shadow_half_m * 0.5 + 0.5) * (n - 1) as f32;
        if !(0.0..=(n - 1) as f32).contains(&u) || !(0.0..=(n - 1) as f32).contains(&v) {
            return self.mean_cloud_transmittance;
        }
        let (i, j) = ((u as usize).min(n - 2), (v as usize).min(n - 2));
        let (fu, fv) = (u - i as f32, v - j as f32);
        let at = |a: usize, b: usize| self.shadow[b * n + a];
        let top = at(i, j) + (at(i + 1, j) - at(i, j)) * fu;
        let bot = at(i, j + 1) + (at(i + 1, j + 1) - at(i, j + 1)) * fu;
        top + (bot - top) * fv
    }

    /// Second-order real spherical harmonic coefficients of exposed sky radiance (clouds included,
    /// no solar disk), ordered `[L00, L1-1, L10, L11, L2-2, L2-1, L20, L21, L22]` in Z-up space.
    #[inline]
    #[must_use]
    pub fn sh_coefficients(&self) -> [[f32; 3]; 9] {
        self.sh.map(|v| v.to_array())
    }

    /// Exposed radiance of a Lambertian surface: `albedo / π × (E_sun · sun_term + E_sky(n) · sky_vis)`.
    /// `sun_term` carries N·L and every sun shadow; `sky_vis` is ambient occlusion.
    #[inline]
    pub fn lambert(&self, albedo: Vec3, n: Vec3, sun_term: f32, sky_vis: f32) -> Vec3 {
        albedo * ((self.sun_irradiance * sun_term.max(0.0) + self.sky_irradiance(n) * sky_vis) / PI)
    }
}

type LightingKey = [u32; 14];

fn lighting_cache() -> &'static Mutex<Vec<(LightingKey, Arc<SurfaceLighting>)>> {
    static C: OnceLock<Mutex<Vec<(LightingKey, Arc<SurfaceLighting>)>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(Vec::new()))
}

/// Cached upper-hemisphere sky-and-cloud radiance map (no solar disk, unexposed HDR) for fast
/// water reflections.
#[derive(Debug)]
pub struct ReflectionSky {
    width: usize,
    height: usize,
    grid: Vec<Vec3>,
}

impl ReflectionSky {
    #[inline]
    fn uv_to_dir(u: f32, v: f32) -> Vec3 {
        let el = 0.5 * PI * v * v;
        let az = u * 2.0 * PI;
        Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin())
    }

    /// Bilinearly sample unexposed HDR sky-and-cloud radiance along upper-hemisphere direction
    /// `dir` (Z-up). Directions below the horizon clamp to the horizon ring.
    #[inline]
    #[must_use]
    pub fn sample(&self, dir: Vec3) -> Vec3 {
        let d = dir.normalize_or(Vec3::Z);
        let el = d.z.clamp(0.0, 1.0).asin();
        let v = (el / (0.5 * PI)).clamp(0.0, 1.0).sqrt();
        let u = (d.y.atan2(d.x) / (2.0 * PI)).rem_euclid(1.0);
        let fx = u * self.width as f32 - 0.5;
        let fl = fx.floor();
        let x0 = (fl as i64).rem_euclid(self.width as i64) as usize;
        let x1 = (x0 + 1) % self.width;
        let tx = fx - fl;
        let fy = (v * self.height as f32 - 0.5).clamp(0.0, (self.height - 1) as f32);
        let y0 = (fy.floor() as usize).min(self.height - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let ty = fy - fy.floor();
        let a = self.grid[y0 * self.width + x0].lerp(self.grid[y0 * self.width + x1], tx);
        let b = self.grid[y1 * self.width + x0].lerp(self.grid[y1 * self.width + x1], tx);
        a.lerp(b, ty)
    }
}

type ReflectionKey = [u32; 13];
type ReflectionCache = Vec<(ReflectionKey, Arc<ReflectionSky>)>;

fn reflection_cache() -> &'static Mutex<ReflectionCache> {
    static C: OnceLock<Mutex<ReflectionCache>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(Vec::new()))
}

/// Clear-air baseline for legacy `fog_density` (`Fair` preset); only density above this adds
/// boundary-layer liquid water mist on top of the physical Rayleigh/Mie atmosphere.
pub(crate) const CLEAR_FOG_BASELINE: f32 = 0.00042;
/// Maximum range (metres) of the local cloud-shadowed aerial perspective march; rays beyond this
/// (extended ground horizon) continue through curved-Earth `BaseLuts::integrate`.
const AERIAL_LOCAL_MAX_M: f32 = 8000.0;

/// Precomputed per-frame parameters for physical LUT aerial perspective and volumetric light
/// shafts traced through [`SurfaceLighting::cloud_shadow`].
#[derive(Debug, Clone, Copy)]
pub struct AerialPerspective {
    scat_r0: Vec3,
    scat_m0: f32,
    ext_m0: f32,
    inv_h_r_km: f32,
    inv_h_m_km: f32,
    mie_g: f32,
    sun_dir: Vec3,
    sun_slope_x: f32,
    sun_slope_y: f32,
    t_sun_exposed: Vec3,
    ms_exposed: Vec3,
    extra_fog_per_km: f32,
    inv_fog_h_m: f32,
    dust_per_km: f32,
    dust_tint: Vec3,
    fog_light: f32,
    exposure: f32,
    mean_cloud_t: f32,
    has_cloud_shadows: bool,
}

impl AerialPerspective {
    /// Add low-altitude ground dust/aerosol (e.g. arid desert haze) on top of the atmosphere.
    #[inline]
    #[must_use]
    pub fn with_ground_dust(mut self, density_per_km: f32, tint: Vec3) -> Self {
        self.dust_per_km = density_per_km.max(0.0);
        self.dust_tint = tint.max(Vec3::ZERO);
        self
    }

    /// Evaluate `(inscatter_exposed, rgb_transmittance)` along a ray from `cam_pos` (world metres)
    /// along `rd` for `dist_m` metres, tracing direct-sun Mie shafts through `lighting.cloud_shadow`.
    #[must_use]
    pub fn eval(
        &self,
        cam_pos: Vec3,
        rd: Vec3,
        dist_m: f32,
        ground_z_m: f32,
        sky: &SkyState,
        lighting: &SurfaceLighting,
    ) -> (Vec3, Vec3) {
        if dist_m <= 0.0 || !dist_m.is_finite() {
            return (Vec3::ZERO, Vec3::ONE);
        }
        let dir = rd.normalize_or(Vec3::X);
        let cos_t = dir.dot(self.sun_dir).clamp(-1.0, 1.0);
        let ph_r = rayleigh_phase(cos_t);
        let ph_m = mie_phase(cos_t, self.mie_g);
        let ph_mist = mie_phase(cos_t, 0.65);

        let local_m = dist_m.min(AERIAL_LOCAL_MAX_M);
        let steps = if self.has_cloud_shadows && local_m > 30.0 {
            8usize
        } else if (self.extra_fog_per_km + self.dust_per_km) > 1e-4 && local_m > 20.0 {
            4usize
        } else {
            1usize
        };
        let step_m = local_m / steps as f32;
        let dt_km = step_m * 1e-3;
        let jitter = if steps > 1 {
            ((dir.x * 1298.98 + dir.y * 7823.3 + dir.z * 3771.9).sin() * 43758.547)
                .fract()
                .abs()
        } else {
            0.5
        };
        let mist_fill = if self.extra_fog_per_km > 0.0 {
            sky.fog_radiance(dir) * (self.fog_light * self.exposure)
        } else {
            Vec3::ZERO
        };

        let mut trans = Vec3::ONE;
        let mut lum = Vec3::ZERO;
        for s in 0..steps {
            let t_m = (s as f32 + jitter) * step_m;
            let p = cam_pos + dir * t_m;
            let h_m = (p.z - ground_z_m).max(0.0);
            let h_km = (VIEW_ALTITUDE_KM + h_m * 1e-3).max(0.0);
            let rd_h = (-h_km * self.inv_h_r_km).exp();
            let md_h = (-h_km * self.inv_h_m_km).exp();
            let scat_r = self.scat_r0 * rd_h;
            let scat_m = self.scat_m0 * md_h;
            let ext_air = scat_r + Vec3::splat(self.ext_m0 * md_h);

            let c_sh = if self.has_cloud_shadows {
                let xg = p.x - h_m * self.sun_slope_x;
                let yg = p.y - h_m * self.sun_slope_y;
                lighting.cloud_shadow(xg, yg)
            } else {
                self.mean_cloud_t
            };

            let mut s_lum = (scat_r * ph_r + Vec3::splat(scat_m * ph_m)) * (self.t_sun_exposed * c_sh)
                + (scat_r + Vec3::splat(scat_m)) * self.ms_exposed;
            let mut ext = ext_air;

            if self.extra_fog_per_km > 0.0 {
                let mist_sigma =
                    self.extra_fog_per_km * (0.45 + 0.55 * (-h_m * self.inv_fog_h_m).exp());
                ext += Vec3::splat(mist_sigma);
                s_lum += Vec3::splat(mist_sigma)
                    * (mist_fill + self.t_sun_exposed * (0.28 * ph_mist * c_sh));
            }
            if self.dust_per_km > 0.0 {
                let dust_sigma = self.dust_per_km * (-h_m * (1.0 / 150.0)).exp();
                ext += Vec3::splat(dust_sigma);
                s_lum += self.dust_tint * (dust_sigma * (0.85 + 0.25 * ph_mist * c_sh));
            }

            let step_t = (-ext * dt_km).exp();
            let inv_ext = Vec3::ONE / ext.max(Vec3::splat(1e-9));
            lum += trans * (s_lum - s_lum * step_t) * inv_ext;
            trans *= step_t;
        }

        // Rays beyond the local shadowed range (e.g. extended horizon ground plane) continue
        // through the curved-Earth atmosphere LUTs so distant ground dissolves seamlessly into sky.
        if dist_m > AERIAL_LOCAL_MAX_M {
            let far_km = ((dist_m - AERIAL_LOCAL_MAX_M) * 1e-3).min(120.0);
            let ro_far = SkyState::view_origin() + dir * (AERIAL_LOCAL_MAX_M * 1e-3);
            let (l_far, t_far, _) = sky.luts.integrate(ro_far, dir, self.sun_dir, far_km, 8);
            lum += trans * (l_far * (self.fog_light * self.exposure));
            trans *= t_far;
        }

        (lum, trans)
    }

    /// Composite physical aerial perspective and light shafts onto exposed linear radiance `surface_lin`.
    #[inline]
    #[must_use]
    pub fn apply(
        &self,
        surface_lin: Vec3,
        cam_pos: Vec3,
        rd: Vec3,
        dist_m: f32,
        ground_z_m: f32,
        sky: &SkyState,
        lighting: &SurfaceLighting,
    ) -> Vec3 {
        let (inscatter, trans) = self.eval(cam_pos, rd, dist_m, ground_z_m, sky, lighting);
        surface_lin * trans + inscatter
    }
}

/// Ground cloud-shadow grid: half extent and resolution (125 m cells).
const CLOUD_SHADOW_HALF_M: f32 = 8000.0;
const CLOUD_SHADOW_RES: usize = 129;

/// Encode linear radiance for the display-referred renderer, whose resolve applies
/// `v^2.2 × 1.18` before ACES; values round-trip exactly up to the `1.45` storage clamp.
#[inline]
pub fn encode_display(lin: Vec3) -> [f32; 3] {
    let f = |x: f32| (x.max(0.0) / 1.18).powf(1.0 / 2.2).min(1.45);
    [f(lin.x), f(lin.y), f(lin.z)]
}

/// Fast 3D inverted cellular Worley noise (`0.0` sharp billow crease .. `1.0` rounded cumulus dome).
#[inline]
pub(crate) fn worley3_billow(p: Vec3, seed: u64) -> f32 {
    let ix = p.x.floor() as i32;
    let iy = p.y.floor() as i32;
    let iz = p.z.floor() as i32;
    let fx = p.x - ix as f32;
    let fy = p.y - iy as f32;
    let fz = p.z - iz as f32;
    let mut min_d2 = 4.0f32;
    for dz in -1..=1 {
        let cz = (iz + dz) as u32 as u64;
        for dy in -1..=1 {
            let cy = (iy + dy) as u32 as u64;
            for dx in -1..=1 {
                let cx = (ix + dx) as u32 as u64;
                let mut h = cx
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ cy.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    ^ cz.wrapping_mul(0x94D0_49BB_1331_11EB)
                    ^ seed;
                h ^= h >> 30;
                h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let jx = ((h & 0xFFFF) as f32) * (1.0 / 65535.0);
                let jy = (((h >> 16) & 0xFFFF) as f32) * (1.0 / 65535.0);
                let jz = (((h >> 32) & 0xFFFF) as f32) * (1.0 / 65535.0);
                let rx = dx as f32 + 0.12 + 0.76 * jx - fx;
                let ry = dy as f32 + 0.12 + 0.76 * jy - fy;
                let rz = dz as f32 + 0.12 + 0.76 * jz - fz;
                let d2 = rx * rx + ry * ry + rz * rz;
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
        }
    }
    (1.0 - min_d2.sqrt().clamp(0.0, 1.0)).powf(0.85)
}

impl WorldWeather {
    pub fn from_preset(preset: WeatherPreset, seed: u64) -> Self {
        let mut w = match preset {
            WeatherPreset::Fair => Self {
                preset,
                wind_mps: 5.0,
                cloud_cover: 0.30,
                cloud_ceiling: 0.44,
                fog_density: 0.00042,
                fog_height_m: 190.0,
                wetness: 0.0,
                snow_load: 0.0,
                sun_elev_deg: 36.0,
                sun_az_deg: 228.0, // front-left 3/4 golden key light illuminates camera-facing trunks & foliage!
                sky_zenith_rgb: [0.13, 0.38, 0.76],
                sky_horizon_rgb: [0.68, 0.81, 0.94],
                sun_rgb: [1.00, 0.96, 0.88],
                sun_strength: 1.12,
                ambient_strength: 0.44,
                haze: 1.0,
                exposure: 1.0,
                fog_light: 1.0,
                ambient_rgb: [0.45, 0.63, 0.86],
                mid_cloud_cover: 0.3,
                high_cloud_cover: 0.55,
                sun_visibility: 1.0,
                wind_az_deg: 70.0,
                time_s: 0.0,
                seed,
            },
            WeatherPreset::Cloudy => Self {
                preset,
                wind_mps: 7.0,
                cloud_cover: 0.84,
                cloud_ceiling: 0.22,
                fog_density: 0.00058,
                fog_height_m: 160.0,
                wetness: 0.12,
                snow_load: 0.0,
                sun_elev_deg: 32.0,
                sun_az_deg: 224.0,
                sky_zenith_rgb: [0.30, 0.44, 0.64],
                sky_horizon_rgb: [0.72, 0.76, 0.80],
                sun_rgb: [0.94, 0.92, 0.88],
                sun_strength: 0.72,
                ambient_strength: 0.54,
                haze: 1.4,
                exposure: 1.0,
                fog_light: 1.0,
                ambient_rgb: [0.45, 0.63, 0.86],
                mid_cloud_cover: 0.25,
                high_cloud_cover: 0.25,
                sun_visibility: 1.0,
                wind_az_deg: 70.0,
                time_s: 0.0,
                seed,
            },
            WeatherPreset::Overcast => Self {
                preset,
                wind_mps: 6.5,
                cloud_cover: 0.97,
                cloud_ceiling: 0.18,
                fog_density: 0.00105,
                fog_height_m: 170.0,
                wetness: 0.25,
                snow_load: 0.0,
                sun_elev_deg: 28.0,
                sun_az_deg: 150.0,
                sky_zenith_rgb: [0.54, 0.57, 0.60],
                sky_horizon_rgb: [0.74, 0.76, 0.78],
                sun_rgb: [0.84, 0.86, 0.88],
                sun_strength: 0.26,
                ambient_strength: 0.68,
                haze: 2.2,
                exposure: 1.0,
                fog_light: 1.0,
                ambient_rgb: [0.45, 0.63, 0.86],
                mid_cloud_cover: 0.0,
                high_cloud_cover: 0.0,
                sun_visibility: 1.0,
                wind_az_deg: 70.0,
                time_s: 0.0,
                seed,
            },
            WeatherPreset::FogWhiteout => Self {
                preset,
                wind_mps: 3.0,
                cloud_cover: 1.0,
                cloud_ceiling: 0.08,
                fog_density: 0.0115,
                fog_height_m: 320.0,
                wetness: 0.40,
                snow_load: 0.0,
                sun_elev_deg: 25.0,
                sun_az_deg: 145.0,
                sky_zenith_rgb: [0.74, 0.75, 0.76],
                sky_horizon_rgb: [0.76, 0.77, 0.77],
                sun_rgb: [0.78, 0.79, 0.80],
                sun_strength: 0.08,
                ambient_strength: 0.74,
                haze: 5.0,
                exposure: 1.0,
                fog_light: 1.0,
                ambient_rgb: [0.45, 0.63, 0.86],
                mid_cloud_cover: 0.0,
                high_cloud_cover: 0.0,
                sun_visibility: 1.0,
                wind_az_deg: 70.0,
                time_s: 0.0,
                seed,
            },
            WeatherPreset::RainStorm => Self {
                preset,
                wind_mps: 14.0,
                cloud_cover: 0.98,
                cloud_ceiling: 0.16,
                fog_density: 0.0032,
                fog_height_m: 150.0,
                wetness: 0.92,
                snow_load: 0.0,
                sun_elev_deg: 24.0,
                sun_az_deg: 160.0,
                sky_zenith_rgb: [0.28, 0.31, 0.36],
                sky_horizon_rgb: [0.46, 0.49, 0.53],
                sun_rgb: [0.68, 0.72, 0.78],
                sun_strength: 0.18,
                ambient_strength: 0.55,
                haze: 2.8,
                exposure: 1.0,
                fog_light: 1.0,
                ambient_rgb: [0.45, 0.63, 0.86],
                mid_cloud_cover: 0.0,
                high_cloud_cover: 0.0,
                sun_visibility: 1.0,
                wind_az_deg: 70.0,
                time_s: 0.0,
                seed,
            },
            WeatherPreset::WinterSnow => Self {
                preset,
                wind_mps: 7.0,
                cloud_cover: 0.24,
                cloud_ceiling: 0.52,
                fog_density: 0.00072,
                fog_height_m: 220.0,
                wetness: 0.0,
                snow_load: 0.78,
                sun_elev_deg: 31.0,
                sun_az_deg: 224.0,
                sky_zenith_rgb: [0.16, 0.40, 0.74],
                sky_horizon_rgb: [0.66, 0.78, 0.92],
                sun_rgb: [1.00, 0.97, 0.92],
                sun_strength: 1.10,
                ambient_strength: 0.44,
                haze: 0.6,
                exposure: 1.0,
                fog_light: 1.0,
                ambient_rgb: [0.45, 0.63, 0.86],
                mid_cloud_cover: 0.15,
                high_cloud_cover: 0.5,
                sun_visibility: 1.0,
                wind_az_deg: 70.0,
                time_s: 0.0,
                seed,
            },
        };
        w.refresh_physical_sky();
        w
    }

    /// Canonical Z-up unit direction toward the sun.
    #[inline]
    pub fn sun_dir(&self) -> Vec3 {
        let el = self.sun_elev_deg.to_radians();
        let az = self.sun_az_deg.to_radians();
        Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin()).normalize()
    }

    /// Shared physically based sky state (LUTs) for this weather's haze and sun position.
    pub fn sky(&self) -> Arc<SkyState> {
        sky_state(self.haze, self.sun_elev_deg.clamp(-12.0, 89.0), self.sun_az_deg)
    }

    fn cloud_layer(&self) -> Option<CloudLayer> {
        if self.cloud_cover <= 0.02 {
            return None;
        }
        let cover = self.cloud_cover.clamp(0.0, 1.0);
        let (thick_km, sigma_t, cumulus, scale) = match self.preset {
            WeatherPreset::Fair => (1.4, 32.0, true, 1.0),
            WeatherPreset::WinterSnow => (1.0, 28.0, true, 1.0),
            WeatherPreset::Cloudy => (1.0, 26.0, false, 0.45),
            WeatherPreset::Overcast => (0.9, 32.0, false, 0.5),
            WeatherPreset::RainStorm => (2.0, 45.0, false, 0.6),
            WeatherPreset::FogWhiteout => (0.6, 8.0, false, 0.8),
        };
        let threshold = coverage_threshold(cover);
        Some(CloudLayer {
            kind: CloudKind::Low,
            base_km: 0.6 + self.cloud_ceiling.clamp(0.0, 1.0) * 3.0,
            thick_km,
            sigma_t,
            cumulus,
            cover,
            threshold,
            scale,
        })
    }

    /// Planet-space position to wind-aligned layer coordinates: `x` along the wind, `y` across.
    #[inline]
    fn wind_frame(&self, p: Vec3) -> (f32, f32) {
        let (s, c) = self.wind_az_deg.to_radians().sin_cos();
        (p.x * c + p.y * s, -p.x * s + p.y * c)
    }

    /// Wind speed (m/s) that carries a cloud layer: low clouds ride the boundary-layer wind,
    /// altocumulus the mid-troposphere, cirrus near the jet, each faster with the surface wind.
    pub(crate) fn cloud_wind_mps(&self, kind: CloudKind) -> f32 {
        let u = self.wind_mps.max(0.0);
        match kind {
            CloudKind::Low => 2.0 + 1.4 * u,
            CloudKind::Altocumulus => 10.0 + 1.2 * u,
            CloudKind::Cirrus => 22.0 + 2.0 * u,
        }
    }

    /// Wind-frame position of `p` in a layer's moving air: `(along-wind − drift, across-wind)`.
    #[inline]
    fn advected_frame(&self, kind: CloudKind, p: Vec3) -> (f32, f32) {
        let (px, py) = self.wind_frame(p);
        (px - self.cloud_wind_mps(kind) * self.time_s * 1e-3, py)
    }

    /// All active cloud layers, lowest first.
    pub(crate) fn cloud_layers(&self) -> Vec<CloudLayer> {
        let mut v = Vec::with_capacity(3);
        if let Some(l) = self.cloud_layer() {
            v.push(l);
        }
        if self.mid_cloud_cover > 0.02 {
            v.push(CloudLayer {
                kind: CloudKind::Altocumulus,
                base_km: 4.2,
                thick_km: 0.45,
                sigma_t: 14.0,
                cumulus: false,
                cover: self.mid_cloud_cover.clamp(0.0, 1.0),
                threshold: coverage_threshold(self.mid_cloud_cover.clamp(0.0, 1.0)),
                scale: 1.0,
            });
        }
        if self.high_cloud_cover > 0.02 {
            v.push(CloudLayer {
                kind: CloudKind::Cirrus,
                base_km: 8.5,
                thick_km: 0.6,
                sigma_t: 1.6,
                cumulus: false,
                cover: self.high_cloud_cover.clamp(0.0, 1.0),
                threshold: coverage_threshold(self.high_cloud_cover.clamp(0.0, 1.0)),
                scale: 1.0,
            });
        }
        v
    }

    /// Altocumulus floccus: cells of a few hundred metres, gathered into patches and streets
    /// by a low-frequency field whose area fraction follows the layer's cover.
    fn altocumulus_density(&self, layer: &CloudLayer, p: Vec3, alt: f32, h: f32, detail: bool) -> f32 {
        let (px, py) = self.advected_frame(CloudKind::Altocumulus, p);
        let qc = Vec3::new(px * 0.06, py * 0.10, 0.0);
        let w = fbm3(qc * 1.7 + Vec3::new(3.3, 0.7, 0.0), 2, self.seed ^ 0xA1C0) * 0.8;
        let patch = 0.5 + 0.5 * fbm3(qc + Vec3::new(w, -w, 0.0), 3, self.seed ^ 0xA1C1);
        let pm = smoothstep(layer.threshold, layer.threshold + 0.12, patch);
        if pm <= 0.0 {
            return 0.0;
        }
        // Cells form and dissipate over about ten minutes: drift through the noise's third axis.
        let qf = Vec3::new(px, py, alt * 2.0 + self.time_s * ALTO_EVOLVE_PER_S) / (0.5 * layer.scale);
        let cw = fbm3(qf * 0.35, 2, self.seed ^ 0xA1C2) * 0.5;
        let qw = qf + Vec3::new(cw, -cw, 0.0);
        // Each fleck is a small heap of sub-cells: main cells plus a 2.7× finer cell field.
        let cells = worley3_billow(qw, self.seed ^ 0xA1C3) * 0.68
            + worley3_billow(qw * 2.7 + Vec3::splat(1.9), self.seed ^ 0xA1C6) * 0.32;
        // Flat base, domed top: the threshold rises with height inside the layer.
        let base = smoothstep(0.0, 0.12, h);
        let thr = 0.74 - 0.10 * pm
            + 0.07 * fbm3(qf * 0.6 + Vec3::splat(7.7), 2, self.seed ^ 0xA1C5)
            + 0.22 * smoothstep(0.25, 1.0, h);
        let mut d = smoothstep(thr, thr + 0.10, cells) * base;
        if d > 0.0 && detail {
            let e = 0.5 + 0.5 * fbm3(qf * 3.1, 2, self.seed ^ 0xA1C4);
            d = ((d - (1.0 - e) * 0.45) / 0.55).clamp(0.0, 1.0);
        }
        d
    }

    /// Cirrus: long fibres along the wind (+X), bent by a low-frequency warp, inside broad bands.
    fn cirrus_density(&self, layer: &CloudLayer, p: Vec3, h: f32, detail: bool) -> f32 {
        let (px, py) = self.advected_frame(CloudKind::Cirrus, p);
        // Patches a few tens of km long, so streaks start and stop instead of spanning the sky.
        let band = 0.5 + 0.5 * fbm3(Vec3::new(px * 0.035, py * 0.06, 0.0), 3, self.seed ^ 0xC1A0);
        let bm = smoothstep(layer.threshold, layer.threshold + 0.15, band);
        if bm <= 0.0 {
            return 0.0;
        }
        let lens = (4.0 * h * (1.0 - h)).clamp(0.0, 1.0);
        // Fibres bend with a low-frequency warp and fray (uncinus hooks) with a finer one.
        let bend = fbm3(Vec3::new(px * 0.03, py * 0.03, 0.0), 2, self.seed ^ 0xC1A1) * 5.0
            + fbm3(Vec3::new(px * 0.15, py * 0.15, 0.0), 2, self.seed ^ 0xC1A3) * 0.8;
        let qs = Vec3::new(px * 0.12, (py + bend) * 1.1, 0.0);
        let octaves = if detail { 4 } else { 2 };
        let fib = 0.5 + 0.5 * fbm3(qs, octaves, self.seed ^ 0xC1A2);
        smoothstep(0.5, 0.82, fib) * bm * lens
    }

    /// Fair-weather cumulus as individual clouds: one per jittered cell of a `CU_CELL_KM` grid,
    /// present where a broad coverage field allows. Each is an asymmetric, gently wind-sheared
    /// cluster of 2–5 rising convective turrets with an undulating condensation base, meso- and
    /// fine-scale cauliflower billowing, wispy fringes, and a 20-minute life cycle.
    fn cumulus_density(&self, layer: &CloudLayer, p: Vec3, alt: f32, h: f32, detail: bool, shape_only: bool) -> f32 {
        let (px_raw, py) = self.advected_frame(CloudKind::Low, p);
        let z = alt - layer.base_km;
        // Gentle downwind tilt with altitude: rising convective turrets shear along +px.
        let px = px_raw - z * 0.20;
        let g = CU_CELL_KM;
        let (ci, cj) = ((px / g).floor() as i32, (py / g).floor() as i32);
        let size_k = 0.96 + 1.12 * layer.cover;
        let mut best = -1.0f32;
        for dj in -1..=1 {
            for di in -1..=1 {
                let (i, j) = (ci + di, cj + dj);
                let h0 = cell_hash(i, j, 0, self.seed ^ 0xCC02);
                let life_t = self.time_s / CU_LIFETIME_S + hash_unit(h0, 0);
                let cycle = life_t.floor() as i32;
                let phase = life_t - cycle as f32;
                let hk = cell_hash(i, j, cycle, self.seed ^ 0xCC03);
                let cx = (i as f32 + 0.15 + 0.7 * hash_unit(hk, 1)) * g;
                let cy = (j as f32 + 0.15 + 0.7 * hash_unit(hk, 2)) * g;
                // Fields of cumulus with clear lanes: presence follows a broad field at the centre.
                let field = 0.5 + 0.5 * fbm3(Vec3::new(cx * 0.07, cy * 0.07, 0.0), 2, self.seed ^ 0xCC01);
                let present = (layer.cover * CU_PRESENCE_GAIN + (field - 0.5) * 1.4).clamp(0.0, 1.0);
                if hash_unit(hk, 0) > present {
                    continue;
                }
                let life = (phase * PI).sin().max(0.0).powf(0.6);
                // Many small clouds, few large ones.
                let sz = hash_unit(hk, 3);
                let r = g * (0.17 + 0.45 * sz * sz) * size_k * life;
                if r < 0.02 {
                    continue;
                }
                // Always a multi-turret cluster (2–5 asymmetric lobes) so clouds never read as
                // lonely symmetric eggs or round domes.
                let hb = cell_hash(i, j, cycle, self.seed ^ 0xCC06);
                let n_bub = 2 + (hash_unit(hb, 0) * 3.99) as usize;
                for b in 0..n_bub {
                    let hbb = cell_hash(i, j, cycle * 8 + b as i32, self.seed ^ 0xCC07);
                    let (ox, oy, rb, tb) = if b == 0 {
                        (0.0, 0.0, r * 0.92, 0.85 + 0.85 * hash_unit(h0, 1))
                    } else {
                        let ang = hash_unit(hbb, 0) * 2.0 * PI;
                        let off = r * (0.42 + 0.55 * hash_unit(hbb, 1));
                        (
                            ang.cos() * off,
                            ang.sin() * off,
                            r * (0.36 + 0.44 * hash_unit(hbb, 2)),
                            0.70 + 1.15 * hash_unit(hbb, 3),
                        )
                    };
                    let top = (rb * tb).min(layer.thick_km);
                    if z > top {
                        continue;
                    }
                    let u = z / top;
                    // Undulating condensation base, broadest in the lower third, tapering into
                    // irregular convective turrets aloft.
                    let prof = (1.0 - ((u - 0.28).max(0.0) / 0.72).powi(2)).max(0.0).sqrt()
                        * (0.78 + 0.22 * smoothstep(0.0, 0.28, u));
                    let rad = rb * prof;
                    if rad < 1e-3 {
                        continue;
                    }
                    // Per-turret horizontal anisotropy (0.72..1.32) breaks circular cross-sections.
                    let hbe = cell_hash(i, j, cycle * 16 + b as i32, self.seed ^ 0xCC09);
                    let rot = hash_unit(hbe, 0) * PI;
                    let (sr, cr) = rot.sin_cos();
                    let stretch = 0.76 + 0.48 * hash_unit(hbe, 1);
                    let (dx, dy) = (px - cx - ox, py - cy - oy);
                    let lx = (dx * cr + dy * sr) / stretch;
                    let ly = (-dx * sr + dy * cr) * stretch;
                    best = best.max(1.0 - (lx * lx + ly * ly).sqrt() / rad);
                }
            }
        }
        if best < -0.58 {
            return 0.0;
        }
        if shape_only {
            // Far shadow samples: macro cluster shape without fine billow noise.
            return smoothstep(0.0, 0.24, best + 0.04) * smoothstep(0.03, 0.14, z);
        }
        // Multi-scale cauliflower billowing + 3D turbulent fbm erosion: bold ~550 m convective
        // lobes carve the macro shape, ~250 m billows + 3-octave 3D turbulence shred smooth
        // bubble outlines into irregular ragged cumulus domes and undulating undersides.
        let churn = self.time_s * LOW_DETAIL_CHURN_PER_S;
        let q = Vec3::new(px, py, z + churn) / CU_BILLOW_KM;
        let relief = 0.65 + 0.35 * smoothstep(0.0, 0.30, h);
        let meso = worley3_billow(q * 0.46 + Vec3::new(2.3, -1.7, 0.5), self.seed ^ 0xCC0A) - 0.54;
        let billow = worley3_billow(q, self.seed ^ 0xCC04) - 0.55;
        let turb = fbm3(q * 0.68 + Vec3::new(-3.1, 1.4, 0.8), 3, self.seed ^ 0xCC08);
        let mut f = best + (meso * 0.52 + billow * 0.44 + turb * 0.48) * relief;
        if detail {
            let fine = worley3_billow(q * 2.7 + Vec3::splat(1.7), self.seed ^ 0xCC05) - 0.55;
            f += fine * 0.20 * relief;
        }
        // Organic undulating condensation base driven by 3D turbulence (no concentric bullseye ring).
        let z_floor = 0.01 + 0.13 * (0.5 + 0.5 * turb);
        let base_fade = smoothstep(z_floor, z_floor + 0.09, z);
        smoothstep(0.0, 0.25, f) * base_fade
    }

    /// Cloud density in `[0, 1]` at planet-space position `p` (km). `detail` adds the
    /// high-frequency erosion; shadow rays skip it.
    /// Density for shadow samples far from the shaded point, where surface detail no longer
    /// matters: for cumulus only the bubble shapes, without the (costly) billow noise.
    fn shadow_density_far(&self, layer: &CloudLayer, p: Vec3) -> f32 {
        if layer.kind == CloudKind::Low && layer.cumulus {
            let alt = p.length() - EARTH_RADIUS_KM;
            let h = (alt - layer.base_km) / layer.thick_km;
            if !(0.0..=1.0).contains(&h) {
                return 0.0;
            }
            return self.cumulus_density(layer, p, alt, h, false, true);
        }
        self.cloud_density(layer, p, false)
    }

    fn cloud_density(&self, layer: &CloudLayer, p: Vec3, detail: bool) -> f32 {
        let alt = p.length() - EARTH_RADIUS_KM;
        let h = (alt - layer.base_km) / layer.thick_km;
        if !(0.0..=1.0).contains(&h) {
            return 0.0;
        }
        match layer.kind {
            CloudKind::Altocumulus => return self.altocumulus_density(layer, p, alt, h, detail),
            CloudKind::Cirrus => return self.cirrus_density(layer, p, h, detail),
            CloudKind::Low if layer.cumulus => return self.cumulus_density(layer, p, alt, h, detail, false),
            CloudKind::Low => {}
        }
        // Locally flat layer coordinates; one noise unit is 4 km (times the layer scale).
        let (px, py) = self.advected_frame(CloudKind::Low, p);
        // Cumulus grow and decay over roughly a quarter of an hour; the small-scale billows churn
        // faster.
        let mut q = Vec3::new(px, py, alt + self.time_s * LOW_EVOLVE_PER_S) * (0.25 / layer.scale);
        if !layer.cumulus {
            q.x *= 0.55; // stratiform decks stretch along the wind
        }
        let warp = Vec3::new(
            fbm3(q * 0.55, 2, self.seed ^ 0xC401),
            fbm3(q * 0.55 + Vec3::new(5.2, 1.3, 2.7), 2, self.seed ^ 0xC402),
            0.0,
        ) * 0.6;
        let qw = q + warp;
        let macro_n = 0.5 + 0.5 * fbm3(qw * 0.53, 3, self.seed ^ 0xC10D);
        let lobes = worley3_billow(qw * 1.4, self.seed ^ 0xC20D);
        let shape = if layer.cumulus {
            macro_n * 0.62 + lobes * 0.38
        } else {
            macro_n * 0.45 + lobes * 0.55
        };
        // Flat condensation base; the threshold rises with height so tops round off.
        let (base_w, top_from, top_gain) = if layer.cumulus { (0.07, 0.15, 0.95) } else { (0.15, 0.45, 0.9) };
        let base_ramp = smoothstep(0.0, base_w, h);
        let thr = layer.threshold + smoothstep(top_from, 1.0, h) * (1.0 - layer.threshold) * top_gain;
        // Steep ramp: crisp cloud boundaries with dense cores (lighting supplies the gradation).
        let ramp = if layer.cumulus { 0.35 } else { 0.5 };
        let d = ((shape - thr) / ((1.0 - thr) * ramp).max(0.02)).clamp(0.0, 1.0) * base_ramp;
        if d <= 0.0 || !detail {
            return d;
        }
        let churn = Vec3::new(0.0, 0.0, self.time_s * LOW_DETAIL_CHURN_PER_S);
        let det = worley3_billow(qw * 5.5 + Vec3::splat(3.1) + churn, self.seed ^ 0xC30D) * 0.65
            + (0.5 + 0.5 * fbm3(qw * 9.0 + churn * 1.6, 2, self.seed ^ 0xC10E)) * 0.35;
        let erode = (1.0 - det) * if layer.cumulus { 0.55 } else { 0.3 };
        ((d - erode) / (1.0 - erode)).clamp(0.0, 1.0)
    }

    /// Raymarch the cloud layer from the viewer: Beer–Lambert extinction, raymarched sun shadow,
    /// dual-lobe Henyey–Greenstein phase, Wrenninge multi-octave multiple scattering, and sky /
    /// ground ambient from the atmosphere LUTs. Radiance is relative to `E_sun = 1`.
    fn march_clouds(&self, sky: &SkyState, layer: &CloudLayer, rd: Vec3, jitter: f32) -> Option<CloudHit> {
        const MAX_PATH_KM: f32 = 90.0;
        if rd.z < -0.02 {
            return None;
        }
        let ro = SkyState::view_origin();
        let r_base = EARTH_RADIUS_KM + layer.base_km;
        let t0 = ray_sphere(ro, rd, r_base)?.1;
        let t1 = ray_sphere(ro, rd, r_base + layer.thick_km)?.1.min(t0 + MAX_PATH_KM);
        if t1 <= t0 {
            return None;
        }
        let path = t1 - t0;
        // Continuous perspective-adaptive coarse step: avoids integer step-count scanline jumps
        // and keeps distant grazing cumulus resolved smaller than individual cloud puffs.
        let (base_dt, dist_scale) = match layer.kind {
            CloudKind::Low => ((path / 26.0).min(0.42), 48.0f32),
            CloudKind::Altocumulus => ((path / 16.0).min(0.45), 60.0f32),
            CloudKind::Cirrus => (path / 8.0, 1.0e9f32),
        };

        let sun = sky.sun_dir;
        let cos_t = rd.dot(sun);
        let mut phases = [0.0f32; CLOUD_OCTAVES];
        let mut k = 1.0f32;
        for ph in phases.iter_mut() {
            *ph = CLOUD_LOBE_BLEND * henyey_greenstein(cos_t, CLOUD_G_FORWARD * k)
                + (1.0 - CLOUD_LOBE_BLEND) * henyey_greenstein(cos_t, CLOUD_G_BACK * k);
            k *= CLOUD_MS_PHASE;
        }
        let amb_up = sky.mean_sky_radiance_up;
        let hor_sun = twilight_horizon_fill(sky, rd, cos_t, self.cloud_cover);
        let e_ground = sky.sun_transmittance_view * sun.z.max(0.0) * (1.0 - 0.6 * self.cloud_cover)
            + sky.sky_irradiance_view;
        let amb_ground = e_ground * (sky.luts.params.ground_albedo / PI);
        let light_len = (layer.thick_km / sun.z.max(0.35)).min(layer.thick_km * 3.0);

        let mut trans = 1.0f32;
        let mut scat = Vec3::ZERO;
        let mut depth_acc = 0.0f32;
        let mut w_acc = 0.0f32;
        // Two-speed march: coarse steps through clear air; on entering cloud, back up one coarse
        // step and continue at a quarter of it, so the visible surface is resolved to a fraction
        // of an optical depth instead of wherever one jittered coarse step lands (edge grain).
        // Back to coarse after a run of empty fine samples.
        const REFINE: f32 = 4.0;
        const EMPTY_TO_COARSE: u32 = 4;
        let mut t = t0 + jitter * base_dt;
        let mut fine = false;
        let mut empty = 0u32;
        // Fine samples already showed the air before here is clear: never back up past it.
        let mut clear_to = t0;
        let mut budget = 240usize;
        while t < t1 && budget > 0 {
            budget -= 1;
            let coarse_dt = base_dt * (1.0 + (t - t0).max(0.0) / dist_scale);
            let fine_dt = coarse_dt / REFINE;
            let step = if fine { fine_dt } else { coarse_dt };
            let p = ro + rd * t;
            let fade = 1.0 - smoothstep(0.6 * MAX_PATH_KM, MAX_PATH_KM, t - t0);
            // The finest detail (about 90 m) is smaller than a pixel beyond roughly 30 km, where it
            // would only sparkle: drop it there, dithered by the jitter so no seam shows.
            let d = self.cloud_density(layer, p, t < 25.0 + 10.0 * jitter) * fade;
            if d <= 1e-3 {
                if fine {
                    empty += 1;
                    if empty >= EMPTY_TO_COARSE {
                        fine = false;
                        empty = 0;
                        clear_to = t;
                    }
                }
                t += step;
                continue;
            }
            if !fine {
                fine = true;
                empty = 0;
                t = (t - coarse_dt + jitter * fine_dt).max(clear_to);
                continue;
            }
            empty = 0;
            // Inside, aim for about 0.35 optical depth per step, capped tightly enough at grazing
            // angles so distant cumulus never slice into horizontal bands.
            let dt = (0.35 / (d * layer.sigma_t)).clamp(fine_dt.min(0.08), 1.5 * fine_dt);
            // Raymarched optical depth toward the sun.
            let mut tau = 0.0f32;
            let mut prev = 0.0f32;
            for f in CLOUD_SHADOW_TAPS {
                let dist = f * light_len;
                let q = p + sun * dist;
                let dens = if dist < 0.6 { self.cloud_density(layer, q, false) } else { self.shadow_density_far(layer, q) };
                tau += dens * layer.sigma_t * (dist - prev);
                prev = dist;
            }
            let mut s_sun = 0.0f32;
            let (mut a, mut b) = (1.0f32, 1.0f32);
            for ph in phases {
                s_sun += b * (-a * tau).exp() * ph;
                a *= CLOUD_MS_EXTINCTION;
                b *= CLOUD_MS_SCATTERING;
            }
            // Optical depth to the layer top, for sky light coming down through the deck.
            let r_p = p.length();
            let alt_p = r_p - EARTH_RADIUS_KM;
            let h = ((alt_p - layer.base_km) / layer.thick_km).clamp(0.0, 1.0);
            let up_len = (1.0 - h) * layer.thick_km;
            // Optical depth into the upper sky hemisphere (fanned cone, not a vertical laser line,
            // so overhead cloud undersides shade softly without projecting hard oval bubble rings).
            let mut tau_up = 0.0f32;
            const UP_CONE: [(f32, f32, f32, bool); 4] = [
                (0.0, 0.0, 0.14, true),
                (0.20, 0.14, 0.34, true),
                (-0.22, 0.16, 0.58, false),
                (0.04, -0.24, 0.86, false),
            ];
            for (ox, oy, f, use_billow) in UP_CONE {
                let q = p + Vec3::new(ox * up_len, oy * up_len, f * up_len);
                let dens = if use_billow {
                    self.cloud_density(layer, q, false)
                } else {
                    self.shadow_density_far(layer, q)
                };
                tau_up += dens * layer.sigma_t * (0.25 * up_len);
            }
            let (sun_light, amb_local) = cloud_twilight_light(sky, p, r_p, amb_up);
            // Optical depth on the far side, along the beam away from the sun, to the layer edge.
            let to_edge = if sun.z > 1e-3 {
                (alt_p - layer.base_km) / sun.z
            } else if sun.z < -1e-3 {
                (layer.base_km + layer.thick_km - alt_p) / -sun.z
            } else {
                light_len
            };
            let far_len = to_edge.clamp(0.0, light_len);
            let mut tau_far = 0.0f32;
            for f in [0.15f32, 0.45, 0.8] {
                tau_far += self.shadow_density_far(layer, p - sun * (f * far_len)) * layer.sigma_t * far_len / 3.0;
            }
            // Deep multiple scattering the octave series cannot reach: the two-stream diffuse
            // field along the beam. In a conservative slab it falls linearly with depth, from
            // about E/π at the sunlit face to T_d·E/π (half that at the very boundary) at the far
            // one, where T_d = 1 / (1 + k τ) and k = ¾(1 − g). It only exists once the beam has
            // been scattered out of its (strongly forward) direction: weight by 1 − e^(−2(1−g)τ).
            let k = 0.75 * (1.0 - CLOUD_DIFFUSE_G);
            let tau_tot = tau + tau_far;
            let field = (0.5 + k * tau_far) / (1.0 + k * tau_tot);
            let diffuse = sun_light * (field * (1.0 - (-2.0 * (1.0 - CLOUD_DIFFUSE_G) * tau_tot).exp()) / PI);
            // Sky light from above. Single scattering of a uniform hemisphere gives L/2, but in a
            // conservative medium multiple scattering drives the interior radiance toward the
            // incident L itself, attenuated by diffuse transmission from the layer top.
            let ambient = amb_local * (AMBIENT_MS * diffuse_transmission(tau_up))
                + hor_sun * diffuse_transmission(0.6 * tau + 0.4 * tau_up)
                + amb_ground * (0.5 * (1.0 - 0.5 * h));
            let source = sun_light * s_sun + diffuse + ambient;
            let step_t = (-d * layer.sigma_t * dt).exp();
            let absorbed = trans * (1.0 - step_t);
            scat += source * absorbed;
            depth_acc += t * absorbed;
            w_acc += absorbed;
            trans *= step_t;
            if trans < 0.01 {
                break;
            }
            t += dt;
        }
        if w_acc < 1e-4 {
            return None;
        }
        Some(CloudHit {
            scattered: scat,
            transmittance: trans,
            depth_km: depth_acc / w_acc,
        })
    }

    /// Single-speed reflection cloud march: no 4× fine refinement and fewer shape-only
    /// shadow/ambient/far-side taps, keeping exact primary cloud density so gaps and silhouettes
    /// match the sky above.
    fn march_clouds_fast(&self, sky: &SkyState, layer: &CloudLayer, rd: Vec3, jitter: f32) -> Option<CloudHit> {
        const MAX_PATH_KM: f32 = 90.0;
        if rd.z < -0.02 {
            return None;
        }
        let ro = SkyState::view_origin();
        let r_base = EARTH_RADIUS_KM + layer.base_km;
        let t0 = ray_sphere(ro, rd, r_base)?.1;
        let t1 = ray_sphere(ro, rd, r_base + layer.thick_km)?.1.min(t0 + MAX_PATH_KM);
        if t1 <= t0 {
            return None;
        }
        let path = t1 - t0;
        let n = match layer.kind {
            CloudKind::Low => (18.0 + (path / layer.thick_km * 1.5).min(14.0)) as usize,
            CloudKind::Altocumulus => (10.0 + (path / layer.thick_km * 0.6).min(12.0)) as usize,
            CloudKind::Cirrus => 5,
        };
        let dt = path / n as f32;

        let sun = sky.sun_dir;
        let cos_t = rd.dot(sun);
        let mut phases = [0.0f32; CLOUD_OCTAVES];
        let mut k = 1.0f32;
        for ph in phases.iter_mut() {
            *ph = CLOUD_LOBE_BLEND * henyey_greenstein(cos_t, CLOUD_G_FORWARD * k)
                + (1.0 - CLOUD_LOBE_BLEND) * henyey_greenstein(cos_t, CLOUD_G_BACK * k);
            k *= CLOUD_MS_PHASE;
        }
        let amb_up = sky.mean_sky_radiance_up;
        let hor_sun = twilight_horizon_fill(sky, rd, cos_t, self.cloud_cover);
        let e_ground = sky.sun_transmittance_view * sun.z.max(0.0) * (1.0 - 0.6 * self.cloud_cover)
            + sky.sky_irradiance_view;
        let amb_ground = e_ground * (sky.luts.params.ground_albedo / PI);
        let light_len = (layer.thick_km / sun.z.max(0.35)).min(layer.thick_km * 3.0);
        let k_diff = 0.75 * (1.0 - CLOUD_DIFFUSE_G);

        let mut trans = 1.0f32;
        let mut scat = Vec3::ZERO;
        let mut depth_acc = 0.0f32;
        let mut w_acc = 0.0f32;
        for s in 0..n {
            let t = t0 + (s as f32 + jitter) * dt;
            let p = ro + rd * t;
            let fade = 1.0 - smoothstep(0.6 * MAX_PATH_KM, MAX_PATH_KM, t - t0);
            let d = self.cloud_density(layer, p, t < 25.0) * fade;
            if d <= 1e-3 {
                continue;
            }
            let mut tau = 0.0f32;
            let mut prev = 0.0f32;
            for f in REFL_SHADOW_TAPS {
                let dist = f * light_len;
                let dens = self.shadow_density_far(layer, p + sun * dist);
                tau += dens * layer.sigma_t * (dist - prev);
                prev = dist;
            }
            let mut s_sun = 0.0f32;
            let (mut a, mut b) = (1.0f32, 1.0f32);
            for ph in phases {
                s_sun += b * (-a * tau).exp() * ph;
                a *= CLOUD_MS_EXTINCTION;
                b *= CLOUD_MS_SCATTERING;
            }
            let r_p = p.length();
            let alt_p = r_p - EARTH_RADIUS_KM;
            let h = ((alt_p - layer.base_km) / layer.thick_km).clamp(0.0, 1.0);
            let up_len = (1.0 - h) * layer.thick_km;
            let mut tau_up = 0.0f32;
            for f in [0.28f32, 0.75] {
                tau_up += self.shadow_density_far(layer, p + Vec3::Z * (f * up_len))
                    * layer.sigma_t
                    * (0.5 * up_len);
            }
            let (sun_light, amb_local) = cloud_twilight_light(sky, p, r_p, amb_up);
            let to_edge = if sun.z > 1e-3 {
                (alt_p - layer.base_km) / sun.z
            } else if sun.z < -1e-3 {
                (layer.base_km + layer.thick_km - alt_p) / -sun.z
            } else {
                light_len
            };
            let far_len = to_edge.clamp(0.0, light_len);
            let mut tau_far = 0.0f32;
            for f in [0.25f32, 0.72] {
                tau_far += self.shadow_density_far(layer, p - sun * (f * far_len))
                    * layer.sigma_t
                    * (0.5 * far_len);
            }
            let tau_tot = tau + tau_far;
            let field = (0.5 + k_diff * tau_far) / (1.0 + k_diff * tau_tot);
            let diffuse = sun_light * (field * (1.0 - (-2.0 * (1.0 - CLOUD_DIFFUSE_G) * tau_tot).exp()) / PI);
            let ambient = amb_local * (AMBIENT_MS * diffuse_transmission(tau_up))
                + hor_sun * diffuse_transmission(0.6 * tau + 0.4 * tau_up)
                + amb_ground * (0.5 * (1.0 - 0.5 * h));
            let source = sun_light * s_sun + diffuse + ambient;
            let step_t = (-d * layer.sigma_t * dt).exp();
            let absorbed = trans * (1.0 - step_t);
            scat += source * absorbed;
            depth_acc += t * absorbed;
            w_acc += absorbed;
            trans *= step_t;
            if trans < 0.01 {
                break;
            }
        }
        if w_acc < 1e-4 {
            return None;
        }
        Some(CloudHit {
            scattered: scat,
            transmittance: trans,
            depth_km: depth_acc / w_acc,
        })
    }

    fn sky_radiance_reflection_with_layers(
        &self,
        sky: &SkyState,
        layers: &[CloudLayer],
        rd: Vec3,
        jitter: f32,
    ) -> Vec3 {
        let dir = rd.normalize_or_zero();
        let mut l = sky.sky_view_radiance(dir);
        for layer in layers.iter().rev() {
            if let Some(hit) = self.march_clouds_fast(sky, layer, dir, jitter) {
                let (inscatter, t_air) = sky.aerial_perspective(dir, hit.depth_km);
                l = l * hit.transmittance + inscatter * (1.0 - hit.transmittance) + t_air * hit.scattered;
            }
        }
        if self.preset == WeatherPreset::FogWhiteout {
            let flat = Vec3::new(dir.x, dir.y, 0.03).normalize_or_zero();
            let mist = luminance(sky.sky_view_radiance(flat)) * 0.95;
            l = l.lerp(Vec3::splat(mist), 0.88);
        }
        l
    }

    /// Cheaper sky-and-cloud radiance (no solar disk) for water reflections using a single-speed
    /// shape-only cloud march.
    #[must_use]
    pub fn sky_radiance_reflection_at(&self, sky: &SkyState, rd: Vec3) -> Vec3 {
        let layers = self.cloud_layers();
        self.sky_radiance_reflection_with_layers(sky, &layers, rd.normalize_or(Vec3::Z), 0.5)
    }

    /// Cached upper-hemisphere reflection sky dome for fast per-pixel water reflections.
    pub fn reflection_sky(&self) -> Arc<ReflectionSky> {
        let key: ReflectionKey = [
            self.sun_elev_deg.to_bits(),
            self.sun_az_deg.to_bits(),
            self.haze.to_bits(),
            self.cloud_cover.to_bits(),
            self.cloud_ceiling.to_bits(),
            self.mid_cloud_cover.to_bits(),
            self.high_cloud_cover.to_bits(),
            self.wind_az_deg.to_bits(),
            self.wind_mps.to_bits(),
            self.time_s.to_bits(),
            self.preset as u32,
            self.seed as u32,
            (self.seed >> 32) as u32,
        ];
        if let Some((_, rs)) = reflection_cache()
            .lock()
            .expect("reflection sky cache lock poisoned")
            .iter()
            .find(|(k, _)| *k == key)
        {
            return rs.clone();
        }
        let rs = Arc::new(self.build_reflection_sky());
        let mut cache = reflection_cache()
            .lock()
            .expect("reflection sky cache lock poisoned");
        if let Some((_, existing)) = cache.iter().find(|(k, _)| *k == key) {
            return existing.clone();
        }
        if cache.len() >= 8 {
            cache.remove(0);
        }
        cache.push((key, rs.clone()));
        rs
    }

    fn build_reflection_sky(&self) -> ReflectionSky {
        let sky = self.sky();
        let layers = self.cloud_layers();
        let (w, h) = (REFL_SKY_W, REFL_SKY_H);
        let mut grid = vec![Vec3::ZERO; w * h];
        #[cfg(not(target_arch = "wasm32"))]
        {
            let threads = std::thread::available_parallelism()
                .map(|p| p.get().clamp(1, 4))
                .unwrap_or(4);
            let rows_per = h.div_ceil(threads);
            let sky_ref = sky.as_ref();
            let layers_ref = layers.as_slice();
            std::thread::scope(|sc| {
                for (ci, chunk) in grid.chunks_mut(rows_per * w).enumerate() {
                    let y0 = ci * rows_per;
                    sc.spawn(move || {
                        let chunk_rows = chunk.len() / w;
                        for dy in 0..chunk_rows {
                            let j = y0 + dy;
                            let v = (j as f32 + 0.5) / h as f32;
                            let row = &mut chunk[dy * w..(dy + 1) * w];
                            for (i, cell) in row.iter_mut().enumerate() {
                                let u = (i as f32 + 0.5) / w as f32;
                                let dir = ReflectionSky::uv_to_dir(u, v);
                                *cell = self.sky_radiance_reflection_with_layers(sky_ref, layers_ref, dir, 0.5);
                            }
                        }
                    });
                }
            });
        }
        #[cfg(target_arch = "wasm32")]
        {
            for j in 0..h {
                let v = (j as f32 + 0.5) / h as f32;
                for i in 0..w {
                    let u = (i as f32 + 0.5) / w as f32;
                    let dir = ReflectionSky::uv_to_dir(u, v);
                    grid[j * w + i] = self.sky_radiance_reflection_with_layers(&sky, &layers, dir, 0.5);
                }
            }
        }
        ReflectionSky { width: w, height: h, grid }
    }

    fn sky_radiance_with(&self, sky: &SkyState, rd: Vec3, sun_disk: bool) -> Vec3 {
        let dir = rd.normalize_or_zero();
        let mut l = sky.sky_view_radiance(dir);
        if sun_disk {
            l += sky.sun_disk_radiance(dir);
        }
        let jitter = ((dir.x * 1298.98 + dir.y * 7823.3 + dir.z * 3771.9).sin() * 43758.547)
            .fract()
            .abs();
        // Composite far to near: each layer sees everything above it as its background.
        for layer in self.cloud_layers().iter().rev() {
            if let Some(hit) = self.march_clouds(sky, layer, dir, jitter) {
                // Air between viewer and cloud: L = T_c·L_bg + (1 − T_c)·L_in + T_air·L_cloud.
                let (inscatter, t_air) = sky.aerial_perspective(dir, hit.depth_km);
                l = l * hit.transmittance + inscatter * (1.0 - hit.transmittance) + t_air * hit.scattered;
            }
        }
        if self.preset == WeatherPreset::FogWhiteout {
            let flat = Vec3::new(dir.x, dir.y, 0.03).normalize_or_zero();
            let mist = luminance(sky.sky_view_radiance(flat)) * 0.95;
            l = l.lerp(Vec3::splat(mist), 0.88);
        }
        l
    }

    /// `evaluate_sky_radiance` with a sky state fetched once by the caller, optionally without
    /// the solar disk (for reflections that add the sun as a specular lobe).
    pub fn sky_radiance_at(&self, sky: &SkyState, rd: Vec3, sun_disk: bool) -> Vec3 {
        self.sky_radiance_with(sky, rd.normalize_or(Vec3::Z), sun_disk)
    }

    /// HDR sky radiance along `rd` (Z-up), relative to unit solar illuminance: precomputed
    /// atmosphere, solar disk and the lit cloud deck with aerial perspective. No exposure applied.
    pub fn evaluate_sky_radiance(&self, rd: Vec3) -> Vec3 {
        self.sky_radiance_with(&self.sky(), rd, true)
    }

    /// Display-encoded sky colour for the legacy display-referred renderer: `evaluate_sky_radiance`
    /// times `exposure`, encoded so that the renderer's resolve feeds the same linear value to
    /// its ACES curve. Rays below the horizon see the planet's surface through the air.
    pub fn evaluate_sky_rgb(&self, rd: Vec3) -> [f32; 3] {
        self.evaluate_sky_rgb_with(&self.sky(), rd)
    }

    /// Unclamped exposed linear HDR sky radiance along `rd` (Z-up), including the solar disk,
    /// clouds, lens glare, and below-horizon ground haze.
    #[must_use]
    pub fn evaluate_sky_linear_with(&self, sky: &SkyState, rd: Vec3) -> Vec3 {
        let d = rd.normalize_or(Vec3::X);
        let l = if d.z < 0.0 {
            self.below_horizon_radiance(sky, d)
        } else {
            self.sky_radiance_with(sky, d, true)
        };
        (l + self.sun_glare(sky, d)) * self.exposure
    }

    /// `evaluate_sky_rgb` with a sky state fetched once by the caller (per-pixel loops).
    pub fn evaluate_sky_rgb_with(&self, sky: &SkyState, rd: Vec3) -> [f32; 3] {
        encode_display(self.evaluate_sky_linear_with(sky, rd))
    }

    /// Radiance along a ray that leaves the modelled world below the horizon: the air down to the
    /// planet's surface plus that surface (albedo `ground_albedo`, lit by the sun and sky and
    /// dimmed by the clouds like the fog), seen through the air in between.
    pub fn below_horizon_radiance(&self, sky: &SkyState, d: Vec3) -> Vec3 {
        let (l_in, t, hit_ground) = sky.luts.integrate(SkyState::view_origin(), d, sky.sun_dir, 1.0e4, 10);
        // `integrate` already adds the sunlit ground; add what the sky lights it with.
        let mut l = l_in;
        if hit_ground {
            l += t * sky.sky_irradiance_view * (sky.luts.params.ground_albedo / PI);
        }
        l * self.fog_light
    }

    /// Camera glare around the sun (lens and sensor scatter, the "bloom" of the reference
    /// footage): a narrow core plus a long `1/θ²` tail, scaled by the transmitted sun and by how
    /// much of the disk is visible through cloud. A camera effect, so it is not part of
    /// `evaluate_sky_radiance`.
    pub fn sun_glare(&self, sky: &SkyState, dir: Vec3) -> Vec3 {
        if self.sun_visibility <= 0.0 {
            return Vec3::ZERO;
        }
        let theta = dir.normalize_or_zero().dot(sky.sun_dir).clamp(-1.0, 1.0).acos();
        let core = (-theta / GLARE_CORE_RAD).exp() * GLARE_CORE;
        let tail = GLARE_TAIL / (1.0 + (theta / GLARE_TAIL_RAD).powi(2));
        sky.sun_transmittance_view * ((core + tail) * self.sun_visibility)
    }

    /// Display-encoded distance-fog colour for a view ray `rd`: the aerial-perspective colour of
    /// near-ground air in that azimuth (warm toward a low sun, blue away from it, dim once the
    /// air is in the Earth's shadow), dimmed by `fog_light` under clouds, with exposure applied.
    pub fn fog_rgb_with(&self, sky: &SkyState, rd: Vec3) -> [f32; 3] {
        encode_display(sky.fog_radiance(rd) * (self.fog_light * self.exposure))
    }

    /// Physically based surface lighting for this weather (cached per state). Call after
    /// `refresh_physical_sky`, since it bakes in the current exposure.
    pub fn surface_lighting(&self) -> Arc<SurfaceLighting> {
        let key: LightingKey = [
            self.sun_elev_deg.to_bits(),
            self.sun_az_deg.to_bits(),
            self.haze.to_bits(),
            self.cloud_cover.to_bits(),
            self.cloud_ceiling.to_bits(),
            self.mid_cloud_cover.to_bits(),
            self.high_cloud_cover.to_bits(),
            self.wind_az_deg.to_bits(),
            self.wind_mps.to_bits(),
            self.time_s.to_bits(),
            self.exposure.to_bits(),
            self.preset as u32,
            self.seed as u32,
            (self.seed >> 32) as u32,
        ];
        if let Some((_, l)) = lighting_cache().lock().unwrap().iter().find(|(k, _)| *k == key) {
            return l.clone();
        }
        let l = Arc::new(self.build_surface_lighting());
        let mut c = lighting_cache().lock().unwrap();
        if c.len() >= 8 {
            c.remove(0);
        }
        c.push((key, l.clone()));
        l
    }

    fn build_surface_lighting(&self) -> SurfaceLighting {
        let sky = self.sky();
        let sun = sky.sun_dir;
        let layers = self.cloud_layers();

        // Cloud shadow on the ground: optical depth of every layer along the sun ray.
        let res = if layers.is_empty() || sun.z <= 0.0 { 0 } else { CLOUD_SHADOW_RES };
        let mut shadow = vec![1.0f32; res * res];
        for j in 0..res {
            for i in 0..res {
                let x = (i as f32 / (res - 1) as f32 * 2.0 - 1.0) * CLOUD_SHADOW_HALF_M;
                let y = (j as f32 / (res - 1) as f32 * 2.0 - 1.0) * CLOUD_SHADOW_HALF_M;
                shadow[j * res + i] = self.cloud_transmittance_toward_sun(&layers, x, y, sun);
            }
        }
        let mean_t = if sun.z <= 0.0 {
            0.0
        } else if res == 0 {
            1.0
        } else {
            shadow.iter().sum::<f32>() / shadow.len() as f32
        };

        // Radiance SH: clouded sky over the upper hemisphere, lit ground below.
        let (n_mu, n_phi) = (8usize, 16usize);
        let mut sh = [Vec3::ZERO; 9];
        let mut e_sky = Vec3::ZERO;
        let dw = 2.0 * PI / (n_mu * n_phi) as f32; // each hemisphere sample's solid angle
        for a in 0..n_mu {
            let mu = (a as f32 + 0.5) / n_mu as f32;
            let s = (1.0 - mu * mu).sqrt();
            for b in 0..n_phi {
                let phi = 2.0 * PI * (b as f32 + 0.5) / n_phi as f32;
                let d = Vec3::new(s * phi.cos(), s * phi.sin(), mu);
                let l = self.sky_radiance_with(&sky, d, false);
                e_sky += l * (mu * dw);
                let y = sh9(d);
                for k in 0..9 {
                    sh[k] += l * (y[k] * dw);
                }
            }
        }
        let e_ground = e_sky + sky.sun_transmittance_view * (sun.z.max(0.0) * mean_t);
        for c in sh.iter_mut() {
            *c *= self.exposure;
        }
        SurfaceLighting {
            sun_dir: sun,
            sun_irradiance: sky.sun_transmittance_view * self.exposure,
            sh,
            ground_irradiance: e_ground * self.exposure,
            ground_albedo: sky.luts.params.ground_albedo,
            shadow,
            shadow_res: res,
            shadow_half_m: CLOUD_SHADOW_HALF_M,
            mean_cloud_transmittance: mean_t,
        }
    }

    /// Transmittance of `layers` along the sun ray from ground point `(x_m, y_m)`.
    fn cloud_transmittance_toward_sun(&self, layers: &[CloudLayer], x_m: f32, y_m: f32, sun: Vec3) -> f32 {
        let p0 = Vec3::new(x_m * 1e-3, y_m * 1e-3, EARTH_RADIUS_KM + 0.01);
        let mut tau = 0.0f32;
        for layer in layers {
            let r0 = EARTH_RADIUS_KM + layer.base_km;
            let (Some(a), Some(b)) = (ray_sphere(p0, sun, r0), ray_sphere(p0, sun, r0 + layer.thick_km)) else {
                continue;
            };
            let (t0, t1) = (a.1, b.1.min(a.1 + 25.0));
            if t1 <= t0 {
                continue;
            }
            let n = 10;
            let dt = (t1 - t0) / n as f32;
            for k in 0..n {
                let p = p0 + sun * (t0 + (k as f32 + 0.5) * dt);
                tau += self.cloud_density(layer, p, false) * layer.sigma_t * dt;
            }
            if tau > 12.0 {
                break;
            }
        }
        // Delta scaling: cloud particles scatter most light forward by a few degrees, which still
        // lands like direct sun, so the beam's effective optical depth is τ (1 − g²).
        (-tau * (1.0 - CLOUD_G_FORWARD * CLOUD_G_FORWARD)).exp()
    }

    /// Re-meter exposure and re-derive the display palette (`sky_zenith_rgb`, `sky_horizon_rgb`,
    /// `sun_rgb`) from the physical sky. Call after changing the sun, haze or clouds.
    pub fn refresh_physical_sky(&mut self) {
        let sky = self.sky();
        // Meter like a camera: horizontal illuminance from the clouded sky plus the direct sun.
        let (n_mu, n_phi) = (6usize, 12usize);
        let mut e_sky = Vec3::ZERO;
        for a in 0..n_mu {
            let mu = (a as f32 + 0.5) / n_mu as f32;
            let s = (1.0 - mu * mu).sqrt();
            for b in 0..n_phi {
                let phi = 2.0 * PI * (b as f32 + 0.5) / n_phi as f32;
                e_sky += self.sky_radiance_with(&sky, Vec3::new(s * phi.cos(), s * phi.sin(), mu), false) * mu;
            }
        }
        e_sky *= 2.0 * PI / (n_mu * n_phi) as f32;
        // Mean cloud transmittance over a 15° cone around the sun, so metering tracks cloud
        // cover rather than whether one cloud happens to sit on the disk.
        let layers = self.cloud_layers();
        let cloud_t = |d: Vec3| -> f32 {
            layers
                .iter()
                .map(|l| self.march_clouds(&sky, l, d, 0.5).map(|h| h.transmittance).unwrap_or(1.0))
                .product()
        };
        let sun_cloud_t = if sky.sun_dir.z <= 0.0 {
            0.0
        } else if layers.is_empty() {
            1.0
        } else {
            let s = sky.sun_dir;
            let right = s.cross(Vec3::Z).normalize_or(Vec3::X);
            let up = right.cross(s);
            let n = 12;
            let mut acc = 0.0f32;
            for k in 0..n {
                let a = 2.0 * PI * k as f32 / n as f32;
                let r = 15.0f32.to_radians() * if k % 2 == 0 { 1.0 } else { 0.5 };
                acc += cloud_t((s + (right * a.cos() + up * a.sin()) * r.tan()).normalize());
            }
            acc / n as f32
        };
        // Disk visibility: the cloud layers, then the height fog along the sun ray.
        let fog_tau = self.fog_density * self.fog_height_m / sky.sun_dir.z.max(0.05);
        let sun_vis = if sky.sun_dir.z > -0.02 { cloud_t(sky.sun_dir) * (-fog_tau).exp() } else { 0.0 };
        self.sun_visibility = sun_vis;
        let e_sun = sky.sun_transmittance_view * sky.sun_dir.z.max(0.0) * sun_cloud_t;
        let e_g = luminance(e_sky + e_sun).max(1e-6);
        self.exposure = EXPOSURE_KEY
            / (EXPOSURE_REF_ILLUMINANCE.powf(1.0 - EXPOSURE_ADAPTATION) * e_g.powf(EXPOSURE_ADAPTATION));

        let ring = |elev_deg: f32| -> Vec3 {
            let el = elev_deg.to_radians();
            let mut acc = Vec3::ZERO;
            for b in 0..8 {
                let az = 2.0 * PI * (b as f32 + 0.5) / 8.0;
                acc += self.sky_radiance_with(&sky, Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin()), false);
            }
            acc / 8.0
        };
        // `sky_horizon_rgb` is the mean distance-fog colour. Fog is light scattered by the air,
        // not by clouds, so take the near-air colour and dim it by how much the deck cuts the
        // light reaching the air (clouded vs clear illuminance).
        let zenith = ring(70.0);
        let clear_horizon = {
            let mut acc = Vec3::ZERO;
            for b in 0..8 {
                let az = 2.0 * PI * (b as f32 + 0.5) / 8.0;
                acc += sky.fog_radiance(Vec3::new(az.cos(), az.sin(), 0.0));
            }
            acc / 8.0
        };
        let e_clear = luminance(sky.sky_irradiance_view + sky.sun_transmittance_view * sky.sun_dir.z.max(0.0)).max(1e-6);
        self.fog_light = (e_g / e_clear).clamp(0.05, 1.0);
        self.ambient_rgb = encode_display(e_sky * (AMBIENT_GAIN * self.exposure / PI));
        self.sky_zenith_rgb = encode_display(zenith * self.exposure);
        self.sky_horizon_rgb = encode_display(clear_horizon * (self.fog_light * self.exposure));
        let sun = encode_display(sky.sun_transmittance_view * (self.exposure / PI));
        self.sun_rgb = [sun[0].min(1.3), sun[1].min(1.3), sun[2].min(1.3)];
    }

    /// Precompute per-frame parameters for physical LUT aerial perspective and volumetric light
    /// shafts traced through [`SurfaceLighting::cloud_shadow`].
    #[must_use]
    pub fn aerial_perspective(&self, sky: &SkyState, lighting: &SurfaceLighting) -> AerialPerspective {
        let p = &sky.luts.params;
        let sun = sky.sun_dir;
        let inv_sz = 1.0 / sun.z.max(0.15);
        AerialPerspective {
            scat_r0: p.rayleigh_scattering,
            scat_m0: p.mie_scattering,
            ext_m0: p.mie_scattering + p.mie_absorption,
            inv_h_r_km: 1.0 / p.rayleigh_scale_height_km.max(0.1),
            inv_h_m_km: 1.0 / p.mie_scale_height_km.max(0.1),
            mie_g: p.mie_g,
            sun_dir: sun,
            sun_slope_x: sun.x * inv_sz,
            sun_slope_y: sun.y * inv_sz,
            t_sun_exposed: sky.sun_transmittance_view * self.exposure,
            ms_exposed: sky.ms_view * (self.fog_light * self.exposure),
            extra_fog_per_km: (self.fog_density - CLEAR_FOG_BASELINE).max(0.0) * 1000.0,
            inv_fog_h_m: 1.0 / self.fog_height_m.max(20.0),
            dust_per_km: 0.0,
            dust_tint: Vec3::ZERO,
            fog_light: self.fog_light,
            exposure: self.exposure,
            mean_cloud_t: lighting.mean_cloud_transmittance,
            has_cloud_shadows: lighting.shadow_res > 0 && sun.z > 0.0,
        }
    }

    /// Compute exponential aerial perspective & height-fog blend factor `[0..1]` at distance `dist_m`.
    #[inline]
    pub fn aerial_fog_factor(&self, dist_m: f32, height_above_ground_m: f32) -> f32 {
        let h_atten = (-height_above_ground_m.max(0.0) / self.fog_height_m.max(20.0)).exp();
        let optical_depth = self.fog_density * dist_m.max(0.0) * (0.45 + 0.55 * h_atten);
        (1.0 - (-optical_depth).exp()).clamp(0.0, 0.995)
    }

    /// Wind-coupled water surface capillary roughness (`0.04` calm glass → `0.28` choppy storm).
    #[inline]
    pub fn water_roughness(&self) -> f32 {
        (0.03 + (self.wind_mps / 22.0).clamp(0.0, 1.0) * 0.24).clamp(0.03, 0.30)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weather_presets_exhibit_physical_fog_and_wind_monotonicity() {
        let fair = WorldWeather::from_preset(WeatherPreset::Fair, 42);
        let cloudy = WorldWeather::from_preset(WeatherPreset::Cloudy, 42);
        let fog = WorldWeather::from_preset(WeatherPreset::FogWhiteout, 42);
        let storm = WorldWeather::from_preset(WeatherPreset::RainStorm, 42);

        assert!(fair.aerial_fog_factor(300.0, 5.0) < cloudy.aerial_fog_factor(300.0, 5.0));
        assert!(cloudy.aerial_fog_factor(300.0, 5.0) < fog.aerial_fog_factor(300.0, 5.0));
        assert!(fog.aerial_fog_factor(300.0, 5.0) > 0.92);
        assert!(storm.water_roughness() > fair.water_roughness());

        let mut clear = fair.clone();
        clear.cloud_cover = 0.0;
        clear.mid_cloud_cover = 0.0;
        clear.high_cloud_cover = 0.0;
        let sky_fair = clear.evaluate_sky_rgb(Vec3::new(0.4, 0.6, 0.5));
        assert!(sky_fair[2] > sky_fair[0], "fair clear sky must be blue");
    }

    const ALL: [WeatherPreset; 6] = [
        WeatherPreset::Fair,
        WeatherPreset::Cloudy,
        WeatherPreset::Overcast,
        WeatherPreset::FogWhiteout,
        WeatherPreset::RainStorm,
        WeatherPreset::WinterSnow,
    ];

    fn dirs() -> Vec<Vec3> {
        let mut v = Vec::new();
        for a in 0..6 {
            let el = (2.0 + a as f32 * 16.0).to_radians();
            for b in 0..8 {
                let az = (b as f32 * 45.0 + 7.0).to_radians();
                v.push(Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin()));
            }
        }
        v
    }

    #[test]
    fn sky_output_is_finite_bounded_and_deterministic_for_all_presets_and_sun_heights() {
        for p in ALL {
            for elev in [-6.0f32, -1.0, 3.0, 30.0, 70.0] {
                let mut w = WorldWeather::from_preset(p, 7);
                w.sun_elev_deg = elev;
                w.refresh_physical_sky();
                assert!(w.exposure.is_finite() && w.exposure > 0.0);
                for d in dirs() {
                    let a = w.evaluate_sky_rgb(d);
                    let b = w.evaluate_sky_rgb(d);
                    assert_eq!(a, b, "{p:?} {elev}° not deterministic");
                    assert!(a.iter().all(|c| c.is_finite() && (0.0..=1.45).contains(c)), "{p:?} {elev}°: {a:?}");
                }
            }
        }
    }

    #[test]
    fn twilight_meters_brighter_kills_direct_sun_and_warms_the_sun_side() {
        let day = WorldWeather::from_preset(WeatherPreset::Fair, 42);
        let mut dusk = day.clone();
        dusk.sun_elev_deg = -2.0;
        dusk.refresh_physical_sky();
        assert!(dusk.exposure > day.exposure * 5.0, "camera must open up at dusk");
        assert_eq!(dusk.sun_rgb, [0.0, 0.0, 0.0]);
        let az = dusk.sun_az_deg.to_radians();
        let toward = dusk.evaluate_sky_radiance(Vec3::new(az.cos(), az.sin(), 0.02).normalize());
        let away = dusk.evaluate_sky_radiance(Vec3::new(-az.cos(), -az.sin(), 0.02).normalize());
        assert!(toward.x / toward.z.max(1e-6) > away.x / away.z.max(1e-6), "sun-side horizon must be warmer");
        // A low (5°) sun is visibly warmer than a high one in the derived palette.
        let mut low = day.clone();
        low.sun_elev_deg = 5.0;
        low.refresh_physical_sky();
        assert!(low.sun_rgb[2] / low.sun_rgb[0] < day.sun_rgb[2] / day.sun_rgb[0]);
    }

    #[test]
    fn cloud_cover_orders_presets_and_thick_decks_block_the_sun() {
        let covered = |p: WeatherPreset| -> f32 {
            let w = WorldWeather::from_preset(p, 42);
            let sky = w.sky();
            let layer = w.cloud_layer().unwrap();
            let ds = dirs();
            let n = ds
                .iter()
                .filter(|d| w.march_clouds(&sky, &layer, **d, 0.5).map(|h| h.transmittance < 0.5).unwrap_or(false))
                .count();
            n as f32 / ds.len() as f32
        };
        let (fair, cloudy, overcast) = (
            covered(WeatherPreset::Fair),
            covered(WeatherPreset::Cloudy),
            covered(WeatherPreset::Overcast),
        );
        assert!(fair < cloudy && cloudy <= overcast, "cover {fair} {cloudy} {overcast}");
        assert!(overcast > 0.8, "overcast must cover the sky: {overcast}");

        let storm = WorldWeather::from_preset(WeatherPreset::RainStorm, 42);
        let sky = storm.sky();
        let hit = storm.march_clouds(&sky, &storm.cloud_layer().unwrap(), Vec3::Z, 0.5).unwrap();
        assert!(hit.transmittance < 0.01);
    }

    #[test]
    fn thin_cloud_edges_glow_brighter_backlit_than_frontlit() {
        // Silver lining: the forward Henyey–Greenstein lobe makes thin, backlit cloud brighter
        // than the same cloud lit from behind the viewer (same sun height, so same sun colour).
        let mut w = WorldWeather::from_preset(WeatherPreset::Fair, 42);
        let layer = w.cloud_layer().unwrap();
        w.sun_elev_deg = 35.0;
        w.sun_az_deg = 0.0;
        let back = w.sky();
        w.sun_az_deg = 180.0;
        let front = w.sky();
        let (mut thin, mut brighter) = (0usize, 0usize);
        for i in 0..40 {
            for j in 0..12 {
                let az = (-30.0 + i as f32 * 1.5).to_radians();
                let el = (12.0 + j as f32 * 1.5).to_radians();
                let d = Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
                let (Some(hb), Some(hf)) = (w.march_clouds(&back, &layer, d, 0.5), w.march_clouds(&front, &layer, d, 0.5)) else {
                    continue;
                };
                if hb.transmittance > 0.3 && hb.transmittance < 0.95 {
                    thin += 1;
                    if hb.scattered.y > hf.scattered.y {
                        brighter += 1;
                    }
                }
            }
        }
        assert!(thin >= 5, "too few thin cloud edges sampled: {thin}");
        assert!(brighter * 10 >= thin * 7, "only {brighter}/{thin} thin edges brighter when backlit");
    }

    #[test]
    fn twilight_zenith_is_blue() {
        // Ozone absorption in the red primary keeps the twilight zenith blue, not magenta.
        for elev in [-1.0f32, -3.0] {
            let mut w = WorldWeather::from_preset(WeatherPreset::Fair, 7);
            w.cloud_cover = 0.0;
            w.mid_cloud_cover = 0.0;
            w.high_cloud_cover = 0.0;
            w.sun_elev_deg = elev;
            let z = w.evaluate_sky_radiance(Vec3::Z);
            assert!(z.z > z.y && z.y > z.x, "zenith at {elev}° not blue: {z:?}");
        }
    }

    #[test]
    fn upper_layers_track_cover_and_cirrus_stays_thin() {
        let mut w = WorldWeather::from_preset(WeatherPreset::Fair, 11);
        w.cloud_cover = 0.0;
        w.sun_elev_deg = 40.0;
        let sky = w.sky();
        // Fraction of sky directions 25–70° up that a layer covers, and its thickest point.
        let covered = |w: &WorldWeather, kind: CloudKind| -> (f32, f32) {
            let layers = w.cloud_layers();
            let Some(layer) = layers.iter().find(|l| l.kind == kind) else {
                return (0.0, 1.0);
            };
            let (mut hit, mut n, mut min_t) = (0usize, 0usize, 1.0f32);
            for i in 0..36 {
                for j in 0..10 {
                    let az = (i as f32 * 10.0).to_radians();
                    let el = (25.0 + j as f32 * 5.0).to_radians();
                    let d = Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
                    n += 1;
                    if let Some(h) = w.march_clouds(&sky, layer, d, 0.5) {
                        if h.transmittance < 0.97 {
                            hit += 1;
                        }
                        min_t = min_t.min(h.transmittance);
                    }
                }
            }
            (hit as f32 / n as f32, min_t)
        };
        w.high_cloud_cover = 0.0;
        w.mid_cloud_cover = 0.2;
        let (lo, _) = covered(&w, CloudKind::Altocumulus);
        w.mid_cloud_cover = 0.7;
        let (hi, _) = covered(&w, CloudKind::Altocumulus);
        assert!(hi > lo + 0.05, "altocumulus cover 0.2 -> {lo}, 0.7 -> {hi}");
        w.mid_cloud_cover = 0.0;
        w.high_cloud_cover = 0.8;
        let (ci, ci_min_t) = covered(&w, CloudKind::Cirrus);
        assert!(ci > 0.05, "cirrus at cover 0.8 covers only {ci}");
        assert!(ci_min_t > 0.3, "cirrus too opaque: min transmittance {ci_min_t}");
    }

    #[test]
    fn sun_glare_falls_off_and_hides_behind_cloud() {
        let mut w = WorldWeather::from_preset(WeatherPreset::Fair, 3);
        w.cloud_cover = 0.0;
        w.mid_cloud_cover = 0.0;
        w.high_cloud_cover = 0.0;
        w.sun_elev_deg = 30.0;
        w.refresh_physical_sky();
        let sky = w.sky();
        let at = |deg: f32| {
            let s = sky.sun_dir;
            let right = s.cross(Vec3::Z).normalize();
            luminance(w.sun_glare(&sky, (s + right * deg.to_radians().tan()).normalize()))
        };
        // Clear sky: only the thin fair-weather height fog dims the disk.
        assert!(w.sun_visibility > 0.8 && w.sun_visibility < 1.0, "{}", w.sun_visibility);
        assert!(at(1.0) > at(5.0) && at(5.0) > at(20.0) && at(20.0) > 0.0);
        w.sun_visibility = 0.0;
        assert_eq!(luminance(w.sun_glare(&sky, sky.sun_dir)), 0.0);
    }

    #[test]
    fn surface_lighting_matches_the_sky_it_comes_from() {
        let mut w = WorldWeather::from_preset(WeatherPreset::Fair, 5);
        w.cloud_cover = 0.0;
        w.mid_cloud_cover = 0.0;
        w.high_cloud_cover = 0.0;
        w.sun_elev_deg = 35.0;
        w.refresh_physical_sky();
        let sky = w.sky();
        let lt = w.surface_lighting();
        // Clear sky: no cloud shadow anywhere; the sun is the transmitted sun, exposed.
        assert_eq!(lt.mean_cloud_transmittance, 1.0);
        assert_eq!(lt.cloud_shadow(1234.0, -987.0), 1.0);
        assert!((lt.sun_irradiance - sky.sun_transmittance_view * w.exposure).abs().max_element() < 1e-4);
        // SH sky irradiance on a horizontal plane agrees with the LUT's irradiance.
        let sh = luminance(lt.sky_irradiance(Vec3::Z));
        let lut = luminance(sky.sky_irradiance_view * w.exposure);
        assert!((sh / lut - 1.0).abs() < 0.2, "SH {sh} vs LUT {lut}");
        // Facing down sees only the ground; facing the sun's side of the sky beats the far side.
        let down = lt.irradiance_over(-Vec3::Z, Vec3::splat(0.5));
        assert!((luminance(down) / luminance(lt.ground_irradiance * 0.5) - 1.0).abs() < 0.15, "{down:?}");
        let s = Vec3::new(lt.sun_dir.x, lt.sun_dir.y, 0.0).normalize();
        assert!(luminance(lt.sky_irradiance(s)) > luminance(lt.sky_irradiance(-s)));
    }

    #[test]
    fn cloud_shadows_follow_cover() {
        let mean_t = |preset: WeatherPreset| {
            let mut w = WorldWeather::from_preset(preset, 9);
            w.sun_elev_deg = 40.0;
            w.refresh_physical_sky();
            w.surface_lighting().mean_cloud_transmittance
        };
        let (fair, overcast) = (mean_t(WeatherPreset::Fair), mean_t(WeatherPreset::Overcast));
        assert!(fair < 1.0 && fair > 0.3, "fair cloud transmittance {fair}");
        assert!(overcast < fair * 0.5, "overcast {overcast} vs fair {fair}");
    }

    #[test]
    fn below_horizon_shows_hazy_ground() {
        let mut w = WorldWeather::from_preset(WeatherPreset::Fair, 2);
        w.sun_elev_deg = 30.0;
        w.refresh_physical_sky();
        let sky = w.sky();
        let horizon = luminance(w.sky_radiance_at(&sky, Vec3::new(1.0, 0.0, 0.01), false));
        let just_below = luminance(w.below_horizon_radiance(&sky, Vec3::new(1.0, 0.0, -0.01).normalize()));
        let down = luminance(w.below_horizon_radiance(&sky, -Vec3::Z));
        // Distant ground fades into the horizon haze ...
        assert!(just_below > 0.3 * horizon && just_below < 1.5 * horizon, "{just_below} vs {horizon}");
        // ... while straight down is the Lambertian ground through 200 m of air.
        let e = sky.sky_irradiance_view + sky.sun_transmittance_view * sky.sun_dir.z;
        let ground = luminance(e) * sky.luts.params.ground_albedo / PI * w.fog_light;
        assert!((down / ground - 1.0).abs() < 0.15, "{down} vs Lambert ground {ground}");
    }

    #[test]
    fn clouds_drift_with_their_layer_wind() {
        let mut w = WorldWeather::from_preset(WeatherPreset::Fair, 21);
        w.high_cloud_cover = 0.8;
        let layers = w.cloud_layers();
        let ci = layers.iter().find(|l| l.kind == CloudKind::Cirrus).unwrap();
        let (s, c) = w.wind_az_deg.to_radians().sin_cos();
        let wind = Vec3::new(c, s, 0.0);
        let t = 300.0;
        let drift_km = w.cloud_wind_mps(CloudKind::Cirrus) * t * 1e-3;
        // Cirrus is carried unchanged: the field at time t equals the field at 0, moved downwind.
        let mut hits = 0;
        for i in 0..200 {
            let p = Vec3::new(i as f32 * 0.37 - 30.0, (i % 17) as f32 * 0.9, EARTH_RADIUS_KM + 8.8);
            w.time_s = 0.0;
            let d0 = w.cloud_density(ci, p, true);
            w.time_s = t;
            // Same altitude downwind (a flat offset would drop with Earth's curvature).
            let q = (p + wind * drift_km).normalize() * p.length();
            let dt = w.cloud_density(ci, q, true);
            assert!((d0 - dt).abs() < 1e-2, "cirrus not advected at {p:?}: {d0} vs {dt}");
            hits += (d0 > 0.05) as usize;
        }
        assert!(hits > 5, "too few cirrus samples: {hits}");
        // Low clouds move and evolve, but continuously: a second changes almost nothing.
        let low = w.cloud_layer().unwrap();
        let (mut tiny, mut big) = (0.0f32, 0.0f32);
        for i in 0..200 {
            let p = Vec3::new(i as f32 * 0.23 - 20.0, (i % 13) as f32 * 0.7, EARTH_RADIUS_KM + low.base_km + 0.4);
            w.time_s = 0.0;
            let d0 = w.cloud_density(&low, p, true);
            w.time_s = 1.0;
            tiny += (w.cloud_density(&low, p, true) - d0).abs();
            w.time_s = 600.0;
            big += (w.cloud_density(&low, p, true) - d0).abs();
        }
        assert!(big > 10.0 * tiny && big > 1.0, "low layer: 1 s change {tiny}, 10 min change {big}");
        assert!(w.cloud_wind_mps(CloudKind::Low) < w.cloud_wind_mps(CloudKind::Altocumulus));
        assert!(w.cloud_wind_mps(CloudKind::Altocumulus) < w.cloud_wind_mps(CloudKind::Cirrus));
    }

    /// Fraction of ground columns under at least optical depth 1 of the low layer.
    fn low_area_fraction(w: &WorldWeather) -> f32 {
        let layer = w.cloud_layer().unwrap();
        let (mut hit, mut n) = (0usize, 0usize);
        for j in 0..48 {
            for i in 0..48 {
                let (x, y) = (i as f32 * 0.83 - 20.0, j as f32 * 0.79 - 19.0);
                let mut tau = 0.0;
                for k in 0..16 {
                    let z = layer.base_km + (k as f32 + 0.5) / 16.0 * layer.thick_km;
                    let p = Vec3::new(x, y, EARTH_RADIUS_KM + z);
                    tau += w.cloud_density(&layer, p, false) * layer.sigma_t * layer.thick_km / 16.0;
                }
                hit += (tau > 1.0) as usize;
                n += 1;
            }
        }
        hit as f32 / n as f32
    }

    #[test]
    fn cumulus_cover_is_an_area_fraction() {
        // Below 0.6 the requested cover is the fraction of sky the cumulus hide; above, the
        // field saturates (beyond that a sky turns into stratocumulus).
        let mut prev = 0.0;
        for cover in [0.1f32, 0.2, 0.3, 0.5, 0.7] {
            let mut area = 0.0;
            for seed in [1u64, 2, 3] {
                let mut w = WorldWeather::from_preset(WeatherPreset::Fair, seed);
                w.cloud_cover = cover;
                area += low_area_fraction(&w) / 3.0;
            }
            assert!(area > prev, "area not increasing at cover {cover}: {area}");
            if cover <= 0.5 {
                assert!((area - cover).abs() < 0.06, "cover {cover} gives area {area}");
            }
            prev = area;
        }
    }

    #[test]
    fn cumulus_bases_are_grey_under_bright_sunlit_faces() {
        // Thick cumulus diffuse sunlight: their flat bases pass on a few tenths of what the
        // sunlit faces reflect (plus ground and sky light), not the same brightness.
        let mut w = WorldWeather::from_preset(WeatherPreset::Fair, 4);
        w.cloud_cover = 0.5;
        w.sun_elev_deg = 45.0;
        let layer = w.cloud_layer().unwrap();
        let sky = w.sky();
        let ro = SkyState::view_origin();
        let (mut n, mut lb) = (0, 0.0f32);
        for j in 0..80 {
            for i in 0..80 {
                let (x, y) = (i as f32 * 0.05 - 2.0, j as f32 * 0.05 - 2.0);
                let p = Vec3::new(x, y, ro.z + layer.base_km + 0.1);
                let mut c = 0.0;
                for k in 0..40 {
                    let q = Vec3::new(x, y, ro.z + layer.base_km + (k as f32 + 0.5) / 40.0 * layer.thick_km);
                    c += w.cloud_density(&layer, q, false) * layer.sigma_t * layer.thick_km / 40.0;
                }
                if c < 25.0 { continue; }
                let d = (p - ro).normalize();
                if let Some(h) = w.march_clouds(&sky, &layer, d, 0.5) {
                    if h.transmittance < 0.05 { lb += luminance(h.scattered); n += 1; }
                }
            }
        }
        let sun = sky.sun_dir;
        // A sunlit face seen with the sun behind the viewer, low in the sky.
        let (mut m, mut ls) = (0, 0.0f32);
        for i in 0..2000 {
            let u = (i as f32 * 0.618_034).fract();
            let v = (i as f32 * 0.754_878).fract();
            let az = sun.y.atan2(sun.x) + PI + (u - 0.5) * 1.2;
            let el = (4.0 + v * 20.0f32).to_radians();
            let d = Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
            if let Some(h) = w.march_clouds(&sky, &layer, d, 0.5) {
                if h.transmittance < 0.05 { ls += luminance(h.scattered); m += 1; }
            }
        }
        assert!(n > 200 && m > 200, "too few samples: {n} bases, {m} faces");
        let ratio = (lb / n as f32) / (ls / m as f32);
        assert!((0.25..0.6).contains(&ratio), "base / sunlit face = {ratio}");
    }

    #[test]
    fn sky_edges_pick_both_sides_of_a_step_and_only_sky() {
        // A 6×3 image, dark left half and bright right half; the bottom row is not sky.
        let (w, h) = (6, 3);
        let value: Vec<f32> = (0..w * h).map(|i| if i % w < 3 { 0.2 } else { 0.8 }).collect();
        let is_sky: Vec<bool> = (0..w * h).map(|i| i / w < 2).collect();
        assert_eq!(sky_edge_pixels(w, h, &value, &is_sky, 0.1), vec![2, 3, 8, 9]);
        assert!(sky_edge_pixels(w, h, &value, &is_sky, 0.7).is_empty());
    }

    #[test]
    fn reflection_sky_matches_full_sky_mean_and_colour() {
        for preset in [WeatherPreset::Fair, WeatherPreset::Cloudy, WeatherPreset::Overcast] {
            let w = WorldWeather::from_preset(preset, 42);
            let sky = w.sky();
            let refl = w.reflection_sky();
            let mut full_sum = Vec3::ZERO;
            let mut refl_sum = Vec3::ZERO;
            let n_el = 8usize;
            let n_az = 16usize;
            for a in 0..n_el {
                let el = (3.0 + 75.0 * (a as f32 + 0.5) / n_el as f32).to_radians();
                for b in 0..n_az {
                    let az = 2.0 * PI * (b as f32 + 0.5) / n_az as f32;
                    let d = Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
                    let f = w.sky_radiance_at(&sky, d, false);
                    let r = refl.sample(d);
                    assert!(r.is_finite() && r.min_element() >= 0.0, "invalid reflection radiance: {r:?}");
                    full_sum += f;
                    refl_sum += r;
                }
            }
            for c in 0..3 {
                let rel = (refl_sum[c] - full_sum[c]).abs() / full_sum[c].max(1e-4);
                assert!(
                    rel < 0.15,
                    "{preset:?} channel {c} drift too high: refl={} full={} (rel={rel:.3})",
                    refl_sum[c],
                    full_sum[c]
                );
            }
        }
    }

    #[test]
    fn reflection_sky_evolves_smoothly_over_time() {
        let mut frames = Vec::new();
        for step in 0..5 {
            let mut w = WorldWeather::from_preset(WeatherPreset::Fair, 42);
            w.time_s = step as f32 * 15.0;
            w.refresh_physical_sky();
            frames.push(w.reflection_sky());
        }
        let mut diffs = Vec::new();
        for pair in frames.windows(2) {
            let mut acc = 0.0f32;
            let mut n = 0usize;
            for a in 0..12 {
                let el = (4.0 + 45.0 * (a as f32 + 0.5) / 12.0).to_radians();
                for b in 0..24 {
                    let az = 2.0 * PI * (b as f32 + 0.5) / 24.0;
                    let d = Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
                    acc += (pair[1].sample(d) - pair[0].sample(d)).abs().element_sum() / 3.0;
                    n += 1;
                }
            }
            diffs.push(acc / n as f32);
        }
        diffs.sort_by(|a, b| a.total_cmp(b));
        let median = diffs[diffs.len() / 2];
        let max = *diffs.last().expect("non-empty diffs");
        assert!(median > 0.0, "clouds should move over 15 s steps");
        assert!(
            max <= median * 2.0,
            "reflection timelapse popped: diffs={diffs:?} (median={median:.5}, max={max:.5})"
        );
    }

    #[test]
    fn aerial_perspective_shifts_distant_surfaces_blue_and_matches_lut() {
        let mut w = WorldWeather::from_preset(WeatherPreset::Fair, 42);
        w.cloud_cover = 0.0;
        w.mid_cloud_cover = 0.0;
        w.high_cloud_cover = 0.0;
        w.haze = 1.0;
        w.refresh_physical_sky();
        let sky = w.sky();
        let lt = w.surface_lighting();
        let ap = w.aerial_perspective(&sky, &lt);

        // Looking perpendicular to the sun at 2 km: Rayleigh scatters blue more than red.
        let away = Vec3::new(-sky.sun_dir.y, sky.sun_dir.x, 0.02).normalize();
        let (l_near, t_near) = ap.eval(Vec3::new(0.0, 0.0, 20.0), away, 500.0, 0.0, &sky, &lt);
        let (l_far, t_far) = ap.eval(Vec3::new(0.0, 0.0, 20.0), away, 3000.0, 0.0, &sky, &lt);
        assert!(t_far.z < t_far.y && t_far.y < t_far.x, "blue must attenuate faster: {t_far:?}");
        assert!(t_far.z < t_near.z && l_far.z > l_near.z, "haze must grow with distance");
        assert!(l_far.z > l_far.x, "away-from-sun inscatter should be blue-tinted: {l_far:?}");

        // Clear sky inscatter and transmittance at 3 km should match SkyState::aerial_perspective.
        let (lut_l, lut_t) = sky.aerial_perspective(away, 3.0);
        let lut_l_exp = lut_l * (w.fog_light * w.exposure);
        for c in 0..3 {
            assert!(
                (t_far[c] - lut_t[c]).abs() < 0.02,
                "transmittance mismatch ch {c}: ap={} lut={}",
                t_far[c],
                lut_t[c]
            );
            let rel = (l_far[c] - lut_l_exp[c]).abs() / lut_l_exp[c].max(1e-4);
            assert!(
                rel < 0.15,
                "inscatter mismatch ch {c}: ap={} lut={}",
                l_far[c],
                lut_l_exp[c]
            );
        }
    }

    #[test]
    fn aerial_perspective_light_shafts_brighten_sunlit_gaps_over_cloud_shadows() {
        let mut w = WorldWeather::from_preset(WeatherPreset::Fair, 42);
        w.haze = 1.5;
        w.cloud_cover = 0.0;
        w.mid_cloud_cover = 0.0;
        w.high_cloud_cover = 0.0;
        w.refresh_physical_sky();
        let sky = w.sky();
        let base_lt = w.surface_lighting();

        // Build two synthetic shadow grids: one fully sunlit, one fully shadowed.
        let mut sunlit = (*base_lt).clone();
        sunlit.shadow_res = 9;
        sunlit.shadow = vec![1.0; 81];
        let mut shadowed = (*base_lt).clone();
        shadowed.shadow_res = 9;
        shadowed.shadow = vec![0.05; 81];

        let toward = Vec3::new(sky.sun_dir.x, sky.sun_dir.y, 0.15).normalize();
        let ap_lit = w.aerial_perspective(&sky, &sunlit);
        let ap_sh = w.aerial_perspective(&sky, &shadowed);
        let (l_lit, _) = ap_lit.eval(Vec3::new(0.0, 0.0, 20.0), toward, 2000.0, 0.0, &sky, &sunlit);
        let (l_sh, _) = ap_sh.eval(Vec3::new(0.0, 0.0, 20.0), toward, 2000.0, 0.0, &sky, &shadowed);
        assert!(
            luminance(l_lit) > luminance(l_sh) * 1.4,
            "sunlit shaft must glow brighter than shadowed air: lit={l_lit:?}, sh={l_sh:?}"
        );
    }

    #[test]
    fn aerial_perspective_preserves_fog_whiteout_and_twilight() {
        let fog = WorldWeather::from_preset(WeatherPreset::FogWhiteout, 42);
        let sky = fog.sky();
        let lt = fog.surface_lighting();
        let ap = fog.aerial_perspective(&sky, &lt);
        let (l, t) = ap.eval(Vec3::new(0.0, 0.0, 16.0), Vec3::X, 400.0, 0.0, &sky, &lt);
        assert!(t.max_element() < 0.08, "FogWhiteout at 400 m should strongly attenuate: {t:?}");
        assert!(l.min_element() > 0.01 && l.is_finite(), "FogWhiteout mist should be luminous: {l:?}");

        let mut dusk = WorldWeather::from_preset(WeatherPreset::Fair, 42);
        dusk.sun_elev_deg = -2.5;
        dusk.refresh_physical_sky();
        let dsky = dusk.sky();
        let dlt = dusk.surface_lighting();
        let dap = dusk.aerial_perspective(&dsky, &dlt);
        let (dl, dt) = dap.eval(Vec3::new(0.0, 0.0, 20.0), Vec3::X, 2000.0, 0.0, &dsky, &dlt);
        assert!(dl.is_finite() && dl.min_element() >= 0.0 && dt.min_element() > 0.8);
    }

    #[test]
    fn dusk_altocumulus_is_muted_pink_not_oversaturated_red() {
        let mut w = WorldWeather::from_preset(WeatherPreset::Fair, 42);
        w.sun_elev_deg = -2.3;
        w.sun_az_deg = 200.0;
        w.cloud_cover = 0.0;
        w.mid_cloud_cover = 0.5;
        w.high_cloud_cover = 0.0;
        w.haze = 0.6;
        w.refresh_physical_sky();
        let sky = w.sky();
        let alto = w.cloud_layers().into_iter().find(|l| l.kind == CloudKind::Altocumulus).expect("alto layer");
        let mut r_sum = 0.0f32;
        let mut g_sum = 0.0f32;
        let mut b_sum = 0.0f32;
        let mut count = 0usize;
        // Sample lit altocumulus toward the sunset azimuth at moderate elevations.
        for a in 0..16 {
            let el = (4.0 + a as f32 * 1.2).to_radians();
            for b in 0..24 {
                let az = (w.sun_az_deg - 40.0 + b as f32 * 3.5).to_radians();
                let d = Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
                if let Some(hit) = w.march_clouds(&sky, &alto, d, 0.5) {
                    if hit.transmittance < 0.7 {
                        let exp_lin = hit.scattered * (w.exposure * 2f32.powf(0.5));
                        let t = aces_filmic(exp_lin.to_array());
                        let srgb = [
                            t[0].max(0.0).powf(1.0 / 2.2),
                            t[1].max(0.0).powf(1.0 / 2.2),
                            t[2].max(0.0).powf(1.0 / 2.2),
                        ];
                        if srgb[0] > 0.35 {
                            r_sum += srgb[0];
                            g_sum += srgb[1];
                            b_sum += srgb[2];
                            count += 1;
                        }
                    }
                }
            }
        }
        assert!(count > 10, "expected lit dusk altocumulus samples, got {count}");
        let (r, g, b) = (r_sum / count as f32, g_sum / count as f32, b_sum / count as f32);
        let sat = (r.max(g).max(b) - r.min(g).min(b)) / r.max(g).max(b).max(1e-4);
        assert!(r > g, "dusk altocumulus should still read warm/pink: ({r:.3}, {g:.3}, {b:.3})");
        assert!(
            sat < 0.45,
            "dusk altocumulus too saturated (expected muted pink < 0.45): sat={sat:.3}, rgb=({r:.3}, {g:.3}, {b:.3})"
        );
    }

    #[test]
    fn grazing_cumulus_march_is_finite_and_continuous_near_horizon() {
        let w = WorldWeather::from_preset(WeatherPreset::Fair, 42);
        let sky = w.sky();
        let low = w.cloud_layer().expect("low cumulus layer");
        let az = 180.0f32.to_radians();
        let mut hits = 0usize;
        for k in 0..40 {
            let el = (0.5 + k as f32 * 0.1).to_radians();
            let d = Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
            if let Some(h) = w.march_clouds(&sky, &low, d, 0.5) {
                assert!(h.scattered.is_finite() && h.transmittance.is_finite());
                assert!((0.0..=1.0).contains(&h.transmittance));
                hits += 1;
            }
        }
        assert!(hits > 10, "expected horizon cumulus hits, got {hits}");
    }
}
