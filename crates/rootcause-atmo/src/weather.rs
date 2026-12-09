//! Coupled Global Weather, Sun Ephemeris, Cloud Deck, Height Fog & Water-Ripple Parameters.
//!
//! Drives sky Rayleigh/Mie scattering, cumulus vs. stratocumulus cloud decks, exponential
//! aerial perspective haze, fog whiteout extinction, wind-driven water capillary roughness,
//! ground wetness, and conifer canopy snow load from a single deterministic `WorldWeather` state.

use crate::atmosphere::{henyey_greenstein, ray_sphere, sky_state, SkyState, EARTH_RADIUS_KM};
use glam::Vec3;
use rootcause_core::fbm3;
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;
use std::sync::Arc;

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
    pub seed: u64,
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
const EXPOSURE_ADAPTATION: f32 = 0.6;

/// Scales irradiance-derived ambient so a clear noon matches the renderer's tuned sky fill.
const AMBIENT_GAIN: f32 = 1.0;

const CLOUD_G_FORWARD: f32 = 0.8;
const CLOUD_G_BACK: f32 = -0.3;
const CLOUD_LOBE_BLEND: f32 = 0.7;
const CLOUD_OCTAVES: usize = 4;
const CLOUD_MS_EXTINCTION: f32 = 0.4;
const CLOUD_MS_SCATTERING: f32 = 0.7;
const CLOUD_MS_PHASE: f32 = 0.5;
const CLOUD_SHADOW_TAPS: [f32; 5] = [0.06, 0.16, 0.32, 0.56, 0.95];

struct CloudLayer {
    base_km: f32,
    thick_km: f32,
    /// Extinction at density 1, per km.
    sigma_t: f32,
    cumulus: bool,
    threshold: f32,
    scale: f32,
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

/// Diffuse transmission through a scattering slab of optical depth `tau` (asymmetry `g = 0.85`).
#[inline]
fn diffuse_transmission(tau: f32) -> f32 {
    1.0 / (1.0 + 0.75 * (1.0 - 0.85) * tau.max(0.0))
}

#[inline]
fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// Encode linear radiance for the display-referred renderer, whose resolve applies
/// `v^2.2 × 1.18` before ACES; values round-trip exactly up to the `1.45` storage clamp.
#[inline]
pub fn encode_display(lin: Vec3) -> [f32; 3] {
    let f = |x: f32| (x.max(0.0) / 1.18).powf(1.0 / 2.2).min(1.45);
    [f(lin.x), f(lin.y), f(lin.z)]
}

/// Fast 3D inverted cellular Worley noise (`0.0` sharp billow crease .. `1.0` rounded cumulus dome).
#[inline]
fn worley3_billow(p: Vec3, seed: u64) -> f32 {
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
                cloud_cover: 0.50,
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
            base_km: 0.6 + self.cloud_ceiling.clamp(0.0, 1.0) * 3.0,
            thick_km,
            sigma_t,
            cumulus,
            threshold,
            scale,
        })
    }

    /// Cloud density in `[0, 1]` at planet-space position `p` (km). `detail` adds the
    /// high-frequency erosion; shadow rays skip it.
    fn cloud_density(&self, layer: &CloudLayer, p: Vec3, detail: bool) -> f32 {
        let alt = p.length() - EARTH_RADIUS_KM;
        let h = (alt - layer.base_km) / layer.thick_km;
        if !(0.0..=1.0).contains(&h) {
            return 0.0;
        }
        // Locally flat layer coordinates; one noise unit is 4 km (times the layer scale).
        let mut q = Vec3::new(p.x, p.y, alt) * (0.25 / layer.scale);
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
        let det = worley3_billow(qw * 5.5 + Vec3::splat(3.1), self.seed ^ 0xC30D) * 0.65
            + (0.5 + 0.5 * fbm3(qw * 9.0, 2, self.seed ^ 0xC10E)) * 0.35;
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
        let n = (24.0 + (path / layer.thick_km * 2.0).min(16.0)) as usize;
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
        let e_ground = sky.sun_transmittance_view * sun.z.max(0.0) * (1.0 - 0.6 * self.cloud_cover)
            + sky.sky_irradiance_view;
        let amb_ground = e_ground * (sky.luts.params.ground_albedo / PI);
        let light_len = (layer.thick_km / sun.z.max(0.35)).min(layer.thick_km * 3.0);

        let mut trans = 1.0f32;
        let mut scat = Vec3::ZERO;
        let mut depth_acc = 0.0f32;
        let mut w_acc = 0.0f32;
        for s in 0..n {
            let t = t0 + (s as f32 + jitter) * dt;
            let p = ro + rd * t;
            let fade = 1.0 - smoothstep(0.6 * MAX_PATH_KM, MAX_PATH_KM, t - t0);
            let d = self.cloud_density(layer, p, true) * fade;
            if d <= 1e-3 {
                continue;
            }
            // Raymarched optical depth toward the sun.
            let mut tau = 0.0f32;
            let mut prev = 0.0f32;
            for f in CLOUD_SHADOW_TAPS {
                let dist = f * light_len;
                tau += self.cloud_density(layer, p + sun * dist, false) * layer.sigma_t * (dist - prev);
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
            let alt = p.length() - EARTH_RADIUS_KM;
            let h = ((alt - layer.base_km) / layer.thick_km).clamp(0.0, 1.0);
            let up_len = (1.0 - h) * layer.thick_km;
            let mut tau_up = 0.0f32;
            for f in [0.2f32, 0.55, 0.9] {
                tau_up += self.cloud_density(layer, p + Vec3::Z * (f * up_len), false) * layer.sigma_t * up_len / 3.0;
            }
            let sun_light = sky.sun_at(p);
            // Deep multiple scattering the octave series cannot reach: diffuse (two-stream)
            // transmission T_d = 1 / (1 + 0.75 (1 - g) τ), weighted toward optically thick regions.
            let diffuse = sun_light * (sun.z.max(0.0) * diffuse_transmission(tau) * (1.0 - (-tau / 8.0).exp()) / PI);
            let ambient = amb_up * (0.5 * diffuse_transmission(tau_up))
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

    fn sky_radiance_with(&self, sky: &SkyState, rd: Vec3, sun_disk: bool) -> Vec3 {
        let dir = rd.normalize_or_zero();
        let mut l = sky.sky_view_radiance(dir);
        if sun_disk {
            l += sky.sun_disk_radiance(dir);
        }
        if let Some(layer) = self.cloud_layer() {
            let jitter = ((dir.x * 1298.98 + dir.y * 7823.3 + dir.z * 3771.9).sin() * 43758.547)
                .fract()
                .abs();
            if let Some(hit) = self.march_clouds(sky, &layer, dir, jitter) {
                // Air between viewer and cloud: L = T_c·L_sky + (1 − T_c)·L_in + T_air·L_cloud.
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

    /// HDR sky radiance along `rd` (Z-up), relative to unit solar illuminance: precomputed
    /// atmosphere, solar disk and the lit cloud deck with aerial perspective. No exposure applied.
    pub fn evaluate_sky_radiance(&self, rd: Vec3) -> Vec3 {
        self.sky_radiance_with(&self.sky(), rd, true)
    }

    /// Display-encoded sky colour for the legacy display-referred renderer: `evaluate_sky_radiance`
    /// times `exposure`, encoded so that the renderer's resolve feeds the same linear value to
    /// its ACES curve. Rays below the horizon return the horizon colour.
    pub fn evaluate_sky_rgb(&self, rd: Vec3) -> [f32; 3] {
        self.evaluate_sky_rgb_with(&self.sky(), rd)
    }

    /// `evaluate_sky_rgb` with a sky state fetched once by the caller (per-pixel loops).
    pub fn evaluate_sky_rgb_with(&self, sky: &SkyState, rd: Vec3) -> [f32; 3] {
        let d = rd.normalize_or_zero();
        let d = Vec3::new(d.x, d.y, d.z.max(0.0));
        let d = if d.length_squared() < 1e-8 { Vec3::X } else { d.normalize() };
        encode_display(self.sky_radiance_with(sky, d, true) * self.exposure)
    }

    /// Display-encoded distance-fog colour for a view ray `rd`: the aerial-perspective colour of
    /// near-ground air in that azimuth (warm toward a low sun, blue away from it, dim once the
    /// air is in the Earth's shadow), dimmed by `fog_light` under clouds, with exposure applied.
    pub fn fog_rgb_with(&self, sky: &SkyState, rd: Vec3) -> [f32; 3] {
        encode_display(sky.fog_radiance(rd) * (self.fog_light * self.exposure))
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
        let sun_cloud_t = match (sky.sun_dir.z > 0.0, self.cloud_layer()) {
            (false, _) => 0.0,
            (true, None) => 1.0,
            (true, Some(layer)) => {
                let s = sky.sun_dir;
                let right = s.cross(Vec3::Z).normalize_or(Vec3::X);
                let up = right.cross(s);
                let mut acc = 0.0f32;
                let n = 12;
                for k in 0..n {
                    let a = 2.0 * PI * k as f32 / n as f32;
                    let r = 15.0f32.to_radians() * if k % 2 == 0 { 1.0 } else { 0.5 };
                    let d = (s + (right * a.cos() + up * a.sin()) * r.tan()).normalize();
                    acc += self.march_clouds(&sky, &layer, d, 0.5).map(|h| h.transmittance).unwrap_or(1.0);
                }
                acc / n as f32
            }
        };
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

        let sky_fair = fair.evaluate_sky_rgb(Vec3::new(0.4, 0.6, 0.5));
        assert!(sky_fair[2] > sky_fair[0], "fair zenith sky must be blue");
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
}
