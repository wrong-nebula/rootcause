//! Coupled Global Weather, Sun Ephemeris, Cloud Deck, Height Fog & Water-Ripple Parameters.
//!
//! Drives sky Rayleigh/Mie scattering, cumulus vs. stratocumulus cloud decks, exponential
//! aerial perspective haze, fog whiteout extinction, wind-driven water capillary roughness,
//! ground wetness, and conifer canopy snow load from a single deterministic `WorldWeather` state.

use glam::Vec3;
use rootcause_core::fbm3;
use serde::{Deserialize, Serialize};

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
    /// Solar elevation angle in degrees (`4°..=80°`).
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
    pub seed: u64,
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
        match preset {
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
                seed,
            },
        }
    }

    /// Canonical Z-up unit direction toward the sun.
    #[inline]
    pub fn sun_dir(&self) -> Vec3 {
        let el = self.sun_elev_deg.to_radians();
        let az = self.sun_az_deg.to_radians();
        Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin()).normalize()
    }

    /// Evaluate physical sky + procedural cumulus/stratocumulus cloud deck along unit ray `rd` (Z-up).
    pub fn evaluate_sky_rgb(&self, rd: Vec3) -> [f32; 3] {
        let dir = rd.normalize_or_zero();
        let elev = dir.z.clamp(0.0, 1.0);
        let horizon_t = (1.0 - elev).powf(2.4);
        let mut col = [
            self.sky_zenith_rgb[0] * (1.0 - horizon_t) + self.sky_horizon_rgb[0] * horizon_t,
            self.sky_zenith_rgb[1] * (1.0 - horizon_t) + self.sky_horizon_rgb[1] * horizon_t,
            self.sky_zenith_rgb[2] * (1.0 - horizon_t) + self.sky_horizon_rgb[2] * horizon_t,
        ];

        // Subtle Mie solar aureole
        let sun = self.sun_dir();
        let sun_cos = dir.dot(sun).max(0.0);
        let mie = sun_cos.powf(18.0) * 0.24 * self.sun_strength + sun_cos.powf(240.0) * 0.85 * self.sun_strength;
        for c in 0..3 {
            col[c] = (col[c] + self.sun_rgb[c] * mie).clamp(0.0, 1.0);
        }

        // Curved-Earth 14-step 3D Perlin-Worley Volumetric Cloud-Slab Raymarcher
        // (Schneider / Horizon Zero Dawn cauliflower cumulus + brooding textured stratocumulus!)
        if self.cloud_cover > 0.02 && elev > 0.008 {
            // Curved planetary shell prevents flat-slab horizon stretching/streaking!
            let r_e = 18.0f32;
            let h_bot = 0.28 + self.cloud_ceiling * 0.48;
            let thick = match self.preset {
                WeatherPreset::Fair | WeatherPreset::WinterSnow => 0.42,
                WeatherPreset::Cloudy => 0.34,
                _ => 0.28,
            };
            let h_top = h_bot + thick;
            let ray_shell = |h: f32| -> f32 {
                let rh = r_e + h;
                let disc = (rh * rh - r_e * r_e * (1.0 - elev * elev)).max(0.0);
                (disc.sqrt() - r_e * elev).max(0.05)
            };
            let t0 = ray_shell(h_bot);
            let t1 = ray_shell(h_top);
            let steps = 14usize;
            let dt = (t1 - t0) / steps as f32;
            let eff_dt = dt.min(0.11);
            // Smooth hash jitter eliminates slice banding cleanly
            let j_h = ((dir.x * 1298.98 + dir.y * 7823.3 + dir.z * 3771.9).sin() * 43758.547)
                .fract()
                .abs();

            let (freq, is_cumulus, ext_k) = match self.preset {
                WeatherPreset::Fair | WeatherPreset::WinterSnow => (0.85, true, 16.5),
                WeatherPreset::Cloudy => (1.05, false, 11.0),
                WeatherPreset::Overcast => (0.95, false, 10.5),
                WeatherPreset::RainStorm => (0.95, false, 12.0),
                WeatherPreset::FogWhiteout => (0.65, false, 6.0),
            };
            // Coverage threshold calibrated for organic cloud banks + discrete cauliflower puffs over cobalt sky
            let base_thresh = if is_cumulus {
                (0.74 - self.cloud_cover * 0.42).clamp(0.36, 0.76)
            } else {
                (0.56 - self.cloud_cover * 0.34).clamp(0.20, 0.56)
            };

            // Dual-lobe Henyey-Greenstein phase function (crisp sunlit silver-lining + soft ambient bounce)
            let g = 0.54f32;
            let hg = (1.0 - g * g)
                / (4.0 * std::f32::consts::PI * (1.0 + g * g - 2.0 * g * sun_cos).powf(1.5));
            let phase = (0.76 + hg * 1.10).clamp(0.74, 1.48);

            let sample_density = |p: Vec3, h_frac: f32| -> f32 {
                // Flat crisp cumulus base + towering rounded cauliflower dome
                let base_cut = (h_frac / 0.14).clamp(0.0, 1.0);
                let top_taper = ((1.0 - h_frac) / 0.44).clamp(0.0, 1.0);
                let vert_env = if is_cumulus {
                    base_cut * top_taper.powf(0.55)
                } else {
                    base_cut * top_taper.powf(0.30)
                };
                // Domain-warped multi-scale Perlin-Worley: organic irregular cloud banks + sharp cauliflower edges!
                let p_f = Vec3::new(p.x * freq, p.y * freq, p.z * freq * 0.80 + 1.7);
                let wx = fbm3(p_f * 0.65, 2, self.seed ^ 0xC401);
                let wy = fbm3(p_f * 0.65 + Vec3::new(5.2, 1.3, 2.7), 2, self.seed ^ 0xC402);
                let p_w = p_f + Vec3::new(wx, wy, 0.0) * 0.75;
                let macro_bank = 0.5 + 0.5 * fbm3(p_w * 0.62, 3, self.seed ^ 0xC10D);
                let perlin = 0.5 + 0.5 * fbm3(p_w * 1.45, 3, self.seed ^ 0xC10E);
                let w1 = worley3_billow(p_w * 1.65, self.seed ^ 0xC20D);
                let w2 = worley3_billow(p_w * 3.80 + Vec3::splat(3.1), self.seed ^ 0xC30D);
                let pw = if is_cumulus {
                    macro_bank * 0.44 + perlin * 0.24 + w1 * 0.22 + w2 * 0.10
                } else {
                    macro_bank * 0.34 + perlin * 0.30 + w1 * 0.26 + w2 * 0.10
                };
                let erode = (1.0 - w2) * (if is_cumulus { 0.19 } else { 0.22 });
                let shaped = pw * (0.36 + 0.64 * vert_env) - erode;
                let width = if is_cumulus { 0.14 } else { 0.17 };
                let d = ((shaped - base_thresh) / width).clamp(0.0, 1.0);
                d * d * (3.0 - 2.0 * d)
            };

            let (c_dark, c_lit) = match self.preset {
                WeatherPreset::Fair | WeatherPreset::WinterSnow => (
                    [0.48, 0.57, 0.72],
                    [1.00, 0.99, 0.98],
                ),
                WeatherPreset::Cloudy => ([0.26, 0.29, 0.34], [0.91, 0.91, 0.90]),
                WeatherPreset::Overcast => ([0.36, 0.39, 0.43], [0.90, 0.91, 0.91]),
                WeatherPreset::RainStorm => ([0.16, 0.19, 0.24], [0.48, 0.50, 0.54]),
                WeatherPreset::FogWhiteout => ([0.74, 0.75, 0.76], [0.80, 0.81, 0.81]),
            };

            let mut trans = 1.0f32;
            let mut accum = [0.0f32; 3];
            for s in 0..steps {
                let h_frac = ((s as f32 + j_h) / steps as f32).clamp(0.01, 0.99);
                let t = t0 + (s as f32 + j_h) * dt;
                let p = dir * t;
                let d = sample_density(p, h_frac);
                if d > 0.008 {
                    let d_s1 = sample_density(p + sun * (thick * 0.36), (h_frac + 0.24).min(1.0));
                    let d_s2 = sample_density(p + sun * (thick * 0.76), (h_frac + 0.52).min(1.0));
                    let sun_od = (d_s1 * 0.55 + d_s2 * 0.45) * (if is_cumulus { 1.85 } else { 2.35 });
                    let beer = (-sun_od).exp();
                    let powder = 1.0 - (-d * 4.2).exp() * 0.26;
                    let lit_t = (0.12 + 0.88 * beer * powder * phase * (0.44 + 0.56 * h_frac)).clamp(0.08, 1.0);
                    let step_a = (1.0 - (-d * eff_dt * ext_k).exp()).clamp(0.0, 1.0);
                    for c in 0..3 {
                        let sc = c_dark[c] + (c_lit[c] - c_dark[c]) * lit_t;
                        accum[c] += trans * step_a * sc;
                    }
                    trans *= 1.0 - step_a;
                    if trans < 0.015 {
                        break;
                    }
                }
            }

            let horizon_fade = ((elev - 0.008) / 0.065).clamp(0.0, 1.0);
            let cloud_w = (1.0 - trans) * horizon_fade;
            if cloud_w > 0.001 {
                let inv_a = 1.0 / (1.0 - trans).max(1e-4);
                for c in 0..3 {
                    let cloud_c = (accum[c] * inv_a).clamp(0.0, 1.0);
                    col[c] = col[c] * (1.0 - cloud_w) + cloud_c * cloud_w;
                }
            }
        }

        // Fog whiteout softens entire dome into mist
        if self.preset == WeatherPreset::FogWhiteout {
            let mist = 0.88f32;
            for c in 0..3 {
                col[c] = col[c] * (1.0 - mist) + self.sky_horizon_rgb[c] * mist;
            }
        }
        col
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
}
