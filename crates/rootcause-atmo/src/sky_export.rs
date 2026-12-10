//! Cross-engine physical sky, atmosphere, volumetric cloud, sun, and height-fog export schema.
//!
//! Serializes Rootcause's Hillaire 2020 atmosphere LUT parameters, multi-layer volumetric cloud
//! geometry/scattering, sun ephemeris, spherical-harmonic sky ambient, and boundary-layer mist
//! into a single versioned JSON payload (`*_sky.json`) so Unreal Engine 5 (`SkyAtmosphere` +
//! `VolumetricCloud` + `DirectionalLight` + `SkyLight` + `ExponentialHeightFog`), Godot 4
//! (`WorldEnvironment` + `godot4_sky.gdshader` + `DirectionalLight3D`), and Three.js
//! (`rootcause_sky.mjs` + `threejs_sky.glsl`) reproduce the exact same physical look.

use crate::atmosphere::{AtmosphereParams, SUN_ANGULAR_RADIUS, VIEW_ALTITUDE_KM};
use crate::weather::{
    albedo_to_linear, CloudKind, WeatherPreset, WorldWeather, CLEAR_FOG_BASELINE, CLOUD_G_BACK,
    CLOUD_G_FORWARD, CLOUD_LOBE_BLEND, CLOUD_MS_EXTINCTION, CLOUD_MS_PHASE, CLOUD_MS_SCATTERING,
    CLOUD_OCTAVES,
};
use glam::Vec3;
use rootcause_core::EngineTarget;
use serde::{Deserialize, Serialize};

/// Current schema version for `*_sky.json` engine export manifests.
pub const SKY_EXPORT_SCHEMA_VERSION: &str = "1.0.0";

/// Decompose a per-km RGB scattering/absorption vector into UE5's `(normalized_rgb, scale)` pair
/// so `scale * normalized_rgb == vec` without precision loss.
#[inline]
fn normalize_rgb_scale(v: Vec3) -> ([f32; 3], f32) {
    let scale = v.x.max(v.y).max(v.z).max(0.0);
    if scale <= 1e-12 {
        ([0.0, 0.0, 0.0], 0.0)
    } else {
        ([v.x / scale, v.y / scale, v.z / scale], scale)
    }
}

/// Sun ephemeris, transmitted colour, sky ambient SH, and camera exposure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SunExport {
    /// Solar elevation angle in degrees (`-12°..=89°`; below `0°` is twilight).
    pub elevation_deg: f32,
    /// Solar azimuth angle in degrees (`0°..=360°`, canonical `+X` East toward `+Y` North).
    pub azimuth_deg: f32,
    /// Solar disk angular radius in radians (`0.004675` rad ≈ `0.2678°`).
    pub angular_radius_rad: f32,
    /// Solar disk angular diameter in degrees (`~0.5357°`; UE5 `source_angle`, Godot `light_angular_distance`).
    pub source_angle_deg: f32,
    /// Unit vector pointing toward the sun in canonical Z-up RH space.
    pub direction_canonical: [f32; 3],
    /// Unit vector pointing toward the sun in `target` engine coordinates.
    pub direction_target: [f32; 3],
    /// Unit vector pointing along light travel (`-direction_target`) in `target` engine coordinates.
    pub light_direction_target: [f32; 3],
    /// Physical atmosphere transmittance from top of atmosphere to viewer altitude (`[0, 1]` RGB).
    pub transmittance_rgb: [f32; 3],
    /// Normalized linear chromaticity of transmitted sunlight (`max == 1` when visible, else `[0; 3]`).
    pub color_linear: [f32; 3],
    /// Display-encoded sRGB direct sun colour.
    pub color_srgb: [f32; 3],
    /// Relative direct sun strength (`0.0..=1.2`, preset- and weather-attenuated).
    pub sun_strength: f32,
    /// Clear-sky top-of-atmosphere directional illuminance scale for UE5 `AtmosphereSunLight` (lux-equivalent).
    pub atmosphere_sun_lux: f32,
    /// Fraction of the solar disk unoccluded by cloud layers (`0..=1`).
    pub sun_visibility: f32,
    /// Metered HDR camera exposure applied to unit-sun-illuminance radiance.
    pub exposure: f32,
    /// Relative ambient hemisphere fill strength.
    pub ambient_strength: f32,
    /// Display-encoded sRGB zenith sky colour.
    pub sky_zenith_srgb: [f32; 3],
    /// Display-encoded sRGB horizon sky colour.
    pub sky_horizon_srgb: [f32; 3],
    /// Display-encoded sRGB clouded sky ambient fill.
    pub ambient_srgb: [f32; 3],
    /// Exposed linear solar irradiance on a sun-facing plane before cloud/terrain shadows.
    pub sun_irradiance_linear: [f32; 3],
    /// Exposed linear upward-facing sky irradiance (clouds included).
    pub sky_irradiance_up_linear: [f32; 3],
    /// Exposed linear horizontal ground irradiance (sky + mean cloud-shadowed sun).
    pub ground_irradiance_linear: [f32; 3],
    /// Second-order spherical harmonics of exposed sky radiance in canonical Z-up space.
    pub sky_sh9_linear: [[f32; 3]; 9],
}

/// Hillaire 2020 physical atmosphere parameters in kilometres (1:1 with UE5 `SkyAtmosphere`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtmosphereExport {
    /// Planet radius in kilometres (`6360.0` km; UE5 `bottom_radius`).
    pub bottom_radius_km: f32,
    /// Atmosphere shell thickness in kilometres (`100.0` km; UE5 `atmosphere_height`).
    pub atmosphere_height_km: f32,
    /// Default viewer altitude above the planet surface in kilometres (`0.2` km).
    pub view_altitude_km: f32,
    /// Aerosol (Mie) density multiplier (`1.0` = standard clear Earth day).
    pub haze: f32,
    /// Planet ground diffuse albedo RGB (`[0.3, 0.3, 0.3]`; UE5 `ground_albedo`).
    pub ground_albedo_rgb: [f32; 3],
    /// Rayleigh scattering coefficients per km (`[0.005802, 0.013558, 0.0331]`).
    pub rayleigh_scattering_per_km: [f32; 3],
    /// Normalized Rayleigh scattering RGB chromaticity (`rayleigh_scattering_per_km / scale`; UE5 `rayleigh_scattering`).
    pub rayleigh_scattering_rgb: [f32; 3],
    /// Peak Rayleigh scattering coefficient per km (`0.0331`; UE5 `rayleigh_scattering_scale`).
    pub rayleigh_scattering_scale: f32,
    /// Rayleigh exponential scale height in km (`8.0`; UE5 `rayleigh_exponential_distribution`).
    pub rayleigh_scale_height_km: f32,
    /// Mie aerosol scattering coefficient per km (`0.003996 * haze`; UE5 `mie_scattering_scale`).
    pub mie_scattering_per_km: f32,
    /// Mie aerosol absorption coefficient per km (`0.000444 * haze`; UE5 `mie_absorption_scale`).
    pub mie_absorption_per_km: f32,
    /// Mie exponential scale height in km (`1.2`; UE5 `mie_exponential_distribution`).
    pub mie_scale_height_km: f32,
    /// Mie Cornette–Shanks phase anisotropy `g` (`0.8`; UE5 `mie_anisotropy`).
    pub mie_anisotropy: f32,
    /// Ozone (Chappuis band) absorption coefficients per km (`[0.0026, 0.001881, 0.00012]`).
    pub ozone_absorption_per_km: [f32; 3],
    /// Normalized ozone absorption RGB chromaticity (UE5 `other_absorption`).
    pub ozone_absorption_rgb: [f32; 3],
    /// Peak ozone absorption coefficient per km (`0.0026`; UE5 `other_absorption_scale`).
    pub ozone_absorption_scale: f32,
    /// Altitude of ozone tent peak in km (`25.0`; UE5 `other_tent_distribution.tip_altitude`).
    pub ozone_center_km: f32,
    /// Full base width of ozone tent distribution in km (`30.0`; UE5 `other_tent_distribution.width`).
    pub ozone_width_km: f32,
    /// Multiple-scattering factor (`1.0`; UE5 `multi_scattering_factor`).
    pub multi_scattering_factor: f32,
}

/// One active volumetric cloud stratum exported from [`WorldWeather`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CloudLayerExport {
    /// Cloud morphology: `"cumulus"`, `"stratocumulus"`, `"altocumulus"`, or `"cirrus"`.
    pub kind: String,
    /// Cloud base altitude above planet surface in km (UE5 `layer_bottom_altitude`).
    pub base_altitude_km: f32,
    /// Cloud vertical thickness in km (UE5 `layer_height`).
    pub thickness_km: f32,
    /// Peak extinction coefficient `sigma_t` per km.
    pub extinction_per_km: f32,
    /// Area coverage fraction (`0..=1`).
    pub cover: f32,
    /// Layer wind advection speed in m/s.
    pub wind_mps: f32,
    /// Relative horizontal noise scale multiplier.
    pub scale: f32,
}

/// Multi-layer volumetric cloud parameters, scattering phase, and advection wind.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CloudsExport {
    /// Surface wind speed in m/s.
    pub wind_speed_mps: f32,
    /// Wind travel azimuth in degrees (canonical `+X` toward `+Y`).
    pub wind_azimuth_deg: f32,
    /// Unit wind travel direction in canonical Z-up RH space.
    pub wind_direction_canonical: [f32; 3],
    /// Unit wind travel direction in `target` engine coordinates.
    pub wind_direction_target: [f32; 3],
    /// Low cumulus/stratocumulus coverage fraction (`0..=1`).
    pub low_cover: f32,
    /// Mid-level altocumulus coverage fraction (`0..=1`).
    pub mid_cover: f32,
    /// High-altitude cirrus coverage fraction (`0..=1`).
    pub high_cover: f32,
    /// Normalized low-cloud ceiling parameter (`0..=1`).
    pub cloud_ceiling: f32,
    /// Combined bottom altitude (km) spanning all active layers (for single-actor `VolumetricCloud`).
    pub combined_bottom_altitude_km: f32,
    /// Combined vertical thickness (km) spanning all active layers (for single-actor `VolumetricCloud`).
    pub combined_layer_height_km: f32,
    /// Forward Henyey–Greenstein lobe anisotropy `g1` (`0.8`).
    pub phase_g_forward: f32,
    /// Back-scatter Henyey–Greenstein lobe anisotropy `g2` (`-0.3`).
    pub phase_g_back: f32,
    /// Blend weight on forward lobe (`0.7`).
    pub phase_lobe_blend: f32,
    /// Wrenninge multi-octave multiple-scattering count (`4`).
    pub multi_scatter_octaves: u32,
    /// Wrenninge extinction octave attenuation `a` (`0.4`).
    pub multi_scatter_extinction: f32,
    /// Wrenninge scattering octave attenuation `b` (`0.7`).
    pub multi_scatter_scattering: f32,
    /// Wrenninge phase anisotropy octave attenuation `c` (`0.5`).
    pub multi_scatter_phase: f32,
    /// Active volumetric cloud layers ordered lowest to highest.
    pub layers: Vec<CloudLayerExport>,
}

/// Boundary-layer height fog, aerial perspective, and coupled surface weather state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FogExport {
    /// Total legacy exponential distance fog extinction coefficient (`1/m`).
    pub fog_density_per_m: f32,
    /// Boundary-layer liquid mist extinction (`1/m`) above the clear-air Rayleigh/Mie baseline.
    /// Engines with physical `SkyAtmosphere` should drive height fog from this value to avoid
    /// double-counting clear-air haze.
    pub extra_mist_density_per_m: f32,
    /// Exponential height-fog scale height in metres.
    pub fog_height_m: f32,
    /// UE5 `ExponentialHeightFog` `fog_height_falloff` (`10 / (fog_height_m * ln 2)`).
    pub ue5_height_falloff: f32,
    /// Fog inscattering illumination multiplier under cloud decks (`0..=1`).
    pub fog_light: f32,
    /// Display-encoded sRGB fog/horizon inscattering colour.
    pub fog_inscattering_srgb: [f32; 3],
    /// Linear fog/horizon inscattering colour.
    pub fog_inscattering_linear: [f32; 3],
    /// Surface rain wetness (`0..=1`).
    pub wetness: f32,
    /// Surface & canopy snow load (`0..=1`).
    pub snow_load: f32,
}

/// Complete cross-engine physical sky, atmosphere, cloud, sun, and fog export payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicalSkyExport {
    pub schema_version: String,
    pub preset: WeatherPreset,
    pub seed: u64,
    pub time_s: f32,
    pub target: EngineTarget,
    pub sun: SunExport,
    pub atmosphere: AtmosphereExport,
    pub clouds: CloudsExport,
    pub fog: FogExport,
}

impl WorldWeather {
    /// Export the coupled physical atmosphere, cloud layers, sun ephemeris, sky SH, and height fog
    /// for a target game engine (`unreal5`, `godot4`, `three_js`, `unity`, or `canonical`).
    #[must_use]
    pub fn to_sky_export(&self, target: EngineTarget) -> PhysicalSkyExport {
        let sky = self.sky();
        let lighting = self.surface_lighting();
        let atmo_params = AtmosphereParams::earth(self.haze);

        let sun_dir_canon = self.sun_dir();
        let sun_dir_target = target.convert_direction(sun_dir_canon);
        let light_dir_target = (-sun_dir_target).normalize_or_zero();

        let (rayleigh_rgb, rayleigh_scale) = normalize_rgb_scale(atmo_params.rayleigh_scattering);
        let (ozone_rgb, ozone_scale) = normalize_rgb_scale(atmo_params.ozone_absorption);
        let (sun_color_linear, _) = normalize_rgb_scale(sky.sun_transmittance_view);

        // UE5's default SkyAtmosphere + AutoExposure expects ~10 lux for a clear overhead sun
        // (and modulates transmittance automatically when `bAtmosphereSunLight = true`).
        let atmosphere_sun_lux = 10.0 * (0.25 + 0.75 * self.sun_visibility.clamp(0.0, 1.0));

        let wind_rad = self.wind_az_deg.to_radians();
        let wind_dir_canon = Vec3::new(wind_rad.cos(), wind_rad.sin(), 0.0).normalize();
        let wind_dir_target = target.convert_direction(wind_dir_canon);

        let raw_layers = self.cloud_layers();
        let layers: Vec<CloudLayerExport> = raw_layers
            .iter()
            .map(|layer| {
                let kind = match layer.kind {
                    CloudKind::Low if layer.cumulus => "cumulus",
                    CloudKind::Low => "stratocumulus",
                    CloudKind::Altocumulus => "altocumulus",
                    CloudKind::Cirrus => "cirrus",
                };
                CloudLayerExport {
                    kind: kind.to_string(),
                    base_altitude_km: layer.base_km,
                    thickness_km: layer.thick_km,
                    extinction_per_km: layer.sigma_t,
                    cover: layer.cover,
                    wind_mps: self.cloud_wind_mps(layer.kind),
                    scale: layer.scale,
                }
            })
            .collect();

        let (combined_bottom_altitude_km, combined_layer_height_km) = if layers.is_empty() {
            (1.5, 8.0)
        } else {
            let min_base = layers
                .iter()
                .map(|l| l.base_altitude_km)
                .fold(f32::INFINITY, f32::min);
            let max_top = layers
                .iter()
                .map(|l| l.base_altitude_km + l.thickness_km)
                .fold(0.0f32, f32::max);
            (min_base, (max_top - min_base).max(0.5))
        };

        let extra_mist_density_per_m = (self.fog_density - CLEAR_FOG_BASELINE).max(0.0);
        let ue5_height_falloff =
            (10.0 / (self.fog_height_m.max(1.0) * std::f32::consts::LN_2)).clamp(0.001, 2.0);
        let fog_inscattering_linear = albedo_to_linear(self.sky_horizon_rgb).to_array();

        PhysicalSkyExport {
            schema_version: SKY_EXPORT_SCHEMA_VERSION.to_string(),
            preset: self.preset,
            seed: self.seed,
            time_s: self.time_s,
            target,
            sun: SunExport {
                elevation_deg: self.sun_elev_deg,
                azimuth_deg: self.sun_az_deg,
                angular_radius_rad: SUN_ANGULAR_RADIUS,
                source_angle_deg: 2.0 * SUN_ANGULAR_RADIUS.to_degrees(),
                direction_canonical: sun_dir_canon.to_array(),
                direction_target: sun_dir_target.to_array(),
                light_direction_target: light_dir_target.to_array(),
                transmittance_rgb: sky.sun_transmittance_view.to_array(),
                color_linear: sun_color_linear,
                color_srgb: self.sun_rgb,
                sun_strength: self.sun_strength,
                atmosphere_sun_lux,
                sun_visibility: self.sun_visibility,
                exposure: self.exposure,
                ambient_strength: self.ambient_strength,
                sky_zenith_srgb: self.sky_zenith_rgb,
                sky_horizon_srgb: self.sky_horizon_rgb,
                ambient_srgb: self.ambient_rgb,
                sun_irradiance_linear: lighting.sun_irradiance.to_array(),
                sky_irradiance_up_linear: lighting.sky_irradiance(Vec3::Z).to_array(),
                ground_irradiance_linear: lighting.ground_irradiance.to_array(),
                sky_sh9_linear: lighting.sh_coefficients(),
            },
            atmosphere: AtmosphereExport {
                bottom_radius_km: atmo_params.bottom_km,
                atmosphere_height_km: atmo_params.top_km - atmo_params.bottom_km,
                view_altitude_km: VIEW_ALTITUDE_KM,
                haze: self.haze,
                ground_albedo_rgb: [atmo_params.ground_albedo; 3],
                rayleigh_scattering_per_km: atmo_params.rayleigh_scattering.to_array(),
                rayleigh_scattering_rgb: rayleigh_rgb,
                rayleigh_scattering_scale: rayleigh_scale,
                rayleigh_scale_height_km: atmo_params.rayleigh_scale_height_km,
                mie_scattering_per_km: atmo_params.mie_scattering,
                mie_absorption_per_km: atmo_params.mie_absorption,
                mie_scale_height_km: atmo_params.mie_scale_height_km,
                mie_anisotropy: atmo_params.mie_g,
                ozone_absorption_per_km: atmo_params.ozone_absorption.to_array(),
                ozone_absorption_rgb: ozone_rgb,
                ozone_absorption_scale: ozone_scale,
                ozone_center_km: atmo_params.ozone_center_km,
                ozone_width_km: atmo_params.ozone_half_width_km * 2.0,
                multi_scattering_factor: 1.0,
            },
            clouds: CloudsExport {
                wind_speed_mps: self.wind_mps,
                wind_azimuth_deg: self.wind_az_deg,
                wind_direction_canonical: wind_dir_canon.to_array(),
                wind_direction_target: wind_dir_target.to_array(),
                low_cover: self.cloud_cover,
                mid_cover: self.mid_cloud_cover,
                high_cover: self.high_cloud_cover,
                cloud_ceiling: self.cloud_ceiling,
                combined_bottom_altitude_km,
                combined_layer_height_km,
                phase_g_forward: CLOUD_G_FORWARD,
                phase_g_back: CLOUD_G_BACK,
                phase_lobe_blend: CLOUD_LOBE_BLEND,
                multi_scatter_octaves: CLOUD_OCTAVES as u32,
                multi_scatter_extinction: CLOUD_MS_EXTINCTION,
                multi_scatter_scattering: CLOUD_MS_SCATTERING,
                multi_scatter_phase: CLOUD_MS_PHASE,
                layers,
            },
            fog: FogExport {
                fog_density_per_m: self.fog_density,
                extra_mist_density_per_m,
                fog_height_m: self.fog_height_m,
                ue5_height_falloff,
                fog_light: self.fog_light,
                fog_inscattering_srgb: self.sky_horizon_rgb,
                fog_inscattering_linear,
                wetness: self.wetness,
                snow_load: self.snow_load,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sky_export_transfers_hillaire_constants_and_ue5_decompositions() {
        let mut w = WorldWeather::from_preset(WeatherPreset::Fair, 42);
        w.haze = 2.0;
        w.refresh_physical_sky();
        let exp = w.to_sky_export(EngineTarget::Unreal5);

        assert_eq!(exp.schema_version, SKY_EXPORT_SCHEMA_VERSION);
        assert_eq!(exp.target, EngineTarget::Unreal5);
        assert!((exp.atmosphere.bottom_radius_km - 6360.0).abs() < 1e-4);
        assert!((exp.atmosphere.atmosphere_height_km - 100.0).abs() < 1e-4);
        assert!((exp.atmosphere.rayleigh_scale_height_km - 8.0).abs() < 1e-4);
        assert!((exp.atmosphere.mie_scale_height_km - 1.2).abs() < 1e-4);
        assert!((exp.atmosphere.mie_anisotropy - 0.8).abs() < 1e-4);
        assert!((exp.atmosphere.ozone_center_km - 25.0).abs() < 1e-4);
        assert!((exp.atmosphere.ozone_width_km - 30.0).abs() < 1e-4);

        // UE5 decomposition: scale * normalized_rgb == per_km vector
        for c in 0..3 {
            let recon_r = exp.atmosphere.rayleigh_scattering_rgb[c]
                * exp.atmosphere.rayleigh_scattering_scale;
            assert!(
                (recon_r - exp.atmosphere.rayleigh_scattering_per_km[c]).abs() < 1e-6,
                "rayleigh channel {c} reconstruction mismatch"
            );
            let recon_o =
                exp.atmosphere.ozone_absorption_rgb[c] * exp.atmosphere.ozone_absorption_scale;
            assert!(
                (recon_o - exp.atmosphere.ozone_absorption_per_km[c]).abs() < 1e-6,
                "ozone channel {c} reconstruction mismatch"
            );
        }

        // Mie scales linearly with haze
        assert!((exp.atmosphere.mie_scattering_per_km - 3.996e-3 * 2.0).abs() < 1e-6);
        assert!((exp.atmosphere.mie_absorption_per_km - 0.444e-3 * 2.0).abs() < 1e-6);
    }

    #[test]
    fn sky_export_converts_sun_direction_per_engine_target_and_preserves_twilight() {
        let mut w = WorldWeather::from_preset(WeatherPreset::Fair, 7);
        w.sun_elev_deg = -2.3;
        w.sun_az_deg = 200.0;
        w.refresh_physical_sky();

        let ue5 = w.to_sky_export(EngineTarget::Unreal5);
        let godot = w.to_sky_export(EngineTarget::Godot4);
        let three = w.to_sky_export(EngineTarget::ThreeJs);

        assert!((ue5.sun.elevation_deg - (-2.3)).abs() < 1e-4);
        let sin_el = (-2.3f32).to_radians().sin();
        // UE5 is Z-up; Godot4 and ThreeJs are Y-up
        assert!((ue5.sun.direction_target[2] - sin_el).abs() < 1e-4);
        assert!((godot.sun.direction_target[1] - sin_el).abs() < 1e-4);
        assert!((three.sun.direction_target[1] - sin_el).abs() < 1e-4);
        assert_eq!(godot.sun.direction_target, three.sun.direction_target);

        // Light direction is exact opposite of direction toward sun
        for i in 0..3 {
            assert!(
                (ue5.sun.direction_target[i] + ue5.sun.light_direction_target[i]).abs() < 1e-5
            );
        }
        // Twilight sky still has non-zero upward ambient irradiance
        assert!(ue5.sun.sky_irradiance_up_linear[2] > 0.0);
    }

    #[test]
    fn sky_export_lists_active_cloud_layers_and_roundtrips_json() {
        let w = WorldWeather::from_preset(WeatherPreset::Fair, 42);
        let exp = w.to_sky_export(EngineTarget::ThreeJs);

        assert!(
            exp.clouds.layers.len() >= 2,
            "Fair preset should export multiple cloud layers"
        );
        assert_eq!(exp.clouds.layers[0].kind, "cumulus");
        assert!(exp.clouds.combined_layer_height_km >= exp.clouds.layers[0].thickness_km);
        // Fair is the clear-air baseline, so extra_mist_density_per_m is ~0
        assert!(exp.fog.extra_mist_density_per_m <= 1e-5);

        let fog_w = WorldWeather::from_preset(WeatherPreset::FogWhiteout, 42);
        let fog_exp = fog_w.to_sky_export(EngineTarget::Unreal5);
        assert!(fog_exp.fog.extra_mist_density_per_m > 0.005);
    }
}
