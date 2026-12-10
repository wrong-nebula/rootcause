//! `rootcause-atmo` — Physically based sky (Hillaire 2020 LUTs) with a lit volumetric cloud deck,
//! wind-sculpted snowpack/sastrugi/lee-drifts, Whiteout Polar Station
//! overcast lux/SH lighting, Grassi 512-MAC Neural Volumetric Clouds, Inline Snow SSS MLP,
//! and Inline Impostor Relight Residual MLP.

pub mod atmosphere;
pub mod bloom;
pub mod clouds;
pub mod neural_mlps;
pub mod sky_export;
pub mod snow;
pub mod weather;

pub use atmosphere::{base_luts, sky_state, AtmosphereParams, BaseLuts, SkyState, SUN_ANGULAR_RADIUS};
pub use bloom::{apply_hdr_bloom, film_grain_delta, BloomParams, DEFAULT_FILM_GRAIN};
pub use clouds::{CloudFieldReport, GeneratedNeuralClouds, NeuralCloudParams};
pub use neural_mlps::{
    build_grassi_cloud_mlp_512mac, build_impostor_relight_mlp, build_snow_sss_mlp, CompactMlp,
};
pub use sky_export::{
    AtmosphereExport, CloudLayerExport, CloudsExport, FogExport, PhysicalSkyExport, SunExport,
    SKY_EXPORT_SCHEMA_VERSION,
};
pub use snow::{
    simulate_snow_field, GeneratedSnowField, OvercastWhiteoutLighting, SnowFieldParams,
    SnowFieldReport,
};
pub use weather::{
    sky_edge_pixels, SKY_AA_OFFSETS,
    aces_filmic, albedo_to_linear, decode_display, encode_display, AerialPerspective, ReflectionSky,
    SurfaceLighting, WeatherPreset, WorldWeather,
};

#[cfg(test)]
mod tests {
    use super::*;
    use rootcause_terrain::{
        erode_analytical, generate_uplift_ridge, AnalyticalErosionParams, GeomorphSuite,
        UpliftParams,
    };

    #[test]
    fn grassi_cloud_mlp_has_exact_512_macs_and_valid_wgsl() {
        let mlp = build_grassi_cloud_mlp_512mac();
        assert_eq!(mlp.mac_count, 512);
        let out_sun = mlp.eval(&[0.2, 0.2, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05, 0.02, 0.02, 0.01, 0.01, 0.9]);
        let out_shadow = mlp.eval(&[0.8, 0.8, 0.7, 0.7, 0.6, 0.6, 0.9, 0.9, 0.85, 0.85, 0.8, 0.8, -0.5]);
        assert!(out_sun[0] > out_shadow[0], "sunlit cloud must scatter more than shadowed cloud");
        let wgsl = mlp.emit_wgsl("eval_grassi_cloud_mlp");
        assert!(wgsl.contains("512 MACs") && wgsl.contains("fn eval_grassi_cloud_mlp"));

        // Snow SSS & Impostor Relight MLPs
        let snow_mlp = build_snow_sss_mlp();
        let s_out = snow_mlp.eval(&[0.7, 0.8, 0.5, 0.2, 0.3, 0.8, 0.4, 0.9]);
        assert_eq!(s_out.len(), 6);
        assert!(s_out[2] > s_out[0], "ice absorption SSS should transmit more blue than red");
        assert!(snow_mlp.emit_wgsl("eval_snow_sss_mlp").contains("fn eval_snow_sss_mlp"));

        let imp_mlp = build_impostor_relight_mlp();
        let i_out = imp_mlp.eval(&[0.5, 0.7, -0.8, 0.8, 0.9, 0.3, 0.5, 0.4, 0.8, 0.3]);
        assert_eq!(i_out.len(), 3);
        assert!(i_out.iter().all(|v| v.is_finite()));
        assert!(imp_mlp.emit_wgsl("eval_impostor_relight_mlp").contains("fn eval_impostor_relight_mlp"));
    }

    #[test]
    fn snow_field_builds_lee_drifts_avalanche_bare_cliffs_and_whiteout_sh() {
        let (mut hf, uplift) = generate_uplift_ridge(&UpliftParams {
            width: 48,
            height: 48,
            cell_size_m: 8.0,
            peak_height_m: 260.0,
            ridge_azimuth_deg: 28.0,
            seed: 42,
        });
        erode_analytical(&mut hf, Some(&uplift), &AnalyticalErosionParams::default());
        let geo = GeomorphSuite::compute(&hf);
        let snow = simulate_snow_field("alpine_snow", &hf, &geo, &SnowFieldParams::default());
        assert!(snow.report.snow_covered_pct > 45.0);
        assert!(snow.report.max_drift_depth_m > snow.report.mean_depth_m * 1.2);
        assert!(snow.report.lighting.overcast_lux >= 10_000.0);
        assert!(snow.mesh.total_triangles() > 4000);
    }

    #[test]
    fn neural_clouds_generate_mip_pyramid_and_raymarch_sky_preview() {
        let clouds = GeneratedNeuralClouds::generate(&NeuralCloudParams::default());
        assert_eq!(clouds.mips.len(), 4);
        assert_eq!(clouds.report.mlp_macs, 512);
        assert!(clouds.report.cloud_coverage_pct > 5.0);
        let rgba = clouds.render_sky_preview_rgba(128, 96);
        assert_eq!(rgba.len(), 128 * 96 * 4);
    }
}
