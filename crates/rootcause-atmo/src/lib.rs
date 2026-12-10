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

        // Verify the preview is NOT a uniform haze: clear sky and sunlit cumulus produce real contrast.
        let mut min_luma = 255.0f32;
        let mut max_luma = 0.0f32;
        for px in rgba.chunks_exact(4) {
            let l = 0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32;
            min_luma = min_luma.min(l);
            max_luma = max_luma.max(l);
        }
        assert!(
            max_luma - min_luma > 45.0,
            "neural cloud preview collapsed to uniform haze: range {min_luma:.1}..{max_luma:.1}"
        );

        // Verify Colab-trained 512-MAC MLP tracks Step-3 physical raymarcher ground truth closely.
        let mut rng = rootcause_core::DeterministicRng::new(12345);
        let mut mae = [0.0f64; 3];
        let mut n = 0usize;
        for _ in 0..4000 {
            let uvw = glam::Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32());
            if clouds.sample_mip(uvw, 0) < 0.03 {
                continue;
            }
            let z = rng.range_f32(0.05, 1.0);
            let r = (1.0 - z * z).sqrt();
            let phi = rng.range_f32(0.0, std::f32::consts::TAU);
            let view = glam::Vec3::new(r * phi.cos(), r * phi.sin(), z).normalize();
            let desc = clouds.descriptor_13(uvw, view);
            let pred = clouds.mlp.eval(&desc);
            let gt = clouds.eval_step3_ground_truth(uvw, view);
            for c in 0..3 {
                mae[c] += (pred[c] - gt[c]).abs() as f64;
            }
            n += 1;
        }
        assert!(n >= 200, "insufficient occupied cloud samples: {n}");
        let mae_sun = mae[0] / n as f64;
        let mae_sky = mae[1] / n as f64;
        let mae_gnd = mae[2] / n as f64;
        assert!(mae_sun < 0.09, "trained MLP sun_multi_scatter MAE too high: {mae_sun:.4}");
        assert!(mae_sky < 0.05, "trained MLP sky_ambient MAE too high: {mae_sky:.4}");
        assert!(mae_gnd < 0.06, "trained MLP ground_bounce MAE too high: {mae_gnd:.4}");
    }
}
