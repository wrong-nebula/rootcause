//! `rootcause-terrain` — Pure-Rust analytical erosion, Priority-Flood hydrology,
//! PALIMPSEST geomorphometry (Tarboton $D_\infty$, Zakšek SVF, Yokoyama Openness,
//! Chiba RRIM, Hesse LRM, Roering nonlinear soil creep), GEM-15 zero-drift detail,
//! and `directed-desert` continuum dunes + Swift–Hohenberg ripples.

pub mod alpine;
pub mod dem;
pub mod desert;
pub mod earthworks;
pub mod erosion;
pub mod field;
pub mod geomorph;
pub mod hydraulic;
pub mod lidar;
pub mod roads;
pub mod tiles;
pub mod water;

pub use alpine::{generate_alpine_massif, AlpineMassifParams, AlpinePreset, GeneratedAlpineMassif};
pub use dem::{load_heightfield_esri_asc, load_heightfield_r16, synthesize_demo_dem};
pub use desert::{
    apply_swift_hohenberg_ripples, compute_dune_horizon_map, generate_desert_dunes,
    generate_directed_desert_erg, DesertDuneParams, DesertReport, DirectedDesertErg, DunePreset,
    RipplePdeParams, RippleReport,
};
pub use earthworks::{stamp_earthwork_pad, EarthworkReport, StampPadParams};
pub use erosion::{
    count_interior_sinks, erode_analytical, generate_uplift_ridge, priority_flood,
    roering_soil_creep, AnalyticalErosionParams, CreepReport, ErosionReport, PriorityFloodReport,
    RoeringCreepParams, UpliftParams,
};
pub use field::{HeightField, HeightStats};
pub use geomorph::{
    compute_dinf_flow, compute_lrm, compute_openness, compute_rrim_rgba, compute_svf, DInfFlow,
    GeomorphSuite, OpennessMap,
};
pub use hydraulic::{
    erode_alpine_coupled, erode_hydraulic_droplets, erode_thermal_talus, ErosionMasks,
    HydraulicDropletParams, ThermalTalusParams,
};
pub use lidar::{
    cloth_simulation_filter, synthesize_demo_lidar_cloud, CsfParams, CsfReport, CsfResult,
};
pub use roads::{
    generate_road_network, GeneratedRoadNetwork, RoadNetworkParams, RoadReport, RoadStyle,
};
pub use tiles::{
    eval_world_base_elevation_m, generate_world_tile, measure_tile_seam_error_m, WorldTileParams,
    WorldTileReport,
};
pub use water::{generate_water_network, GeneratedWaterNetwork, WaterNetworkParams, WaterReport};

use rootcause_core::{LintIssue, LintSeverity};

/// Deterministic terrain lint (0 tokens when clean).
pub fn lint_terrain(name: &str, hf: &HeightField, check_hydrology: bool) -> Vec<LintIssue> {
    let mut issues = Vec::new();
    let bad = hf.elevations.iter().filter(|z| !z.is_finite()).count();
    if bad > 0 {
        issues.push(LintIssue {
            code: "NON_FINITE_ELEVATION".to_string(),
            severity: LintSeverity::Error,
            asset: name.to_string(),
            message: format!("{bad} non-finite elevation samples in terrain `{name}`"),
        });
    }
    if check_hydrology {
        let sinks = count_interior_sinks(hf);
        if sinks > 0 {
            issues.push(LintIssue {
                code: "HYDROLOGY_SINKS".to_string(),
                severity: LintSeverity::Warning,
                asset: name.to_string(),
                message: format!("{sinks} undrained interior sinks remain in `{name}`"),
            });
        }
    }
    issues
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oracle_tarboton_dinf_tilted_plane_accuracy() {
        let mut hf = HeightField::new(33, 33, 2.0, 1);
        // Test 7 arbitrary non-cardinal downslope azimuths across all quadrants
        for &target_deg in &[17.5f32, 63.2, 118.4, 159.7, 211.3, 294.6, 341.8] {
            let rad = target_deg.to_radians();
            let gx = -rad.cos() * 0.25; // dz/dx < 0 means downhill towards +X
            let gy = -rad.sin() * 0.25;
            for y in 0..hf.height {
                for x in 0..hf.width {
                    let [wx, wy] = hf.world_xy(x, y);
                    hf.set(x, y, 100.0 + gx * wx + gy * wy);
                }
            }
            let flow = compute_dinf_flow(&hf);
            let center = hf.idx(16, 16);
            let measured_deg = flow.flow_angle_rad[center].to_degrees();
            let mut diff = (measured_deg - target_deg).abs();
            if diff > 180.0 {
                diff = 360.0 - diff;
            }
            assert!(
                diff < 0.01,
                "Tarboton D-inf plane oracle failed: target={target_deg}° measured={measured_deg}° err={diff}°"
            );
        }
    }

    #[test]
    fn oracle_zaksek_svf_flat_plane_and_cylindrical_pit() {
        // 1. Flat plane -> exact SVF = 1.0
        let flat = HeightField::new(33, 33, 2.0, 1);
        let svf_flat = compute_svf(&flat, 24.0, 16);
        assert!((svf_flat[flat.idx(16, 16)] - 1.0).abs() < 1e-6);

        // 2. Smooth paraboloid bowl z(r) = c * r^2 (C-infinity at origin, horizon at search radius R)
        //    max_d (z(d) - z(0)) / d = c * R => exact SVF = 1 - (c*R) / sqrt(1 + (c*R)^2)
        let mut bowl = HeightField::new(65, 65, 1.0, 1);
        let c = 0.025f32;
        let r_search = 24.0f32;
        for y in 0..bowl.height {
            for x in 0..bowl.width {
                let [wx, wy] = bowl.world_xy(x, y);
                bowl.set(x, y, c * (wx * wx + wy * wy));
            }
        }
        let svf_bowl = compute_svf(&bowl, r_search, 32);
        let measured = svf_bowl[bowl.idx(32, 32)];
        let tan_rim = c * r_search;
        let exact = 1.0 - tan_rim / (1.0 + tan_rim * tan_rim).sqrt();
        let rel_err = (measured - exact).abs() / exact;
        assert!(
            rel_err < 0.007,
            "Zaksek SVF paraboloid-bowl oracle error {:.4}% >= 0.7% (measured={measured:.5}, exact={exact:.5})",
            rel_err * 100.0
        );
    }

    #[test]
    fn oracle_unreal_triangles_exact_triangle_plane_snap() {
        let mut hf = HeightField::new(4, 4, 10.0, 1);
        // Skewed quad at (1,1)-(2,2): z00=0, z10=10, z01=4, z11=20
        hf.set(1, 1, 0.0);
        hf.set(2, 1, 10.0);
        hf.set(1, 2, 4.0);
        hf.set(2, 2, 20.0);
        let [x0, y0] = hf.world_xy(1, 1);

        // Lower-right triangle (u=0.7, v=0.2, u>=v): z = 0 + 0.7*10 + 0.2*(20-10) = 9.0
        let z_lr = hf.sample_unreal_triangles(x0 as f64 + 7.0, y0 as f64 + 2.0);
        assert!((z_lr - 9.0).abs() < 1e-12, "lower-right snap err: {z_lr}");

        // Upper-left triangle (u=0.2, v=0.7, u<v): z = 0 + 0.2*(20-4) + 0.7*4 = 6.0
        let z_ul = hf.sample_unreal_triangles(x0 as f64 + 2.0, y0 as f64 + 7.0);
        assert!((z_ul - 6.0).abs() < 1e-12, "upper-left snap err: {z_ul}");
    }

    #[test]
    fn oracle_roering_soil_creep_linear_limit_and_mass_conservation() {
        // Gentle paraboloid z = 50 - c*(x^2 + y^2) with small slope (|grad z| << S_c)
        // Analytical Laplacian: div(grad z) = -4*c => dz/dt = -4*K*c at center!
        let mut hf = HeightField::new(33, 33, 2.0, 1);
        let c = 0.001f32;
        for y in 0..hf.height {
            for x in 0..hf.width {
                let [wx, wy] = hf.world_xy(x, y);
                hf.set(x, y, 50.0 - c * (wx * wx + wy * wy));
            }
        }
        let z0 = hf.get(16, 16);
        let k = 0.02f32;
        let t = 100.0f32;
        let rep = roering_soil_creep(
            &mut hf,
            &RoeringCreepParams {
                diffusivity_k: k,
                critical_slope_sc: 1.25,
                duration_yr: t,
                max_steps: 500,
            },
        );
        let dz_measured = z0 - hf.get(16, 16);
        let dz_exact = 4.0 * k * c * t;
        let rel_err = (dz_measured - dz_exact).abs() / dz_exact;
        assert!(
            rel_err < 0.007,
            "Roering paraboloid linear oracle err {:.3}% >= 0.7% (measured={dz_measured:.6}, exact={dz_exact:.6})",
            rel_err * 100.0
        );
        assert!(
            rep.mass_drift_m < 1e-5,
            "Roering creep failed mass conservation: drift={}",
            rep.mass_drift_m
        );
    }

    #[test]
    fn oracle_priority_flood_erosion_and_gem15_zero_drift() {
        let (mut hf, uplift) = generate_uplift_ridge(&UpliftParams {
            width: 48,
            height: 48,
            cell_size_m: 10.0,
            peak_height_m: 220.0,
            ridge_azimuth_deg: 25.0,
            seed: 42,
        });
        let rep = erode_analytical(&mut hf, Some(&uplift), &AnalyticalErosionParams::default());
        assert_eq!(rep.remaining_sinks, 0);
        assert!(lint_terrain("alpine", &hf, true).is_empty());

        let max_drift = hf.synthesize_zero_drift_detail(2.5, 35.0, 5, 24);
        assert!(
            max_drift < 0.05,
            "GEM-15 zero-drift residual too high: {max_drift}m"
        );
    }

    #[test]
    fn oracle_desert_dunes_all_4_presets_and_swift_hohenberg_ripples() {
        for preset in [
            DunePreset::Transverse,
            DunePreset::Barchan,
            DunePreset::Linear,
            DunePreset::Star,
        ] {
            let mut p = DesertDuneParams::preset(preset, 42);
            p.grid_size = 32;
            p.steps = 24;
            let (mut hf, rep) = generate_desert_dunes(&p);
            assert!(
                rep.max_slip_slope_deg <= 35.5,
                "{preset:?}: slip face exceeded angle of repose ({:.2}°)",
                rep.max_slip_slope_deg
            );
            assert!(
                rep.mass_drift_m < 0.05,
                "{preset:?}: sand mass drift too high ({:.4}m)",
                rep.mass_drift_m
            );
            if preset == DunePreset::Barchan {
                assert!(
                    rep.exposed_bedrock_pct > 25.0,
                    "barchan must expose clay bedrock pan (got {:.1}%)",
                    rep.exposed_bedrock_pct
                );
            }
            let rrep = apply_swift_hohenberg_ripples(&mut hf, &RipplePdeParams::default());
            assert!(rrep.ripple_rms_m > 0.005);
            let horizon = compute_dune_horizon_map(&hf, 210.0);
            assert_eq!(horizon.len(), hf.width * hf.height);
        }
    }

    #[test]
    fn oracle_palimpsest_lidar_csf_bare_earth_dtm_and_chm_recovery() {
        let (pts, truth) = synthesize_demo_lidar_cloud(42);
        let res = cloth_simulation_filter(&pts, &CsfParams::default(), 42).expect("csf runs");
        assert!(res.report.ground_points > 1200);
        assert!(res.report.canopy_points > 800);
        assert!(
            res.report.max_chm_m >= 8.0 && res.report.max_chm_m <= 21.0,
            "unexpected CHM max height: {:.2}m",
            res.report.max_chm_m
        );
        // Compare interior bare-earth DTM against known ground-truth hill (RMSE < 0.65m under dense canopy)
        let mut sq = 0.0f64;
        let mut cnt = 0usize;
        for y in 4..(truth.height - 4) {
            for x in 4..(truth.width - 4) {
                let [wx, wy] = truth.world_xy(x, y);
                let z_est = res.dtm.sample_bilinear(wx, wy);
                let z_true = truth.get(x, y);
                let d = (z_est - z_true) as f64;
                sq += d * d;
                cnt += 1;
            }
        }
        let rmse = (sq / cnt.max(1) as f64).sqrt();
        assert!(rmse < 0.65, "CSF bare-earth DTM RMSE too high: {rmse:.3}m");
    }

    #[test]
    fn oracle_forma_earthwork_pad_grades_level_and_ages_via_roering() {
        let (mut hf, _) = generate_uplift_ridge(&UpliftParams {
            width: 48,
            height: 48,
            cell_size_m: 4.0,
            peak_height_m: 80.0,
            ridge_azimuth_deg: 20.0,
            seed: 42,
        });
        let rep = stamp_earthwork_pad(
            &mut hf,
            &StampPadParams {
                center_xy_m: [10.0, -6.0],
                width_m: 24.0,
                length_m: 18.0,
                yaw_deg: 15.0,
                cut_slope_deg: 32.0,
                target_z_m: None,
                age_years: 80.0,
            },
        );
        assert!(rep.cut_volume_m3 > 10.0 && rep.fill_volume_m3 > 10.0);
        assert!(rep.aged_years > 70.0);
    }

    #[test]
    fn oracle_hydrological_water_network_extracts_rivers_lakes_and_waterfalls() {
        let (mut hf, uplift) = generate_uplift_ridge(&UpliftParams {
            width: 48,
            height: 48,
            cell_size_m: 6.0,
            peak_height_m: 160.0,
            ridge_azimuth_deg: 28.0,
            seed: 42,
        });
        erode_analytical(&mut hf, Some(&uplift), &AnalyticalErosionParams::default());
        let w_a = generate_water_network("alpine_water", &hf, &WaterNetworkParams::default());
        let w_b = generate_water_network("alpine_water", &hf, &WaterNetworkParams::default());
        assert_eq!(w_a.mesh.geometry_hash(), w_b.mesh.geometry_hash());
        assert!(w_a.report.river_cells >= 25, "expected continuous river network: {:?}", w_a.report);
        assert!(w_a.report.lake_cells >= 10, "expected alpine valley lake: {:?}", w_a.report);
        assert!(w_a.report.waterfall_cells >= 1, "expected steep rapids/waterfalls: {:?}", w_a.report);
        assert!(w_a.mesh.total_triangles() >= 100);
    }

    #[test]
    fn oracle_world_tile_2x2_seamless_zero_seam_boundary() {
        let base = WorldTileParams {
            tile_x: 0,
            tile_y: 0,
            size: 49,
            cell_size_m: 5.0,
            peak_height_m: 160.0,
            ridge_azimuth_deg: 28.0,
            erode_stages: 6,
            seed: 42,
        };
        let (t00, r00) = generate_world_tile(&base);
        let (t10, r10) = generate_world_tile(&WorldTileParams { tile_x: 1, ..base.clone() });
        let (t01, r01) = generate_world_tile(&WorldTileParams { tile_y: 1, ..base.clone() });
        let (t11, _r11) = generate_world_tile(&WorldTileParams { tile_x: 1, tile_y: 1, ..base });

        assert_eq!(r00.origin_xy_m, [0.0, 0.0]);
        assert_eq!(r10.origin_xy_m, [240.0, 0.0]);
        assert_eq!(r01.origin_xy_m, [0.0, 240.0]);

        let e0 = measure_tile_seam_error_m(&t00, &t10, true);
        let e1 = measure_tile_seam_error_m(&t01, &t11, true);
        let n0 = measure_tile_seam_error_m(&t00, &t01, false);
        let n1 = measure_tile_seam_error_m(&t10, &t11, false);
        assert_eq!(e0, 0.0, "east seam (0,0)-(1,0) must be bit-exact 0.0 m, got {e0}");
        assert_eq!(e1, 0.0, "east seam (0,1)-(1,1) must be bit-exact 0.0 m, got {e1}");
        assert_eq!(n0, 0.0, "north seam (0,0)-(0,1) must be bit-exact 0.0 m, got {n0}");
        assert_eq!(n1, 0.0, "north seam (1,0)-(1,1) must be bit-exact 0.0 m, got {n1}");

        // Shared corner across all 4 tiles must match bit-for-bit
        let c00 = t00.get(48, 48);
        let c10 = t10.get(0, 48);
        let c01 = t01.get(48, 0);
        let c11 = t11.get(0, 0);
        assert_eq!(c00, c10);
        assert_eq!(c00, c01);
        assert_eq!(c00, c11);
    }

    #[test]
    fn oracle_switchback_road_pathfinder_avoids_cliffs_and_grades_roadbed() {
        let (mut hf, uplift) = generate_uplift_ridge(&UpliftParams {
            width: 48,
            height: 48,
            cell_size_m: 5.0,
            peak_height_m: 140.0,
            ridge_azimuth_deg: 28.0,
            seed: 42,
        });
        erode_analytical(&mut hf, Some(&uplift), &AnalyticalErosionParams::default());
        let water = generate_water_network("alpine_water", &hf, &WaterNetworkParams::default());
        let road = generate_road_network(
            "alpine_road",
            &hf,
            Some(&water),
            &RoadNetworkParams {
                width_m: 4.5,
                max_grade_deg: 12.0,
                style: RoadStyle::Gravel,
                carve_earthworks: true,
                age_years: 25.0,
                ..RoadNetworkParams::default()
            },
        );
        assert!(road.report.total_length_m > 150.0, "road too short: {:?}", road.report);
        assert!(road.report.cleared_cells >= 25, "expected cleared road corridor");
        assert!(road.mesh.total_triangles() >= 60, "expected ribbon geometry");
        // Verify deterministic repeat run
        let road2 = generate_road_network(
            "alpine_road",
            &hf,
            Some(&water),
            &RoadNetworkParams {
                width_m: 4.5,
                max_grade_deg: 12.0,
                style: RoadStyle::Gravel,
                carve_earthworks: true,
                age_years: 25.0,
                ..RoadNetworkParams::default()
            },
        );
        assert_eq!(road.mesh.geometry_hash(), road2.mesh.geometry_hash());
    }

    #[test]
    fn oracle_alpine_massif_hydraulic_talus_and_cliff_snow_shedding() {
        for preset in [
            AlpinePreset::JaggedPeaks,
            AlpinePreset::VolcanicRidge,
            AlpinePreset::EmeraldCrags,
        ] {
            let p = AlpineMassifParams::for_preset(preset, 96, 42);
            let a = generate_alpine_massif(&p);
            let b = generate_alpine_massif(&p);
            assert_eq!(a.heightfield.field_hash(), b.heightfield.field_hash());
            assert!(a.erosion.max_wear_m > 0.1, "{preset:?}: expected hydraulic incision");
            assert!(a.erosion.max_talus_m > 0.05, "{preset:?}: expected thermal talus");
            assert!(lint_terrain(preset.slug(), &a.heightfield, false).is_empty());

            // Verify sheer cliffs (> 60 deg) shed snow cleanly to bare rock
            for y in 2..(a.heightfield.height - 2) {
                for x in 2..(a.heightfield.width - 2) {
                    let slope = a.heightfield.normal_at(x, y).z.clamp(-1.0, 1.0).acos().to_degrees();
                    if slope > 62.0 {
                        let s = a.snow_mask[y * a.heightfield.width + x];
                        assert!(s < 0.05, "{preset:?}: cliff slope {slope:.1}deg held snow={s:.2}");
                    }
                }
            }
        }
    }
}
