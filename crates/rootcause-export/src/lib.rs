//! Cross-engine export adapters, pure-Rust glTF 2.0 `.glb` writer, pure-Rust PNG encoder,
//! zero-GPU 4-view (`quad`) studio preview renderer, and manifest builders.

pub mod biome_world;
pub mod engine;
pub mod exr;
pub mod glb;
pub mod instancing;
#[cfg(not(target_arch = "wasm32"))]
pub mod jolteon;
pub mod lookdev;
pub mod pbr_materials;
pub mod pivot_painter;
pub mod png;
pub mod render;
pub mod shaders;
pub mod terrain_io;
pub mod terrain_pbr;
pub mod textures;
pub mod world_io;

pub use biome_world::{
    bake_biome_terrain_pbr, biome_world_eval_cameras, build_composed_biome_world,
    generate_biome_heightfield, render_biome_street_air_png, render_weather_fjord_4way_png,
    BiomeHighway, BiomeWorldParams, GeneratedBiomeWorld,
};
pub use engine::{AssetRecord, AssetSummary, EvalReport, RootcauseSession, SceneSnapshot};
pub use exr::encode_rgba32f_exr;
pub use glb::{
    export_flora_glb, export_flora_glb_animated, export_flora_glb_with_terrain_pbr, GlbMetadata,
};
pub use instancing::{
    decode_rcsi_instances, encode_rcsi_instances, render_smart_impostor_comparison_png,
    RcsiInstanceRecord, RCSI_HEADER_BYTES, RCSI_MAGIC, RCSI_RECORD_BYTES, RCSI_VERSION,
    SMART_IMPOSTOR_GLSL, SMART_IMPOSTOR_HLSL, SMART_IMPOSTOR_MSL, SMART_IMPOSTOR_WGSL,
};
#[cfg(not(target_arch = "wasm32"))]
pub use jolteon::{
    build_biome_world_jolt_script, discover_jolteon_bin, render_glb_with_jolteon,
    render_jolt_scene_with_jolteon, JolteonRenderOptions, JolteonRenderReport,
};
pub use lookdev::{render_lookdev_6frame_sheet, LookdevAuditReport, LookdevFrameMetric};
pub use pbr_materials::{
    height_lerp_pbr, tint_pbr_albedo, PbrMaterialLibrary, PbrMaterialOrigin, PbrMaterialSet,
    PbrMaterialSlot, PbrSample, PbrSlotInfo,
};
pub use pivot_painter::{
    assign_pivot_painter_uv2, bake_pivot_painter_2, PivotPainter2Bundle, PivotPainter2Metadata,
    Pp2BoneEntry,
};
pub use png::{decode_png, encode_rgb_png, encode_rgba_png};
pub use render::{render_quad_studio_png, render_single_view_rgba, render_wind_contact_sheet_png};
pub use shaders::{
    impostor_shader_for_target, sky_shader_for_target, GODOT4_SKY_GDSHADER, THREEJS_SKY_GLSL,
};
pub use terrain_io::{
    export_heightfield_exr, export_terrain_rrim_png, export_terrain_splat_png,
    render_terrain_diagnostic_png,
};
pub use terrain_pbr::{bake_alpine_terrain_pbr, PrebakedTerrainPbr};
pub use world_io::{
    render_ecosystem_map_png, render_neural_clouds_png, render_snow_diagnostic_png,
    render_water_diagnostic_png,
};

use rootcause_core::{EngineTarget, FloraMesh, RootcauseManifest};
use rootcause_impostor::{
    audit_smart_impostor_silhouette_iou, bake_hemi_octahedral_impostor, bake_smart_impostor_aabb,
    build_impostor_manifest, build_impostor_proxy_mesh, build_smart_impostor_box_mesh,
    build_smart_impostor_manifest, fit_impostor_proxies, lint_impostor, ImpostorBakeConfig,
    ImpostorKitManifest, SmartImposterManifest,
};
use rootcause_physics::SkinRig;

/// Complete encoded impostor export bundle ready to write to disk or return over WASM/MCP.
#[derive(Debug, Clone)]
pub struct ExportedImpostorBundle {
    pub manifest: ImpostorKitManifest,
    pub albedo_png: Vec<u8>,
    pub normal_png: Vec<u8>,
    pub depth_vis_png: Vec<u8>,
    pub proxy_glb: Vec<u8>,
    /// Packed `6 × 896` `RGBA8UI` Tangram 6+1 conservative cutout LUT (`21,504` bytes, 24 B/row).
    pub tangram_lut_bin: Vec<u8>,
    pub shader_filename: String,
    pub shader_source: String,
    pub lint_issues: Vec<rootcause_core::LintIssue>,
}

/// Bake and package a complete cross-engine hemi-octahedral impostor bundle from a canonical `FloraMesh`.
pub fn export_impostor_bundle(
    mesh: &FloraMesh,
    asset_stem: &str,
    species: &str,
    seed: u64,
    age: f32,
    season: &str,
    config: &ImpostorBakeConfig,
    target: EngineTarget,
) -> ExportedImpostorBundle {
    let bake = bake_hemi_octahedral_impostor(mesh, config);
    let proxies = fit_impostor_proxies(&bake);
    let proxy_mesh = build_impostor_proxy_mesh(&bake, &proxies, config.proxy);
    let mut lint_issues = lint_impostor(asset_stem, &bake);
    if proxies.tangram.report.clipped_pixels > 0 || proxies.tangram.report.far1_clipped_pixels > 0 {
        lint_issues.push(rootcause_core::LintIssue {
            code: "TANGRAM_CLIP".to_string(),
            severity: rootcause_core::LintSeverity::Error,
            asset: asset_stem.to_string(),
            message: format!(
                "Tangram 6+1 holdout detected clipped spans: tangram6={} far1={}",
                proxies.tangram.report.clipped_pixels,
                proxies.tangram.report.far1_clipped_pixels
            ),
        });
    }
    let (shader_name, shader_src) = impostor_shader_for_target(target);
    let manifest = build_impostor_manifest(asset_stem, &bake, &proxies, shader_name);

    let albedo_png = encode_rgba_png(
        bake.albedo_atlas.width,
        bake.albedo_atlas.height,
        &bake.albedo_atlas.rgba,
    );
    let normal_png = encode_rgba_png(
        bake.normal_atlas.width,
        bake.normal_atlas.height,
        &bake.normal_atlas.rgba,
    );
    let depth_vis_png = encode_rgba_png(
        bake.depth_vis_atlas.width,
        bake.depth_vis_atlas.height,
        &bake.depth_vis_atlas.rgba,
    );

    let empty_skin = SkinRig {
        joints: Vec::new(),
        segment_to_joint: Vec::new(),
    };
    let meta = GlbMetadata {
        name: format!("{asset_stem}_imp_proxy"),
        species: species.to_string(),
        seed,
        age,
        season: season.to_string(),
        lint_clean: lint_issues.is_empty(),
        pbr_tex_res: 0,
    };
    let proxy_glb = export_flora_glb(&proxy_mesh, &empty_skin, None, &meta);

    ExportedImpostorBundle {
        manifest,
        albedo_png,
        normal_png,
        depth_vis_png,
        proxy_glb,
        tangram_lut_bin: proxies.tangram.lut_rgba8ui,
        shader_filename: shader_name.to_string(),
        shader_source: shader_src.to_string(),
        lint_issues,
    }
}

/// Complete encoded SmartImposter 1-Box AABB stand-in export bundle (primary + shadow raymarch).
#[derive(Debug, Clone)]
pub struct ExportedSmartImposterBundle {
    pub manifest: SmartImposterManifest,
    pub albedo_cov_png: Vec<u8>,
    pub normal_trans_png: Vec<u8>,
    pub depth_thick_sky_snow_png: Vec<u8>,
    pub proxy_box_glb: Vec<u8>,
    pub comparison_png: Vec<u8>,
}

/// Bake and package a complete SmartImposter 1-Box AABB stand-in bundle from a canonical `FloraMesh`.
pub fn export_smart_impostor_bundle(
    mesh: &FloraMesh,
    asset_stem: &str,
    species: &str,
    seed: u64,
    age: f32,
    season: &str,
    grid_side: u32,
    cell_px: u32,
) -> ExportedSmartImposterBundle {
    let bake = bake_smart_impostor_aabb(mesh, grid_side, cell_px);
    let iou = audit_smart_impostor_silhouette_iou(mesh, &bake, 64);
    let manifest = build_smart_impostor_manifest(asset_stem, &bake, iou);
    let box_mesh = build_smart_impostor_box_mesh(asset_stem, &bake);
    let comparison_png = render_smart_impostor_comparison_png(mesh, &bake, 256, 0.0);

    let albedo_cov_png = encode_rgba_png(
        bake.albedo_cov.width,
        bake.albedo_cov.height,
        &bake.albedo_cov.rgba,
    );
    let normal_trans_png = encode_rgba_png(
        bake.normal_trans.width,
        bake.normal_trans.height,
        &bake.normal_trans.rgba,
    );
    let depth_thick_sky_snow_png = encode_rgba_png(
        bake.depth_thick_sky_snow.width,
        bake.depth_thick_sky_snow.height,
        &bake.depth_thick_sky_snow.rgba,
    );

    let empty_skin = SkinRig {
        joints: Vec::new(),
        segment_to_joint: Vec::new(),
    };
    let meta = GlbMetadata {
        name: format!("{asset_stem}_smart_aabb"),
        species: species.to_string(),
        seed,
        age,
        season: season.to_string(),
        lint_clean: bake.clipped_vertices == 0,
        pbr_tex_res: 0,
    };
    let proxy_box_glb = export_flora_glb(&box_mesh, &empty_skin, None, &meta);

    ExportedSmartImposterBundle {
        manifest,
        albedo_cov_png,
        normal_trans_png,
        depth_thick_sky_snow_png,
        proxy_box_glb,
        comparison_png,
    }
}

/// Serialize a canonical manifest for the requested target engine.
pub fn render_manifest_json(seed: u64, target: EngineTarget, assets: Vec<String>) -> String {
    let mut manifest = RootcauseManifest::new(seed, target);
    manifest.assets = assets;
    serde_json::to_string_pretty(&manifest).expect("manifest serialization is infallible")
}

#[cfg(test)]
mod tests {
    use super::*;
    use rootcause_flora::{generate_flora, SpeciesPreset, TreeParams};
    use rootcause_physics::{build_biomech_rig, build_skin_rig, lint_skeleton};

    #[test]
    fn annual_tree_is_opt_in_and_recording_is_optional() {
        let mut session = RootcauseSession::new();
        let report = session.eval_script(r#"
            a = tree("silver_birch")
            b = tree("silver_birch", growth="preset")
            c = tree("silver_birch", growth="annual", years=5, record=true)
            d = grow_tree("silver_birch", years=5)
        "#).unwrap();
        let hashes: Vec<_> = report.changed.iter().map(|a| &a.geometry_hash).collect();
        assert_eq!(hashes[0], hashes[1]);
        assert_eq!(hashes[2], hashes[3]);
        assert_ne!(hashes[0], hashes[2]);
        assert_eq!(session.inspect(Some("c"), "growth/0").unwrap()["frame"]["branches"].as_array().unwrap().len(), 1);
        assert!(session.inspect(Some("c"), "growth/6").is_err());
        assert!(session.inspect(Some("d"), "growth").is_err());
        for invalid in [
            r#"a = grow_tree("banana")"#,
            r#"a = grow_tree("silver_birch", years=60.5)"#,
            r#"a = tree("silver_birch", growth="annual", years=-1)"#,
        ] {
            assert!(session.eval_script(invalid).is_err());
        }
    }

    #[test]
    fn glb_export_is_deterministic_valid_gltf2_with_skinning() {
        for species in [
            SpeciesPreset::ScotsPine,
            SpeciesPreset::EuropeanBeech,
            SpeciesPreset::Banana,
        ] {
            let params = TreeParams::preset(species, 42);
            let flora = generate_flora(&params);
            let rig = build_biomech_rig(&flora.skeleton);
            let skin = build_skin_rig(&flora.skeleton, 128);
            let lint = lint_skeleton(species.slug(), &flora.skeleton, 4.0);
            let meta = GlbMetadata {
                name: species.slug().to_string(),
                species: species.slug().to_string(),
                seed: 42,
                age: params.age,
                season: "summer".to_string(),
                lint_clean: lint.is_empty(),
                pbr_tex_res: 0,
            };

            let a = export_flora_glb(&flora.mesh, &skin, Some(&rig), &meta);
            let b = export_flora_glb(&flora.mesh, &skin, Some(&rig), &meta);
            assert_eq!(a, b, "{species:?} GLB bytes must be bit-identical for same seed");

            // Validate GLB binary header & chunk alignment
            assert_eq!(u32::from_le_bytes(a[0..4].try_into().unwrap()), 0x4654_6C67);
            assert_eq!(u32::from_le_bytes(a[4..8].try_into().unwrap()), 2);
            assert_eq!(u32::from_le_bytes(a[8..12].try_into().unwrap()) as usize, a.len());

            let json_len = u32::from_le_bytes(a[12..16].try_into().unwrap()) as usize;
            assert_eq!(json_len % 4, 0);
            assert_eq!(u32::from_le_bytes(a[16..20].try_into().unwrap()), 0x4E4F_534A);

            let parsed: serde_json::Value =
                serde_json::from_slice(&a[20..20 + json_len]).expect("valid glTF 2.0 JSON");
            assert_eq!(parsed["asset"]["version"], "2.0");
            assert!(parsed["skins"].as_array().unwrap().len() == 1);
            assert!(parsed["nodes"].as_array().unwrap().len() >= 3);
            assert!(parsed["meshes"][0]["primitives"].as_array().unwrap().len() >= 2);
        }
    }

    #[test]
    fn quad_studio_png_renders_valid_non_empty_png() {
        let params = TreeParams::preset(SpeciesPreset::ScotsPine, 42);
        let flora = generate_flora(&params);
        let png = render_quad_studio_png(&flora.mesh, "SCOTS_PINE SEED=42", 512);
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(png.len() > 2048);
    }

    #[test]
    fn physical_sky_export_roundtrips_for_ue5_godot4_and_threejs() {
        let mut session = RootcauseSession::new();
        session
            .eval_script(
                r#"
                seed(42);
                target("unreal5");
                coast = biome_world(
                    biome="15_coastal_headland",
                    weather="fair",
                    sun_elev=-2.3,
                    sun_az=200.0,
                    haze=1.5,
                    cloud_cover=0.35,
                    mid_cover=0.25,
                    high_cover=0.40,
                    time_s=120.0,
                    size=49,
                    tex_res=128
                )
                "#,
            )
            .expect("eval biome_world");

        let inspected = session.inspect(Some("coast"), "sky").expect("inspect sky");
        assert_eq!(inspected["target"], "unreal5");
        assert!((inspected["sun"]["elevation_deg"].as_f64().unwrap() - (-2.3)).abs() < 1e-3);
        assert_eq!(inspected["clouds"]["layers"].as_array().unwrap().len(), 3);

        for target in [EngineTarget::Unreal5, EngineTarget::Godot4, EngineTarget::ThreeJs] {
            let bytes = session
                .export_asset_bytes("coast", "sky_json", Some(target))
                .expect("export sky_json");
            let parsed: rootcause_atmo::PhysicalSkyExport =
                serde_json::from_slice(&bytes).expect("valid PhysicalSkyExport JSON");
            assert_eq!(parsed.target, target);
            assert!((parsed.time_s - 120.0).abs() < 1e-4);
            assert!((parsed.atmosphere.haze - 1.5).abs() < 1e-4);
            assert!((parsed.atmosphere.bottom_radius_km - 6360.0).abs() < 1e-3);
            assert_eq!(parsed.clouds.layers.len(), 3);
        }

        // Verify disk export writes `{name}_sky.json` + engine shader where applicable
        let tmp_dir = std::env::temp_dir().join("rootcause_step7_sky_export_test");
        let _ = std::fs::remove_dir_all(&tmp_dir);

        let ue5_files = session
            .export_asset_to_dir(
                "coast",
                &tmp_dir.join("ue5"),
                Some(EngineTarget::Unreal5),
                &["sky".to_string(), "manifest".to_string()],
            )
            .expect("ue5 sky export");
        assert!(ue5_files.iter().any(|p| p.ends_with("coast_sky.json")));
        assert!(ue5_files.iter().any(|p| p.ends_with("rootcause_manifest.json")));

        let godot_files = session
            .export_asset_to_dir(
                "coast",
                &tmp_dir.join("godot4"),
                Some(EngineTarget::Godot4),
                &["sky".to_string(), "manifest".to_string()],
            )
            .expect("godot4 sky export");
        assert!(godot_files.iter().any(|p| p.ends_with("coast_sky.json")));
        assert!(godot_files.iter().any(|p| p.ends_with("godot4_sky.gdshader")));

        let three_files = session
            .export_asset_to_dir(
                "coast",
                &tmp_dir.join("threejs"),
                Some(EngineTarget::ThreeJs),
                &["sky".to_string(), "manifest".to_string()],
            )
            .expect("threejs sky export");
        assert!(three_files.iter().any(|p| p.ends_with("coast_sky.json")));
        assert!(three_files.iter().any(|p| p.ends_with("threejs_sky.glsl")));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
