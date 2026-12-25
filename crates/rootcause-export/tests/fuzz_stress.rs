//! Comprehensive fuzzing, property-based stress testing, and adversarial validation suite
//! across `rootcause-core`, `rootcause-flora`, `rootcause-physics`, `rootcause-impostor`, and `rootcause-export`.

use glam::Vec3;
use rootcause_core::{audit_manifold, DeterministicRng, EngineTarget, FloraMesh, Vertex};
use rootcause_export::{
    bake_pivot_painter_2, encode_rgb_png, encode_rgba_png, export_flora_glb,
    export_flora_glb_animated, export_impostor_bundle, impostor_shader_for_target,
    render_quad_studio_png, render_wind_contact_sheet_png, GlbMetadata,
};
use rootcause_flora::{
    beech_target_mean_rgb, generate_beech_spray_texture, generate_flora, generate_leaf3d,
    measure_opaque_mean_rgb, rasterize_superformula_leaf_texture, BlueprintGuide,
    BotanicalSkeleton, BranchGuide, BranchSegment, CanopyLobe, DualViewBlueprint, ForestStratum,
    LeafMargin, LeafMode, LeafPreset, OrthoMask, Season, SpeciesPreset, SuperformulaParams,
    TreeParams,
};
use rootcause_impostor::{
    pack_strips8, unpack_strips8, ImpostorBakeConfig, ImpostorProxyKind,
};
use rootcause_physics::{
    build_biomech_rig, build_skin_rig, deform_mesh_for_frame, generate_habel_wind_texture,
    lint_skeleton, sample_contact_sheet_indices, simulate_quigley_wind, verify_static_equilibrium,
    WindParams,
};
use serde_json::Value;

fn assert_mesh_invariants(mesh: &FloraMesh, skin_joint_count: usize, ctx: &str) {
    assert!(!mesh.primitives.is_empty(), "{ctx}: mesh has no primitives");
    let mut remapped = mesh.clone();
    // Validate raw vertex invariants before & after joint bounds check
    for prim in &mut remapped.primitives {
        assert_eq!(
            prim.indices.len() % 3,
            0,
            "{ctx}/{}: index count not multiple of 3",
            prim.name
        );
        assert!(
            prim.material_index < mesh.materials.len(),
            "{ctx}/{}: material_index out of bounds",
            prim.name
        );
        for (vi, v) in prim.vertices.iter().enumerate() {
            for &x in &v.position {
                assert!(x.is_finite(), "{ctx}/{}: non-finite position at v{vi}", prim.name);
            }
            for &x in &v.normal {
                assert!(x.is_finite(), "{ctx}/{}: non-finite normal at v{vi}", prim.name);
            }
            for &x in &v.uv {
                assert!(x.is_finite(), "{ctx}/{}: non-finite uv at v{vi}", prim.name);
            }
            for &x in &v.color {
                assert!(
                    x.is_finite() && (0.0..=2.0).contains(&x),
                    "{ctx}/{}: bad color {x} at v{vi}",
                    prim.name
                );
            }
            let wsum: f32 = v.weights.iter().sum();
            assert!(
                (wsum - 1.0).abs() < 1e-3,
                "{ctx}/{}: weights sum={wsum} != 1 at v{vi}",
                prim.name
            );
            for &w in &v.weights {
                assert!(w.is_finite() && w >= 0.0, "{ctx}/{}: negative/NaN weight", prim.name);
            }
        }
        let vlen = prim.vertices.len() as u32;
        for &idx in &prim.indices {
            assert!(
                idx < vlen,
                "{ctx}/{}: index {idx} >= vlen {vlen}",
                prim.name
            );
        }
    }
    assert!(skin_joint_count > 0 && skin_joint_count <= 128, "{ctx}: bad joint count");
}

fn assert_glb_structural_integrity(glb: &[u8], expected_joints: usize, ctx: &str) {
    assert!(glb.len() >= 28, "{ctx}: GLB too short");
    assert_eq!(u32::from_le_bytes(glb[0..4].try_into().unwrap()), 0x4654_6C67, "{ctx}: magic");
    assert_eq!(u32::from_le_bytes(glb[4..8].try_into().unwrap()), 2, "{ctx}: version");
    assert_eq!(u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize, glb.len(), "{ctx}: total len");

    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    assert_eq!(json_len % 4, 0, "{ctx}: JSON chunk unaligned");
    assert_eq!(u32::from_le_bytes(glb[16..20].try_into().unwrap()), 0x4E4F_534A, "{ctx}: JSON tag");
    let json_slice = &glb[20..20 + json_len];
    let doc: Value = serde_json::from_slice(json_slice).expect("valid glTF JSON");

    let bin_hdr = 20 + json_len;
    let bin_len = u32::from_le_bytes(glb[bin_hdr..bin_hdr + 4].try_into().unwrap()) as usize;
    assert_eq!(bin_len % 4, 0, "{ctx}: BIN chunk unaligned");
    assert_eq!(
        u32::from_le_bytes(glb[bin_hdr + 4..bin_hdr + 8].try_into().unwrap()),
        0x004E_4942,
        "{ctx}: BIN tag"
    );
    assert_eq!(bin_hdr + 8 + bin_len, glb.len(), "{ctx}: BIN size mismatch");
    let bin_slice = &glb[bin_hdr + 8..];

    let views = doc["bufferViews"].as_array().expect("bufferViews");
    for (i, bv) in views.iter().enumerate() {
        let off = bv["byteOffset"].as_u64().unwrap() as usize;
        let len = bv["byteLength"].as_u64().unwrap() as usize;
        assert!(
            off + len <= bin_len,
            "{ctx}: bufferView {i} ({off}+{len}) exceeds BIN ({bin_len})"
        );
    }

    let accessors = doc["accessors"].as_array().expect("accessors");
    for (i, acc) in accessors.iter().enumerate() {
        let bv_idx = acc["bufferView"].as_u64().unwrap() as usize;
        let bv_len = views[bv_idx]["byteLength"].as_u64().unwrap() as usize;
        let bv_off = views[bv_idx]["byteOffset"].as_u64().unwrap() as usize;
        let count = acc["count"].as_u64().unwrap() as usize;
        let comp = acc["componentType"].as_u64().unwrap();
        let comp_bytes = match comp {
            5123 => 2usize,
            5125 | 5126 => 4usize,
            _ => panic!("{ctx}: unexpected componentType {comp}"),
        };
        let elems = match acc["type"].as_str().unwrap() {
            "SCALAR" => 1usize,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            other => panic!("{ctx}: unexpected type {other}"),
        };
        assert_eq!(
            count * comp_bytes * elems,
            bv_len,
            "{ctx}: accessor {i} byte length mismatch"
        );
        // Verify float accessors contain zero NaNs/Infs
        if comp == 5126 {
            let slice = &bin_slice[bv_off..bv_off + bv_len];
            for chunk in slice.chunks_exact(4) {
                let f = f32::from_le_bytes(chunk.try_into().unwrap());
                assert!(f.is_finite(), "{ctx}: accessor {i} has non-finite float");
            }
        }
        // Verify JOINTS_0 indices strictly < expected_joints
        if comp == 5123 && elems == 4 {
            let slice = &bin_slice[bv_off..bv_off + bv_len];
            for chunk in slice.chunks_exact(2) {
                let j = u16::from_le_bytes(chunk.try_into().unwrap()) as usize;
                assert!(
                    j < expected_joints,
                    "{ctx}: JOINTS_0 value {j} >= skin joints {expected_joints}"
                );
            }
        }
    }

    // Verify skin joints & IBM count match
    let skins = doc["skins"].as_array().expect("skins");
    assert_eq!(skins.len(), 1, "{ctx}: expected 1 skin");
    let skin_joints = skins[0]["joints"].as_array().unwrap().len();
    assert_eq!(skin_joints, expected_joints, "{ctx}: skin joints mismatch");
    let ibm_acc = skins[0]["inverseBindMatrices"].as_u64().unwrap() as usize;
    assert_eq!(
        accessors[ibm_acc]["count"].as_u64().unwrap() as usize,
        expected_joints,
        "{ctx}: IBM count mismatch"
    );

    // Verify any embedded PNG images have valid PNG header + IEND
    if let Some(images) = doc["images"].as_array() {
        for (i, img) in images.iter().enumerate() {
            let bv_idx = img["bufferView"].as_u64().unwrap() as usize;
            let off = views[bv_idx]["byteOffset"].as_u64().unwrap() as usize;
            let len = views[bv_idx]["byteLength"].as_u64().unwrap() as usize;
            let png = &bin_slice[off..off + len];
            assert_eq!(
                &png[0..8],
                &[137, 80, 78, 71, 13, 10, 26, 10],
                "{ctx}: embedded image {i} bad PNG signature"
            );
            assert_eq!(
                &png[png.len() - 8..png.len() - 4],
                b"IEND",
                "{ctx}: embedded image {i} missing IEND"
            );
        }
    }
}

#[test]
fn fuzz_200_randomized_trees_across_all_species_ages_strata_seasons_and_heights() {
    let mut rng = DeterministicRng::new(0xF022_7E57_2026);
    let species_all = [
        SpeciesPreset::ScotsPine,
        SpeciesPreset::EuropeanBeech,
        SpeciesPreset::Banana,
    ];
    let seasons_all = [Season::Spring, Season::Summer, Season::Autumn, Season::Winter];
    let strata_all = [ForestStratum::Tall, ForestStratum::Mid, ForestStratum::Low];

    // Edge-case seeds first, then 195 fuzzed combinations = 200+ total cases
    let edge_seeds = [0u64, 1, 42, 1337, u64::MAX];

    for case_idx in 0..210usize {
        let species = species_all[case_idx % 3];
        let seed = if case_idx < edge_seeds.len() * 3 {
            edge_seeds[case_idx / 3]
        } else {
            rng.next_u64()
        };
        let age = match case_idx % 11 {
            0 => 0.0, // clamped internally to 0.05
            1 => 0.05,
            2 => 0.15,
            3 => 0.45,
            4 => 0.50,
            5 => 0.85,
            6 => 1.0,
            7 => 1.5, // clamped internally to 1.0
            _ => rng.range_f32(0.05, 1.0),
        };
        let season = seasons_all[rng.range_usize(0, 3)];
        let stratum = strata_all[rng.range_usize(0, 2)];
        let height_m = if case_idx % 5 == 0 {
            let h = match species {
                SpeciesPreset::Banana => rng.range_f32(0.6, 5.5),
                _ => rng.range_f32(1.8, 26.0),
            };
            Some(h)
        } else {
            None
        };

        let ctx = format!(
            "case={case_idx} species={species:?} seed={seed} age={age:.3} season={season:?} stratum={stratum:?} h={height_m:?}"
        );
        let params = TreeParams {
            species,
            seed,
            age,
            season,
            stratum,
            leaf_mode: LeafMode::SprayCard,
            height_m,
            blueprint: None,
            dual_view: None,
            snow_load: 0.0,
            scots_pine_habit: None,
        };

        let flora = generate_flora(&params);
        let rig = build_biomech_rig(&flora.skeleton);
        let skin = build_skin_rig(&flora.skeleton, 128);
        let issues = lint_skeleton(species.slug(), &flora.skeleton, 4.0);

        // 1. Clean wood manifold (NM=0, B=0, zero winding conflicts, zero degenerate tris)
        assert!(
            flora.wood_manifold.is_watertight(),
            "{ctx}: wood manifold failed: {:?}",
            flora.wood_manifold
        );

        // 2. Zero deterministic lint issues (McMahon >= 4.0, connected graph, grounded root)
        assert!(
            issues.is_empty(),
            "{ctx}: lint failed with {} issues: {:?}",
            issues.len(),
            issues
        );

        // 3. Mesh & vertex finiteness / weight invariants
        assert_mesh_invariants(&flora.mesh, skin.joints.len(), &ctx);

        // 4. Biomech rig finiteness + Hsu sag-free static equilibrium < 1e-3 m
        assert!(rig.total_mass_kg.is_finite() && rig.total_mass_kg > 0.0, "{ctx}: bad mass");
        assert!(rig.min_buckling_safety >= 4.0, "{ctx}: safety={}", rig.min_buckling_safety);
        let eq = verify_static_equilibrium(&rig, &flora.skeleton);
        assert!(
            eq.settled_max_error_m.is_finite() && eq.settled_max_error_m < 1e-3,
            "{ctx}: Hsu settled error {:.6}m >= 1e-3m (unpreloaded={:.4}m)",
            eq.settled_max_error_m,
            eq.unpreloaded_max_sag_m
        );

        // 5. Full GLB validation & bit-identical determinism on every 5th case (42 full GLBs!)
        if case_idx % 5 == 0 {
            let meta = GlbMetadata {
                name: format!("fuzz_{case_idx}"),
                species: species.slug().to_string(),
                seed,
                age,
                season: format!("{season:?}").to_lowercase(),
                lint_clean: true,
                pbr_tex_res: 0,
            };
            let glb_a = export_flora_glb(&flora.mesh, &skin, Some(&rig), &meta);
            assert_glb_structural_integrity(&glb_a, skin.joints.len(), &ctx);

            let flora_b = generate_flora(&params);
            assert_eq!(
                flora.mesh.geometry_hash(),
                flora_b.mesh.geometry_hash(),
                "{ctx}: non-deterministic geometry hash"
            );
            let skin_b = build_skin_rig(&flora_b.skeleton, 128);
            let rig_b = build_biomech_rig(&flora_b.skeleton);
            let glb_b = export_flora_glb(&flora_b.mesh, &skin_b, Some(&rig_b), &meta);
            assert_eq!(glb_a, glb_b, "{ctx}: non-deterministic GLB bytes");
        }

        // 6. Quad studio renderer smoke test on every 15th case (14 full renders across all species!)
        if case_idx % 15 == 0 {
            let png = render_quad_studio_png(&flora.mesh, &format!("FUZZ {case_idx}"), 256);
            assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10], "{ctx}: bad PNG");
            assert!(png.len() > 1000, "{ctx}: unexpectedly tiny PNG");
        }
    }
}

#[test]
fn fuzz_scots_pine_blueprint_guidance_edge_cases() {
    let mut rng = DeterministicRng::new(0xB10E_9217);
    let blueprints = [
        // Empty blueprint falls back cleanly
        BlueprintGuide::default(),
        // Single-point degenerate guide ignored cleanly
        BlueprintGuide {
            primary_branches: vec![BranchGuide {
                points: vec![Vec3::new(0.0, 0.0, 5.0)],
                radius_scale: 1.0,
            }],
            canopy_lobes: vec![],
        },
        // Explicit multi-limb + canopy lobes
        BlueprintGuide {
            primary_branches: vec![
                BranchGuide {
                    points: vec![Vec3::new(0.0, 0.0, 7.0), Vec3::new(4.2, 1.0, 7.6)],
                    radius_scale: 1.0,
                },
                BranchGuide {
                    points: vec![Vec3::new(0.0, 0.0, 9.0), Vec3::new(-3.8, -1.5, 9.8)],
                    radius_scale: 1.0,
                },
                BranchGuide {
                    points: vec![Vec3::new(0.0, 0.0, 11.0), Vec3::new(1.5, -3.5, 11.8)],
                    radius_scale: 0.9,
                },
            ],
            canopy_lobes: vec![
                CanopyLobe {
                    center: Vec3::new(3.5, 1.0, 8.0),
                    radii: Vec3::new(3.0, 2.5, 2.0),
                },
                CanopyLobe {
                    center: Vec3::new(-3.2, -1.2, 10.0),
                    radii: Vec3::new(3.0, 2.5, 2.0),
                },
            ],
        },
        // Tiny restrictive lobe that prunes all secondary limbs (must still be valid & watertight!)
        BlueprintGuide {
            primary_branches: vec![BranchGuide {
                points: vec![Vec3::new(0.0, 0.0, 6.0), Vec3::new(2.0, 0.0, 6.5)],
                radius_scale: 1.0,
            }],
            canopy_lobes: vec![CanopyLobe {
                center: Vec3::new(100.0, 100.0, 100.0),
                radii: Vec3::splat(0.1),
            }],
        },
    ];

    for (idx, bp) in blueprints.iter().enumerate() {
        let params = TreeParams {
            species: SpeciesPreset::ScotsPine,
            seed: rng.next_u64(),
            age: rng.range_f32(0.3, 1.0),
            season: Season::Summer,
            stratum: ForestStratum::Tall,
            leaf_mode: LeafMode::SprayCard,
            height_m: None,
            blueprint: Some(bp.clone()),
            dual_view: None,
            snow_load: 0.0,
            scots_pine_habit: None,
        };
        let flora = generate_flora(&params);
        assert!(flora.wood_manifold.is_watertight(), "bp {idx} not watertight");
        let issues = lint_skeleton("bp_pine", &flora.skeleton, 4.0);
        assert!(issues.is_empty(), "bp {idx} lint failed: {issues:?}");
        let skin = build_skin_rig(&flora.skeleton, 128);
        assert_mesh_invariants(&flora.mesh, skin.joints.len(), &format!("bp_{idx}"));
    }
}

#[test]
fn adversarial_lint_catches_floating_disconnected_cyclic_and_buckling_trees() {
    // 1. Floating trunk (ROOT_FLOAT)
    let floating = BotanicalSkeleton {
        species: SpeciesPreset::ScotsPine,
        age: 0.8,
        season: Season::Summer,
        segments: vec![BranchSegment {
            id: 0,
            parent: None,
            order: 0,
            start: Vec3::new(0.0, 0.0, 0.50),
            end: Vec3::new(0.0, 0.0, 2.0),
            r_base: 0.25,
            r_tip: 0.20,
            is_petiole: false,
            foliage_mass_kg: 0.0,
        }],
    };
    let issues = lint_skeleton("floating", &floating, 4.0);
    assert!(issues.iter().any(|i| i.code == "ROOT_FLOAT"), "missed ROOT_FLOAT: {issues:?}");

    // 2. Disconnected / detached branch (DISCONNECTED_SUBTREE)
    let detached = BotanicalSkeleton {
        species: SpeciesPreset::EuropeanBeech,
        age: 0.8,
        season: Season::Summer,
        segments: vec![
            BranchSegment {
                id: 0,
                parent: None,
                order: 0,
                start: Vec3::ZERO,
                end: Vec3::new(0.0, 0.0, 2.0),
                r_base: 0.25,
                r_tip: 0.20,
                is_petiole: false,
                foliage_mass_kg: 0.0,
            },
            BranchSegment {
                id: 1,
                parent: Some(0),
                order: 1,
                start: Vec3::new(3.0, 0.0, 2.0), // detached 3m away!
                end: Vec3::new(4.0, 0.0, 2.5),
                r_base: 0.10,
                r_tip: 0.06,
                is_petiole: false,
                foliage_mass_kg: 0.0,
            },
        ],
    };
    let issues = lint_skeleton("detached", &detached, 4.0);
    assert!(
        issues.iter().any(|i| i.code == "DISCONNECTED_SUBTREE"),
        "missed DISCONNECTED_SUBTREE: {issues:?}"
    );

    // 3. Noodle branch violating McMahon buckling safety (BUCKLING_MARGIN)
    let noodle = BotanicalSkeleton {
        species: SpeciesPreset::ScotsPine,
        age: 0.8,
        season: Season::Summer,
        segments: vec![BranchSegment {
            id: 0,
            parent: None,
            order: 0,
            start: Vec3::ZERO,
            end: Vec3::new(0.0, 0.0, 12.0), // 12m tall
            r_base: 0.02,                   // 4cm diameter -> guaranteed Euler buckling!
            r_tip: 0.01,
            is_petiole: false,
            foliage_mass_kg: 0.0,
        }],
    };
    let issues = lint_skeleton("noodle", &noodle, 4.0);
    assert!(
        issues.iter().any(|i| i.code == "BUCKLING_MARGIN"),
        "missed BUCKLING_MARGIN: {issues:?}"
    );

    // 4. Cyclic parent graph (DISCONNECTED_SUBTREE)
    let cyclic = BotanicalSkeleton {
        species: SpeciesPreset::Banana,
        age: 0.5,
        season: Season::Summer,
        segments: vec![
            BranchSegment {
                id: 0,
                parent: Some(1),
                order: 0,
                start: Vec3::ZERO,
                end: Vec3::new(0.0, 0.0, 1.0),
                r_base: 0.15,
                r_tip: 0.12,
                is_petiole: false,
                foliage_mass_kg: 0.0,
            },
            BranchSegment {
                id: 1,
                parent: Some(0),
                order: 0,
                start: Vec3::new(0.0, 0.0, 1.0),
                end: Vec3::new(0.0, 0.0, 2.0),
                r_base: 0.12,
                r_tip: 0.10,
                is_petiole: false,
                foliage_mass_kg: 0.0,
            },
        ],
    };
    let issues = lint_skeleton("cyclic", &cyclic, 4.0);
    assert!(
        issues.iter().any(|i| i.code == "DISCONNECTED_SUBTREE"),
        "missed cyclic DISCONNECTED_SUBTREE: {issues:?}"
    );
}

#[test]
fn adversarial_manifold_audit_catches_non_manifold_open_and_degenerate_meshes() {
    let mk = |p: Vec3| Vertex::new(p, Vec3::Z, [0.0, 0.0], [1.0; 4], [0; 4], [1.0, 0.0, 0.0, 0.0]);
    let verts = vec![
        mk(Vec3::new(0.0, 0.0, 0.0)),
        mk(Vec3::new(1.0, 0.0, 0.0)),
        mk(Vec3::new(0.0, 1.0, 0.0)),
        mk(Vec3::new(0.0, 0.0, 1.0)),
        mk(Vec3::new(0.0, -1.0, 0.0)),
    ];
    // 3 triangles sharing edge (0, 1) -> non_manifold_edges >= 1
    let nm_indices = [0, 1, 2, 0, 1, 3, 0, 1, 4];
    let rep = audit_manifold(&verts, &nm_indices);
    assert!(rep.non_manifold_edges >= 1, "missed non-manifold edge: {rep:?}");
    assert!(rep.winding_conflicts >= 1, "missed winding conflict: {rep:?}");
    assert!(!rep.is_clean_manifold());

    // Single triangle -> 3 boundary edges
    let open = audit_manifold(&verts, &[0, 1, 2]);
    assert_eq!(open.boundary_edges, 3);
    assert!(!open.is_watertight());

    // Degenerate zero-area triangle
    let degen = audit_manifold(&verts, &[0, 1, 1]);
    assert_eq!(degen.degenerate_triangles, 1);
    assert!(!degen.is_clean_manifold());
}

#[test]
fn fuzz_png_encoder_dimensions_and_patterns() {
    let mut rng = DeterministicRng::new(0x9A6_F022);
    let dims = [(1u32, 1u32), (17, 23), (64, 64), (127, 65), (259, 131)];
    for &(w, h) in &dims {
        // Uniform
        let uniform = vec![42u8; (w * h * 3) as usize];
        let p1 = encode_rgb_png(w, h, &uniform);
        assert_eq!(&p1[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // High-entropy random RGBA
        let mut noisy = vec![0u8; (w * h * 4) as usize];
        for b in &mut noisy {
            *b = (rng.next_u64() & 0xff) as u8;
        }
        let p2 = encode_rgba_png(w, h, &noisy);
        assert_eq!(&p2[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&p2[p2.len() - 8..p2.len() - 4], b"IEND");
    }
}

#[test]
fn fuzz_impostor_strips8_bitpack_10000_iterations() {
    let mut rng = DeterministicRng::new(0x5721_958);
    for _ in 0..10_000 {
        let mut bounds = [(0u8, 0u8); 8];
        for slot in &mut bounds {
            let l = (rng.next_u64() & 0x0f) as u8;
            let r = (rng.next_u64() & 0x0f) as u8;
            *slot = (l, r);
        }
        let packed = pack_strips8(bounds);
        assert_eq!(unpack_strips8(packed), bounds);
    }
}

#[test]
fn fuzz_beech_spray_calibration_across_24_seeds_and_seasons() {
    let seasons = [Season::Spring, Season::Summer, Season::Autumn, Season::Winter];
    for s_idx in 0..24u64 {
        let season = seasons[(s_idx % 4) as usize];
        let target = beech_target_mean_rgb(season);
        let tex = generate_beech_spray_texture(season, target, 100 + s_idx * 997);
        let measured = measure_opaque_mean_rgb(&tex.rgba);
        for c in 0..3 {
            assert!(
                (measured[c] - target[c] as f32).abs() <= 3.0,
                "seed={} season={season:?} c={c} measured={} target={}",
                100 + s_idx * 997,
                measured[c],
                target[c]
            );
        }
    }
}

#[test]
fn fuzz_coordinate_conversions_preserve_lengths_across_all_targets() {
    let mut rng = DeterministicRng::new(0xC002_D14A);
    for _ in 0..1000 {
        let p = Vec3::new(rng.range_f32(-50.0, 50.0), rng.range_f32(-50.0, 50.0), rng.range_f32(-50.0, 50.0));
        let len = p.length();
        for target in [EngineTarget::Canonical, EngineTarget::ThreeJs, EngineTarget::Godot4, EngineTarget::Unity] {
            let q = target.convert_point(p);
            assert!((q.length() - len).abs() < 1e-3);
            let m = target.basis_matrix().transform_point3(p);
            assert!(q.distance(m) < 1e-3, "{target:?} convert_point != basis_matrix");
        }
        let ue = EngineTarget::Unreal5.convert_point(p);
        assert!((ue.length() - len * 100.0).abs() < 0.05);
        let ue_m = EngineTarget::Unreal5.basis_matrix().transform_point3(p);
        assert!(ue.distance(ue_m) < 0.05);
    }
}

#[test]
fn m12_superformula_3d_leaves_and_space_colonization_venation() {
    let presets = [
        LeafPreset::Beech,
        LeafPreset::Oak,
        LeafPreset::Maple,
        LeafPreset::Birch,
        LeafPreset::Tropical,
    ];
    for (idx, preset) in presets.iter().enumerate() {
        let params = SuperformulaParams::preset(*preset);
        let leaf_a = generate_leaf3d(&params, 42 + idx as u64);
        let leaf_b = generate_leaf3d(&params, 42 + idx as u64);
        assert_eq!(leaf_a.mesh.geometry_hash(), leaf_b.mesh.geometry_hash());
        assert!(leaf_a.venation.segments.len() > 25, "{preset:?}: sparse venation");
        assert!(leaf_a.mesh.total_triangles() > 200, "{preset:?}: too few tris");

        let tex = rasterize_superformula_leaf_texture(&params, &leaf_a.venation, 128);
        let opaque = tex.rgba.chunks_exact(4).filter(|p| p[3] >= 128).count();
        assert!(opaque > 1500, "{preset:?}: rasterized leaf texture too empty ({opaque})");
    }

    // Exercise all 5 margin styles explicitly
    for margin in [
        LeafMargin::Entire,
        LeafMargin::Serrate,
        LeafMargin::Dentate,
        LeafMargin::Crenate,
        LeafMargin::Lobed,
    ] {
        let mut p = SuperformulaParams::preset(LeafPreset::Oak);
        p.margin = margin;
        let leaf = generate_leaf3d(&p, 77);
        assert!(leaf.mesh.total_triangles() > 200);
    }
}

#[test]
fn m12_dual_view_blueprint_silhouette_iou_and_zero_floating_leaves() {
    let bp = DualViewBlueprint::scots_pine_benchmark(14.0);
    for seed in [42u64, 101, 777] {
        let mut params = TreeParams::preset(SpeciesPreset::ScotsPine, seed);
        params.dual_view = Some(bp.clone());
        let flora = generate_flora(&params);

        assert!(flora.wood_manifold.is_watertight(), "seed={seed}: non-manifold wood");
        assert_eq!(
            flora.floating_leaves.floating_vertices, 0,
            "seed={seed}: floating leaves detected: {:?}",
            flora.floating_leaves
        );
        let issues = lint_skeleton("bp_pine", &flora.skeleton, 4.0);
        assert!(issues.is_empty(), "seed={seed}: lint issues: {issues:?}");

        let iou = flora.silhouette_iou.expect("dual-view must report silhouette_iou");
        assert!(
            iou.front_iou >= 0.45 && iou.top_iou >= 0.45 && iou.mean_iou >= 0.50,
            "seed={seed}: low blueprint silhouette IoU: {iou:?}"
        );
    }
}

#[test]
fn m12_svg_dual_view_blueprint_parser_roundtrip() {
    let front_svg = r##"<svg viewBox="0 0 100 100">
        <polyline stroke="#000000" points="50,100 49,70 52,40 50,18" />
        <polyline stroke="#000000" points="51,52 76,44" />
        <polyline stroke="#000000" points="50,42 26,34" />
        <ellipse fill="#22aa44" cx="74" cy="42" rx="18" ry="10" />
        <ellipse fill="#22aa44" cx="28" cy="34" rx="18" ry="10" />
        <circle fill="green" cx="50" cy="20" r="14" />
    </svg>"##;
    let top_svg = r##"<svg viewBox="0 0 100 100">
        <path stroke="#ff00ff" d="M 50 50 L 74 40" />
        <path stroke="#ff00ff" d="M 50 50 Q 38 56 28 62" />
        <ellipse class="canopy" cx="74" cy="40" rx="18" ry="16" />
        <ellipse class="canopy" cx="28" cy="62" rx="18" ry="16" />
        <circle class="canopy" cx="50" cy="50" r="15" />
    </svg>"##;

    let front = OrthoMask::from_svg(front_svg, 64, 64).expect("front svg parse");
    let top = OrthoMask::from_svg(top_svg, 64, 64).expect("top svg parse");
    assert!(front.filled_count() > 200);
    assert!(top.filled_count() > 200);
    assert_eq!(front.branch_strokes.len(), 3);
    assert_eq!(top.branch_strokes.len(), 2);

    let bp = DualViewBlueprint {
        name: "svg_test".to_string(),
        bounds_min: Vec3::new(-5.5, -5.5, 0.0),
        bounds_max: Vec3::new(5.5, 5.5, 12.0),
        front,
        top: Some(top),
    };
    let mut params = TreeParams::preset(SpeciesPreset::ScotsPine, 99);
    params.dual_view = Some(bp);
    let flora = generate_flora(&params);
    assert!(flora.wood_manifold.is_watertight());
    assert_eq!(flora.floating_leaves.floating_vertices, 0);
    assert!(lint_skeleton("svg_pine", &flora.skeleton, 4.0).is_empty());
    let iou = flora.silhouette_iou.unwrap();
    assert!(iou.mean_iou >= 0.40, "svg blueprint IoU too low: {iou:?}");
}

#[test]
fn m12_beech_with_3d_superformula_leaves_has_zero_floating_leaves() {
    let mut params = TreeParams::preset(SpeciesPreset::EuropeanBeech, 42);
    params.leaf_mode = LeafMode::Leaf3D;
    let flora = generate_flora(&params);
    assert!(flora.wood_manifold.is_watertight());
    assert_eq!(flora.floating_leaves.floating_vertices, 0);
    assert!(lint_skeleton("beech_3d", &flora.skeleton, 4.0).is_empty());
    assert!(flora.mesh.total_triangles() > 15_000);
}

#[test]
fn m13_quigley_zero_wind_holds_sag_free_equilibrium() {
    for species in [
        SpeciesPreset::ScotsPine,
        SpeciesPreset::EuropeanBeech,
        SpeciesPreset::Banana,
    ] {
        let flora = generate_flora(&TreeParams::preset(species, 42));
        let rig = build_biomech_rig(&flora.skeleton);
        let calm = WindParams {
            mean_speed_mps: 0.0,
            gust_speed_mps: 0.0,
            turbulence: 0.0,
            duration_s: 1.0,
            fps: 10.0,
            ..WindParams::default()
        };
        let sim = simulate_quigley_wind(&flora.skeleton, &rig, &calm);
        assert!(
            sim.max_tip_sway_m < 1e-3,
            "{species:?} zero-wind dynamic sag {:.6}m >= 1e-3m",
            sim.max_tip_sway_m
        );
    }
}

#[test]
fn m13_quigley_gust_sway_petiole_twist_pp2_exr_and_animated_glb() {
    for species in [
        SpeciesPreset::ScotsPine,
        SpeciesPreset::EuropeanBeech,
        SpeciesPreset::Banana,
    ] {
        let mut flora = generate_flora(&TreeParams::preset(species, 42));
        let rig = build_biomech_rig(&flora.skeleton);
        let skin = build_skin_rig(&flora.skeleton, 128);
        let gust = WindParams {
            mean_speed_mps: 7.5,
            gust_speed_mps: 15.0,
            duration_s: 2.0,
            fps: 12.0,
            ..WindParams::default()
        };
        let sim = simulate_quigley_wind(&flora.skeleton, &rig, &gust);
        assert!(sim.frames.len() >= 16);
        assert!(
            sim.max_tip_sway_m.is_finite() && sim.max_tip_sway_m > 0.005 && sim.max_tip_sway_m < 6.0,
            "{species:?} unexpected gust sway: {}",
            sim.max_tip_sway_m
        );
        if species == SpeciesPreset::Banana {
            assert!(
                sim.max_petiole_twist_deg > 0.5,
                "banana petioles must twist in gusts (got {} deg)",
                sim.max_petiole_twist_deg
            );
        }

        // Pivot Painter 2.0 bake (2xEXR + TEXCOORD_1)
        let pp2 = bake_pivot_painter_2(&mut flora.mesh, &flora.skeleton, &rig, EngineTarget::Unreal5, species.slug());
        assert_eq!(u32::from_le_bytes(pp2.pos_idx_exr_bytes[0..4].try_into().unwrap()), 20000630);
        assert_eq!(u32::from_le_bytes(pp2.dir_ext_exr_bytes[0..4].try_into().unwrap()), 20000630);
        assert_eq!(pp2.metadata.bone_count, flora.skeleton.segments.len());

        // Animated glTF 2.0 export + structural validation
        let meta = GlbMetadata {
            name: format!("{}_wind", species.slug()),
            species: species.slug().to_string(),
            seed: 42,
            age: 0.85,
            season: "summer".to_string(),
            lint_clean: true,
            pbr_tex_res: 0,
        };
        let glb = export_flora_glb_animated(&flora.mesh, &skin, Some(&rig), Some(&sim), &meta);
        assert_glb_structural_integrity(&glb, skin.joints.len(), species.slug());

        // Verify glTF animations & TEXCOORD_1 are present
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let doc: Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
        assert_eq!(doc["animations"].as_array().unwrap().len(), 1);
        assert_eq!(
            doc["animations"][0]["channels"].as_array().unwrap().len(),
            skin.joints.len()
        );
        assert!(doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"].is_u64());

        // 8-frame wind contact sheet + Habel 2D spectral wind texture
        let idxs = sample_contact_sheet_indices(sim.frames.len(), 8);
        let sheet_frames: Vec<_> = idxs
            .into_iter()
            .map(|fi| {
                let f = &sim.frames[fi];
                (f.time_s, f.gust_speed_mps, deform_mesh_for_frame(&flora.mesh, &skin, f))
            })
            .collect();
        let sheet_png = render_wind_contact_sheet_png(&sheet_frames, "WIND TEST", 160);
        assert_eq!(&sheet_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        let habel = generate_habel_wind_texture(64, &gust);
        assert_eq!(habel.rgba.len(), 64 * 64 * 4);
    }
}

#[test]
fn m14_impostor_coverage_mips_overdraw_audit_proxies_and_cross_engine_shaders() {
    let targets = [
        EngineTarget::ThreeJs,
        EngineTarget::Godot4,
        EngineTarget::Unity,
        EngineTarget::Unreal5,
    ];
    let proxies = [
        ImpostorProxyKind::Quad,
        ImpostorProxyKind::Strips8,
        ImpostorProxyKind::RadialStar,
        ImpostorProxyKind::ConvexHull,
    ];

    for (idx, species) in [
        SpeciesPreset::ScotsPine,
        SpeciesPreset::EuropeanBeech,
        SpeciesPreset::Banana,
    ]
    .iter()
    .enumerate()
    {
        let flora = generate_flora(&TreeParams::preset(*species, 42));
        let cfg = ImpostorBakeConfig {
            grid_side: 6, // 36 views for fast debug test runtime; CLI defaults to 64/144
            cell_px: 64,
            proxy: proxies[(idx + 1) % 4],
            depth_parallax: true,
            coverage_preserving_mips: true,
            bake_normal_spread: true,
        };
        let target = targets[idx % targets.len()];
        let bundle = export_impostor_bundle(
            &flora.mesh,
            species.slug(),
            species.slug(),
            42,
            0.85,
            "summer",
            &cfg,
            target,
        );

        // 1. Zero impostor lint issues & zero undilated depth leaks
        assert!(
            bundle.lint_issues.is_empty(),
            "{species:?} impostor lint issues: {:?}",
            bundle.lint_issues
        );
        assert_eq!(
            bundle.manifest.depth_leak_texels, 0,
            "{species:?} had undilated depth leaks"
        );

        // 2. Coverage-preserving mip invariant (<5% drift on mips 1..=3, <10% on mip 4)
        assert!(bundle.manifest.mip_stats.len() >= 4);
        for st in &bundle.manifest.mip_stats {
            let max_allowed = if st.level <= 3 { 0.05 } else { 0.10 };
            assert!(
                st.drift_from_mip0.abs() <= max_allowed,
                "{species:?} mip {} drift {:.3} > {max_allowed}",
                st.level,
                st.drift_from_mip0
            );
        }

        // 3. Overdraw audit: strips8, radial_star, convex_hull, and tangram6 all beat quad baseline
        let audit = &bundle.manifest.overdraw_audit;
        assert!(
            audit.strips8.savings_vs_quad_pct > 20.0,
            "{species:?} strips8 savings too low: {audit:?}"
        );
        assert!(
            audit.convex_hull.savings_vs_quad_pct > 20.0,
            "{species:?} convex_hull savings too low: {audit:?}"
        );
        assert!(
            audit.radial_star.avg_overdraw_multiplier < audit.quad.avg_overdraw_multiplier,
            "{species:?} radial_star did not beat quad: {audit:?}"
        );
        assert!(
            audit.tangram6.triangles >= 2 && audit.tangram6.triangles <= 6,
            "{species:?} tangram6 active tris out of [2..=6]: {audit:?}"
        );
        assert!(
            audit.tangram6.savings_vs_quad_pct > 20.0,
            "{species:?} tangram6 savings too low: {audit:?}"
        );
        assert_eq!(audit.far1.triangles, 1);
        assert_eq!(bundle.tangram_lut_bin.len(), 896 * 24);
        assert_eq!(bundle.manifest.tangram_report.clipped_pixels, 0);
        assert_eq!(bundle.manifest.tangram_report.far1_clipped_pixels, 0);
        assert!(bundle.manifest.tangram_report.valid_rows > 800);

        // 4. Valid atlas PNGs & proxy GLB
        assert_eq!(&bundle.albedo_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&bundle.normal_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&bundle.depth_vis_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(
            u32::from_le_bytes(bundle.proxy_glb[0..4].try_into().unwrap()),
            0x4654_6C67
        );
    }

    // 5. Verify all 4 engine drop-in shaders exist and contain hemi-octahedral parallax + Tangram 6+1 decoders
    for target in targets {
        let (name, src) = impostor_shader_for_target(target);
        assert!(!name.is_empty() && src.len() > 800, "{target:?} shader missing");
        assert!(src.contains("HemiOct") || src.contains("hemi_oct"));
        assert!(src.contains("Tangram") || src.contains("tangram"));
    }
}

#[test]
fn m15_pipe_dsl_full_pipeline_cow_tx_and_zero_token_lint() {
    use rootcause_export::RootcauseSession;

    let mut sess = RootcauseSession::new();

    // Spec & GBNF available via inspect
    let spec = sess.inspect(None, "spec").unwrap();
    assert!(spec["spec"].as_str().unwrap().contains("Rootcause-Pipe"));
    let gbnf = sess.inspect(None, "gbnf").unwrap();
    assert!(gbnf["gbnf"].as_str().unwrap().contains("pipeline"));

    // Full canonical pipeline (scots_pine + blueprint + wind/PP2 + impostor)
    let script = r#"
units("m"); seed(42); target("unreal5");

pine = tree("scots_pine", height=13.5, age=0.85, stratum="mid")
     | guide_blueprint(demo=true)
     | leaves(mode="cards", season="summer")
     | auto_rig(buckling_margin=4.0, max_joints=64)
     | wind(mode="pivot_painter_2", mean_mps=6.0, gust_mps=12.0, duration_s=1.0)
     | lods(ratios=[1.0, 0.45, 0.15])
     | impostor(views=36, cell_px=48, proxy="strips8", parallax=true)

oak_leaf = leaf("oak", margin="lobed")
"#;
    let rep = sess.eval_script(script).expect("full pipe eval");
    assert_eq!(rep.changed.len(), 2);
    assert_eq!(rep.total_assets, 2);
    assert_eq!(rep.changed[0].name, "pine");
    assert_eq!(rep.changed[0].wood_nm, 0);
    assert!(rep.changed[0].silhouette_mean_iou.unwrap() > 0.50);
    assert!(rep.changed[0].wind_max_sway_m.unwrap() > 0.005);
    assert!(rep.changed[0].impostor_savings_pct.unwrap() > 20.0);

    // 0-token-when-clean lint check on serialized JSON
    let rep_json = serde_json::to_value(&rep).unwrap();
    assert!(
        rep_json["changed"][0].get("lint").is_none(),
        "clean asset must omit `lint` field (0-token-when-clean)"
    );

    // Pure-memory exports (shared with WASM)
    let wind_glb = sess.export_asset_bytes("pine", "wind_glb", None).unwrap();
    assert_eq!(&wind_glb[0..4], b"glTF");
    let quad_png = sess.export_asset_bytes("pine", "quad_png", None).unwrap();
    assert_eq!(&quad_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    let pp2_exr = sess.export_asset_bytes("pine", "pp2_pos_exr", None).unwrap();
    assert_eq!(u32::from_le_bytes(pp2_exr[0..4].try_into().unwrap()), 20000630);
    let imp_glb = sess.export_asset_bytes("pine", "impostor_proxy_glb", None).unwrap();
    assert_eq!(&imp_glb[0..4], b"glTF");

    // O(1) CoW transaction: begin -> mutate -> rollback restores exact prior scene
    sess.tx("begin").unwrap();
    let r2 = sess
        .eval_script(r#"banana = tree("banana", age=0.65)"#)
        .unwrap();
    assert_eq!(r2.total_assets, 3);
    let rb = sess.tx("rollback").unwrap();
    assert_eq!(rb["assets"].as_array().unwrap().len(), 2);
    assert!(sess.inspect(Some("banana"), "summary").is_err());

    // Undo / redo
    sess.eval_script(r#"beech = tree("european_beech", age=0.75)"#).unwrap();
    assert_eq!(sess.inspect(None, "list").unwrap()["assets"].as_array().unwrap().len(), 3);
    sess.tx("undo").unwrap();
    assert_eq!(sess.inspect(None, "list").unwrap()["assets"].as_array().unwrap().len(), 2);
    sess.tx("redo").unwrap();
    assert_eq!(sess.inspect(None, "list").unwrap()["assets"].as_array().unwrap().len(), 3);
}

#[test]
fn m21_terrain_analytical_erosion_desert_ripples_and_exports_via_pipe() {
    use rootcause_export::RootcauseSession;

    let mut sess = RootcauseSession::new();
    let script = r#"
units("m"); seed(42); target("unreal5");

alpine = uplift_ridge(size=48, cell_m=8.0, peak_m=240.0, azimuth=30.0)
       | erode_analytical(time_myr=0.8, stages=14)
       | detail_zero_drift(amp_m=1.8, wind_deg=40.0)
       | soil_creep(years=250.0, k=0.015, sc=1.25)
       | geomorph()

dunes = desert_dunes("barchan", size=32, cell_m=4.0, steps=24, wind_deg=20.0)
      | ripples_pde(steps=40, amp_m=0.06, wind_deg=20.0)
      | geomorph()
"#;
    let rep = sess.eval_script(script).expect("terrain pipe eval");
    assert_eq!(rep.changed.len(), 2);
    assert!(rep.changed[0].terrain_relief_m.unwrap() > 40.0);
    assert!(rep.changed[0].terrain_mean_svf.unwrap() > 0.65);
    assert!(rep.changed[1].terrain_max_slope_deg.unwrap() <= 35.5);

    // Zero-token-when-clean lint on both terrain assets
    let rep_json = serde_json::to_value(&rep).unwrap();
    assert!(rep_json["changed"][0].get("lint").is_none());
    assert!(rep_json["changed"][1].get("lint").is_none());

    // Inspect terrain telemetry
    let alpine_info = sess.inspect(Some("alpine"), "terrain").unwrap();
    assert_eq!(alpine_info["erosion"]["remaining_sinks"], 0);
    assert!(alpine_info["zero_drift_max_m"].as_f64().unwrap() < 0.06);

    let dunes_info = sess.inspect(Some("dunes"), "terrain").unwrap();
    assert!(dunes_info["desert"]["exposed_bedrock_pct"].as_f64().unwrap() > 25.0);
    assert!(dunes_info["ripples"]["ripple_rms_m"].as_f64().unwrap() > 0.005);

    // Pure-memory exports (GLB, 32-bit EXR, 16-bit R16, RGBA splatmap, RRIM, 4-panel diagnostic PNG)
    for asset in ["alpine", "dunes"] {
        let glb = sess.export_asset_bytes(asset, "glb", None).unwrap();
        assert_eq!(&glb[0..4], b"glTF");
        let exr = sess.export_asset_bytes(asset, "height_exr", None).unwrap();
        assert_eq!(u32::from_le_bytes(exr[0..4].try_into().unwrap()), 20000630);
        let r16 = sess.export_asset_bytes(asset, "height_r16", None).unwrap();
        assert!(!r16.is_empty() && r16.len() % 2 == 0);
        let diag = sess.export_asset_bytes(asset, "terrain_diag_png", None).unwrap();
        assert_eq!(&diag[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        let splat = sess.export_asset_bytes(asset, "splat_png", None).unwrap();
        assert_eq!(&splat[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        let rrim = sess.export_asset_bytes(asset, "rrim_png", None).unwrap();
        assert_eq!(&rrim[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    }
}

#[test]
fn m22_geology_watertight_rocks_moss_and_terrain_cliffs_via_pipe() {
    use rootcause_export::RootcauseSession;

    let mut sess = RootcauseSession::new();
    let script = r#"
units("m"); seed(42); target("threejs");

fjord = rock("fjord_overhang", size_m=4.2, joints=3, res=26)
      | strata(strike=35.0, dip=28.0)
      | moss(0.65)
      | bury(0.24)

basalt = rock("basalt", size_m=4.5, joints=2, moss=0.30, res=26)

alpine = uplift_ridge(size=40, cell_m=8.0, peak_m=240.0)
       | erode_analytical(time_myr=0.7, stages=10)

cliffs = extract_cliffs(terrain="alpine", lithology="limestone", min_slope=34.0, max_cliffs=3, size_m=16.0, res=20)
"#;
    let rep = sess.eval_script(script).expect("geology pipe eval");
    assert_eq!(rep.changed.len(), 4);

    // Zero-token-when-clean lint + watertight NM=0, B=0 on fjord, basalt, and terrain cliffs
    let rep_json = serde_json::to_value(&rep).unwrap();
    for i in [0, 1, 3] {
        assert_eq!(rep.changed[i].wood_nm, 0);
        assert_eq!(rep.changed[i].rock_boundary_edges, Some(0));
        assert!(
            rep_json["changed"][i].get("lint").is_none(),
            "asset {} had lint issues: {:?}",
            rep.changed[i].name,
            rep.changed[i].lint
        );
    }

    // Inspect geology telemetry
    let fjord_geo = sess.inspect(Some("fjord"), "geology").unwrap();
    assert_eq!(fjord_geo["watertight"], true);
    assert!(fjord_geo["t_terminations"].as_u64().unwrap() >= 1);
    assert!(fjord_geo["moss"]["moss_triangles"].as_u64().unwrap() > 40);

    let cliff_geo = sess.inspect(Some("cliffs"), "geology").unwrap();
    assert_eq!(cliff_geo["watertight"], true);
    assert!(!cliff_geo["cliff_anchors"].as_array().unwrap().is_empty());

    // Pure-memory GLB + 4-view quad studio PNG exports
    for asset in ["fjord", "basalt", "cliffs"] {
        let glb = sess.export_asset_bytes(asset, "glb", None).unwrap();
        assert_eq!(&glb[0..4], b"glTF");
        let png = sess.export_asset_bytes(asset, "quad_png", None).unwrap();
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    }
}

#[test]
fn m23_coupled_world_ecosystem_snow_whiteout_and_512mac_neural_clouds_via_pipe() {
    use rootcause_export::RootcauseSession;

    let mut sess = RootcauseSession::new();
    let script = r#"
units("m"); seed(42); target("unreal5");

alpine = uplift_ridge(size=48, cell_m=8.0, peak_m=240.0, azimuth=28.0)
       | erode_analytical(time_myr=0.8, stages=12)
       | geomorph()

cliffs = extract_cliffs(terrain="alpine", lithology="limestone", min_slope=34.0, max_cliffs=3, size_m=16.0, res=20)
forest = ecosystem(terrain="alpine", biome="temperate", years=60, density=1.2, cliffs="cliffs")
snow   = snow_field(terrain="alpine", depth_m=1.5, wind_deg=35.0, whiteout=0.70, overcast_lux=18000.0)
sky    = neural_clouds(coverage=0.58, sun_elev=26.0, sun_az=130.0)
"#;
    let rep = sess.eval_script(script).expect("coupled world pipe eval");
    assert_eq!(rep.changed.len(), 5);

    // Zero-token-when-clean lint on every world layer
    let rep_json = serde_json::to_value(&rep).unwrap();
    for i in 0..5 {
        assert!(
            rep_json["changed"][i].get("lint").is_none(),
            "asset {} had lint issues: {:?}",
            rep.changed[i].name,
            rep.changed[i].lint
        );
    }

    assert!(rep.changed[2].eco_instances.unwrap() >= 40);
    assert!(rep.changed[3].snow_covered_pct.unwrap() > 45.0);
    assert_eq!(rep.changed[4].cloud_mlp_macs, Some(512));

    // Inspect ecology & atmosphere telemetry
    let eco_info = sess.inspect(Some("forest"), "ecology").unwrap();
    assert!(eco_info["summary"]["max_ground_snap_err_m"].as_f64().unwrap() < 1e-12);
    let snow_info = sess.inspect(Some("snow"), "atmosphere").unwrap();
    assert!(snow_info["snow"]["lighting"]["overcast_lux"].as_f64().unwrap() >= 10_000.0);
    let sky_info = sess.inspect(Some("sky"), "atmosphere").unwrap();
    assert_eq!(sky_info["clouds"]["mlp_macs"], 512);

    // Pure-memory exports: UE5 PCG CSV, JSON scatter, eco map PNG, snow diag PNG, neural cloud sky PNG, 3 WGSL MLPs
    let csv = String::from_utf8(sess.export_asset_bytes("forest", "instances_csv", None).unwrap()).unwrap();
    assert!(csv.lines().count() > 40);
    let eco_png = sess.export_asset_bytes("forest", "eco_map_png", None).unwrap();
    assert_eq!(&eco_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    let snow_png = sess.export_asset_bytes("snow", "snow_diag_png", None).unwrap();
    assert_eq!(&snow_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    let cloud_png = sess.export_asset_bytes("sky", "clouds_png", None).unwrap();
    assert_eq!(&cloud_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

    for (fmt, fn_name) in [
        ("cloud_wgsl", "fn eval_grassi_cloud_mlp"),
        ("snow_sss_wgsl", "fn eval_snow_sss_mlp"),
        ("impostor_relight_wgsl", "fn eval_impostor_relight_mlp"),
    ] {
        let wgsl = String::from_utf8(sess.export_asset_bytes("sky", fmt, None).unwrap()).unwrap();
        assert!(wgsl.contains(fn_name), "{fmt} missing {fn_name}");
    }
}

#[test]
fn m3_hypbr_materials_lidar_csf_forma_earthworks_and_6frame_blind_critic_lookdev() {
    use rootcause_export::RootcauseSession;

    let mut sess = RootcauseSession::new();

    // 1. hypbr catalog available via inspect(detail="materials")
    let mats = sess.inspect(None, "materials").unwrap();
    assert!(mats["llms_txt"].as_str().unwrap().contains("red_sandstone"));
    assert!(mats["cards"].as_array().unwrap().len() >= 10);

    // 2. LiDAR CSF bare-earth DTM + forma earthwork pad + hypbr-bound sandstone boulder
    let script = r#"
units("m"); seed(42); target("threejs");

lidar = lidar_csf(demo=true, cloth_m=2.0, rigidity=2, thresh_m=0.45)
      | stamp_pad(x=4.0, y=-4.0, width_m=14.0, length_m=10.0, yaw_deg=15.0, age_years=90.0)
      | geomorph()

outcrop = rock("sandstone", size_m=4.2, joints=3, moss=0.25, res=26)
        | material("red_sandstone")
"#;
    let rep = sess.eval_script(script).expect("m3 pipe eval");
    assert_eq!(rep.changed.len(), 2);

    let lidar_info = sess.inspect(Some("lidar"), "terrain").unwrap();
    assert!(lidar_info["lidar_csf"]["ground_points"].as_u64().unwrap() > 1000);
    assert!(lidar_info["lidar_csf"]["max_chm_m"].as_f64().unwrap() > 8.0);
    assert!(lidar_info["earthwork"]["cut_volume_m3"].as_f64().unwrap() > 1.0);

    // 3. 6-frame blind-critic lookdev audit + PNG sheet
    let lookdev = sess.inspect(Some("outcrop"), "lookdev").unwrap();
    assert_eq!(lookdev["lookdev"]["frames"].as_array().unwrap().len(), 6);
    assert_eq!(lookdev["lookdev"]["overall_pass"], true);

    let png = sess.export_asset_bytes("outcrop", "lookdev6_png", None).unwrap();
    assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
}


