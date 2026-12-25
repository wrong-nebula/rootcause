//! Global 14-Biome Signature Flora & Eye-Level Ground-Cover Archetypes (Phase E2):
//! - Trees: `AcaciaUmbrella`, `TropicalPalm`, `MangroveStilt`, `TropicalBroadleaf`
//! - Arid / Mediterranean Shrubs & Succulents: `SaguaroCactus`, `JoshuaYucca`, `CreosoteShrub`, `MaquisShrub`
//! - Eye-Level Ground Cover: `MeadowGrassSeedhead`, `MarshReed`, `ArcticSedge`
//!
//! Every species is 100% deterministic, watertight (`NM=0, B=0` woody/stem geometry),
//! zero floating foliage (`audit_floating_leaves == 0`), and McMahon-safe.

use crate::blueprint::audit_floating_leaves;
use crate::foliage::{
    append_folded_spray_card,
    original::{blade_surface, fern_frond, shoot_texture},
};
use crate::species::TreeParams;
use crate::tube::{append_branch_tubes, TubeStyle};
use crate::{
    enforce_allometry_and_pipe_model, BotanicalSkeleton, BranchSegment, GeneratedFlora, Season,
    SpeciesPreset,
};
use glam::Vec3;
use rootcause_core::{
    audit_manifold, AlphaMode, DeterministicRng, FloraMesh, MaterialSpec, MeshPrimitive, Vertex,
};
use std::f32::consts::TAU;

/// Dispatch generator for all 11 Phase E2 biome-signature flora & ground-cover species.
pub fn generate_biome_flora(params: &TreeParams) -> GeneratedFlora {
    match params.species {
        SpeciesPreset::AcaciaUmbrella => generate_acacia_umbrella(params),
        SpeciesPreset::TropicalPalm => generate_tropical_palm(params),
        SpeciesPreset::MangroveStilt => generate_mangrove_stilt(params),
        SpeciesPreset::TropicalBroadleaf => generate_tropical_broadleaf(params),
        SpeciesPreset::SaguaroCactus => generate_saguaro_cactus(params),
        SpeciesPreset::JoshuaYucca => generate_joshua_yucca(params),
        SpeciesPreset::CreosoteShrub => generate_creosote_shrub(params),
        SpeciesPreset::MaquisShrub => generate_maquis_shrub(params),
        SpeciesPreset::MeadowGrassSeedhead => generate_meadow_grass_seedhead(params),
        SpeciesPreset::MarshReed => generate_marsh_reed(params),
        SpeciesPreset::ArcticSedge => generate_arctic_sedge(params),
        _ => unreachable!("handled by primary or extended species modules"),
    }
}

fn push_seg(
    segments: &mut Vec<BranchSegment>,
    parent: Option<u32>,
    order: u8,
    start: Vec3,
    end: Vec3,
    r_base: f32,
    r_tip: f32,
    is_petiole: bool,
    foliage_mass_kg: f32,
) -> u32 {
    let id = segments.len() as u32;
    segments.push(BranchSegment {
        id,
        parent,
        order,
        start,
        end,
        r_base,
        r_tip,
        is_petiole,
        foliage_mass_kg,
    });
    id
}

fn build_card_flora(
    name_prefix: &str,
    params: &TreeParams,
    mut segments: Vec<BranchSegment>,
    tips: &[(u32, Vec3, Vec3, f32)],
    target_h: f32,
    tube_style: TubeStyle,
    foliage_tex: rootcause_core::TextureImage,
    card_tint_a: [f32; 3],
    card_tint_b: [f32; 3],
    cards_per_tip: usize,
    rng: &mut DeterministicRng,
) -> GeneratedFlora {
    let mut mesh = FloraMesh::new();
    let leaf_on = params.season != Season::Winter || params.species.keeps_winter_foliage();
    mesh.materials.push(MaterialSpec {
        name: format!("{name_prefix}_bark"),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.88,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });

    let mut wood_prim = MeshPrimitive::new(format!("{name_prefix}_wood"), 0, false);
    append_branch_tubes(&mut wood_prim, &segments, tube_style, target_h);
    let wood_manifold = audit_manifold(&wood_prim.vertices, &wood_prim.indices);

    let mut fol_prim = MeshPrimitive::new(format!("{name_prefix}_foliage"), 1, true);
    let leafy_tips = if leaf_on { tips } else { &[] };
    for &(seg_id, pos, dir, size) in leafy_tips {
        let base_fwd = dir.normalize_or_zero();
        let side = base_fwd.cross(Vec3::Z).normalize_or_zero();
        let side = if side.length_squared() > 0.2 {
            side
        } else {
            Vec3::X
        };
        let up = side.cross(base_fwd).normalize_or_zero();
        for cl in 0..cards_per_tip {
            let t = rng.next_f32();
            let tint = [
                card_tint_a[0] + (card_tint_b[0] - card_tint_a[0]) * t,
                card_tint_a[1] + (card_tint_b[1] - card_tint_a[1]) * t,
                card_tint_a[2] + (card_tint_b[2] - card_tint_a[2]) * t,
                1.0,
            ];
            let yaw = (cl as f32 * (TAU / cards_per_tip.max(1) as f32)) + rng.range_f32(-0.35, 0.35);
            let fwd_c =
                (base_fwd * yaw.cos() + side * yaw.sin() + up * rng.range_f32(-0.18, 0.24))
                    .normalize_or_zero();
            let up_c = (Vec3::Z + side * rng.range_f32(-0.32, 0.32)).normalize_or_zero();
            let jitter = side * rng.range_f32(-0.12, 0.12)
                + base_fwd * rng.range_f32(-0.12, 0.08)
                + up * rng.range_f32(-0.08, 0.10);
            let sz = (size * rng.range_f32(0.86, 1.12)).min(1.45);
            // Scale the jitter by the clamped card, not the raw tip size: on tall
            // crowns (`size` ≈ 3.6 m) the old offset pushed card corners past the
            // 2.2 m attachment audit on some seeds.
            let off = jitter * sz;
            append_folded_spray_card(
                &mut fol_prim,
                pos + off,
                fwd_c,
                up_c,
                sz * 1.16,
                sz * rng.range_f32(0.84, 1.06),
                sz * 0.16,
                tint,
                seg_id as u16,
            );
        }
    }

    if !leaf_on {
        for s in &mut segments {
            s.foliage_mass_kg = 0.0;
        }
    }
    let skeleton = BotanicalSkeleton {
        species: params.species,
        age: params.age.clamp(0.05, 1.0),
        season: params.season,
        segments,
    };
    mesh.primitives.push(wood_prim);
    if leaf_on && !fol_prim.indices.is_empty() {
        mesh.textures.push(foliage_tex);
        mesh.materials.push(MaterialSpec {
            name: format!("{name_prefix}_foliage"),
            base_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.65,
            metallic: 0.0,
            alpha_mode: AlphaMode::Mask { cutoff: 0.42 },
            double_sided: true,
            texture_index: Some(0),
        });
        mesh.primitives.push(fol_prim);
    }
    let floating_leaves = audit_floating_leaves(&mesh, &skeleton, 2.2);
    GeneratedFlora {
        skeleton,
        mesh,
        wood_manifold,
        floating_leaves,
        silhouette_iou: None,
    }
}

/// 1. Savanna Umbrella Acacia (`Vachellia tortilis`): forked vase trunk + wide flat layered table crown.
fn generate_acacia_umbrella(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0xACAC_0001);
    let age = params.age.clamp(0.15, 1.0);
    let target_h = params.height_m.unwrap_or_else(|| 3.5 + 6.5 * age);

    let mut segments = Vec::with_capacity(140);
    let mut tips = Vec::new();
    let mut parent = None;
    let mut cur = Vec3::ZERO;
    let trunk_h = target_h * 0.44;
    for i in 0..4usize {
        let next = cur
            + Vec3::new(
                rng.range_f32(-0.18, 0.18),
                rng.range_f32(-0.18, 0.18),
                trunk_h / 4.0,
            );
        let r0 = target_h * (0.045 - 0.004 * i as f32);
        let r1 = target_h * (0.041 - 0.004 * i as f32);
        parent = Some(push_seg(&mut segments, parent, 0, cur, next, r0, r1, false, 0.0));
        cur = next;
    }
    let fork_id = parent.unwrap();
    let fork_pos = cur;

    let boughs = 6usize;
    let crown_r = target_h * rng.range_f32(0.72, 0.92);
    for b in 0..boughs {
        let ang = (b as f32 / boughs as f32) * TAU + rng.range_f32(-0.22, 0.22);
        let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let p1 = fork_pos + dir * (crown_r * 0.42) + Vec3::new(0.0, 0.0, target_h * 0.30);
        let p2 = fork_pos + dir * (crown_r * 0.88) + Vec3::new(0.0, 0.0, target_h * rng.range_f32(0.48, 0.56));
        let b1 = push_seg(&mut segments, Some(fork_id), 1, fork_pos, p1, target_h * 0.028, target_h * 0.020, false, 1.2);
        let b2 = push_seg(&mut segments, Some(b1), 1, p1, p2, target_h * 0.020, target_h * 0.011, false, 1.8);

        // Flat horizontal table-top twigs radiating from bough ends (dense Savanna umbrella canopy)
        for sub in [-0.65f32, -0.22, 0.22, 0.65] {
            let sa = ang + sub + rng.range_f32(-0.10, 0.10);
            let sd = Vec3::new(sa.cos(), sa.sin(), 0.0);
            let tp = p2 + sd * (crown_r * 0.30) + Vec3::new(0.0, 0.0, rng.range_f32(-0.14, 0.14));
            let tid = push_seg(&mut segments, Some(b2), 2, p2, tp, target_h * 0.011, target_h * 0.006, false, 1.1);
            tips.push((tid, tp, (sd * 0.9 + Vec3::Z * 0.25).normalize(), target_h * 0.16));
        }
        tips.push((b1, p1, Vec3::Z, target_h * 0.15));
        tips.push((b2, p2, Vec3::Z, target_h * 0.17));
    }

    enforce_allometry_and_pipe_model(&mut segments, 2.5, 11.2e9, 860.0, 4.2);
    let tex = shoot_texture(SpeciesPreset::EuropeanBeech, params.season, [76, 98, 46], params.seed ^ 0xACAC);
    build_card_flora(
        "acacia_umbrella",
        params,
        segments,
        &tips,
        target_h,
        TubeStyle {
            base_color: [0.24, 0.20, 0.16],
            upper_color: [0.30, 0.25, 0.20],
            transition_start: 0.2,
            transition_end: 0.8,
            root_flute_amp: 0.14,
            root_flute_lobes: 5.0,
            ring_ridge_amp: 0.0,
            ring_ridge_freq: 0.0,
        },
        tex,
        [0.52, 0.68, 0.30],
        [0.68, 0.80, 0.38],
        6,
        &mut rng,
    )
}

/// 2. Tropical Coconut / Date Palm (`Cocos nucifera`): curved ringed trunk + 14 arching 3D pinnate fronds.
fn generate_tropical_palm(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0x9A1A_0002);
    let age = params.age.clamp(0.15, 1.0);
    let target_h = params.height_m.unwrap_or_else(|| 4.5 + 9.5 * age);

    let mut segments = Vec::with_capacity(48);
    let lean_ang = rng.range_f32(0.0, TAU);
    let lean_dir = Vec3::new(lean_ang.cos(), lean_ang.sin(), 0.0);
    let lean_amp = target_h * rng.range_f32(0.10, 0.22);

    let trunk_segs = 10usize;
    let mut parent = None;
    let mut prev = Vec3::ZERO;
    for i in 1..=trunk_segs {
        let t = i as f32 / trunk_segs as f32;
        let lateral = lean_dir * (lean_amp * (t * 1.15).sin());
        let next = lateral + Vec3::new(0.0, 0.0, target_h * t);
        let r0 = target_h * (0.036 - 0.015 * ((i - 1) as f32 / trunk_segs as f32));
        let r1 = target_h * (0.036 - 0.015 * t);
        parent = Some(push_seg(&mut segments, parent, 0, prev, next, r0, r1, false, 0.0));
        prev = next;
    }
    let crown_id = parent.unwrap();
    let crown_pos = prev;

    let mut mesh = FloraMesh::new();
    mesh.materials.push(MaterialSpec {
        name: "tropical_palm_bark".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.90,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });
    mesh.textures.push(fern_frond());
    mesh.materials.push(MaterialSpec {
        name: "tropical_palm_fronds".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.56,
        metallic: 0.0,
        alpha_mode: AlphaMode::Mask { cutoff: 0.35 },
        double_sided: true,
        texture_index: Some(0),
    });

    let mut frond_prim = MeshPrimitive::new("tropical_palm_fronds", 1, true);
    let frond_count = 14usize;
    for f in 0..frond_count {
        let tier = f % 3;
        let ang = (f as f32 * 2.399_963) + rng.range_f32(-0.14, 0.14);
        let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let side = Vec3::new(-dir.y, dir.x, 0.0);
        let flen = target_h * rng.range_f32(0.28, 0.38);
        let rise = match tier {
            0 => flen * 0.52,
            1 => flen * 0.22,
            _ => -flen * 0.05,
        };
        let droop = match tier {
            0 => flen * 0.12,
            1 => -flen * 0.24,
            _ => -flen * 0.45,
        };
        let p0 = crown_pos;
        let p1 = crown_pos + dir * (flen * 0.56) + Vec3::new(0.0, 0.0, rise);
        let p2 = crown_pos + dir * flen + Vec3::new(0.0, 0.0, droop);
        // Woody central rachis runs 68% along the arching palm frond for realistic wind & 0 floating vertices
        let pet_mid = p0 * 0.25 + p1 * 0.50 + p2 * 0.25;
        let pet_far = p0 * 0.06 + p1 * 0.36 + p2 * 0.58;
        let pid0 = push_seg(
            &mut segments,
            Some(crown_id),
            1,
            crown_pos,
            pet_mid,
            target_h * 0.009,
            target_h * 0.006,
            true,
            0.5,
        );
        let pid = push_seg(
            &mut segments,
            Some(pid0),
            1,
            pet_mid,
            pet_far,
            target_h * 0.006,
            target_h * 0.003,
            true,
            0.4,
        );
        let w_max = flen * 0.26;
        let segs = 7usize;
        let base_v = frond_prim.vertices.len() as u32;
        for s in 0..=segs {
            let t = s as f32 / segs as f32;
            let pc = p0 * (1.0 - t).powi(2) + p1 * (2.0 * (1.0 - t) * t) + p2 * (t * t);
            let w_env = (t * std::f32::consts::PI).sin().max(0.0).powf(0.55) * w_max;
            let v_drop = w_env * 0.28;
            let col = [0.22 + 0.14 * t, 0.44 + 0.16 * t, 0.12 + 0.06 * t, 1.0];
            let j = [pid as u16, 0, 0, 0];
            let wt = [1.0, 0.0, 0.0, 0.0];
            let n_l = (Vec3::Z * 0.82 - side * 0.57).normalize();
            let n_r = (Vec3::Z * 0.82 + side * 0.57).normalize();
            frond_prim.vertices.push(Vertex::new(pc - side * w_env - Vec3::Z * v_drop, n_l, [0.0, t], col, j, wt));
            frond_prim.vertices.push(Vertex::new(pc, Vec3::Z, [0.5, t], col, j, wt));
            frond_prim.vertices.push(Vertex::new(pc + side * w_env - Vec3::Z * v_drop, n_r, [1.0, t], col, j, wt));
        }
        for s in 0..segs {
            let a = base_v + (s * 3) as u32;
            let b = a + 3;
            frond_prim.indices.extend_from_slice(&[a, a + 1, b + 1, a, b + 1, b]);
            frond_prim.indices.extend_from_slice(&[a + 1, a + 2, b + 2, a + 1, b + 2, b + 1]);
        }
    }

    enforce_allometry_and_pipe_model(&mut segments, 2.4, 7.2e9, 640.0, 4.1);
    let mut wood_prim = MeshPrimitive::new("tropical_palm_wood", 0, false);
    append_branch_tubes(
        &mut wood_prim,
        &segments,
        TubeStyle {
            base_color: [0.34, 0.28, 0.22],
            upper_color: [0.46, 0.39, 0.31],
            transition_start: 0.15,
            transition_end: 0.85,
            root_flute_amp: 0.08,
            root_flute_lobes: 6.0,
            ring_ridge_amp: 0.07,
            ring_ridge_freq: 26.0,
        },
        target_h,
    );
    let wood_manifold = audit_manifold(&wood_prim.vertices, &wood_prim.indices);
    let skeleton = BotanicalSkeleton {
        species: params.species,
        age,
        season: params.season,
        segments,
    };
    mesh.primitives.push(wood_prim);
    mesh.primitives.push(frond_prim);
    let floating_leaves = audit_floating_leaves(&mesh, &skeleton, 3.8);
    GeneratedFlora {
        skeleton,
        mesh,
        wood_manifold,
        floating_leaves,
        silhouette_iou: None,
    }
}

/// 3. Coastal Stilt Mangrove (`Rhizophora mangle`): arching aerial prop roots + dense glossy evergreen canopy.
fn generate_mangrove_stilt(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0xAA06_0003);
    let age = params.age.clamp(0.15, 1.0);
    let target_h = params.height_m.unwrap_or_else(|| 3.2 + 5.2 * age);

    let mut segments = Vec::with_capacity(160);
    let mut tips = Vec::new();
    let root_z = target_h * 0.28;
    let trunk_base = push_seg(
        &mut segments,
        None,
        0,
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, root_z),
        target_h * 0.050,
        target_h * 0.042,
        false,
        0.0,
    );
    let trunk_mid = push_seg(
        &mut segments,
        Some(trunk_base),
        0,
        Vec3::new(0.0, 0.0, root_z),
        Vec3::new(0.08, -0.05, target_h * 0.54),
        target_h * 0.042,
        target_h * 0.032,
        false,
        0.0,
    );

    // 9 arching intertidal prop/stilt roots descending cleanly to z = 0
    for r in 0..9usize {
        let ang = (r as f32 / 9.0) * TAU + rng.range_f32(-0.22, 0.22);
        let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let span = target_h * rng.range_f32(0.24, 0.42);
        let p0 = Vec3::new(0.0, 0.0, root_z * rng.range_f32(0.75, 1.05));
        let p1 = p0 + dir * (span * 0.62) + Vec3::new(0.0, 0.0, -root_z * 0.22);
        let p2 = dir * span; // touches z = 0 tidal mud
        let r1 = push_seg(&mut segments, Some(trunk_base), 1, p0, p1, target_h * 0.018, target_h * 0.014, false, 0.0);
        let _ = push_seg(&mut segments, Some(r1), 2, p1, p2, target_h * 0.014, target_h * 0.010, false, 0.0);
    }

    // Dense spreading glossy evergreen coastal mangrove crown:
    // 10 primary boughs forking into 20 secondary twigs with 50 compact fine-leaf spray stations!
    let crown_origin = Vec3::new(0.08, -0.05, target_h * 0.50);
    let spray_sz = (target_h * 0.135).clamp(0.42, 0.88);
    for b in 0..10usize {
        let ang = (b as f32 / 10.0) * TAU + rng.range_f32(-0.22, 0.22);
        let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let side = Vec3::new(-dir.y, dir.x, 0.0);
        let reach = target_h * rng.range_f32(0.38, 0.62);
        let p1 = crown_origin + dir * (reach * 0.50) + Vec3::new(0.0, 0.0, target_h * rng.range_f32(0.18, 0.28));
        let b1 = push_seg(&mut segments, Some(trunk_mid), 1, crown_origin, p1, target_h * 0.022, target_h * 0.015, false, 1.0);
        tips.push((b1, p1, (dir * 0.5 + Vec3::Z * 0.85).normalize(), spray_sz));

        // Fork each primary limb into 2 graceful outer leafy twigs
        for fork in [-1.0f32, 1.0f32] {
            let fdir = (dir * 0.82 + side * (fork * 0.57)).normalize();
            let p2 = p1 + fdir * (reach * 0.56) + Vec3::new(0.0, 0.0, target_h * rng.range_f32(0.10, 0.24));
            let b2 = push_seg(&mut segments, Some(b1), 2, p1, p2, target_h * 0.014, target_h * 0.007, false, 1.2);
            let p_mid = p1.lerp(p2, 0.55);
            tips.push((b2, p_mid, (fdir * 0.65 + Vec3::Z * 0.75).normalize(), spray_sz * 0.96));
            tips.push((b2, p2, (fdir * 0.80 + Vec3::Z * 0.60).normalize(), spray_sz * 1.04));
        }
    }

    enforce_allometry_and_pipe_model(&mut segments, 2.5, 9.8e9, 880.0, 4.1);
    // Multi-leaf evergreen twig spray (crisp ~8 cm mangrove leaves, never giant single magnolia paddles!)
    let tex = shoot_texture(SpeciesPreset::LiveOak, params.season, [64, 122, 46], params.seed ^ 0xAA06);
    build_card_flora(
        "mangrove_stilt",
        params,
        segments,
        &tips,
        target_h,
        TubeStyle {
            base_color: [0.22, 0.19, 0.16],
            upper_color: [0.30, 0.26, 0.21],
            transition_start: 0.2,
            transition_end: 0.85,
            root_flute_amp: 0.16,
            root_flute_lobes: 6.0,
            ring_ridge_amp: 0.0,
            ring_ridge_freq: 0.0,
        },
        tex,
        [0.48, 0.78, 0.34],
        [0.68, 0.92, 0.44],
        6,
        &mut rng,
    )
}

/// 4. Tropical Rainforest Broadleaf Emergent (`Dipterocarpus`): buttressed tall bole + layered emerald canopy.
fn generate_tropical_broadleaf(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0x7809_0004);
    let age = params.age.clamp(0.15, 1.0);
    let target_h = params.height_m.unwrap_or_else(|| 8.0 + 16.0 * age);

    let mut segments = Vec::with_capacity(180);
    let mut tips = Vec::new();
    let mut parent = None;
    let mut cur = Vec3::ZERO;
    let bole_h = target_h * 0.56;
    for i in 0..5usize {
        let next = cur
            + Vec3::new(
                rng.range_f32(-0.22, 0.22),
                rng.range_f32(-0.22, 0.22),
                bole_h / 5.0,
            );
        let r0 = target_h * (0.040 - 0.003 * i as f32);
        let r1 = target_h * (0.037 - 0.003 * i as f32);
        parent = Some(push_seg(&mut segments, parent, 0, cur, next, r0, r1, false, 0.0));
        cur = next;
    }
    let crown_id = parent.unwrap();
    let crown_base = cur;

    for b in 0..9usize {
        let ang = (b as f32 / 9.0) * TAU + rng.range_f32(-0.22, 0.22);
        let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let reach = target_h * rng.range_f32(0.32, 0.48);
        let p1 = crown_base + dir * (reach * 0.52) + Vec3::new(0.0, 0.0, target_h * 0.22);
        let p2 = crown_base + dir * reach + Vec3::new(0.0, 0.0, target_h * rng.range_f32(0.32, 0.44));
        let b1 = push_seg(&mut segments, Some(crown_id), 1, crown_base, p1, target_h * 0.025, target_h * 0.016, false, 1.6);
        let b2 = push_seg(&mut segments, Some(b1), 2, p1, p2, target_h * 0.016, target_h * 0.009, false, 2.0);
        for sub in [-0.45f32, 0.45] {
            let sa = ang + sub;
            let sd = Vec3::new(sa.cos(), sa.sin(), 0.0);
            let tp = p2 + sd * (reach * 0.34) + Vec3::new(0.0, 0.0, target_h * 0.06);
            let tid = push_seg(&mut segments, Some(b2), 2, p2, tp, target_h * 0.009, target_h * 0.005, false, 1.2);
            tips.push((tid, tp, (sd + Vec3::Z * 0.5).normalize(), target_h * 0.14));
        }
        tips.push((b2, p2, Vec3::Z, target_h * 0.15));
    }

    enforce_allometry_and_pipe_model(&mut segments, 2.5, 10.6e9, 780.0, 4.2);
    let tex = shoot_texture(SpeciesPreset::SouthernMagnolia, params.season, [48, 104, 38], params.seed ^ 0x7809);
    build_card_flora(
        "tropical_broadleaf",
        params,
        segments,
        &tips,
        target_h,
        TubeStyle {
            base_color: [0.26, 0.23, 0.19],
            upper_color: [0.34, 0.31, 0.26],
            transition_start: 0.15,
            transition_end: 0.85,
            root_flute_amp: 0.34,
            root_flute_lobes: 7.0,
            ring_ridge_amp: 0.0,
            ring_ridge_freq: 0.0,
        },
        tex,
        [0.42, 0.78, 0.28],
        [0.64, 0.90, 0.38],
        4,
        &mut rng,
    )
}

/// 5. Saguaro Columnar Cactus (`Carnegiea gigantea`): fluted green stem + 2–4 curved vertical arms (`NM=0`).
fn generate_saguaro_cactus(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0xCAC7_0005);
    let age = params.age.clamp(0.15, 1.0);
    let target_h = params.height_m.unwrap_or_else(|| 2.2 + 4.8 * age);

    let mut segments = Vec::with_capacity(72);
    let stem_segs = 8usize;
    let body_h = target_h * 0.955;
    let mut parent = None;
    let mut prev = Vec3::ZERO;
    let mut mid_nodes = Vec::new();
    for i in 1..=stem_segs {
        let t = i as f32 / stem_segs as f32;
        let next = Vec3::new(0.0, 0.0, body_h * t);
        let r0 = target_h * (0.046 + 0.012 * ((i - 1) as f32 / stem_segs as f32 * std::f32::consts::PI).sin());
        let r1 = target_h * (0.046 + 0.012 * (t * std::f32::consts::PI).sin());
        let id = push_seg(&mut segments, parent, 0, prev, next, r0, r1, false, 0.0);
        if (3..=5).contains(&i) {
            mid_nodes.push((id, next));
        }
        parent = Some(id);
        prev = next;
    }
    // Rounded dome cap so the stem tip is not a flat-cut disk.
    let r_top = target_h * 0.046;
    let cap1_end = Vec3::new(0.0, 0.0, target_h * 0.992);
    let cap1 = push_seg(&mut segments, parent, 0, prev, cap1_end, r_top, r_top * 0.72, false, 0.0);
    let cap2_end = Vec3::new(0.0, 0.0, target_h);
    let _cap2 = push_seg(&mut segments, Some(cap1), 0, cap1_end, cap2_end, r_top * 0.72, r_top * 0.18, false, 0.0);

    let arm_count = if age < 0.30 { 1 } else { 2 + (rng.next_u64() % 2) as usize };
    for a in 0..arm_count {
        let (nid, npos) = mid_nodes[a % mid_nodes.len()];
        let ang = (a as f32 * 2.1) + rng.range_f32(-0.35, 0.35);
        let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let out = target_h * rng.range_f32(0.14, 0.22);
        let max_rise = (target_h * 0.95 - (npos.z + out * 0.80)).max(target_h * 0.10);
        let rise = (target_h * rng.range_f32(0.28, 0.44)).min(max_rise);
        let r_arm = target_h * 0.034;
        // Smooth J-curve arm: exits the stem outward, bends up into a vertical column.
        let p0 = npos;
        let ctrl = npos + dir * out + Vec3::new(0.0, 0.0, out * 0.22);
        let p_end = npos + dir * out + Vec3::new(0.0, 0.0, out * 0.80 + rise);
        let arm_steps = 6usize;
        let mut arm_parent = Some(nid);
        let mut arm_prev = p0;
        for k in 1..=arm_steps {
            let t = k as f32 / arm_steps as f32;
            let u = 1.0 - t;
            let p = p0 * (u * u) + ctrl * (2.0 * u * t) + p_end * (t * t);
            let rb = r_arm * (0.84 + 0.12 * (t * std::f32::consts::PI).sin());
            let rt = r_arm * (0.84 + 0.12 * ((t + 0.1) * std::f32::consts::PI).sin());
            let id = push_seg(&mut segments, arm_parent, 1, arm_prev, p, rb, rt, false, 0.0);
            arm_parent = Some(id);
            arm_prev = p;
        }
        // Rounded arm tip.
        let t1 = arm_prev + Vec3::new(0.0, 0.0, r_arm * 0.55);
        let t1_id = push_seg(&mut segments, arm_parent, 1, arm_prev, t1, r_arm * 0.80, r_arm * 0.55, false, 0.0);
        let t2 = t1 + Vec3::new(0.0, 0.0, r_arm * 0.45);
        let _ = push_seg(&mut segments, Some(t1_id), 1, t1, t2, r_arm * 0.55, r_arm * 0.12, false, 0.0);
    }

    let mut mesh = FloraMesh::new();
    mesh.materials.push(MaterialSpec {
        name: "saguaro_skin".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.74,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });
    let mut wood_prim = MeshPrimitive::new("saguaro_stem", 0, false);
    append_branch_tubes(
        &mut wood_prim,
        &segments,
        TubeStyle {
            base_color: [0.055, 0.105, 0.045],
            upper_color: [0.075, 0.135, 0.055],
            transition_start: 0.1,
            transition_end: 0.9,
            root_flute_amp: 0.24,
            root_flute_lobes: 14.0,
            ring_ridge_amp: 0.02,
            ring_ridge_freq: 18.0,
        },
        target_h,
    );
    // Spine clusters at areoles along the rib crests: pale straw needle fans
    // break the smooth extruded-tube silhouette and give the rib rows real
    // surface detail (each areole 5 thin spines, 1 triangle each).
    mesh.materials.push(MaterialSpec {
        name: "saguaro_spines".to_string(),
        base_color: [0.60, 0.52, 0.30, 1.0],
        roughness: 0.72,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: true,
        texture_index: None,
    });
    let mut spine_prim = MeshPrimitive::new("saguaro_spines", 1, true);
    let ribs = 14usize;
    for seg in &segments {
        let d = seg.end - seg.start;
        let len = d.length();
        if len < 1e-4 {
            continue;
        }
        let axis = d / len;
        let up_ref = if axis.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let mut u = axis.cross(up_ref).normalize_or_zero();
        if u.length_squared() < 0.1 {
            u = Vec3::X;
        }
        let v = axis.cross(u).normalize_or_zero();
        let n_areoles = ((len / 0.16).round() as usize).clamp(1, 5);
        for a in 0..n_areoles {
            let t = (a as f32 + 0.5) / n_areoles as f32;
            let center = seg.start + d * t;
            let r = seg.r_base + (seg.r_tip - seg.r_base) * t;
            let rc = r * 1.19;
            for k in 0..ribs {
                let th = (k as f32 / ribs as f32) * TAU + 0.16;
                let radial = (u * th.cos() + v * th.sin()).normalize_or_zero();
                let base = center + radial * rc;
                let tang = axis.cross(radial).normalize_or_zero();
                for _s in 0..6usize {
                    let a2 = rng.range_f32(0.0, TAU);
                    let tilt = rng.range_f32(0.35, 1.05);
                    let dir = (radial
                        + tang * (a2.cos() * tilt * 0.55)
                        + axis * (a2.sin() * tilt * 0.45 + 0.22))
                        .normalize_or_zero();
                    let slen = rng.range_f32(0.042, 0.070) * (target_h / 4.5).max(0.65);
                    let mut side = dir.cross(radial).normalize_or_zero();
                    if side.length_squared() < 0.1 {
                        side = Vec3::X;
                    }
                    let hw = 0.0046;
                    let b = spine_prim.vertices.len() as u32;
                    let sv = rng.range_f32(0.82, 1.0);
                    let col = [sv, sv * 0.92, sv * 0.74, 1.0];
                    let j = [seg.id as u16, 0, 0, 0];
                    let wt = [1.0, 0.0, 0.0, 0.0];
                    spine_prim.vertices.push(Vertex::new(base - side * hw, radial, [0.0, 0.0], col, j, wt));
                    spine_prim.vertices.push(Vertex::new(base + side * hw, radial, [1.0, 0.0], col, j, wt));
                    spine_prim.vertices.push(Vertex::new(base + dir * slen, radial, [0.5, 1.0], col, j, wt));
                    spine_prim.indices.extend_from_slice(&[b, b + 1, b + 2]);
                }
            }
        }
    }
    let wood_manifold = audit_manifold(&wood_prim.vertices, &wood_prim.indices);
    let skeleton = BotanicalSkeleton {
        species: params.species,
        age,
        season: params.season,
        segments,
    };
    mesh.primitives.push(wood_prim);
    mesh.primitives.push(spine_prim);
    let floating_leaves = audit_floating_leaves(&mesh, &skeleton, 1.6);
    GeneratedFlora {
        skeleton,
        mesh,
        wood_manifold,
        floating_leaves,
        silhouette_iou: None,
    }
}

/// 6. Joshua Tree / Desert Yucca (`Yucca brevifolia`): gnarled forked woody stems + spiky bayonet-leaf rosettes.
fn generate_joshua_yucca(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0x7054_0006);
    let age = params.age.clamp(0.15, 1.0);
    let target_h = params.height_m.unwrap_or_else(|| 1.2 + 2.8 * age);

    let mut segments = Vec::with_capacity(64);
    let mut rosette_tips: Vec<(u32, Vec3, Vec3, f32)> = Vec::new();
    // Gnarled leaning trunk: three segments with organic kinks; slim enough
    // that the bole reads as a branching yucca trunk, not a ceramic vase.
    let lean_ang = rng.range_f32(0.0, TAU);
    let lean = Vec3::new(lean_ang.cos(), lean_ang.sin(), 0.0) * (target_h * rng.range_f32(0.04, 0.08));
    let p_mid = Vec3::new(0.0, 0.0, target_h * rng.range_f32(0.34, 0.42));
    let p_mid2 = p_mid + lean + Vec3::new(0.0, 0.0, target_h * rng.range_f32(0.10, 0.14));
    let kink_ang = rng.range_f32(0.0, TAU);
    let kink = Vec3::new(kink_ang.cos(), kink_ang.sin(), 0.0) * (target_h * rng.range_f32(0.03, 0.07));
    let p_top = p_mid2 + kink + Vec3::new(0.0, 0.0, target_h * rng.range_f32(0.10, 0.16));
    let root_id = push_seg(&mut segments, None, 0, Vec3::ZERO, p_mid, target_h * 0.050, target_h * 0.040, false, 0.0);
    let trunk2 = push_seg(&mut segments, Some(root_id), 0, p_mid, p_mid2, target_h * 0.040, target_h * 0.033, false, 0.0);
    let trunk3 = push_seg(&mut segments, Some(trunk2), 0, p_mid2, p_top, target_h * 0.033, target_h * 0.026, false, 0.0);

    // one low side arm off the trunk for an irregular (non-Y) silhouette
    {
        let t = rng.range_f32(0.45, 0.85);
        let p_arm = p_mid2.lerp(p_top, t);
        let ang = rng.range_f32(0.0, TAU);
        let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let reach = target_h * rng.range_f32(0.12, 0.20);
        let max_rise = (target_h * 0.82 - p_arm.z).max(target_h * 0.08);
        let rise = (target_h * rng.range_f32(0.12, 0.24)).min(max_rise);
        let p_end = p_arm + dir * reach + Vec3::new(0.0, 0.0, rise);
        let id = push_seg(&mut segments, Some(trunk3), 1, p_arm, p_end, target_h * 0.020, target_h * 0.013, false, 0.3);
        rosette_tips.push((id, p_end, (dir * 0.45 + Vec3::Z * 0.85).normalize(), rng.range_f32(0.60, 0.80)));
    }

    // 3-4 irregular main forks: slim curved limbs with clearly separated
    // rosette heads (fork tip + secondary tip + one side head) instead of a
    // dense spiky ball sitting on a bulbous trunk
    let forks = 3usize + (rng.next_u64() % 2) as usize;
    let base_ang = rng.range_f32(0.0, TAU);
    for f in 0..forks {
        let ang = base_ang + (f as f32) * (TAU / forks as f32) + rng.range_f32(-0.45, 0.45);
        let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let reach = target_h * rng.range_f32(0.18, 0.32);
        let rise = (target_h * rng.range_f32(0.20, 0.38)).min((target_h * 0.90 - p_top.z).max(target_h * 0.10));
        let p1a = p_top + dir * (reach * 0.55) + Vec3::new(0.0, 0.0, rise * 0.45);
        let p1 = p_top + dir * reach + Vec3::new(0.0, 0.0, rise);
        let id = push_seg(&mut segments, Some(trunk3), 1, p_top, p1a, target_h * 0.026, target_h * 0.020, false, 0.3);
        let id1 = push_seg(&mut segments, Some(id), 1, p1a, p1, target_h * 0.020, target_h * 0.014, false, 0.3);
        rosette_tips.push((id1, p1, (dir * 0.35 + Vec3::Z * 0.90).normalize(), rng.range_f32(0.90, 1.15)));

        // one secondary limb per fork
        let t = rng.range_f32(0.35, 0.70);
        let p_arm = p_top.lerp(p1, t);
        let side = if rng.next_u64() % 2 == 0 { 1.0 } else { -1.0 };
        let ang2 = ang + side * rng.range_f32(0.55, 1.15);
        let dir2 = Vec3::new(ang2.cos(), ang2.sin(), 0.0);
        let reach2 = target_h * rng.range_f32(0.10, 0.19);
        let max_rise2 = (target_h * 0.94 - p_arm.z).max(target_h * 0.08);
        let rise2 = (target_h * rng.range_f32(0.12, 0.24)).min(max_rise2);
        let p2 = p_arm + dir2 * reach2 + Vec3::new(0.0, 0.0, rise2);
        let parent2 = if t < 0.5 { id } else { id1 };
        let id2 = push_seg(&mut segments, Some(parent2), 2, p_arm, p2, target_h * 0.016, target_h * 0.011, false, 0.25);
        rosette_tips.push((id2, p2, (dir2 * 0.45 + Vec3::Z * 0.85).normalize(), rng.range_f32(0.78, 1.02)));

        // one side rosette partway up the fork arm
        let tb = rng.range_f32(0.45, 0.75);
        let ang_b = ang + side * rng.range_f32(0.45, 0.95);
        let dir_b = Vec3::new(ang_b.cos(), ang_b.sin(), 0.0);
        let pb = p_top.lerp(p1, tb) + dir_b * (target_h * rng.range_f32(0.02, 0.05));
        rosette_tips.push((id1, pb, (dir_b * 0.55 + Vec3::Z * 0.80).normalize(), rng.range_f32(0.65, 0.85)));
    }

    let mut mesh = FloraMesh::new();
    mesh.materials.push(MaterialSpec {
        name: "joshua_bark".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.92,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });
    mesh.textures.push(blade_surface(SpeciesPreset::TussockGrass));
    mesh.materials.push(MaterialSpec {
        name: "joshua_blades".to_string(),
        base_color: [0.30, 0.38, 0.18, 1.0],
        roughness: 0.68,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: true,
        texture_index: Some(0),
    });

    let mut blade_prim = MeshPrimitive::new("joshua_blades", 1, true);
    for &(seg_id, tip, _, rscale) in &rosette_tips {
        let spike_len = target_h * 0.23 * rscale;
        let count = (16.0 + 16.0 * rscale) as usize;
        let rosette_tint = rng.range_f32(0.82, 1.18);
        for s in 0..count {
            // irregular bayonet clusters: random gaps (sparse blades) and
            // wider angular jitter so rosettes are not uniform aloe balls
            if rng.next_u64() % 100 < 14 {
                continue;
            }
            let theta = (s as f32 * 2.399_963) + rng.range_f32(-0.42, 0.42);
            let elev = rng.range_f32(-0.50, 1.02);
            let dir = Vec3::new(theta.cos() * elev.cos(), theta.sin() * elev.cos(), elev.sin()).normalize();
            let side = dir.cross(Vec3::Z).normalize_or_zero();
            let side = if side.length_squared() > 0.1 { side } else { Vec3::X };
            let nrm = side.cross(dir).normalize_or_zero();
            // layered rosette: drooping outer blades longer, upright inner
            // blades shorter -> reads as a rosette instead of a starburst
            let layer = 1.08 - 0.46 * ((elev + 0.50) / 1.55).clamp(0.0, 1.0);
            let blen = spike_len * layer * rng.range_f32(0.68, 1.22);
            let hw = blen * rng.range_f32(0.050, 0.072);
            let base_v = blade_prim.vertices.len() as u32;
            let j = [seg_id as u16, 0, 0, 0];
            let wt = [1.0, 0.0, 0.0, 0.0];
            let dry = rng.next_u64() % 7 == 0;
            let (col0, col1) = if dry {
                ([0.34, 0.28, 0.15, 1.0], [0.47, 0.39, 0.22, 1.0])
            } else {
                (
                    [0.19 * rosette_tint, 0.27 * rosette_tint, 0.13 * rosette_tint, 1.0],
                    [0.31 * rosette_tint, 0.39 * rosette_tint, 0.20 * rosette_tint, 1.0],
                )
            };
            // curved bayonet blade: arched mid + drooping outer tip (2 segments,
            // 5 verts / 3 tris) so rosettes read as drooping yucca tufts
            // instead of straight star spikes
            let droop = ((0.80 - elev) / 1.15).clamp(0.0, 1.0);
            let mid = tip + dir * (blen * 0.52) + Vec3::Z * (blen * 0.10 * (1.0 - droop * 0.6));
            let end = tip + dir * blen + Vec3::Z * (-blen * 0.42 * droop);
            blade_prim.vertices.push(Vertex::new(tip - side * (hw * 0.55), nrm, [0.0, 0.0], col0, j, wt));
            blade_prim.vertices.push(Vertex::new(tip + side * (hw * 0.55), nrm, [1.0, 0.0], col0, j, wt));
            blade_prim.vertices.push(Vertex::new(mid - side * hw, nrm, [0.0, 0.5], col0, j, wt));
            blade_prim.vertices.push(Vertex::new(mid + side * hw, nrm, [1.0, 0.5], col0, j, wt));
            blade_prim.vertices.push(Vertex::new(end, nrm, [0.5, 1.0], col1, j, wt));
            blade_prim.indices.extend_from_slice(&[
                base_v, base_v + 1, base_v + 3,
                base_v, base_v + 3, base_v + 2,
                base_v + 2, base_v + 3, base_v + 4,
            ]);
        }
        // dead-leaf skirt under each rosette (drooping brown bayonets)
        for s in 0..8usize {
            if rng.next_u64() % 100 < 15 {
                continue;
            }
            let theta = (s as f32 * 2.399_963) + rng.range_f32(-0.35, 0.35);
            let elev = rng.range_f32(-1.0, -0.30);
            let dir = Vec3::new(theta.cos() * elev.cos(), theta.sin() * elev.cos(), elev.sin()).normalize();
            let side = dir.cross(Vec3::Z).normalize_or_zero();
            let side = if side.length_squared() > 0.1 { side } else { Vec3::X };
            let nrm = side.cross(dir).normalize_or_zero();
            let sl = spike_len * rng.range_f32(0.60, 0.95);
            let hw = sl * 0.065;
            let base_v = blade_prim.vertices.len() as u32;
            let j = [seg_id as u16, 0, 0, 0];
            let wt = [1.0, 0.0, 0.0, 0.0];
            let col0 = [0.16, 0.11, 0.06, 1.0];
            let col1 = [0.24, 0.16, 0.09, 1.0];
            blade_prim.vertices.push(Vertex::new(tip - side * hw, nrm, [0.0, 0.0], col0, j, wt));
            blade_prim.vertices.push(Vertex::new(tip + side * hw, nrm, [1.0, 0.0], col0, j, wt));
            blade_prim.vertices.push(Vertex::new(tip + dir * sl, nrm, [0.5, 1.0], col1, j, wt));
            blade_prim.indices.extend_from_slice(&[base_v, base_v + 1, base_v + 2]);
        }
    }

    enforce_allometry_and_pipe_model(&mut segments, 2.4, 6.5e9, 720.0, 4.1);
    let mut wood_prim = MeshPrimitive::new("joshua_wood", 0, false);
    append_branch_tubes(
        &mut wood_prim,
        &segments,
        TubeStyle {
            base_color: [0.26, 0.23, 0.19],
            upper_color: [0.32, 0.28, 0.22],
            transition_start: 0.2,
            transition_end: 0.8,
            // whole-trunk vertical fibrous furrows (lobes >= 10 triggers
            // flute_whole in tube.rs) + subtle transverse cracks; the old
            // 0.10/14 ring ridge read as a beaded tube
            root_flute_amp: 0.18,
            root_flute_lobes: 12.0,
            ring_ridge_amp: 0.025,
            ring_ridge_freq: 26.0,
        },
        target_h,
    );
    let wood_manifold = audit_manifold(&wood_prim.vertices, &wood_prim.indices);
    let skeleton = BotanicalSkeleton {
        species: params.species,
        age,
        season: params.season,
        segments,
    };
    mesh.primitives.push(wood_prim);
    mesh.primitives.push(blade_prim);
    let floating_leaves = audit_floating_leaves(&mesh, &skeleton, 1.6);
    GeneratedFlora {
        skeleton,
        mesh,
        wood_manifold,
        floating_leaves,
        silhouette_iou: None,
    }
}

/// 7. Desert Creosote Shrub (`Larrea tridentata`): airy multi-stemmed arid scrub bush.
fn generate_creosote_shrub(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0xC8E0_0007);
    let age = params.age.clamp(0.1, 1.0);
    let target_h = params.height_m.unwrap_or_else(|| 0.65 + 0.95 * age);

    let mut segments = Vec::with_capacity(80);
    let mut tips = Vec::new();
    let root_id = push_seg(
        &mut segments,
        None,
        0,
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, target_h * 0.12),
        target_h * 0.065,
        target_h * 0.050,
        false,
        0.0,
    );
    // per-seed clump habit: stem count / reach / leaf density vary so two
    // creosote instances from different seeds read as distinct shrubs
    let n_stems = 8usize + (rng.next_u64() % 6) as usize;
    let clump_scale = rng.range_f32(0.86, 1.14);
    let n_leaves = 9usize + (rng.next_u64() % 6) as usize;
    for s in 0..n_stems {
        let ang = (s as f32 / n_stems as f32) * TAU + rng.range_f32(-0.28, 0.28);
        let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let reach = target_h * rng.range_f32(0.50, 0.92) * clump_scale;
        let p0 = Vec3::new(0.0, 0.0, target_h * 0.10);
        let p1 = p0 + dir * (reach * 0.48) + Vec3::new(0.0, 0.0, target_h * rng.range_f32(0.32, 0.54));
        let p2 = p0 + dir * reach + Vec3::new(0.0, 0.0, target_h * rng.range_f32(0.62, 0.96));
        let s1 = push_seg(&mut segments, Some(root_id), 1, p0, p1, target_h * 0.022, target_h * 0.015, false, 0.25);
        let s2 = push_seg(&mut segments, Some(s1), 2, p1, p2, target_h * 0.015, target_h * 0.008, false, 0.35);
        // Airy multi-tier foliage along mid/outer stems + one side twig per
        // stem: small leaf clusters spaced along visible dark twigs (creosote
        // reads twiggy/olive, not as one dense round blob).
        let p_mid = p1.lerp(p2, 0.52);
        tips.push((s1, p1, (dir * 0.7 + Vec3::Z * 0.7).normalize(), target_h * 0.31 * clump_scale));
        tips.push((s2, p_mid, (dir * 0.6 + Vec3::Z * 0.8).normalize(), target_h * 0.33 * clump_scale));
        tips.push((s2, p2, (dir * 0.5 + Vec3::Z * 0.85).normalize(), target_h * 0.35 * clump_scale));
        // side twig off the outer half of the stem
        let tw_side = if s % 2 == 0 { 1.0 } else { -1.0 };
        let ang_tw = ang + tw_side * rng.range_f32(0.55, 1.05);
        let dir_tw = Vec3::new(ang_tw.cos(), ang_tw.sin(), 0.0);
        let p_tw0 = p_mid.lerp(p2, rng.range_f32(0.10, 0.40));
        let p_tw1 = p_tw0
            + dir_tw * (reach * rng.range_f32(0.28, 0.42))
            + Vec3::new(0.0, 0.0, target_h * rng.range_f32(0.10, 0.22));
        let s3 = push_seg(&mut segments, Some(s2), 3, p_tw0, p_tw1, target_h * 0.010, target_h * 0.006, false, 0.3);
        let p_tw_mid = p_tw0.lerp(p_tw1, 0.55);
        tips.push((s3, p_tw_mid, (dir_tw * 0.6 + Vec3::Z * 0.8).normalize(), target_h * 0.29 * clump_scale));
        tips.push((s3, p_tw1, (dir_tw * 0.5 + Vec3::Z * 0.85).normalize(), target_h * 0.32 * clump_scale));
    }

    enforce_allometry_and_pipe_model(&mut segments, 2.4, 7.5e9, 740.0, 4.1);

    let mut mesh = FloraMesh::new();
    mesh.materials.push(MaterialSpec {
        name: "creosote_shrub_bark".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.88,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });
    let mut wood_prim = MeshPrimitive::new("creosote_shrub_wood", 0, false);
    append_branch_tubes(
        &mut wood_prim,
        &segments,
        TubeStyle {
            base_color: [0.34, 0.30, 0.23],
            upper_color: [0.42, 0.37, 0.28],
            transition_start: 0.2,
            transition_end: 0.8,
            root_flute_amp: 0.08,
            root_flute_lobes: 4.0,
            ring_ridge_amp: 0.0,
            ring_ridge_freq: 0.0,
        },
        target_h,
    );
    let wood_manifold = audit_manifold(&wood_prim.vertices, &wood_prim.indices);

    mesh.materials.push(MaterialSpec {
        name: "creosote_shrub_foliage".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.80,
        metallic: 0.0,
        // thin 3D leaf volume: Mask (cutout) lets the renderer apply the
        // leaf transmission path (translucent mix + shadow transmission) so
        // dense self-shadowed leaf clusters stay green from any sun angle.
        alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
        double_sided: true,
        texture_index: None,
    });
    let mut leaf_prim = MeshPrimitive::new("creosote_shrub_leaves", 1, true);
    let leaf_on = params.season != Season::Winter || params.species.keeps_winter_foliage();
    if leaf_on {
        for &(seg_id, pos, dir, size) in &tips {
            // 3D leaf volume: many folded diamond leaves scattered in a
            // 3D shell around each tip (no big alpha cards -> no card
            // self-shadow / dark blue-grey patch artifacts). Each leaf gets
            // its own UV cell so the exporter's vertex-colour bake keeps the
            // per-leaf tint variation instead of averaging one flat colour.
            for _l in 0..n_leaves {
                let theta = rng.range_f32(0.0, TAU);
                let zc = rng.range_f32(-0.45, 1.0);
                let rxy = (1.0 - zc * zc).max(0.0).sqrt();
                let off_dir = Vec3::new(theta.cos() * rxy, theta.sin() * rxy, zc);
                // bias toward the outer shell so the silhouette is leafy and
                // the interior stays airy (less leaf-on-leaf shadow crush)
                let rr = 0.38 + 0.62 * rng.range_f32(0.0, 1.0).sqrt();
                let off = off_dir * (size * rr);
                let base = pos + off + dir * (size * 0.08);
                let mut ldir = off_dir * 0.8
                    + dir * 0.35
                    + Vec3::new(
                        rng.range_f32(-0.25, 0.25),
                        rng.range_f32(-0.25, 0.25),
                        rng.range_f32(-0.10, 0.35),
                    );
                if ldir.length_squared() < 1e-4 {
                    ldir = Vec3::Z;
                }
                let ldir = ldir.normalize();
                let side0 = ldir.cross(Vec3::Z).normalize_or_zero();
                let side0 = if side0.length_squared() > 0.1 { side0 } else { Vec3::X };
                // random roll around the leaf axis so leaf planes face many
                // directions (all-horizontal leaves were seen edge-on from a
                // low camera and read as dark slivers)
                let roll = rng.range_f32(0.0, std::f32::consts::PI);
                let side = (side0 * roll.cos() + ldir.cross(side0) * roll.sin())
                    .normalize_or_zero();
                let side = if side.length_squared() > 0.1 { side } else { side0 };
                let nrm = side.cross(ldir).normalize_or_zero();
                let llen = size * rng.range_f32(0.24, 0.40);
                let hw = llen * rng.range_f32(0.20, 0.29);
                let tint = rng.range_f32(0.0, 1.0);
                let c0 = [0.40 + 0.08 * tint, 0.54 + 0.10 * tint, 0.24 + 0.05 * tint, 1.0];
                let c1 = [0.60 + 0.12 * tint, 0.76 + 0.14 * tint, 0.34 + 0.07 * tint, 1.0];
                let j = [seg_id as u16, 0, 0, 0];
                let wt = [1.0, 0.0, 0.0, 0.0];
                // unique UV cell per leaf (44x44 grid)
                let cell = leaf_prim.vertices.len() / 4;
                let cu = (cell % 44) as f32 / 44.0 + 0.0114;
                let cv = ((cell / 44) % 44) as f32 / 44.0 + 0.0114;
                let hu = 0.0095;
                let hv = 0.0095;
                let mid = base + ldir * (llen * 0.45);
                let tip = base + ldir * llen;
                let b = leaf_prim.vertices.len() as u32;
                leaf_prim.vertices.push(Vertex::new(base, nrm, [cu, cv - hv], c0, j, wt));
                leaf_prim.vertices.push(Vertex::new(mid - side * hw, nrm, [cu - hu, cv], c0, j, wt));
                leaf_prim.vertices.push(Vertex::new(mid + side * hw, nrm, [cu + hu, cv], c0, j, wt));
                leaf_prim.vertices.push(Vertex::new(tip, nrm, [cu, cv + hv], c1, j, wt));
                leaf_prim.indices.extend_from_slice(&[b, b + 1, b + 2, b + 1, b + 3, b + 2]);
            }
        }
    }
    let skeleton = BotanicalSkeleton {
        species: params.species,
        age,
        season: params.season,
        segments,
    };
    mesh.primitives.push(wood_prim);
    mesh.primitives.push(leaf_prim);
    let floating_leaves = audit_floating_leaves(&mesh, &skeleton, 1.6);
    GeneratedFlora {
        skeleton,
        mesh,
        wood_manifold,
        floating_leaves,
        silhouette_iou: None,
    }
}

/// 8. Mediterranean Maquis / Chaparral Bush (`Pistacia lentiscus`): dense dark-olive dome shrub.
fn generate_maquis_shrub(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0xAA01_0008);
    let age = params.age.clamp(0.1, 1.0);
    let target_h = params.height_m.unwrap_or_else(|| 0.75 + 1.15 * age);

    let mut segments = Vec::with_capacity(96);
    let mut tips = Vec::new();
    let root_id = push_seg(
        &mut segments,
        None,
        0,
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, target_h * 0.16),
        target_h * 0.08,
        target_h * 0.06,
        false,
        0.0,
    );
    for s in 0..8usize {
        let ang = (s as f32 / 8.0) * TAU + rng.range_f32(-0.25, 0.25);
        let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let reach = target_h * rng.range_f32(0.75, 1.10);
        let p0 = Vec3::new(0.0, 0.0, target_h * 0.14);
        let p1 = p0 + dir * (reach * 0.55) + Vec3::new(0.0, 0.0, target_h * rng.range_f32(0.32, 0.52));
        let p2 = p0 + dir * reach + Vec3::new(0.0, 0.0, target_h * rng.range_f32(0.45, 0.78));
        let s1 = push_seg(&mut segments, Some(root_id), 1, p0, p1, target_h * 0.036, target_h * 0.024, false, 0.45);
        let s2 = push_seg(&mut segments, Some(s1), 2, p1, p2, target_h * 0.024, target_h * 0.013, false, 0.65);
        tips.push((s1, p1, (dir * 0.5 + Vec3::Z * 0.85).normalize(), target_h * 0.44));
        tips.push((s2, p2, (dir * 0.75 + Vec3::Z * 0.65).normalize(), target_h * 0.48));
    }

    enforce_allometry_and_pipe_model(&mut segments, 2.5, 8.8e9, 780.0, 4.2);
    let tex = shoot_texture(SpeciesPreset::LiveOak, params.season, [56, 86, 42], params.seed ^ 0xAA01);
    build_card_flora(
        "maquis_shrub",
        params,
        segments,
        &tips,
        target_h,
        TubeStyle {
            base_color: [0.22, 0.18, 0.14],
            upper_color: [0.28, 0.24, 0.19],
            transition_start: 0.2,
            transition_end: 0.8,
            root_flute_amp: 0.12,
            root_flute_lobes: 4.0,
            ring_ridge_amp: 0.0,
            ring_ridge_freq: 0.0,
        },
        tex,
        [0.42, 0.62, 0.28],
        [0.58, 0.76, 0.36],
        4,
        &mut rng,
    )
}

/// Shared wide multi-tuft curved-blade carpet builder for eye-level ground cover
/// (`MeadowGrassSeedhead`, `MarshReed`, `ArcticSedge`) — eliminates discrete polka-dot clumps!
#[allow(clippy::too_many_arguments)]
fn build_blade_clump(
    name: &str,
    params: &TreeParams,
    target_h: f32,
    blade_count: usize,
    sub_tufts: usize,
    patch_radius_m: f32,
    blade_width_ratio: f32,
    reach_range: (f32, f32),
    droop_range: (f32, f32),
    base_col: Vec3,
    tip_col: Vec3,
    add_seedheads: bool,
    seed_xor: u64,
) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ seed_xor);
    let age = params.age.clamp(0.1, 1.0);
    let mut segments = Vec::with_capacity(4);
    let tuft_id = push_seg(
        &mut segments,
        None,
        0,
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, target_h * 0.12),
        target_h * 0.08,
        target_h * 0.05,
        false,
        0.0,
    );

    let mut mesh = FloraMesh::new();
    mesh.materials.push(MaterialSpec {
        name: format!("{name}_base"),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.92,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });
    mesh.textures.push(blade_surface(SpeciesPreset::TussockGrass));
    mesh.materials.push(MaterialSpec {
        name: format!("{name}_blades"),
        base_color: [
            (base_col.x + tip_col.x) * 0.5,
            (base_col.y + tip_col.y) * 0.5,
            (base_col.z + tip_col.z) * 0.5,
            1.0,
        ],
        roughness: 0.62,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: true,
        texture_index: Some(0),
    });

    // Generate organically spaced sub-tuft centers across `patch_radius_m` + coherent gentle wind lean
    let n_tufts = sub_tufts.max(1);
    let mut centers = Vec::with_capacity(n_tufts);
    centers.push(Vec3::ZERO);
    for t_idx in 1..n_tufts {
        let a = (t_idx as f32 * 2.399_963) + rng.range_f32(-0.35, 0.35);
        let r = patch_radius_m * ((t_idx as f32 / n_tufts as f32).sqrt() * rng.range_f32(0.72, 1.05));
        centers.push(Vec3::new(a.cos() * r, a.sin() * r, 0.0));
    }
    let wind_ang = rng.range_f32(0.0, TAU);
    let wind_dir = Vec3::new(wind_ang.cos(), wind_ang.sin(), 0.0);
    let dry_straw = Vec3::new(0.68, 0.56, 0.24);

    let mut blade_prim = MeshPrimitive::new(format!("{name}_blades"), 1, true);
    for b in 0..blade_count {
        let center = centers[b % n_tufts];
        let ang = (b as f32 * 2.399_963) + rng.range_f32(-0.26, 0.26);
        let raw_dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let dir = (raw_dir * 0.78 + wind_dir * 0.28).normalize_or_zero();
        let side = Vec3::new(-dir.y, dir.x, 0.0);
        let rad = target_h * rng.range_f32(0.02, 0.22);
        let p0 = center + raw_dir * rad + Vec3::new(0.0, 0.0, 0.01);
        let h = target_h * rng.range_f32(0.56, 1.22);
        let reach = h * rng.range_f32(reach_range.0, reach_range.1);
        let p1 = p0 + dir * (reach * 0.44) + Vec3::new(0.0, 0.0, h * 0.88);
        let p2 = p0 + dir * reach + Vec3::new(0.0, 0.0, h * rng.range_f32(droop_range.0, droop_range.1));
        let w0 = target_h * blade_width_ratio * rng.range_f32(0.80, 1.20);
        // Natural per-blade straw/fresh-green diversity
        let dry_mix = if b % 3 == 0 { rng.range_f32(0.35, 0.78) } else { rng.range_f32(0.0, 0.22) };
        let b_tip = tip_col.lerp(dry_straw, dry_mix);
        let b_base = base_col.lerp(dry_straw * 0.55, dry_mix * 0.65);

        let segs = 4usize;
        let base_v = blade_prim.vertices.len() as u32;
        for s in 0..=segs {
            let t = s as f32 / segs as f32;
            let pc = p0 * (1.0 - t).powi(2) + p1 * (2.0 * (1.0 - t) * t) + p2 * (t * t);
            // Flare slightly near t=0.82 when `add_seedheads` is enabled to form golden grass panicles!
            let panicle_bump = if add_seedheads && b % 3 == 0 && t > 0.70 {
                1.0 + 1.45 * ((t - 0.70) / 0.30 * std::f32::consts::PI).sin().max(0.0)
            } else {
                1.0
            };
            let hw = w0 * (1.0 - t * 0.88) * panicle_bump;
            let col = if add_seedheads && b % 3 == 0 && t > 0.70 {
                b_tip.lerp(Vec3::new(0.78, 0.68, 0.34), 0.78)
            } else {
                b_base.lerp(b_tip, t)
            };
            let nrm = (Vec3::Z * 0.70 + dir * 0.70).normalize();
            let j = [tuft_id as u16, 0, 0, 0];
            let wt = [1.0, 0.0, 0.0, 0.0];
            blade_prim.vertices.push(Vertex::new(pc - side * hw, nrm, [0.0, t], [col.x, col.y, col.z, 1.0], j, wt));
            blade_prim.vertices.push(Vertex::new(pc + side * hw, nrm, [1.0, t], [col.x, col.y, col.z, 1.0], j, wt));
        }
        for s in 0..segs {
            let a = base_v + (s * 2) as u32;
            let nb = a + 2;
            blade_prim.indices.extend_from_slice(&[a, a + 1, nb + 1, a, nb + 1, nb]);
        }
    }

    enforce_allometry_and_pipe_model(&mut segments, 2.3, 1.6e9, 700.0, 4.1);
    let mut wood_prim = MeshPrimitive::new(format!("{name}_base"), 0, false);
    append_branch_tubes(
        &mut wood_prim,
        &segments,
        TubeStyle {
            base_color: [0.18, 0.16, 0.09],
            upper_color: [0.24, 0.25, 0.11],
            transition_start: 0.1,
            transition_end: 0.9,
            root_flute_amp: 0.05,
            root_flute_lobes: 3.0,
            ring_ridge_amp: 0.0,
            ring_ridge_freq: 0.0,
        },
        target_h,
    );
    let wood_manifold = audit_manifold(&wood_prim.vertices, &wood_prim.indices);
    let skeleton = BotanicalSkeleton {
        species: params.species,
        age,
        season: params.season,
        segments,
    };
    mesh.primitives.push(wood_prim);
    mesh.primitives.push(blade_prim);
    let max_reach = (patch_radius_m + target_h * 1.85).max(2.2);
    let floating_leaves = audit_floating_leaves(&mesh, &skeleton, max_reach);
    GeneratedFlora {
        skeleton,
        mesh,
        wood_manifold,
        floating_leaves,
        silhouette_iou: None,
    }
}

/// 9. Tall Meadow Grass Carpet with Golden Seedheads (Image 8 eye-level foreground grass).
fn generate_meadow_grass_seedhead(params: &TreeParams) -> GeneratedFlora {
    let target_h = params.height_m.unwrap_or_else(|| 0.45 + 0.55 * params.age.clamp(0.1, 1.0));
    let tip = match params.season {
        Season::Autumn | Season::Winter => Vec3::new(0.68, 0.56, 0.24),
        _ => Vec3::new(0.46, 0.54, 0.18),
    };
    build_blade_clump(
        "meadow_grass_seedhead",
        params,
        target_h,
        85,
        5,
        target_h * 1.15,
        0.020,
        (0.28, 0.68),
        (0.55, 0.96),
        Vec3::new(0.14, 0.24, 0.07),
        tip,
        true,
        0x5EED_0009,
    )
}

/// 10. Wetland Marsh Reed (`Phragmites`): tall upright riverside & flooded-grassland rushes.
fn generate_marsh_reed(params: &TreeParams) -> GeneratedFlora {
    let target_h = params.height_m.unwrap_or_else(|| 0.95 + 0.95 * params.age.clamp(0.1, 1.0));
    build_blade_clump(
        "marsh_reed",
        params,
        target_h,
        56,
        4,
        target_h * 0.62,
        0.018,
        (0.12, 0.36),
        (0.84, 1.06),
        Vec3::new(0.16, 0.26, 0.09),
        Vec3::new(0.48, 0.44, 0.22),
        true,
        0x8EED_0010,
    )
}

/// 11. Arctic Tundra Sedge (`Carex`): wide wind-swept hardy olive-gold sedge drift poking through snow.
fn generate_arctic_sedge(params: &TreeParams) -> GeneratedFlora {
    let target_h = params.height_m.unwrap_or_else(|| 0.22 + 0.28 * params.age.clamp(0.1, 1.0));
    build_blade_clump(
        "arctic_sedge",
        params,
        target_h,
        56,
        4,
        target_h * 1.95,
        0.028,
        (0.44, 0.90),
        (0.30, 0.62),
        Vec3::new(0.18, 0.22, 0.10),
        Vec3::new(0.56, 0.50, 0.24),
        false,
        0x5ED6_0011,
    )
}
