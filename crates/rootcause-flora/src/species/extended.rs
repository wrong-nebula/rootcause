//! Extended Hero Tree & Ground-Cover Understory Species:
//! - Trees: `CoastalRedwood`, `SilverBirch`, `JapaneseMaple`, `WeepingWillow`
//! - Understory: `Fern`, `AlpineShrub`, `TussockGrass`
//!
//! Every species produces deterministic, watertight (`NM=0`) woody/stem geometry,
//! zero floating foliage (`audit_floating_leaves == 0`), and McMahon-safe biomechanics.

use crate::blueprint::audit_floating_leaves;
use crate::foliage::{
    append_folded_spray_card, original::{blade_surface, fern_frond, shoot_texture},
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
use std::f32::consts::{PI, TAU};

/// Dispatch generator for the 4 new hero tree species and 3 ground-cover understory archetypes.
pub fn generate_extended(params: &TreeParams) -> GeneratedFlora {
    match params.species {
        SpeciesPreset::CoastalRedwood => generate_coastal_redwood(params),
        SpeciesPreset::SilverBirch => generate_silver_birch(params),
        SpeciesPreset::JapaneseMaple => generate_japanese_maple(params),
        SpeciesPreset::WeepingWillow => generate_weeping_willow(params),
        SpeciesPreset::Fern => generate_fern(params),
        SpeciesPreset::AlpineShrub => generate_alpine_shrub(params),
        SpeciesPreset::TussockGrass => generate_tussock_grass(params),
        SpeciesPreset::LawnGrass => generate_lawn_grass(params),
        _ => unreachable!("handled by primary species modules"),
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

fn build_standard_tree_mesh(
    name_prefix: &str,
    params: &TreeParams,
    mut segments: Vec<BranchSegment>,
    tips: &[(u32, Vec3, Vec3, f32)],
    target_h: f32,
    tube_style: TubeStyle,
    foliage_tex: rootcause_core::TextureImage,
    card_tint_a: [f32; 3],
    card_tint_b: [f32; 3],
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
    let conifer = matches!(
        params.species,
        SpeciesPreset::CoastalRedwood
            | SpeciesPreset::NorwaySpruce
            | SpeciesPreset::EuropeanLarch
            | SpeciesPreset::ScotsPine
            | SpeciesPreset::AlpineShrub
    );
    for &(seg_id, pos, dir, size) in leafy_tips {
        // Cluster 4 intersecting/angled spray cards per terminal twig for rich, full botanical canopies
        let base_fwd = dir.normalize_or_zero();
        let side = base_fwd.cross(Vec3::Z).normalize_or_zero();
        let side = if side.length_squared() > 0.2 { side } else { Vec3::X };
        let up = side.cross(base_fwd).normalize_or_zero();

        // conifers: 5 smaller pads tilted more steeply up/down so whorls read
        // as drooping boughs; broadleaf: 14 overlapping clusters per tip:
        // 6 smaller darker inner cards give the crown interior depth and
        // 8 brighter outer cards keep the sunlit leaf silhouette
        let n_cards = if conifer { 5usize } else { 14usize };
        for cl in 0..n_cards {
            let inner = !conifer && cl < 6;
            let t = rng.next_f32();
            let base_tint = [
                card_tint_a[0] + (card_tint_b[0] - card_tint_a[0]) * t,
                card_tint_a[1] + (card_tint_b[1] - card_tint_a[1]) * t,
                card_tint_a[2] + (card_tint_b[2] - card_tint_a[2]) * t,
            ];
            // per-card hue/value jitter (cool->warm) so each leaf cluster in a
            // canopy differs instead of one flat painted colour; inner cards
            // sit in shade (darker) to give the crown interior volume
            let jit = if inner {
                rng.range_f32(0.56, 0.84)
            } else {
                rng.range_f32(0.86, 1.16)
            };
            let warm = rng.range_f32(-0.05, 0.07);
            let tint = [
                (base_tint[0] * jit * (1.0 + warm)).clamp(0.0, 1.0),
                (base_tint[1] * jit * (1.0 + 0.35 * warm)).clamp(0.0, 1.0),
                (base_tint[2] * jit * (1.0 - 0.55 * warm)).clamp(0.0, 1.0),
                1.0,
            ];
            let yaw_off = (cl as f32 * (TAU / n_cards as f32)) + rng.range_f32(-0.42, 0.42);
            let (fwd_lo, fwd_hi, up_amp) = if conifer { (-0.42, 0.18, 0.62) } else { (-0.22, 0.32, 0.38) };
            let fwd_c = (base_fwd * yaw_off.cos() + side * yaw_off.sin() + up * rng.range_f32(fwd_lo, fwd_hi))
                .normalize_or_zero();
            let up_c = (Vec3::Z + side * rng.range_f32(-up_amp, up_amp)
                + base_fwd * rng.range_f32(-0.18, 0.18))
                .normalize_or_zero();
            let (off_s, off_f, off_u) = if conifer {
                (0.14, (-0.14, 0.08), 0.12)
            } else if inner {
                (0.07, (-0.07, 0.04), 0.07)
            } else {
                (0.16, (-0.14, 0.08), 0.12)
            };
            let offset = (side * rng.range_f32(-off_s, off_s)
                + base_fwd * rng.range_f32(off_f.0, off_f.1)
                + up * rng.range_f32(-off_u, off_u))
                * size;
            let sz_c = (size * rng.range_f32(if inner { 0.64 } else { 0.76 }, if inner { 0.90 } else { 1.04 }))
                .min(if conifer { 1.02 } else { 1.15 });
            // random roll around the card forward axis: breaks the repeated
            // upright card orientation so canopy silhouettes read leafier
            let roll = rng.range_f32(-0.85, 0.85);
            let cross_up = fwd_c.cross(up_c).normalize_or_zero();
            let up_roll = (up_c * roll.cos() + cross_up * roll.sin()).normalize_or_zero();
            let _v0 = fol_prim.vertices.len();
            append_folded_spray_card(
                &mut fol_prim,
                pos + offset,
                fwd_c,
                up_roll,
                sz_c * 1.12,
                sz_c * rng.range_f32(0.88, 1.08),
                sz_c * 0.18,
                tint,
                seg_id as u16,
            );
            // mirror the leaf spray UVs on ~40% of cards so the same atlas
            // reads as a different cluster shape across the crown
            if rng.next_u64() % 100 < 40 {
                for _v in &mut fol_prim.vertices[_v0..] {
                    _v.uv[0] = 1.0 - _v.uv[0];
                }
            }
        }
    }

    if !leaf_on {
        for segment in &mut segments {
            segment.foliage_mass_kg = 0.;
        }
    }
    let skeleton = BotanicalSkeleton {
        species: params.species,
        age: params.age.clamp(0.05, 1.0),
        season: params.season,
        segments,
    };
    mesh.primitives.push(wood_prim);
    if leaf_on {
        mesh.textures.push(foliage_tex);
        mesh.materials.push(MaterialSpec {
            name: format!("{name_prefix}_foliage"),
            base_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.66,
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

/// 1. Coastal Redwood (`Sequoia sempervirens`): towering fluted cinnamon trunk + tiered conical needle spire.
fn generate_coastal_redwood(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0x5E00_01A0_0001);
    let age = params.age.clamp(0.05, 1.0);
    let target_h = params
        .height_m
        .unwrap_or_else(|| 9.0 + 22.0 * age.powf(0.88));

    let mut segments = Vec::with_capacity(320);
    let mut tips = Vec::new();

    // Tall straight fluted trunk
    let trunk_steps = 14usize;
    let mut cur = Vec3::ZERO;
    let mut parent = None;
    let mut trunk_ids = Vec::with_capacity(trunk_steps);
    let mut trunk_pts = Vec::with_capacity(trunk_steps + 1);
    trunk_pts.push(cur);

    for step in 0..trunk_steps {
        let t0 = step as f32 / trunk_steps as f32;
        let t1 = (step + 1) as f32 / trunk_steps as f32;
        let dz = target_h / trunk_steps as f32;
        let sway_x = (t1 * PI * 1.4).sin() * target_h * 0.008 + rng.range_f32(-0.04, 0.04);
        let sway_y = (t1 * PI * 1.1).cos() * target_h * 0.008 + rng.range_f32(-0.04, 0.04);
        let next = Vec3::new(cur.x + sway_x, cur.y + sway_y, t1 * target_h);
        let r0 = target_h * 0.036 * (1.0 - 0.88 * t0).max(0.08);
        let r1 = target_h * 0.036 * (1.0 - 0.88 * t1).max(0.05);
        let _ = dz;
        let id = push_seg(&mut segments, parent, 0, cur, next, r0, r1, false, 0.0);
        trunk_ids.push(id);
        trunk_pts.push(next);
        parent = Some(id);
        cur = next;
    }

    // 7 heavy fluted root buttresses
    for k in 0..7usize {
        let ang = (k as f32 / 7.0) * TAU + rng.range_f32(-0.18, 0.18);
        let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let start = Vec3::new(0.0, 0.0, target_h * 0.075);
        let end = dir * (target_h * 0.095) + Vec3::new(0.0, 0.0, -0.18);
        push_seg(
            &mut segments,
            Some(trunk_ids[0]),
            1,
            start,
            end,
            target_h * 0.017,
            target_h * 0.007,
            false,
            0.0,
        );
    }

    // Conical spire of irregular drooping whorls from 26% height to apex
    let whorls = 13usize;
    for w in 0..whorls {
        let jf = rng.range_f32(-0.022, 0.022);
        let frac = (0.26 + 0.72 * (w as f32 / (whorls - 1) as f32) + jf).clamp(0.24, 0.985);
        let seg_idx = ((frac * trunk_steps as f32).floor() as usize).min(trunk_steps - 1);
        let anchor = trunk_pts[seg_idx + 1];
        let cone_t = 1.0 - (frac - 0.25) / 0.75;
        let limb_len = target_h * (0.07 + 0.16 * cone_t.powf(0.85)) * rng.range_f32(0.84, 1.16);
        let limbs_in_whorl = if w < 8 { 6 } else { 5 };
        let phase = w as f32 * 0.72 + rng.range_f32(-0.30, 0.30);

        for k in 0..limbs_in_whorl {
            let ang = phase + (k as f32 / limbs_in_whorl as f32) * TAU + rng.range_f32(-0.22, 0.22);
            let horiz = Vec3::new(ang.cos(), ang.sin(), 0.0);
            let mid = anchor + horiz * (limb_len * 0.55) + Vec3::new(0.0, 0.0, -limb_len * 0.20);
            let tip = anchor + horiz * limb_len + Vec3::new(0.0, 0.0, -limb_len * 0.15 + rng.range_f32(-0.04, 0.04));
            let r_b = (limb_len * 0.055).max(0.032);
            let id1 = push_seg(
                &mut segments,
                Some(trunk_ids[seg_idx]),
                1,
                anchor,
                mid,
                r_b,
                r_b * 0.68,
                false,
                2.5,
            );
            let id2 = push_seg(
                &mut segments,
                Some(id1),
                2,
                mid,
                tip,
                r_b * 0.68,
                r_b * 0.35,
                false,
                4.0,
            );
            let pad = (limb_len * 0.34).clamp(0.55, 1.25);
            tips.push((id1, anchor.lerp(mid, 0.62), (horiz + Vec3::Z * 0.05).normalize(), pad * 0.80));
            tips.push((id1, mid, (horiz + Vec3::Z * 0.12).normalize(), pad * 0.90));
            tips.push((id2, tip, (horiz + Vec3::Z * 0.18).normalize(), pad));
            // Real woody side feather twigs anchoring side needle pads cleanly
            let side = Vec3::new(-horiz.y, horiz.x, 0.0);
            let branch_hub = mid.lerp(tip, 0.52);
            for sgn in [-1.0f32, 1.0] {
                let twig_p = branch_hub + side * (sgn * limb_len * 0.24);
                let tw_dir = (horiz * 0.65 + side * sgn * 0.75).normalize();
                let id_tw = push_seg(
                    &mut segments,
                    Some(id2),
                    3,
                    branch_hub,
                    twig_p,
                    (r_b * 0.35).max(0.012),
                    0.008,
                    false,
                    1.6,
                );
                tips.push((id_tw, twig_p, tw_dir, pad * 0.78));
            }
        }
    }
    // Crown leader apex needles
    tips.push((
        *trunk_ids.last().unwrap(),
        cur,
        Vec3::Z,
        (target_h * 0.09).clamp(0.7, 1.8),
    ));

    enforce_allometry_and_pipe_model(&mut segments, 2.5, 8.8e9, 720.0, 4.35);
    let tex = shoot_texture(params.species, params.season, [58, 103, 72], params.seed ^ 0x9911);
    build_standard_tree_mesh(
        "coastal_redwood",
        params,
        segments,
        &tips,
        target_h,
        TubeStyle {
            base_color: [0.24, 0.095, 0.055],
            upper_color: [0.36, 0.145, 0.078],
            transition_start: 0.18,
            transition_end: 0.75,
            root_flute_amp: 0.24,
            root_flute_lobes: 7.0,
            ring_ridge_amp: 0.0,
            ring_ridge_freq: 0.0,
        },
        tex,
        [0.72, 0.88, 0.78],
        [0.88, 1.00, 0.86],
        &mut rng,
    )
}

/// 2. Silver Birch (`Betula pendula`): chalk-white papery bark, dark basal collar, airy weeping twigs.
fn generate_silver_birch(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0xB18C_0002);
    let age = params.age.clamp(0.05, 1.0);
    let target_h = params
        .height_m
        .unwrap_or_else(|| 4.5 + 9.5 * age.powf(0.84));

    let mut segments = Vec::with_capacity(260);
    let mut tips = Vec::new();

    // Graceful slightly curving white trunk
    let steps = 11usize;
    let mut cur = Vec3::ZERO;
    let mut parent = None;
    let mut trunk_ids = Vec::with_capacity(steps);
    let mut trunk_pts = Vec::with_capacity(steps + 1);
    trunk_pts.push(cur);
    let lean_ang = rng.range_f32(0.0, TAU);
    let lean_dir = Vec3::new(lean_ang.cos(), lean_ang.sin(), 0.0);

    for step in 0..steps {
        let t0 = step as f32 / steps as f32;
        let t1 = (step + 1) as f32 / steps as f32;
        let bend = (t1 * PI).sin() * target_h * 0.048;
        let next = lean_dir * bend
            + Vec3::new(
                rng.range_f32(-0.08, 0.08),
                rng.range_f32(-0.08, 0.08),
                t1 * target_h,
            );
        let r0 = target_h * 0.024 * (1.0 - 0.82 * t0).max(0.10);
        let r1 = target_h * 0.024 * (1.0 - 0.82 * t1).max(0.07);
        let id = push_seg(&mut segments, parent, 0, cur, next, r0, r1, false, 0.0);
        trunk_ids.push(id);
        trunk_pts.push(next);
        parent = Some(id);
        cur = next;
    }

    // Fine ascending limbs with gently drooping pendulous twig tips
    let limb_count = 20usize;
    for k in 0..limb_count {
        let frac = 0.34 + 0.62 * (k as f32 / (limb_count - 1) as f32);
        let seg_idx = ((frac * steps as f32).floor() as usize).min(steps - 1);
        let anchor = trunk_pts[seg_idx + 1];
        let ang = k as f32 * 2.399_963 + rng.range_f32(-0.2, 0.2); // golden angle spiral
        let horiz = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let crown_env = (1.0 - ((frac - 0.58) / 0.48).powi(2)).clamp(0.25, 1.0);
        let len = target_h * (0.12 + 0.16 * crown_env);

        let mid = anchor + horiz * (len * 0.52) + Vec3::new(0.0, 0.0, len * 0.42);
        let tip = anchor + horiz * len + Vec3::new(0.0, 0.0, len * 0.20);
        let id1 = push_seg(
            &mut segments,
            Some(trunk_ids[seg_idx]),
            1,
            anchor,
            mid,
            (len * 0.042).max(0.020),
            (len * 0.026).max(0.014),
            false,
            1.2,
        );
        let id2 = push_seg(
            &mut segments,
            Some(id1),
            2,
            mid,
            tip,
            (len * 0.026).max(0.014),
            0.009,
            false,
            1.8,
        );
        // Pendulous weeping sub-twig hanging off tip
        let droop_end = tip + horiz * (len * 0.14) - Vec3::new(0.0, 0.0, len * 0.34);
        let id3 = push_seg(&mut segments, Some(id2), 3, tip, droop_end, 0.009, 0.006, false, 1.5);
        let sz = (len * 0.44).clamp(0.55, 1.55);
        tips.push((id2, tip, (horiz + Vec3::Z * 0.1).normalize(), sz));
        tips.push((id3, droop_end, Vec3::new(horiz.x * 0.3, horiz.y * 0.3, -0.95).normalize(), sz * 0.88));
        // side twig off the mid limb so the crown is not just 2 tips per limb
        let sgn = if k % 2 == 0 { 1.0 } else { -1.0 };
        let side_h = Vec3::new(-horiz.y * sgn, horiz.x * sgn, 0.0);
        let side_tip = mid + side_h * (len * 0.30) + Vec3::new(0.0, 0.0, len * 0.12);
        let id4 = push_seg(&mut segments, Some(id1), 2, mid, side_tip, 0.011, 0.006, false, 1.0);
        tips.push((id4, side_tip, (side_h + Vec3::Z * 0.25).normalize(), sz * 0.86));
    }

    enforce_allometry_and_pipe_model(&mut segments, 2.5, 10.5e9, 660.0, 4.35);
    let mean_rgb = match params.season {
        Season::Spring => [124, 168, 72],
        Season::Summer => [96, 138, 62],
        Season::Autumn => [196, 150, 52], // warm amber birch autumn (less pure yellow)
        Season::Winter => [146, 134, 108],
    };
    let tex = shoot_texture(params.species, params.season, mean_rgb, params.seed ^ 0xB18C);
    build_standard_tree_mesh(
        "silver_birch",
        params,
        segments,
        &tips,
        target_h,
        TubeStyle {
            // Dark fissured collar at base -> luminous chalk-white papery birch bark
            base_color: [0.16, 0.15, 0.14],
            upper_color: [0.80, 0.78, 0.74],
            transition_start: 0.08,
            transition_end: 0.24,
            root_flute_amp: 0.10,
            root_flute_lobes: 4.0,
            ring_ridge_amp: 0.03,
            ring_ridge_freq: 38.0,
        },
        tex,
        [0.92, 0.96, 0.90],
        [1.04, 1.04, 0.96],
        &mut rng,
    )
}

/// 3. Japanese Maple (`Acer palmatum`): sculptural low-forking crooked trunk + tiered crimson canopy.
fn generate_japanese_maple(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0xACE8_0003);
    let age = params.age.clamp(0.05, 1.0);
    let target_h = params
        .height_m
        .unwrap_or_else(|| 2.2 + 3.6 * age.powf(0.80));

    let mut segments = Vec::with_capacity(220);
    let mut tips = Vec::new();

    // Short sculptural crooked trunk splitting early at ~26% height
    let fork_p = Vec3::new(
        rng.range_f32(-0.18, 0.18),
        rng.range_f32(-0.18, 0.18),
        target_h * 0.26,
    );
    let trunk_id = push_seg(
        &mut segments,
        None,
        0,
        Vec3::ZERO,
        fork_p,
        target_h * 0.052,
        target_h * 0.040,
        false,
        0.0,
    );

    // 4 primary sculptural sinuous arms fanning into a wide umbrella dome
    for arm in 0..4usize {
        let base_ang = (arm as f32 / 4.0) * TAU + rng.range_f32(-0.28, 0.28);
        let dir = Vec3::new(base_ang.cos(), base_ang.sin(), 0.0);
        let p1 = fork_p + dir * (target_h * 0.24) + Vec3::new(0.0, 0.0, target_h * 0.28);
        let p2 = fork_p + dir * (target_h * 0.56) + Vec3::new(0.0, 0.0, target_h * 0.48 + rng.range_f32(-0.1, 0.15) * target_h);
        let id1 = push_seg(
            &mut segments,
            Some(trunk_id),
            1,
            fork_p,
            p1,
            target_h * 0.028,
            target_h * 0.020,
            false,
            1.2,
        );
        let id2 = push_seg(
            &mut segments,
            Some(id1),
            2,
            p1,
            p2,
            target_h * 0.020,
            target_h * 0.012,
            false,
            2.2,
        );

        // Layered horizontal umbrella tiers off each arm
        for sub in 0..7usize {
            let sub_ang = base_ang + (sub as f32 - 3.0) * 0.34 + rng.range_f32(-0.12, 0.12);
            let sdir = Vec3::new(sub_ang.cos(), sub_ang.sin(), 0.0);
            let anchor = p1.lerp(p2, 0.24 + 0.76 * (sub as f32 / 6.0));
            let s_len = target_h * rng.range_f32(0.24, 0.38);
            let stip = anchor + sdir * s_len + Vec3::new(0.0, 0.0, rng.range_f32(0.02, 0.16) * target_h);
            // Every tier anchor lies on the upper arm segment `p1 -> p2`, so it
            // must hang from `id2`; parenting low tiers to `id1` detached them.
            let id3 = push_seg(
                &mut segments,
                Some(id2),
                3,
                anchor,
                stip,
                target_h * 0.011,
                0.007,
                false,
                1.6,
            );
            let pad = (target_h * 0.26).clamp(0.50, 1.50);
            tips.push((id3, stip, (sdir + Vec3::Z * 0.25).normalize(), pad));
            tips.push((id3, anchor.lerp(stip, 0.58), (sdir + Vec3::Z * 0.35).normalize(), pad * 0.85));
            tips.push((id3, anchor.lerp(stip, 0.30), (sdir + Vec3::Z * 0.42).normalize(), pad * 0.78));
            tips.push((id3, anchor.lerp(stip, 0.80), (sdir + Vec3::Z * 0.18).normalize(), pad * 0.72));
        }
    }

    enforce_allometry_and_pipe_model(&mut segments, 2.5, 10.2e9, 710.0, 4.35);
    let mean_rgb = match params.season {
        Season::Spring => [156, 48, 42],  // ruby spring flush
        Season::Summer => [128, 36, 38],  // classic burgundy Acer palmatum
        Season::Autumn => [178, 56, 40],  // crimson-rust autumn (less pure scarlet)
        Season::Winter => [124, 58, 42],
    };
    let tex = shoot_texture(params.species, params.season, mean_rgb, params.seed ^ 0xACE8);
    build_standard_tree_mesh(
        "japanese_maple",
        params,
        segments,
        &tips,
        target_h,
        TubeStyle {
            base_color: [0.22, 0.21, 0.19],
            upper_color: [0.30, 0.28, 0.25],
            transition_start: 0.20,
            transition_end: 0.70,
            root_flute_amp: 0.14,
            root_flute_lobes: 4.0,
            ring_ridge_amp: 0.0,
            ring_ridge_freq: 0.0,
        },
        tex,
        [0.92, 0.85, 0.85],
        [1.08, 1.00, 0.95],
        &mut rng,
    )
}

/// 4. Weeping Willow (`Salix babylonica`): gnarled leaning bole + overarching dome + cascading leaf curtains.
fn generate_weeping_willow(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0x5A11_0004);
    let age = params.age.clamp(0.05, 1.0);
    let target_h = params
        .height_m
        .unwrap_or_else(|| 5.0 + 8.5 * age.powf(0.84));

    let mut segments = Vec::with_capacity(280);
    let mut tips = Vec::new();

    // Thick gnarled trunk leaning gently toward water
    let mut cur = Vec3::ZERO;
    let mut parent = None;
    let mut trunk_top = 0u32;
    let bole_h = target_h * 0.34;
    for s in 0..4usize {
        let t1 = (s + 1) as f32 / 4.0;
        let next = Vec3::new(t1 * target_h * 0.06, t1 * target_h * 0.03, t1 * bole_h);
        trunk_top = push_seg(
            &mut segments,
            parent,
            0,
            cur,
            next,
            target_h * 0.048 * (1.0 - 0.18 * t1),
            target_h * 0.044 * (1.0 - 0.20 * t1),
            false,
            0.0,
        );
        parent = Some(trunk_top);
        cur = next;
    }

    // 6 overarching primary crown boughs + long hanging willow curtains
    for b in 0..6usize {
        let ang = (b as f32 / 6.0) * TAU + rng.range_f32(-0.22, 0.22);
        let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let arch_apex = cur + dir * (target_h * 0.26) + Vec3::new(0.0, 0.0, target_h * 0.44);
        let arch_end = cur + dir * (target_h * 0.54) + Vec3::new(0.0, 0.0, target_h * 0.34);
        let id1 = push_seg(
            &mut segments,
            Some(trunk_top),
            1,
            cur,
            arch_apex,
            target_h * 0.026,
            target_h * 0.018,
            false,
            2.0,
        );
        let id2 = push_seg(
            &mut segments,
            Some(id1),
            2,
            arch_apex,
            arch_end,
            target_h * 0.018,
            target_h * 0.011,
            false,
            2.5,
        );

        // 3 cascading vertical willow curtains per bough
        for c in 0..3usize {
            let anchor = arch_apex.lerp(arch_end, 0.3 + 0.35 * c as f32);
            let side = Vec3::new(-dir.y, dir.x, 0.0);
            let off = side * ((c as f32 - 1.0) * target_h * 0.09);
            let drop_h = target_h * rng.range_f32(0.32, 0.52);
            let c_mid = anchor + off * 0.6 - Vec3::new(0.0, 0.0, drop_h * 0.48);
            let c_bot = anchor + off - Vec3::new(0.0, 0.0, drop_h);
            let id_c1 = push_seg(&mut segments, Some(id2), 3, anchor, c_mid, 0.010, 0.008, false, 1.8);
            let id_c2 = push_seg(&mut segments, Some(id_c1), 4, c_mid, c_bot, 0.008, 0.006, false, 1.8);
            let sz = (target_h * 0.14).clamp(0.65, 1.50);
            let down = Vec3::new(dir.x * 0.15, dir.y * 0.15, -0.98).normalize();
            tips.push((id_c1, anchor.lerp(c_mid, 0.5), down, sz));
            tips.push((id_c1, c_mid, down, sz * 1.05));
            tips.push((id_c2, c_bot, down, sz * 0.92));
        }
    }

    enforce_allometry_and_pipe_model(&mut segments, 2.5, 8.2e9, 640.0, 4.35);
    let mean_rgb = match params.season {
        Season::Spring => [138, 174, 72],
        Season::Summer => [110, 152, 66],
        Season::Autumn => [176, 146, 58],
        Season::Winter => [138, 132, 92],
    };
    let tex = shoot_texture(params.species, params.season, mean_rgb, params.seed ^ 0x5A11);
    build_standard_tree_mesh(
        "weeping_willow",
        params,
        segments,
        &tips,
        target_h,
        TubeStyle {
            base_color: [0.22, 0.19, 0.15],
            upper_color: [0.34, 0.30, 0.22],
            transition_start: 0.25,
            transition_end: 0.75,
            root_flute_amp: 0.20,
            root_flute_lobes: 6.0,
            ring_ridge_amp: 0.0,
            ring_ridge_freq: 0.0,
        },
        tex,
        [0.92, 1.00, 0.86],
        [1.04, 1.06, 0.94],
        &mut rng,
    )
}

/// 5. Woodland Fern (`Dryopteris`): arching rosette of 3D pinnate fronds with serrated pinnae.
fn generate_fern(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0xFE84_0005);
    let age = params.age.clamp(0.1, 1.0);
    let target_h = params.height_m.unwrap_or_else(|| 0.42 + 0.68 * age);

    let mut segments = Vec::with_capacity(48);
    let crown_id = push_seg(
        &mut segments,
        None,
        0,
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, target_h * 0.14),
        target_h * 0.10,
        target_h * 0.07,
        false,
        0.0,
    );

    let mut mesh = FloraMesh::new();
    mesh.materials.push(MaterialSpec {
        name: "fern_crown".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.90,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });
    mesh.textures.push(fern_frond());
    mesh.materials.push(MaterialSpec {
        name: "fern_frond".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.56,
        metallic: 0.0,
        alpha_mode: AlphaMode::Mask { cutoff: 0.42 },
        double_sided: true,
        texture_index: Some(0),
    });

    let mut frond_prim = MeshPrimitive::new("fern_fronds", 1, true);
    let frond_count = 14usize;
    let base_col = Vec3::new(0.09, 0.27, 0.06);
    let tip_col = Vec3::new(0.24, 0.48, 0.11);

    for f in 0..frond_count {
        let outer = f >= 5;
        let ang = (f as f32 * 2.399_963) + rng.range_f32(-0.15, 0.15);
        let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let side = Vec3::new(-dir.y, dir.x, 0.0);
        let f_len = target_h * if outer { rng.range_f32(1.05, 1.35) } else { rng.range_f32(0.68, 0.92) };
        let arch_h = target_h * if outer { rng.range_f32(0.75, 0.98) } else { rng.range_f32(0.88, 1.08) };
        let origin = Vec3::new(0.0, 0.0, target_h * 0.10);

        let mid = origin + dir * (f_len * 0.46) + Vec3::new(0.0, 0.0, arch_h * 0.85);
        let tip = origin + dir * f_len + Vec3::new(0.0, 0.0, arch_h * 0.34);
        // Place woody rachis segment along the true quadratic Bezier midpoint so it never pokes above the frond
        let curve_mid = origin * 0.25 + mid * 0.50 + tip * 0.25;
        let seg_id = push_seg(&mut segments, Some(crown_id), 1, origin, curve_mid, 0.011, 0.006, true, 0.08);
        let _ = push_seg(&mut segments, Some(seg_id), 2, curve_mid, tip, 0.006, 0.004, true, 0.05);

        // 3D arched pinnate frond strip with scalloped pinnae silhouette
        let rows = 10usize;
        let base_v = frond_prim.vertices.len() as u32;
        for r in 0..=rows {
            let t = r as f32 / rows as f32;
            let p_c = origin * (1.0 - t).powi(2) + mid * (2.0 * (1.0 - t) * t) + tip * (t * t);
            let env = (t * PI).sin().max(0.0).powf(0.65);
            // Scalloped pinnae serration along the frond margin
            let pinna = 0.72 + 0.28 * (t * 28.0).sin().abs();
            let half_w = f_len * 0.20 * env * pinna;
            let cup = half_w * 0.18;
            let col = base_col.lerp(tip_col, t);
            let nrm = (Vec3::Z * 0.88 + dir * 0.25).normalize();
            let j = [seg_id as u16, 0, 0, 0];
            let w = [1.0, 0.0, 0.0, 0.0];

            let p_l = p_c - side * half_w + Vec3::Z * cup;
            let p_m = p_c;
            let p_r = p_c + side * half_w + Vec3::Z * cup;
            frond_prim.vertices.push(Vertex::new(p_l, nrm, [0.0, 1.0 - t], [col.x, col.y, col.z, 1.0], j, w));
            frond_prim.vertices.push(Vertex::new(p_m, nrm, [0.5, 1.0 - t], [col.x * 0.85, col.y * 0.90, col.z * 0.85, 1.0], j, w));
            frond_prim.vertices.push(Vertex::new(p_r, nrm, [1.0, 1.0 - t], [col.x, col.y, col.z, 1.0], j, w));
        }
        for r in 0..rows {
            let a = base_v + (r * 3) as u32;
            let b = a + 3;
            frond_prim.indices.extend_from_slice(&[
                a, a + 1, b + 1, a, b + 1, b,
                a + 1, a + 2, b + 2, a + 1, b + 2, b + 1,
            ]);
        }
    }

    enforce_allometry_and_pipe_model(&mut segments, 2.3, 1.8e9, 760.0, 4.1);
    let mut wood_prim = MeshPrimitive::new("fern_crown", 0, false);
    append_branch_tubes(
        &mut wood_prim,
        &segments,
        TubeStyle {
            base_color: [0.16, 0.14, 0.09],
            upper_color: [0.14, 0.28, 0.08],
            transition_start: 0.12,
            transition_end: 0.55,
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
    mesh.primitives.push(frond_prim);
    let floating_leaves = audit_floating_leaves(&mesh, &skeleton, 1.8);

    GeneratedFlora {
        skeleton,
        mesh,
        wood_manifold,
        floating_leaves,
        silhouette_iou: None,
    }
}

/// 6. Alpine Shrub (`Pinus mugo` / Krummholz Cushion): low gnarled woody stems + dense cushion needles.
fn generate_alpine_shrub(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0xA191_0006);
    let age = params.age.clamp(0.1, 1.0);
    let target_h = params.height_m.unwrap_or_else(|| 0.55 + 0.85 * age);

    let mut segments = Vec::with_capacity(96);
    let mut tips = Vec::new();
    let root_id = push_seg(
        &mut segments,
        None,
        0,
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, target_h * 0.16),
        target_h * 0.09,
        target_h * 0.07,
        false,
        0.0,
    );

    let stems = 10usize;
    for s in 0..stems {
        let ang = (s as f32 / stems as f32) * TAU + rng.range_f32(-0.3, 0.3);
        let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let reach = target_h * rng.range_f32(0.85, 1.25);
        let p0 = Vec3::new(0.0, 0.0, target_h * 0.14);
        let p1 = p0 + dir * (reach * 0.52) + Vec3::new(0.0, 0.0, target_h * rng.range_f32(0.28, 0.48));
        let p2 = p0 + dir * reach + Vec3::new(0.0, 0.0, target_h * rng.range_f32(0.45, 0.82));
        let id1 = push_seg(&mut segments, Some(root_id), 1, p0, p1, target_h * 0.045, target_h * 0.032, false, 0.4);
        let id2 = push_seg(&mut segments, Some(id1), 2, p1, p2, target_h * 0.032, target_h * 0.018, false, 0.6);
        let pad = target_h * rng.range_f32(0.48, 0.68);
        tips.push((id1, p1, (dir * 0.6 + Vec3::Z * 0.8).normalize(), pad * 0.9));
        tips.push((id2, p2, (dir * 0.7 + Vec3::Z * 0.7).normalize(), pad));
        // side twig with its own needle pad closes the krummholz cushion
        let sgn = if s % 2 == 0 { 1.0 } else { -1.0 };
        let side_h = Vec3::new(-dir.y * sgn, dir.x * sgn, 0.0);
        let pside = p1.lerp(p2, 0.5) + side_h * (reach * 0.30) + Vec3::new(0.0, 0.0, target_h * 0.12);
        let id3 = push_seg(&mut segments, Some(id2), 3, p1.lerp(p2, 0.5), pside, target_h * 0.022, target_h * 0.012, false, 0.4);
        tips.push((id3, pside, (side_h * 0.6 + dir * 0.4 + Vec3::Z * 0.7).normalize(), pad * 0.84));
    }

    enforce_allometry_and_pipe_model(&mut segments, 2.5, 8.5e9, 760.0, 4.2);
    let tex = shoot_texture(params.species, params.season, [65, 98, 58], params.seed ^ 0xA191);
    build_standard_tree_mesh(
        "alpine_shrub",
        params,
        segments,
        &tips,
        target_h,
        TubeStyle {
            base_color: [0.20, 0.16, 0.12],
            upper_color: [0.26, 0.21, 0.16],
            transition_start: 0.2,
            transition_end: 0.8,
            root_flute_amp: 0.12,
            root_flute_lobes: 4.0,
            ring_ridge_amp: 0.0,
            ring_ridge_freq: 0.0,
        },
        tex,
        [0.66, 0.80, 0.58],
        [0.82, 0.92, 0.68],
        &mut rng,
    )
}

/// 7. Alpine Tussock Grass (`Festuca`): dense fountain of gracefully arching tapered blades.

fn generate_lawn_grass(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0x1A0F_7A55);
    let age = params.age.clamp(0.1, 1.0);
    let target_h = params.height_m.unwrap_or_else(|| 0.07 + 0.05 * age);

    let mut segments = Vec::with_capacity(8);
    let tuft_id = push_seg(
        &mut segments,
        None,
        0,
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, target_h * 0.18),
        target_h * 0.16,
        target_h * 0.10,
        false,
        0.0,
    );

    let mut mesh = FloraMesh::new();
    mesh.materials.push(MaterialSpec {
        name: "turf_base".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.92,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });
    mesh.textures.push(blade_surface(params.species));
    mesh.materials.push(MaterialSpec {
        name: "turf_blades".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.78,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: true,
        texture_index: Some(0),
    });

    let mut blade_prim = MeshPrimitive::new("turf_blades", 1, true);
    // Dense short turf patch: many fine upright blades scattered across a
    // circular patch, suitable for lawns, verges and sports pitches.
    let patch_r = target_h * rng.range_f32(3.2, 4.6);
    let blade_count = rng.range_usize(150, 210);
    let base_col = Vec3::new(0.17, 0.31, 0.09);
    let tip_col = match params.season {
        Season::Autumn | Season::Winter => Vec3::new(0.48, 0.48, 0.19),
        _ => Vec3::new(0.38, 0.55, 0.18),
    };
    let straw_col = Vec3::new(0.70, 0.62, 0.29);
    let wind_ang = rng.range_f32(0.0, TAU);
    let wind_dir = Vec3::new(wind_ang.cos(), wind_ang.sin(), 0.0);

    for b in 0..blade_count {
        let a = (b as f32 * 2.399_963) + rng.range_f32(-0.35, 0.35);
        let rad = patch_r * ((b as f32 + 0.5) / blade_count as f32).sqrt() * rng.range_f32(0.85, 1.08);
        let raw_dir = Vec3::new(a.cos(), a.sin(), 0.0);
        let p0 = raw_dir * rad + Vec3::new(0.0, 0.0, 0.005);
        let dir = (raw_dir * 0.55 + wind_dir * 0.25).normalize_or_zero();
        let side = Vec3::new(-dir.y, dir.x, 0.0);
        let h = target_h * rng.range_f32(0.55, 1.15);
        let reach = h * rng.range_f32(0.22, 0.62);
        let p1 = p0 + dir * (reach * 0.45) + Vec3::new(0.0, 0.0, h * 0.92);
        let p2 = p0 + dir * reach + Vec3::new(0.0, 0.0, h * rng.range_f32(0.30, 0.62));
        let w0 = target_h * rng.range_f32(0.030, 0.055);
        let dry_mix = if b % 9 == 0 { rng.range_f32(0.35, 0.75) } else { rng.range_f32(0.0, 0.12) };
        let shade = rng.range_f32(0.78, 1.22);
        let b_base = base_col.lerp(straw_col * 0.5, dry_mix * 0.55) * shade;
        let b_tip = tip_col.lerp(straw_col, dry_mix) * shade;

        let segs = 3usize;
        let base_v = blade_prim.vertices.len() as u32;
        let twist_total = rng.range_f32(-0.45, 0.45);
        let hint = (Vec3::Z * 0.78 + dir * 0.62).normalize();
        let mut rings: Vec<(Vec3, Vec3, Vec3, f32)> = Vec::with_capacity(segs + 1);
        for s in 0..=segs {
            let t = s as f32 / segs as f32;
            let pc = p0 * (1.0 - t).powi(2) + p1 * (2.0 * (1.0 - t) * t) + p2 * (t * t);
            let tan = ((p1 - p0) * (2.0 * (1.0 - t)) + (p2 - p1) * (2.0 * t)).normalize_or_zero();
            let mut n0 = tan.cross(side).normalize_or_zero();
            if n0.dot(hint) < 0.0 {
                n0 = -n0;
            }
            let tw = twist_total * t;
            let s_rot = (side * tw.cos() + n0 * tw.sin()).normalize_or_zero();
            let n_rot = (n0 * tw.cos() - side * tw.sin()).normalize_or_zero();
            rings.push((pc, s_rot, n_rot, t));
        }
        for &(pc, s_rot, n_rot, t) in &rings {
            let hw = w0 * (1.0 - t).powf(0.65);   // pointed turf-blade tip
            let col = b_base.lerp(b_tip, t);
            let ridge = hw * 0.40;
            let j = [tuft_id as u16, 0, 0, 0];
            let w = [1.0, 0.0, 0.0, 0.0];
            let edge_col = col * 0.90;
            let mid_col = (col * 1.05).min(Vec3::ONE);
            let n_l = (hint - s_rot * 0.35).normalize_or_zero();
            let n_r = (hint + s_rot * 0.35).normalize_or_zero();
            blade_prim.vertices.push(Vertex::new(pc - s_rot * hw, n_l, [0.0, t], [edge_col.x, edge_col.y, edge_col.z, 1.0], j, w));
            blade_prim.vertices.push(Vertex::new(pc + n_rot * ridge, hint, [0.5, t], [mid_col.x, mid_col.y, mid_col.z, 1.0], j, w));
            blade_prim.vertices.push(Vertex::new(pc + s_rot * hw, n_r, [1.0, t], [edge_col.x, edge_col.y, edge_col.z, 1.0], j, w));
        }
        for s in 0..segs {
            let a = base_v + (s * 3) as u32;
            let nb = a + 3;
            blade_prim.indices.extend_from_slice(&[a, a + 1, nb + 1, a, nb + 1, nb]);
            blade_prim.indices.extend_from_slice(&[a + 1, a + 2, nb + 2, a + 1, nb + 2, nb + 1]);
        }
    }

    enforce_allometry_and_pipe_model(&mut segments, 2.3, 1.5e9, 700.0, 4.1);
    let mut wood_prim = MeshPrimitive::new("turf_base", 0, false);
    append_branch_tubes(
        &mut wood_prim,
        &segments,
        TubeStyle {
            base_color: [0.16, 0.15, 0.08],
            upper_color: [0.20, 0.22, 0.09],
            transition_start: 0.1,
            transition_end: 0.9,
            root_flute_amp: 0.04,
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
    let floating_leaves = audit_floating_leaves(&mesh, &skeleton, (patch_r + target_h * 2.0).max(1.2));

    GeneratedFlora {
        skeleton,
        mesh,
        wood_manifold,
        floating_leaves,
        silhouette_iou: None,
    }
}

fn generate_tussock_grass(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0x68A5_0007);
    let age = params.age.clamp(0.1, 1.0);
    let target_h = params.height_m.unwrap_or_else(|| 0.35 + 0.52 * age);

    let mut segments = Vec::with_capacity(8);
    let tuft_id = push_seg(
        &mut segments,
        None,
        0,
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, target_h * 0.14),
        target_h * 0.12,
        target_h * 0.08,
        false,
        0.0,
    );

    let mut mesh = FloraMesh::new();
    mesh.materials.push(MaterialSpec {
        name: "tussock_base".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.92,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });
    mesh.textures.push(blade_surface(params.species));
    mesh.materials.push(MaterialSpec {
        name: "tussock_blades".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.64,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: true,
        texture_index: Some(0),
    });

    let mut blade_prim = MeshPrimitive::new("tussock_blades", 1, true);
    // Wide multi-tuft prairie/steppe grass carpet (7 organically scattered sub-tufts, 105 arching blades
    // with coherent wind lean and golden-straw + meadow-green color diversity — zero polka-dot clumps!)
    // per-seed clump habit: sub-tuft count, spread and blade density vary so
    // instances from different seeds read as distinct clumps
    // per-seed clump habit: wide/low vs narrow/tall clumps + different dry
    // straw share so grass variants from different seeds read as distinct
    let n_tufts = rng.range_usize(6, 12);
    let habit_w = rng.range_f32(0.70, 1.32);
    let habit_h = rng.range_f32(0.84, 1.18);
    let patch_r = target_h * rng.range_f32(1.75, 2.45) * habit_w;
    let mut centers = Vec::with_capacity(n_tufts);
    centers.push(Vec3::ZERO);
    for t_idx in 1..n_tufts {
        let a = (t_idx as f32 * 2.399_963) + rng.range_f32(-0.35, 0.35);
        let r = patch_r * ((t_idx as f32 / n_tufts as f32).sqrt() * rng.range_f32(0.68, 1.04));
        centers.push(Vec3::new(a.cos() * r, a.sin() * r, 0.0));
    }
    let wind_ang = rng.range_f32(0.0, TAU);
    let wind_dir = Vec3::new(wind_ang.cos(), wind_ang.sin(), 0.0);

    let blade_count = rng.range_usize(110, 150);
    let base_col = Vec3::new(0.26, 0.28, 0.12);
    let tip_col = match params.season {
        Season::Autumn | Season::Winter => Vec3::new(0.76, 0.60, 0.26),
        _ => Vec3::new(0.40, 0.54, 0.20),
    };
    let straw_col = Vec3::new(0.78, 0.66, 0.32);

    for b in 0..blade_count {
        let center = centers[b % n_tufts];
        let ang = (b as f32 * 2.399_963) + rng.range_f32(-0.38, 0.38);
        let raw_dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let dir = (raw_dir * 0.76 + wind_dir * 0.30).normalize_or_zero();
        let side = Vec3::new(-dir.y, dir.x, 0.0);
        let rad = target_h * rng.range_f32(0.02, 0.28);
        let p0 = center + raw_dir * rad + Vec3::new(0.0, 0.0, 0.01);
        let mut h = target_h * rng.range_f32(0.42, 1.12) * habit_h;
        if b % 17 == 0 {
            h *= 1.25;   // occasional taller hero blade above the clump
        }
        let reach = h * rng.range_f32(0.34, 0.72);
        let p1 = p0 + dir * (reach * 0.45) + Vec3::new(0.0, 0.0, h * 0.95);
        let p2 = p0 + dir * reach + Vec3::new(0.0, 0.0, h * rng.range_f32(0.28, 0.60));
        let w0 = target_h * rng.range_f32(0.024, 0.046);
        // dry warm golden straw blades blended organically into fresh sunlit
        // green blades; per-seed straw share varies the clump colour
        let dry_share = rng.range_f32(0.12, 0.62);
        let dry_mix = if rng.range_f32(0.0, 1.0) < dry_share {
            rng.range_f32(0.42, 0.85)
        } else {
            rng.range_f32(0.0, 0.24)
        };
        let shade = rng.range_f32(0.72, 1.30);
        let b_base = base_col.lerp(straw_col * 0.52, dry_mix * 0.65) * shade;
        let b_tip = tip_col.lerp(straw_col, dry_mix) * shade;

        // V-fold blade: 3-vertex cross-section (left edge, raised midrib, right
        // edge) with a twist along the length so blades are not flat ribbons.
        let segs = 5usize;
        let base_v = blade_prim.vertices.len() as u32;
        let twist_total = rng.range_f32(-0.55, 0.55);
        // shading normal hint: up + outward along the blade arch (same lighting
        // response as a flat blade, independent of the fold orientation)
        let hint = (Vec3::Z * 0.72 + dir * 0.68).normalize();
        let mut rings: Vec<(Vec3, Vec3, Vec3, f32)> = Vec::with_capacity(segs + 1);
        for s in 0..=segs {
            let t = s as f32 / segs as f32;
            let pc = p0 * (1.0 - t).powi(2) + p1 * (2.0 * (1.0 - t) * t) + p2 * (t * t);
            let tan = ((p1 - p0) * (2.0 * (1.0 - t)) + (p2 - p1) * (2.0 * t)).normalize_or_zero();
            let mut n0 = tan.cross(side).normalize_or_zero();
            if n0.dot(hint) < 0.0 {
                n0 = -n0;
            }
            let a = twist_total * t;
            let s_rot = (side * a.cos() + n0 * a.sin()).normalize_or_zero();
            let n_rot = (n0 * a.cos() - side * a.sin()).normalize_or_zero();
            rings.push((pc, s_rot, n_rot, t));
        }
        for &(pc, s_rot, n_rot, t) in &rings {
            let hw = w0 * (1.0 - t).powf(0.65);   // pointed grass-blade tip
            let col = b_base.lerp(b_tip, t);
            let ridge = hw * 0.45;
            let j = [tuft_id as u16, 0, 0, 0];
            let w = [1.0, 0.0, 0.0, 0.0];
            let edge_col = col * 0.88;
            let mid_col = (col * 1.05).min(Vec3::ONE);
            let n_l = (hint - s_rot * 0.40).normalize_or_zero();
            let n_r = (hint + s_rot * 0.40).normalize_or_zero();
            blade_prim.vertices.push(Vertex::new(pc - s_rot * hw, n_l, [0.0, t], [edge_col.x, edge_col.y, edge_col.z, 1.0], j, w));
            blade_prim.vertices.push(Vertex::new(pc + n_rot * ridge, hint, [0.5, t], [mid_col.x, mid_col.y, mid_col.z, 1.0], j, w));
            blade_prim.vertices.push(Vertex::new(pc + s_rot * hw, n_r, [1.0, t], [edge_col.x, edge_col.y, edge_col.z, 1.0], j, w));
        }
        for s in 0..segs {
            let a = base_v + (s * 3) as u32;
            let nb = a + 3;
            blade_prim.indices.extend_from_slice(&[a, a + 1, nb + 1, a, nb + 1, nb]);
            blade_prim.indices.extend_from_slice(&[a + 1, a + 2, nb + 2, a + 1, nb + 2, nb + 1]);
        }
    }

    enforce_allometry_and_pipe_model(&mut segments, 2.3, 1.5e9, 700.0, 4.1);
    let mut wood_prim = MeshPrimitive::new("tussock_base", 0, false);
    append_branch_tubes(
        &mut wood_prim,
        &segments,
        TubeStyle {
            base_color: [0.18, 0.16, 0.09],
            upper_color: [0.22, 0.24, 0.10],
            transition_start: 0.1,
            transition_end: 0.9,
            root_flute_amp: 0.06,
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
    let floating_leaves = audit_floating_leaves(&mesh, &skeleton, (patch_r + target_h * 1.85).max(2.4));

    GeneratedFlora {
        skeleton,
        mesh,
        wood_manifold,
        floating_leaves,
        silhouette_iou: None,
    }
}
