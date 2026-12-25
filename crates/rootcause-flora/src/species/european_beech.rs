//! Hero Species #2: European Beech (`Fagus sylvatica`, inspired by `akella/24-nest`).
//! - Exact pipe-model (`r^2.5`) radius accumulation from terminal twigs to root flare
//! - Forest strata (`Tall` clear bole / `Mid` balanced / `Low` shade-flattened plates `flat=0.8`)
//! - Shell-only clumped canopy with 3D-noise sky holes (leaving shaded interior limbs bare)
//! - Folded 4-triangle dihedral spray cards with color-bled procedural textures & `mean_rgb` lock
//! - Seasonal modes (`Spring`, `Summer`, `Autumn`, `Winter`)

use crate::blueprint::{
    audit_floating_leaves, colonize_dual_view_blueprint, compute_dual_view_silhouette_iou,
};
use crate::foliage::{
    append_folded_spray_card, beech_target_mean_rgb, generate_beech_spray_texture,
};
use crate::leaf3d::{append_leaf3d_instance, LeafPreset, SuperformulaParams};
use crate::species::{ForestStratum, LeafMode, TreeParams};
use crate::tube::{append_branch_tubes, TubeStyle};
use crate::{
    enforce_allometry_and_pipe_model, BotanicalSkeleton, BranchSegment, GeneratedFlora, Season,
    SpeciesPreset,
};
use glam::Vec3;
use rootcause_core::{
    audit_manifold, fbm3, AlphaMode, DeterministicRng, FloraMesh, MaterialSpec, MeshPrimitive,
};
use std::f32::consts::TAU;

struct StratumConfig {
    base_height: f32,
    clear_bole_frac: f32,
    crown_rx: f32,
    crown_rz: f32,
    flatness: f32,
    shell_inner: f32,
    hole_threshold: f32,
    primary_count: usize,
    max_order: u8,
}

fn stratum_config(stratum: ForestStratum, age: f32) -> StratumConfig {
    let scale = 0.35 + 0.65 * age.powf(0.8);
    match stratum {
        ForestStratum::Tall => StratumConfig {
            base_height: 16.5 * scale,
            clear_bole_frac: 0.32,
            crown_rx: 6.2 * scale,
            crown_rz: 5.6 * scale,
            flatness: 0.22,
            shell_inner: 0.48,
            hole_threshold: -0.22,
            primary_count: 10,
            max_order: 4,
        },
        ForestStratum::Mid => StratumConfig {
            base_height: 12.2 * scale,
            clear_bole_frac: 0.24,
            crown_rx: 5.2 * scale,
            crown_rz: 4.6 * scale,
            flatness: 0.38,
            shell_inner: 0.46,
            hole_threshold: -0.22,
            primary_count: 9,
            max_order: 4,
        },
        ForestStratum::Low => StratumConfig {
            base_height: 7.4 * scale,
            clear_bole_frac: 0.18,
            crown_rx: 4.4 * scale,
            crown_rz: 2.4 * scale,
            flatness: 0.78, // shade-flattened horizontal beech plates
            shell_inner: 0.40,
            hole_threshold: -0.22,
            primary_count: 6,
            max_order: 4,
        },
    }
}

pub fn generate(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0xBEEC_4002);
    let age = params.age.clamp(0.05, 1.0);
    let mut cfg = stratum_config(params.stratum, age);
    // per-tree crown habit: flatness varies with the seed so silhouettes differ
    cfg.flatness = (cfg.flatness * rng.range_f32(0.78, 1.28)).clamp(0.05, 0.92);
    let target_h = params.height_m.unwrap_or(cfg.base_height);
    let h_ratio = target_h / cfg.base_height.max(0.5);
    // per-tree crown width/height variation so instances never read alike
    let crown_w = rng.range_f32(0.82, 1.22);
    let crown_h = rng.range_f32(0.86, 1.16);
    let crown_rx = cfg.crown_rx * h_ratio * crown_w;
    let crown_rz = cfg.crown_rz * h_ratio * crown_h;

    let mut segments: Vec<BranchSegment> = Vec::with_capacity(420);
    let mut twig_tips: Vec<(u32, Vec3, Vec3)> = Vec::new();
    let bole_h = target_h * cfg.clear_bole_frac;
    let crown_center: Vec3;

    if let Some(bp) = &params.dual_view {
        let col = colonize_dual_view_blueprint(bp, params.seed, age);
        segments = col.segments;
        twig_tips = col
            .foliage_tips
            .into_iter()
            .map(|(id, p, d, _)| (id, p, d))
            .collect();
        crown_center = 0.5 * (bp.bounds_min + bp.bounds_max);
    } else {
        // 1. Graceful slightly sinuous beech bole from z = 0 up to crown split height.
        let trunk_top_h = target_h * rng.range_f32(0.68, 0.84);
        let trunk_steps = 10usize;
        let lean_az = rng.range_f32(0.0, TAU);
        let lean_dir = Vec3::new(lean_az.cos(), lean_az.sin(), 0.0);
        let ortho_dir = Vec3::new(-lean_az.sin(), lean_az.cos(), 0.0);

        let mut trunk_ids: Vec<u32> = Vec::with_capacity(trunk_steps);
        let mut cur_p = Vec3::ZERO;
        let mut prev_id: Option<u32> = None;
        for i in 0..trunk_steps {
            let t1 = (i + 1) as f32 / trunk_steps as f32;
            let z1 = t1 * trunk_top_h;
            let wobble = (t1 * 3.8).sin() * target_h * 0.034;
            let sway = (t1 * 2.1).cos() * target_h * 0.022 * t1;
            let next_p = lean_dir * wobble + ortho_dir * sway + Vec3::new(0.0, 0.0, z1);
            let id = segments.len() as u32;
            segments.push(BranchSegment {
                id,
                parent: prev_id,
                order: 0,
                start: cur_p,
                end: next_p,
                r_base: 0.11,
                r_tip: 0.055,
                is_petiole: false,
                foliage_mass_kg: 0.0,
            });
            trunk_ids.push(id);
            cur_p = next_p;
            prev_id = Some(id);
        }

        // 2. Flared smooth beech root buttresses meeting z = 0.0.
        let root_count = 5usize;
        for k in 0..root_count {
            let az = (k as f32 / root_count as f32) * TAU + rng.signed_f32() * 0.22;
            let dir = Vec3::new(az.cos(), az.sin(), 0.0);
            let r_len = (target_h * 0.065).clamp(0.45, 1.15);
            let id = segments.len() as u32;
            segments.push(BranchSegment {
                id,
                parent: Some(trunk_ids[0]),
                order: 1,
                start: Vec3::new(0.0, 0.0, (target_h * 0.032).clamp(0.18, 0.45)),
                end: dir * r_len,
                r_base: 0.055,
                r_tip: 0.018,
                is_petiole: false,
                foliage_mass_kg: 0.0,
            });
        }

        crown_center = Vec3::new(cur_p.x, cur_p.y, bole_h + (target_h - bole_h) * 0.54);

        // 3. Recursive bifurcating crown skeleton (primary boughs -> secondary -> tertiary twigs).
        struct GrowthNode {
            parent_id: u32,
            start: Vec3,
            dir: Vec3,
            length: f32,
            order: u8,
        }

        let mut stack: Vec<GrowthNode> = Vec::new();
        let golden = 2.399_963_2f32;
        let phase = rng.range_f32(0.0, TAU);
        // per-tree crown asymmetry: skew the whole bough fan per seed
        let crown_skew = Vec3::new(rng.signed_f32() * 0.30, rng.signed_f32() * 0.30, rng.signed_f32() * 0.08);

        for k in 0..cfg.primary_count {
            let frac = k as f32 / (cfg.primary_count.saturating_sub(1).max(1)) as f32;
            let attach_z = (bole_h + frac * (trunk_top_h - bole_h)
                + rng.signed_f32() * 0.045 * (trunk_top_h - bole_h)).clamp(bole_h, trunk_top_h);
            let t_idx = trunk_ids
                .iter()
                .enumerate()
                .min_by(|(_, &a), (_, &b)| {
                    let da = (segments[a as usize].end.z - attach_z).abs();
                    let db = (segments[b as usize].end.z - attach_z).abs();
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i)
                .unwrap_or(trunk_steps - 1);

            let attach_id = trunk_ids[t_idx];
            let attach_pos = segments[attach_id as usize].end;
            let az = phase + k as f32 * golden + rng.signed_f32() * 0.24;
            // stratified tiers: lower boughs reach out flatter, upper ones
            // climb steeper so the crown reads as tiers, not a flat umbrella
            let tier = 0.72 + 0.55 * frac;
            let elev = ((1.0 - cfg.flatness) * rng.range_f32(0.58, 1.02)
                + cfg.flatness * rng.range_f32(0.08, 0.26)) * tier;
            let dir = (Vec3::new(az.cos() * elev.cos(), az.sin() * elev.cos(), elev.sin()) + crown_skew)
                .normalize_or_zero();
            let bough_len = (crown_rx * rng.range_f32(0.44, 0.62)).max(0.75);

            stack.push(GrowthNode {
                parent_id: attach_id,
                start: attach_pos,
                dir,
                length: bough_len,
                order: 1,
            });
        }

        let top_id = *trunk_ids.last().unwrap();
        let top_pos = segments[top_id as usize].end;
        for k in 0..3 {
            let az = phase + 1.1 + k as f32 * (TAU / 3.0) + rng.signed_f32() * 0.25;
            let elev = (1.0 - cfg.flatness * 0.6) * rng.range_f32(0.75, 1.15);
            let dir = (Vec3::new(az.cos() * elev.cos(), az.sin() * elev.cos(), elev.sin()) + crown_skew)
                .normalize_or_zero();
            stack.push(GrowthNode {
                parent_id: top_id,
                start: top_pos,
                dir,
                length: (crown_rz * rng.range_f32(0.38, 0.52)).max(0.65),
                order: 1,
            });
        }

        while let Some(node) = stack.pop() {
            let sub_steps = if node.order <= 1 { 2 } else { 1 };
            let mut p = node.start;
            let mut d = node.dir;
            let mut pid = node.parent_id;
            let seg_l = node.length / sub_steps as f32;

            for s in 0..sub_steps {
                let perp = d.cross(Vec3::Z).normalize_or_zero();
                let perp = if perp.length_squared() > 0.25 { perp } else { Vec3::X };
                let lift = if cfg.flatness > 0.6 {
                    rng.range_f32(-0.04, 0.10)
                } else {
                    rng.range_f32(0.05, 0.26)
                };
                d = (d + perp * (rng.signed_f32() * 0.24) + Vec3::new(0.0, 0.0, lift))
                    .normalize_or_zero();
                let end_p = p + d * seg_l;
                let id = segments.len() as u32;
                let is_terminal = node.order >= cfg.max_order && s + 1 == sub_steps;
                segments.push(BranchSegment {
                    id,
                    parent: Some(pid),
                    order: node.order,
                    start: p,
                    end: end_p,
                    r_base: 0.011,
                    r_tip: 0.008,
                    is_petiole: false,
                    foliage_mass_kg: if is_terminal { 0.35 } else { 0.0 },
                });

                if s + 1 == sub_steps {
                    if node.order < cfg.max_order {
                        let forks = if node.order == 1 { 4 } else { 2 };
                        let side = d.cross(Vec3::Z).normalize_or_zero();
                        let side = if side.length_squared() > 0.25 { side } else { Vec3::X };
                        let up_local = side.cross(d).normalize_or_zero();

                        for f in 0..forks {
                            let spread = match forks {
                                2 => if f == 0 { -0.52 } else { 0.52 },
                                _ => (f as f32 - 1.0) * 0.58,
                            } + rng.signed_f32() * 0.18;
                            let pitch_off = if cfg.flatness > 0.6 {
                                rng.range_f32(-0.10, 0.12)
                            } else {
                                rng.range_f32(-0.08, 0.32)
                            };
                            let mut child_d = (d * spread.cos()
                                + side * spread.sin()
                                + up_local * pitch_off)
                                .normalize_or_zero();
                            if cfg.flatness > 0.5 {
                                child_d.z *= 1.0 - cfg.flatness * 0.72;
                                child_d = child_d.normalize_or_zero();
                            }
                            stack.push(GrowthNode {
                                parent_id: id,
                                start: end_p,
                                dir: child_d,
                                length: (node.length * rng.range_f32(0.60, 0.78)).max(0.32),
                                order: node.order + 1,
                            });
                        }
                    } else {
                        twig_tips.push((id, end_p, d));
                    }
                }

                p = end_p;
                pid = id;
            }
        }
    }

    // Exact pipe-model (`r^2.5`) bottom-up accumulation + McMahon floor (beech hardwood: E=11.5 GPa, rho=740 kg/m³).
    enforce_allometry_and_pipe_model(&mut segments, 2.5, 11.5e9, 740.0, 4.35);

    // Build FloraMesh: Primitive 0 = smooth silvery-grey beech bark, Primitive 1 = folded 4-tri spray cards OR 3D Superformula leaves.
    let mut mesh = FloraMesh::new();
    let target_mean = beech_target_mean_rgb(params.season);
    let use_leaf3d = params.leaf_mode == LeafMode::Leaf3D;
    if !use_leaf3d {
        let spray_tex = generate_beech_spray_texture(params.season, target_mean, params.seed);
        mesh.textures.push(spray_tex);
    }

    mesh.materials.push(MaterialSpec {
        name: "european_beech_bark".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.76,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });
    mesh.materials.push(MaterialSpec {
        name: format!("european_beech_leaves_{:?}", params.season).to_lowercase(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: if use_leaf3d { 0.46 } else { 0.58 },
        metallic: 0.0,
        alpha_mode: if use_leaf3d {
            AlphaMode::Opaque
        } else {
            AlphaMode::Mask { cutoff: 0.42 }
        },
        double_sided: true,
        texture_index: if use_leaf3d { None } else { Some(0) },
    });

    let mut leaf3d_params = SuperformulaParams::preset(LeafPreset::Beech);
    // Tint 3D Superformula leaves to match season
    let mean_lin = [
        (target_mean[0] as f32 / 255.0).powf(2.2),
        (target_mean[1] as f32 / 255.0).powf(2.2),
        (target_mean[2] as f32 / 255.0).powf(2.2),
    ];
    leaf3d_params.color_base = [mean_lin[0] * 0.85, mean_lin[1] * 0.85, mean_lin[2] * 0.85];
    leaf3d_params.color_tip = [mean_lin[0] * 1.25, mean_lin[1] * 1.25, mean_lin[2] * 1.25];
    leaf3d_params.vein_color = [mean_lin[0] * 1.45, mean_lin[1] * 1.45, mean_lin[2] * 1.20];

    let mut wood_prim = MeshPrimitive::new("european_beech_wood", 0, false);
    append_branch_tubes(
        &mut wood_prim,
        &segments,
        TubeStyle {
            // Smooth silvery-grey beech bark calibrated near sRGB (88, 87, 71)
            base_color: [0.16, 0.16, 0.13],
            upper_color: [0.24, 0.24, 0.21],
            transition_start: 0.18,
            transition_end: 0.72,
            root_flute_amp: 0.12,
            root_flute_lobes: 5.0,
            ring_ridge_amp: 0.0,
            ring_ridge_freq: 0.0,
        },
        target_h,
    );
    let wood_manifold = audit_manifold(&wood_prim.vertices, &wood_prim.indices);

    // 4. Shell-only clumped canopy with 3D-noise sky holes + folded 4-tri spray cards.
    let mut leaf_prim = MeshPrimitive::new("european_beech_sprays", 1, true);
    let mut placed_tips = 0usize;

    // Precompute actual twig envelope extents so shell normalization matches realized crown geometry.
    let mut max_r_xy = crown_rx.max(1.0);
    let mut max_dz = crown_rz.max(1.0);
    for &(_, tip, _) in &twig_tips {
        let dxy = Vec3::new(tip.x - crown_center.x, tip.y - crown_center.y, 0.0).length();
        let dz = (tip.z - crown_center.z).abs();
        max_r_xy = max_r_xy.max(dxy);
        max_dz = max_dz.max(dz);
    }

    for &(seg_id, tip, dir) in &twig_tips {
        if params.season == Season::Winter {
            // Winter beech: mostly bare sculptural silhouette with ~8% marcescent lower twigs
            if rng.next_f32() > 0.08 || tip.z > crown_center.z {
                continue;
            }
        }

        let rel = Vec3::new(
            (tip.x - crown_center.x) / max_r_xy,
            (tip.y - crown_center.y) / max_r_xy,
            (tip.z - crown_center.z) / max_dz,
        );
        let env_dist = rel.length();
        // Shell-only gate: leave shaded inner crown limbs visibly bare!
        if env_dist < cfg.shell_inner && tip.z < crown_center.z + max_dz * 0.35 {
            continue;
        }
        // Sky-hole clumping via deterministic 3D fBm noise
        let clump_noise = fbm3(tip * 0.42, 3, params.seed ^ 0x5678);
        if clump_noise < cfg.hole_threshold {
            continue;
        }

        placed_tips += 1;
        let sprays_here = if params.season == Season::Winter {
            2
        } else {
            rng.range_usize(16, 19)   // denser leaf volume on every twig tip
        };
        let sun_factor = (0.76 + 0.34 * ((tip.z - bole_h) / (target_h - bole_h).max(1.0)).clamp(0.0, 1.0))
            .clamp(0.74, 1.18);

        for s in 0..sprays_here {
            let az_off = (s as f32 / sprays_here as f32) * TAU + rng.signed_f32() * 0.95;
            let rad_dir = Vec3::new(az_off.cos(), az_off.sin(), 0.0);
            let spray_rad = if s % 3 == 0 {
                rng.range_f32(0.05, 0.30)   // interior fill closes crown gaps
            } else {
                rng.range_f32(0.22, 0.66)   // outer clusters
            };
            let spray_offset = rad_dir * spray_rad
                + Vec3::new(0.0, 0.0, rng.range_f32(-0.34, 0.44));
            let mut spray_fwd = (dir * 0.45
                + rad_dir * 0.65
                + Vec3::new(0.0, 0.0, rng.range_f32(-0.35, 0.58)))
            .normalize_or_zero();
            let up_hint = if cfg.flatness > 0.6 {
                spray_fwd.z *= 0.32;
                spray_fwd = spray_fwd.normalize_or_zero();
                (Vec3::Z + rad_dir * 0.25).normalize_or_zero()
            } else {
                // Varied 3D orientation so beech crown looks full and sculptural from elevation & top views
                (Vec3::Z + rad_dir * rng.range_f32(0.15, 1.05)).normalize_or_zero()
            };
            let card_w = rng.range_f32(0.56, 0.88) * (0.68 + 0.32 * age);
            let card_l = rng.range_f32(0.60, 0.94) * (0.68 + 0.32 * age);
            let fold = rng.range_f32(0.11, 0.20) * (0.68 + 0.32 * age);
            let var = rng.range_f32(0.78, 1.20) * sun_factor;
            let hue_shift = rng.range_f32(-0.07, 0.07);
            let tint = [var * (1.0 + hue_shift), var, var * (1.0 - hue_shift), 1.0];

            if use_leaf3d {
                // Hero 3D Superformula leaves clustered directly along the twig
                let leaf_scale = rng.range_f32(2.2, 3.0) * (0.68 + 0.32 * age) * (0.85 + 0.15 * crown_h);   // bigger overlapping leaves
                append_leaf3d_instance(
                    &mut leaf_prim,
                    &leaf3d_params,
                    None,
                    tip + spray_offset * 0.45,
                    spray_fwd,
                    up_hint,
                    leaf_scale,
                    tint,
                    seg_id as u16,
                    6,
                    2,
                );
            } else {
                append_folded_spray_card(
                    &mut leaf_prim,
                    tip + spray_offset - spray_fwd * (card_l * 0.25),
                    spray_fwd,
                    up_hint,
                    card_w,
                    card_l,
                    fold,
                    tint,
                    seg_id as u16,
                );
            }
        }
    }

    // Fallback: guarantee non-winter beech never ends up completely leafless on extreme seeds
    if params.season != Season::Winter && placed_tips == 0 {
        for &(seg_id, tip, dir) in twig_tips.iter().take(24) {
            if use_leaf3d {
                append_leaf3d_instance(
                    &mut leaf_prim,
                    &leaf3d_params,
                    None,
                    tip,
                    dir,
                    Vec3::Z,
                    2.6,
                    [1.0, 1.0, 1.0, 1.0],
                    seg_id as u16,
                    6,
                    2,
                );
            } else {
                append_folded_spray_card(
                    &mut leaf_prim,
                    tip,
                    dir,
                    Vec3::Z,
                    0.85,
                    0.90,
                    0.14,
                    [1.0, 1.0, 1.0, 1.0],
                    seg_id as u16,
                );
            }
        }
    }

    mesh.primitives.push(wood_prim);
    if !leaf_prim.vertices.is_empty() {
        mesh.primitives.push(leaf_prim);
    }

    let skeleton = BotanicalSkeleton {
        species: SpeciesPreset::EuropeanBeech,
        age,
        season: params.season,
        segments,
    };
    let silhouette_iou = params
        .dual_view
        .as_ref()
        .map(|bp| compute_dual_view_silhouette_iou(&mesh, bp));
    let floating_leaves = audit_floating_leaves(&mesh, &skeleton, 1.85);

    GeneratedFlora {
        skeleton,
        mesh,
        wood_manifold,
        floating_leaves,
        silhouette_iou,
    }
}
