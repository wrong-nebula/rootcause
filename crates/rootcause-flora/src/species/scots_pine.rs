//! Hero Species #1: Scots Pine (`Pinus sylvestris`).
//! - Gripping root buttresses at `z = 0`
//! - Crooked phototropic S-curve trunk with dark lower fissures -> warm orange-russet upper bark
//! - Self-pruned clear lower bole + asymmetric tiered horizontal limbs
//! - Clustered horizontal needle pads with dramatic negative space revealing orange limbs underneath
//! - Ready for M1.2 dual-view blueprint guidance (`BlueprintGuide`)

use crate::blueprint::{
    audit_floating_leaves, colonize_dual_view_blueprint, compute_dual_view_silhouette_iou,
};
use crate::foliage::{append_folded_spray_card, generate_pine_needle_texture};
use crate::species::TreeParams;
use crate::tube::{append_branch_tubes, TubeStyle};
use crate::{
    enforce_allometry_and_pipe_model, enforce_allometry_with_junction_margin, BotanicalSkeleton, BranchSegment, GeneratedFlora,
    SpeciesPreset,
};
use glam::Vec3;
use rootcause_core::{
    audit_manifold, AlphaMode, DeterministicRng, FloraMesh, MaterialSpec, MeshPrimitive, Vertex,
};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

/// Stand-grown Scots pine habit, fitted to TreeQSM models of laser-scanned pines
/// (`experiments/scots_pine_qsm`). Limbs are spread along the stem instead of following the
/// hand-drawn hero tiers, and limb radii come from the pipe model rather than a trunk ratio.
///
/// Not validated: on held-out pines it matches branch diameter and stem slenderness, but KS
/// still rejects branch length, insertion height, insertion angle, branch count and fork
/// area ratio (see the experiment README).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScotsPineHabit {
    /// First-order limbs on the stem.
    pub limbs: u32,
    /// Lowest limb insertion, as a fraction of tree height.
    pub crown_base: f32,
    /// Reach of a limb at the crown base, as a fraction of tree height.
    pub limb_reach: f32,
    /// Reach falls as `(1 - u)^reach_taper` from crown base (`u = 0`) to apex (`u = 1`).
    pub reach_taper: f32,
    /// Log-normal spread of individual limb reach.
    pub reach_spread: f32,
    /// Mean limb elevation above the horizontal at insertion, degrees.
    pub limb_pitch_deg: f32,
    /// Standard deviation of limb elevation, degrees.
    pub pitch_spread_deg: f32,
    /// Radius of the needle-bearing twigs the pipe model sums from, metres.
    pub twig_radius_m: f32,
    /// Pipe-model exponent `p` in `r_parent^p = sum r_child^p`.
    pub pipe_exponent: f32,
    /// McMahon buckling safety factor used as the wood radius floor.
    pub buckling_safety: f32,
}

impl Default for ScotsPineHabit {
    /// Best fit on 20 Belgian pines (`experiments/scots_pine_qsm/results/fit.json`).
    fn default() -> Self {
        Self {
            limbs: 69,
            crown_base: 0.46245,
            limb_reach: 0.135946,
            reach_taper: 1.16754,
            reach_spread: 0.625801,
            limb_pitch_deg: 7.97873,
            pitch_spread_deg: 20.4786,
            twig_radius_m: 0.00605189,
            pipe_exponent: 2.04267,
            buckling_safety: 1.77571,
        }
    }
}

impl ScotsPineHabit {
    /// DSL keywords that select or tune this habit.
    pub const KEYWORDS: [&'static str; 10] = [
        "limbs",
        "crown_base",
        "limb_reach",
        "reach_taper",
        "reach_spread",
        "limb_pitch_deg",
        "pitch_spread_deg",
        "twig_radius_m",
        "pipe_exponent",
        "buckling_safety",
    ];

    /// Set one keyword, clamped to a range the generator stays well formed in.
    pub fn set(&mut self, key: &str, v: f32) -> Result<(), String> {
        match key {
            "limbs" => self.limbs = v.round().clamp(1.0, 200.0) as u32,
            "crown_base" => self.crown_base = v.clamp(0.05, 0.95),
            "limb_reach" => self.limb_reach = v.clamp(0.005, 0.6),
            "reach_taper" => self.reach_taper = v.clamp(0.0, 4.0),
            "reach_spread" => self.reach_spread = v.clamp(0.0, 2.0),
            "limb_pitch_deg" => self.limb_pitch_deg = v.clamp(-60.0, 80.0),
            "pitch_spread_deg" => self.pitch_spread_deg = v.clamp(0.0, 60.0),
            "twig_radius_m" => self.twig_radius_m = v.clamp(0.001, 0.03),
            "pipe_exponent" => self.pipe_exponent = v.clamp(1.5, 4.0),
            "buckling_safety" => self.buckling_safety = v.clamp(0.5, 6.0),
            _ => return Err(format!("unknown scots_pine habit keyword `{key}`")),
        }
        Ok(())
    }
}

pub fn generate(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0x5C07_591E_0001);
    let age = params.age.clamp(0.05, 1.0);
    let target_h = params
        .dual_view
        .as_ref()
        .map(|bp| (bp.bounds_max.z - bp.bounds_min.z).max(2.0))
        .or(params.height_m)
        .unwrap_or_else(|| 3.2 + 11.3 * age.powf(0.82));

    let mut segments: Vec<BranchSegment>;
    let mut terminal_pads: Vec<(u32, Vec3, Vec3, f32)>;

    if let Some(bp) = &params.dual_view {
        // M1.2 Dual-View Orthographic Blueprint Guidance + Envelope-Pruned Space Colonization
        let colonized = colonize_dual_view_blueprint(bp, params.seed, age);
        segments = colonized.segments;
        terminal_pads = colonized.foliage_tips;
    } else {
        segments = Vec::with_capacity(256);
        terminal_pads = Vec::new();
        generate_procedural_pine_skeleton(params, age, target_h, &mut rng, &mut segments, &mut terminal_pads);
    }

    // Enforce pipe-model + McMahon elastic-similarity floor (Scots pine softwood: E=9.5 GPa, rho=780 kg/m³).
    match (&params.scots_pine_habit, &params.dual_view) {
        (Some(h), None) => enforce_allometry_with_junction_margin(
            &mut segments,
            h.pipe_exponent,
            9.5e9,
            780.0,
            h.buckling_safety,
            1.0,
        ),
        _ => enforce_allometry_and_pipe_model(&mut segments, 2.5, 9.5e9, 780.0, 4.35),
    }

    // Build FloraMesh: Primitive 0 = watertight bark tubes, Primitive 1 = horizontal needle pad cards.
    let mut mesh = FloraMesh::new();
    let needle_tex = generate_pine_needle_texture(params.seed);
    mesh.textures.push(needle_tex);

    mesh.materials.push(MaterialSpec {
        name: "scots_pine_bark".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.88,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });
    mesh.materials.push(MaterialSpec {
        name: "scots_pine_needles".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.68,
        metallic: 0.0,
        alpha_mode: AlphaMode::Mask { cutoff: 0.42 },
        double_sided: true,
        texture_index: Some(0),
    });

    let mut wood_prim = MeshPrimitive::new("scots_pine_wood", 0, false);
    append_branch_tubes(
        &mut wood_prim,
        &segments,
        TubeStyle {
            // Iconic Scots pine bark: dark fissured grey-brown lower trunk -> rich warm cinnamon-orange upper bark
            base_color: [0.15, 0.12, 0.10],
            upper_color: [0.68, 0.32, 0.13],
            transition_start: 0.28,
            transition_end: 0.54,
            root_flute_amp: 0.18,
            root_flute_lobes: 5.0,
            ring_ridge_amp: 0.0,
            ring_ridge_freq: 0.0,
        },
        target_h,
    );
    let wood_manifold = audit_manifold(&wood_prim.vertices, &wood_prim.indices);

    let mut needle_prim = MeshPrimitive::new("scots_pine_needle_pads", 1, true);
    let is_blueprint = params.dual_view.is_some();
    for &(seg_id, tip, dir, pad_scale) in &terminal_pads {
        let horiz = Vec3::new(dir.x, dir.y, 0.0).normalize_or_zero();
        let horiz = if horiz.length_squared() > 0.25 { horiz } else { Vec3::X };
        let side = Vec3::new(-horiz.y, horiz.x, 0.0);

        // Build a lush volumetric cloud-like pine pad cushion anchored tightly to `tip`
        // (keeps `is_blueprint` bit-exact for parity benchmarks while giving procedural biome pines plush layered crowns!)
        let cards_per_pad = if is_blueprint { 10usize } else { 18usize };
        let scale_mult = if is_blueprint { 0.80 } else { 1.24 };
        let ps = pad_scale * scale_mult;

        for c in 0..cards_per_pad {
            let ang = (c as f32 / cards_per_pad as f32) * TAU + rng.signed_f32() * 0.32;
            let radial_dir = horiz * ang.cos() + side * ang.sin();
            let (ring_r, lift_z, pitch, up_tilt, w_mult, shade) = if c < cards_per_pad / 3 {
                (
                    rng.range_f32(0.08, 0.36) * ps,
                    if is_blueprint {
                        rng.range_f32(-0.14, 0.06) * ps
                    } else {
                        rng.range_f32(0.01, 0.12) * ps
                    },
                    rng.range_f32(0.05, 0.26),
                    0.22,
                    1.02,
                    0.82,
                )
            } else if c < (cards_per_pad * 5) / 6 {
                (
                    rng.range_f32(0.05, 0.28) * ps,
                    if is_blueprint {
                        rng.range_f32(-0.08, 0.20) * ps
                    } else {
                        rng.range_f32(0.08, 0.28) * ps
                    },
                    rng.range_f32(0.45, 0.92),
                    0.68,
                    0.96,
                    0.98,
                )
            } else {
                (
                    rng.range_f32(0.0, 0.16) * ps,
                    rng.range_f32(0.14, 0.34) * ps,
                    rng.range_f32(0.18, 0.52),
                    0.35,
                    0.88,
                    1.14,
                )
            };

            let card_origin = tip + radial_dir * ring_r + Vec3::new(0.0, 0.0, lift_z);
            // Under dual-view blueprint mode, ensure card centers stay inside the canopy visual hull
            if let Some(bp) = &params.dual_view {
                if !bp.contains_canopy(card_origin) {
                    continue;
                }
            }
            let card_fwd = (radial_dir + Vec3::new(0.0, 0.0, pitch)).normalize_or_zero();
            let up_hint = (Vec3::Z + radial_dir * up_tilt).normalize_or_zero();
            let card_w = rng.range_f32(0.68, 1.02) * ps * w_mult;
            let card_l = rng.range_f32(0.64, 0.96) * ps * w_mult;
            let fold = rng.range_f32(0.12, 0.22) * ps;
            let tint = [shade * 0.95, shade * 1.03, shade * 0.92, 1.0];

            append_folded_spray_card(
                &mut needle_prim,
                card_origin - card_fwd * (card_l * 0.32),
                card_fwd,
                up_hint,
                card_w,
                card_l,
                fold,
                tint,
                seg_id as u16,
            );
        }
    }

    // Opaque dark-green pad cores sit just under the needle cards so each
    // horizontal pad reads as a solid mass of foliage from below instead of
    // a see-through net of needles showing pale sky through the gaps.
    if !is_blueprint && !terminal_pads.is_empty() {
        mesh.materials.push(MaterialSpec {
            name: "scots_pine_pad_core".to_string(),
            base_color: [0.09, 0.15, 0.065, 1.0],
            roughness: 0.86,
            metallic: 0.0,
            alpha_mode: AlphaMode::Opaque,
            double_sided: true,
            texture_index: None,
        });
        let mut core_prim = MeshPrimitive::new("scots_pine_pad_core", 2, true);
        for &(seg_id, tip, _dir, pad_scale) in &terminal_pads {
            let ps = pad_scale * 1.24;
            let n = 9usize;
            let rot = rng.range_f32(0.0, TAU);
            let center = tip + Vec3::new(0.0, 0.0, 0.03 * ps);
            let tint_c = [
                0.78 + rng.range_f32(-0.08, 0.08),
                0.84 + rng.range_f32(-0.06, 0.06),
                0.66,
                1.0,
            ];
            let joints = [seg_id as u16, 0, 0, 0];
            let weights = [1.0, 0.0, 0.0, 0.0];
            let base = core_prim.vertices.len() as u32;
            core_prim.vertices.push(Vertex::new(
                center,
                Vec3::Z,
                [0.5, 0.5],
                tint_c,
                joints,
                weights,
            ));
            for k in 0..n {
                let a = rot + k as f32 * TAU / n as f32;
                let rr = ps * rng.range_f32(0.50, 0.72);
                let p = center
                    + Vec3::new(
                        a.cos() * rr,
                        a.sin() * rr,
                        -0.12 * rr + rng.range_f32(-0.02, 0.02) * ps,
                    );
                core_prim.vertices.push(Vertex::new(
                    p,
                    Vec3::Z,
                    [0.5, 0.5],
                    tint_c,
                    joints,
                    weights,
                ));
            }
            for k in 0..n {
                let a = base + 1 + k as u32;
                let b = base + 1 + ((k + 1) % n) as u32;
                core_prim.indices.extend_from_slice(&[base, a, b]);
            }
        }
        mesh.primitives.push(core_prim);
    }
    mesh.primitives.push(wood_prim);
    mesh.primitives.push(needle_prim);

    let skeleton = BotanicalSkeleton {
        species: SpeciesPreset::ScotsPine,
        age,
        season: params.season,
        segments,
    };
    let silhouette_iou = params
        .dual_view
        .as_ref()
        .map(|bp| compute_dual_view_silhouette_iou(&mesh, bp));
    let floating_leaves = audit_floating_leaves(&mesh, &skeleton, if is_blueprint { 1.85 } else { 2.35 });

    GeneratedFlora {
        skeleton,
        mesh,
        wood_manifold,
        floating_leaves,
        silhouette_iou,
    }
}

fn generate_procedural_pine_skeleton(
    params: &TreeParams,
    age: f32,
    target_h: f32,
    rng: &mut DeterministicRng,
    segments: &mut Vec<BranchSegment>,
    terminal_pads: &mut Vec<(u32, Vec3, Vec3, f32)>,
) {

    let habit = params.scots_pine_habit;
    // 1. Crooked phototropic S-curve trunk grounded at z = 0.
    // The measured habit spreads limbs along the stem, so it needs finer trunk segments to attach to.
    let trunk_steps = match habit {
        Some(_) => ((target_h / 0.35).round() as usize).clamp(11, 120),
        None => 11usize,
    };
    // The measured habit starts the stem thin and lets the pipe model and buckling floor size it.
    let base_r = match habit {
        Some(h) => h.twig_radius_m * 2.0,
        None => (0.075 + 0.255 * (target_h / 14.0).powf(1.25)).max(0.06),
    };
    // Root buttresses are built before radii are enforced; size them from the expected stem
    // (the McMahon floor for the stem height) instead of the thin starting radius.
    let root_r = match habit {
        Some(h) => {
            let denominator = 0.792 * (9.5e9 / (780.0 * 9.81));
            (0.5 * ((h.buckling_safety * target_h).powi(3) / denominator).sqrt()).max(0.03)
        }
        None => base_r,
    };
    let bend_az = rng.range_f32(0.0, TAU);
    let bend_dir = Vec3::new(bend_az.cos(), bend_az.sin(), 0.0);
    let side_dir = Vec3::new(-bend_az.sin(), bend_az.cos(), 0.0);
    let s_amp = target_h * rng.range_f32(0.065, 0.105);
    let lean_amp = target_h * rng.range_f32(0.04, 0.08);

    let mut trunk_pts: Vec<Vec3> = Vec::with_capacity(trunk_steps + 1);
    for i in 0..=trunk_steps {
        let t = i as f32 / trunk_steps as f32;
        let z = t * target_h * 0.94;
        // Phototropic S-curve: subtle bow in mid-bole, slight correction near crown apex
        let s_wave = (t * PI * 1.45 - 0.35).sin() * s_amp * t.powf(0.85);
        let side_wave = (t * PI * 2.1).sin() * (s_amp * 0.32) * t;
        let lean = t * t * lean_amp;
        let p = bend_dir * (s_wave + lean) + side_dir * side_wave + Vec3::new(0.0, 0.0, z);
        trunk_pts.push(if i == 0 { Vec3::ZERO } else { p });
    }

    let mut trunk_ids: Vec<u32> = Vec::with_capacity(trunk_steps);
    let mut prev_id: Option<u32> = None;
    for i in 0..trunk_steps {
        let t0 = i as f32 / trunk_steps as f32;
        let t1 = (i + 1) as f32 / trunk_steps as f32;
        let r0 = base_r * (1.0 - 0.72 * t0.powf(0.95)).max(0.045);
        let r1 = base_r * (1.0 - 0.72 * t1.powf(0.95)).max(0.036);
        let id = segments.len() as u32;
        segments.push(BranchSegment {
            id,
            parent: prev_id,
            order: 0,
            start: trunk_pts[i],
            end: trunk_pts[i + 1],
            r_base: r0,
            r_tip: r1,
            is_petiole: false,
            foliage_mass_kg: 0.0,
        });
        trunk_ids.push(id);
        prev_id = Some(id);
    }

    // 2. Ground-gripping root buttresses anchored cleanly at z = 0.0.
    let root_count = 5usize;
    for r_idx in 0..root_count {
        let az = (r_idx as f32 / root_count as f32) * TAU + rng.signed_f32() * 0.25;
        let dir_xy = Vec3::new(az.cos(), az.sin(), 0.0);
        let root_start = Vec3::new(0.0, 0.0, (root_r * 1.15).min(0.45));
        let root_len = root_r * rng.range_f32(2.6, 3.8);
        let mid_pt = dir_xy * (root_len * 0.55) + Vec3::new(0.0, 0.0, root_r * 0.32);
        let end_pt = dir_xy * root_len + Vec3::new(0.0, 0.0, 0.0);

        let id0 = segments.len() as u32;
        segments.push(BranchSegment {
            id: id0,
            parent: Some(trunk_ids[0]),
            order: 1,
            start: root_start,
            end: mid_pt,
            r_base: root_r * 0.42,
            r_tip: root_r * 0.24,
            is_petiole: false,
            foliage_mass_kg: 0.0,
        });
        let id1 = segments.len() as u32;
        segments.push(BranchSegment {
            id: id1,
            parent: Some(id0),
            order: 2,
            start: mid_pt,
            end: end_pt,
            r_base: root_r * 0.24,
            r_tip: root_r * 0.08,
            is_petiole: false,
            foliage_mass_kg: 0.0,
        });
    }

    // 3. Tiered asymmetric horizontal limbs (either blueprint-guided or iconic phototropic Scots pine tiers).
    let mut tier_specs: Vec<(usize, Vec3, f32, f32)> = Vec::new(); // (trunk_seg_idx, azimuth_dir, reach, pitch)
    if let Some(bp) = &params.blueprint {
        if !bp.primary_branches.is_empty() {
            for bg in &bp.primary_branches {
                if bg.points.len() >= 2 {
                    let p0 = bg.points[0];
                    // Attach to closest trunk segment
                    let t_idx = trunk_ids
                        .iter()
                        .enumerate()
                        .min_by(|(_, &a), (_, &b)| {
                            let da = segments[a as usize].end.distance_squared(p0);
                            let db = segments[b as usize].end.distance_squared(p0);
                            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .map(|(i, _)| i)
                        .unwrap_or(trunk_steps / 2);
                    let delta = *bg.points.last().unwrap() - p0;
                    let horiz = Vec3::new(delta.x, delta.y, 0.0);
                    let reach = horiz.length().max(0.8);
                    let pitch = (delta.z / reach).clamp(-0.15, 0.55);
                    tier_specs.push((t_idx, horiz.normalize_or_zero(), reach, pitch));
                }
            }
        }
    }

    if let (true, Some(h)) = (tier_specs.is_empty(), habit) {
        let golden = 2.399_963_2f32;
        let base_phase = bend_az + 0.45;
        let n = h.limbs.max(1) as usize;
        for k in 0..n {
            let u = ((k as f32 + rng.next_f32()) / n as f32).clamp(0.0, 1.0);
            let hf = h.crown_base + (0.98 - h.crown_base) * u;
            let t_idx = ((hf * trunk_steps as f32).round() as usize).clamp(1, trunk_steps - 1);
            let az = base_phase + (k as f32) * golden + rng.signed_f32() * 0.28;
            let dir = Vec3::new(az.cos(), az.sin(), 0.0);
            let reach = (target_h
                * h.limb_reach
                * (1.0 - u).max(0.02).powf(h.reach_taper)
                * (h.reach_spread * rng.normal_approx()).exp())
            .clamp(0.08, target_h * 0.6);
            let elev = (h.limb_pitch_deg + h.pitch_spread_deg * rng.normal_approx())
                .clamp(-75.0, 80.0)
                .to_radians();
            // `pitch` is a slope: the loop below adds it to a unit horizontal direction.
            tier_specs.push((t_idx, dir, reach, elev.tan()));
        }
    }

    if tier_specs.is_empty() {
        // Iconic Scots pine silhouette (matching pine_blueprint_dualview.jpg):
        // 1 low character limb, then 2-3 broad dramatic horizontal tiers, then an asymmetrical dome crown.
        let golden = 2.399_963_2f32;
        let base_phase = bend_az + 0.45;
        let limb_plan: &[(f32, f32, f32)] = &[
            // (height_frac, reach_frac_of_H, initial_pitch)
            (0.46, 0.25, -0.04),
            (0.57, 0.34, 0.06),
            (0.61, 0.29, 0.08),
            (0.69, 0.39, 0.07),
            (0.73, 0.32, 0.12),
            (0.79, 0.34, 0.14),
            (0.84, 0.27, 0.18),
            (0.89, 0.23, 0.24),
            (0.94, 0.18, 0.36),
            (0.98, 0.14, 0.52),
        ];

        for (k, &(hf, rf, pitch)) in limb_plan.iter().enumerate() {
            let t_idx = ((hf * trunk_steps as f32).round() as usize).clamp(3, trunk_steps - 1);
            let az = base_phase + (k as f32) * golden + rng.signed_f32() * 0.28;
            let dir = Vec3::new(az.cos(), az.sin(), 0.0);
            let reach = target_h * rf * rng.range_f32(0.86, 1.16);
            tier_specs.push((t_idx, dir, reach, pitch + rng.signed_f32() * 0.06));
        }
    }

    for (limb_idx, (t_idx, dir_xy, reach, pitch)) in tier_specs.into_iter().enumerate() {
        let parent_trunk_id = trunk_ids[t_idx];
        let mut cur_pos = segments[parent_trunk_id as usize].end;
        let mut cur_parent = parent_trunk_id;
        let mut cur_dir = (dir_xy + Vec3::new(0.0, 0.0, pitch)).normalize_or_zero();
        let limb_steps = 4usize;
        let step_len = reach / limb_steps as f32;
        // The measured habit lets the pipe model size limbs from their twigs.
        let limb_r0 = match habit {
            Some(h) => h.twig_radius_m,
            None => (segments[parent_trunk_id as usize].r_tip * 0.58).max(0.045),
        };
        let floor_scale = if habit.is_some() { 0.0 } else { 1.0 };

        let side_ortho = Vec3::new(-dir_xy.y, dir_xy.x, 0.0).normalize_or_zero();

        for s in 0..limb_steps {
            let frac = s as f32 / limb_steps as f32;
            // Gnarled pine limb: slight dip mid-span then phototropic upturn toward tip
            let lift = if s + 1 == limb_steps {
                0.24
            } else if s == 1 {
                -0.06
            } else {
                0.08
            };
            let lateral_crook = rng.signed_f32() * 0.22;
            cur_dir = (cur_dir + side_ortho * lateral_crook + Vec3::new(0.0, 0.0, lift))
                .normalize_or_zero();
            let next_pos = cur_pos + cur_dir * step_len;
            let r0 = (limb_r0 * (1.0 - 0.58 * frac)).max(0.022 * floor_scale);
            let r1 = (limb_r0 * (1.0 - 0.58 * ((s + 1) as f32 / limb_steps as f32))).max(0.016 * floor_scale);

            let seg_id = segments.len() as u32;
            segments.push(BranchSegment {
                id: seg_id,
                parent: Some(cur_parent),
                order: 1,
                start: cur_pos,
                end: next_pos,
                r_base: r0,
                r_tip: r1,
                is_petiole: false,
                foliage_mass_kg: 0.0,
            });

            // Fork horizontal secondary boughs from mid/outer limb joints to form wide tiered pads
            if s >= 1 {
                // The measured habit sets bough count by limb length, so the pipe model gives
                // long limbs thicker bases; the hero keeps its fixed 2-3 boughs per joint.
                let sub_count = match habit {
                    Some(_) => {
                        let per_step = step_len / 0.3 + rng.next_f32();
                        (per_step.floor() as usize + usize::from(s == limb_steps - 1)).min(6)
                    }
                    None if s == limb_steps - 1 => 3,
                    None => 2,
                };
                for b in 0..sub_count {
                    let spread = match sub_count {
                        2 => if b == 0 { -0.58 } else { 0.58 },
                        3 => (b as f32 - 1.0) * 0.62,
                        1 => rng.signed_f32().signum() * 0.58,
                        n => (b as f32 / (n - 1) as f32 - 0.5) * 1.6,
                    } + rng.signed_f32() * 0.16;
                    let horiz_dir = Vec3::new(cur_dir.x, cur_dir.y, 0.0).normalize_or_zero();
                    let sub_xy = (horiz_dir * spread.cos() + side_ortho * spread.sin()).normalize_or_zero();
                    let sub_dir = (sub_xy + Vec3::new(0.0, 0.0, rng.range_f32(0.14, 0.34))).normalize_or_zero();
                    let min_sub = if habit.is_some() { 0.12 } else { 0.45 };
                    let sub_len = (step_len * rng.range_f32(0.75, 1.15)).clamp(min_sub, 1.55);
                    let sub_end = next_pos + sub_dir * sub_len;

                    // Blueprint canopy lobe check if supplied
                    let inside_bp = params
                        .blueprint
                        .as_ref()
                        .filter(|bp| !bp.canopy_lobes.is_empty())
                        .map(|bp| bp.canopy_lobes.iter().any(|l| l.contains(sub_end)))
                        .unwrap_or(true);
                    if !inside_bp {
                        continue;
                    }

                    let sub_id = segments.len() as u32;
                    segments.push(BranchSegment {
                        id: sub_id,
                        parent: Some(seg_id),
                        order: 2,
                        start: next_pos,
                        end: sub_end,
                        r_base: habit.map_or((r1 * 0.68).max(0.015), |h| h.twig_radius_m * 1.2),
                        r_tip: habit.map_or((r1 * 0.42).max(0.011), |h| h.twig_radius_m),
                        is_petiole: false,
                        foliage_mass_kg: 0.45,
                    });

                    // 2 upturned terminal needle twigs per secondary bough
                    for tw in 0..2 {
                        let tw_sign = if tw == 0 { -1.0 } else { 1.0 };
                        let tw_ortho = Vec3::new(-sub_xy.y, sub_xy.x, 0.0);
                        let tw_dir = (sub_xy * 0.85
                            + tw_ortho * (tw_sign * rng.range_f32(0.32, 0.58))
                            + Vec3::new(0.0, 0.0, rng.range_f32(0.20, 0.44)))
                        .normalize_or_zero();
                        let tw_len = rng.range_f32(0.32, 0.62) * (0.65 + 0.35 * age);
                        let tw_end = sub_end + tw_dir * tw_len;
                        let tw_id = segments.len() as u32;
                        segments.push(BranchSegment {
                            id: tw_id,
                            parent: Some(sub_id),
                            order: 3,
                            start: sub_end,
                            end: tw_end,
                            r_base: habit.map_or(0.012, |h| h.twig_radius_m),
                            r_tip: habit.map_or(0.008, |h| h.twig_radius_m * 0.67),
                            is_petiole: false,
                            foliage_mass_kg: 0.85,
                        });
                        let pad_scale = (0.72 + 0.48 * age) * if limb_idx == 0 { 0.80 } else { 1.0 };
                        terminal_pads.push((tw_id, tw_end, tw_dir, pad_scale));
                    }
                }
            }

            cur_pos = next_pos;
            cur_parent = seg_id;
        }
    }

    // Crown apex pad cluster on trunk top
    let apex_id = *trunk_ids.last().unwrap();
    let apex_pos = segments[apex_id as usize].end;
    for k in 0..4 {
        let az = (k as f32 / 4.0) * TAU + rng.signed_f32() * 0.35;
        let d = Vec3::new(az.cos() * 0.72, az.sin() * 0.72, 0.55).normalize_or_zero();
        let len = (0.45 + 0.45 * age) * rng.range_f32(0.85, 1.15);
        let tip = apex_pos + d * len;
        let id = segments.len() as u32;
        segments.push(BranchSegment {
            id,
            parent: Some(apex_id),
            order: 2,
            start: apex_pos,
            end: tip,
            r_base: habit.map_or(0.022, |h| h.twig_radius_m * 1.4),
            r_tip: habit.map_or(0.012, |h| h.twig_radius_m),
            is_petiole: false,
            foliage_mass_kg: 1.1,
        });
        terminal_pads.push((id, tip, d, 0.95 * (0.7 + 0.3 * age)));
    }
}
