//! Biomechanical auto-rigging:
//! - Habel et al. (2009) tapered Euler-Bernoulli deflection coefficients `(c2, c4)`
//! - Hsu et al. (2022/2023) inverse-statics sag-free gravity preload + forward static equilibrium verifier
//! - Hierarchical glTF 2.0 `SkinRig` selection (capped root-first joint hierarchy + inverse bind matrices)

use crate::{compute_segment_stiffness, BiomechMaterial, BoneStiffness};
use glam::{Mat4, Quat, Vec3};
use rootcause_flora::{BotanicalSkeleton, BranchSegment, SpeciesPreset};
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

const GRAVITY: Vec3 = Vec3::new(0.0, 0.0, -9.81);

/// Per-segment biomechanical rig record combining Habel stiffness and Hsu sag-free preload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiomechBone {
    pub segment_id: u32,
    pub parent: Option<u32>,
    pub order: u8,
    pub is_petiole: bool,
    pub stiffness: BoneStiffness,
    /// Habel (2009) normalized bending deflection polynomial `u(x) = c2*x^2 + c4*x^4`.
    pub habel_c2: f32,
    pub habel_c4: f32,
    /// Cumulative subtree reach `L_eff` (m) from segment start to farthest descendant tip.
    pub effective_reach_m: f32,
    /// Total wood + foliage mass (kg) carried by this segment's subtree.
    pub subtree_mass_kg: f32,
    /// Zero-gravity inverse-statics preload rotation vector (axis * angle in rad, world space).
    pub preload_rot_vec: [f32; 3],
    /// Magnitude of the sag-free preload lift angle in degrees.
    pub preload_angle_deg: f32,
}

/// Complete biomechanical rig for a `BotanicalSkeleton`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiomechRig {
    pub species: SpeciesPreset,
    pub bones: Vec<BiomechBone>,
    pub total_mass_kg: f32,
    pub min_buckling_safety: f32,
    pub max_preload_angle_deg: f32,
}

/// Result of verifying Hsu sag-free preload via forward nonlinear static gravity relaxation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct EquilibriumReport {
    /// Max joint/tip position error (m) after turning on gravity from the preloaded rest pose.
    pub settled_max_error_m: f32,
    /// Max droop (m) that *would* occur under gravity without sag-free preload.
    pub unpreloaded_max_sag_m: f32,
    pub iterations: usize,
}

/// Hierarchical glTF 2.0 skinning rig (capped root-first bone hierarchy + canonical inverse bind matrices).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkinRig {
    pub joints: Vec<SkinJoint>,
    /// Lookup mapping every `BranchSegment.id` -> index in `joints` (`0..joints.len()`).
    pub segment_to_joint: Vec<u16>,
}

/// Single joint in the glTF 2.0 skeleton hierarchy (canonical Z-up meters).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkinJoint {
    pub name: String,
    pub segment_id: u32,
    /// Parent joint index inside `SkinRig.joints` (`None` for root).
    pub parent_joint: Option<usize>,
    /// World bind-pose position (canonical Z-up meters).
    pub world_pos: Vec3,
    /// Local translation relative to parent joint in canonical Z-up meters.
    pub local_translation: Vec3,
    /// Canonical inverse bind matrix (world -> joint-local).
    pub inverse_bind_matrix: Mat4,
}

/// Species-calibrated wood / herbaceous tissue material parameters.
pub fn material_for_species(species: SpeciesPreset, is_petiole: bool) -> BiomechMaterial {
    match species {
        SpeciesPreset::Catalog(id) => {
            let (modulus_gpa, density_kg_m3) = id.profile().wood_defaults();
            BiomechMaterial { youngs_modulus_pa: modulus_gpa * 1e9, density_kg_m3, petiole_torsion_ratio: 0.20 }
        }
        SpeciesPreset::EuropeanLarch => BiomechMaterial {
            youngs_modulus_pa: 10.6e9,
            density_kg_m3: 560.,
            petiole_torsion_ratio: 0.20,
        },
        SpeciesPreset::SouthernMagnolia => BiomechMaterial {
            youngs_modulus_pa: 9.5e9,
            density_kg_m3: 530.,
            petiole_torsion_ratio: 0.20,
        },
        SpeciesPreset::LiveOak => BiomechMaterial {
            youngs_modulus_pa: 10.0e9,
            density_kg_m3: 810.0,
            petiole_torsion_ratio: 0.20,
        },
        SpeciesPreset::AmericanElm => BiomechMaterial {
            youngs_modulus_pa: 9.2e9,
            density_kg_m3: 580.0,
            petiole_torsion_ratio: 0.20,
        },
        SpeciesPreset::NorwaySpruce => BiomechMaterial {
            youngs_modulus_pa: 9.6e9,
            density_kg_m3: 450.0,
            petiole_torsion_ratio: 0.20,
        },
        SpeciesPreset::ScotsPine => BiomechMaterial {
            youngs_modulus_pa: 9.5e9,
            density_kg_m3: 780.0,
            petiole_torsion_ratio: 0.22,
        },
        SpeciesPreset::EuropeanBeech => BiomechMaterial {
            youngs_modulus_pa: 11.5e9,
            density_kg_m3: 740.0,
            petiole_torsion_ratio: 0.20,
        },
        SpeciesPreset::Banana => {
            if is_petiole {
                BiomechMaterial {
                    youngs_modulus_pa: 1.2e9,
                    density_kg_m3: 850.0,
                    // Ennos (2000): hollow U-channel banana petiole is strongly torsionally compliant
                    petiole_torsion_ratio: 0.14,
                }
            } else {
                BiomechMaterial {
                    youngs_modulus_pa: 1.4e9,
                    density_kg_m3: 880.0,
                    petiole_torsion_ratio: 0.25,
                }
            }
        }
        SpeciesPreset::CoastalRedwood => BiomechMaterial {
            youngs_modulus_pa: 8.8e9,
            density_kg_m3: 720.0,
            petiole_torsion_ratio: 0.24,
        },
        SpeciesPreset::SilverBirch => BiomechMaterial {
            youngs_modulus_pa: 10.5e9,
            density_kg_m3: 660.0,
            petiole_torsion_ratio: 0.20,
        },
        SpeciesPreset::JapaneseMaple => BiomechMaterial {
            youngs_modulus_pa: 10.2e9,
            density_kg_m3: 710.0,
            petiole_torsion_ratio: 0.22,
        },
        SpeciesPreset::WeepingWillow => BiomechMaterial {
            youngs_modulus_pa: 8.2e9,
            density_kg_m3: 640.0,
            petiole_torsion_ratio: 0.18,
        },
        SpeciesPreset::Fern => BiomechMaterial {
            youngs_modulus_pa: 1.8e9,
            density_kg_m3: 760.0,
            petiole_torsion_ratio: 0.16,
        },
        SpeciesPreset::AlpineShrub => BiomechMaterial {
            youngs_modulus_pa: 8.5e9,
            density_kg_m3: 760.0,
            petiole_torsion_ratio: 0.24,
        },
        SpeciesPreset::TussockGrass | SpeciesPreset::LawnGrass | SpeciesPreset::MeadowGrassSeedhead | SpeciesPreset::MarshReed | SpeciesPreset::ArcticSedge => BiomechMaterial {
            youngs_modulus_pa: 1.5e9,
            density_kg_m3: 700.0,
            petiole_torsion_ratio: 0.18,
        },
        SpeciesPreset::AcaciaUmbrella | SpeciesPreset::TropicalBroadleaf => BiomechMaterial {
            youngs_modulus_pa: 11.0e9,
            density_kg_m3: 820.0,
            petiole_torsion_ratio: 0.22,
        },
        SpeciesPreset::TropicalPalm => BiomechMaterial {
            youngs_modulus_pa: 7.2e9,
            density_kg_m3: 640.0,
            petiole_torsion_ratio: 0.15,
        },
        SpeciesPreset::MangroveStilt => BiomechMaterial {
            youngs_modulus_pa: 9.8e9,
            density_kg_m3: 880.0,
            petiole_torsion_ratio: 0.24,
        },
        SpeciesPreset::SaguaroCactus | SpeciesPreset::JoshuaYucca => BiomechMaterial {
            youngs_modulus_pa: 6.2e9,
            density_kg_m3: 760.0,
            petiole_torsion_ratio: 0.25,
        },
        SpeciesPreset::CreosoteShrub | SpeciesPreset::MaquisShrub => BiomechMaterial {
            youngs_modulus_pa: 8.2e9,
            density_kg_m3: 750.0,
            petiole_torsion_ratio: 0.23,
        },
    }
}

/// Habel et al. (2009) normalized bending deflection polynomial fit `u(x) = c2*x^2 + c4*x^4`
/// for a linearly tapered circular Euler-Bernoulli cantilever with taper ratio `alpha = r_tip / r_base`.
pub fn habel_deflection_coeffs(alpha: f32) -> (f32, f32) {
    let a = alpha.clamp(0.05, 1.0);
    // Uniform beam (a=1): u(x) ~ 0.75*x^2 + 0.25*x^4 normalized at tip; tapered beam shifts curvature toward tip (higher c4).
    let taper_shift = (1.0 - a).powf(1.35) * 0.48;
    let c4 = (0.25 + taper_shift).clamp(0.25, 0.78);
    let c2 = 1.0 - c4;
    (c2, c4)
}

/// Frustum wood mass (kg) and center-of-mass fraction along the segment (`0..1`).
fn segment_mass_and_com(seg: &BranchSegment, density_kg_m3: f32) -> (f32, Vec3) {
    let l = seg.length().max(1e-4);
    let r1 = seg.r_base.max(1e-4);
    let r2 = seg.r_tip.max(1e-4);
    let vol = (PI * l / 3.0) * (r1 * r1 + r1 * r2 + r2 * r2);
    let m_wood = vol * density_kg_m3;
    let com_frac = (r1 * r1 + 2.0 * r1 * r2 + 3.0 * r2 * r2)
        / (4.0 * (r1 * r1 + r1 * r2 + r2 * r2)).max(1e-8);
    let com_wood = seg.start.lerp(seg.end, com_frac);
    let m_fol = seg.foliage_mass_kg.max(0.0);
    let m_tot = (m_wood + m_fol).max(1e-5);
    let com = (com_wood * m_wood + seg.end * m_fol) / m_tot;
    (m_tot, com)
}

/// Build the full biomechanical rig (McMahon reach-aware safety, Habel stiffness/deflection,
/// Ennos/Tadrist petiole torsion, and Hsu inverse-statics sag-free gravity preload).
pub fn build_biomech_rig(skeleton: &BotanicalSkeleton) -> BiomechRig {
    let n = skeleton.segments.len();
    if n == 0 {
        return BiomechRig {
            species: skeleton.species,
            bones: Vec::new(),
            total_mass_kg: 0.0,
            min_buckling_safety: f32::INFINITY,
            max_preload_angle_deg: 0.0,
        };
    }

    let (children, topo) = topological_order(&skeleton.segments);
    let reaches = skeleton.effective_reaches();

    // 1. Per-segment stiffness & self mass/CoM.
    let mut seg_mass = vec![0.0f32; n];
    let mut seg_com = vec![Vec3::ZERO; n];
    let mut stiffnesses: Vec<BoneStiffness> = Vec::with_capacity(n);

    for (i, seg) in skeleton.segments.iter().enumerate() {
        let mat = material_for_species(skeleton.species, seg.is_petiole);
        let mut st = compute_segment_stiffness(seg, mat);
        // Replace single-segment safety with subdivision-invariant subtree reach safety:
        let l_eff = reaches[i].max(seg.length()).max(1e-4);
        let d = 2.0 * seg.r_base.max(1e-4);
        let h_crit = (0.792 * (mat.youngs_modulus_pa / (mat.density_kg_m3 * 9.81)) * d * d).cbrt();
        st.buckling_safety = h_crit / l_eff;
        stiffnesses.push(st);

        let (m, c) = segment_mass_and_com(seg, mat.density_kg_m3);
        seg_mass[i] = m;
        seg_com[i] = c;
    }

    // 2. Bottom-up subtree mass & center-of-mass aggregation.
    let mut sub_mass = vec![0.0f32; n];
    let mut sub_com = vec![Vec3::ZERO; n];
    for &u in topo.iter().rev() {
        let mut m = seg_mass[u];
        let mut mc = seg_com[u] * seg_mass[u];
        for &c in &children[u] {
            m += sub_mass[c];
            mc += sub_com[c] * sub_mass[c];
        }
        sub_mass[u] = m;
        sub_com[u] = if m > 1e-6 { mc / m } else { skeleton.segments[u].start };
    }

    // 3. Hsu (2022/2023) inverse-statics sag-free preload rotation per joint.
    let mut bones = Vec::with_capacity(n);
    let mut min_safety = f32::INFINITY;
    let mut max_preload_deg = 0.0f32;

    for (i, seg) in skeleton.segments.iter().enumerate() {
        let st = stiffnesses[i];
        min_safety = min_safety.min(st.buckling_safety);

        let axis = (seg.end - seg.start).normalize_or_zero();
        let lever = sub_com[i] - seg.start;
        let torque_g = lever.cross(GRAVITY * sub_mass[i]);

        // Decompose gravity torque into twist (along axis) and bending (perpendicular to axis)
        let torque_twist = axis * torque_g.dot(axis);
        let torque_bend = torque_g - torque_twist;

        let mut theta_sag =
            torque_bend / st.k_bend.max(1e-3) + torque_twist / st.k_twist.max(1e-3);
        // Clamp extreme rotational deflection to physical elastic limit (45 deg)
        let mag = theta_sag.length();
        if mag > 0.785 {
            theta_sag *= 0.785 / mag;
        }
        // Preload lifts opposite gravity sag: theta_preload = -theta_sag
        let preload_vec = -theta_sag;
        let preload_deg = preload_vec.length().to_degrees();
        max_preload_deg = max_preload_deg.max(preload_deg);

        let (c2, c4) = habel_deflection_coeffs(seg.taper_ratio());
        bones.push(BiomechBone {
            segment_id: seg.id,
            parent: seg.parent,
            order: seg.order,
            is_petiole: seg.is_petiole,
            stiffness: st,
            habel_c2: c2,
            habel_c4: c4,
            effective_reach_m: reaches[i],
            subtree_mass_kg: sub_mass[i],
            preload_rot_vec: preload_vec.to_array(),
            preload_angle_deg: preload_deg,
        });
    }

    let total_mass_kg: f32 = seg_mass.iter().sum();
    BiomechRig {
        species: skeleton.species,
        bones,
        total_mass_kg,
        min_buckling_safety: min_safety,
        max_preload_angle_deg: max_preload_deg,
    }
}

/// Verify Hsu sag-free preload by running forward static equilibrium relaxation under gravity
/// from (a) the preloaded zero-gravity rest pose and (b) the un-preloaded authored pose.
pub fn verify_static_equilibrium(
    rig: &BiomechRig,
    skeleton: &BotanicalSkeleton,
) -> EquilibriumReport {
    let n = skeleton.segments.len();
    if n == 0 || rig.bones.len() != n {
        return EquilibriumReport {
            settled_max_error_m: 0.0,
            unpreloaded_max_sag_m: 0.0,
            iterations: 0,
        };
    }

    let (children, topo) = topological_order(&skeleton.segments);
    let mut seg_mass = vec![0.0f32; n];
    let mut seg_com_frac = vec![0.5f32; n];
    let mut target_vec = vec![Vec3::ZERO; n];

    for (i, seg) in skeleton.segments.iter().enumerate() {
        let mat = material_for_species(skeleton.species, seg.is_petiole);
        let (m, com) = segment_mass_and_com(seg, mat.density_kg_m3);
        let len = seg.length().max(1e-4);
        seg_mass[i] = m;
        seg_com_frac[i] = ((com - seg.start).dot((seg.end - seg.start) / len) / len).clamp(0.0, 1.0);
        target_vec[i] = seg.end - seg.start;
    }

    let solve = |use_preload: bool| -> (f32, usize) {
        let mut local_rot_vec = vec![Vec3::ZERO; n];
        if use_preload {
            // Start at zero-gravity rest pose (preloaded upward)
            for i in 0..n {
                local_rot_vec[i] = Vec3::from_array(rig.bones[i].preload_rot_vec);
            }
        }

        let mut starts = vec![Vec3::ZERO; n];
        let mut ends = vec![Vec3::ZERO; n];
        let mut world_rot = vec![Quat::IDENTITY; n];
        let mut iters = 0usize;

        for iter in 0..48 {
            iters = iter + 1;
            // Forward kinematics from root -> tips
            for &u in &topo {
                let seg = &skeleton.segments[u];
                let (p_start, p_rot) = if let Some(pid) = seg.parent {
                    let pi = pid as usize;
                    // Maintain exact attachment offset relative to parent end (handles root buttresses attached along trunk)
                    let base_offset = seg.start - skeleton.segments[pi].end;
                    (ends[pi] + world_rot[pi] * base_offset, world_rot[pi])
                } else {
                    (seg.start, Quat::IDENTITY)
                };
                let q_local = rot_vec_to_quat(local_rot_vec[u]);
                let q_world = (p_rot * q_local).normalize();
                starts[u] = p_start;
                ends[u] = p_start + q_world * target_vec[u];
                world_rot[u] = q_world;
            }

            // Bottom-up gravity torque evaluation in current deformed pose
            let mut sub_m = vec![0.0f32; n];
            let mut sub_mc = vec![Vec3::ZERO; n];
            for &u in topo.iter().rev() {
                let com_u = starts[u].lerp(ends[u], seg_com_frac[u]);
                let mut m = seg_mass[u];
                let mut mc = com_u * seg_mass[u];
                for &c in &children[u] {
                    m += sub_m[c];
                    mc += sub_mc[c];
                }
                sub_m[u] = m;
                sub_mc[u] = mc;
            }

            let mut max_delta = 0.0f32;
            for &u in &topo {
                let com_sub = if sub_m[u] > 1e-6 {
                    sub_mc[u] / sub_m[u]
                } else {
                    starts[u]
                };
                let axis = (ends[u] - starts[u]).normalize_or_zero();
                let tau_g = (com_sub - starts[u]).cross(GRAVITY * sub_m[u]);
                let tau_twist = axis * tau_g.dot(axis);
                let tau_bend = tau_g - tau_twist;

                let st = rig.bones[u].stiffness;
                let mut theta_g =
                    tau_bend / st.k_bend.max(1e-3) + tau_twist / st.k_twist.max(1e-3);
                let mag = theta_g.length();
                if mag > 0.785 {
                    theta_g *= 0.785 / mag;
                }

                // Target equilibrium deflection = preload_rest + gravity_deflection
                let rest = if use_preload {
                    Vec3::from_array(rig.bones[u].preload_rot_vec)
                } else {
                    Vec3::ZERO
                };
                let next_rot = rest + theta_g;
                // Damped fixed-point update
                let blended = local_rot_vec[u].lerp(next_rot, 0.55);
                max_delta = max_delta.max(blended.distance(local_rot_vec[u]));
                local_rot_vec[u] = blended;
            }

            if max_delta < 1e-6 {
                break;
            }
        }

        let mut max_err = 0.0f32;
        for (i, seg) in skeleton.segments.iter().enumerate() {
            max_err = max_err.max(ends[i].distance(seg.end));
        }
        (max_err, iters)
    };

    let (settled_max_error_m, iterations) = solve(true);
    let (unpreloaded_max_sag_m, _) = solve(false);

    EquilibriumReport {
        settled_max_error_m,
        unpreloaded_max_sag_m,
        iterations,
    }
}

/// Build a glTF-compatible hierarchical `SkinRig` capped at `max_joints` (default `128`),
/// prioritizing root/trunk/primary/petiole bones and binding descendant twigs to their nearest rigged ancestor.
pub fn build_skin_rig(skeleton: &BotanicalSkeleton, max_joints: usize) -> SkinRig {
    let n = skeleton.segments.len();
    if n == 0 {
        return SkinRig {
            joints: Vec::new(),
            segment_to_joint: Vec::new(),
        };
    }

    let max_j = max_joints.clamp(1, 256);
    let (_, topo) = topological_order(&skeleton.segments);

    // Rank segments by structural importance (lowest order first, then largest r_base, then id).
    let mut ranked: Vec<usize> = (0..n).collect();
    ranked.sort_by(|&a, &b| {
        let sa = &skeleton.segments[a];
        let sb = &skeleton.segments[b];
        sa.order
            .cmp(&sb.order)
            .then_with(|| {
                sb.r_base
                    .partial_cmp(&sa.r_base)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| sa.id.cmp(&sb.id))
    });

    // Select top candidates and ensure ancestor closure so the selected set forms a connected hierarchy.
    let mut selected = vec![false; n];
    let mut count = 0usize;
    for &idx in &ranked {
        if count >= max_j {
            break;
        }
        // Collect missing ancestor chain for `idx`
        let mut chain = Vec::new();
        let mut cur = Some(idx);
        while let Some(c) = cur {
            if selected[c] {
                break;
            }
            chain.push(c);
            cur = skeleton.segments[c]
                .parent
                .map(|p| p as usize)
                .filter(|&p| p < n && p != c);
        }
        if count + chain.len() <= max_j {
            for c in chain {
                selected[c] = true;
                count += 1;
            }
        }
    }
    // Always guarantee root segment 0 is selected
    if !selected[topo[0]] {
        selected[topo[0]] = true;
    }

    // Emit joints strictly in topological parent-before-child order.
    let mut seg_to_joint_opt: Vec<Option<usize>> = vec![None; n];
    let mut joints: Vec<SkinJoint> = Vec::with_capacity(count);

    for &u in &topo {
        if !selected[u] {
            continue;
        }
        let seg = &skeleton.segments[u];
        let parent_joint = seg
            .parent
            .and_then(|p| seg_to_joint_opt.get(p as usize).copied().flatten());
        let world_pos = seg.start;
        let local_translation = if let Some(pj) = parent_joint {
            world_pos - joints[pj].world_pos
        } else {
            world_pos
        };
        let joint_idx = joints.len();
        seg_to_joint_opt[u] = Some(joint_idx);
        joints.push(SkinJoint {
            name: format!("bone_{:03}_ord{}", seg.id, seg.order),
            segment_id: seg.id,
            parent_joint,
            world_pos,
            local_translation,
            inverse_bind_matrix: Mat4::from_translation(-world_pos),
        });
    }

    // Map every segment (including unselected fine twigs) to its nearest selected ancestor joint.
    let mut segment_to_joint = vec![0u16; n];
    for i in 0..n {
        let mut cur = Some(i);
        let mut found = 0u16;
        let mut guard = 0usize;
        while let Some(c) = cur {
            if let Some(j) = seg_to_joint_opt[c] {
                found = j as u16;
                break;
            }
            cur = skeleton.segments[c]
                .parent
                .map(|p| p as usize)
                .filter(|&p| p < n && p != c);
            guard += 1;
            if guard > n {
                break;
            }
        }
        segment_to_joint[i] = found;
    }

    SkinRig {
        joints,
        segment_to_joint,
    }
}

pub(crate) fn topological_order(segments: &[BranchSegment]) -> (Vec<Vec<usize>>, Vec<usize>) {
    let n = segments.len();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, seg) in segments.iter().enumerate() {
        if let Some(p) = seg.parent {
            if (p as usize) < n && (p as usize) != i {
                children[p as usize].push(i);
            }
        }
    }

    let mut topo = Vec::with_capacity(n);
    let mut visited = vec![false; n];
    for root in 0..n {
        if segments[root].parent.is_some() || visited[root] {
            continue;
        }
        let mut stack = vec![root];
        while let Some(u) = stack.pop() {
            if visited[u] {
                continue;
            }
            visited[u] = true;
            topo.push(u);
            for &c in children[u].iter().rev() {
                stack.push(c);
            }
        }
    }
    for i in 0..n {
        if !visited[i] {
            topo.push(i);
        }
    }
    (children, topo)
}

#[inline]
fn rot_vec_to_quat(v: Vec3) -> Quat {
    let ang = v.length();
    if ang < 1e-6 {
        Quat::IDENTITY
    } else {
        Quat::from_axis_angle(v / ang, ang)
    }
}
