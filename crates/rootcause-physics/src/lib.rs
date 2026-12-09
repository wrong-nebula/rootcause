//! Biomechanical auto-rigging & wind dynamics ("Breakdown Flora" stack):
//! - McMahon (1973) elastic similarity & subdivision-invariant Euler buckling safety lint
//! - Habel et al. (2009) linearly tapered Euler–Bernoulli beam stiffness (`I(x) ~ r^4`) & `(c2, c4)` fit
//! - Ennos et al. (2000) & Tadrist / Darbois Texier (2016) anisotropic petiole torsion
//! - Hsu et al. (2022/2023) inverse-statics sag-free gravity preload + static equilibrium verifier
//! - Hierarchical glTF 2.0 `SkinRig` builder (capped root-first bone hierarchy)

pub mod rig;
pub mod wind;

pub use rig::{
    build_biomech_rig, build_skin_rig, habel_deflection_coeffs, material_for_species,
    verify_static_equilibrium, BiomechBone, BiomechRig, EquilibriumReport, SkinJoint, SkinRig,
};
pub use wind::{
    deform_mesh_for_frame, generate_habel_wind_texture, sample_contact_sheet_indices,
    sample_wind_velocity, simulate_quigley_wind, WindFrame, WindParams, WindSimulation,
};

use glam::Vec3;
use rootcause_core::{LintIssue, LintSeverity};
use rootcause_flora::{BotanicalSkeleton, BranchSegment};
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

/// Physical wood/petiole material parameters for stiffness & buckling calculations.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BiomechMaterial {
    /// Young's modulus `E` in Pascals (green wood ~8–12 GPa; herbaceous petiole ~0.5–2 GPa).
    pub youngs_modulus_pa: f32,
    /// Fresh wood/tissue mass density `rho` in kg/m³ (typically 700–1000 kg/m³).
    pub density_kg_m3: f32,
    /// Torsional-to-bending compliance factor for U-shaped petioles (Ennos 2000: `<< 1.0`).
    pub petiole_torsion_ratio: f32,
}

impl Default for BiomechMaterial {
    fn default() -> Self {
        Self {
            youngs_modulus_pa: 9.0e9,
            density_kg_m3: 850.0,
            petiole_torsion_ratio: 0.18,
        }
    }
}

/// Per-bone biomechanical stiffness properties derived directly from geometry.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BoneStiffness {
    pub segment_id: u32,
    /// Rotational bending stiffness `k_bend` (N·m/rad) from tapered Euler–Bernoulli beam.
    pub k_bend: f32,
    /// Rotational torsional stiffness `k_twist` (N·m/rad).
    pub k_twist: f32,
    /// McMahon self-weight Euler buckling safety factor (`h_crit / length`).
    pub buckling_safety: f32,
}

/// Compute tapered-beam joint stiffness (Habel 2009) & McMahon (1973) buckling safety factor.
pub fn compute_segment_stiffness(seg: &BranchSegment, mat: BiomechMaterial) -> BoneStiffness {
    let l = seg.length().max(1e-4);
    let r1 = seg.r_base.max(1e-4);
    let alpha = seg.taper_ratio();

    // Circular area moment of inertia at root: I_0 = pi * r1^4 / 4
    let i0 = 0.25 * PI * r1.powi(4);
    // Taper correction factor approximating quartic stiffness drop along linearly tapered beam
    let taper_factor = 0.25 * (1.0 + alpha + alpha * alpha + alpha.powi(3));
    let k_bend = (3.0 * mat.youngs_modulus_pa * i0 * taper_factor) / l;

    let k_twist = if seg.is_petiole {
        k_bend * mat.petiole_torsion_ratio
    } else {
        k_bend * 0.65
    };

    // Greenhill / McMahon critical self-weight buckling height:
    // H_crit = (C * (E / (rho * g)) * d^2)^(1/3), with C ≈ 0.792 for uniform / ~1.0 tapered column
    let g = 9.81;
    let d = 2.0 * r1;
    let h_crit = (0.792 * (mat.youngs_modulus_pa / (mat.density_kg_m3 * g)) * d * d).cbrt();
    let buckling_safety = h_crit / l;

    BoneStiffness {
        segment_id: seg.id,
        k_bend,
        k_twist,
        buckling_safety,
    }
}

/// Deterministic biomechanical lint: checks subdivision-invariant McMahon buckling margin across the skeleton.
pub fn lint_buckling(
    asset_name: &str,
    skeleton: &BotanicalSkeleton,
    mat: BiomechMaterial,
    min_safety: f32,
) -> Vec<LintIssue> {
    let reaches = skeleton.effective_reaches();
    let mut issues = Vec::new();
    for (i, seg) in skeleton.segments.iter().enumerate() {
        let l_eff = reaches[i].max(seg.length()).max(1e-4);
        let d = 2.0 * seg.r_base.max(1e-4);
        let h_crit = (0.792 * (mat.youngs_modulus_pa / (mat.density_kg_m3 * 9.81)) * d * d).cbrt();
        let safety = h_crit / l_eff;
        if safety < min_safety {
            issues.push(LintIssue {
                code: "BUCKLING_MARGIN".to_string(),
                severity: LintSeverity::Warning,
                asset: asset_name.to_string(),
                message: format!(
                    "segment {} safety={:.2} < min {:.2} (r_base={:.3}m, reach={:.2}m)",
                    seg.id, safety, min_safety, seg.r_base, l_eff
                ),
            });
        }
    }
    issues
}

/// Full deterministic structural flora lint (0 tokens when clean):
/// - `BUCKLING_MARGIN` (McMahon self-weight elastic similarity using species material & subtree reach)
/// - `DISCONNECTED_SUBTREE` (missing/cyclic parent, disconnected root island, or floating branch gap)
/// - `ROOT_FLOAT` (trunk base floats above `z = 0.02 m` or skeleton is empty)
pub fn lint_skeleton(
    asset_name: &str,
    skeleton: &BotanicalSkeleton,
    min_safety: f32,
) -> Vec<LintIssue> {
    let mut issues = Vec::new();
    let n = skeleton.segments.len();
    if n == 0 {
        issues.push(LintIssue {
            code: "ROOT_FLOAT".to_string(),
            severity: LintSeverity::Error,
            asset: asset_name.to_string(),
            message: "empty skeleton has no grounded trunk".to_string(),
        });
        return issues;
    }

    // 1. Check root grounding (ROOT_FLOAT)
    let mut roots = Vec::new();
    let mut min_root_z = f32::INFINITY;
    for (i, seg) in skeleton.segments.iter().enumerate() {
        if seg.parent.is_none() {
            roots.push(i);
            min_root_z = min_root_z.min(seg.start.z);
        }
    }
    if roots.is_empty() {
        issues.push(LintIssue {
            code: "DISCONNECTED_SUBTREE".to_string(),
            severity: LintSeverity::Error,
            asset: asset_name.to_string(),
            message: "skeleton has no root segment (cycle detected)".to_string(),
        });
    } else if min_root_z > 0.02 {
        issues.push(LintIssue {
            code: "ROOT_FLOAT".to_string(),
            severity: LintSeverity::Error,
            asset: asset_name.to_string(),
            message: format!("trunk root floats at z={min_root_z:.3}m > 0.02m"),
        });
    }

    // 2. Check graph connectivity & geometric parent attachment (DISCONNECTED_SUBTREE)
    if roots.len() > 1 {
        issues.push(LintIssue {
            code: "DISCONNECTED_SUBTREE".to_string(),
            severity: LintSeverity::Error,
            asset: asset_name.to_string(),
            message: format!("found {} separate root subtrees (expected 1)", roots.len()),
        });
    }

    let mut reachable = vec![false; n];
    if let Some(&root_idx) = roots.first() {
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, seg) in skeleton.segments.iter().enumerate() {
            if let Some(p) = seg.parent {
                if (p as usize) < n && (p as usize) != i {
                    children[p as usize].push(i);
                }
            }
        }
        let mut stack = vec![root_idx];
        while let Some(u) = stack.pop() {
            if reachable[u] {
                continue;
            }
            reachable[u] = true;
            for &c in &children[u] {
                stack.push(c);
            }
        }
    }

    for (i, seg) in skeleton.segments.iter().enumerate() {
        if !reachable[i] {
            issues.push(LintIssue {
                code: "DISCONNECTED_SUBTREE".to_string(),
                severity: LintSeverity::Error,
                asset: asset_name.to_string(),
                message: format!("segment {} is unreachable from trunk root", seg.id),
            });
            continue;
        }
        if let Some(pid) = seg.parent {
            let pseg = &skeleton.segments[pid as usize];
            let dist = point_to_segment_distance(seg.start, pseg.start, pseg.end);
            let max_gap = (pseg.r_base * 1.5).max(0.05);
            if dist > max_gap {
                issues.push(LintIssue {
                    code: "DISCONNECTED_SUBTREE".to_string(),
                    severity: LintSeverity::Error,
                    asset: asset_name.to_string(),
                    message: format!(
                        "segment {} detached by {:.3}m from parent {} (limit {:.3}m)",
                        seg.id, dist, pid, max_gap
                    ),
                });
            }
        }
    }

    // 3. McMahon buckling margin using per-species wood / petiole material & subtree reach
    let reaches = skeleton.effective_reaches();
    for (i, seg) in skeleton.segments.iter().enumerate() {
        let mat = material_for_species(skeleton.species, seg.is_petiole);
        let l_eff = reaches[i].max(seg.length()).max(1e-4);
        let d = 2.0 * seg.r_base.max(1e-4);
        let h_crit = (0.792 * (mat.youngs_modulus_pa / (mat.density_kg_m3 * 9.81)) * d * d).cbrt();
        let safety = h_crit / l_eff;
        if safety < min_safety {
            issues.push(LintIssue {
                code: "BUCKLING_MARGIN".to_string(),
                severity: LintSeverity::Warning,
                asset: asset_name.to_string(),
                message: format!(
                    "segment {} safety={:.2} < min {:.2} (r_base={:.3}m, reach={:.2}m)",
                    seg.id, safety, min_safety, seg.r_base, l_eff
                ),
            });
        }
    }

    issues
}

#[inline]
fn point_to_segment_distance(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let denom = ab.length_squared();
    if denom < 1e-8 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / denom).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rootcause_flora::{generate_flora, ForestStratum, SpeciesPreset, TreeParams};

    #[test]
    fn petiole_is_more_compliant_in_torsion_than_bending() {
        let seg = BranchSegment {
            id: 0,
            parent: None,
            order: 2,
            start: Vec3::ZERO,
            end: Vec3::new(0.8, 0.0, 0.2),
            r_base: 0.025,
            r_tip: 0.012,
            is_petiole: true,
            foliage_mass_kg: 0.2,
        };
        let st = compute_segment_stiffness(&seg, BiomechMaterial::default());
        assert!(st.k_twist < st.k_bend * 0.25);
        assert!(st.buckling_safety > 4.0);
    }

    #[test]
    fn all_default_hero_presets_pass_mcmahon_and_connectivity_lint() {
        let cases = [
            TreeParams::preset(SpeciesPreset::ScotsPine, 42),
            TreeParams {
                stratum: ForestStratum::Tall,
                ..TreeParams::preset(SpeciesPreset::EuropeanBeech, 42)
            },
            TreeParams {
                stratum: ForestStratum::Mid,
                ..TreeParams::preset(SpeciesPreset::EuropeanBeech, 42)
            },
            TreeParams {
                stratum: ForestStratum::Low,
                ..TreeParams::preset(SpeciesPreset::EuropeanBeech, 42)
            },
            TreeParams {
                age: 0.15,
                ..TreeParams::preset(SpeciesPreset::Banana, 42)
            },
            TreeParams {
                age: 0.50,
                ..TreeParams::preset(SpeciesPreset::Banana, 42)
            },
            TreeParams {
                age: 1.00,
                ..TreeParams::preset(SpeciesPreset::Banana, 42)
            },
        ];

        for params in &cases {
            let flora = generate_flora(params);
            let issues = lint_skeleton(params.species.slug(), &flora.skeleton, 4.0);
            assert!(
                issues.is_empty(),
                "expected 0 lint issues for {:?} (age={}, stratum={:?}), got: {:?}",
                params.species,
                params.age,
                params.stratum,
                issues
            );
        }
    }

    #[test]
    fn hsu_sag_free_preload_settles_to_authored_silhouette() {
        for species in [
            SpeciesPreset::ScotsPine,
            SpeciesPreset::EuropeanBeech,
            SpeciesPreset::Banana,
        ] {
            let flora = generate_flora(&TreeParams::preset(species, 42));
            let rig = build_biomech_rig(&flora.skeleton);
            let eq = verify_static_equilibrium(&rig, &flora.skeleton);
            assert!(
                eq.settled_max_error_m < 1e-3,
                "{species:?} settled error {:.6}m >= 1e-3m (unpreloaded sag={:.4}m)",
                eq.settled_max_error_m,
                eq.unpreloaded_max_sag_m
            );
            assert!(rig.total_mass_kg > 1.0);
        }
    }

    #[test]
    fn banana_petioles_exhibit_anisotropic_ennos_torsion() {
        let flora = generate_flora(&TreeParams::preset(SpeciesPreset::Banana, 42));
        let rig = build_biomech_rig(&flora.skeleton);
        let petioles: Vec<_> = rig.bones.iter().filter(|b| b.is_petiole).collect();
        assert!(!petioles.is_empty(), "banana must have petiole segments");
        for p in petioles {
            assert!(
                p.stiffness.k_twist < p.stiffness.k_bend * 0.20,
                "banana petiole {} must satisfy k_twist << k_bend",
                p.segment_id
            );
        }
    }

    #[test]
    fn skin_rig_respects_joint_cap_and_topological_order() {
        let flora = generate_flora(&TreeParams::preset(SpeciesPreset::EuropeanBeech, 42));
        let skin = build_skin_rig(&flora.skeleton, 128);
        assert!(skin.joints.len() <= 128 && !skin.joints.is_empty());
        for (idx, j) in skin.joints.iter().enumerate() {
            if let Some(p) = j.parent_joint {
                assert!(p < idx, "parent joint must precede child joint in glTF order");
            }
        }
        assert_eq!(skin.segment_to_joint.len(), flora.skeleton.segments.len());
    }
}
