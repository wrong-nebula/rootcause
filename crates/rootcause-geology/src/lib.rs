//! `rootcause-geology` — Pure-Rust 3D strike/dip structural geology, finite elliptical
//! joint-set fracture networks with chronological T-junction termination (`loverocks`),
//! watertight Freudenthal Marching Tetrahedra SDF extraction (`NM == 0, B == 0`),
//! terrain-anchored cliff masses (`snow/geology.rs`), and habitat-driven 3D volumetric moss.

pub mod cliffs;
pub mod fracture;
pub mod moss;
pub mod sdf_mesh;
pub mod strata;

pub use cliffs::{extract_terrain_cliffs, CliffAnchor, CliffExtractParams, GeneratedCliffs};
pub use fracture::{EllipticalJoint, FractureSample, JointKind, JointNetwork};
pub use moss::{grow_volumetric_moss, MossReport};
pub use sdf_mesh::{extract_watertight_rock_mesh, RockField, RockLobe};
pub use strata::{basalt_column_field, eval_strata, RockPreset, StrataConfig, StrataSample};

use rootcause_core::{audit_manifold, FloraMesh, LintIssue, LintSeverity, ManifoldReport};
use serde::{Deserialize, Serialize};

/// Complete generator parameters for a single procedural rock or boulder mass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RockParams {
    pub preset: RockPreset,
    /// Characteristic rock diameter in meters (default `4.0`).
    pub size_m: f32,
    /// Regional strike/dip structural geology parameters.
    pub strata: StrataConfig,
    /// Number of chronological elliptical joint families (`0..=3`, default `3`).
    pub joint_families: usize,
    /// Fraction of rock height buried below `z = 0` (`0.0..=0.69`, default `0.24`).
    pub burial: f32,
    /// Habitat-driven 3D moss amount (`0.0..=1.0`, default `0.45`).
    pub moss: f32,
    /// Freudenthal Marching Tetrahedra grid resolution (`16..=64`, default `32`).
    pub resolution: usize,
    pub seed: u64,
}

impl RockParams {
    pub fn preset(preset: RockPreset, seed: u64) -> Self {
        let moss = match preset {
            RockPreset::Sandstone => 0.12,
            RockPreset::Basalt => 0.25,
            RockPreset::FjordOverhang => 0.58,
            RockPreset::Granite => 0.48,
            RockPreset::Limestone => 0.35,
            RockPreset::Slate => 0.32,
        };
        Self {
            preset,
            size_m: 4.0,
            strata: StrataConfig::for_preset(preset),
            joint_families: 3,
            burial: 0.24,
            moss,
            resolution: 32,
            seed,
        }
    }
}

/// Output bundle of procedural rock generation.
#[derive(Debug, Clone)]
pub struct GeneratedRock {
    pub mesh: FloraMesh,
    pub strata: StrataConfig,
    pub joints: JointNetwork,
    pub moss: MossReport,
    pub rock_manifold: ManifoldReport,
    pub burial_depth_m: f32,
}

/// Generate a watertight, fracture-networked, moss-colonized rock/boulder mass.
pub fn generate_rock(name: &str, params: &RockParams) -> GeneratedRock {
    let joints = JointNetwork::generate(
        params.size_m * 0.5,
        params.joint_families,
        &params.strata,
        params.preset,
        params.seed,
    );
    let field = RockField::build(
        params.preset,
        params.size_m,
        params.strata.clone(),
        joints.clone(),
        params.seed,
    );
    let (mut mesh, crevices, burial_depth_m) =
        extract_watertight_rock_mesh(name, &field, params.resolution, params.burial);
    let rock_manifold = audit_manifold(&mesh.primitives[0].vertices, &mesh.primitives[0].indices);
    let moss = grow_volumetric_moss(&mut mesh, &crevices, params.moss, params.size_m, params.seed);

    GeneratedRock {
        mesh,
        strata: params.strata.clone(),
        joints,
        moss,
        rock_manifold,
        burial_depth_m,
    }
}

/// Deterministic geological topology & grounding lint (0 tokens when clean).
pub fn lint_geology(name: &str, rock_manifold: &ManifoldReport, mesh: &FloraMesh) -> Vec<LintIssue> {
    let mut issues = Vec::new();
    if !rock_manifold.is_watertight() {
        issues.push(LintIssue {
            code: "NON_WATERTIGHT_ROCK".to_string(),
            severity: LintSeverity::Error,
            asset: name.to_string(),
            message: format!(
                "rock `{name}` topology not watertight: NM={} B={} W={}",
                rock_manifold.non_manifold_edges,
                rock_manifold.boundary_edges,
                rock_manifold.winding_conflicts
            ),
        });
    }
    let aabb = mesh.aabb();
    if aabb.is_valid() && aabb.min.z > 0.02 {
        issues.push(LintIssue {
            code: "ROCK_HOVER".to_string(),
            severity: LintSeverity::Error,
            asset: name.to_string(),
            message: format!("rock `{name}` hovers {:.3}m above ground plane", aabb.min.z),
        });
    }
    issues
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use rootcause_terrain::{erode_analytical, generate_uplift_ridge, AnalyticalErosionParams, UpliftParams};

    #[test]
    fn all_six_rock_presets_are_watertight_nm0_b0_and_deterministic() {
        for preset in [
            RockPreset::Granite,
            RockPreset::Sandstone,
            RockPreset::Limestone,
            RockPreset::Basalt,
            RockPreset::Slate,
            RockPreset::FjordOverhang,
        ] {
            let mut p = RockParams::preset(preset, 42);
            p.resolution = 26;
            let a = generate_rock(preset.slug(), &p);
            let b = generate_rock(preset.slug(), &p);

            assert_eq!(
                a.mesh.geometry_hash(),
                b.mesh.geometry_hash(),
                "{preset:?}: non-deterministic hash"
            );
            assert!(
                a.rock_manifold.is_watertight(),
                "{preset:?}: rock not watertight: {:?}",
                a.rock_manifold
            );
            assert_eq!(a.rock_manifold.non_manifold_edges, 0);
            assert_eq!(a.rock_manifold.boundary_edges, 0);
            assert_eq!(a.rock_manifold.winding_conflicts, 0);

            let lint = lint_geology(preset.slug(), &a.rock_manifold, &a.mesh);
            assert!(lint.is_empty(), "{preset:?}: lint failed: {lint:?}");
            assert!(a.mesh.total_triangles() > 400, "{preset:?}: too few tris");
        }
    }

    #[test]
    fn chronological_fractures_enforce_t_junction_terminations() {
        let strata = StrataConfig::for_preset(RockPreset::Granite);
        let net = JointNetwork::generate(2.0, 3, &strata, RockPreset::Granite, 42);
        assert!(net.open_count >= 4);
        assert!(net.closed_vein_count >= 1);
        assert!(
            net.t_termination_count >= 1,
            "expected chronological T-terminations between joint families"
        );

        // Verify a younger clipped joint contributes zero carve across its older terminating plane
        let clipped = net
            .joints
            .iter()
            .find(|j| j.kind == JointKind::Open && !j.t_clip_planes.is_empty())
            .expect("clipped younger open joint");
        let (orig, inward) = clipped.t_clip_planes[0];
        let p_across = Vec3::from_array(orig) - Vec3::from_array(inward) * 0.25;
        let single_net = JointNetwork {
            joints: vec![clipped.clone()],
            family_count: 1,
            open_count: 1,
            closed_vein_count: 0,
            t_termination_count: 1,
        };
        assert_eq!(
            single_net.eval(p_across).carve_m,
            0.0,
            "younger fracture leaked across older terminating plane!"
        );
    }

    #[test]
    fn habitat_moss_colonizes_upward_ledges_and_avoids_overhangs() {
        let mut p = RockParams::preset(RockPreset::FjordOverhang, 42);
        p.moss = 0.70;
        p.resolution = 28;
        let rock = generate_rock("fjord", &p);
        assert!(
            rock.moss.moss_triangles > 40 && rock.moss.coverage_pct > 5.0,
            "expected lush habitat moss on fjord overhang: {:?}",
            rock.moss
        );
        assert!(
            rock.moss.mean_moss_normal_z > 0.35,
            "moss should favor upward ledges (mean_nz={:.2})",
            rock.moss.mean_moss_normal_z
        );
        // Verify zero moss vertices sit on steep downward overhangs (nz < 0.05)
        let moss_prim = &rock.mesh.primitives[1];
        for v in &moss_prim.vertices {
            assert!(
                v.normal[2] >= 0.05,
                "moss colonized an overhang (nz={:.3})",
                v.normal[2]
            );
        }
    }

    #[test]
    fn terrain_cliff_extraction_anchors_watertight_cliffs_with_zero_hover() {
        let (mut hf, uplift) = generate_uplift_ridge(&UpliftParams {
            width: 48,
            height: 48,
            cell_size_m: 8.0,
            peak_height_m: 260.0,
            ridge_azimuth_deg: 28.0,
            seed: 42,
        });
        erode_analytical(&mut hf, Some(&uplift), &AnalyticalErosionParams::default());

        let cliffs = extract_terrain_cliffs(
            "alpine_cliffs",
            &hf,
            &CliffExtractParams {
                lithology: RockPreset::Limestone,
                min_slope_deg: 35.0,
                max_cliffs: 4,
                cliff_size_m: 16.0,
                joint_families: 3,
                burial: 0.40,
                moss: 0.40,
                resolution: 22,
                seed: 42,
            },
        );
        assert!(!cliffs.anchors.is_empty());
        assert!(
            cliffs.rock_manifold.is_watertight(),
            "cliff blocks not watertight: {:?}",
            cliffs.rock_manifold
        );
        for a in &cliffs.anchors {
            assert!(a.burial_depth_m > 0.5, "cliff anchor not buried: {a:?}");
        }
    }
}
