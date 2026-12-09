//! Terrain-anchored stratified cliff extraction (`Far Cry 5` + `loverocks` + `snow/geology.rs`).
//!
//! Scans a `HeightField` for steep scarps above `min_slope_deg`, selects well-spaced anchors,
//! snaps every cliff mass to the exact UE5 `unreal_triangles` terrain surface with controlled
//! `burial` depth (zero floating cliffs!), and fuses watertight stratified cliff blocks + moss.

use crate::fracture::JointNetwork;
use crate::moss::grow_volumetric_moss;
use crate::sdf_mesh::{extract_watertight_rock_mesh, RockField};
use crate::strata::{RockPreset, StrataConfig};
use glam::Vec3;
use rootcause_core::{audit_manifold, FloraMesh, ManifoldReport, MeshPrimitive};
use rootcause_terrain::HeightField;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliffExtractParams {
    pub lithology: RockPreset,
    /// Minimum terrain slope in degrees to place a cliff mass (default `36.0`).
    pub min_slope_deg: f32,
    /// Maximum number of anchored cliff blocks (default `5`).
    pub max_cliffs: usize,
    /// Characteristic cliff block diameter in meters (default `18.0`).
    pub cliff_size_m: f32,
    /// Number of joint families (`1..=3`).
    pub joint_families: usize,
    /// Fraction of cliff height buried into the terrain scarp (`0.14..0.69`, default `0.38`).
    pub burial: f32,
    /// Habitat moss amount (`0..1`).
    pub moss: f32,
    /// Marching Tetrahedra grid resolution per cliff block (default `24`).
    pub resolution: usize,
    pub seed: u64,
}

impl Default for CliffExtractParams {
    fn default() -> Self {
        Self {
            lithology: RockPreset::Limestone,
            min_slope_deg: 36.0,
            max_cliffs: 5,
            cliff_size_m: 18.0,
            joint_families: 3,
            burial: 0.38,
            moss: 0.35,
            resolution: 24,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliffAnchor {
    pub position_m: [f32; 3],
    pub terrain_z_m: f32,
    pub slope_deg: f32,
    pub burial_depth_m: f32,
    pub size_m: f32,
}

#[derive(Debug, Clone)]
pub struct GeneratedCliffs {
    pub mesh: FloraMesh,
    pub anchors: Vec<CliffAnchor>,
    pub rock_manifold: ManifoldReport,
    pub total_t_terminations: usize,
    pub total_moss_triangles: usize,
}

/// Extract watertight stratified cliff masses anchored to the steepest scarps of `hf`.
pub fn extract_terrain_cliffs(
    name: &str,
    hf: &HeightField,
    params: &CliffExtractParams,
) -> GeneratedCliffs {
    // 1. Gather candidate scarp cells above `min_slope_deg` sorted steepest-first
    let mut candidates: Vec<(f32, usize, usize)> = Vec::new();
    for y in 2..(hf.height.saturating_sub(2)) {
        for x in 2..(hf.width.saturating_sub(2)) {
            let s_deg = hf.slope_rad(x, y).to_degrees();
            if s_deg >= params.min_slope_deg {
                candidates.push((s_deg, x, y));
            }
        }
    }
    // Fallback to steepest cells on the terrain if gentle terrain had no cells above threshold
    if candidates.is_empty() {
        for y in 2..(hf.height.saturating_sub(2)) {
            for x in 2..(hf.width.saturating_sub(2)) {
                let s_deg = hf.slope_rad(x, y).to_degrees();
                candidates.push((s_deg, x, y));
            }
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

    // 2. Greedy Poisson-spaced anchor selection
    let min_sep = (params.cliff_size_m * 1.45).max(hf.cell_size_m * 2.0);
    let min_sep2 = min_sep * min_sep;
    let max_n = params.max_cliffs.clamp(1, 16);
    let mut chosen: Vec<(f32, f32, f32, usize, usize)> = Vec::new(); // (slope_deg, wx, wy, x, y)

    for (s_deg, x, y) in candidates {
        if chosen.len() >= max_n {
            break;
        }
        let [wx, wy] = hf.world_xy(x, y);
        let too_close = chosen
            .iter()
            .any(|&(_, ox, oy, _, _)| (wx - ox) * (wx - ox) + (wy - oy) * (wy - oy) < min_sep2);
        if !too_close {
            chosen.push((s_deg, wx, wy, x, y));
        }
    }

    // 3. Build each watertight stratified cliff mass seated onto exact `sample_unreal_triangles`
    let mut combined = FloraMesh::new();
    let mut rock_prim = MeshPrimitive::new(format!("{name}_rock"), 0, false);
    let mut moss_prim = MeshPrimitive::new(format!("{name}_moss"), 1, true);
    let mut anchors = Vec::new();
    let mut total_t_terms = 0usize;
    let mut total_moss_tris = 0usize;

    for (ci, &(slope_deg, wx, wy, gx, gy)) in chosen.iter().enumerate() {
        let terrain_z = hf.sample_unreal_triangles(wx as f64, wy as f64) as f32;
        let [dx, dy] = hf.gradient(gx, gy);
        // Align cliff strike roughly perpendicular to local downhill slope
        let slope_az = dy.atan2(dx).to_degrees();
        let mut strata = StrataConfig::for_preset(params.lithology);
        strata.strike_deg = (slope_az + 90.0).rem_euclid(360.0);

        let block_seed = params.seed.wrapping_add((ci as u64 + 1) * 0x9E37_79B9);
        let block_size = params.cliff_size_m * (0.85 + 0.30 * ((ci % 3) as f32 * 0.5));
        let joints = JointNetwork::generate(
            block_size * 0.5,
            params.joint_families,
            &strata,
            params.lithology,
            block_seed,
        );
        total_t_terms += joints.t_termination_count;

        let field = RockField::build(params.lithology, block_size, strata, joints, block_seed);
        let (mut block_mesh, crevices, burial_m) = extract_watertight_rock_mesh(
            &format!("{name}_{ci}"),
            &field,
            params.resolution,
            params.burial,
        );
        let mrep = grow_volumetric_moss(&mut block_mesh, &crevices, params.moss, block_size, block_seed);
        total_moss_tris += mrep.moss_triangles;

        // Translate block from local ground z = 0 to exact terrain surface (wx, wy, terrain_z)
        let offset = Vec3::new(wx, wy, terrain_z);
        if combined.materials.is_empty() {
            combined.materials.push(block_mesh.materials[0].clone());
        }
        if combined.materials.len() == 1 && block_mesh.materials.len() > 1 {
            combined.materials.push(block_mesh.materials[1].clone());
        }

        // Merge rock primitive (disjoint watertight closed shells -> combined remains NM=0, B=0!)
        let rock_base = rock_prim.vertices.len() as u32;
        for mut v in block_mesh.primitives[0].vertices.drain(..) {
            v.position[0] += offset.x;
            v.position[1] += offset.y;
            v.position[2] += offset.z;
            rock_prim.vertices.push(v);
        }
        for idx in &block_mesh.primitives[0].indices {
            rock_prim.indices.push(rock_base + *idx);
        }

        // Merge moss primitive if present
        if block_mesh.primitives.len() > 1 {
            let moss_base = moss_prim.vertices.len() as u32;
            for mut v in block_mesh.primitives[1].vertices.drain(..) {
                v.position[0] += offset.x;
                v.position[1] += offset.y;
                v.position[2] += offset.z;
                moss_prim.vertices.push(v);
            }
            for idx in &block_mesh.primitives[1].indices {
                moss_prim.indices.push(moss_base + *idx);
            }
        }

        anchors.push(CliffAnchor {
            position_m: offset.to_array(),
            terrain_z_m: terrain_z,
            slope_deg,
            burial_depth_m: burial_m,
            size_m: block_size,
        });
    }

    let rock_manifold = audit_manifold(&rock_prim.vertices, &rock_prim.indices);
    combined.primitives.push(rock_prim);
    if !moss_prim.indices.is_empty() && combined.materials.len() > 1 {
        combined.primitives.push(moss_prim);
    }

    GeneratedCliffs {
        mesh: combined,
        anchors,
        rock_manifold,
        total_t_terminations: total_t_terms,
        total_moss_triangles: total_moss_tris,
    }
}
