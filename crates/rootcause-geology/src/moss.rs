//! Habitat-driven volumetric 3D moss cushions (`loverocks/src/moss.js`).
//!
//! Colonizes water-catching upward ledges, damp basal skirts, shaded north-facing slopes,
//! and moisture-trapping crevices while leaving overhangs and fresh fractures strictly bare.
//! Emits real 3D pillowed cushion geometry stitched back to the host rock surface.

use glam::Vec3;
use rootcause_core::{fbm3, AlphaMode, FloraMesh, MaterialSpec, MeshPrimitive, Vertex};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MossReport {
    pub moss_amount: f32,
    pub coverage_pct: f32,
    pub moss_triangles: usize,
    pub mean_moss_normal_z: f32,
}

/// Colonize `rock_mesh` (primitive 0) with habitat-driven volumetric 3D moss cushions.
/// Appends a dedicated `moss_cushion` primitive + material when `moss_amount > 0.01`.
pub fn grow_volumetric_moss(
    rock_mesh: &mut FloraMesh,
    crevice_scores: &[f32],
    moss_amount: f32,
    size_m: f32,
    seed: u64,
) -> MossReport {
    let amount = moss_amount.clamp(0.0, 1.0);
    if amount <= 0.01 || rock_mesh.primitives.is_empty() {
        return MossReport {
            moss_amount: amount,
            coverage_pct: 0.0,
            moss_triangles: 0,
            mean_moss_normal_z: 0.0,
        };
    }

    let host = &rock_mesh.primitives[0];
    let vn = host.vertices.len();
    if vn == 0 || host.indices.is_empty() {
        return MossReport {
            moss_amount: amount,
            coverage_pct: 0.0,
            moss_triangles: 0,
            mean_moss_normal_z: 0.0,
        };
    }

    let bb = rock_mesh.aabb();
    let z_span = (bb.max.z - bb.min.z).max(0.2);

    // 1. Compute per-vertex bryophyte habitat score
    let mut score = vec![0.0f32; vn];
    let mut eligible = vec![false; vn];
    for i in 0..vn {
        let p = Vec3::from_array(host.vertices[i].position);
        let n = Vec3::from_array(host.vertices[i].normal).normalize_or_zero();
        let crev = crevice_scores.get(i).copied().unwrap_or(0.0);

        // Hard ecological exclusions: overhangs, buried underside, and fresh fracture faces stay bare!
        if n.z < 0.08 || p.z < -0.04 || crev < -0.25 {
            continue;
        }

        // Upward water-catching ledges (strongest factor)
        let upward = ((n.z - 0.18) / 0.82).clamp(0.0, 1.0).powf(0.85);
        // Damp basal moisture skirt near z = 0
        let rel_z = ((p.z - bb.min.z.max(0.0)) / z_span).clamp(0.0, 1.0);
        let basal = (1.0 - rel_z / 0.45).clamp(0.0, 1.0) * 0.35;
        // Shaded north-facing slope bonus (+Y is North)
        let shade = (n.y * 0.5 + 0.5) * 0.22;
        // Crevice & old-joint moisture trap
        let moisture = crev.max(0.0) * 0.40;
        // Organic spore colony patchiness
        let patch = fbm3(p * (2.6 / size_m.max(0.5)), 3, seed ^ 0x0055_C010);

        let raw = (upward * 0.68 + basal + shade + moisture) * (0.55 + 0.70 * patch);
        score[i] = raw.clamp(0.0, 1.5);
        eligible[i] = true;
    }

    // 2. Spore diffusion across rock mesh adjacency (creates contiguous organic moss cushions)
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); vn];
    for tri in host.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        adj[a].push(b);
        adj[a].push(c);
        adj[b].push(a);
        adj[b].push(c);
        adj[c].push(a);
        adj[c].push(b);
    }
    let mut next_score = score.clone();
    for _ in 0..3 {
        for i in 0..vn {
            if !eligible[i] || adj[i].is_empty() {
                next_score[i] = 0.0;
                continue;
            }
            let mut sum = score[i] * 2.0;
            let mut cnt = 2.0f32;
            for &nb in &adj[i] {
                sum += score[nb];
                cnt += 1.0;
            }
            next_score[i] = sum / cnt;
        }
        score.copy_from_slice(&next_score);
    }

    // Threshold scales smoothly with `moss_amount` (0.0 -> none, 0.5 -> ~28% upward ledges, 1.0 -> lush)
    let threshold = (0.76 - 0.52 * amount).clamp(0.18, 0.80);

    // 3. Collect colonized faces (all 3 vertices above overhang exclusion & face avg >= threshold)
    let mut active_tris: Vec<[usize; 3]> = Vec::new();
    let total_tris = host.indices.len() / 3;
    let mut nz_sum = 0.0f64;

    for tri in host.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if !(eligible[a] && eligible[b] && eligible[c]) {
            continue;
        }
        let face_score = (score[a] + score[b] + score[c]) / 3.0;
        if face_score >= threshold {
            let n_avg = (Vec3::from_array(host.vertices[a].normal)
                + Vec3::from_array(host.vertices[b].normal)
                + Vec3::from_array(host.vertices[c].normal))
            .normalize_or_zero();
            if n_avg.z >= 0.12 {
                active_tris.push([a, b, c]);
                nz_sum += n_avg.z as f64;
            }
        }
    }

    if active_tris.is_empty() {
        return MossReport {
            moss_amount: amount,
            coverage_pct: 0.0,
            moss_triangles: 0,
            mean_moss_normal_z: 0.0,
        };
    }

    // 4. Identify boundary edges of the moss patch so we stitch a closed pillowed cushion skirt!
    let mut edge_use: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for &[a, b, c] in &active_tris {
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_use.entry(key).or_insert(0) += 1;
        }
    }
    let mut is_boundary_vert = vec![false; vn];
    for (&(u, v), &cnt) in &edge_use {
        if cnt == 1 {
            is_boundary_vert[u] = true;
            is_boundary_vert[v] = true;
        }
    }

    // 5. Extrude pillowed 3D moss cushions (thick velvety center, tapered bevel at patch rims)
    let thickness_max = (size_m * 0.028 * (0.65 + 0.55 * amount)).clamp(0.015, 0.16);
    let mat_idx = rock_mesh.materials.len();
    rock_mesh.materials.push(MaterialSpec {
        name: "habitat_moss_mat".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.94,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });

    let mut moss_prim = MeshPrimitive::new("moss_cushions", mat_idx, true);
    let mut top_map: BTreeMap<usize, u32> = BTreeMap::new();
    let mut base_map: BTreeMap<usize, u32> = BTreeMap::new();

    let mut get_top_vert = |host_idx: usize, prim: &mut MeshPrimitive| -> u32 {
        if let Some(&v) = top_map.get(&host_idx) {
            return v;
        }
        let hv = &host.vertices[host_idx];
        let p = Vec3::from_array(hv.position);
        let n = Vec3::from_array(hv.normal).normalize_or_zero();
        let excess = ((score[host_idx] - threshold) / (1.0 - threshold).max(0.15)).clamp(0.0, 1.0);
        let puff = fbm3(p * (6.0 / size_m.max(0.5)), 2, seed ^ 0xB470);
        // Pillowed cushion height: plump in interior, smoothly tapered at patch edges
        let edge_taper = if is_boundary_vert[host_idx] { 0.25 } else { 1.0 };
        let h_out = thickness_max * (0.28 + 0.72 * excess) * (0.72 + 0.48 * puff) * edge_taper;
        let pos = p + n * h_out;

        // Lush bryophyte color gradient: deep emerald cushion base -> bright yellow-green sunlit tips
        let tip = (excess * 0.65 + puff * 0.35).clamp(0.0, 1.0);
        let rgb = [
            0.14 + 0.18 * tip,
            0.27 + 0.25 * tip,
            0.08 + 0.07 * tip,
        ];
        let idx = prim.vertices.len() as u32;
        prim.vertices.push(Vertex {
            position: pos.to_array(),
            normal: n.to_array(),
            uv: hv.uv,
            uv2: hv.uv2,
            color: [rgb[0], rgb[1], rgb[2], 1.0],
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
        top_map.insert(host_idx, idx);
        idx
    };

    let mut get_base_vert = |host_idx: usize, prim: &mut MeshPrimitive| -> u32 {
        if let Some(&v) = base_map.get(&host_idx) {
            return v;
        }
        let hv = &host.vertices[host_idx];
        let p = Vec3::from_array(hv.position);
        let n = Vec3::from_array(hv.normal).normalize_or_zero();
        // Slightly inset into rock surface so cushion rim seats seamlessly with zero gap
        let pos = p - n * (thickness_max * 0.08);
        let idx = prim.vertices.len() as u32;
        prim.vertices.push(Vertex {
            position: pos.to_array(),
            normal: n.to_array(),
            uv: hv.uv,
            uv2: hv.uv2,
            color: [0.09, 0.18, 0.05, 1.0],
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
        base_map.insert(host_idx, idx);
        idx
    };

    // Emit top cushion cap triangles + stitched boundary bevel skirt
    for &[a, b, c] in &active_tris {
        let ta = get_top_vert(a, &mut moss_prim);
        let tb = get_top_vert(b, &mut moss_prim);
        let tc = get_top_vert(c, &mut moss_prim);
        moss_prim.indices.extend_from_slice(&[ta, tb, tc]);

        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            if edge_use.get(&key).copied().unwrap_or(0) == 1 {
                let tu = get_top_vert(u, &mut moss_prim);
                let tv = get_top_vert(v, &mut moss_prim);
                let bu = get_base_vert(u, &mut moss_prim);
                let bv = get_base_vert(v, &mut moss_prim);
                // Outward-facing bevel wall closing cushion rim down onto rock
                moss_prim.indices.extend_from_slice(&[tu, bu, bv, tu, bv, tv]);
            }
        }
    }

    let moss_tris = moss_prim.triangle_count();
    let coverage_pct = (active_tris.len() as f32 / total_tris.max(1) as f32) * 100.0;
    let mean_nz = (nz_sum / active_tris.len() as f64) as f32;
    rock_mesh.primitives.push(moss_prim);

    MossReport {
        moss_amount: amount,
        coverage_pct,
        moss_triangles: moss_tris,
        mean_moss_normal_z: mean_nz,
    }
}
