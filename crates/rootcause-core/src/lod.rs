//! Pure-Rust deterministic Multi-LOD mesh decimation:
//! - Solid geometry (wood, bark, rocks, terrain): Garland–Heckbert (1997) Quadric Error Metric
//!   (QEM) edge-collapse decimation with boundary preservation & normal-flip rejection.
//! - Foliage cards & 3D leaves (`is_foliage == true`): connected-component leaf thinning with
//!   coverage-preserving centroid inflation (`<= 1.38x`) so crown silhouette density holds across LODs.

use crate::mesh::{FloraMesh, MeshPrimitive, Vertex};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

/// Screen-size transition entry for one LOD level in a unified engine chain.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LodEntryMetadata {
    pub level: usize,
    pub target_ratio: f32,
    pub actual_ratio: f32,
    pub vertices: usize,
    pub triangles: usize,
    /// Minimum screen-height fraction (`0..1`) where this LOD remains active (Unity LODGroup / UE5 ScreenSize).
    pub min_screen_height: f32,
    pub filename: String,
}

/// Complete LOD chain manifest (`LOD0 -> LOD1 -> LOD2 -> Tangram 6+1 -> Far1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LodChainMetadata {
    pub asset: String,
    pub levels: Vec<LodEntryMetadata>,
    pub impostor_screen_height: f32,
    pub far1_screen_px: f32,
}

/// Decimated LOD mesh level paired with its target ratio.
#[derive(Debug, Clone)]
pub struct DecimatedLod {
    pub level: usize,
    pub target_ratio: f32,
    pub mesh: FloraMesh,
}

/// Symmetric 4x4 Garland–Heckbert quadric stored in 10 unique upper-triangular entries (`f64`).
#[derive(Debug, Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    /// Plane quadric for `ax + by + cz + d = 0` weighted by `w`.
    #[inline]
    fn from_plane(a: f64, b: f64, c: f64, d: f64, w: f64) -> Self {
        Self([
            a * a * w,
            a * b * w,
            a * c * w,
            a * d * w,
            b * b * w,
            b * c * w,
            b * d * w,
            c * c * w,
            c * d * w,
            d * d * w,
        ])
    }

    #[inline]
    fn add_assign(&mut self, rhs: &Self) {
        for i in 0..10 {
            self.0[i] += rhs.0[i];
        }
    }

    #[inline]
    fn add(&self, rhs: &Self) -> Self {
        let mut out = *self;
        out.add_assign(rhs);
        out
    }

    /// Evaluate `v^T Q v` for homogeneous point `[x, y, z, 1]`.
    #[inline]
    fn eval(&self, p: Vec3) -> f64 {
        let x = p.x as f64;
        let y = p.y as f64;
        let z = p.z as f64;
        let q = &self.0;
        (q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9])
            .max(0.0)
    }

    /// Try solving the 3x3 linear system for the optimal contraction point; returns `None` if singular.
    fn solve_optimal(&self) -> Option<Vec3> {
        let q = &self.0;
        let a00 = q[0];
        let a01 = q[1];
        let a02 = q[2];
        let a11 = q[4];
        let a12 = q[5];
        let a22 = q[7];
        let det = a00 * (a11 * a22 - a12 * a12)
            - a01 * (a01 * a22 - a12 * a02)
            + a02 * (a01 * a12 - a11 * a02);
        if det.abs() < 1e-10 {
            return None;
        }
        let inv = 1.0 / det;
        let b0 = -q[3];
        let b1 = -q[6];
        let b2 = -q[8];

        let x = (b0 * (a11 * a22 - a12 * a12)
            - a01 * (b1 * a22 - a12 * b2)
            + a02 * (b1 * a12 - a11 * b2))
            * inv;
        let y = (a00 * (b1 * a22 - a12 * b2)
            - b0 * (a01 * a22 - a12 * a02)
            + a02 * (a01 * b2 - b1 * a02))
            * inv;
        let z = (a00 * (a11 * b2 - b1 * a12)
            - a01 * (a01 * b2 - b1 * a02)
            + b0 * (a01 * a12 - a11 * a02))
            * inv;
        if x.is_finite() && y.is_finite() && z.is_finite() {
            Some(Vec3::new(x as f32, y as f32, z as f32))
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CollapseCandidate {
    /// Quantized cost (ascending min-heap via reversed `Ord`).
    cost_key: u64,
    u: u32,
    v: u32,
    ver_u: u32,
    ver_v: u32,
}

impl Ord for CollapseCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost_key
            .cmp(&self.cost_key)
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
    }
}

impl PartialOrd for CollapseCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Decimate a `FloraMesh` to approximately `ratio` (`0.05..=1.0`) of its LOD0 triangle count.
pub fn decimate_flora_mesh(mesh: &FloraMesh, ratio: f32) -> FloraMesh {
    let ratio = ratio.clamp(0.05, 1.0);
    if ratio >= 0.995 {
        return mesh.clone();
    }
    let mut out = FloraMesh {
        primitives: Vec::with_capacity(mesh.primitives.len()),
        materials: mesh.materials.clone(),
        textures: mesh.textures.clone(),
    };
    for prim in &mesh.primitives {
        let dec = if prim.is_foliage {
            decimate_foliage_primitive(prim, ratio)
        } else {
            decimate_solid_qem(prim, ratio)
        };
        out.primitives.push(dec);
    }
    out
}

/// Build all requested LOD levels (`ratios` e.g. `[1.0, 0.4, 0.15]`, skipping LOD0 in output vec
/// since LOD0 is the base mesh) plus engine-ready `LodChainMetadata`.
pub fn build_lod_chain(asset_name: &str, base: &FloraMesh, ratios: &[f32]) -> (Vec<DecimatedLod>, LodChainMetadata) {
    let base_tris = base.total_triangles().max(1);
    let mut levels_meta = vec![LodEntryMetadata {
        level: 0,
        target_ratio: 1.0,
        actual_ratio: 1.0,
        vertices: base.total_vertices(),
        triangles: base.total_triangles(),
        min_screen_height: 0.35,
        filename: format!("{asset_name}.glb"),
    }];
    let mut decimated = Vec::new();

    let mut clean_ratios: Vec<f32> = ratios
        .iter()
        .copied()
        .filter(|&r| r > 0.04 && r < 0.99)
        .collect();
    clean_ratios.sort_by(|a, b| b.partial_cmp(a).unwrap_or(Ordering::Equal));
    clean_ratios.dedup_by(|a, b| (*a - *b).abs() < 0.02);

    for (idx, &ratio) in clean_ratios.iter().enumerate() {
        let level = idx + 1;
        let mesh = decimate_flora_mesh(base, ratio);
        let tris = mesh.total_triangles();
        let min_sh = match level {
            1 => 0.16,
            2 => 0.07,
            _ => (0.07 / level as f32).max(0.03),
        };
        levels_meta.push(LodEntryMetadata {
            level,
            target_ratio: ratio,
            actual_ratio: tris as f32 / base_tris as f32,
            vertices: mesh.total_vertices(),
            triangles: tris,
            min_screen_height: min_sh,
            filename: format!("{asset_name}_lod{level}.glb"),
        });
        decimated.push(DecimatedLod {
            level,
            target_ratio: ratio,
            mesh,
        });
    }

    let meta = LodChainMetadata {
        asset: asset_name.to_string(),
        levels: levels_meta,
        impostor_screen_height: 0.07,
        far1_screen_px: 18.0,
    };
    (decimated, meta)
}

/// Deterministic connected-component foliage card / leaf-blade thinner with coverage-preserving
/// centroid expansion so crown volume remains consistent across LOD transitions.
fn decimate_foliage_primitive(prim: &MeshPrimitive, ratio: f32) -> MeshPrimitive {
    let vcount = prim.vertices.len();
    let tcount = prim.indices.len() / 3;
    if vcount == 0 || tcount <= 4 {
        return prim.clone();
    }

    // Union-Find to group vertices into individual leaf cards / 3D leaf components
    let mut parent: Vec<usize> = (0..vcount).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    fn unite(p: &mut [usize], a: usize, b: usize) {
        let ra = find(p, a);
        let rb = find(p, b);
        if ra != rb {
            if ra < rb {
                p[rb] = ra;
            } else {
                p[ra] = rb;
            }
        }
    }
    for tri in prim.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        unite(&mut parent, a, b);
        unite(&mut parent, b, c);
    }

    let mut comp_tris: BTreeMap<usize, Vec<[u32; 3]>> = BTreeMap::new();
    for tri in prim.indices.chunks_exact(3) {
        let root = find(&mut parent, tri[0] as usize);
        comp_tris.entry(root).or_default().push([tri[0], tri[1], tri[2]]);
    }

    let total_comps = comp_tris.len();
    if total_comps <= 2 {
        return prim.clone();
    }

    // Deterministic stratified thinning across components (preserves even canopy coverage)
    let target_keep = ((total_comps as f32 * ratio).round() as usize).clamp(1, total_comps);
    let actual_keep_ratio = target_keep as f32 / total_comps as f32;
    let expand = (1.0 / actual_keep_ratio.sqrt()).clamp(1.0, 1.38);

    let mut out = MeshPrimitive::new(prim.name.clone(), prim.material_index, true);
    let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
    let mut accum = 0.0f32;
    let step = target_keep as f32 / total_comps as f32;

    for (_root, tris) in comp_tris {
        let prev_i = accum.floor() as usize;
        accum += step;
        let next_i = accum.floor() as usize;
        if next_i <= prev_i {
            continue;
        }
        // Compute component centroid to apply coverage-preserving expansion
        let mut csum = Vec3::ZERO;
        let mut cverts: Vec<u32> = Vec::new();
        for t in &tris {
            for &vi in t {
                if !cverts.contains(&vi) {
                    cverts.push(vi);
                    csum += Vec3::from_array(prim.vertices[vi as usize].position);
                }
            }
        }
        let centroid = csum / cverts.len().max(1) as f32;

        for &vi in &cverts {
            let mut v = prim.vertices[vi as usize];
            let p = Vec3::from_array(v.position);
            let p_scaled = centroid + (p - centroid) * expand;
            v.position = p_scaled.to_array();
            let ni = out.vertices.len() as u32;
            out.vertices.push(v);
            remap.insert(vi, ni);
        }
        for t in &tris {
            out.indices.push(remap[&t[0]]);
            out.indices.push(remap[&t[1]]);
            out.indices.push(remap[&t[2]]);
        }
        remap.clear();
    }

    if out.indices.is_empty() {
        prim.clone()
    } else {
        out
    }
}

/// Garland–Heckbert QEM edge-collapse decimator for solid wood/rock/terrain primitives.
fn decimate_solid_qem(prim: &MeshPrimitive, ratio: f32) -> MeshPrimitive {
    let vcount = prim.vertices.len();
    let tcount = prim.indices.len() / 3;
    let target_tris = ((tcount as f32 * ratio).round() as usize).max(12);
    if vcount < 8 || tcount <= target_tris {
        return prim.clone();
    }

    let mut verts = prim.vertices.clone();
    let mut tris: Vec<[u32; 3]> = prim
        .indices
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]])
        .collect();
    let mut tri_alive = vec![true; tcount];
    let mut vert_alive = vec![true; vcount];
    let mut vert_ver = vec![0u32; vcount];
    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); vcount];
    let mut quadrics = vec![Quadric::default(); vcount];

    // Identify open boundary edges (e.g., terrain borders) and protect them with boundary wall planes
    let mut edge_counts: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for v in &verts {
        min_z = min_z.min(v.position[2]);
        max_z = max_z.max(v.position[2]);
    }
    let root_z_thresh = min_z + (max_z - min_z) * 0.015;

    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        vert_tris[a as usize].push(ti);
        vert_tris[b as usize].push(ti);
        vert_tris[c as usize].push(ti);

        let pa = Vec3::from_array(verts[a as usize].position);
        let pb = Vec3::from_array(verts[b as usize].position);
        let pc = Vec3::from_array(verts[c as usize].position);
        let cross = (pb - pa).cross(pc - pa);
        let area2 = cross.length();
        if area2 > 1e-10 {
            let n = cross / area2;
            let d = -(n.dot(pa)) as f64;
            let q = Quadric::from_plane(n.x as f64, n.y as f64, n.z as f64, d, (area2 as f64).max(1e-4));
            quadrics[a as usize].add_assign(&q);
            quadrics[b as usize].add_assign(&q);
            quadrics[c as usize].add_assign(&q);
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }

    let mut is_boundary = vec![false; vcount];
    for (&(u, v), &cnt) in &edge_counts {
        if cnt == 1 {
            is_boundary[u as usize] = true;
            is_boundary[v as usize] = true;
        }
    }
    // Pin base root ring slightly with heavy quadric penalty so trunks stay planted at ground
    for (vi, v) in verts.iter().enumerate() {
        if v.position[2] <= root_z_thresh || is_boundary[vi] {
            let p = Vec3::from_array(v.position);
            let w = 25.0;
            quadrics[vi].add_assign(&Quadric::from_plane(1.0, 0.0, 0.0, -(p.x as f64), w));
            quadrics[vi].add_assign(&Quadric::from_plane(0.0, 1.0, 0.0, -(p.y as f64), w));
            quadrics[vi].add_assign(&Quadric::from_plane(0.0, 0.0, 1.0, -(p.z as f64), w));
        }
    }

    let eval_edge = |u: u32, v: u32, verts: &[Vertex], quadrics: &[Quadric]| -> (f64, Vec3, f32) {
        let pu = Vec3::from_array(verts[u as usize].position);
        let pv = Vec3::from_array(verts[v as usize].position);
        let mid = (pu + pv) * 0.5;
        let q = quadrics[u as usize].add(&quadrics[v as usize]);
        let mut best_p = mid;
        let mut best_t = 0.5f32;
        let mut best_c = q.eval(mid);

        let cu = q.eval(pu);
        if cu < best_c {
            best_c = cu;
            best_p = pu;
            best_t = 0.0;
        }
        let cv = q.eval(pv);
        if cv < best_c {
            best_c = cv;
            best_p = pv;
            best_t = 1.0;
        }
        if let Some(opt) = q.solve_optimal() {
            let edge_len = (pv - pu).length().max(1e-4);
            if (opt - mid).length() <= edge_len * 0.85 {
                let co = q.eval(opt);
                if co < best_c {
                    best_c = co;
                    best_p = opt;
                    best_t = ((opt - pu).dot(pv - pu) / (edge_len * edge_len)).clamp(0.0, 1.0);
                }
            }
        }
        // Slight edge-length tie-breaker keeps triangles well-shaped
        let len_bias = (pv - pu).length_squared() as f64 * 1e-6;
        (best_c + len_bias, best_p, best_t)
    };

    let mut heap: BinaryHeap<CollapseCandidate> = BinaryHeap::with_capacity(edge_counts.len());
    for &(u, v) in edge_counts.keys() {
        let (cost, _, _) = eval_edge(u, v, &verts, &quadrics);
        heap.push(CollapseCandidate {
            cost_key: (cost.clamp(0.0, 1e12) * 1e6) as u64,
            u,
            v,
            ver_u: 0,
            ver_v: 0,
        });
    }

    let mut live_tris = tcount;
    let mut seen_nbrs: Vec<u32> = Vec::with_capacity(32);

    while live_tris > target_tris {
        let Some(cand) = heap.pop() else {
            break;
        };
        let (u, v) = (cand.u, cand.v);
        if !vert_alive[u as usize]
            || !vert_alive[v as usize]
            || vert_ver[u as usize] != cand.ver_u
            || vert_ver[v as usize] != cand.ver_v
        {
            continue;
        }
        if is_boundary[u as usize] && is_boundary[v as usize] {
            // Avoid collapsing corners where two boundary loops meet destructively
            let pu = Vec3::from_array(verts[u as usize].position);
            let pv = Vec3::from_array(verts[v as usize].position);
            if (pv - pu).length() > 15.0 {
                continue;
            }
        }

        let (_cost, new_pos, t_blend) = eval_edge(u, v, &verts, &quadrics);

        // Reject collapses that flip surviving triangle normals
        let mut flips = false;
        for &ti in vert_tris[u as usize].iter().chain(vert_tris[v as usize].iter()) {
            if !tri_alive[ti] {
                continue;
            }
            let tri = tris[ti];
            let has_u = tri[0] == u || tri[1] == u || tri[2] == u;
            let has_v = tri[0] == v || tri[1] == v || tri[2] == v;
            if has_u && has_v {
                continue; // triangle will be removed
            }
            let p0 = Vec3::from_array(verts[tri[0] as usize].position);
            let p1 = Vec3::from_array(verts[tri[1] as usize].position);
            let p2 = Vec3::from_array(verts[tri[2] as usize].position);
            let old_n = (p1 - p0).cross(p2 - p0);
            if old_n.length_squared() < 1e-14 {
                continue;
            }
            let np0 = if tri[0] == u || tri[0] == v { new_pos } else { p0 };
            let np1 = if tri[1] == u || tri[1] == v { new_pos } else { p1 };
            let np2 = if tri[2] == u || tri[2] == v { new_pos } else { p2 };
            let new_n = (np1 - np0).cross(np2 - np0);
            if old_n.dot(new_n) <= 0.0 {
                flips = true;
                break;
            }
        }
        if flips {
            continue;
        }

        // Apply collapse: merge v -> u
        let vu = verts[u as usize];
        let vv = verts[v as usize];
        let mut blended = if t_blend > 0.5 { vv } else { vu };
        blended.position = new_pos.to_array();
        let n_mix = (Vec3::from_array(vu.normal) * (1.0 - t_blend) + Vec3::from_array(vv.normal) * t_blend)
            .normalize_or_zero();
        if n_mix.length_squared() > 0.5 {
            blended.normal = n_mix.to_array();
        }
        blended.uv = [
            vu.uv[0] * (1.0 - t_blend) + vv.uv[0] * t_blend,
            vu.uv[1] * (1.0 - t_blend) + vv.uv[1] * t_blend,
        ];
        blended.uv2 = [
            vu.uv2[0] * (1.0 - t_blend) + vv.uv2[0] * t_blend,
            vu.uv2[1] * (1.0 - t_blend) + vv.uv2[1] * t_blend,
        ];
        for c in 0..4 {
            blended.color[c] = vu.color[c] * (1.0 - t_blend) + vv.color[c] * t_blend;
        }
        verts[u as usize] = blended;
        let q_merged = quadrics[u as usize].add(&quadrics[v as usize]);
        quadrics[u as usize] = q_merged;
        is_boundary[u as usize] = is_boundary[u as usize] || is_boundary[v as usize];
        vert_alive[v as usize] = false;
        vert_ver[u as usize] = vert_ver[u as usize].wrapping_add(1);

        // Rewrite incident triangles of v to reference u, removing collapsed triangles
        let v_inc = std::mem::take(&mut vert_tris[v as usize]);
        for ti in v_inc {
            if !tri_alive[ti] {
                continue;
            }
            let tri = &mut tris[ti];
            for slot in tri.iter_mut() {
                if *slot == v {
                    *slot = u;
                }
            }
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
                tri_alive[ti] = false;
                live_tris = live_tris.saturating_sub(1);
            } else {
                vert_tris[u as usize].push(ti);
            }
        }
        vert_tris[u as usize].retain(|&ti| tri_alive[ti]);

        // Re-enqueue updated incident edges around u
        seen_nbrs.clear();
        for &ti in &vert_tris[u as usize] {
            for &vi in &tris[ti] {
                if vi != u && vert_alive[vi as usize] && !seen_nbrs.contains(&vi) {
                    seen_nbrs.push(vi);
                }
            }
        }
        for &nb in &seen_nbrs {
            let (eu, ev) = if u < nb { (u, nb) } else { (nb, u) };
            let (cost, _, _) = eval_edge(eu, ev, &verts, &quadrics);
            heap.push(CollapseCandidate {
                cost_key: (cost.clamp(0.0, 1e12) * 1e6) as u64,
                u: eu,
                v: ev,
                ver_u: vert_ver[eu as usize],
                ver_v: vert_ver[ev as usize],
            });
        }
    }

    // Compact surviving vertices & non-degenerate triangles
    let mut out = MeshPrimitive::new(prim.name.clone(), prim.material_index, false);
    let mut remap = vec![u32::MAX; vcount];
    for (ti, &tri) in tris.iter().enumerate() {
        if !tri_alive[ti] {
            continue;
        }
        if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
            continue;
        }
        let p0 = Vec3::from_array(verts[tri[0] as usize].position);
        let p1 = Vec3::from_array(verts[tri[1] as usize].position);
        let p2 = Vec3::from_array(verts[tri[2] as usize].position);
        if (p1 - p0).cross(p2 - p0).length_squared() <= 1e-14 {
            continue;
        }
        for &old_v in &tri {
            let rv = if remap[old_v as usize] == u32::MAX {
                let ni = out.vertices.len() as u32;
                out.vertices.push(verts[old_v as usize]);
                remap[old_v as usize] = ni;
                ni
            } else {
                remap[old_v as usize]
            };
            out.indices.push(rv);
        }
    }

    if out.indices.is_empty() {
        prim.clone()
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{AlphaMode, MaterialSpec};

    #[test]
    fn qem_and_foliage_lod_decimation_reduces_triangles_deterministically() {
        // Build a subdivided grid + 20 foliage cards
        let mut mesh = FloraMesh::new();
        mesh.materials.push(MaterialSpec {
            name: "wood".to_string(),
            base_color: [0.4, 0.3, 0.2, 1.0],
            roughness: 0.85,
            metallic: 0.0,
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            texture_index: None,
        });
        mesh.materials.push(MaterialSpec {
            name: "foliage".to_string(),
            base_color: [0.2, 0.5, 0.2, 1.0],
            roughness: 0.65,
            metallic: 0.0,
            alpha_mode: AlphaMode::Mask { cutoff: 0.4 },
            double_sided: true,
            texture_index: None,
        });

        let mut solid = MeshPrimitive::new("trunk_grid", 0, false);
        let n = 12usize;
        for y in 0..n {
            for x in 0..n {
                let fx = x as f32 / (n - 1) as f32;
                let fy = y as f32 / (n - 1) as f32;
                let z = (fx * 3.14).sin() * (fy * 3.14).sin() * 0.4;
                solid.vertices.push(Vertex::new(
                    Vec3::new(fx * 5.0, fy * 5.0, z),
                    Vec3::Z,
                    [fx, fy],
                    [1.0; 4],
                    [0; 4],
                    [1.0, 0.0, 0.0, 0.0],
                ));
            }
        }
        for y in 0..(n - 1) {
            for x in 0..(n - 1) {
                let i0 = (y * n + x) as u32;
                let i1 = i0 + 1;
                let i2 = ((y + 1) * n + x) as u32;
                let i3 = i2 + 1;
                solid.indices.extend_from_slice(&[i0, i1, i3, i0, i3, i2]);
            }
        }
        mesh.primitives.push(solid);

        let mut fol = MeshPrimitive::new("leaves", 1, true);
        for k in 0..24 {
            let b = fol.vertices.len() as u32;
            let cx = (k % 6) as f32;
            let cy = (k / 6) as f32;
            for &(dx, dy) in &[(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)] {
                fol.vertices.push(Vertex::new(
                    Vec3::new(cx + dx, cy + dy, 2.0),
                    Vec3::Z,
                    [dx * 2.0, dy * 2.0],
                    [1.0; 4],
                    [0; 4],
                    [1.0, 0.0, 0.0, 0.0],
                ));
            }
            fol.indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        mesh.primitives.push(fol);

        let (lods_a, meta_a) = build_lod_chain("demo", &mesh, &[1.0, 0.45, 0.2]);
        let (lods_b, _) = build_lod_chain("demo", &mesh, &[1.0, 0.45, 0.2]);
        assert_eq!(lods_a.len(), 2);
        assert_eq!(lods_a[0].mesh.geometry_hash(), lods_b[0].mesh.geometry_hash());
        assert_eq!(lods_a[1].mesh.geometry_hash(), lods_b[1].mesh.geometry_hash());

        let t0 = mesh.total_triangles();
        let t1 = lods_a[0].mesh.total_triangles();
        let t2 = lods_a[1].mesh.total_triangles();
        assert!(t1 < t0 && t2 < t1, "expected strict LOD reduction: t0={t0} t1={t1} t2={t2}");
        assert_eq!(meta_a.levels.len(), 3);
    }
}
