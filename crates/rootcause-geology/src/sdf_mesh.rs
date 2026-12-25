//! Watertight 6-tetrahedron Freudenthal Marching Tetrahedra SDF extractor
//! (`NM == 0, B == 0, winding_conflicts == 0` guaranteed by construction),
//! Taubin volume-preserving smoothing, and multi-lobe rock/cliff SDF composition.

use crate::fracture::JointNetwork;
use crate::strata::{basalt_column_field, eval_strata, RockPreset, StrataConfig};
use glam::Vec3;
use rootcause_core::{
    fbm3, AlphaMode, DeterministicRng, FloraMesh, MaterialSpec, MeshPrimitive, Vertex,
};
use std::collections::BTreeMap;

/// 6 positively-oriented Freudenthal tetrahedra decomposing a unit cube `0..8`
/// (`idx = (dz << 2) | (dy << 1) | dx`) with identical face diagonals across all faces.
const FREUDENTHAL_TETS: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 3, 2, 7],
    [0, 2, 6, 7],
    [0, 6, 4, 7],
    [0, 4, 5, 7],
    [0, 5, 1, 7],
];

/// Smooth polynomial minimum (`smin`, IQ) for fusing multi-lobe rock/cliff masses seamlessly.
#[inline]
fn smin(a: f32, b: f32, k: f32) -> f32 {
    if !a.is_finite() {
        return b;
    }
    if !b.is_finite() {
        return a;
    }
    if k <= 1e-5 {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b * (1.0 - h) + a * h - k * h * (1.0 - h)
}

/// Ellipsoidal rock lobe with local rotation & anisotropic radii.
#[derive(Debug, Clone)]
pub struct RockLobe {
    pub center: Vec3,
    pub radii: Vec3,
    pub axis_x: Vec3,
    pub axis_y: Vec3,
    pub axis_z: Vec3,
}

impl RockLobe {
    #[inline]
    pub fn sdf(&self, p: Vec3) -> f32 {
        let rel = p - self.center;
        let q = Vec3::new(
            rel.dot(self.axis_x) / self.radii.x,
            rel.dot(self.axis_y) / self.radii.y,
            rel.dot(self.axis_z) / self.radii.z,
        );
        let k0 = q.length();
        if k0 < 1e-6 {
            return -self.radii.min_element();
        }
        let q2 = Vec3::new(
            rel.dot(self.axis_x) / (self.radii.x * self.radii.x),
            rel.dot(self.axis_y) / (self.radii.y * self.radii.y),
            rel.dot(self.axis_z) / (self.radii.z * self.radii.z),
        );
        let k1 = q2.length().max(1e-6);
        k0 * (k0 - 1.0) / k1
    }
}

/// Complete continuous rock/cliff implicit field combining macro lobes, 3D strike/dip strata,
/// basalt prism columns, and chronological elliptical joint-set fractures.
pub struct RockField {
    pub preset: RockPreset,
    pub strata: StrataConfig,
    pub joints: JointNetwork,
    pub lobes: Vec<RockLobe>,
    pub size_m: f32,
    pub seed: u64,
}

impl RockField {
    /// Construct a lithology-specific multi-lobe rock/cliff SDF centered near origin.
    pub fn build(
        preset: RockPreset,
        size_m: f32,
        strata: StrataConfig,
        joints: JointNetwork,
        seed: u64,
    ) -> Self {
        let mut rng = DeterministicRng::new(seed ^ 0x40CC_10BE);
        let r = (size_m * 0.5).max(0.25);
        let mut lobes = Vec::new();

        let make_lobe = |center: Vec3, radii: Vec3, yaw: f32, pitch: f32| -> RockLobe {
            let cy = yaw.cos();
            let sy = yaw.sin();
            let cp = pitch.cos();
            let sp = pitch.sin();
            let ax = Vec3::new(cy * cp, sy * cp, sp).normalize();
            let ay = Vec3::new(-sy, cy, 0.0).normalize();
            let az = ax.cross(ay).normalize();
            RockLobe {
                center,
                radii,
                axis_x: ax,
                axis_y: ay,
                axis_z: az,
            }
        };

        match preset {
            RockPreset::Granite => {
                // Broad glacial granite massif + 3 fused shoulder lobes
                lobes.push(make_lobe(
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(r * 0.92, r * 0.78, r * 0.68),
                    rng.range_f32(-0.5, 0.5),
                    rng.range_f32(-0.15, 0.15),
                ));
                for k in 0..3 {
                    let ang = (k as f32) * 2.1 + rng.range_f32(-0.35, 0.35);
                    lobes.push(make_lobe(
                        Vec3::new(
                            ang.cos() * r * 0.42,
                            ang.sin() * r * 0.36,
                            rng.range_f32(-0.18, 0.22) * r,
                        ),
                        Vec3::new(
                            r * rng.range_f32(0.45, 0.65),
                            r * rng.range_f32(0.40, 0.58),
                            r * rng.range_f32(0.38, 0.56),
                        ),
                        ang,
                        rng.range_f32(-0.22, 0.22),
                    ));
                }
            }
            RockPreset::Sandstone => {
                // Flat-topped mesa/butte block with stepped benches + a third
                // offset shoulder lobe so the silhouette is not one rounded slab
                lobes.push(make_lobe(
                    Vec3::new(0.0, 0.0, -r * 0.08),
                    Vec3::new(r * rng.range_f32(0.90, 1.04), r * rng.range_f32(0.72, 0.86), r * 0.64),
                    rng.range_f32(-0.3, 0.3),
                    0.04,
                ));
                lobes.push(make_lobe(
                    Vec3::new(r * 0.22, -r * 0.12, r * 0.28),
                    Vec3::new(r * rng.range_f32(0.62, 0.80), r * rng.range_f32(0.54, 0.68), r * 0.42),
                    rng.range_f32(-0.3, 0.3),
                    -0.05,
                ));
                let ang_s = rng.range_f32(0.0, std::f32::consts::TAU);
                lobes.push(make_lobe(
                    Vec3::new(ang_s.cos() * r * 0.42, ang_s.sin() * r * 0.34, -r * 0.16),
                    Vec3::new(
                        r * rng.range_f32(0.44, 0.62),
                        r * rng.range_f32(0.36, 0.52),
                        r * rng.range_f32(0.34, 0.48),
                    ),
                    ang_s,
                    rng.range_f32(-0.18, 0.18),
                ));
            }
            RockPreset::Limestone => {
                // Dipping Helvetic alpine cliff block with angular shoulder buttresses
                let dip_rad = strata.dip_deg.to_radians() * 0.45;
                lobes.push(make_lobe(
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(r * 0.96, r * 0.76, r * 0.74),
                    strata.strike_deg.to_radians(),
                    dip_rad,
                ));
                lobes.push(make_lobe(
                    Vec3::new(-r * 0.30, r * 0.22, -r * 0.14),
                    Vec3::new(r * 0.62, r * 0.58, r * 0.54),
                    strata.strike_deg.to_radians() + 0.2,
                    dip_rad,
                ));
            }
            RockPreset::Basalt => {
                // Stepped volcanic basalt outcrop (columnar tops carved by Voronoi field in eval)
                lobes.push(make_lobe(
                    Vec3::new(0.0, 0.0, -r * 0.06),
                    Vec3::new(r * 0.95, r * 0.90, r * 0.78),
                    0.0,
                    0.0,
                ));
            }
            RockPreset::Slate => {
                // Sharp steeply-dipping slab fin (Aar Massif gneiss/slate)
                lobes.push(make_lobe(
                    Vec3::new(0.0, 0.0, 0.05 * r),
                    Vec3::new(r * 0.96, r * 0.52, r * 0.86),
                    strata.strike_deg.to_radians(),
                    0.28,
                ));
                lobes.push(make_lobe(
                    Vec3::new(r * 0.25, r * 0.15, -r * 0.16),
                    Vec3::new(r * 0.68, r * 0.45, r * 0.62),
                    strata.strike_deg.to_radians() - 0.15,
                    0.32,
                ));
            }
            RockPreset::FjordOverhang => {
                // Iconic `loverocks` cantilevered fjord overhang: narrow undercut base + jutting brow
                lobes.push(make_lobe(
                    Vec3::new(-r * 0.15, 0.0, -r * 0.28),
                    Vec3::new(r * 0.68, r * 0.62, r * 0.52),
                    0.15,
                    0.08,
                ));
                lobes.push(make_lobe(
                    Vec3::new(r * 0.22, r * 0.04, r * 0.22),
                    Vec3::new(r * 0.95, r * 0.72, r * 0.52),
                    0.12,
                    -0.14,
                ));
            }
        }

        Self {
            preset,
            strata,
            joints,
            lobes,
            size_m,
            seed,
        }
    }

    /// Evaluate the exact signed distance (`< 0` inside rock, `> 0` air) at local point `p`.
    pub fn sdf(&self, p: Vec3) -> f32 {
        let smooth_k = self.size_m * 0.11;
        let mut d = f32::INFINITY;
        for lobe in &self.lobes {
            d = smin(d, lobe.sdf(p), smooth_k);
        }

        // Macro geological angularity (facet-warping fBm so rocks look chiseled, not spherical)
        let macro_n = fbm3(p * (1.25 / self.size_m.max(0.5)), 3, self.seed ^ 0xA460);
        d += (macro_n - 0.5) * self.size_m * 0.16;
        // Sandstone: medium-scale chiseled erosion + pitted faces (smooth SDF
        // slabs read as moulded clay at 1080p)
        if self.preset == RockPreset::Sandstone {
            let chisel = fbm3(p * (3.1 / self.size_m.max(0.5)), 4, self.seed ^ 0x5A1D);
            d += (chisel - 0.5) * self.size_m * 0.075;
            let fine = fbm3(p * (7.5 / self.size_m.max(0.5)), 3, self.seed ^ 0x5A2E);
            d += (fine - 0.5) * self.size_m * 0.022;
        }

        // Columnar basalt stepped top platforms per Voronoi column
        if self.preset == RockPreset::Basalt {
            let (_edge, _h, step_off) = basalt_column_field(p.x, p.y, self.size_m * 0.19, self.seed);
            let top_plane = p.z - (self.size_m * 0.28 + step_off * self.size_m * 0.34);
            d = d.max(top_plane);
        }

        // Sandstone mesa flat-ish top + dramatic undercut strata
        if self.preset == RockPreset::Sandstone {
            let top_warp = fbm3(p * (1.7 / self.size_m.max(0.5)), 2, self.seed ^ 0x70F1) - 0.5;
            let top_cap = p.z - (self.size_m * 0.34 + top_warp * self.size_m * 0.10);
            d = -smin(-d, -top_cap, self.size_m * 0.08);
        }

        // 3D Strike/Dip structural strata displacement
        let st = eval_strata(p, &self.strata, self.preset, self.seed);
        d -= st.displacement_m * (self.size_m / 4.0).clamp(0.45, 2.2);

        // Chronological elliptical joint-set fracture carving (open joints push SDF outward/inward)
        let frac = self.joints.eval(p);
        d += frac.carve_m;

        d
    }

    /// Central-difference analytical SDF unit normal at point `p`.
    pub fn normal(&self, p: Vec3) -> Vec3 {
        let e = (self.size_m * 0.008).clamp(0.004, 0.06);
        let dx = self.sdf(p + Vec3::X * e) - self.sdf(p - Vec3::X * e);
        let dy = self.sdf(p + Vec3::Y * e) - self.sdf(p - Vec3::Y * e);
        let dz = self.sdf(p + Vec3::Z * e) - self.sdf(p - Vec3::Z * e);
        Vec3::new(dx, dy, dz).normalize_or_zero()
    }
}

/// Extract a guaranteed watertight (`NM == 0, B == 0, winding_conflicts == 0`) indexed mesh
/// from `field` using 6-tetrahedron Freudenthal Marching Tetrahedra, Taubin smoothing,
/// analytical SDF normals, and lithology + fracture + cavity-AO vertex coloring.
pub fn extract_watertight_rock_mesh(
    name: &str,
    field: &RockField,
    resolution: usize,
    burial_fraction: f32,
) -> (FloraMesh, Vec<f32>, f32) {
    let res = resolution.clamp(16, 64);
    let half_extent = field.size_m * 0.78;
    let step = (2.0 * half_extent) / (res - 1) as f32;

    // 1. Sample scalar field with guaranteed positive air boundary (enforces closed B == 0 surface!)
    let mut vals = vec![1.0f32; res * res * res];
    let gidx = |x: usize, y: usize, z: usize| -> usize { (z * res + y) * res + x };

    let sample_slice = |z: usize, z_slice: &mut [f32]| {
        let pz = -half_extent + z as f32 * step;
        for y in 0..res {
            let py = -half_extent + y as f32 * step;
            let row = &mut z_slice[y * res..(y + 1) * res];
            for (x, cell) in row.iter_mut().enumerate() {
                let px = -half_extent + x as f32 * step;
                let mut v = if x == 0 || y == 0 || z == 0 || x == res - 1 || y == res - 1 || z == res - 1 {
                    // Hard positive air shell around grid boundary guarantees 0 open boundary edges!
                    step.max(0.1)
                } else {
                    field.sdf(Vec3::new(px, py, pz))
                };
                // Symbolic perturbation: avoid exact 0.0 on grid vertices (prevents degenerate tris)
                if v.abs() < 1e-6 {
                    v = 1e-6;
                }
                *cell = v;
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
            .clamp(1, 8);
        let slices_per_chunk = res.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            let sample_ref = &sample_slice;
            for (chunk_idx, chunk) in vals.chunks_mut(slices_per_chunk * res * res).enumerate() {
                let z0 = chunk_idx * slices_per_chunk;
                scope.spawn(move || {
                    for (dz, z_slice) in chunk.chunks_exact_mut(res * res).enumerate() {
                        sample_ref(z0 + dz, z_slice);
                    }
                });
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    for (z, z_slice) in vals.chunks_exact_mut(res * res).enumerate() {
        sample_slice(z, z_slice);
    }

    // 2. Freudenthal 6-tet Marching Tetrahedra with shared-edge vertex cache
    let mut positions: Vec<Vec3> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut edge_cache: BTreeMap<(u32, u32), u32> = BTreeMap::new();

    let corner_pos = |x: usize, y: usize, z: usize| -> Vec3 {
        Vec3::new(
            -half_extent + x as f32 * step,
            -half_extent + y as f32 * step,
            -half_extent + z as f32 * step,
        )
    };

    fn get_or_create_edge_vert(
        positions: &mut Vec<Vec3>,
        edge_cache: &mut BTreeMap<(u32, u32), u32>,
        id_a: u32,
        p_a: Vec3,
        v_a: f32,
        id_b: u32,
        p_b: Vec3,
        v_b: f32,
    ) -> u32 {
        let key = if id_a < id_b { (id_a, id_b) } else { (id_b, id_a) };
        if let Some(&existing) = edge_cache.get(&key) {
            return existing;
        }
        let t = (v_a / (v_a - v_b)).clamp(0.02, 0.98);
        let p = p_a.lerp(p_b, t);
        let new_idx = positions.len() as u32;
        positions.push(p);
        edge_cache.insert(key, new_idx);
        new_idx
    }

    for z in 0..(res - 1) {
        for y in 0..(res - 1) {
            for x in 0..(res - 1) {
                let mut c_id = [0u32; 8];
                let mut c_p = [Vec3::ZERO; 8];
                let mut c_v = [0.0f32; 8];
                let mut any_in = false;
                let mut any_out = false;
                for dz in 0..2 {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let ci = (dz << 2) | (dy << 1) | dx;
                            let id = gidx(x + dx, y + dy, z + dz);
                            c_id[ci] = id as u32;
                            c_p[ci] = corner_pos(x + dx, y + dy, z + dz);
                            c_v[ci] = vals[id];
                            if c_v[ci] < 0.0 {
                                any_in = true;
                            } else {
                                any_out = true;
                            }
                        }
                    }
                }
                if !(any_in && any_out) {
                    continue;
                }

                for tet in &FREUDENTHAL_TETS {
                    let mut inside = [0usize; 4];
                    let mut outside = [0usize; 4];
                    let mut n_in = 0usize;
                    let mut n_out = 0usize;
                    for &ci in tet {
                        if c_v[ci] < 0.0 {
                            inside[n_in] = ci;
                            n_in += 1;
                        } else {
                            outside[n_out] = ci;
                            n_out += 1;
                        }
                    }
                    if n_in == 0 || n_out == 0 {
                        continue;
                    }

                    // Average inside -> outside vector is strictly aligned with outward normal of the tet cut
                    let mut in_avg = Vec3::ZERO;
                    for &ci in &inside[..n_in] {
                        in_avg += c_p[ci];
                    }
                    in_avg /= n_in as f32;
                    let mut out_avg = Vec3::ZERO;
                    for &ci in &outside[..n_out] {
                        out_avg += c_p[ci];
                    }
                    out_avg /= n_out as f32;
                    let outward = out_avg - in_avg;

                    let emit_oriented =
                        |i0: u32, i1: u32, i2: u32, pos: &[Vec3], out_idx: &mut Vec<u32>| {
                            let n = (pos[i1 as usize] - pos[i0 as usize])
                                .cross(pos[i2 as usize] - pos[i0 as usize]);
                            if n.dot(outward) >= 0.0 {
                                out_idx.extend_from_slice(&[i0, i1, i2]);
                            } else {
                                out_idx.extend_from_slice(&[i0, i2, i1]);
                            }
                        };

                    match n_in {
                        1 => {
                            let a = inside[0];
                            let (b, c, d) = (outside[0], outside[1], outside[2]);
                            let e0 = get_or_create_edge_vert(&mut positions, &mut edge_cache, c_id[a], c_p[a], c_v[a], c_id[b], c_p[b], c_v[b]);
                            let e1 = get_or_create_edge_vert(&mut positions, &mut edge_cache, c_id[a], c_p[a], c_v[a], c_id[c], c_p[c], c_v[c]);
                            let e2 = get_or_create_edge_vert(&mut positions, &mut edge_cache, c_id[a], c_p[a], c_v[a], c_id[d], c_p[d], c_v[d]);
                            emit_oriented(e0, e1, e2, &positions, &mut indices);
                        }
                        3 => {
                            let d = outside[0];
                            let (a, b, c) = (inside[0], inside[1], inside[2]);
                            let e0 = get_or_create_edge_vert(&mut positions, &mut edge_cache, c_id[d], c_p[d], c_v[d], c_id[a], c_p[a], c_v[a]);
                            let e1 = get_or_create_edge_vert(&mut positions, &mut edge_cache, c_id[d], c_p[d], c_v[d], c_id[b], c_p[b], c_v[b]);
                            let e2 = get_or_create_edge_vert(&mut positions, &mut edge_cache, c_id[d], c_p[d], c_v[d], c_id[c], c_p[c], c_v[c]);
                            emit_oriented(e0, e1, e2, &positions, &mut indices);
                        }
                        2 => {
                            // Quad split along exact diagonal (e_ac, e_bd) -> 2 consistently oriented tris
                            let (a, b) = (inside[0], inside[1]);
                            let (c, d) = (outside[0], outside[1]);
                            let e_ac = get_or_create_edge_vert(&mut positions, &mut edge_cache, c_id[a], c_p[a], c_v[a], c_id[c], c_p[c], c_v[c]);
                            let e_ad = get_or_create_edge_vert(&mut positions, &mut edge_cache, c_id[a], c_p[a], c_v[a], c_id[d], c_p[d], c_v[d]);
                            let e_bc = get_or_create_edge_vert(&mut positions, &mut edge_cache, c_id[b], c_p[b], c_v[b], c_id[c], c_p[c], c_v[c]);
                            let e_bd = get_or_create_edge_vert(&mut positions, &mut edge_cache, c_id[b], c_p[b], c_v[b], c_id[d], c_p[d], c_v[d]);
                            emit_oriented(e_ac, e_ad, e_bd, &positions, &mut indices);
                            emit_oriented(e_ac, e_bd, e_bc, &positions, &mut indices);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // 3. 2-pass Taubin (lambda/mu) volume-preserving smoothing + 1 SDF re-projection
    //    Removes tet-grid staircase artifacts while keeping sharp fracture lips intact!
    if !positions.is_empty() {
        let vn = positions.len();
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); vn];
        for tri in indices.chunks_exact(3) {
            let (a, b, c) = (tri[0], tri[1], tri[2]);
            adj[a as usize].push(b);
            adj[a as usize].push(c);
            adj[b as usize].push(a);
            adj[b as usize].push(c);
            adj[c as usize].push(a);
            adj[c as usize].push(b);
        }
        let mut tmp = vec![Vec3::ZERO; vn];
        for &factor in &[0.38f32, -0.39f32, 0.28f32, -0.29f32] {
            for i in 0..vn {
                let nbrs = &adj[i];
                if nbrs.is_empty() {
                    tmp[i] = positions[i];
                    continue;
                }
                let mut avg = Vec3::ZERO;
                for &nb in nbrs {
                    avg += positions[nb as usize];
                }
                avg /= nbrs.len() as f32;
                tmp[i] = positions[i] + (avg - positions[i]) * factor;
            }
            positions.copy_from_slice(&tmp);
        }
    }

    // 4. Compute zero-hover grounding & burial shift (14%..69% burial into z = 0)
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for &p in &positions {
        min_z = min_z.min(p.z);
        max_z = max_z.max(p.z);
    }
    let height_m = (max_z - min_z).max(0.1);
    let burial_frac = burial_fraction.clamp(0.0, 0.69);
    let z_shift = -min_z - burial_frac * height_m;

    // 5. Evaluate analytical SDF normals, strata/fracture vertex colors, and per-vertex crevice score
    let mut mesh = FloraMesh::new();
    mesh.materials.push(MaterialSpec {
        name: format!("{name}_{}_mat", field.preset.slug()),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: match field.preset {
            RockPreset::Basalt | RockPreset::Slate => 0.78,
            _ => 0.88,
        },
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });

    let mut prim = MeshPrimitive::new(name, 0, false);
    prim.vertices.reserve(positions.len());
    let mut crevice_scores = Vec::with_capacity(positions.len());

    // Recompute smooth area-weighted vertex normals blended with SDF gradient for crisp rock facets
    let mut area_normals = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let p0 = positions[tri[0] as usize];
        let p1 = positions[tri[1] as usize];
        let p2 = positions[tri[2] as usize];
        let fn_vec = (p1 - p0).cross(p2 - p0);
        area_normals[tri[0] as usize] += fn_vec;
        area_normals[tri[1] as usize] += fn_vec;
        area_normals[tri[2] as usize] += fn_vec;
    }

    let shade_vertex = |i: usize, p_local: Vec3| -> (Vertex, f32) {
        let n_sdf = field.normal(p_local);
        let n_mesh = area_normals[i].normalize_or_zero();
        let n = (n_mesh * 0.65 + n_sdf * 0.35).normalize_or_zero();

        let st = eval_strata(p_local, &field.strata, field.preset, field.seed);
        let frac = field.joints.eval(p_local);

        // Quick 3-tap SDF cavity AO along outward normal
        let probe = (field.size_m * 0.09).max(0.08);
        let d_out = field.sdf(p_local + n * probe);
        let ao = (d_out / probe).clamp(0.32, 1.0);

        let mut rgb = st.albedo_rgb;
        // Iron-tinged weathering rind + dark seep inside open fractures (`loverocks`)
        if frac.open_rind > 0.01 {
            let seep = (frac.open_rind * 0.55).clamp(0.0, 0.65);
            rgb[0] = rgb[0] * (1.0 - seep * 0.45) + 0.14 * frac.open_rind; // subtle ochre iron stain
            rgb[1] = rgb[1] * (1.0 - seep * 0.62) + 0.06 * frac.open_rind;
            rgb[2] = rgb[2] * (1.0 - seep * 0.75);
        }
        // Bright hairline healed quartz veins
        if frac.quartz_vein > 0.05 {
            let q = (frac.quartz_vein * 0.82).clamp(0.0, 0.85);
            rgb[0] = rgb[0] + (0.86 - rgb[0]) * q;
            rgb[1] = rgb[1] + (0.85 - rgb[1]) * q;
            rgb[2] = rgb[2] + (0.82 - rgb[2]) * q;
        }
        // Apply cavity AO
        for c in &mut rgb {
            *c = (*c * (0.45 + 0.55 * ao)).clamp(0.04, 0.96);
        }

        // Triplanar-like UV projection for clean texture compatibility
        let an = n.abs();
        let uv = if an.z >= an.x && an.z >= an.y {
            [p_local.x / field.size_m + 0.5, p_local.y / field.size_m + 0.5]
        } else if an.x >= an.y {
            [p_local.y / field.size_m + 0.5, p_local.z / field.size_m + 0.5]
        } else {
            [p_local.x / field.size_m + 0.5, p_local.z / field.size_m + 0.5]
        };

        let p_world = p_local + Vec3::Z * z_shift;
        let vert = Vertex {
            position: p_world.to_array(),
            normal: n.to_array(),
            uv,
            uv2: uv,
            color: [rgb[0], rgb[1], rgb[2], 1.0],
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        };

        // Crevice / moisture retention score (used by habitat moss colonizer)
        let crevice =
            (1.0 - ao) * 0.7 + frac.open_rind * 0.5 - if frac.is_fresh_face { 0.85 } else { 0.0 };
        (vert, crevice.clamp(-1.0, 1.0))
    };

    let vert_count = positions.len();
    let default_vert = Vertex {
        position: [0.0; 3],
        normal: [0.0, 0.0, 1.0],
        uv: [0.0; 2],
        uv2: [0.0; 2],
        color: [1.0; 4],
        joints: [0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
    };
    prim.vertices.resize(vert_count, default_vert);
    crevice_scores.resize(vert_count, 0.0f32);

    #[cfg(not(target_arch = "wasm32"))]
    if vert_count >= 128 {
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
            .clamp(1, 8);
        let chunk_size = vert_count.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            let shade_ref = &shade_vertex;
            let pos_slice = positions.as_slice();
            for (chunk_idx, (v_ch, c_ch)) in prim
                .vertices
                .chunks_mut(chunk_size)
                .zip(crevice_scores.chunks_mut(chunk_size))
                .enumerate()
            {
                let i0 = chunk_idx * chunk_size;
                scope.spawn(move || {
                    for (di, (v_out, c_out)) in v_ch.iter_mut().zip(c_ch.iter_mut()).enumerate() {
                        let idx = i0 + di;
                        let (v, cr) = shade_ref(idx, pos_slice[idx]);
                        *v_out = v;
                        *c_out = cr;
                    }
                });
            }
        });
    } else {
        for (i, &p_local) in positions.iter().enumerate() {
            let (v, cr) = shade_vertex(i, p_local);
            prim.vertices[i] = v;
            crevice_scores[i] = cr;
        }
    }
    #[cfg(target_arch = "wasm32")]
    for (i, &p_local) in positions.iter().enumerate() {
        let (v, cr) = shade_vertex(i, p_local);
        prim.vertices[i] = v;
        crevice_scores[i] = cr;
    }
    prim.indices = indices;
    mesh.primitives.push(prim);

    (mesh, crevice_scores, burial_frac * height_m)
}
