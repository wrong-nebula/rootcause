//! Canonical mesh, material, texture, AABB, and manifold-audit primitives shared across Rootcause.

use crate::Fnv1a64;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Canonical vertex in right-handed Z-up meters, ready for PBR, Pivot Painter 2.0 (`uv2`), & glTF skinning.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Secondary UV channel (`TEXCOORD_1`) encoding Pivot Painter 2.0 hierarchy texel coordinates.
    #[serde(default)]
    pub uv2: [f32; 2],
    /// Linear RGBA vertex color (multiplied with material baseColor / texture).
    pub color: [f32; 4],
    /// Up to 4 skeleton joint indices.
    pub joints: [u16; 4],
    /// Normalized joint weights (sum == 1.0).
    pub weights: [f32; 4],
}

impl Vertex {
    #[inline]
    pub fn new(
        position: Vec3,
        normal: Vec3,
        uv: [f32; 2],
        color: [f32; 4],
        joints: [u16; 4],
        weights: [f32; 4],
    ) -> Self {
        Self {
            position: position.to_array(),
            normal: normal.normalize_or_zero().to_array(),
            uv,
            uv2: [0.0, 0.0],
            color,
            joints,
            weights,
        }
    }
}

/// Alpha blending / masking mode for PBR materials.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaMode {
    Opaque,
    Mask { cutoff: f32 },
}

/// Procedural RGBA8 texture image (e.g. beech spray card or pine needle pad).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureImage {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl TextureImage {
    /// Sample bilinearly with clamp-to-edge wrapping, returning `[r, g, b, a]` in `0.0..=1.0`.
    pub fn sample_rgba(&self, u: f32, v: f32) -> [f32; 4] {
        if self.width == 0 || self.height == 0 || self.rgba.is_empty() {
            return [1.0, 1.0, 1.0, 1.0];
        }
        let u = u.clamp(0.0, 1.0);
        let v = v.clamp(0.0, 1.0);
        let fx = u * (self.width.saturating_sub(1)) as f32;
        let fy = v * (self.height.saturating_sub(1)) as f32;
        let x0 = (fx.floor() as u32).min(self.width - 1);
        let y0 = (fy.floor() as u32).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let p00 = self.pixel(x0, y0);
        let p10 = self.pixel(x1, y0);
        let p01 = self.pixel(x0, y1);
        let p11 = self.pixel(x1, y1);

        let mut out = [0.0f32; 4];
        for c in 0..4 {
            let top = p00[c] + (p10[c] - p00[c]) * tx;
            let bot = p01[c] + (p11[c] - p01[c]) * tx;
            out[c] = (top + (bot - top) * ty) / 255.0;
        }
        out
    }

    #[inline]
    fn pixel(&self, x: u32, y: u32) -> [f32; 4] {
        let idx = ((y * self.width + x) * 4) as usize;
        [
            self.rgba[idx] as f32,
            self.rgba[idx + 1] as f32,
            self.rgba[idx + 2] as f32,
            self.rgba[idx + 3] as f32,
        ]
    }
}

/// PBR metallic-roughness material specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialSpec {
    pub name: String,
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub alpha_mode: AlphaMode,
    pub double_sided: bool,
    pub texture_index: Option<usize>,
}

/// Indexed triangle mesh primitive bound to one material.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshPrimitive {
    pub name: String,
    pub material_index: usize,
    /// True for leaf cards / needle tufts / blades (enables two-sided lighting & translucency).
    pub is_foliage: bool,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl MeshPrimitive {
    pub fn new(name: impl Into<String>, material_index: usize, is_foliage: bool) -> Self {
        Self {
            name: name.into(),
            material_index,
            is_foliage,
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }

    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Axis-aligned bounding box in canonical Z-up meters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    #[inline]
    pub fn expand(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min.x <= self.max.x && self.min.y <= self.max.y && self.min.z <= self.max.z
    }

    #[inline]
    pub fn center(&self) -> Vec3 {
        if self.is_valid() {
            0.5 * (self.min + self.max)
        } else {
            Vec3::ZERO
        }
    }

    #[inline]
    pub fn size(&self) -> Vec3 {
        if self.is_valid() {
            self.max - self.min
        } else {
            Vec3::ZERO
        }
    }

    #[inline]
    pub fn radius(&self) -> f32 {
        0.5 * self.size().length()
    }
}

/// Complete multi-material botanical mesh in canonical Z-up meters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FloraMesh {
    pub primitives: Vec<MeshPrimitive>,
    pub materials: Vec<MaterialSpec>,
    pub textures: Vec<TextureImage>,
}

impl FloraMesh {
    pub fn new() -> Self {
        Self {
            primitives: Vec::new(),
            materials: Vec::new(),
            textures: Vec::new(),
        }
    }

    pub fn total_vertices(&self) -> usize {
        self.primitives.iter().map(|p| p.vertices.len()).sum()
    }

    pub fn total_triangles(&self) -> usize {
        self.primitives.iter().map(|p| p.triangle_count()).sum()
    }

    pub fn aabb(&self) -> Aabb {
        let mut bb = Aabb::empty();
        for prim in &self.primitives {
            for v in &prim.vertices {
                bb.expand(Vec3::from_array(v.position));
            }
        }
        bb
    }

    /// Remap every vertex's `joints` indices through a segment-id -> glTF-joint-index table.
    pub fn remap_joints(&mut self, segment_to_joint: &[u16]) {
        if segment_to_joint.is_empty() {
            return;
        }
        for prim in &mut self.primitives {
            for v in &mut prim.vertices {
                let mut accum: [(u16, f32); 4] = [(0, 0.0); 4];
                let mut count = 0usize;
                for k in 0..4 {
                    let w = v.weights[k];
                    if w <= 0.0 {
                        continue;
                    }
                    let seg_idx = v.joints[k] as usize;
                    let mapped = segment_to_joint.get(seg_idx).copied().unwrap_or(0);
                    if let Some(slot) = accum[..count].iter_mut().find(|(j, _)| *j == mapped) {
                        slot.1 += w;
                    } else if count < 4 {
                        accum[count] = (mapped, w);
                        count += 1;
                    }
                }
                let sum: f32 = accum[..count].iter().map(|(_, w)| *w).sum();
                v.joints = [0; 4];
                v.weights = [0.0; 4];
                if sum > 1e-6 {
                    for (k, &(j, w)) in accum[..count].iter().enumerate() {
                        v.joints[k] = j;
                        v.weights[k] = w / sum;
                    }
                } else {
                    v.weights[0] = 1.0;
                }
            }
        }
    }

    /// Cross-ISA deterministic FNV-1a 64-bit hash of topology, quantized vertex attributes (1e-3),
    /// indices, materials, and textures. Quantization absorbs 1-ULP `libSystem`/`libm`/FMA
    /// transcendental differences across `x86_64`, `aarch64`, and `wasm32` while remaining
    /// bit-identical on repeated runs and sensitive to any real geometric change.
    pub fn geometry_hash(&self) -> u64 {
        #[inline]
        fn quant(x: f32) -> i64 {
            if !x.is_finite() {
                return i64::MIN;
            }
            let q = (x * 1000.0).round() as i64;
            if q == 0 { 0 } else { q }
        }
        let mut h = Fnv1a64::new();
        h.write_u64(self.primitives.len() as u64);
        for prim in &self.primitives {
            h.write_u64(prim.vertices.len() as u64);
            h.write_u64(prim.indices.len() as u64);
            for v in &prim.vertices {
                for &x in &v.position {
                    h.write_u64(quant(x) as u64);
                }
                for &x in &v.normal {
                    h.write_u64(quant(x) as u64);
                }
                for &x in &v.uv {
                    h.write_u64(quant(x) as u64);
                }
                for &x in &v.color {
                    h.write_u64(quant(x) as u64);
                }
                for &j in &v.joints {
                    h.write_u16(j);
                }
                for &w in &v.weights {
                    h.write_u64(quant(w) as u64);
                }
            }
            for &idx in &prim.indices {
                h.write_u32(idx);
            }
        }
        for tex in &self.textures {
            h.write_u32(tex.width);
            h.write_u32(tex.height);
            h.write_bytes(&tex.rgba);
        }
        h.finish()
    }
}

impl Default for FloraMesh {
    fn default() -> Self {
        Self::new()
    }
}

/// Topological manifold audit report (`NM == 0` means zero non-manifold edges).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ManifoldReport {
    pub triangles: usize,
    pub unique_edges: usize,
    pub non_manifold_edges: usize,
    pub winding_conflicts: usize,
    pub boundary_edges: usize,
    pub degenerate_triangles: usize,
}

impl ManifoldReport {
    #[inline]
    pub fn is_clean_manifold(&self) -> bool {
        self.non_manifold_edges == 0 && self.winding_conflicts == 0 && self.degenerate_triangles == 0
    }

    #[inline]
    pub fn is_watertight(&self) -> bool {
        self.is_clean_manifold() && self.boundary_edges == 0
    }
}

/// Audit triangle mesh topology by welding vertices at 0.01 mm precision (handling UV seams cleanly).
pub fn audit_manifold(vertices: &[Vertex], indices: &[u32]) -> ManifoldReport {
    let mut pos_to_id: HashMap<(i64, i64, i64), u32> = HashMap::with_capacity(vertices.len());
    let mut welded: Vec<u32> = Vec::with_capacity(vertices.len());
    let mut next_id = 0u32;

    for v in vertices {
        let key = (
            (v.position[0] as f64 * 100_000.0).round() as i64,
            (v.position[1] as f64 * 100_000.0).round() as i64,
            (v.position[2] as f64 * 100_000.0).round() as i64,
        );
        let id = *pos_to_id.entry(key).or_insert_with(|| {
            let assigned = next_id;
            next_id += 1;
            assigned
        });
        welded.push(id);
    }

    // Track undirected edge incidence: (forward_count, reverse_count) for (min, max)
    let mut edges: HashMap<(u32, u32), (u32, u32)> = HashMap::with_capacity(indices.len());
    let mut report = ManifoldReport::default();

    for tri in indices.chunks_exact(3) {
        report.triangles += 1;
        let a = welded[tri[0] as usize];
        let b = welded[tri[1] as usize];
        let c = welded[tri[2] as usize];
        if a == b || b == c || c == a {
            report.degenerate_triangles += 1;
            continue;
        }
        let pa = Vec3::from_array(vertices[tri[0] as usize].position);
        let pb = Vec3::from_array(vertices[tri[1] as usize].position);
        let pc = Vec3::from_array(vertices[tri[2] as usize].position);
        if (pb - pa).cross(pc - pa).length_squared() <= 1e-14 {
            report.degenerate_triangles += 1;
            continue;
        }

        for (u, v) in [(a, b), (b, c), (c, a)] {
            let (key, fwd) = if u < v { ((u, v), true) } else { ((v, u), false) };
            let entry = edges.entry(key).or_insert((0, 0));
            if fwd {
                entry.0 += 1;
            } else {
                entry.1 += 1;
            }
        }
    }

    report.unique_edges = edges.len();
    for &(fwd, rev) in edges.values() {
        let total = fwd + rev;
        if total == 1 {
            report.boundary_edges += 1;
        } else if total > 2 {
            report.non_manifold_edges += 1;
        }
        if fwd > 1 || rev > 1 {
            report.winding_conflicts += 1;
        }
    }

    report
}
