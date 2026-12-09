//! Core canonical types, deterministic RNG, 3D gradient noise, coordinate conversions,
//! shared mesh & manifold audit primitives, lint diagnostics, and unified `rootcause_manifest.json`.

pub mod dsl;
pub mod hypbr;
pub mod lod;
pub mod mesh;

pub use dsl::{
    parse_pipe, ArgValue, CallArg, ParseError, Pipeline, Program, StageCall, Statement,
    ROOTCAUSE_PIPE_GBNF, ROOTCAUSE_PIPE_SPEC,
};
pub use hypbr::{
    apply_hypbr_card, hypbr_llms_txt, lookup_hypbr_card, HypbrMaterialCard, HYPBR_CATALOG,
};
pub use lod::{build_lod_chain, decimate_flora_mesh, DecimatedLod, LodChainMetadata, LodEntryMetadata};
pub use mesh::{
    audit_manifold, Aabb, AlphaMode, FloraMesh, ManifoldReport, MaterialSpec, MeshPrimitive,
    TextureImage, Vertex,
};

use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

/// Target engine coordinate & unit convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineTarget {
    /// Internal canonical frame: meters, right-handed Z-up (+X East, +Y North, +Z Up).
    Canonical,
    /// glTF 2.0 / Three.js: meters, right-handed Y-up (+X East, +Y Up, +Z South).
    ThreeJs,
    /// Godot 4: meters, right-handed Y-up (+X East, +Y Up, +Z South).
    Godot4,
    /// Unity: meters, left-handed Y-up (+X East, +Y Up, +Z North).
    Unity,
    /// Unreal Engine 5: centimeters, left-handed Z-up (+X East, +Y South, +Z Up).
    Unreal5,
}

impl EngineTarget {
    /// Convert a point from Rootcause's canonical frame (meters, RH Z-up) into the target frame.
    #[inline]
    pub fn convert_point(self, p: Vec3) -> Vec3 {
        match self {
            Self::Canonical => p,
            Self::ThreeJs | Self::Godot4 => Vec3::new(p.x, p.z, -p.y),
            Self::Unity => Vec3::new(p.x, p.z, p.y),
            Self::Unreal5 => Vec3::new(p.x * 100.0, -p.y * 100.0, p.z * 100.0),
        }
    }

    /// Convert a unit normal/direction from canonical Z-up into the target frame.
    #[inline]
    pub fn convert_direction(self, n: Vec3) -> Vec3 {
        match self {
            Self::Canonical => n.normalize_or_zero(),
            Self::ThreeJs | Self::Godot4 => Vec3::new(n.x, n.z, -n.y).normalize_or_zero(),
            Self::Unity => Vec3::new(n.x, n.z, n.y).normalize_or_zero(),
            Self::Unreal5 => Vec3::new(n.x, -n.y, n.z).normalize_or_zero(),
        }
    }

    /// Basis transform matrix from canonical space to the target engine.
    pub fn basis_matrix(self) -> Mat4 {
        match self {
            Self::Canonical => Mat4::IDENTITY,
            Self::ThreeJs | Self::Godot4 => Mat4::from_cols_array(&[
                1.0, 0.0, 0.0, 0.0, // +X -> +X
                0.0, 0.0, -1.0, 0.0, // +Y -> -Z
                0.0, 1.0, 0.0, 0.0, // +Z -> +Y
                0.0, 0.0, 0.0, 1.0,
            ]),
            Self::Unity => Mat4::from_cols_array(&[
                1.0, 0.0, 0.0, 0.0, // +X -> +X
                0.0, 0.0, 1.0, 0.0, // +Y -> +Z
                0.0, 1.0, 0.0, 0.0, // +Z -> +Y
                0.0, 0.0, 0.0, 1.0,
            ]),
            Self::Unreal5 => Mat4::from_cols_array(&[
                100.0, 0.0, 0.0, 0.0, // +X -> +X cm
                0.0, -100.0, 0.0, 0.0, // +Y -> -Y cm
                0.0, 0.0, 100.0, 0.0, // +Z -> +Z cm
                0.0, 0.0, 0.0, 1.0,
            ]),
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "canonical" => Some(Self::Canonical),
            "three_js" | "threejs" | "gltf" => Some(Self::ThreeJs),
            "godot4" | "godot" => Some(Self::Godot4),
            "unity" => Some(Self::Unity),
            "unreal5" | "ue5" | "unreal" => Some(Self::Unreal5),
            _ => None,
        }
    }
}

/// Deterministic SplitMix64 PRNG (identical output on native and WASM).
#[derive(Debug, Clone, Copy)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn fork(&mut self, salt: u64) -> Self {
        let mixed = self.next_u64() ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Self::new(mixed)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Uniform float in `[-1.0, 1.0)`.
    #[inline]
    pub fn signed_f32(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }

    /// Uniform float in `[min, max)`.
    #[inline]
    pub fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32()
    }

    /// Uniform integer in `[min, max]` inclusive.
    #[inline]
    pub fn range_usize(&mut self, min: usize, max: usize) -> usize {
        if max <= min {
            return min;
        }
        let span = (max - min + 1) as u64;
        min + (self.next_u64() % span) as usize
    }

    /// Approximate zero-mean unit-variance Gaussian via sum of 4 uniforms (fast & exact-deterministic).
    #[inline]
    pub fn normal_approx(&mut self) -> f32 {
        let sum = self.next_f32() + self.next_f32() + self.next_f32() + self.next_f32();
        (sum - 2.0) * 1.732_050_8
    }
}

/// Deterministic FNV-1a 64-bit hash builder for verifying bit-identical Native/WASM determinism.
#[derive(Debug, Clone, Copy)]
pub struct Fnv1a64(u64);

impl Fnv1a64 {
    #[inline]
    pub fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    #[inline]
    pub fn write_u16(&mut self, v: u16) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_f32(&mut self, v: f32) {
        // Canonicalize -0.0 to +0.0 for cross-platform bit stability.
        let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
        self.write_u32(bits);
    }

    #[inline]
    pub fn finish(self) -> u64 {
        self.0
    }
}

impl Default for Fnv1a64 {
    fn default() -> Self {
        Self::new()
    }
}

/// Deterministic 3D gradient noise in `[-1.0, 1.0]` (identical across native & WASM).
pub fn noise3(p: Vec3, seed: u64) -> f32 {
    const GRADS: [[f32; 3]; 12] = [
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
        [-1.0, 0.0, -1.0],
        [0.0, 1.0, 1.0],
        [0.0, -1.0, 1.0],
        [0.0, 1.0, -1.0],
        [0.0, -1.0, -1.0],
    ];

    #[inline]
    fn fade(t: f32) -> f32 {
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    }

    #[inline]
    fn grad_dot(ix: i32, iy: i32, iz: i32, dx: f32, dy: f32, dz: f32, seed: u64) -> f32 {
        let mut h = seed
            ^ (ix as i64 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (iy as i64 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ (iz as i64 as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        let g = GRADS[(h % 12) as usize];
        g[0] * dx + g[1] * dy + g[2] * dz
    }

    let ix = p.x.floor() as i32;
    let iy = p.y.floor() as i32;
    let iz = p.z.floor() as i32;
    let fx = p.x - ix as f32;
    let fy = p.y - iy as f32;
    let fz = p.z - iz as f32;

    let u = fade(fx);
    let v = fade(fy);
    let w = fade(fz);

    let n000 = grad_dot(ix, iy, iz, fx, fy, fz, seed);
    let n100 = grad_dot(ix + 1, iy, iz, fx - 1.0, fy, fz, seed);
    let n010 = grad_dot(ix, iy + 1, iz, fx, fy - 1.0, fz, seed);
    let n110 = grad_dot(ix + 1, iy + 1, iz, fx - 1.0, fy - 1.0, fz, seed);
    let n001 = grad_dot(ix, iy, iz + 1, fx, fy, fz - 1.0, seed);
    let n101 = grad_dot(ix + 1, iy, iz + 1, fx - 1.0, fy, fz - 1.0, seed);
    let n011 = grad_dot(ix, iy + 1, iz + 1, fx, fy - 1.0, fz - 1.0, seed);
    let n111 = grad_dot(ix + 1, iy + 1, iz + 1, fx - 1.0, fy - 1.0, fz - 1.0, seed);

    let nx00 = n000 + (n100 - n000) * u;
    let nx10 = n010 + (n110 - n010) * u;
    let nx01 = n001 + (n101 - n001) * u;
    let nx11 = n011 + (n111 - n011) * u;
    let nxy0 = nx00 + (nx10 - nx00) * v;
    let nxy1 = nx01 + (nx11 - nx01) * v;
    (nxy0 + (nxy1 - nxy0) * w).clamp(-1.0, 1.0)
}

/// Multi-octave deterministic 3D fBm noise normalized to roughly `[-1.0, 1.0]`.
pub fn fbm3(p: Vec3, octaves: u32, seed: u64) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    let mut norm = 0.0f32;
    for o in 0..octaves {
        sum += amp
            * noise3(
                p * freq,
                seed.wrapping_add((o as u64).wrapping_mul(0x517c_c1b7_2722_0a95)),
            );
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    if norm > 0.0 {
        sum / norm
    } else {
        0.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LintSeverity {
    Warning,
    Error,
}

/// Deterministic craftsmanship lint finding (emits 0 tokens when empty).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LintIssue {
    pub code: String,
    pub severity: LintSeverity,
    pub asset: String,
    pub message: String,
}

/// Versioned export manifest binding flora, impostors, materials, and (Milestone 2+) terrain/ecology.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RootcauseManifest {
    pub schema_version: String,
    pub seed: u64,
    pub target: EngineTarget,
    pub assets: Vec<String>,
}

impl RootcauseManifest {
    pub fn new(seed: u64, target: EngineTarget) -> Self {
        Self {
            schema_version: "1.0.0".to_string(),
            seed,
            target,
            assets: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coordinate_conversions_preserve_scale_and_axes() {
        let p = Vec3::new(1.0, 2.0, 3.0);
        assert_eq!(EngineTarget::ThreeJs.convert_point(p), Vec3::new(1.0, 3.0, -2.0));
        assert_eq!(EngineTarget::Unity.convert_point(p), Vec3::new(1.0, 3.0, 2.0));
        assert_eq!(
            EngineTarget::Unreal5.convert_point(p),
            Vec3::new(100.0, -200.0, 300.0)
        );
    }

    #[test]
    fn rng_is_bit_deterministic() {
        let mut a = DeterministicRng::new(42);
        let mut b = DeterministicRng::new(42);
        for _ in 0..32 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn noise3_is_deterministic_and_bounded() {
        let p = Vec3::new(1.37, -2.41, 0.89);
        let a = fbm3(p, 4, 1337);
        let b = fbm3(p, 4, 1337);
        assert_eq!(a.to_bits(), b.to_bits());
        assert!((-1.0..=1.0).contains(&a));
    }

    #[test]
    fn manifold_audit_verifies_closed_tetrahedron() {
        let verts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ]
        .map(|p| Vertex::new(p, Vec3::Z, [0.0, 0.0], [1.0; 4], [0; 4], [1.0, 0.0, 0.0, 0.0]));
        let indices = [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3];
        let report = audit_manifold(&verts, &indices);
        assert!(report.is_watertight());
        assert_eq!(report.non_manifold_edges, 0);
        assert_eq!(report.boundary_edges, 0);
    }
}
