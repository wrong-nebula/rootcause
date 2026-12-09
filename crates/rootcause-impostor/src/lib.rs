//! Hemi-octahedral depth-parallax impostor baker, overdraw-trimming proxies & cross-engine kit contracts:
//! - Pure-Rust zero-GPU cropped hemi-octahedral baker (`8×8` = 64 or `12×12` = 144 views)
//! - Coverage-preserving alpha mipmaps (<5% drift) & silhouette depth dilation
//! - Baked normal spread (SmartImposter) + sky visibility
//! - Selectable overdraw-trimming proxy geometry (`Quad`, GTA6 `Strips8`, `RadialStar`, `ConvexHull`, `Tangram6` 6+1)

pub mod baker;
pub mod proxy;
pub mod smart_aabb;
pub mod tangram;

pub use baker::{
    bake_hemi_octahedral_impostor, build_coverage_preserving_mips, dir_to_hemi_octahedral,
    hemi_octahedral_to_dir, lint_impostor, proxy_slug, recommended_swap_distance_m,
    ImpostorBakeOutput, MipCoverageStat,
};
pub use proxy::{
    build_impostor_manifest, build_impostor_proxy_mesh, fit_impostor_proxies, ImpostorAtlasFiles,
    ImpostorKitManifest, ImpostorProxyData, OverdrawAudit, ProxyOverdrawStat, RADIAL_STAR_RAYS,
};
pub use smart_aabb::{
    audit_smart_impostor_silhouette_iou, bake_smart_impostor_aabb, build_smart_impostor_box_mesh,
    build_smart_impostor_manifest, intersect_ray_aabb, march_smart_impostor_shadow,
    raymarch_smart_impostor, SmartImposterBake, SmartImposterFiles, SmartImposterHit,
    SmartImposterManifest,
};
pub use tangram::{
    bake_tangram_6_plus_1, decode_tangram_row, select_tangram_row, DecodedTangramRow,
    TangramBakeOutput, TangramReport, TANGRAM_BYTES_PER_ROW, TANGRAM_FAR1_PX_THRESHOLD,
    TANGRAM_FAR_DIST_R, TANGRAM_LUT_BYTES, TANGRAM_LUT_ROWS, TANGRAM_MIN_DIST_R,
    TANGRAM_MIN_SIN_ELEV, TANGRAM_TEXELS_PER_ROW,
};

use serde::{Deserialize, Serialize};

/// Overdraw-trimming proxy mesh strategy baked alongside the hemi-octahedral atlas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImpostorProxyKind {
    /// Standard 2-triangle quad (baseline).
    Quad,
    /// 8 horizontal silhouette bands bit-packed into `2 x u32` per view (ground-level / FPS optimal).
    Strips8,
    /// Radial star polygon storing center-to-edge ray distances (overhead / helicopter / RTS optimal).
    RadialStar,
    /// 4–6 vertex tight convex hull (general sweet spot + enables UV-space hull atlas packing).
    ConvexHull,
    /// Tangram 6+1 (Omid Saadat 2026): 1..=3 stacked horizontal trapezoids (`2..=6` active tris)
    /// + 1-triangle Far1 ultra-distant LOD backed by an 896-row (`6×896 RGBA8UI`, 21.5 KB) zero-clip LUT.
    Tangram6,
    /// Ray-traced SmartImposter 1-Box off-center AABB stand-in with dual-depth raymarch & shadow rays.
    SmartAabb,
}

impl ImpostorProxyKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "quad" => Some(Self::Quad),
            "strips8" | "strips" => Some(Self::Strips8),
            "radial_star" | "star" => Some(Self::RadialStar),
            "convex_hull" | "hull" => Some(Self::ConvexHull),
            "tangram6" | "tangram" | "tangram6_1" => Some(Self::Tangram6),
            "smart_aabb" | "smart_impostor" | "aabb" => Some(Self::SmartAabb),
            _ => None,
        }
    }
}

/// Configuration for baking a hemi-octahedral impostor kit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImpostorBakeConfig {
    /// Grid side `N` (`8` = 64 views, `12` = 144 views).
    pub grid_side: u32,
    /// Cell resolution in pixels before tight vertex-extent cropping.
    pub cell_px: u32,
    pub proxy: ImpostorProxyKind,
    pub depth_parallax: bool,
    pub coverage_preserving_mips: bool,
    pub bake_normal_spread: bool,
}

impl Default for ImpostorBakeConfig {
    fn default() -> Self {
        Self {
            grid_side: 8,
            cell_px: 128,
            proxy: ImpostorProxyKind::Strips8,
            depth_parallax: true,
            coverage_preserving_mips: true,
            bake_normal_spread: true,
        }
    }
}

/// Pack 8 horizontal strip `(left_q4, right_q4)` 4-bit bounds into two `u32` words per view
/// (matching GTA 6 / Krutenyuk 2026 silhouette-strip impostors).
pub fn pack_strips8(bounds_q4: [(u8, u8); 8]) -> [u32; 2] {
    let mut lo = 0u32;
    let mut hi = 0u32;
    for (i, &(l, r)) in bounds_q4.iter().enumerate() {
        let byte = ((l & 0x0f) as u32) | (((r & 0x0f) as u32) << 4);
        if i < 4 {
            lo |= byte << (i * 8);
        } else {
            hi |= byte << ((i - 4) * 8);
        }
    }
    [lo, hi]
}

/// Unpack two `u32` words back into 8 horizontal `(left_q4, right_q4)` 4-bit strip bounds.
pub fn unpack_strips8(packed: [u32; 2]) -> [(u8, u8); 8] {
    let mut out = [(0u8, 0u8); 8];
    for (i, slot) in out.iter_mut().enumerate() {
        let word = if i < 4 { packed[0] } else { packed[1] };
        let shift = (i % 4) * 8;
        let byte = ((word >> shift) & 0xff) as u8;
        *slot = (byte & 0x0f, (byte >> 4) & 0x0f);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn strips8_bitpack_roundtrips() {
        let input = [(6, 9), (5, 10), (2, 13), (1, 14), (1, 14), (2, 13), (4, 11), (6, 9)];
        assert_eq!(unpack_strips8(pack_strips8(input)), input);
    }

    #[test]
    fn hemi_octahedral_mapping_roundtrips_upper_hemisphere() {
        for &(u, v) in &[(0.5, 0.5), (0.25, 0.25), (0.75, 0.3), (0.1, 0.85), (0.9, 0.9)] {
            let d = hemi_octahedral_to_dir(u, v);
            assert!(d.z >= -1e-5 && (d.length() - 1.0).abs() < 1e-4);
            let [u2, v2] = dir_to_hemi_octahedral(d);
            assert!((u - u2).abs() < 1e-3 && (v - v2).abs() < 1e-3);
        }
        assert!(hemi_octahedral_to_dir(0.5, 0.5).distance(Vec3::Z) < 1e-5);
    }

    #[test]
    fn smart_impostor_aabb_encloses_mesh_and_marches_primary_and_shadow_rays() {
        use rootcause_core::{AlphaMode, FloraMesh, MaterialSpec, MeshPrimitive, Vertex};
        // Synthetic leaning tree: trunk + off-center leafy crown sphere
        let mut mesh = FloraMesh::new();
        mesh.materials.push(MaterialSpec {
            name: "bark".into(),
            base_color: [0.75, 0.72, 0.68, 1.0],
            roughness: 0.85,
            metallic: 0.0,
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            texture_index: None,
        });
        mesh.materials.push(MaterialSpec {
            name: "foliage".into(),
            base_color: [0.22, 0.48, 0.14, 1.0],
            roughness: 0.65,
            metallic: 0.0,
            alpha_mode: AlphaMode::Opaque,
            double_sided: true,
            texture_index: None,
        });
        let mut prim = MeshPrimitive::new("crown", 1, true);
        // Build an icosahedron-like crown centered off-center at (0.6, 0.2, 4.5), radius 2.0
        let center = Vec3::new(0.6, 0.2, 4.5);
        let r = 2.0f32;
        let lat_n = 8usize;
        let lon_n = 12usize;
        for i in 0..=lat_n {
            let theta = std::f32::consts::PI * i as f32 / lat_n as f32;
            for j in 0..=lon_n {
                let phi = 2.0 * std::f32::consts::PI * j as f32 / lon_n as f32;
                let n = Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos());
                prim.vertices.push(Vertex {
                    position: (center + n * r).to_array(),
                    normal: n.to_array(),
                    uv: [j as f32 / lon_n as f32, i as f32 / lat_n as f32],
                    uv2: [0.0, 0.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                    joints: [0, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
        }
        let stride = (lon_n + 1) as u32;
        for i in 0..lat_n as u32 {
            for j in 0..lon_n as u32 {
                let a = i * stride + j;
                let b = a + 1;
                let c = (i + 1) * stride + j;
                let d = c + 1;
                prim.indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        mesh.primitives.push(prim);

        let bake = bake_smart_impostor_aabb(&mesh, 8, 64);
        assert_eq!(bake.clipped_vertices, 0, "AABB must enclose 100% of vertices");
        // Verify off-center pivot preserved
        assert!((bake.bounds_center.x - 0.6).abs() < 0.05);

        // Primary ray aimed straight at crown center hits with valid albedo & translucency
        let hit = raymarch_smart_impostor(
            &bake,
            center + Vec3::new(8.0, 0.0, 0.5),
            Vec3::new(-1.0, 0.0, -0.06).normalize(),
            12,
        )
        .expect("primary ray through crown center must hit");
        assert!(hit.translucency > 0.5, "foliage hit should carry translucency");
        assert!(hit.sky_vis > 0.15);

        // Shadow ray from ground under the crown toward overhead sun must cast shadow (0.0)
        let sun_dir = Vec3::new(0.15, 0.05, 0.98).normalize();
        let shadow_under = march_smart_impostor_shadow(&bake, Vec3::new(0.4, 0.1, 0.0), sun_dir, 12);
        let shadow_clear = march_smart_impostor_shadow(&bake, Vec3::new(8.0, 8.0, 0.0), sun_dir, 12);
        assert_eq!(shadow_under, 0.0, "ground beneath crown must be in shadow");
        assert_eq!(shadow_clear, 1.0, "open ground must be sunlit");

        // Verify silhouette IoU >= 0.85
        let iou = audit_smart_impostor_silhouette_iou(&mesh, &bake, 64);
        assert!(iou >= 0.85, "expected SmartImposter silhouette IoU >= 0.85, got {iou:.3}");
    }
}
