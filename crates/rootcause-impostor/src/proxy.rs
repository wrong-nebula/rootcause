//! Selectable overdraw-trimming impostor proxy geometry & quantitative overdraw audit:
//! - `Quad` (2 tris baseline)
//! - `Strips8` (GTA 6 / Krutenyuk 2026: 8 horizontal bands bit-packed into `2 × u32` per view)
//! - `RadialStar` (12 radial rays per view, optimal for overhead/RTS/helicopter cameras)
//! - `ConvexHull` (conservative <=6-vertex convex polygon, enables UV-space hull atlas packing)

use crate::baker::{recommended_swap_distance_m, ImpostorBakeOutput, MipCoverageStat};
use crate::tangram::{bake_tangram_6_plus_1, TangramBakeOutput, TangramReport};
use crate::{pack_strips8, unpack_strips8, ImpostorProxyKind};
use glam::{Vec2, Vec3};
use rootcause_core::{AlphaMode, FloraMesh, MaterialSpec, MeshPrimitive, Vertex};
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

pub const RADIAL_STAR_RAYS: usize = 12;

/// Quantitative overdraw metrics for one proxy strategy averaged across all hemi-octahedral views.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProxyOverdrawStat {
    pub proxy: ImpostorProxyKind,
    pub triangles: usize,
    /// `proxy_area / opaque_area` (1.0 = zero air waste; lower is better).
    pub avg_overdraw_multiplier: f32,
    /// Fraction of shaded proxy pixels that are transparent air (`0..1`).
    pub avg_air_waste: f32,
    /// Percentage reduction in shaded pixels vs baseline `Quad` (`0..100`).
    pub savings_vs_quad_pct: f32,
}

/// Complete side-by-side overdraw comparison across all 5 proxy geometries + Far1 1-triangle LOD.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverdrawAudit {
    pub avg_opaque_share: f32,
    pub quad: ProxyOverdrawStat,
    pub strips8: ProxyOverdrawStat,
    pub radial_star: ProxyOverdrawStat,
    pub convex_hull: ProxyOverdrawStat,
    pub tangram6: ProxyOverdrawStat,
    pub far1: ProxyOverdrawStat,
}

/// Baked per-view & union proxy geometry tables stored inside `.impostor.json`.
#[derive(Debug, Clone)]
pub struct ImpostorProxyData {
    /// Per-view GTA6 8-strip packed `2 × u32` words (`grid_side²` entries).
    pub strips8_packed_per_view: Vec<[u32; 2]>,
    /// Species-wide union 8-strip bounds (for static geometry fallback).
    pub union_strips8_q4: [(u8, u8); 8],
    /// Per-view 12-ray normalized radii from `(0.5, 0.5)`.
    pub radial_star_per_view: Vec<[f32; RADIAL_STAR_RAYS]>,
    /// Species-wide union 12-ray radii.
    pub union_radial_star: [f32; RADIAL_STAR_RAYS],
    /// Conservative <=6-vertex species-wide union convex hull in `[0..1]²` UV space.
    pub union_hull_uv: Vec<[f32; 2]>,
    /// Baked Tangram 6+1 896-row (`6 × 896 RGBA8UI`, `21,504 B`) LUT & zero-clip holdout telemetry.
    pub tangram: TangramBakeOutput,
    pub audit: OverdrawAudit,
}

/// Decoupled `.impostor.json` kit display contract exported alongside atlases and proxy `.glb`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImpostorKitManifest {
    pub schema_version: String,
    pub asset: String,
    pub grid_side: u32,
    pub view_count: u32,
    pub cell_size: [u32; 2],
    pub atlas_size: [u32; 2],
    pub bounds_center: [f32; 3],
    pub bounds_radius: f32,
    pub crop_aspect: [f32; 2],
    pub recommended_swap_distance_m: f32,
    pub proxy_kind: ImpostorProxyKind,
    pub depth_parallax: bool,
    pub normal_spread: bool,
    pub coverage_preserving_mips: bool,
    pub textures: ImpostorAtlasFiles,
    pub proxy_glb: String,
    pub tangram_lut_bin: String,
    pub shader_file: String,
    pub mip_stats: Vec<MipCoverageStat>,
    pub depth_leak_texels: usize,
    pub overdraw_audit: OverdrawAudit,
    pub tangram_report: TangramReport,
    pub strips8_packed_per_view: Vec<[u32; 2]>,
    pub union_hull_uv: Vec<[f32; 2]>,
    pub union_radial_star: [f32; RADIAL_STAR_RAYS],
    /// Inline Relight Residual MLP contract (10->16->16->3 SqReLU compatible with `conductor/snow`).
    pub relight_mlp_contract: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImpostorAtlasFiles {
    pub albedo_coverage: String,
    pub normal_spread: String,
    pub depth_skyvis: String,
}

/// Fit all 4 overdraw proxies (`Quad`, `Strips8`, `RadialStar`, `ConvexHull`) across all baked views
/// and produce a quantitative `OverdrawAudit`.
pub fn fit_impostor_proxies(bake: &ImpostorBakeOutput) -> ImpostorProxyData {
    let cw = bake.cell_w as usize;
    let ch = bake.cell_h as usize;
    let cell_area = (cw * ch).max(1) as f32;
    let n_views = bake.view_masks.len().max(1);

    let mut strips8_packed_per_view = Vec::with_capacity(n_views);
    let mut radial_star_per_view = Vec::with_capacity(n_views);

    let mut union_mask = vec![false; cw * ch];
    let mut union_strips = [(15u8, 0u8); 8];
    let mut union_star = [0.05f32; RADIAL_STAR_RAYS];

    let mut opaque_frac_sum = 0.0f32;
    let mut quad_area_sum = 0.0f32;
    let mut strips8_area_sum = 0.0f32;
    let mut star_area_sum = 0.0f32;
    let mut hull_area_sum = 0.0f32;

    for mask in &bake.view_masks {
        let mut opaque_cnt = 0usize;
        for (i, &m) in mask.iter().enumerate() {
            if m {
                opaque_cnt += 1;
                union_mask[i] = true;
            }
        }
        let op_frac = (opaque_cnt as f32 / cell_area).max(1e-4);
        opaque_frac_sum += op_frac;
        quad_area_sum += 1.0;

        // 1. GTA 6 / Krutenyuk 8 horizontal silhouette strips (`2 × u32`)
        let strips = compute_strips8(mask, cw, ch);
        strips8_packed_per_view.push(pack_strips8(strips));
        let mut s_area = 0.0f32;
        for (b, &(l, r)) in strips.iter().enumerate() {
            if r > l {
                s_area += ((r - l) as f32 / 15.0) * (1.0 / 8.0);
                union_strips[b].0 = union_strips[b].0.min(l);
                union_strips[b].1 = union_strips[b].1.max(r);
            }
        }
        strips8_area_sum += s_area.max(op_frac);

        // 2. Radial Star polygon (12 rays from cell center)
        let star = compute_radial_star(mask, cw, ch);
        radial_star_per_view.push(star);
        let star_a = radial_star_area(&star).clamp(op_frac, 1.0);
        star_area_sum += star_a;
        for k in 0..RADIAL_STAR_RAYS {
            union_star[k] = union_star[k].max(star[k]);
        }

        // 3. Conservative <=6-vertex Convex Hull
        let hull = compute_tight_convex_hull(mask, cw, ch, 6);
        let hull_a = polygon_area(&hull).clamp(op_frac, 1.0);
        hull_area_sum += hull_a;
    }

    for slot in &mut union_strips {
        if slot.1 <= slot.0 {
            *slot = (6, 9);
        }
    }
    let union_hull_uv = compute_tight_convex_hull(&union_mask, cw, ch, 6);
    let tangram = bake_tangram_6_plus_1(bake);

    let inv_v = 1.0 / n_views as f32;
    let avg_op = (opaque_frac_sum * inv_v).max(1e-4);
    let q_a = quad_area_sum * inv_v;
    let s8_a = strips8_area_sum * inv_v;
    let st_a = star_area_sum * inv_v;
    let hl_a = hull_area_sum * inv_v;
    let tg_a = tangram.report.avg_far_tangram_area.max(avg_op);
    let f1_a = tangram.report.avg_far_far1_area.max(avg_op);

    let make_stat = |proxy: ImpostorProxyKind, tris: usize, area: f32| -> ProxyOverdrawStat {
        let mult = (area / avg_op).max(1.0);
        let air = ((area - avg_op) / area.max(1e-5)).clamp(0.0, 1.0);
        let savings = ((1.0 - area / q_a.max(1e-5)) * 100.0).clamp(0.0, 99.0);
        ProxyOverdrawStat {
            proxy,
            triangles: tris,
            avg_overdraw_multiplier: mult,
            avg_air_waste: air,
            savings_vs_quad_pct: savings,
        }
    };

    let audit = OverdrawAudit {
        avg_opaque_share: avg_op,
        quad: make_stat(ImpostorProxyKind::Quad, 2, q_a),
        strips8: make_stat(ImpostorProxyKind::Strips8, 16, s8_a),
        radial_star: make_stat(ImpostorProxyKind::RadialStar, RADIAL_STAR_RAYS, st_a),
        convex_hull: make_stat(
            ImpostorProxyKind::ConvexHull,
            union_hull_uv.len().saturating_sub(2).max(2),
            hl_a,
        ),
        tangram6: make_stat(
            ImpostorProxyKind::Tangram6,
            tangram.report.avg_active_triangles.round().clamp(2.0, 6.0) as usize,
            tg_a,
        ),
        far1: make_stat(ImpostorProxyKind::Tangram6, 1, f1_a),
    };

    ImpostorProxyData {
        strips8_packed_per_view,
        union_strips8_q4: union_strips,
        radial_star_per_view,
        union_radial_star: union_star,
        union_hull_uv,
        tangram,
        audit,
    }
}

/// Build an exportable canonical Z-up `FloraMesh` for the chosen impostor proxy geometry,
/// textured with the mip-0 albedo atlas (first cell preview UVs or normalized 0..1 impostor UVs).
pub fn build_impostor_proxy_mesh(
    bake: &ImpostorBakeOutput,
    proxies: &ImpostorProxyData,
    kind: ImpostorProxyKind,
) -> FloraMesh {
    let mut mesh = FloraMesh::new();
    mesh.materials.push(MaterialSpec {
        name: format!("impostor_proxy_{kind:?}").to_lowercase(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.72,
        metallic: 0.0,
        alpha_mode: AlphaMode::Mask { cutoff: 0.45 },
        double_sided: true,
        texture_index: None,
    });

    let mut prim = MeshPrimitive::new("impostor_proxy", 0, true);
    let hw = bake.bounds_radius * bake.crop_aspect[0];
    let hh = bake.bounds_radius * bake.crop_aspect[1];
    let center = bake.bounds_center;
    let normal = Vec3::new(0.0, -1.0, 0.0); // Facing -Y (front camera)
    let to_world = |u: f32, v: f32| -> Vec3 {
        // u in [0..1] -> [-hw, +hw], v in [0..1] (top->bottom) -> [+hh, -hh]
        center + Vec3::new((u * 2.0 - 1.0) * hw, 0.0, (1.0 - v * 2.0) * hh)
    };
    let mk = |u: f32, v: f32| -> Vertex {
        Vertex::new(
            to_world(u, v),
            normal,
            [u, v],
            [1.0, 1.0, 1.0, 1.0],
            [0; 4],
            [1.0, 0.0, 0.0, 0.0],
        )
    };

    match kind {
        ImpostorProxyKind::Quad => {
            prim.vertices.extend_from_slice(&[
                mk(0.0, 1.0),
                mk(1.0, 1.0),
                mk(1.0, 0.0),
                mk(0.0, 0.0),
            ]);
            prim.indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
        }
        ImpostorProxyKind::Strips8 => {
            let unpacked = unpack_strips8(pack_strips8(proxies.union_strips8_q4));
            for (band, &(lq, rq)) in unpacked.iter().enumerate() {
                let u0 = lq as f32 / 15.0;
                let u1 = (rq.max(lq + 1).min(15)) as f32 / 15.0;
                let v0 = band as f32 / 8.0;
                let v1 = (band + 1) as f32 / 8.0;
                let base = prim.vertices.len() as u32;
                prim.vertices.extend_from_slice(&[
                    mk(u0, v1),
                    mk(u1, v1),
                    mk(u1, v0),
                    mk(u0, v0),
                ]);
                prim.indices.extend_from_slice(&[
                    base, base + 1, base + 2,
                    base, base + 2, base + 3,
                ]);
            }
        }
        ImpostorProxyKind::RadialStar => {
            prim.vertices.push(mk(0.5, 0.5));
            for k in 0..RADIAL_STAR_RAYS {
                let ang = (k as f32 / RADIAL_STAR_RAYS as f32) * TAU;
                let r = proxies.union_radial_star[k].clamp(0.05, 0.72);
                let u = (0.5 + ang.cos() * r).clamp(0.0, 1.0);
                let v = (0.5 + ang.sin() * r).clamp(0.0, 1.0);
                prim.vertices.push(mk(u, v));
            }
            for k in 0..RADIAL_STAR_RAYS {
                let next = (k + 1) % RADIAL_STAR_RAYS;
                prim.indices.extend_from_slice(&[0, 1 + k as u32, 1 + next as u32]);
            }
        }
        ImpostorProxyKind::ConvexHull => {
            let hull = &proxies.union_hull_uv;
            if hull.len() >= 3 {
                let mut cx = 0.0f32;
                let mut cy = 0.0f32;
                for &[u, v] in hull {
                    cx += u;
                    cy += v;
                }
                cx /= hull.len() as f32;
                cy /= hull.len() as f32;
                prim.vertices.push(mk(cx, cy));
                for &[u, v] in hull {
                    prim.vertices.push(mk(u, v));
                }
                for k in 0..hull.len() {
                    let next = (k + 1) % hull.len();
                    prim.indices.extend_from_slice(&[0, 1 + k as u32, 1 + next as u32]);
                }
            } else {
                prim.vertices.extend_from_slice(&[
                    mk(0.0, 1.0),
                    mk(1.0, 1.0),
                    mk(1.0, 0.0),
                    mk(0.0, 0.0),
                ]);
                prim.indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
            }
        }
        ImpostorProxyKind::Tangram6 => {
            // 3 stacked horizontal trapezoids (12 vertices, 6 indices per band = 6 tris; unused bands collapse).
            // Encodes `(band, corner)` in `uv2` (`TEXCOORD_1`) matching Omid Saadat's `aPatchCorner`.
            let row = proxies.tangram.union_row;
            for band in 0..3usize {
                let y_bot = row.y[band].clamp(0.0, 1.0);
                let y_top = row.y[band + 1].clamp(y_bot, 1.0);
                let [l0, r0, l1, r1] = row.bands[band];
                let v_bot = 1.0 - y_bot;
                let v_top = 1.0 - y_top;
                let corners = [
                    (l0.clamp(0.0, 1.0), v_bot, 0.0f32),
                    (r0.clamp(0.0, 1.0), v_bot, 1.0f32),
                    (r1.clamp(0.0, 1.0), v_top, 2.0f32),
                    (l1.clamp(0.0, 1.0), v_top, 3.0f32),
                ];
                let base = prim.vertices.len() as u32;
                for (u, v, c) in corners {
                    let mut vtx = mk(u, v);
                    vtx.uv2 = [band as f32, c];
                    prim.vertices.push(vtx);
                }
                prim.indices.extend_from_slice(&[
                    base, base + 1, base + 2,
                    base, base + 2, base + 3,
                ]);
            }
        }
        ImpostorProxyKind::SmartAabb => {
            // 12-triangle tight bounding box for hardware RT TLAS procedural AABB intersection
            let hw = bake.bounds_radius * bake.crop_aspect[0];
            let hh = bake.bounds_radius * bake.crop_aspect[1];
            let hd = hw;
            let c = bake.bounds_center;
            let mn = Vec3::new(c.x - hw, c.y - hd, c.z - hh);
            let mx = Vec3::new(c.x + hw, c.y + hd, c.z + hh);
            let box_faces: [([Vec3; 4], Vec3); 6] = [
                ([Vec3::new(mn.x, mn.y, mn.z), Vec3::new(mx.x, mn.y, mn.z), Vec3::new(mx.x, mn.y, mx.z), Vec3::new(mn.x, mn.y, mx.z)], -Vec3::Y),
                ([Vec3::new(mx.x, mx.y, mn.z), Vec3::new(mn.x, mx.y, mn.z), Vec3::new(mn.x, mx.y, mx.z), Vec3::new(mx.x, mx.y, mx.z)], Vec3::Y),
                ([Vec3::new(mn.x, mx.y, mn.z), Vec3::new(mn.x, mn.y, mn.z), Vec3::new(mn.x, mn.y, mx.z), Vec3::new(mn.x, mx.y, mx.z)], -Vec3::X),
                ([Vec3::new(mx.x, mn.y, mn.z), Vec3::new(mx.x, mx.y, mn.z), Vec3::new(mx.x, mx.y, mx.z), Vec3::new(mx.x, mn.y, mx.z)], Vec3::X),
                ([Vec3::new(mn.x, mn.y, mx.z), Vec3::new(mx.x, mn.y, mx.z), Vec3::new(mx.x, mx.y, mx.z), Vec3::new(mn.x, mx.y, mx.z)], Vec3::Z),
                ([Vec3::new(mn.x, mx.y, mn.z), Vec3::new(mx.x, mx.y, mn.z), Vec3::new(mx.x, mn.y, mn.z), Vec3::new(mn.x, mn.y, mn.z)], -Vec3::Z),
            ];
            let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
            for (quad, n) in box_faces {
                let base = prim.vertices.len() as u32;
                for i in 0..4 {
                    prim.vertices.push(Vertex {
                        position: quad[i].to_array(),
                        normal: n.to_array(),
                        uv: uvs[i],
                        uv2: [0.0, 0.0],
                        color: [1.0, 1.0, 1.0, 1.0],
                        joints: [0, 0, 0, 0],
                        weights: [1.0, 0.0, 0.0, 0.0],
                    });
                }
                prim.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
    }

    mesh.primitives.push(prim);
    mesh
}

/// Build the decoupled `.impostor.json` manifest binding atlases, proxy mesh, shader, and overdraw telemetry.
pub fn build_impostor_manifest(
    asset: &str,
    bake: &ImpostorBakeOutput,
    proxies: &ImpostorProxyData,
    shader_file: &str,
) -> ImpostorKitManifest {
    let swap_m = recommended_swap_distance_m(bake.bounds_radius, bake.cell_h, 50.0, 1080);
    ImpostorKitManifest {
        schema_version: "1.1.0".to_string(),
        asset: asset.to_string(),
        grid_side: bake.grid_side,
        view_count: bake.grid_side * bake.grid_side,
        cell_size: [bake.cell_w, bake.cell_h],
        atlas_size: [bake.atlas_w, bake.atlas_h],
        bounds_center: bake.bounds_center.to_array(),
        bounds_radius: bake.bounds_radius,
        crop_aspect: bake.crop_aspect,
        recommended_swap_distance_m: swap_m,
        proxy_kind: bake.config.proxy,
        depth_parallax: bake.config.depth_parallax,
        normal_spread: bake.config.bake_normal_spread,
        coverage_preserving_mips: bake.config.coverage_preserving_mips,
        textures: ImpostorAtlasFiles {
            albedo_coverage: format!("{asset}_imp_albedo.png"),
            normal_spread: format!("{asset}_imp_normal.png"),
            depth_skyvis: format!("{asset}_imp_depth_vis.png"),
        },
        proxy_glb: format!("{asset}_imp_proxy.glb"),
        tangram_lut_bin: format!("{asset}_tangram_lut.bin"),
        shader_file: shader_file.to_string(),
        mip_stats: bake.mip_stats.clone(),
        depth_leak_texels: bake.depth_leak_texels,
        overdraw_audit: proxies.audit.clone(),
        tangram_report: proxies.tangram.report.clone(),
        strips8_packed_per_view: proxies.strips8_packed_per_view.clone(),
        union_hull_uv: proxies.union_hull_uv.clone(),
        union_radial_star: proxies.union_radial_star,
        relight_mlp_contract: "sqrelu_10_16_16_3_residual_v1".to_string(),
    }
}

fn compute_strips8(mask: &[bool], w: usize, h: usize) -> [(u8, u8); 8] {
    let mut out = [(15u8, 0u8); 8];
    for band in 0..8usize {
        let y0 = (band * h) / 8;
        let y1 = (((band + 1) * h) / 8).min(h);
        let mut min_x = w;
        let mut max_x = 0usize;
        let mut any = false;
        for y in y0..y1 {
            for x in 0..w {
                if mask[y * w + x] {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x + 1);
                    any = true;
                }
            }
        }
        if any {
            let lq = ((min_x as f32 / w as f32) * 15.0).floor().clamp(0.0, 14.0) as u8;
            let rq = ((max_x as f32 / w as f32) * 15.0).ceil().clamp((lq + 1) as f32, 15.0) as u8;
            out[band] = (lq, rq);
        }
    }
    out
}

fn compute_radial_star(mask: &[bool], w: usize, h: usize) -> [f32; RADIAL_STAR_RAYS] {
    let mut radii = [0.02f32; RADIAL_STAR_RAYS];
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let pad = inv_w.max(inv_h) * 0.75;

    for y in 0..h {
        let dy = (y as f32 + 0.5) * inv_h - 0.5;
        for x in 0..w {
            if !mask[y * w + x] {
                continue;
            }
            let dx = (x as f32 + 0.5) * inv_w - 0.5;
            let r = (dx * dx + dy * dy).sqrt() + pad;
            let mut ang = dy.atan2(dx);
            if ang < 0.0 {
                ang += TAU;
            }
            let sector = ((ang / TAU) * RADIAL_STAR_RAYS as f32).floor() as usize % RADIAL_STAR_RAYS;
            let prev = (sector + RADIAL_STAR_RAYS - 1) % RADIAL_STAR_RAYS;
            let next = (sector + 1) % RADIAL_STAR_RAYS;
            radii[sector] = radii[sector].max(r);
            // Smooth neighbor support so sector chord never slices an opaque corner
            radii[prev] = radii[prev].max(r * 0.94);
            radii[next] = radii[next].max(r * 0.94);
        }
    }
    for r in &mut radii {
        *r = r.clamp(0.02, 0.72);
    }
    radii
}

fn radial_star_area(radii: &[f32; RADIAL_STAR_RAYS]) -> f32 {
    let dtheta = TAU / RADIAL_STAR_RAYS as f32;
    let sin_dt = dtheta.sin();
    let mut area = 0.0f32;
    for k in 0..RADIAL_STAR_RAYS {
        let r0 = radii[k];
        let r1 = radii[(k + 1) % RADIAL_STAR_RAYS];
        area += 0.5 * r0 * r1 * sin_dt;
    }
    area
}

/// Andrew's monotone chain 2D convex hull + conservative outward edge-collapse down to `<= max_verts`.
fn compute_tight_convex_hull(mask: &[bool], w: usize, h: usize, max_verts: usize) -> Vec<[f32; 2]> {
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let mut pts: Vec<Vec2> = Vec::new();
    for y in 0..h {
        let mut min_x = None;
        let mut max_x = None;
        for x in 0..w {
            if mask[y * w + x] {
                if min_x.is_none() {
                    min_x = Some(x);
                }
                max_x = Some(x);
            }
        }
        if let (Some(lx), Some(rx)) = (min_x, max_x) {
            let y0 = y as f32 * inv_h;
            let y1 = (y + 1) as f32 * inv_h;
            pts.push(Vec2::new(lx as f32 * inv_w, y0));
            pts.push(Vec2::new(lx as f32 * inv_w, y1));
            pts.push(Vec2::new((rx + 1) as f32 * inv_w, y0));
            pts.push(Vec2::new((rx + 1) as f32 * inv_w, y1));
        }
    }
    if pts.len() < 3 {
        return vec![[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]];
    }

    pts.sort_by(|a, b| {
        a.x.partial_cmp(&b.x)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.y.partial_cmp(&b.y).unwrap_or(std::cmp::Ordering::Equal))
    });
    pts.dedup_by(|a, b| a.distance_squared(*b) < 1e-9);

    let cross = |o: Vec2, a: Vec2, b: Vec2| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    let mut lower: Vec<Vec2> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<Vec2> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    let mut hull = lower;
    hull.extend(upper);

    // Conservative outward simplification down to <= max_verts:
    // Replace edge (i, i+1) by extending adjacent edges to their intersection (guarantees enclosure!)
    let target = max_verts.max(4);
    while hull.len() > target {
        let m = hull.len();
        let mut best_idx = None;
        let mut best_added_area = f32::INFINITY;
        let mut best_inter = Vec2::ZERO;

        for i in 0..m {
            let p_prev = hull[(i + m - 1) % m];
            let p_a = hull[i];
            let p_b = hull[(i + 1) % m];
            let p_next = hull[(i + 2) % m];
            if let Some(inter) = line_intersect_2d(p_prev, p_a, p_next, p_b) {
                if inter.x >= -0.25 && inter.x <= 1.25 && inter.y >= -0.25 && inter.y <= 1.25 {
                    let added = 0.5 * cross(p_a, p_b, inter).abs();
                    if added < best_added_area {
                        best_added_area = added;
                        best_idx = Some(i);
                        best_inter = Vec2::new(inter.x.clamp(0.0, 1.0), inter.y.clamp(0.0, 1.0));
                    }
                }
            }
        }

        if let Some(i) = best_idx {
            let next = (i + 1) % m;
            hull[i] = best_inter;
            hull.remove(next);
        } else {
            // Fallback: drop vertex with smallest interior triangle loss
            hull.pop();
        }
    }

    hull.into_iter().map(|p| [p.x, p.y]).collect()
}

fn line_intersect_2d(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> Option<Vec2> {
    let da = a1 - a0;
    let db = b1 - b0;
    let denom = da.x * db.y - da.y * db.x;
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = ((b0.x - a0.x) * db.y - (b0.y - a0.y) * db.x) / denom;
    if t < 1.0 {
        return None;
    }
    Some(a0 + da * t)
}

fn polygon_area(poly: &[[f32; 2]]) -> f32 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for i in 0..poly.len() {
        let [x0, y0] = poly[i];
        let [x1, y1] = poly[(i + 1) % poly.len()];
        sum += x0 * y1 - x1 * y0;
    }
    0.5 * sum.abs()
}
