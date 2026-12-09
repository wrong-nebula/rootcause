//! Ray-Traced "SmartImposter" 1-Box AABB Stand-In Baker & Reference Raymarcher.
//!
//! Represents any dense tree, shrub, or understory mesh as a single tight, off-center oriented
//! bounding box (AABB) paired with a multi-view hemi-octahedral dual-depth atlas:
//! - `albedo_cov`: color-bled sRGB albedo + coverage alpha
//! - `normal_trans`: world-space normal + foliage translucency/backscatter
//! - `depth_thick_sky_snow`: `R`=entry depth, `G`=exit depth (canopy thickness),
//!   `B`=sky visibility AO, `A`=upward snow-receptivity mask
//!
//! Includes a pure-Rust reference raymarcher for **both primary camera rays and sun shadow rays**
//! inside the box, enabling mathematical silhouette-IoU and ground-shadow parity verification
//! directly inside `cargo test` alongside drop-in WGSL / MSL / HLSL / GLSL intersection shaders.

use crate::baker::{dir_to_hemi_octahedral, hemi_octahedral_to_dir};
use glam::{Mat4, Vec3, Vec4};
use rootcause_core::{AlphaMode, FloraMesh, TextureImage};
use serde::{Deserialize, Serialize};

/// Tight off-center AABB stand-in metadata + hybrid distance-switch thresholds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmartImposterManifest {
    pub schema: String,
    pub asset: String,
    pub grid_side: u32,
    pub cell_px: u32,
    pub atlas_px: [u32; 2],
    /// Tight world-space AABB minimum (canonical Z-up meters, off-center around root pivot).
    pub aabb_min: [f32; 3],
    /// Tight world-space AABB maximum (canonical Z-up meters).
    pub aabb_max: [f32; 3],
    /// AABB center offset relative to the tree's root origin `(0, 0, 0)`.
    pub pivot_offset: [f32; 3],
    /// Bounding sphere radius of the AABB half-diagonal.
    pub bounds_radius_m: f32,
    /// Recommended distance (m) to switch from real LOD0 mesh -> 1-box SmartImposter.
    pub mesh_to_impostor_m: f32,
    /// Recommended distance (m) to switch sun shadow rays to SmartImposter shadow-marching.
    pub shadow_impostor_m: f32,
    /// Number of real mesh vertices clipped outside the AABB (guaranteed `0`).
    pub clipped_vertices: usize,
    /// Verified silhouette IoU between real mesh and 1-box raymarched stand-in.
    pub verified_silhouette_iou: f32,
    pub files: SmartImposterFiles,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmartImposterFiles {
    pub albedo_cov: String,
    pub normal_trans: String,
    pub depth_thick_sky_snow: String,
    pub proxy_box_glb: String,
    pub shader_wgsl: String,
    pub shader_msl: String,
    pub shader_hlsl: String,
    pub shader_glsl: String,
}

/// Complete baked SmartImposter AABB stand-in asset.
#[derive(Debug, Clone)]
pub struct SmartImposterBake {
    pub grid_side: u32,
    pub cell_px: u32,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub bounds_center: Vec3,
    pub bounds_radius: f32,
    pub clipped_vertices: usize,
    /// Atlas 0 (RGBA8): color-bled sRGB Albedo + Coverage alpha.
    pub albedo_cov: TextureImage,
    /// Atlas 1 (RGBA8): World Normal RGB + Foliage Translucency A.
    pub normal_trans: TextureImage,
    /// Atlas 2 (RGBA8): Front Depth R, Back Depth G, Sky Visibility B, Snow Receptivity A.
    pub depth_thick_sky_snow: TextureImage,
    /// View directions (`grid_side * grid_side`) in canonical Z-up space.
    pub view_dirs: Vec<Vec3>,
}

/// Hit payload returned by the reference CPU raymarcher (mirrors GPU intersection shader payload).
#[derive(Debug, Clone, Copy)]
pub struct SmartImposterHit {
    pub t: f32,
    pub albedo_srgb: [f32; 3],
    pub normal: Vec3,
    pub sky_vis: f32,
    pub translucency: f32,
    pub snow_mask: f32,
}

#[inline]
fn srgb_to_linear(u: u8) -> f32 {
    let x = u as f32 / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb_u8(c: f32) -> u8 {
    let x = c.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[inline]
fn ortho_basis_for_dir(dir: Vec3) -> (Vec3, Vec3, Vec3) {
    let fwd = dir.normalize_or_zero();
    let up_ref = if fwd.z.abs() > 0.985 { Vec3::Y } else { Vec3::Z };
    let right = up_ref.cross(fwd).normalize_or_zero();
    let up = fwd.cross(right).normalize_or_zero();
    (right, up, fwd)
}

#[inline]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

/// Bake a tight off-center AABB SmartImposter atlas (front/back depth, normal, translucency,
/// sky visibility & snow receptivity) directly from a canonical `FloraMesh`.
pub fn bake_smart_impostor_aabb(
    mesh: &FloraMesh,
    grid_side: u32,
    cell_px: u32,
) -> SmartImposterBake {
    let grid = grid_side.clamp(4, 12);
    let cell = cell_px.clamp(32, 256);

    // 1. Tight off-center AABB with 2cm safety margin + 0-clip enclosure verification
    let raw_aabb = mesh.aabb();
    let (aabb_min, aabb_max) = if raw_aabb.is_valid() {
        let pad = Vec3::splat(0.02);
        (raw_aabb.min - pad, raw_aabb.max + pad)
    } else {
        (Vec3::new(-0.5, -0.5, 0.0), Vec3::new(0.5, 0.5, 1.0))
    };

    let mut clipped_vertices = 0usize;
    for prim in &mesh.primitives {
        for v in &prim.vertices {
            let p = Vec3::from(v.position);
            if p.x < aabb_min.x
                || p.x > aabb_max.x
                || p.y < aabb_min.y
                || p.y > aabb_max.y
                || p.z < aabb_min.z
                || p.z > aabb_max.z
            {
                clipped_vertices += 1;
            }
        }
    }

    let bounds_center = 0.5 * (aabb_min + aabb_max);
    let bounds_ext = (aabb_max - aabb_min).max(Vec3::splat(0.1));
    let bounds_radius = (0.5 * bounds_ext.length()).max(0.2);
    let z_span = (aabb_max.z - aabb_min.z).max(0.1);

    let atlas_w = grid * cell;
    let atlas_h = grid * cell;
    let total_px = (atlas_w * atlas_h) as usize;

    let mut albedo_rgba = vec![0u8; total_px * 4];
    let mut normal_rgba = vec![0u8; total_px * 4];
    let mut depth_rgba = vec![0u8; total_px * 4];
    let mut view_dirs = Vec::with_capacity((grid * grid) as usize);

    let c_sz = cell as usize;
    let mut z_min_buf = vec![f32::INFINITY; c_sz * c_sz];
    let mut z_max_buf = vec![f32::NEG_INFINITY; c_sz * c_sz];
    let mut alb_buf = vec![[0.0f32; 3]; c_sz * c_sz];
    let mut norm_buf = vec![Vec3::ZERO; c_sz * c_sz];
    let mut trans_buf = vec![0.0f32; c_sz * c_sz];
    let mut sky_buf = vec![0.0f32; c_sz * c_sz];
    let mut snow_buf = vec![0.0f32; c_sz * c_sz];
    let mut hit_buf = vec![false; c_sz * c_sz];

    for gy in 0..grid {
        let v_oct = if grid > 1 {
            gy as f32 / (grid - 1) as f32
        } else {
            0.5
        };
        for gx in 0..grid {
            let u_oct = if grid > 1 {
                gx as f32 / (grid - 1) as f32
            } else {
                0.5
            };
            let dir = hemi_octahedral_to_dir(u_oct, v_oct);
            view_dirs.push(dir);

            z_min_buf.fill(f32::INFINITY);
            z_max_buf.fill(f32::NEG_INFINITY);
            hit_buf.fill(false);

            let (right, up, fwd) = ortho_basis_for_dir(dir);
            let _ = (right, up, fwd); // basis used explicitly below via symmetric projection
            let eye = bounds_center + dir * (bounds_radius * 2.0);
            let up_ref = if dir.z.abs() > 0.985 { Vec3::Y } else { Vec3::Z };
            let view = Mat4::look_at_rh(eye, bounds_center, up_ref);
            let near_p = bounds_radius;
            let far_p = bounds_radius * 3.0;
            // Depth normalized across `[bounds_center - R, bounds_center + R]` along view ray:
            // view-space z of eye-facing side is `-R`, far side is `-3R`.
            let proj = Mat4::orthographic_rh(
                -bounds_radius,
                bounds_radius,
                -bounds_radius,
                bounds_radius,
                near_p,
                far_p,
            );
            let vp = proj * view;

            for prim in &mesh.primitives {
                let mat = &mesh.materials[prim.material_index];
                let tex_opt = mat.texture_index.and_then(|ti| mesh.textures.get(ti));
                let is_foliage = prim.is_foliage || matches!(mat.alpha_mode, AlphaMode::Mask { .. });
                let translucency = if is_foliage { 0.72f32 } else { 0.0f32 };

                for tri in prim.indices.chunks_exact(3) {
                    let v0 = &prim.vertices[tri[0] as usize];
                    let v1 = &prim.vertices[tri[1] as usize];
                    let v2 = &prim.vertices[tri[2] as usize];

                    let p0 = Vec3::from(v0.position);
                    let p1 = Vec3::from(v1.position);
                    let p2 = Vec3::from(v2.position);

                    let c0 = vp * Vec4::new(p0.x, p0.y, p0.z, 1.0);
                    let c1 = vp * Vec4::new(p1.x, p1.y, p1.z, 1.0);
                    let c2 = vp * Vec4::new(p2.x, p2.y, p2.z, 1.0);

                    let s0x = (c0.x * 0.5 + 0.5) * cell as f32;
                    let s0y = (0.5 - c0.y * 0.5) * cell as f32;
                    let s1x = (c1.x * 0.5 + 0.5) * cell as f32;
                    let s1y = (0.5 - c1.y * 0.5) * cell as f32;
                    let s2x = (c2.x * 0.5 + 0.5) * cell as f32;
                    let s2y = (0.5 - c2.y * 0.5) * cell as f32;

                    // Normalized depth along ray in [0..1] (0 = front face +R, 1 = back face -R)
                    let d0 = ((bounds_radius - (p0 - bounds_center).dot(dir)) / (2.0 * bounds_radius))
                        .clamp(0.0, 1.0);
                    let d1 = ((bounds_radius - (p1 - bounds_center).dot(dir)) / (2.0 * bounds_radius))
                        .clamp(0.0, 1.0);
                    let d2 = ((bounds_radius - (p2 - bounds_center).dot(dir)) / (2.0 * bounds_radius))
                        .clamp(0.0, 1.0);

                    let area = edge_fn(s0x, s0y, s1x, s1y, s2x, s2y);
                    if area.abs() < 1e-5 {
                        continue;
                    }
                    let inv_area = 1.0 / area;

                    let min_x = s0x.min(s1x).min(s2x).floor().max(0.0) as usize;
                    let max_x = s0x.max(s1x).max(s2x).ceil().min((cell - 1) as f32) as usize;
                    let min_y = s0y.min(s1y).min(s2y).floor().max(0.0) as usize;
                    let max_y = s0y.max(s1y).max(s2y).ceil().min((cell - 1) as f32) as usize;

                    let n0 = Vec3::from(v0.normal);
                    let n1 = Vec3::from(v1.normal);
                    let n2 = Vec3::from(v2.normal);

                    for py in min_y..=max_y {
                        let fy = py as f32 + 0.5;
                        for px in min_x..=max_x {
                            let fx = px as f32 + 0.5;
                            let w0 = edge_fn(s1x, s1y, s2x, s2y, fx, fy) * inv_area;
                            let w1 = edge_fn(s2x, s2y, s0x, s0y, fx, fy) * inv_area;
                            let w2 = 1.0 - w0 - w1;
                            if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                                continue;
                            }

                            let u_tex = v0.uv[0] * w0 + v1.uv[0] * w1 + v2.uv[0] * w2;
                            let v_tex = v0.uv[1] * w0 + v1.uv[1] * w1 + v2.uv[1] * w2;

                            let mut rgb = [
                                (v0.color[0] * w0 + v1.color[0] * w1 + v2.color[0] * w2)
                                    * mat.base_color[0],
                                (v0.color[1] * w0 + v1.color[1] * w1 + v2.color[1] * w2)
                                    * mat.base_color[1],
                                (v0.color[2] * w0 + v1.color[2] * w1 + v2.color[2] * w2)
                                    * mat.base_color[2],
                            ];
                            if let Some(tex) = tex_opt {
                                let tx = ((u_tex.rem_euclid(1.0) * (tex.width - 1) as f32) as usize)
                                    .min(tex.width as usize - 1);
                                let ty = ((v_tex.rem_euclid(1.0) * (tex.height - 1) as f32) as usize)
                                    .min(tex.height as usize - 1);
                                let ti = (ty * tex.width as usize + tx) * 4;
                                let alpha = tex.rgba[ti + 3] as f32 / 255.0;
                                if let AlphaMode::Mask { cutoff } = mat.alpha_mode {
                                    if alpha < cutoff {
                                        continue;
                                    }
                                }
                                rgb[0] *= srgb_to_linear(tex.rgba[ti]);
                                rgb[1] *= srgb_to_linear(tex.rgba[ti + 1]);
                                rgb[2] *= srgb_to_linear(tex.rgba[ti + 2]);
                            }

                            let z_ray = d0 * w0 + d1 * w1 + d2 * w2;
                            let idx = py * c_sz + px;
                            hit_buf[idx] = true;
                            if z_ray > z_max_buf[idx] {
                                z_max_buf[idx] = z_ray;
                            }
                            if z_ray < z_min_buf[idx] {
                                z_min_buf[idx] = z_ray;
                                alb_buf[idx] = rgb;
                                let mut n = (n0 * w0 + n1 * w1 + n2 * w2).normalize_or_zero();
                                if n.dot(dir) < 0.0 && is_foliage {
                                    n = -n;
                                }
                                norm_buf[idx] = n;
                                trans_buf[idx] = translucency;

                                let wp = p0 * w0 + p1 * w1 + p2 * w2;
                                let h01 = ((wp.z - aabb_min.z) / z_span).clamp(0.0, 1.0);
                                let radial = ((wp - bounds_center).length() / bounds_radius).clamp(0.0, 1.0);
                                sky_buf[idx] = (0.30 + 0.42 * h01 + 0.28 * radial).clamp(0.18, 1.0);
                                snow_buf[idx] = (n.z.max(0.0) * (0.35 + 0.65 * h01)).clamp(0.0, 1.0);
                            }
                        }
                    }
                }
            }

            // 1-pass silhouette color-bleed & depth dilation so grazing rays never hit black/zero depth
            let mut bleed_alb = alb_buf.clone();
            let mut bleed_norm = norm_buf.clone();
            let mut bleed_zmin = z_min_buf.clone();
            let mut bleed_zmax = z_max_buf.clone();
            for py in 0..c_sz {
                for px in 0..c_sz {
                    let idx = py * c_sz + px;
                    if hit_buf[idx] {
                        continue;
                    }
                    let mut sum_a = [0.0f32; 3];
                    let mut sum_n = Vec3::ZERO;
                    let mut min_d = f32::INFINITY;
                    let mut max_d = f32::NEG_INFINITY;
                    let mut cnt = 0.0f32;
                    for dy in -1isize..=1 {
                        for dx in -1isize..=1 {
                            let nx = px as isize + dx;
                            let ny = py as isize + dy;
                            if nx >= 0 && ny >= 0 && nx < c_sz as isize && ny < c_sz as isize {
                                let ni = ny as usize * c_sz + nx as usize;
                                if hit_buf[ni] {
                                    sum_a[0] += alb_buf[ni][0];
                                    sum_a[1] += alb_buf[ni][1];
                                    sum_a[2] += alb_buf[ni][2];
                                    sum_n += norm_buf[ni];
                                    min_d = min_d.min(z_min_buf[ni]);
                                    max_d = max_d.max(z_max_buf[ni]);
                                    cnt += 1.0;
                                }
                            }
                        }
                    }
                    if cnt > 0.0 {
                        bleed_alb[idx] = [sum_a[0] / cnt, sum_a[1] / cnt, sum_a[2] / cnt];
                        bleed_norm[idx] = sum_n.normalize_or_zero();
                        bleed_zmin[idx] = min_d;
                        bleed_zmax[idx] = max_d;
                    }
                }
            }

            // Blit cell into full atlas
            let ox = (gx * cell) as usize;
            let oy = (gy * cell) as usize;
            for py in 0..c_sz {
                for px in 0..c_sz {
                    let li = py * c_sz + px;
                    let ai = ((oy + py) * atlas_w as usize + (ox + px)) * 4;
                    let cov = if hit_buf[li] { 255u8 } else { 0u8 };
                    albedo_rgba[ai] = linear_to_srgb_u8(bleed_alb[li][0]);
                    albedo_rgba[ai + 1] = linear_to_srgb_u8(bleed_alb[li][1]);
                    albedo_rgba[ai + 2] = linear_to_srgb_u8(bleed_alb[li][2]);
                    albedo_rgba[ai + 3] = cov;

                    let n = bleed_norm[li].normalize_or_zero();
                    normal_rgba[ai] = ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    normal_rgba[ai + 1] = ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    normal_rgba[ai + 2] = ((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    normal_rgba[ai + 3] = (trans_buf[li].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;

                    let zm = if bleed_zmin[li].is_finite() {
                        bleed_zmin[li].clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let zx = if bleed_zmax[li].is_finite() {
                        bleed_zmax[li].clamp(zm, 1.0)
                    } else {
                        zm
                    };
                    depth_rgba[ai] = (zm * 255.0 + 0.5) as u8;
                    depth_rgba[ai + 1] = (zx * 255.0 + 0.5) as u8;
                    depth_rgba[ai + 2] = (sky_buf[li].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    depth_rgba[ai + 3] = (snow_buf[li].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            }
        }
    }

    SmartImposterBake {
        grid_side: grid,
        cell_px: cell,
        aabb_min,
        aabb_max,
        bounds_center,
        bounds_radius,
        clipped_vertices,
        albedo_cov: TextureImage {
            name: "smart_impostor_albedo_cov".to_string(),
            width: atlas_w,
            height: atlas_h,
            rgba: albedo_rgba,
        },
        normal_trans: TextureImage {
            name: "smart_impostor_normal_trans".to_string(),
            width: atlas_w,
            height: atlas_h,
            rgba: normal_rgba,
        },
        depth_thick_sky_snow: TextureImage {
            name: "smart_impostor_depth_thick_sky_snow".to_string(),
            width: atlas_w,
            height: atlas_h,
            rgba: depth_rgba,
        },
        view_dirs,
    }
}

/// Slab Ray-AABB intersection returning `Some((t_enter, t_exit))` with `t_exit >= max(t_enter, 0.0)`.
#[inline]
pub fn intersect_ray_aabb(ro: Vec3, rd: Vec3, bmin: Vec3, bmax: Vec3) -> Option<(f32, f32)> {
    let mut tmin = 0.0f32;
    let mut tmax = f32::INFINITY;
    for axis in 0..3 {
        let o = ro[axis];
        let d = rd[axis];
        if d.abs() < 1e-8 {
            if o < bmin[axis] || o > bmax[axis] {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (bmin[axis] - o) * inv;
            let mut t1 = (bmax[axis] - o) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
    }
    Some((tmin, tmax))
}

/// Reference SmartImposter 1-Box Depth-March Ray Intersector (exact CPU counterpart to WGSL/MSL/HLSL/GLSL):
/// 1. Intersect ray with tight off-center AABB `[t_enter, t_exit]`.
/// 2. Pick the hemi-octahedral view cell facing `-ray_dir`.
/// 3. March `steps` depth probes along the ray inside the box and test `[z_min, z_max]`.
pub fn raymarch_smart_impostor(
    bake: &SmartImposterBake,
    ray_origin: Vec3,
    ray_dir: Vec3,
    steps: u32,
) -> Option<SmartImposterHit> {
    let rd = ray_dir.normalize_or_zero();
    let (t_enter, t_exit) = intersect_ray_aabb(ray_origin, rd, bake.aabb_min, bake.aabb_max)?;
    if t_exit <= t_enter + 1e-5 {
        return None;
    }

    // Pick the hemi-octahedral frame facing the incoming ray (`-rd` clamped to upper hemisphere)
    let view_query = Vec3::new(-rd.x, -rd.y, (-rd.z).max(0.02)).normalize_or_zero();
    let [oct_u, oct_v] = dir_to_hemi_octahedral(view_query);
    let g_max = (bake.grid_side - 1) as f32;
    let gx = (oct_u * g_max).round().clamp(0.0, g_max) as u32;
    let gy = (oct_v * g_max).round().clamp(0.0, g_max) as u32;
    let v_dir = bake.view_dirs[(gy * bake.grid_side + gx) as usize];

    let up_ref = if v_dir.z.abs() > 0.985 { Vec3::Y } else { Vec3::Z };
    let right = up_ref.cross(v_dir).normalize_or_zero();
    let up = v_dir.cross(right).normalize_or_zero();

    let cell = bake.cell_px;
    let atlas_w = bake.albedo_cov.width as usize;
    let ox = (gx * cell) as usize;
    let oy = (gy * cell) as usize;
    let r = bake.bounds_radius;
    let n_steps = steps.clamp(12, 32);

    for s in 0..=n_steps {
        let frac = s as f32 / n_steps as f32;
        let t = t_enter + (t_exit - t_enter) * frac;
        let p = ray_origin + rd * t;
        let rel = p - bake.bounds_center;
        let u = (rel.dot(right) / r) * 0.5 + 0.5;
        let v = 0.5 - (rel.dot(up) / r) * 0.5;
        if u < 0.0 || u >= 1.0 || v < 0.0 || v >= 1.0 {
            continue;
        }
        let px = ((u * cell as f32) as usize).min(cell as usize - 1);
        let py = ((v * cell as f32) as usize).min(cell as usize - 1);
        let ai = ((oy + py) * atlas_w + (ox + px)) * 4;

        let cov = bake.albedo_cov.rgba[ai + 3];
        if cov < 110 {
            continue;
        }
        let z_sample = ((r - rel.dot(v_dir)) / (2.0 * r)).clamp(0.0, 1.0);
        let z_min = bake.depth_thick_sky_snow.rgba[ai] as f32 / 255.0;
        let z_max = bake.depth_thick_sky_snow.rgba[ai + 1] as f32 / 255.0;
        let tol = (0.75 / n_steps as f32).max(0.028);
        if z_sample + tol >= z_min && z_sample - tol <= z_max {
            let nx = bake.normal_trans.rgba[ai] as f32 / 255.0 * 2.0 - 1.0;
            let ny = bake.normal_trans.rgba[ai + 1] as f32 / 255.0 * 2.0 - 1.0;
            let nz = bake.normal_trans.rgba[ai + 2] as f32 / 255.0 * 2.0 - 1.0;
            return Some(SmartImposterHit {
                t,
                albedo_srgb: [
                    bake.albedo_cov.rgba[ai] as f32 / 255.0,
                    bake.albedo_cov.rgba[ai + 1] as f32 / 255.0,
                    bake.albedo_cov.rgba[ai + 2] as f32 / 255.0,
                ],
                normal: Vec3::new(nx, ny, nz).normalize_or_zero(),
                sky_vis: bake.depth_thick_sky_snow.rgba[ai + 2] as f32 / 255.0,
                translucency: bake.normal_trans.rgba[ai + 3] as f32 / 255.0,
                snow_mask: bake.depth_thick_sky_snow.rgba[ai + 3] as f32 / 255.0,
            });
        }
    }
    None
}

/// Shadow-ray marcher toward `sun_dir`: returns `0.0` (in leaf shadow) to `1.0` (unoccluded sunlit).
///
/// Reverses upward sun rays (`sun_dir.z > 0`) to enter from the sunward AABB face along `-sun_dir`
/// so the hemi-octahedral lookup samples the exact upper-hemisphere sun-elevation cell (true
/// sun-projected crown silhouette rather than horizon clamping).
#[inline]
pub fn march_smart_impostor_shadow(
    bake: &SmartImposterBake,
    origin: Vec3,
    sun_dir: Vec3,
    steps: u32,
) -> f32 {
    let sd = sun_dir.normalize_or_zero();
    let Some((t_enter, t_exit)) = intersect_ray_aabb(origin, sd, bake.aabb_min, bake.aabb_max) else {
        return 1.0;
    };
    if t_exit <= t_enter + 1e-4 {
        return 1.0;
    }
    if sd.z > 0.02 {
        // March from sunward exit face back toward `origin` so `-(-sd) = +sd` picks the true sun cell!
        let p_sun = origin + sd * (t_exit + 0.015);
        let max_d = (t_exit - t_enter) + 0.04;
        if let Some(hit) = raymarch_smart_impostor(bake, p_sun, -sd, steps) {
            if hit.t <= max_d {
                return 0.0;
            }
        }
        1.0
    } else if raymarch_smart_impostor(bake, origin, sd, steps).is_some() {
        0.0
    } else {
        1.0
    }
}

/// Verify silhouette IoU between the real `FloraMesh` and the 1-Box raymarched SmartImposter
/// from a canonical 3/4 side view (used in unit tests & manifest telemetry).
pub fn audit_smart_impostor_silhouette_iou(
    mesh: &FloraMesh,
    bake: &SmartImposterBake,
    probe_res: u32,
) -> f32 {
    let res = probe_res.clamp(32, 128);
    let view_dir = Vec3::new(0.65, -0.68, 0.34).normalize();
    let up_ref = Vec3::Z;
    let right = up_ref.cross(view_dir).normalize();
    let up = view_dir.cross(right).normalize();
    let r = bake.bounds_radius;
    let eye = bake.bounds_center + view_dir * (r * 3.0);

    // Rasterize ground-truth mesh silhouette from the exact same ortho camera
    let view = Mat4::look_at_rh(eye, bake.bounds_center, up_ref);
    let proj = Mat4::orthographic_rh(-r, r, -r, r, r, r * 5.0);
    let vp = proj * view;
    let n = (res * res) as usize;
    let mut gt_mask = vec![false; n];
    for prim in &mesh.primitives {
        let mat = &mesh.materials[prim.material_index];
        let tex_opt = mat.texture_index.and_then(|ti| mesh.textures.get(ti));
        for tri in prim.indices.chunks_exact(3) {
            let v0 = &prim.vertices[tri[0] as usize];
            let v1 = &prim.vertices[tri[1] as usize];
            let v2 = &prim.vertices[tri[2] as usize];
            let c0 = vp * Vec4::new(v0.position[0], v0.position[1], v0.position[2], 1.0);
            let c1 = vp * Vec4::new(v1.position[0], v1.position[1], v1.position[2], 1.0);
            let c2 = vp * Vec4::new(v2.position[0], v2.position[1], v2.position[2], 1.0);
            let s0x = (c0.x * 0.5 + 0.5) * res as f32;
            let s0y = (0.5 - c0.y * 0.5) * res as f32;
            let s1x = (c1.x * 0.5 + 0.5) * res as f32;
            let s1y = (0.5 - c1.y * 0.5) * res as f32;
            let s2x = (c2.x * 0.5 + 0.5) * res as f32;
            let s2y = (0.5 - c2.y * 0.5) * res as f32;
            let area = edge_fn(s0x, s0y, s1x, s1y, s2x, s2y);
            if area.abs() < 1e-5 {
                continue;
            }
            let inv_area = 1.0 / area;
            let min_x = s0x.min(s1x).min(s2x).floor().max(0.0) as usize;
            let max_x = s0x.max(s1x).max(s2x).ceil().min((res - 1) as f32) as usize;
            let min_y = s0y.min(s1y).min(s2y).floor().max(0.0) as usize;
            let max_y = s0y.max(s1y).max(s2y).ceil().min((res - 1) as f32) as usize;
            for py in min_y..=max_y {
                let fy = py as f32 + 0.5;
                for px in min_x..=max_x {
                    let fx = px as f32 + 0.5;
                    let w0 = edge_fn(s1x, s1y, s2x, s2y, fx, fy) * inv_area;
                    let w1 = edge_fn(s2x, s2y, s0x, s0y, fx, fy) * inv_area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                        continue;
                    }
                    if let Some(tex) = tex_opt {
                        if let AlphaMode::Mask { cutoff } = mat.alpha_mode {
                            let u = v0.uv[0] * w0 + v1.uv[0] * w1 + v2.uv[0] * w2;
                            let v = v0.uv[1] * w0 + v1.uv[1] * w1 + v2.uv[1] * w2;
                            let tx = ((u.rem_euclid(1.0) * (tex.width - 1) as f32) as usize)
                                .min(tex.width as usize - 1);
                            let ty = ((v.rem_euclid(1.0) * (tex.height - 1) as f32) as usize)
                                .min(tex.height as usize - 1);
                            if tex.rgba[(ty * tex.width as usize + tx) * 4 + 3] as f32 / 255.0
                                < cutoff
                            {
                                continue;
                            }
                        }
                    }
                    gt_mask[py * res as usize + px] = true;
                }
            }
        }
    }

    // Raymarch the 1-box SmartImposter from the exact same ortho camera
    let mut inter = 0usize;
    let mut union = 0usize;
    for py in 0..res as usize {
        let ny = 1.0 - (py as f32 + 0.5) / res as f32 * 2.0;
        for px in 0..res as usize {
            let nx = (px as f32 + 0.5) / res as f32 * 2.0 - 1.0;
            let ro = eye + right * (nx * r) + up * (ny * r);
            let imp_hit = raymarch_smart_impostor(bake, ro, -view_dir, 24).is_some();
            let gt_hit = gt_mask[py * res as usize + px];
            if imp_hit && gt_hit {
                inter += 1;
            }
            if imp_hit || gt_hit {
                union += 1;
            }
        }
    }
    if union == 0 {
        0.0
    } else {
        inter as f32 / union as f32
    }
}

/// Build a 12-triangle tight off-center AABB proxy mesh (single box stand-in for TLAS/glTF export).
pub fn build_smart_impostor_box_mesh(asset: &str, bake: &SmartImposterBake) -> FloraMesh {
    use rootcause_core::{MaterialSpec, MeshPrimitive, Vertex};
    let mut mesh = FloraMesh::new();
    mesh.materials.push(MaterialSpec {
        name: format!("{asset}_smart_aabb_mat"),
        base_color: [0.95, 0.78, 0.22, 1.0],
        roughness: 0.85,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });
    let mn = bake.aabb_min;
    let mx = bake.aabb_max;
    let faces: [([Vec3; 4], Vec3); 6] = [
        (
            [
                Vec3::new(mn.x, mn.y, mn.z),
                Vec3::new(mx.x, mn.y, mn.z),
                Vec3::new(mx.x, mn.y, mx.z),
                Vec3::new(mn.x, mn.y, mx.z),
            ],
            -Vec3::Y,
        ),
        (
            [
                Vec3::new(mx.x, mx.y, mn.z),
                Vec3::new(mn.x, mx.y, mn.z),
                Vec3::new(mn.x, mx.y, mx.z),
                Vec3::new(mx.x, mx.y, mx.z),
            ],
            Vec3::Y,
        ),
        (
            [
                Vec3::new(mn.x, mx.y, mn.z),
                Vec3::new(mn.x, mn.y, mn.z),
                Vec3::new(mn.x, mn.y, mx.z),
                Vec3::new(mn.x, mx.y, mx.z),
            ],
            -Vec3::X,
        ),
        (
            [
                Vec3::new(mx.x, mn.y, mn.z),
                Vec3::new(mx.x, mx.y, mn.z),
                Vec3::new(mx.x, mx.y, mx.z),
                Vec3::new(mx.x, mn.y, mx.z),
            ],
            Vec3::X,
        ),
        (
            [
                Vec3::new(mn.x, mn.y, mx.z),
                Vec3::new(mx.x, mn.y, mx.z),
                Vec3::new(mx.x, mx.y, mx.z),
                Vec3::new(mn.x, mx.y, mx.z),
            ],
            Vec3::Z,
        ),
        (
            [
                Vec3::new(mn.x, mx.y, mn.z),
                Vec3::new(mx.x, mx.y, mn.z),
                Vec3::new(mx.x, mn.y, mn.z),
                Vec3::new(mn.x, mn.y, mn.z),
            ],
            -Vec3::Z,
        ),
    ];
    let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut prim = MeshPrimitive::new(format!("{asset}_smart_aabb"), 0, false);
    for (quad, n) in faces {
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
    mesh.primitives.push(prim);
    mesh
}

/// Build the serializable `SmartImposterManifest` including hybrid mesh↔impostor handoff distances.
pub fn build_smart_impostor_manifest(
    asset: &str,
    bake: &SmartImposterBake,
    verified_silhouette_iou: f32,
) -> SmartImposterManifest {
    let r = bake.bounds_radius;
    SmartImposterManifest {
        schema: "rootcause.smart_impostor.v1".to_string(),
        asset: asset.to_string(),
        grid_side: bake.grid_side,
        cell_px: bake.cell_px,
        atlas_px: [bake.albedo_cov.width, bake.albedo_cov.height],
        aabb_min: bake.aabb_min.to_array(),
        aabb_max: bake.aabb_max.to_array(),
        pivot_offset: bake.bounds_center.to_array(),
        bounds_radius_m: r,
        mesh_to_impostor_m: (r * 7.5).clamp(28.0, 95.0),
        shadow_impostor_m: (r * 5.0).clamp(20.0, 70.0),
        clipped_vertices: bake.clipped_vertices,
        verified_silhouette_iou,
        files: SmartImposterFiles {
            albedo_cov: format!("{asset}_smart_albedo_cov.png"),
            normal_trans: format!("{asset}_smart_normal_trans.png"),
            depth_thick_sky_snow: format!("{asset}_smart_depth_thick_sky_snow.png"),
            proxy_box_glb: format!("{asset}_smart_aabb.glb"),
            shader_wgsl: "smart_impostor_rt.wgsl".to_string(),
            shader_msl: "smart_impostor_rt.metal".to_string(),
            shader_hlsl: "smart_impostor_rt.hlsl".to_string(),
            shader_glsl: "smart_impostor_rt.rchit.glsl".to_string(),
        },
    }
}
