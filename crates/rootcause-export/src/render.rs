//! Pure-Rust zero-GPU 4-view (`quad`) studio PNG preview renderer (Forma-style):
//! - Top-Left:  `FRONT` orthographic elevation (-Y -> +Y)
//! - Top-Right: `RIGHT` orthographic elevation (+X -> -X)
//! - Bot-Left:  `3/4 HERO` perspective turntable (38 deg az, 19 deg elev) with soft ground shadow
//! - Bot-Right: `TOP` orthographic plan view (+Z -> -Z)
//!
//! Supports Z-buffered barycentric triangle rasterization, alpha-cutout RGBA texture sampling,
//! two-sided foliage normal flip, backlit foliage translucency, and crisp 5x7 HUD labels.

use crate::png::encode_rgb_png;
use glam::{Mat4, Vec3, Vec4};
use rootcause_core::{Aabb, AlphaMode, FloraMesh};

/// Render a 2×2 studio quad contact sheet PNG (`size_px × size_px`, default `1024`).
pub fn render_quad_studio_png(mesh: &FloraMesh, footer_label: &str, size_px: u32) -> Vec<u8> {
    let size = size_px.clamp(256, 2048) & !1; // ensure even
    let half = (size / 2) as usize;
    let w = size as usize;
    let h = size as usize;
    let mut rgb = vec![0u8; w * h * 3];

    let aabb = mesh.aabb();
    let center = if aabb.is_valid() {
        aabb.center()
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    let span = if aabb.is_valid() {
        aabb.size().max(Vec3::splat(0.02))
    } else {
        Vec3::splat(2.0)
    };
    let radius = (0.5 * span.length()).max(0.02);

    // 4 studio viewports: (tile_x, tile_y, label, Camera)
    let views = [
        (0, 0, "FRONT", Camera::ortho_front(aabb, center, span)),
        (1, 0, "RIGHT", Camera::ortho_right(aabb, center, span)),
        (0, 1, "3/4 HERO", Camera::persp_hero(aabb, center, radius)),
        (1, 1, "TOP", Camera::ortho_top(aabb, center, span)),
    ];

    for (tx, ty, label, cam) in views {
        let ox = tx * half;
        let oy = ty * half;
        render_viewport(&mut rgb, w, ox, oy, half, half, mesh, aabb, &cam);
        draw_tag(&mut rgb, w, h, ox + 10, oy + 10, label);
    }

    // Crisp 1px charcoal viewport dividers
    for x in 0..w {
        set_px(&mut rgb, w, h, x, half, [118, 126, 134]);
    }
    for y in 0..h {
        set_px(&mut rgb, w, h, half, y, [118, 126, 134]);
    }

    if !footer_label.is_empty() {
        draw_tag(&mut rgb, w, h, 10, h.saturating_sub(24), footer_label);
    }

    encode_rgb_png(size, size, &rgb)
}

/// Render a 4×2 (8-frame) studio wind contact sheet PNG with a locked shared camera
/// computed from the union AABB across all frames so gust sway and petiole flutter read clearly.
pub fn render_wind_contact_sheet_png(
    frames: &[(f32, f32, FloraMesh)], // (time_s, gust_mps, deformed_mesh)
    footer_label: &str,
    cell_px: u32,
) -> Vec<u8> {
    let cell = cell_px.clamp(160, 512) as usize;
    let cols = 4usize;
    let rows = 2usize;
    let w = cell * cols;
    let h = cell * rows;
    let mut rgb = vec![0u8; w * h * 3];

    let mut union_bb = Aabb::empty();
    for (_, _, m) in frames {
        let bb = m.aabb();
        if bb.is_valid() {
            union_bb.expand(bb.min);
            union_bb.expand(bb.max);
        }
    }
    let center = if union_bb.is_valid() {
        union_bb.center()
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    let span = if union_bb.is_valid() {
        union_bb.size().max(Vec3::splat(0.1))
    } else {
        Vec3::splat(2.0)
    };
    // Locked orthographic front-elevation camera so horizontal wind sway (+X) is unmistakably clear!
    let cam = Camera::ortho_front(union_bb, center, span);

    for slot in 0..8usize {
        let tx = slot % cols;
        let ty = slot / cols;
        let ox = tx * cell;
        let oy = ty * cell;
        if let Some((t_s, gust_mps, mesh)) = frames.get(slot) {
            render_viewport(&mut rgb, w, ox, oy, cell, cell, mesh, union_bb, &cam);
            let tag = format!("F{} T={:.1}S {:.1}M/S", slot, t_s, gust_mps);
            draw_tag(&mut rgb, w, h, ox + 8, oy + 8, &tag);
        }
    }

    // Crisp grid dividers
    for c in 1..cols {
        let x = c * cell;
        for y in 0..h {
            set_px(&mut rgb, w, h, x, y, [118, 126, 134]);
        }
    }
    for r in 1..rows {
        let y = r * cell;
        for x in 0..w {
            set_px(&mut rgb, w, h, x, y, [118, 126, 134]);
        }
    }

    if !footer_label.is_empty() {
        draw_tag(&mut rgb, w, h, 8, h.saturating_sub(24), footer_label);
    }

    encode_rgb_png(w as u32, h as u32, &rgb)
}

/// Render a single oblique perspective studio panel as RGBA bytes (used by terrain & geology diagnostic sheets).
pub fn render_single_view_rgba(
    mesh: &FloraMesh,
    width: u32,
    height: u32,
    az_deg: f32,
    elev_deg: f32,
) -> Vec<u8> {
    let w = width.clamp(64, 1024) as usize;
    let h = height.clamp(64, 1024) as usize;
    let mut rgb = vec![0u8; w * h * 3];
    let aabb = mesh.aabb();
    let center = if aabb.is_valid() {
        aabb.center()
    } else {
        Vec3::ZERO
    };
    let span = if aabb.is_valid() {
        aabb.size().max(Vec3::splat(0.05))
    } else {
        Vec3::splat(2.0)
    };
    let radius = (0.5 * span.length()).max(0.05);
    let az = az_deg.to_radians();
    let el = elev_deg.to_radians();
    let dist = radius * 1.75;
    let eye = center
        + Vec3::new(
            az.cos() * el.cos() * dist,
            az.sin() * el.cos() * dist,
            el.sin() * dist,
        );
    let view = Mat4::look_at_rh(eye, center, Vec3::Z);
    let aspect = w as f32 / h as f32;
    let proj = Mat4::perspective_rh(
        38.0f32.to_radians(),
        aspect,
        (dist * 0.01).max(0.01),
        dist * 6.0,
    );
    let cam = Camera {
        eye,
        view_proj: proj * view,
        is_ortho: false,
        view_dir: (center - eye).normalize_or_zero(),
        draw_ground_disc: false,
    };
    render_viewport(&mut rgb, w, 0, 0, w, h, mesh, aabb, &cam);
    let mut rgba = Vec::with_capacity(w * h * 4);
    for px in rgb.chunks_exact(3) {
        rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    rgba
}

struct Camera {
    eye: Vec3,
    view_proj: Mat4,
    is_ortho: bool,
    view_dir: Vec3,
    draw_ground_disc: bool,
}

impl Camera {
    fn ortho_front(_aabb: Aabb, center: Vec3, span: Vec3) -> Self {
        let extent = span.x.max(span.z) * 0.60;
        let dist = span.y + extent * 2.5 + 0.05;
        let eye = Vec3::new(center.x, center.y - dist, center.z);
        let view = Mat4::look_at_rh(eye, center, Vec3::Z);
        let proj = Mat4::orthographic_rh(-extent, extent, -extent, extent, (dist * 0.01).max(0.002), dist * 3.0);
        Self {
            eye,
            view_proj: proj * view,
            is_ortho: true,
            view_dir: Vec3::Y,
            draw_ground_disc: true,
        }
    }

    fn ortho_right(_aabb: Aabb, center: Vec3, span: Vec3) -> Self {
        let extent = span.y.max(span.z) * 0.60;
        let dist = span.x + extent * 2.5 + 0.05;
        let eye = Vec3::new(center.x + dist, center.y, center.z);
        let view = Mat4::look_at_rh(eye, center, Vec3::Z);
        let proj = Mat4::orthographic_rh(-extent, extent, -extent, extent, (dist * 0.01).max(0.002), dist * 3.0);
        Self {
            eye,
            view_proj: proj * view,
            is_ortho: true,
            view_dir: -Vec3::X,
            draw_ground_disc: true,
        }
    }

    fn ortho_top(_aabb: Aabb, center: Vec3, span: Vec3) -> Self {
        let extent = span.x.max(span.y) * 0.60;
        let dist = span.z + extent * 2.5 + 0.05;
        let eye = Vec3::new(center.x, center.y, center.z + dist);
        let view = Mat4::look_at_rh(eye, center, Vec3::Y);
        let proj = Mat4::orthographic_rh(-extent, extent, -extent, extent, (dist * 0.01).max(0.002), dist * 3.0);
        Self {
            eye,
            view_proj: proj * view,
            is_ortho: true,
            view_dir: -Vec3::Z,
            draw_ground_disc: false,
        }
    }

    fn persp_hero(_aabb: Aabb, center: Vec3, radius: f32) -> Self {
        let fov = 34.0f32.to_radians();
        let dist = (radius / (0.5 * fov).sin()) * 1.12;
        let az = (-128.0f32).to_radians();
        let elev = 22.0f32.to_radians();
        let dir = Vec3::new(
            az.cos() * elev.cos(),
            az.sin() * elev.cos(),
            elev.sin(),
        );
        let target = center - Vec3::new(0.0, 0.0, radius * 0.04);
        let eye = target + dir * dist;
        let view = Mat4::look_at_rh(eye, target, Vec3::Z);
        let proj = Mat4::perspective_rh(fov, 1.0, (dist * 0.02).max(0.002), dist * 4.0);
        Self {
            eye,
            view_proj: proj * view,
            is_ortho: false,
            view_dir: (target - eye).normalize_or_zero(),
            draw_ground_disc: true,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_viewport(
    rgb: &mut [u8],
    full_w: usize,
    ox: usize,
    oy: usize,
    vw: usize,
    vh: usize,
    mesh: &FloraMesh,
    aabb: Aabb,
    cam: &Camera,
) {
    // 1. Clean studio backdrop gradient (#ECEFF2 top -> #D3DBE2 bottom)
    for y in 0..vh {
        let t = y as f32 / (vh.saturating_sub(1).max(1)) as f32;
        let r = (236.0 + (208.0 - 236.0) * t) as u8;
        let g = (240.0 + (216.0 - 240.0) * t) as u8;
        let b = (244.0 + (224.0 - 244.0) * t) as u8;
        let row_start = ((oy + y) * full_w + ox) * 3;
        for x in 0..vw {
            let p = row_start + x * 3;
            rgb[p] = r;
            rgb[p + 1] = g;
            rgb[p + 2] = b;
        }
    }

    let mut depth_buf = vec![f32::INFINITY; vw * vh];

    // 2. Soft grounding shadow ellipse on z = 0 plane (does not write hard depth so root buttresses win)
    if cam.draw_ground_disc && aabb.is_valid() {
        let shadow_r = (aabb.size().x.max(aabb.size().y) * 0.36).max(0.02);
        let cx = 0.5 * (aabb.min.x + aabb.max.x);
        let cy = 0.5 * (aabb.min.y + aabb.max.y);
        let ground_z = aabb.min.z.min(0.0) - shadow_r * 0.04;
        let segs = 28usize;
        let c_world = Vec3::new(cx, cy, ground_z);
        for k in 0..segs {
            let a0 = (k as f32 / segs as f32) * std::f32::consts::TAU;
            let a1 = ((k + 1) as f32 / segs as f32) * std::f32::consts::TAU;
            let p1 = Vec3::new(cx + a0.cos() * shadow_r, cy + a0.sin() * shadow_r, ground_z);
            let p2 = Vec3::new(cx + a1.cos() * shadow_r, cy + a1.sin() * shadow_r, ground_z);
            rasterize_shadow_tri(rgb, full_w, ox, oy, vw, vh, cam, c_world, p1, p2);
        }
    }

    let sun_dir = Vec3::new(0.54, -0.58, 0.74).normalize();
    let z_min = aabb.min.z.min(0.0);
    let z_span = aabb.size().z.max(0.5);

    // 3. Rasterize every primitive
    for prim in &mesh.primitives {
        let mat = &mesh.materials[prim.material_index];
        let tex = mat.texture_index.and_then(|ti| mesh.textures.get(ti));
        let alpha_cutoff = match mat.alpha_mode {
            AlphaMode::Opaque => 0.0,
            AlphaMode::Mask { cutoff } => cutoff,
        };

        for tri in prim.indices.chunks_exact(3) {
            let v0 = &prim.vertices[tri[0] as usize];
            let v1 = &prim.vertices[tri[1] as usize];
            let v2 = &prim.vertices[tri[2] as usize];

            let p0 = Vec3::from_array(v0.position);
            let p1 = Vec3::from_array(v1.position);
            let p2 = Vec3::from_array(v2.position);

            let c0 = cam.view_proj * Vec4::new(p0.x, p0.y, p0.z, 1.0);
            let c1 = cam.view_proj * Vec4::new(p1.x, p1.y, p1.z, 1.0);
            let c2 = cam.view_proj * Vec4::new(p2.x, p2.y, p2.z, 1.0);

            if c0.w <= 1e-4 || c1.w <= 1e-4 || c2.w <= 1e-4 {
                continue;
            }
            let inv_w0 = 1.0 / c0.w;
            let inv_w1 = 1.0 / c1.w;
            let inv_w2 = 1.0 / c2.w;

            let ndc0 = Vec3::new(c0.x * inv_w0, c0.y * inv_w0, c0.z * inv_w0);
            let ndc1 = Vec3::new(c1.x * inv_w1, c1.y * inv_w1, c1.z * inv_w1);
            let ndc2 = Vec3::new(c2.x * inv_w2, c2.y * inv_w2, c2.z * inv_w2);

            let sx0 = (ndc0.x * 0.5 + 0.5) * vw as f32;
            let sy0 = (0.5 - ndc0.y * 0.5) * vh as f32;
            let sx1 = (ndc1.x * 0.5 + 0.5) * vw as f32;
            let sy1 = (0.5 - ndc1.y * 0.5) * vh as f32;
            let sx2 = (ndc2.x * 0.5 + 0.5) * vw as f32;
            let sy2 = (0.5 - ndc2.y * 0.5) * vh as f32;

            let area = edge_fn(sx0, sy0, sx1, sy1, sx2, sy2);
            if area.abs() < 1e-4 {
                continue;
            }
            // Backface cull opaque single-sided meshes:
            // With Y-down screen coords and edge_fn = (c-a)×(b-a), CCW front-facing triangles have `area > 0`.
            if !mat.double_sided && area < 0.0 {
                continue;
            }
            let inv_area = 1.0 / area;

            let min_x = sx0.min(sx1).min(sx2).floor().max(0.0) as usize;
            let max_x = (sx0.max(sx1).max(sx2).ceil() as usize).min(vw.saturating_sub(1));
            let min_y = sy0.min(sy1).min(sy2).floor().max(0.0) as usize;
            let max_y = (sy0.max(sy1).max(sy2).ceil() as usize).min(vh.saturating_sub(1));
            if min_x > max_x || min_y > max_y {
                continue;
            }

            let n0 = Vec3::from_array(v0.normal);
            let n1 = Vec3::from_array(v1.normal);
            let n2 = Vec3::from_array(v2.normal);

            for y in min_y..=max_y {
                let py = y as f32 + 0.5;
                for x in min_x..=max_x {
                    let px = x as f32 + 0.5;
                    let w0 = edge_fn(sx1, sy1, sx2, sy2, px, py) * inv_area;
                    let w1 = edge_fn(sx2, sy2, sx0, sy0, px, py) * inv_area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                        continue;
                    }

                    let z = w0 * ndc0.z + w1 * ndc1.z + w2 * ndc2.z;
                    if z < -1.0 || z > 1.0 {
                        continue;
                    }
                    let d_idx = y * vw + x;
                    if z >= depth_buf[d_idx] {
                        continue;
                    }

                    // Perspective-correct interpolation weights
                    let (b0, b1, b2) = if cam.is_ortho {
                        (w0, w1, w2)
                    } else {
                        let pw0 = w0 * inv_w0;
                        let pw1 = w1 * inv_w1;
                        let pw2 = w2 * inv_w2;
                        let sum = (pw0 + pw1 + pw2).max(1e-8);
                        (pw0 / sum, pw1 / sum, pw2 / sum)
                    };

                    // Sample procedural RGBA texture if present
                    let mut tex_lin = [1.0f32; 3];
                    if let Some(img) = tex {
                        let u = b0 * v0.uv[0] + b1 * v1.uv[0] + b2 * v2.uv[0];
                        let v = b0 * v0.uv[1] + b1 * v1.uv[1] + b2 * v2.uv[1];
                        let s = img.sample_rgba(u, v);
                        if s[3] < alpha_cutoff {
                            continue;
                        }
                        // Decode sRGB texture -> linear
                        tex_lin = [s[0].powf(2.2), s[1].powf(2.2), s[2].powf(2.2)];
                    }

                    depth_buf[d_idx] = z;

                    let world_p = p0 * b0 + p1 * b1 + p2 * b2;
                    let mut n = (n0 * b0 + n1 * b1 + n2 * b2).normalize_or_zero();
                    let to_cam = if cam.is_ortho {
                        -cam.view_dir
                    } else {
                        (cam.eye - world_p).normalize_or_zero()
                    };
                    if mat.double_sided && n.dot(to_cam) < 0.0 {
                        n = -n;
                    }

                    // Combine linear vertex color * material base_color * decoded texture
                    let vc = [
                        (b0 * v0.color[0] + b1 * v1.color[0] + b2 * v2.color[0]) * mat.base_color[0] * tex_lin[0],
                        (b0 * v0.color[1] + b1 * v1.color[1] + b2 * v2.color[1]) * mat.base_color[1] * tex_lin[1],
                        (b0 * v0.color[2] + b1 * v1.color[2] + b2 * v2.color[2]) * mat.base_color[2] * tex_lin[2],
                    ];

                    // Botanical studio lighting: warm sun key + cool sky hemisphere + foliage SSS translucency + height AO
                    let ndl = n.dot(sun_dir);
                    let diff = if prim.is_foliage {
                        (ndl * 0.65 + 0.35).clamp(0.0, 1.0)
                    } else {
                        ndl.max(0.0)
                    };
                    let trans = if prim.is_foliage {
                        (-ndl).max(0.0) * 0.34
                    } else {
                        0.0
                    };
                    let sky_t = (n.z * 0.5 + 0.5).clamp(0.0, 1.0);
                    let height_ao = (0.72 + 0.28 * ((world_p.z - z_min) / z_span).clamp(0.0, 1.0)).clamp(0.68, 1.0);

                    let light_r = (0.20 + 0.22 * sky_t + 1.18 * diff + 0.42 * trans) * height_ao;
                    let light_g = (0.21 + 0.26 * sky_t + 1.13 * diff + 0.48 * trans) * height_ao;
                    let light_b = (0.19 + 0.34 * sky_t + 1.00 * diff + 0.22 * trans) * height_ao;

                    let lr = tonemap_srgb(vc[0] * light_r);
                    let lg = tonemap_srgb(vc[1] * light_g);
                    let lb = tonemap_srgb(vc[2] * light_b);

                    let out_idx = ((oy + y) * full_w + (ox + x)) * 3;
                    rgb[out_idx] = lr;
                    rgb[out_idx + 1] = lg;
                    rgb[out_idx + 2] = lb;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_shadow_tri(
    rgb: &mut [u8],
    full_w: usize,
    ox: usize,
    oy: usize,
    vw: usize,
    vh: usize,
    cam: &Camera,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
) {
    let c0 = cam.view_proj * Vec4::new(p0.x, p0.y, p0.z, 1.0);
    let c1 = cam.view_proj * Vec4::new(p1.x, p1.y, p1.z, 1.0);
    let c2 = cam.view_proj * Vec4::new(p2.x, p2.y, p2.z, 1.0);
    if c0.w <= 1e-4 || c1.w <= 1e-4 || c2.w <= 1e-4 {
        return;
    }
    let sx0 = (c0.x / c0.w * 0.5 + 0.5) * vw as f32;
    let sy0 = (0.5 - c0.y / c0.w * 0.5) * vh as f32;
    let sx1 = (c1.x / c1.w * 0.5 + 0.5) * vw as f32;
    let sy1 = (0.5 - c1.y / c1.w * 0.5) * vh as f32;
    let sx2 = (c2.x / c2.w * 0.5 + 0.5) * vw as f32;
    let sy2 = (0.5 - c2.y / c2.w * 0.5) * vh as f32;

    let area = edge_fn(sx0, sy0, sx1, sy1, sx2, sy2);
    if area.abs() < 1e-4 {
        return;
    }
    let inv_area = 1.0 / area;
    let min_x = sx0.min(sx1).min(sx2).floor().max(0.0) as usize;
    let max_x = (sx0.max(sx1).max(sx2).ceil() as usize).min(vw.saturating_sub(1));
    let min_y = sy0.min(sy1).min(sy2).floor().max(0.0) as usize;
    let max_y = (sy0.max(sy1).max(sy2).ceil() as usize).min(vh.saturating_sub(1));
    if min_x > max_x || min_y > max_y {
        return;
    }

    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let w0 = edge_fn(sx1, sy1, sx2, sy2, px, py) * inv_area;
            let w1 = edge_fn(sx2, sy2, sx0, sy0, px, py) * inv_area;
            let w2 = 1.0 - w0 - w1;
            if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                continue;
            }
            // Radial falloff from center vertex p0 (w0 = 1 at center, 0 at perimeter)
            let darken = 1.0 - 0.14 * w0 * w0;
            let idx = ((oy + y) * full_w + (ox + x)) * 3;
            rgb[idx] = (rgb[idx] as f32 * darken) as u8;
            rgb[idx + 1] = (rgb[idx + 1] as f32 * darken) as u8;
            rgb[idx + 2] = (rgb[idx + 2] as f32 * darken) as u8;
        }
    }
}

#[inline]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32) -> f32 {
    (cx - ax) * (by - ay) - (cy - ay) * (bx - ax)
}

#[inline]
fn tonemap_srgb(x: f32) -> u8 {
    let x = x.max(0.0);
    // Gentle Reinhard/filmic shoulder preserving crisp botanical saturation
    let mapped = (x * (1.0 + x * 0.18)) / (1.0 + x * 0.88);
    let srgb = mapped.clamp(0.0, 1.0).powf(1.0 / 2.2);
    (srgb * 255.0).round().clamp(0.0, 255.0) as u8
}

#[inline]
fn set_px(rgb: &mut [u8], w: usize, h: usize, x: usize, y: usize, col: [u8; 3]) {
    if x < w && y < h {
        let idx = (y * w + x) * 3;
        rgb[idx] = col[0];
        rgb[idx + 1] = col[1];
        rgb[idx + 2] = col[2];
    }
}

/// Draw a dark semi-transparent studio HUD tag with crisp 5×7 uppercase bitmap text.
fn draw_tag(rgb: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, text: &str) {
    let pad_x = 6usize;
    let pad_y = 4usize;
    let box_w = text.len() * 6 + pad_x * 2;
    let box_h = 7 + pad_y * 2;

    for dy in 0..box_h {
        let y = y0 + dy;
        if y >= h {
            break;
        }
        for dx in 0..box_w {
            let x = x0 + dx;
            if x >= w {
                break;
            }
            let idx = (y * w + x) * 3;
            rgb[idx] = ((rgb[idx] as u16 * 3 + 34 * 7) / 10) as u8;
            rgb[idx + 1] = ((rgb[idx + 1] as u16 * 3 + 40 * 7) / 10) as u8;
            rgb[idx + 2] = ((rgb[idx + 2] as u16 * 3 + 46 * 7) / 10) as u8;
        }
    }

    for (ci, ch) in text.chars().enumerate() {
        let glyph = glyph_5x7(ch.to_ascii_uppercase());
        let gx = x0 + pad_x + ci * 6;
        let gy = y0 + pad_y;
        for (row, &bits) in glyph.iter().enumerate() {
            for col in 0..5 {
                if (bits >> (4 - col)) & 1 != 0 {
                    set_px(rgb, w, h, gx + col, gy + row, [242, 245, 248]);
                }
            }
        }
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        _ => [0x00; 7],
    }
}
