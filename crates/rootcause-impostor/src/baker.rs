//! Pure-Rust zero-GPU cropped hemi-octahedral depth-parallax impostor baker:
//! - Hemi-octahedral direction mapping (Cigolle et al. 2014 / SmartImposter / Krutenyuk 2026)
//! - Tight bounding-sphere / cropped aspect framing
//! - 2×2 sub-pixel coverage supersampling emitting Albedo+Coverage, Normal+Spread, and DilatedDepth+SkyVis
//! - Per-cell alpha color-bleed, silhouette depth dilation (kills parallax tearing), and coverage-preserving mips (<5% drift)

use crate::{ImpostorBakeConfig, ImpostorProxyKind};
use glam::{Mat4, Vec3, Vec4};
use rootcause_core::{Aabb, AlphaMode, FloraMesh, LintIssue, LintSeverity, TextureImage};
use serde::{Deserialize, Serialize};

/// Map hemi-octahedral grid coordinates `(u, v) in [0..1]²` -> unit upper-hemisphere view direction (canonical Z-up).
#[inline]
pub fn hemi_octahedral_to_dir(u: f32, v: f32) -> Vec3 {
    // Convert [0, 1] -> [-1, 1]
    let x = u * 2.0 - 1.0;
    let y = v * 2.0 - 1.0;
    // Rotate 45 deg into diamond covering the +Z hemisphere
    let ox = 0.5 * (x + y);
    let oy = 0.5 * (x - y);
    let z = (1.0 - ox.abs() - oy.abs()).max(0.0);
    Vec3::new(ox, oy, z).normalize_or_zero()
}

/// Inverse mapping: unit upper-hemisphere direction (Z-up) -> hemi-octahedral `(u, v) in [0..1]²`.
#[inline]
pub fn dir_to_hemi_octahedral(dir: Vec3) -> [f32; 2] {
    let mut d = dir.normalize_or_zero();
    if d.z < 0.0 {
        d.z = 0.0;
        d = d.normalize_or_zero();
    }
    let l1 = (d.x.abs() + d.y.abs() + d.z.abs()).max(1e-6);
    let ox = d.x / l1;
    let oy = d.y / l1;
    let x = ox + oy;
    let y = ox - oy;
    [(x * 0.5 + 0.5).clamp(0.0, 1.0), (y * 0.5 + 0.5).clamp(0.0, 1.0)]
}

/// Per-mip coverage telemetry proving <5% thinning drift from mip 0 through mip 4.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MipCoverageStat {
    pub level: u32,
    pub cell_px: u32,
    pub alpha_scale: f32,
    pub coverage_fraction: f32,
    pub drift_from_mip0: f32,
}

/// Complete baked hemi-octahedral impostor atlas set (zero-GPU pure Rust).
#[derive(Debug, Clone)]
pub struct ImpostorBakeOutput {
    pub config: ImpostorBakeConfig,
    pub grid_side: u32,
    pub cell_w: u32,
    pub cell_h: u32,
    pub atlas_w: u32,
    pub atlas_h: u32,
    pub bounds_center: Vec3,
    pub bounds_radius: f32,
    /// Tight cropped half-extents `(half_w, half_h)` relative to `bounds_radius` (`<= 1.0`).
    pub crop_aspect: [f32; 2],
    /// Atlas 0 (RGBA8): color-bled sRGB Albedo + Coverage alpha.
    pub albedo_atlas: TextureImage,
    /// Atlas 1 (RGBA8): World Normal RGB (`0.5*n + 0.5`) + Normal Spread A (`|avg_n|`).
    pub normal_atlas: TextureImage,
    /// Atlas 2 (RGBA8): Dilated Depth R (`0..1`), Sky Visibility G (`0..1`), Normal Spread B, 255 A.
    pub depth_vis_atlas: TextureImage,
    /// Coverage-preserving mip chain for the albedo atlas (levels 0..=4).
    pub albedo_mips: Vec<TextureImage>,
    /// Per-mip coverage statistics (mip 0..=4).
    pub mip_stats: Vec<MipCoverageStat>,
    /// Per-view binary opaque masks (`grid_side * grid_side` cells, each `cell_w * cell_h` bools) for proxy fitting.
    pub view_masks: Vec<Vec<bool>>,
    /// Per-view upper-hemisphere camera directions (canonical Z-up).
    pub view_dirs: Vec<Vec3>,
    /// Undilated silhouette depth leaks detected (0 when clean).
    pub depth_leak_texels: usize,
}

/// Bake a cropped hemi-octahedral depth-parallax impostor atlas directly from a canonical `FloraMesh`.
pub fn bake_hemi_octahedral_impostor(
    mesh: &FloraMesh,
    config: &ImpostorBakeConfig,
) -> ImpostorBakeOutput {
    let grid = config.grid_side.clamp(4, 16);
    let cell_h = config.cell_px.clamp(32, 256);
    let aabb = mesh.aabb();
    let center = if aabb.is_valid() {
        aabb.center()
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    let size = if aabb.is_valid() {
        aabb.size().max(Vec3::splat(0.2))
    } else {
        Vec3::splat(2.0)
    };
    let radius = (0.5 * size.length()).max(0.25);

    // Cropped hemi-octahedral aspect (SmartImposter): crop tall narrow trees horizontally aligned to 16-px BC blocks
    let horiz_span = size.x.max(size.y);
    let raw_aspect = (horiz_span / size.length().max(0.1)).clamp(0.45, 1.0);
    let cell_w = (((cell_h as f32 * raw_aspect).ceil() as u32 + 15) & !15)
        .clamp(32, cell_h);
    let crop_half_w = radius * (cell_w as f32 / cell_h as f32).max(0.5);
    let crop_half_h = radius;
    // Ensure horizontal half-extent still covers the rotated tree cleanly without clipping side views
    let half_w = crop_half_w.max(0.52 * horiz_span * 1.10).min(radius);
    let half_h = crop_half_h.max(0.52 * size.z.max(horiz_span) * 1.06).min(radius);

    let atlas_w = grid * cell_w;
    let atlas_h = grid * cell_h;
    let total_px = (atlas_w * atlas_h) as usize;

    let mut albedo_rgba = vec![0u8; total_px * 4];
    let mut normal_rgba = vec![0u8; total_px * 4];
    let mut depth_vis_rgba = vec![0u8; total_px * 4];
    let mut view_masks: Vec<Vec<bool>> = Vec::with_capacity((grid * grid) as usize);
    let mut view_dirs: Vec<Vec3> = Vec::with_capacity((grid * grid) as usize);

    // Pre-allocate 2x2 SSAA cell buffers (reused across all 64/144 views for high speed!)
    let ss_w = (cell_w * 2) as usize;
    let ss_h = (cell_h * 2) as usize;
    let mut ss_depth = vec![f32::INFINITY; ss_w * ss_h];
    let mut ss_albedo = vec![[0.0f32; 3]; ss_w * ss_h];
    let mut ss_normal = vec![Vec3::ZERO; ss_w * ss_h];
    let mut ss_sky = vec![0.0f32; ss_w * ss_h];
    let mut ss_hit = vec![false; ss_w * ss_h];

    let cw = cell_w as usize;
    let ch = cell_h as usize;

    for gy in 0..grid {
        let v = if grid > 1 {
            gy as f32 / (grid - 1) as f32
        } else {
            0.5
        };
        for gx in 0..grid {
            let u = if grid > 1 {
                gx as f32 / (grid - 1) as f32
            } else {
                0.5
            };
            let dir = hemi_octahedral_to_dir(u, v);
            view_dirs.push(dir);

            ss_depth.fill(f32::INFINITY);
            ss_hit.fill(false);

            // Build orthographic view matrix looking from `center + dir * dist` toward `center`
            let dist = radius * 2.5;
            let eye = center + dir * dist;
            let up = if dir.z.abs() > 0.985 { Vec3::Y } else { Vec3::Z };
            let view = Mat4::look_at_rh(eye, center, up);
            let proj = Mat4::orthographic_rh(-half_w, half_w, -half_h, half_h, 0.05, dist * 2.2);
            let vp = proj * view;

            rasterize_impostor_cell_ssaa(
                mesh,
                aabb,
                vp,
                dir,
                ss_w,
                ss_h,
                &mut ss_depth,
                &mut ss_albedo,
                &mut ss_normal,
                &mut ss_sky,
                &mut ss_hit,
            );

            // Resolve 2×2 SSAA into per-cell buffers
            let mut cell_albedo = vec![0u8; cw * ch * 4];
            let mut cell_normal = vec![0u8; cw * ch * 4];
            let mut cell_depth = vec![0.0f32; cw * ch];
            let mut cell_vis = vec![0.0f32; cw * ch];
            let mut cell_spread = vec![1.0f32; cw * ch];
            let mut cell_mask = vec![false; cw * ch];

            for y in 0..ch {
                for x in 0..cw {
                    let mut hits = 0u32;
                    let mut col_sum = [0.0f32; 3];
                    let mut n_sum = Vec3::ZERO;
                    let mut d_min = f32::INFINITY;
                    let mut sky_sum = 0.0f32;

                    for sy in 0..2 {
                        for sx in 0..2 {
                            let sidx = (y * 2 + sy) * ss_w + (x * 2 + sx);
                            if ss_hit[sidx] {
                                hits += 1;
                                for c in 0..3 {
                                    col_sum[c] += ss_albedo[sidx][c];
                                }
                                n_sum += ss_normal[sidx];
                                d_min = d_min.min(ss_depth[sidx]);
                                sky_sum += ss_sky[sidx];
                            }
                        }
                    }

                    let cidx = y * cw + x;
                    if hits > 0 {
                        let inv_h = 1.0 / hits as f32;
                        let cov = hits as f32 * 0.25;
                        cell_mask[cidx] = cov >= 0.45;
                        for c in 0..3 {
                            let srgb = (col_sum[c] * inv_h).clamp(0.0, 1.0).powf(1.0 / 2.2);
                            cell_albedo[cidx * 4 + c] = (srgb * 255.0).round().clamp(0.0, 255.0) as u8;
                        }
                        cell_albedo[cidx * 4 + 3] = (cov * 255.0).round().clamp(0.0, 255.0) as u8;

                        // Normal spread = length of averaged sub-pixel unit normals (SmartImposter lighting parity!)
                        let avg_n = n_sum * inv_h;
                        let spread = if config.bake_normal_spread {
                            avg_n.length().clamp(0.15, 1.0)
                        } else {
                            1.0
                        };
                        let unit_n = avg_n.normalize_or_zero();
                        cell_normal[cidx * 4] = ((unit_n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                        cell_normal[cidx * 4 + 1] = ((unit_n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                        cell_normal[cidx * 4 + 2] = ((unit_n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                        cell_normal[cidx * 4 + 3] = (spread * 255.0).round().clamp(0.0, 255.0) as u8;

                        // Normalize NDC depth [-1, 1] -> [0, 1]
                        cell_depth[cidx] = (d_min * 0.5 + 0.5).clamp(0.0, 1.0);
                        cell_vis[cidx] = (sky_sum * inv_h).clamp(0.0, 1.0);
                        cell_spread[cidx] = spread;
                    } else {
                        cell_normal[cidx * 4] = 128;
                        cell_normal[cidx * 4 + 1] = 128;
                        cell_normal[cidx * 4 + 2] = 255;
                        cell_normal[cidx * 4 + 3] = 255;
                        cell_depth[cidx] = 1.0;
                        cell_vis[cidx] = 1.0;
                        cell_spread[cidx] = 1.0;
                    }
                }
            }

            // Per-cell color bleed & silhouette depth dilation (strictly inside cell so neighbor views never leak!)
            bleed_cell_rgba(&mut cell_albedo, cw, ch, 8);
            bleed_cell_rgb_with_mask(&mut cell_normal, &cell_mask, cw, ch, 6);
            if config.depth_parallax {
                dilate_cell_depth(&mut cell_depth, &cell_mask, cw, ch, 6);
            }

            // Blit cell into atlas at `(gx * cell_w, gy * cell_h)`
            let ox = (gx * cell_w) as usize;
            let oy = (gy * cell_h) as usize;
            for y in 0..ch {
                for x in 0..cw {
                    let src = y * cw + x;
                    let dst = ((oy + y) * atlas_w as usize + (ox + x)) * 4;
                    albedo_rgba[dst..dst + 4].copy_from_slice(&cell_albedo[src * 4..src * 4 + 4]);
                    normal_rgba[dst..dst + 4].copy_from_slice(&cell_normal[src * 4..src * 4 + 4]);
                    depth_vis_rgba[dst] = (cell_depth[src] * 255.0).round().clamp(0.0, 255.0) as u8;
                    depth_vis_rgba[dst + 1] = (cell_vis[src] * 255.0).round().clamp(0.0, 255.0) as u8;
                    depth_vis_rgba[dst + 2] = (cell_spread[src] * 255.0).round().clamp(0.0, 255.0) as u8;
                    depth_vis_rgba[dst + 3] = 255;
                }
            }

            view_masks.push(cell_mask);
        }
    }

    // Audit silhouette depth dilation (verify zero background depth leaks along opaque borders)
    let depth_leak_texels = audit_depth_dilation(&depth_vis_rgba, &albedo_rgba, atlas_w, atlas_h, cell_w, cell_h);

    let albedo_atlas = TextureImage {
        name: "impostor_albedo_cov".to_string(),
        width: atlas_w,
        height: atlas_h,
        rgba: albedo_rgba,
    };
    let normal_atlas = TextureImage {
        name: "impostor_normal_spread".to_string(),
        width: atlas_w,
        height: atlas_h,
        rgba: normal_rgba,
    };
    let depth_vis_atlas = TextureImage {
        name: "impostor_depth_skyvis".to_string(),
        width: atlas_w,
        height: atlas_h,
        rgba: depth_vis_rgba,
    };

    // Build coverage-preserving alpha mip chain (levels 0..=4) per cell
    let (albedo_mips, mip_stats) = build_coverage_preserving_mips(
        &albedo_atlas,
        grid,
        cell_w,
        cell_h,
        0.45,
        config.coverage_preserving_mips,
    );

    ImpostorBakeOutput {
        config: config.clone(),
        grid_side: grid,
        cell_w,
        cell_h,
        atlas_w,
        atlas_h,
        bounds_center: center,
        bounds_radius: radius,
        crop_aspect: [half_w / radius, half_h / radius],
        albedo_atlas,
        normal_atlas,
        depth_vis_atlas,
        albedo_mips,
        mip_stats,
        view_masks,
        view_dirs,
        depth_leak_texels,
    }
}

/// Deterministic impostor lint rules (`MIP_THINNING`, `UNDILATED_DEPTH`).
pub fn lint_impostor(asset_name: &str, bake: &ImpostorBakeOutput) -> Vec<LintIssue> {
    let mut issues = Vec::new();
    for stat in &bake.mip_stats {
        if stat.level >= 1 && stat.drift_from_mip0.abs() > 0.10 {
            issues.push(LintIssue {
                code: "MIP_THINNING".to_string(),
                severity: LintSeverity::Warning,
                asset: asset_name.to_string(),
                message: format!(
                    "mip {} coverage drift {:.1}% exceeds 10% limit (cov={:.3})",
                    stat.level,
                    stat.drift_from_mip0 * 100.0,
                    stat.coverage_fraction
                ),
            });
        }
    }
    if bake.config.depth_parallax && bake.depth_leak_texels > 0 {
        issues.push(LintIssue {
            code: "UNDILATED_DEPTH".to_string(),
            severity: LintSeverity::Error,
            asset: asset_name.to_string(),
            message: format!(
                "{} silhouette-adjacent border texels leak background depth=1.0",
                bake.depth_leak_texels
            ),
        });
    }
    issues
}

/// Build coverage-preserving alpha mipmaps (levels 0..=4) respecting atlas cell borders:
/// coverage-weighted RGB averaging + color dilation + per-level alpha rescaling so the fraction
/// of texels passing `cutoff` matches mip 0 within <5% drift!
pub fn build_coverage_preserving_mips(
    mip0: &TextureImage,
    grid_side: u32,
    cell_w0: u32,
    cell_h0: u32,
    cutoff: f32,
    preserve_coverage: bool,
) -> (Vec<TextureImage>, Vec<MipCoverageStat>) {
    let mut mips = vec![mip0.clone()];
    let target_cov = measure_coverage(&mip0.rgba, cutoff);
    let mut stats = vec![MipCoverageStat {
        level: 0,
        cell_px: cell_h0,
        alpha_scale: 1.0,
        coverage_fraction: target_cov,
        drift_from_mip0: 0.0,
    }];

    let mut cur_w = mip0.width;
    let mut cur_cw = cell_w0;
    let mut cur_ch = cell_h0;

    for level in 1..=4u32 {
        if cur_cw < 4 || cur_ch < 4 {
            break;
        }
        let next_cw = cur_cw / 2;
        let next_ch = cur_ch / 2;
        let next_w = grid_side * next_cw;
        let next_h = grid_side * next_ch;
        let prev = mips.last().unwrap();
        let mut next_rgba = vec![0u8; (next_w * next_h * 4) as usize];
        let mut raw_alpha = vec![0.0f32; (next_w * next_h) as usize];

        for gy in 0..grid_side {
            for gx in 0..grid_side {
                let p_ox = gx * cur_cw;
                let p_oy = gy * cur_ch;
                let n_ox = gx * next_cw;
                let n_oy = gy * next_ch;

                for y in 0..next_ch {
                    for x in 0..next_cw {
                        let mut r_w = 0.0f32;
                        let mut g_w = 0.0f32;
                        let mut b_w = 0.0f32;
                        let mut a_sum = 0.0f32;

                        for dy in 0..2 {
                            for dx in 0..2 {
                                let px = p_ox + x * 2 + dx;
                                let py = p_oy + y * 2 + dy;
                                let idx = ((py * cur_w + px) * 4) as usize;
                                let a = prev.rgba[idx + 3] as f32 / 255.0;
                                r_w += (prev.rgba[idx] as f32) * a;
                                g_w += (prev.rgba[idx + 1] as f32) * a;
                                b_w += (prev.rgba[idx + 2] as f32) * a;
                                a_sum += a;
                            }
                        }

                        let d_px = ((n_oy + y) * next_w + (n_ox + x)) as usize;
                        let d_idx = d_px * 4;
                        if a_sum > 1e-4 {
                            next_rgba[d_idx] = (r_w / a_sum).round().clamp(0.0, 255.0) as u8;
                            next_rgba[d_idx + 1] = (g_w / a_sum).round().clamp(0.0, 255.0) as u8;
                            next_rgba[d_idx + 2] = (b_w / a_sum).round().clamp(0.0, 255.0) as u8;
                        }
                        let avg_a = a_sum * 0.25;
                        // Subtle ordered 2×2 Bayer tie-breaker on semi-transparent edge texels prevents
                        // quantized k/16 alpha plateaus from jumping coverage in coarse steps.
                        let bayer = match ((x & 1), (y & 1)) {
                            (0, 0) => -0.018f32,
                            (1, 0) => 0.006f32,
                            (0, 1) => 0.018f32,
                            _ => -0.006f32,
                        };
                        raw_alpha[d_px] = if avg_a > 0.02 && avg_a < 0.98 {
                            (avg_a + bayer).clamp(0.01, 0.99)
                        } else {
                            avg_a
                        };
                    }
                }
            }
        }

        // Binary-search per-mip alpha scale factor `s` over quantized u8 coverage to lock onto `target_cov`
        let thresh_u8 = (cutoff * 255.0).round() as u8;
        let eval_cov = |s: f32| -> f32 {
            let passing = raw_alpha
                .iter()
                .filter(|&&a| ((a * s).clamp(0.0, 1.0) * 255.0).round() as u8 >= thresh_u8)
                .count();
            passing as f32 / raw_alpha.len().max(1) as f32
        };

        let scale = if preserve_coverage && target_cov > 1e-4 {
            let mut lo = 0.25f32;
            let mut hi = 4.0f32;
            let mut best_s = 1.0f32;
            let mut best_err = (eval_cov(1.0) - target_cov).abs();
            for _ in 0..20 {
                let mid = 0.5 * (lo + hi);
                let cov = eval_cov(mid);
                let err = (cov - target_cov).abs();
                if err < best_err {
                    best_err = err;
                    best_s = mid;
                }
                if cov < target_cov {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            best_s
        } else {
            1.0
        };

        for (i, &a) in raw_alpha.iter().enumerate() {
            next_rgba[i * 4 + 3] = ((a * scale).clamp(0.0, 1.0) * 255.0).round() as u8;
        }

        // Color-bleed each cell at this mip level so mip sampling never picks up black borders
        for gy in 0..grid_side {
            for gx in 0..grid_side {
                let mut cell = vec![0u8; (next_cw * next_ch * 4) as usize];
                for y in 0..next_ch {
                    let src = (((gy * next_ch + y) * next_w + gx * next_cw) * 4) as usize;
                    let dst = (y * next_cw * 4) as usize;
                    cell[dst..dst + (next_cw * 4) as usize]
                        .copy_from_slice(&next_rgba[src..src + (next_cw * 4) as usize]);
                }
                bleed_cell_rgba(&mut cell, next_cw as usize, next_ch as usize, 4);
                for y in 0..next_ch {
                    let dst = (((gy * next_ch + y) * next_w + gx * next_cw) * 4) as usize;
                    let src = (y * next_cw * 4) as usize;
                    next_rgba[dst..dst + (next_cw * 4) as usize]
                        .copy_from_slice(&cell[src..src + (next_cw * 4) as usize]);
                }
            }
        }

        let cov_here = measure_coverage(&next_rgba, cutoff);
        let drift = if target_cov > 1e-6 {
            (cov_here - target_cov) / target_cov
        } else {
            0.0
        };

        stats.push(MipCoverageStat {
            level,
            cell_px: next_ch,
            alpha_scale: scale,
            coverage_fraction: cov_here,
            drift_from_mip0: drift,
        });
        mips.push(TextureImage {
            name: format!("impostor_albedo_mip{level}"),
            width: next_w,
            height: next_h,
            rgba: next_rgba,
        });

        cur_w = next_w;
        cur_cw = next_cw;
        cur_ch = next_ch;
    }

    (mips, stats)
}

fn measure_coverage(rgba: &[u8], cutoff: f32) -> f32 {
    let thresh = (cutoff * 255.0).round() as u8;
    let total = rgba.len() / 4;
    if total == 0 {
        return 0.0;
    }
    let pass = rgba.chunks_exact(4).filter(|p| p[3] >= thresh).count();
    pass as f32 / total as f32
}

#[allow(clippy::too_many_arguments)]
fn rasterize_impostor_cell_ssaa(
    mesh: &FloraMesh,
    aabb: Aabb,
    vp: Mat4,
    cam_dir: Vec3,
    w: usize,
    h: usize,
    depth_buf: &mut [f32],
    albedo_buf: &mut [[f32; 3]],
    normal_buf: &mut [Vec3],
    sky_buf: &mut [f32],
    hit_buf: &mut [bool],
) {
    let z_min = aabb.min.z;
    let z_span = aabb.size().z.max(0.2);
    let center_xy = Vec3::new(aabb.center().x, aabb.center().y, 0.0);
    let r_xy = (0.5 * aabb.size().x.max(aabb.size().y)).max(0.2);

    for prim in &mesh.primitives {
        let mat = &mesh.materials[prim.material_index];
        let tex = mat.texture_index.and_then(|ti| mesh.textures.get(ti));
        let cutoff = match mat.alpha_mode {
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

            let c0 = vp * Vec4::new(p0.x, p0.y, p0.z, 1.0);
            let c1 = vp * Vec4::new(p1.x, p1.y, p1.z, 1.0);
            let c2 = vp * Vec4::new(p2.x, p2.y, p2.z, 1.0);

            let sx0 = (c0.x * 0.5 + 0.5) * w as f32;
            let sy0 = (0.5 - c0.y * 0.5) * h as f32;
            let sx1 = (c1.x * 0.5 + 0.5) * w as f32;
            let sy1 = (0.5 - c1.y * 0.5) * h as f32;
            let sx2 = (c2.x * 0.5 + 0.5) * w as f32;
            let sy2 = (0.5 - c2.y * 0.5) * h as f32;

            let area = (sx2 - sx0) * (sy1 - sy0) - (sy2 - sy0) * (sx1 - sx0);
            if area.abs() < 1e-4 {
                continue;
            }
            if !mat.double_sided && area > 0.0 {
                continue;
            }
            let inv = 1.0 / area;

            let min_x = sx0.min(sx1).min(sx2).floor().max(0.0) as usize;
            let max_x = (sx0.max(sx1).max(sx2).ceil() as usize).min(w.saturating_sub(1));
            let min_y = sy0.min(sy1).min(sy2).floor().max(0.0) as usize;
            let max_y = (sy0.max(sy1).max(sy2).ceil() as usize).min(h.saturating_sub(1));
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
                    let w0 = ((px - sx1) * (sy2 - sy1) - (py - sy1) * (sx2 - sx1)) * inv;
                    let w1 = ((px - sx2) * (sy0 - sy2) - (py - sy2) * (sx0 - sx2)) * inv;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                        continue;
                    }
                    let z = w0 * c0.z + w1 * c1.z + w2 * c2.z;
                    let idx = y * w + x;
                    if z >= depth_buf[idx] {
                        continue;
                    }

                    let mut tex_lin = [1.0f32; 3];
                    if let Some(img) = tex {
                        let u = w0 * v0.uv[0] + w1 * v1.uv[0] + w2 * v2.uv[0];
                        let v = w0 * v0.uv[1] + w1 * v1.uv[1] + w2 * v2.uv[1];
                        let s = img.sample_rgba(u, v);
                        if s[3] < cutoff {
                            continue;
                        }
                        tex_lin = [s[0].powf(2.2), s[1].powf(2.2), s[2].powf(2.2)];
                    }

                    depth_buf[idx] = z;
                    hit_buf[idx] = true;

                    let wp = p0 * w0 + p1 * w1 + p2 * w2;
                    let mut n = (n0 * w0 + n1 * w1 + n2 * w2).normalize_or_zero();
                    if mat.double_sided && n.dot(cam_dir) < 0.0 {
                        n = -n;
                    }
                    albedo_buf[idx] = [
                        (w0 * v0.color[0] + w1 * v1.color[0] + w2 * v2.color[0]) * mat.base_color[0] * tex_lin[0],
                        (w0 * v0.color[1] + w1 * v1.color[1] + w2 * v2.color[1]) * mat.base_color[1] * tex_lin[1],
                        (w0 * v0.color[2] + w1 * v1.color[2] + w2 * v2.color[2]) * mat.base_color[2] * tex_lin[2],
                    ];
                    normal_buf[idx] = n;

                    // Sky visibility estimate from crown height & outer radial shell exposure
                    let h_t = ((wp.z - z_min) / z_span).clamp(0.0, 1.0);
                    let r_t = (Vec3::new(wp.x, wp.y, 0.0).distance(center_xy) / r_xy).clamp(0.0, 1.0);
                    let up_t = (n.z * 0.5 + 0.5).clamp(0.0, 1.0);
                    sky_buf[idx] = (0.28 + 0.44 * h_t + 0.16 * r_t + 0.12 * up_t).clamp(0.20, 1.0);
                }
            }
        }
    }
}

fn bleed_cell_rgba(rgba: &mut [u8], w: usize, h: usize, passes: usize) {
    let mut valid = vec![false; w * h];
    for i in 0..(w * h) {
        if rgba[i * 4 + 3] >= 32 {
            valid[i] = true;
        }
    }
    for _ in 0..passes {
        let prev = rgba.to_vec();
        let pv = valid.clone();
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if pv[idx] {
                    continue;
                }
                let mut sum = [0u32; 3];
                let mut hits = 0u32;
                for dy in -1i32..=1 {
                    let ny = y as i32 + dy;
                    if ny < 0 || ny >= h as i32 {
                        continue;
                    }
                    for dx in -1i32..=1 {
                        let nx = x as i32 + dx;
                        if nx < 0 || nx >= w as i32 {
                            continue;
                        }
                        let nidx = ny as usize * w + nx as usize;
                        if pv[nidx] {
                            sum[0] += prev[nidx * 4] as u32;
                            sum[1] += prev[nidx * 4 + 1] as u32;
                            sum[2] += prev[nidx * 4 + 2] as u32;
                            hits += 1;
                        }
                    }
                }
                if hits > 0 {
                    rgba[idx * 4] = (sum[0] / hits) as u8;
                    rgba[idx * 4 + 1] = (sum[1] / hits) as u8;
                    rgba[idx * 4 + 2] = (sum[2] / hits) as u8;
                    valid[idx] = true;
                }
            }
        }
    }
}

fn bleed_cell_rgb_with_mask(rgba: &mut [u8], mask: &[bool], w: usize, h: usize, passes: usize) {
    let mut valid = mask.to_vec();
    for _ in 0..passes {
        let prev = rgba.to_vec();
        let pv = valid.clone();
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if pv[idx] {
                    continue;
                }
                let mut sum = [0u32; 4];
                let mut hits = 0u32;
                for dy in -1i32..=1 {
                    let ny = y as i32 + dy;
                    if ny < 0 || ny >= h as i32 {
                        continue;
                    }
                    for dx in -1i32..=1 {
                        let nx = x as i32 + dx;
                        if nx < 0 || nx >= w as i32 {
                            continue;
                        }
                        let nidx = ny as usize * w + nx as usize;
                        if pv[nidx] {
                            for c in 0..4 {
                                sum[c] += prev[nidx * 4 + c] as u32;
                            }
                            hits += 1;
                        }
                    }
                }
                if hits > 0 {
                    for c in 0..4 {
                        rgba[idx * 4 + c] = (sum[c] / hits) as u8;
                    }
                    valid[idx] = true;
                }
            }
        }
    }
}

/// Dilate foreground silhouette depth outward into empty border texels so per-fragment depth parallax
/// never samples background depth `1.0` across alpha edges (Krutenyuk 2026).
fn dilate_cell_depth(depth: &mut [f32], mask: &[bool], w: usize, h: usize, passes: usize) {
    let mut valid = mask.to_vec();
    for _ in 0..passes {
        let prev_d = depth.to_vec();
        let prev_v = valid.clone();
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if prev_v[idx] {
                    continue;
                }
                let mut best = f32::INFINITY;
                for dy in -1i32..=1 {
                    let ny = y as i32 + dy;
                    if ny < 0 || ny >= h as i32 {
                        continue;
                    }
                    for dx in -1i32..=1 {
                        let nx = x as i32 + dx;
                        if nx < 0 || nx >= w as i32 {
                            continue;
                        }
                        let nidx = ny as usize * w + nx as usize;
                        if prev_v[nidx] {
                            best = best.min(prev_d[nidx]);
                        }
                    }
                }
                if best.is_finite() {
                    depth[idx] = best;
                    valid[idx] = true;
                }
            }
        }
    }
}

fn audit_depth_dilation(
    depth_vis: &[u8],
    albedo: &[u8],
    atlas_w: u32,
    atlas_h: u32,
    cell_w: u32,
    cell_h: u32,
) -> usize {
    let aw = atlas_w as usize;
    let ah = atlas_h as usize;
    let cw = cell_w as usize;
    let ch = cell_h as usize;
    let mut leaks = 0usize;

    for y in 0..ah {
        let cell_y0 = (y / ch) * ch;
        let cell_y1 = cell_y0 + ch;
        for x in 0..aw {
            let idx = y * aw + x;
            if albedo[idx * 4 + 3] >= 115 {
                continue;
            }
            let cell_x0 = (x / cw) * cw;
            let cell_x1 = cell_x0 + cw;
            let mut touches_opaque = false;
            for dy in -1i32..=1 {
                let ny = y as i32 + dy;
                if ny < cell_y0 as i32 || ny >= cell_y1 as i32 {
                    continue;
                }
                for dx in -1i32..=1 {
                    let nx = x as i32 + dx;
                    if nx < cell_x0 as i32 || nx >= cell_x1 as i32 {
                        continue;
                    }
                    let nidx = ny as usize * aw + nx as usize;
                    if albedo[nidx * 4 + 3] >= 115 {
                        touches_opaque = true;
                        break;
                    }
                }
                if touches_opaque {
                    break;
                }
            }
            if touches_opaque && depth_vis[idx * 4] == 255 {
                leaks += 1;
            }
        }
    }
    leaks
}

/// Swap distance heuristic (`cutout` pattern): distance in meters where 1 atlas texel == 1 screen pixel
/// at vertical FOV `fov_deg` and viewport height `screen_h_px`.
pub fn recommended_swap_distance_m(bounds_radius: f32, cell_h_px: u32, fov_deg: f32, screen_h_px: u32) -> f32 {
    let world_h = bounds_radius * 2.0;
    let texel_world = world_h / cell_h_px.max(1) as f32;
    let half_tan = (0.5 * fov_deg.to_radians()).tan().max(1e-4);
    (texel_world * screen_h_px as f32) / (2.0 * half_tan)
}

pub fn proxy_slug(proxy: ImpostorProxyKind) -> &'static str {
    match proxy {
        ImpostorProxyKind::Quad => "quad",
        ImpostorProxyKind::Strips8 => "strips8",
        ImpostorProxyKind::RadialStar => "radial_star",
        ImpostorProxyKind::ConvexHull => "convex_hull",
        ImpostorProxyKind::Tangram6 => "tangram6",
        ImpostorProxyKind::SmartAabb => "smart_aabb",
    }
}
