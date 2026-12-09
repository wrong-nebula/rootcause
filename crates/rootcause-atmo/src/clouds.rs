//! Grassi Neural Volumetric Clouds (`13 -> 16 -> 16 -> 3`, 512 MACs) with 3D mip-pyramid
//! local neighborhood descriptors and a pure-Rust zero-GPU sky preview raymarcher.

use crate::neural_mlps::{build_grassi_cloud_mlp_512mac, CompactMlp};
use glam::Vec3;
use rootcause_core::fbm3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralCloudParams {
    /// Cloud sky coverage fraction (`0.15..0.90`, default `0.55`).
    pub coverage: f32,
    /// Sun elevation angle in degrees (`5..75`, default `26.0`).
    pub sun_elev_deg: f32,
    /// Sun azimuth angle in degrees (`0..360`, default `130.0`).
    pub sun_azimuth_deg: f32,
    pub seed: u64,
}

impl Default for NeuralCloudParams {
    fn default() -> Self {
        Self {
            coverage: 0.55,
            sun_elev_deg: 26.0,
            sun_azimuth_deg: 130.0,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloudFieldReport {
    pub grid_dims: [usize; 3],
    pub mip_levels: usize,
    pub mlp_macs: usize,
    pub mean_density: f32,
    pub cloud_coverage_pct: f32,
    pub sun_dir: [f32; 3],
}

/// 3D volumetric cloud density field + 4-level 3D mip pyramid + 512-MAC Grassi MLP.
#[derive(Debug, Clone)]
pub struct GeneratedNeuralClouds {
    pub dims: [usize; 3],
    /// Mip 0 (`32×32×16`) through mip 3 (`4×4×2`) for O(1) 12-tap neighborhood descriptor fetches.
    pub mips: Vec<([usize; 3], Vec<f32>)>,
    pub mlp: CompactMlp,
    pub sun_dir: Vec3,
    pub report: CloudFieldReport,
}

impl GeneratedNeuralClouds {
    /// Generate a deterministic volumetric cumulus field, 4-level 3D mip pyramid, and 512-MAC MLP.
    pub fn generate(params: &NeuralCloudParams) -> Self {
        let (nx, ny, nz) = (32usize, 32usize, 16usize);
        let mut mip0 = vec![0.0f32; nx * ny * nz];
        let cov = params.coverage.clamp(0.15, 0.90);

        let mut sum_d = 0.0f64;
        let mut occupied = 0usize;

        for z in 0..nz {
            let h_frac = (z as f32 + 0.5) / nz as f32;
            // Cumulus vertical height profile: crisp flat condensation base + billowy anvil/domes
            let base_ramp = (h_frac / 0.16).clamp(0.0, 1.0);
            let top_taper = ((1.0 - h_frac) / 0.34).clamp(0.0, 1.0).powf(0.8);
            let vert_env = base_ramp * top_taper;

            for y in 0..ny {
                let fy = y as f32 / ny as f32;
                for x in 0..nx {
                    let fx = x as f32 / nx as f32;
                    let p_macro = Vec3::new(fx * 3.2 + 1.2, fy * 3.2 - 0.8, h_frac * 1.4);
                    let macro_n = (fbm3(p_macro, 4, params.seed ^ 0xC10D) * 0.5 + 0.5).clamp(0.0, 1.0);
                    let p_billow = Vec3::new(fx * 7.5, fy * 7.5, h_frac * 4.2);
                    let billow = (1.0 - fbm3(p_billow, 3, params.seed ^ 0xB111).abs()).clamp(0.0, 1.0);

                    let raw = (macro_n * 0.78 + billow * 0.22) * vert_env;
                    let thresh = (0.82 - 0.44 * cov).clamp(0.32, 0.74);
                    let d = ((raw - thresh) / (1.0 - thresh).max(0.15))
                        .clamp(0.0, 1.0)
                        .powf(0.75);
                    let idx = (z * ny + y) * nx + x;
                    mip0[idx] = d;
                    sum_d += d as f64;
                    if d > 0.05 {
                        occupied += 1;
                    }
                }
            }
        }

        // Build 4-level 3D box-filtered mip pyramid for O(1) Grassi neighborhood descriptors
        let mut mips = vec![([nx, ny, nz], mip0)];
        for _lvl in 1..4 {
            let (prev_dims, prev_data) = mips.last().unwrap();
            let (px, py, pz) = (prev_dims[0], prev_dims[1], prev_dims[2]);
            let (cx, cy, cz) = ((px / 2).max(1), (py / 2).max(1), (pz / 2).max(1));
            let mut next = vec![0.0f32; cx * cy * cz];
            for z in 0..cz {
                for y in 0..cy {
                    for x in 0..cx {
                        let mut acc = 0.0f32;
                        for dz in 0..2 {
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    let sx = (x * 2 + dx).min(px - 1);
                                    let sy = (y * 2 + dy).min(py - 1);
                                    let sz = (z * 2 + dz).min(pz - 1);
                                    acc += prev_data[(sz * py + sy) * px + sx];
                                }
                            }
                        }
                        next[(z * cy + y) * cx + x] = acc * 0.125;
                    }
                }
            }
            mips.push(([cx, cy, cz], next));
        }

        let el = params.sun_elev_deg.clamp(5.0, 75.0).to_radians();
        let az = params.sun_azimuth_deg.to_radians();
        let sun_dir = Vec3::new(az.cos() * el.cos(), az.sin() * el.cos(), el.sin()).normalize();
        let mlp = build_grassi_cloud_mlp_512mac();

        let report = CloudFieldReport {
            grid_dims: [nx, ny, nz],
            mip_levels: mips.len(),
            mlp_macs: mlp.mac_count,
            mean_density: (sum_d / (nx * ny * nz) as f64) as f32,
            cloud_coverage_pct: (occupied as f32 / (nx * ny * nz) as f32) * 100.0,
            sun_dir: sun_dir.to_array(),
        };

        Self {
            dims: [nx, ny, nz],
            mips,
            mlp,
            sun_dir,
            report,
        }
    }

    /// Trilinear periodic-XY, clamped-Z sample from mip level `lvl`.
    #[inline]
    pub fn sample_mip(&self, uvw: Vec3, lvl: usize) -> f32 {
        let l = lvl.min(self.mips.len() - 1);
        let ([nx, ny, nz], ref data) = self.mips[l];
        if uvw.z < 0.0 || uvw.z > 1.0 {
            return 0.0;
        }
        let fx = uvw.x.rem_euclid(1.0) * nx as f32;
        let fy = uvw.y.rem_euclid(1.0) * ny as f32;
        let fz = uvw.z.clamp(0.0, 0.999) * (nz - 1) as f32;

        let x0 = (fx.floor() as usize) % nx;
        let y0 = (fy.floor() as usize) % ny;
        let z0 = (fz.floor() as usize).min(nz - 1);
        let x1 = (x0 + 1) % nx;
        let y1 = (y0 + 1) % ny;
        let z1 = (z0 + 1).min(nz - 1);
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();
        let tz = fz - fz.floor();

        let c = |x: usize, y: usize, z: usize| data[(z * ny + y) * nx + x];
        let c00 = c(x0, y0, z0) * (1.0 - tx) + c(x1, y0, z0) * tx;
        let c10 = c(x0, y1, z0) * (1.0 - tx) + c(x1, y1, z0) * tx;
        let c01 = c(x0, y0, z1) * (1.0 - tx) + c(x1, y0, z1) * tx;
        let c11 = c(x0, y1, z1) * (1.0 - tx) + c(x1, y1, z1) * tx;
        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;
        c0 * (1.0 - tz) + c1 * tz
    }

    /// Build the exact 13-float Grassi neighborhood descriptor via 12 O(1) mip-pyramid lookups.
    pub fn descriptor_13(&self, uvw: Vec3, view_dir: Vec3) -> [f32; 13] {
        let mut x = [0.0f32; 13];
        let sun_steps = [0.025f32, 0.05, 0.10, 0.18, 0.30, 0.48];
        let mips_idx = [0usize, 0, 1, 1, 2, 3];
        for s in 0..6 {
            let m = mips_idx[s];
            x[s] = self.sample_mip(uvw, m);
            let sun_uvw = uvw + self.sun_dir * sun_steps[s];
            x[6 + s] = self.sample_mip(sun_uvw, m);
        }
        x[12] = view_dir.dot(self.sun_dir).clamp(-1.0, 1.0);
        x
    }

    /// Render a zero-GPU raymarched Neural Volumetric Cloud sky dome preview (`width × height` RGBA).
    pub fn render_sky_preview_rgba(&self, width: u32, height: u32) -> Vec<u8> {
        let w = width.clamp(64, 512) as usize;
        let h = height.clamp(64, 512) as usize;
        let mut rgba = vec![0u8; w * h * 4];

        let sun_col = Vec3::new(1.35, 1.18, 0.96);
        let sky_col = Vec3::new(0.32, 0.54, 0.88);
        let ground_col = Vec3::new(0.42, 0.38, 0.34);

        // Perspective upward sky camera looking across the cloud deck toward the sun
        let cam_yaw = (self.sun_dir.y.atan2(self.sun_dir.x)) - 0.38;
        let fwd = Vec3::new(cam_yaw.cos() * 0.82, cam_yaw.sin() * 0.82, 0.57).normalize();
        let right = fwd.cross(Vec3::Z).normalize();
        let up = right.cross(fwd).normalize();

        for py in 0..h {
            let ndc_y = 1.0 - 2.0 * (py as f32 + 0.5) / h as f32;
            for px in 0..w {
                let ndc_x = 2.0 * (px as f32 + 0.5) / w as f32 - 1.0;
                let ray_dir = (fwd + right * (ndc_x * 0.95) + up * (ndc_y * 0.65)).normalize();

                // Deep alpine Rayleigh + Mie sky gradient
                let elev = ray_dir.z.clamp(0.0, 1.0);
                let mut bg = Vec3::new(0.56, 0.74, 0.94).lerp(Vec3::new(0.09, 0.26, 0.68), elev.powf(0.50));
                let cos_vs = ray_dir.dot(self.sun_dir).clamp(-1.0, 1.0);
                let sun_glow = cos_vs.max(0.0).powf(22.0) * 0.65 + cos_vs.max(0.0).powf(260.0) * 2.8;
                bg += Vec3::new(1.0, 0.92, 0.76) * sun_glow;

                if ray_dir.z > 0.04 {
                    // Raymarch cloud slab `z in [0.18, 0.58]` in normalized domain units
                    let t0 = 0.18 / ray_dir.z;
                    let t1 = 0.58 / ray_dir.z;
                    let steps = 28usize;
                    let dt = (t1 - t0) / steps as f32;
                    let mut trans = 1.0f32;
                    let mut light_acc = Vec3::ZERO;

                    for s in 0..steps {
                        if trans < 0.02 {
                            break;
                        }
                        let t = t0 + (s as f32 + 0.5) * dt;
                        let world_p = ray_dir * t;
                        let h_norm = ((world_p.z - 0.18) / 0.40).clamp(0.0, 1.0);
                        let uvw = Vec3::new(
                            world_p.x * 0.55 + 0.5,
                            world_p.y * 0.55 + 0.5,
                            h_norm,
                        );
                        let density = self.sample_mip(uvw, 0);
                        if density > 0.02 {
                            let desc = self.descriptor_13(uvw, ray_dir);
                            let scatter = self.mlp.eval(&desc);
                            // Modulate vertical sunlit top vs cool shadow underside
                            let top_light = 0.38 + 0.85 * h_norm;
                            let sample_light = sun_col * (scatter[0].clamp(0.0, 2.2) * top_light)
                                + sky_col * (scatter[1].clamp(0.0, 1.2) * (0.45 + 0.55 * h_norm))
                                + ground_col * (scatter[2].clamp(0.0, 0.8) * (1.0 - 0.6 * h_norm));
                            let alpha = 1.0 - (-density * dt * 8.5).exp();
                            light_acc += trans * alpha * sample_light;
                            trans *= 1.0 - alpha;
                        }
                    }
                    // Horizon aerial perspective blend
                    let fog = (1.0 - ((ray_dir.z - 0.04) / 0.20).clamp(0.0, 1.0)).powi(2);
                    let cloud_col = light_acc + trans * bg;
                    bg = cloud_col.lerp(bg, fog * 0.7);
                }

                // Filmic sRGB tonemap
                let o = (py * w + px) * 4;
                for c in 0..3 {
                    let v = bg[c].max(0.0);
                    let mapped = (v * (1.0 + v * 0.15)) / (1.0 + v * 0.92);
                    rgba[o + c] = (mapped.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
                }
                rgba[o + 3] = 255;
            }
        }
        rgba
    }
}
