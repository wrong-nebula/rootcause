//! Grassi Neural Volumetric Clouds (`13 -> 16 -> 16 -> 3`, 512 MACs) with 3D mip-pyramid
//! local neighborhood descriptors, exact Step-3 physical raymarcher ground-truth evaluation,
//! and a pure-Rust zero-GPU physical sky preview raymarcher.

use crate::atmosphere::{henyey_greenstein, ray_sphere, sky_state, EARTH_RADIUS_KM, SkyState};
use crate::neural_mlps::{build_grassi_cloud_mlp_512mac, CompactMlp};
use crate::weather::{
    aces_filmic, diffuse_transmission, worley3_billow, AMBIENT_MS, CLOUD_DIFFUSE_G, CLOUD_G_BACK,
    CLOUD_G_FORWARD, CLOUD_LOBE_BLEND, CLOUD_MS_EXTINCTION, CLOUD_MS_PHASE, CLOUD_MS_SCATTERING,
    CLOUD_OCTAVES, CLOUD_SHADOW_TAPS,
};
use glam::Vec3;
use rootcause_core::fbm3;
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

/// Physical horizontal period (km) of the periodic 3D volumetric cloud tile.
pub const CLOUD_TILE_KM: f32 = 6.0;
/// Physical base altitude (km) of the cumulus layer.
pub const CLOUD_BASE_KM: f32 = 1.6;
/// Physical vertical thickness (km) of the cumulus layer.
pub const CLOUD_THICK_KM: f32 = 1.4;
/// Peak cloud extinction coefficient `sigma_t` per km (matches `WeatherPreset::Fair` cumulus).
pub const CLOUD_SIGMA_T_PER_KM: f32 = 32.0;

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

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
    /// Mip 0 (`48×48×24`) through mip 3 (`6×6×3`) for O(1) 12-tap neighborhood descriptor fetches.
    pub mips: Vec<([usize; 3], Vec<f32>)>,
    pub mlp: CompactMlp,
    pub sun_dir: Vec3,
    pub sun_elev_deg: f32,
    pub sun_azimuth_deg: f32,
    pub report: CloudFieldReport,
}

impl GeneratedNeuralClouds {
    /// Generate a deterministic billowing cumulus field, 4-level 3D mip pyramid, and 512-MAC MLP.
    pub fn generate(params: &NeuralCloudParams) -> Self {
        let (nx, ny, nz) = (48usize, 48usize, 24usize);
        let mut mip0 = vec![0.0f32; nx * ny * nz];
        let cov = params.coverage.clamp(0.15, 0.90);

        let mut sum_d = 0.0f64;
        let mut occupied = 0usize;

        // Coverage threshold calibrated so distinct cumulus clouds separate cleanly from blue sky
        // instead of producing a uniform haze across the dome.
        let base_thresh = (0.76 - 0.42 * cov).clamp(0.32, 0.72);

        for z in 0..nz {
            let h_frac = (z as f32 + 0.5) / nz as f32;
            // Crisp flat condensation base + convective dome taper aloft
            let base_ramp = smoothstep(0.0, 0.12, h_frac);
            let top_raise = smoothstep(0.28, 1.0, h_frac) * (1.0 - base_thresh) * 0.88;
            let thr = base_thresh + top_raise;

            for y in 0..ny {
                let fy = y as f32 / ny as f32;
                for x in 0..nx {
                    let fx = x as f32 / nx as f32;
                    // Domain-warped periodic macro cumulus clusters + cauliflower Worley billows
                    let p = Vec3::new(fx * 2.6, fy * 2.6, h_frac * 1.15);
                    let warp = Vec3::new(
                        fbm3(p * 0.8 + Vec3::new(1.7, 3.1, 0.4), 2, params.seed ^ 0xC401),
                        fbm3(p * 0.8 + Vec3::new(5.2, -1.9, 2.3), 2, params.seed ^ 0xC402),
                        0.0,
                    ) * 0.42;
                    let pw = p + warp;
                    let macro_n = (0.5 + 0.5 * fbm3(pw, 3, params.seed ^ 0xC10D)).clamp(0.0, 1.0);
                    let lobes = worley3_billow(pw * 1.9, params.seed ^ 0xB111).clamp(0.0, 1.0);
                    let shape = macro_n * 0.60 + lobes * 0.40;

                    let mut d = ((shape - thr) / ((1.0 - thr) * 0.34).max(0.04)).clamp(0.0, 1.0)
                        * base_ramp;
                    if d > 0.0 {
                        let fine = worley3_billow(
                            Vec3::new(fx * 7.2, fy * 7.2, h_frac * 3.8) + Vec3::splat(2.1),
                            params.seed ^ 0xC30D,
                        );
                        let erode = (1.0 - fine) * 0.42;
                        d = ((d - erode) / (1.0 - erode).max(0.1)).clamp(0.0, 1.0);
                    }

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
            let (prev_dims, prev_data) = mips.last().expect("mip pyramid non-empty");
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

        let sun_elev_deg = params.sun_elev_deg.clamp(-6.0, 75.0);
        let sun_azimuth_deg = params.sun_azimuth_deg;
        let el = sun_elev_deg.to_radians();
        let az = sun_azimuth_deg.to_radians();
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
            sun_elev_deg,
            sun_azimuth_deg,
            report,
        }
    }

    /// Convert a physical displacement in kilometres into periodic-XY / normalized-Z `uvw` delta.
    #[inline]
    pub fn km_to_uvw_delta(delta_km: Vec3) -> Vec3 {
        Vec3::new(
            delta_km.x / CLOUD_TILE_KM,
            delta_km.y / CLOUD_TILE_KM,
            delta_km.z / CLOUD_THICK_KM,
        )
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

    /// Build the exact 13-float Grassi neighborhood descriptor via 12 O(1) mip-pyramid lookups:
    /// - `x[0..6]`: 6 upward-cone mip-pyramid densities at fixed physical heights
    ///   `[0.0, 0.06, 0.16, 0.34, 0.62, 1.00] km` (mips `0..3`), encoding both `tau_up` and height
    /// - `x[6..12]`: 6 sun-directed mip-pyramid densities at fixed physical distances
    ///   `[0.04, 0.11, 0.24, 0.48, 0.90, 1.65] km` along `+sun_dir`, making `tau_sun` invariant
    ///   to solar elevation
    /// - `x[12]`: `cos(view_dir, sun_dir)` phase angle in `[-1, 1]`
    pub fn descriptor_13(&self, uvw: Vec3, view_dir: Vec3) -> [f32; 13] {
        let mut x = [0.0f32; 13];
        const UP_KM: [f32; 6] = [0.0, 0.06, 0.16, 0.34, 0.62, 1.00];
        const SUN_KM: [f32; 6] = [0.04, 0.11, 0.24, 0.48, 0.90, 1.65];
        const MIPS_IDX: [usize; 6] = [0, 0, 1, 1, 2, 3];

        for s in 0..6 {
            let m = MIPS_IDX[s];
            let up_uvw = uvw + Self::km_to_uvw_delta(Vec3::new(0.0, 0.0, UP_KM[s]));
            x[s] = self.sample_mip(up_uvw, m);
            let sun_uvw = uvw + Self::km_to_uvw_delta(self.sun_dir * SUN_KM[s]);
            x[6 + s] = self.sample_mip(sun_uvw, m);
        }
        x[12] = view_dir.dot(self.sun_dir).clamp(-1.0, 1.0);
        x
    }

    /// Evaluate the exact Step-3 physical cloud lighting transfer `[sun_multi_scatter, sky_ambient,
    /// ground_bounce]` at `uvw` for `view_dir`, matching `weather.rs::march_clouds`:
    /// - 8-tap Beer–Lambert sun shadow march (`CLOUD_SHADOW_TAPS`)
    /// - 4-octave Wrenninge multiple scattering with dual-lobe Henyey–Greenstein phase
    /// - 3-tap far-side two-stream deep diffuse field (`g = 0.85`)
    /// - 4-tap fanned upper-hemisphere `tau_up` cone for sky ambient diffuse transmission
    /// - Ground-bounce height view factor `0.5 * (1 - 0.5 * h)`
    #[must_use]
    pub fn eval_step3_ground_truth(&self, uvw: Vec3, view_dir: Vec3) -> [f32; 3] {
        let sun = self.sun_dir;
        let h = uvw.z.clamp(0.0, 1.0);
        let light_len_km = (CLOUD_THICK_KM / sun.z.max(0.35)).min(CLOUD_THICK_KM * 3.0);

        // 1. 8-tap Beer-Lambert optical depth toward the sun
        let mut tau = 0.0f32;
        let mut prev = 0.0f32;
        for f in CLOUD_SHADOW_TAPS {
            let dist_km = f * light_len_km;
            let q = uvw + Self::km_to_uvw_delta(sun * dist_km);
            let dens = self.sample_mip(q, 0);
            tau += dens * CLOUD_SIGMA_T_PER_KM * (dist_km - prev);
            prev = dist_km;
        }

        // 2. 4-octave Wrenninge multiple scattering with dual-lobe HG phase
        let cos_t = view_dir.dot(sun).clamp(-1.0, 1.0);
        let mut s_sun = 0.0f32;
        let (mut a, mut b, mut c_p) = (1.0f32, 1.0f32, 1.0f32);
        for _ in 0..CLOUD_OCTAVES {
            let ph = CLOUD_LOBE_BLEND * henyey_greenstein(cos_t, CLOUD_G_FORWARD * c_p)
                + (1.0 - CLOUD_LOBE_BLEND) * henyey_greenstein(cos_t, CLOUD_G_BACK * c_p);
            s_sun += b * (-a * tau).exp() * ph;
            a *= CLOUD_MS_EXTINCTION;
            b *= CLOUD_MS_SCATTERING;
            c_p *= CLOUD_MS_PHASE;
        }

        // 3. 3-tap far-side march for two-stream deep diffuse field along the solar beam
        let to_edge_km = if sun.z > 1e-3 {
            (h * CLOUD_THICK_KM) / sun.z
        } else if sun.z < -1e-3 {
            ((1.0 - h) * CLOUD_THICK_KM) / -sun.z
        } else {
            light_len_km
        };
        let far_len_km = to_edge_km.clamp(0.0, light_len_km);
        let mut tau_far = 0.0f32;
        for f in [0.15f32, 0.45, 0.8] {
            let q = uvw - Self::km_to_uvw_delta(sun * (f * far_len_km));
            tau_far += self.sample_mip(q, 0) * CLOUD_SIGMA_T_PER_KM * (far_len_km / 3.0);
        }
        let k = 0.75 * (1.0 - CLOUD_DIFFUSE_G);
        let tau_tot = tau + tau_far;
        let field = (0.5 + k * tau_far) / (1.0 + k * tau_tot);
        let diffuse =
            field * (1.0 - (-2.0 * (1.0 - CLOUD_DIFFUSE_G) * tau_tot).exp()) / PI;
        let sun_transfer = (s_sun + diffuse).max(0.0);

        // 4. 4-tap fanned upper-hemisphere cone for sky ambient diffuse transmission
        let up_len_km = (1.0 - h) * CLOUD_THICK_KM;
        const UP_CONE: [(f32, f32, f32); 4] = [
            (0.0, 0.0, 0.14),
            (0.20, 0.14, 0.34),
            (-0.22, 0.16, 0.58),
            (0.04, -0.24, 0.86),
        ];
        let mut tau_up = 0.0f32;
        for (ox, oy, f) in UP_CONE {
            let q = uvw
                + Self::km_to_uvw_delta(Vec3::new(ox * up_len_km, oy * up_len_km, f * up_len_km));
            tau_up += self.sample_mip(q, 0) * CLOUD_SIGMA_T_PER_KM * (0.25 * up_len_km);
        }
        let sky_transfer = AMBIENT_MS * diffuse_transmission(tau_up);

        // 5. Ground-bounce view factor
        let ground_transfer = 0.5 * (1.0 - 0.5 * h);

        [sun_transfer, sky_transfer, ground_transfer]
    }

    /// Render a zero-GPU raymarched Neural Volumetric Cloud sky dome preview (`width × height` RGBA)
    /// composited over the Hillaire 2020 physical atmosphere LUTs and ACES filmic tonemapper.
    pub fn render_sky_preview_rgba(&self, width: u32, height: u32) -> Vec<u8> {
        self.render_sky_preview_mode(width, height, false)
    }

    /// Render the exact same camera using the Step-3 physical raymarcher ground truth for A/B audits.
    pub fn render_ground_truth_preview_rgba(&self, width: u32, height: u32) -> Vec<u8> {
        self.render_sky_preview_mode(width, height, true)
    }

    fn render_sky_preview_mode(&self, width: u32, height: u32, use_ground_truth: bool) -> Vec<u8> {
        let w = width.clamp(64, 512) as usize;
        let h = height.clamp(64, 512) as usize;
        let mut rgba = vec![0u8; w * h * 4];

        let sky = sky_state(1.0, self.sun_elev_deg, self.sun_azimuth_deg);
        let ro = SkyState::view_origin();
        let sun_light = sky.sun_transmittance_view;
        let amb_up = sky.mean_sky_radiance_up;
        let e_ground = sun_light * self.sun_dir.z.max(0.0) * 0.7 + sky.sky_irradiance_view;
        let amb_ground = e_ground * (sky.luts.params.ground_albedo / PI);
        let exposure = 4.2f32;

        // Perspective upward sky camera framing sunlit cumulus & solar aureole
        let cam_yaw = self.sun_dir.y.atan2(self.sun_dir.x) - 0.34;
        let fwd = Vec3::new(cam_yaw.cos() * 0.88, cam_yaw.sin() * 0.88, 0.475).normalize();
        let right = fwd.cross(Vec3::Z).normalize();
        let up = right.cross(fwd).normalize();

        let r_base = EARTH_RADIUS_KM + CLOUD_BASE_KM;
        let r_top = r_base + CLOUD_THICK_KM;
        const MAX_PATH_KM: f32 = 30.0;

        for py in 0..h {
            let ndc_y = 1.0 - 2.0 * (py as f32 + 0.5) / h as f32;
            for px in 0..w {
                let ndc_x = 2.0 * (px as f32 + 0.5) / w as f32 - 1.0;
                let ray_dir = (fwd + right * (ndc_x * 0.92) + up * (ndc_y * 0.62)).normalize();

                let mut rad = sky.sky_view_radiance(ray_dir);
                let cos_vs = ray_dir.dot(self.sun_dir).clamp(-1.0, 1.0);
                let ang = cos_vs.acos();
                let glare = 2.0 * (-ang / 0.045).exp()
                    + 0.05 / (1.0 + (ang / 0.12) * (ang / 0.12));

                let mut cloud_trans = 1.0f32;
                if ray_dir.z > 0.02 {
                    if let (Some((_, t0)), Some((_, t1_raw))) =
                        (ray_sphere(ro, ray_dir, r_base), ray_sphere(ro, ray_dir, r_top))
                    {
                        let t1 = t1_raw.min(t0 + MAX_PATH_KM);
                        if t1 > t0 {
                            let steps = 56usize;
                            let dt_km = (t1 - t0) / steps as f32;
                            let jitter = (px as f32 * 0.754_877 + py as f32 * 0.569_840).fract();
                            let mut trans = 1.0f32;
                            let mut scat = Vec3::ZERO;
                            let mut depth_acc = 0.0f32;
                            let mut w_acc = 0.0f32;

                            for s in 0..steps {
                                if trans < 0.015 {
                                    break;
                                }
                                let t = t0 + (s as f32 + jitter) * dt_km;
                                let p = ro + ray_dir * t;
                                let alt_km = p.length() - EARTH_RADIUS_KM;
                                let h_norm = ((alt_km - CLOUD_BASE_KM) / CLOUD_THICK_KM).clamp(0.0, 1.0);
                                let fade = 1.0 - smoothstep(0.45 * MAX_PATH_KM, MAX_PATH_KM, t - t0);
                                let uvw = Vec3::new(
                                    p.x / CLOUD_TILE_KM + 0.5,
                                    p.y / CLOUD_TILE_KM + 0.5,
                                    h_norm,
                                );
                                let density = self.sample_mip(uvw, 0) * fade;
                                if density > 0.01 {
                                    let transfer = if use_ground_truth {
                                        self.eval_step3_ground_truth(uvw, ray_dir)
                                    } else {
                                        let desc = self.descriptor_13(uvw, ray_dir);
                                        let out = self.mlp.eval(&desc);
                                        [
                                            out[0].clamp(0.0, 3.0),
                                            out[1].clamp(0.0, 1.2),
                                            out[2].clamp(0.0, 0.8),
                                        ]
                                    };
                                    let sample_light = sun_light * transfer[0]
                                        + amb_up * transfer[1]
                                        + amb_ground * transfer[2];
                                    let step_t = (-density * CLOUD_SIGMA_T_PER_KM * dt_km).exp();
                                    let absorbed = trans * (1.0 - step_t);
                                    scat += absorbed * sample_light;
                                    depth_acc += t * absorbed;
                                    w_acc += absorbed;
                                    trans *= step_t;
                                }
                            }

                            if w_acc > 1e-4 {
                                let mean_d = depth_acc / w_acc;
                                let (inscatter, air_t) = sky.aerial_perspective(ray_dir, mean_d);
                                let cloud_col = scat * air_t + inscatter * (1.0 - trans);
                                rad = rad * trans + cloud_col;
                                cloud_trans = trans;
                            }
                        }
                    }
                }

                // Solar aureole glare scaled by cloud transmittance
                rad += sun_light * (glare * 0.08 * cloud_trans);

                let mapped = aces_filmic((rad * exposure).to_array());
                let o = (py * w + px) * 4;
                for c in 0..3 {
                    rgba[o + c] = (mapped[c].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
                }
                rgba[o + 3] = 255;
            }
        }
        rgba
    }
}
