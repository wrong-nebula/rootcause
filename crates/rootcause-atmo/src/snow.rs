//! Wind-sculpted snowpack, sastrugi flutes, lee drifts behind ridges, avalanche shedding,
//! and Whiteout Polar Station calibrated overcast lux / 9-term SH lighting.

use glam::Vec3;
use rootcause_core::{fbm3, AlphaMode, FloraMesh, MaterialSpec, MeshPrimitive, Vertex};
use rootcause_terrain::{GeomorphSuite, HeightField};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnowFieldParams {
    /// Base snowpack depth on flat ground in meters (default `1.4`).
    pub base_depth_m: f32,
    /// Prevailing blizzard wind azimuth in degrees CCW from `+X` East (default `35.0`).
    pub wind_azimuth_deg: f32,
    /// Whiteout atmospheric intensity (`0.0` clear alpine sun .. `1.0` full polar whiteout).
    pub whiteout: f32,
    /// Calibrated overcast daylight illuminance in lux (Whiteout polar station default `18_000` lux).
    pub overcast_lux: f32,
    /// Snow avalanche cliff shedding angle in degrees (default `48.0`).
    pub avalanche_slope_deg: f32,
    pub seed: u64,
}

impl Default for SnowFieldParams {
    fn default() -> Self {
        Self {
            base_depth_m: 1.4,
            wind_azimuth_deg: 35.0,
            whiteout: 0.65,
            overcast_lux: 18_000.0,
            avalanche_slope_deg: 48.0,
            seed: 42,
        }
    }
}

/// Calibrated Whiteout Polar Station overcast lighting & ground-blizzard parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OvercastWhiteoutLighting {
    pub overcast_lux: f32,
    pub whiteout_extinction_m: f32,
    pub ground_blizzard_height_m: f32,
    /// 9-term L2 Spherical Harmonics RGB ambient irradiance (zero directional sun shadow!).
    pub sh_irradiance_rgb: [[f32; 3]; 9],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnowFieldReport {
    pub mean_depth_m: f32,
    pub max_drift_depth_m: f32,
    pub snow_covered_pct: f32,
    pub bare_cliff_pct: f32,
    pub lighting: OvercastWhiteoutLighting,
}

#[derive(Debug, Clone)]
pub struct GeneratedSnowField {
    pub snow_depth_m: Vec<f32>,
    pub compaction: Vec<f32>,
    pub sastrugi_m: Vec<f32>,
    pub report: SnowFieldReport,
    pub mesh: FloraMesh,
}

/// Synthesize wind-sculpted snow depth, lee drifts, avalanche aprons, and sastrugi on `hf`.
pub fn simulate_snow_field(
    name: &str,
    hf: &HeightField,
    geo: &GeomorphSuite,
    params: &SnowFieldParams,
) -> GeneratedSnowField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let cs = hf.cell_size_m;
    let st = hf.stats();
    let relief = st.relief_m.max(1.0);

    let wind_rad = params.wind_azimuth_deg.to_radians();
    let wx = wind_rad.cos();
    let wy = wind_rad.sin();
    let perp_x = -wy;
    let perp_y = wx;

    let mut depth = vec![0.0f32; n];
    let mut compaction = vec![0.5f32; n];
    let mut sastrugi = vec![0.0f32; n];

    // 1. Wind-shelter lee drift calculation + slope avalanche shedding + sastrugi flutes
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let [px, py] = hf.world_xy(x, y);
            let z0 = hf.elevations[idx];
            let slope_deg = hf.slope_rad(x, y).to_degrees();
            let elev_norm = ((z0 - st.min_z_m) / relief).clamp(0.0, 1.0);

            // Sample upwind shelter: positive when a ridge upwind shelters this cell (lee drift!)
            let mut max_upwind_ang = 0.0f32;
            for step in 1..=8 {
                let dist = step as f32 * cs * 1.4;
                let ux = px - wx * dist;
                let uy = py - wy * dist;
                let uz = hf.sample_bilinear(ux, uy);
                let ang = (uz - z0).atan2(dist);
                if ang > max_upwind_ang {
                    max_upwind_ang = ang;
                }
            }
            let lee_shelter = (max_upwind_ang / 0.45).clamp(0.0, 1.0);

            // Windward scour vs. lee drift accumulation
            let [gx, gy] = hf.gradient(x, y);
            let windward = -(gx * wx + gy * wy); // positive when slope faces into wind
            let drift_mult = (1.0 + 1.15 * lee_shelter - 0.35 * windward.clamp(0.0, 1.0)).clamp(0.25, 2.35);

            // Steep cliff avalanche shedding (steep rock walls > avalanche_slope_deg stay bare)
            let hold = 1.0 - ((slope_deg - (params.avalanche_slope_deg - 10.0)) / 14.0).clamp(0.0, 1.0);

            // Wind-perpendicular sastrugi snow dunes/flutes
            let along = px * wx + py * wy;
            let across = px * perp_x + py * perp_y;
            let sast = (2.0 * fbm3(Vec3::new(along * 0.035, across * 0.13, 1.7), 3, params.seed ^ 0x5A57) - 1.0)
                * 0.16
                * hold;
            sastrugi[idx] = sast;

            // Higher altitude & concave gullies (lower SVF) hold deeper snow
            let alt_gain = 0.65 + 0.65 * elev_norm;
            let hollow_gain = 1.0 + (1.0 - geo.svf[idx]).clamp(0.0, 0.5) * 0.8;
            let raw_d = (params.base_depth_m * alt_gain * hollow_gain * drift_mult * hold + sast).max(0.0);
            depth[idx] = raw_d;
            compaction[idx] = (0.35 + 0.45 * windward.clamp(0.0, 1.0) + 0.20 * (raw_d / 3.0).clamp(0.0, 1.0))
                .clamp(0.1, 1.0);
        }
    }

    // 2. Conservative downslope snow slumping / avalanche apron deposition (2 passes)
    let mut slump = depth.clone();
    for _ in 0..2 {
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let idx = y * w + x;
                let s_deg = hf.slope_rad(x, y).to_degrees();
                if s_deg > params.avalanche_slope_deg && depth[idx] > 0.05 {
                    let shed = depth[idx] * 0.45;
                    slump[idx] -= shed;
                    // Deposit at steepest downhill neighbor
                    let mut best_n = idx;
                    let mut min_z = hf.elevations[idx];
                    for &(dx, dy) in &[(1isize, 0), (-1, 0), (0, 1), (0, -1)] {
                        let ni = (y as isize + dy) as usize * w + (x as isize + dx) as usize;
                        if hf.elevations[ni] < min_z {
                            min_z = hf.elevations[ni];
                            best_n = ni;
                        }
                    }
                    slump[best_n] += shed;
                }
            }
        }
        depth.copy_from_slice(&slump);
    }

    // 3. Whiteout Polar Station calibrated overcast SH irradiance (zero directional sun!)
    let w_int = params.whiteout.clamp(0.0, 1.0);
    let lux = params.overcast_lux.clamp(2000.0, 60_000.0);
    let norm_l = lux / 20_000.0;
    // Cool overcast zenith sky + snow-albedo ground bounce in L0/L1 SH bands
    let sh_irradiance_rgb = [
        [0.82 * norm_l, 0.87 * norm_l, 0.94 * norm_l], // L00 (ambient snow dome)
        [0.0, 0.0, 0.0],
        [0.14 * norm_l, 0.17 * norm_l, 0.22 * norm_l], // L10 (+Z sky-to-ground gradient)
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.05 * norm_l, 0.06 * norm_l, 0.08 * norm_l], // L20 (zenith lobe)
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ];
    let lighting = OvercastWhiteoutLighting {
        overcast_lux: lux,
        whiteout_extinction_m: 420.0 - 340.0 * w_int,
        ground_blizzard_height_m: 0.35 + 0.55 * w_int, // knee-high ground blizzard veil
        sh_irradiance_rgb,
    };

    let mut sum_d = 0.0f64;
    let mut max_d = 0.0f32;
    let mut covered = 0usize;
    let mut bare = 0usize;
    for &d in &depth {
        sum_d += d as f64;
        max_d = max_d.max(d);
        if d >= 0.08 {
            covered += 1;
        } else {
            bare += 1;
        }
    }
    let report = SnowFieldReport {
        mean_depth_m: (sum_d / n.max(1) as f64) as f32,
        max_drift_depth_m: max_d,
        snow_covered_pct: (covered as f32 / n.max(1) as f32) * 100.0,
        bare_cliff_pct: (bare as f32 / n.max(1) as f32) * 100.0,
        lighting,
    };

    // 4. Build snow-draped FloraMesh (overcast sky-visibility shading — form purely from Zakšek SVF!)
    let mut mesh = FloraMesh::new();
    mesh.materials.push(MaterialSpec {
        name: format!("{name}_snow_mat"),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.62,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });
    let mut prim = MeshPrimitive::new(name, 0, false);
    prim.vertices.reserve(n);
    prim.indices.reserve((w - 1) * (h - 1) * 6);

    for y in 0..h {
        let v_uv = y as f32 / (h - 1) as f32;
        for x in 0..w {
            let u_uv = x as f32 / (w - 1) as f32;
            let idx = y * w + x;
            let [px, py] = hf.world_xy(x, y);
            let wz = hf.elevations[idx] + depth[idx];
            let n_vec = hf.normal_at(x, y);
            let svf = geo.svf[idx].clamp(0.25, 1.0);
            let snow_mask = (depth[idx] / 0.18).clamp(0.0, 1.0);

            // Exposed dark alpine cliff vs. cool-blue-shadowed crisp white snow
            let rock_col = [0.22 * svf, 0.23 * svf, 0.25 * svf];
            let snow_col = [
                (0.74 + 0.24 * svf).clamp(0.0, 0.99),
                (0.80 + 0.19 * svf).clamp(0.0, 0.99),
                (0.89 + 0.10 * svf).clamp(0.0, 0.99),
            ];
            let rgb = [
                rock_col[0] + (snow_col[0] - rock_col[0]) * snow_mask,
                rock_col[1] + (snow_col[1] - rock_col[1]) * snow_mask,
                rock_col[2] + (snow_col[2] - rock_col[2]) * snow_mask,
            ];

            prim.vertices.push(Vertex {
                position: [px, py, wz],
                normal: n_vec.to_array(),
                uv: [u_uv, v_uv],
                uv2: [depth[idx], compaction[idx]],
                color: [rgb[0], rgb[1], rgb[2], 1.0],
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }
    for y in 0..(h - 1) {
        for x in 0..(w - 1) {
            let i00 = (y * w + x) as u32;
            let i10 = i00 + 1;
            let i01 = ((y + 1) * w + x) as u32;
            let i11 = i01 + 1;
            prim.indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
        }
    }
    mesh.primitives.push(prim);

    GeneratedSnowField {
        snow_depth_m: depth,
        compaction,
        sastrugi_m: sastrugi,
        report,
        mesh,
    }
}
