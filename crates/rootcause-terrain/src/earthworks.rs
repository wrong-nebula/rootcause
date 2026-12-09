//! `forma` Architectural Structure Integration & Roering Earthwork Blending:
//! Grades level building pads / roads / ruins into any `HeightField`, computes exact
//! cut-and-fill earthwork volumes in $\text{m}^3$, and ages cut/fill embankments naturally
//! into surrounding slopes via Roering et al. (1999) nonlinear soil creep.

use crate::{roering_soil_creep, HeightField, RoeringCreepParams};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StampPadParams {
    /// Center of architectural foundation pad in world meters `(x, y)`.
    pub center_xy_m: [f32; 2],
    /// Pad width (local X) and length (local Y) in meters.
    pub width_m: f32,
    pub length_m: f32,
    /// Rotation azimuth in degrees.
    pub yaw_deg: f32,
    /// Cut/fill embankment batter slope in degrees (default `32.0`).
    pub cut_slope_deg: f32,
    /// Optional target pad elevation (`None` = auto balanced cut-and-fill mean elevation!).
    pub target_z_m: Option<f32>,
    /// Years of Roering (1999) nonlinear soil-creep weathering to soften earthwork seams (`0` = crisp modern grading).
    pub age_years: f32,
}

impl Default for StampPadParams {
    fn default() -> Self {
        Self {
            center_xy_m: [0.0, 0.0],
            width_m: 28.0,
            length_m: 20.0,
            yaw_deg: 18.0,
            cut_slope_deg: 32.0,
            target_z_m: None,
            age_years: 120.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EarthworkReport {
    pub pad_elevation_m: f32,
    pub cut_volume_m3: f32,
    pub fill_volume_m3: f32,
    pub aged_years: f32,
}

/// Grade a level `forma` foundation pad into `hf` with sloped cut/fill embankments
/// and optional Roering nonlinear soil-creep weathering.
pub fn stamp_earthwork_pad(hf: &mut HeightField, params: &StampPadParams) -> EarthworkReport {
    let cx = params.center_xy_m[0];
    let cy = params.center_xy_m[1];
    let hw = (params.width_m * 0.5).max(1.0);
    let hl = (params.length_m * 0.5).max(1.0);
    let yaw = params.yaw_deg.to_radians();
    let cyaw = yaw.cos();
    let syaw = yaw.sin();

    // Auto-compute balanced cut-and-fill elevation across the pad footprint if unspecified
    let pad_z = params.target_z_m.unwrap_or_else(|| {
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for y in 0..hf.height {
            for x in 0..hf.width {
                let [wx, wy] = hf.world_xy(x, y);
                let dx = wx - cx;
                let dy = wy - cy;
                let lx = dx * cyaw + dy * syaw;
                let ly = -dx * syaw + dy * cyaw;
                if lx.abs() <= hw && ly.abs() <= hl {
                    sum += hf.get(x, y) as f64;
                    cnt += 1;
                }
            }
        }
        if cnt > 0 {
            (sum / cnt as f64) as f32
        } else {
            hf.sample_bilinear(cx, cy)
        }
    });

    let tan_cut = params.cut_slope_deg.clamp(12.0, 68.0).to_radians().tan();
    let cell_area = hf.cell_size_m * hf.cell_size_m;
    let mut cut_vol = 0.0f64;
    let mut fill_vol = 0.0f64;

    for y in 0..hf.height {
        for x in 0..hf.width {
            let [wx, wy] = hf.world_xy(x, y);
            let dx = wx - cx;
            let dy = wy - cy;
            let lx = dx * cyaw + dy * syaw;
            let ly = -dx * syaw + dy * cyaw;
            // Signed box distance outside pad rectangle
            let qx = (lx.abs() - hw).max(0.0);
            let qy = (ly.abs() - hl).max(0.0);
            let dist_out = (qx * qx + qy * qy).sqrt();

            let z_old = hf.get(x, y);
            let z_new = if dist_out <= 1e-4 {
                pad_z
            } else {
                let max_dz = dist_out * tan_cut;
                if z_old > pad_z + max_dz {
                    pad_z + max_dz // sloped cut bank
                } else if z_old < pad_z - max_dz {
                    pad_z - max_dz // sloped fill embankment
                } else {
                    z_old
                }
            };
            let dz = (z_new - z_old) as f64;
            if dz < 0.0 {
                cut_vol += (-dz) * cell_area as f64;
            } else if dz > 0.0 {
                fill_vol += dz * cell_area as f64;
            }
            hf.set(x, y, z_new);
        }
    }

    // Age excavated earthwork seams naturally into mountain via Roering (1999) nonlinear soil creep
    let aged_yr = params.age_years.clamp(0.0, 2000.0);
    if aged_yr > 0.5 {
        roering_soil_creep(
            hf,
            &RoeringCreepParams {
                diffusivity_k: 0.014,
                critical_slope_sc: 1.25,
                duration_yr: aged_yr,
                max_steps: 250,
            },
        );
    }

    EarthworkReport {
        pad_elevation_m: pad_z,
        cut_volume_m3: cut_vol as f32,
        fill_volume_m3: fill_vol as f32,
        aged_years: aged_yr,
    }
}
