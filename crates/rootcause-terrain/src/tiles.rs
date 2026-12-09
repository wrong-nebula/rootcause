//! Seamless Multi-Tile Open-World Terrain Streaming (`world_tile`).
//!
//! Generates deterministic world-space terrain chunks `(tile_x, tile_y)` that share
//! **bit-exact** boundary elevations (`0.000000 m` seam error), `C^1`-continuous boundary
//! normals, and consistent world-elevation biome coloring across infinite neighboring tiles.

use crate::erosion::{erode_analytical, AnalyticalErosionParams};
use crate::HeightField;
use glam::Vec3;
use rootcause_core::fbm3;
use serde::{Deserialize, Serialize};

/// Parameters controlling a single world-space streaming terrain tile `(tile_x, tile_y)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldTileParams {
    /// Integer tile grid coordinate along East (+X).
    pub tile_x: i32,
    /// Integer tile grid coordinate along North (+Y).
    pub tile_y: i32,
    /// Samples per edge (`>= 16`, default `65` — `(size - 1)` quads per tile).
    pub size: usize,
    /// Horizontal spacing between grid samples in meters (default `5.0`).
    pub cell_size_m: f32,
    /// Characteristic peak mountain relief in meters (default `180.0`).
    pub peak_height_m: f32,
    /// Macro mountain range strike azimuth in degrees (default `28.0`).
    pub ridge_azimuth_deg: f32,
    /// Analytical Braun–Willett erosion stages applied smoothly inside the tile interior (default `8`).
    pub erode_stages: usize,
    /// Global deterministic world seed shared across all tiles.
    pub seed: u64,
}

impl Default for WorldTileParams {
    fn default() -> Self {
        Self {
            tile_x: 0,
            tile_y: 0,
            size: 65,
            cell_size_m: 5.0,
            peak_height_m: 180.0,
            ridge_azimuth_deg: 28.0,
            erode_stages: 8,
            seed: 42,
        }
    }
}

/// Quantitative metadata emitted for a generated world streaming tile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldTileReport {
    pub tile_x: i32,
    pub tile_y: i32,
    pub origin_xy_m: [f32; 2],
    pub tile_span_m: f32,
    pub world_z_range_m: [f32; 2],
}

/// Evaluate the continuous infinite world-space tectonic ridge + glacial basin + valley-incision
/// heightfield in meters at arbitrary world coordinates `(wx, wy)`.
///
/// Pure function of `(wx, wy, params)` -> guaranteed bit-identical at shared tile edges.
#[inline]
pub fn eval_world_base_elevation_m(wx: f32, wy: f32, p: &WorldTileParams) -> f32 {
    let az = p.ridge_azimuth_deg.to_radians();
    let ca = az.cos();
    let sa = az.sin();
    let rx = wx * ca + wy * sa;
    let ry = -wx * sa + wy * ca;

    // Macro tectonic wavelength (~640 m) with organic domain warp so ridges curve naturally across tiles
    let scale_macro = 1.0 / 640.0;
    let warp_x = fbm3(Vec3::new(wx * 0.0022, wy * 0.0022, 1.7), 4, p.seed ^ 0x11A1) * 140.0;
    let warp_y = fbm3(Vec3::new(wx * 0.0022, wy * 0.0022, 7.3), 4, p.seed ^ 0x22B2) * 140.0;

    let n_range = fbm3(
        Vec3::new((rx + warp_x) * scale_macro, (ry + warp_y) * scale_macro * 1.45, 0.4),
        5,
        p.seed ^ 0x33C3,
    );
    let ridge_macro = (1.0 - n_range.abs()).powf(1.65);

    // Secondary sharp alpine aretes & glacial spurs
    let n_spur = fbm3(
        Vec3::new((wx + warp_x * 0.4) * 0.0048, (wy + warp_y * 0.4) * 0.0048, 3.1),
        4,
        p.seed ^ 0x44D4,
    );
    let ridge_spur = (1.0 - n_spur.abs()).powf(2.1);

    // Broad valley basins & saddles (controls lakes & meadow corridors)
    let basin = 0.5 + 0.5 * fbm3(Vec3::new(wx * 0.0016, wy * 0.0016, 9.2), 3, p.seed ^ 0x55E5);

    // Fine scree/gully roughness
    let detail = fbm3(Vec3::new(wx * 0.018, wy * 0.018, 5.4), 3, p.seed ^ 0x66F6) * 0.06;

    let raw = (ridge_macro * 0.58 + ridge_spur * 0.28) * (0.38 + 0.62 * basin) + detail;
    (raw.max(0.02) * p.peak_height_m).max(0.0)
}

/// `C^2` quintic smoothstep vanishing with zero value and zero derivative at `t <= 0` and `t >= 1`.
#[inline]
fn boundary_window_1d(t: f32, margin: f32) -> f32 {
    let m = margin.clamp(0.04, 0.45);
    let edge = t.min(1.0 - t);
    if edge <= 0.0 {
        return 0.0;
    }
    if edge >= m {
        return 1.0;
    }
    let u = edge / m;
    u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
}

/// Generate a single seamless streaming terrain tile `(tile_x, tile_y)` with:
/// - Exact world origin `[tile_x * span, tile_y * span]`
/// - Bit-exact `0.000000 m` height match along shared edges with all 4 cardinal & 4 diagonal neighbors
/// - `C^1`-continuous normals across tile boundaries (zero lighting crease)
/// - Interior analytical Braun–Willett stream-power erosion blended through a `C^2` zero-slope apron
pub fn generate_world_tile(params: &WorldTileParams) -> (HeightField, WorldTileReport) {
    let size = params.size.max(16);
    let cs = params.cell_size_m.max(0.25);
    let span = (size - 1) as f32 * cs;
    let ox = params.tile_x as f32 * span;
    let oy = params.tile_y as f32 * span;

    let mut hf = HeightField::new(size, size, cs, params.seed);
    hf.origin_xy = [ox, oy];
    hf.world_z_range = Some([0.0, params.peak_height_m.max(10.0)]);
    hf.tile_coords = Some([params.tile_x, params.tile_y]);

    // 1. Evaluate exact continuous world elevation on the tile
    for y in 0..size {
        for x in 0..size {
            let [wx, wy] = hf.world_xy(x, y);
            hf.set(x, y, eval_world_base_elevation_m(wx, wy, params));
        }
    }

    // 2. Run analytical erosion on a padded halo and blend interior erosion delta via C^2 window
    //    so shared border vertices AND their normal derivatives match neighbors identically.
    if params.erode_stages > 0 {
        let halo = 8usize;
        let pad_n = size + halo * 2;
        let mut padded = HeightField::new(pad_n, pad_n, cs, params.seed);
        padded.origin_xy = [ox - halo as f32 * cs, oy - halo as f32 * cs];
        let mut uplift = vec![0.0f32; pad_n * pad_n];
        for y in 0..pad_n {
            for x in 0..pad_n {
                let [wx, wy] = padded.world_xy(x, y);
                let z = eval_world_base_elevation_m(wx, wy, params);
                padded.set(x, y, z);
                uplift[y * pad_n + x] = (z / params.peak_height_m.max(1.0)).clamp(0.05, 1.0) * 6e-4;
            }
        }
        let base_padded = padded.elevations.clone();
        let er_params = AnalyticalErosionParams {
            time_myr: 0.45,
            stages: params.erode_stages.clamp(1, 24),
            erodibility: 4.5e-5,
            ..AnalyticalErosionParams::default()
        };
        erode_analytical(&mut padded, Some(&uplift), &er_params);

        for y in 0..size {
            let v = y as f32 / (size - 1) as f32;
            let wy_w = boundary_window_1d(v, 0.14);
            for x in 0..size {
                let u = x as f32 / (size - 1) as f32;
                let wx_w = boundary_window_1d(u, 0.14);
                let w = wx_w * wy_w;
                if w > 0.0 {
                    let pi = (y + halo) * pad_n + (x + halo);
                    let dz = padded.elevations[pi] - base_padded[pi];
                    let z0 = hf.get(x, y);
                    hf.set(x, y, (z0 + dz * w).max(0.0));
                }
            }
        }
    }

    let report = WorldTileReport {
        tile_x: params.tile_x,
        tile_y: params.tile_y,
        origin_xy_m: [ox, oy],
        tile_span_m: span,
        world_z_range_m: [0.0, params.peak_height_m.max(10.0)],
    };
    (hf, report)
}

/// Measure maximum absolute elevation difference in meters between two adjacent tiles.
/// `east_neighbor`: `tile_a`'s east edge (`x = w-1`) vs `tile_b`'s west edge (`x = 0`).
/// Otherwise `tile_a`'s north edge (`y = h-1`) vs `tile_b`'s south edge (`y = 0`).
pub fn measure_tile_seam_error_m(tile_a: &HeightField, tile_b: &HeightField, east_neighbor: bool) -> f32 {
    let mut max_err = 0.0f32;
    if east_neighbor {
        let h = tile_a.height.min(tile_b.height);
        for y in 0..h {
            let za = tile_a.get(tile_a.width - 1, y);
            let zb = tile_b.get(0, y);
            max_err = max_err.max((za - zb).abs());
        }
    } else {
        let w = tile_a.width.min(tile_b.width);
        for x in 0..w {
            let za = tile_a.get(x, tile_a.height - 1);
            let zb = tile_b.get(x, 0);
            max_err = max_err.max((za - zb).abs());
        }
    }
    max_err
}
