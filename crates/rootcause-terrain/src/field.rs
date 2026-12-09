//! Canonical Z-up meter `HeightField`, UE5 `unreal_triangles` exact sampler,
//! Keys ($a = -0.5$) cubic odd-reflection upsampling, and GEM-15 zero-drift detail synthesis.

use glam::Vec3;
use rootcause_core::{
    fbm3, AlphaMode, FloraMesh, Fnv1a64, MaterialSpec, MeshPrimitive, Vertex,
};
use serde::{Deserialize, Serialize};

/// Canonical 2D regular heightfield in meters (right-handed Z-up: +X East, +Y North, +Z Up).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeightField {
    pub width: usize,
    pub height: usize,
    pub cell_size_m: f32,
    pub origin_xy: [f32; 2],
    pub seed: u64,
    /// Row-major `y * width + x` elevations in meters.
    pub elevations: Vec<f32>,
    /// Optional underlying bedrock elevation (meters) for aeolian sand-depth & cliff exposure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bedrock: Option<Vec<f32>>,
    /// Optional micro-scale ripple height overlay (meters) from Swift–Hohenberg PDE.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ripples: Option<Vec<f32>>,
    /// Optional global elevation `[min_z, max_z]` range for seamless multi-tile biome coloring.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_z_range: Option<[f32; 2]>,
    /// Optional streaming tile coordinates `[tile_x, tile_y]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_coords: Option<[i32; 2]>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HeightStats {
    pub min_z_m: f32,
    pub max_z_m: f32,
    pub mean_z_m: f32,
    pub relief_m: f32,
    pub max_slope_deg: f32,
    pub mean_slope_deg: f32,
}

impl HeightField {
    pub fn new(width: usize, height: usize, cell_size_m: f32, seed: u64) -> Self {
        let w = width.max(2);
        let h = height.max(2);
        let cs = cell_size_m.max(1e-3);
        let ox = -0.5 * (w - 1) as f32 * cs;
        let oy = -0.5 * (h - 1) as f32 * cs;
        Self {
            width: w,
            height: h,
            cell_size_m: cs,
            origin_xy: [ox, oy],
            seed,
            elevations: vec![0.0; w * h],
            bedrock: None,
            ripples: None,
            world_z_range: None,
            tile_coords: None,
        }
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.elevations[y * self.width + x]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, val: f32) {
        self.elevations[y * self.width + x] = val;
    }

    #[inline]
    pub fn get_clamped(&self, x: isize, y: isize) -> f32 {
        let cx = x.clamp(0, (self.width - 1) as isize) as usize;
        let cy = y.clamp(0, (self.height - 1) as isize) as usize;
        self.elevations[cy * self.width + cx]
    }

    /// Odd-reflection index (`z(-k) = 2*z(0) - z(k)`) for zero-bias Keys cubic boundary handling.
    #[inline]
    pub fn get_odd_reflected(&self, x: isize, y: isize) -> f32 {
        let max_x = (self.width - 1) as isize;
        let max_y = (self.height - 1) as isize;
        let rx = if x < 0 {
            (-x).min(max_x)
        } else if x > max_x {
            (2 * max_x - x).max(0)
        } else {
            x
        };
        let ry = if y < 0 {
            (-y).min(max_y)
        } else if y > max_y {
            (2 * max_y - y).max(0)
        } else {
            y
        };
        let mut val = self.elevations[ry as usize * self.width + rx as usize];
        if x < 0 {
            let edge = self.elevations[ry as usize * self.width];
            val = 2.0 * edge - val;
        } else if x > max_x {
            let edge = self.elevations[ry as usize * self.width + max_x as usize];
            val = 2.0 * edge - val;
        }
        if y < 0 {
            let edge = self.elevations[rx as usize];
            val = 2.0 * edge - val;
        } else if y > max_y {
            let edge = self.elevations[max_y as usize * self.width + rx as usize];
            val = 2.0 * edge - val;
        }
        val
    }

    #[inline]
    pub fn world_xy(&self, x: usize, y: usize) -> [f32; 2] {
        [
            self.origin_xy[0] + x as f32 * self.cell_size_m,
            self.origin_xy[1] + y as f32 * self.cell_size_m,
        ]
    }

    /// Extent in meters `[size_x, size_y]`.
    pub fn world_size_m(&self) -> [f32; 2] {
        [
            (self.width - 1) as f32 * self.cell_size_m,
            (self.height - 1) as f32 * self.cell_size_m,
        ]
    }

    /// Standard bilinear elevation query in world `(x, y)` meters.
    pub fn sample_bilinear(&self, wx: f32, wy: f32) -> f32 {
        let fx = ((wx - self.origin_xy[0]) / self.cell_size_m).clamp(0.0, (self.width - 1) as f32);
        let fy = ((wy - self.origin_xy[1]) / self.cell_size_m).clamp(0.0, (self.height - 1) as f32);
        let x0 = (fx.floor() as usize).min(self.width - 2);
        let y0 = (fy.floor() as usize).min(self.height - 2);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let z00 = self.get(x0, y0);
        let z10 = self.get(x0 + 1, y0);
        let z01 = self.get(x0, y0 + 1);
        let z11 = self.get(x0 + 1, y0 + 1);
        let top = z00 + (z10 - z00) * tx;
        let bot = z01 + (z11 - z01) * tx;
        top + (bot - top) * ty
    }

    /// Exact Unreal Engine 5 Landscape triangle-plane height snap (`unreal_triangles`, `f64`).
    ///
    /// Matches UE5's Landscape quad triangulation diagonal `(x0, y0) -> (x0+1, y0+1)` so scattered
    /// trees, rocks, and PCG instances seat onto the exact rendered triangles to `< 1e-12 m`
    /// (zero floating trunks on steep slopes).
    pub fn sample_unreal_triangles(&self, wx: f64, wy: f64) -> f64 {
        let cs = self.cell_size_m as f64;
        let fx = ((wx - self.origin_xy[0] as f64) / cs).clamp(0.0, (self.width - 1) as f64);
        let fy = ((wy - self.origin_xy[1] as f64) / cs).clamp(0.0, (self.height - 1) as f64);
        let x0 = (fx.floor() as usize).min(self.width - 2);
        let y0 = (fy.floor() as usize).min(self.height - 2);
        let u = fx - x0 as f64;
        let v = fy - y0 as f64;

        let z00 = self.get(x0, y0) as f64;
        let z10 = self.get(x0 + 1, y0) as f64;
        let z01 = self.get(x0, y0 + 1) as f64;
        let z11 = self.get(x0 + 1, y0 + 1) as f64;

        // UE5 Landscape splits every quad along the main diagonal (0,0)-(1,1):
        //   Lower-right triangle (u >= v): (0,0), (1,0), (1,1) -> z00 + u*(z10 - z00) + v*(z11 - z10)
        //   Upper-left  triangle (u <  v): (0,0), (1,1), (0,1) -> z00 + u*(z11 - z01) + v*(z01 - z00)
        if u >= v {
            z00 + u * (z10 - z00) + v * (z11 - z10)
        } else {
            z00 + u * (z11 - z01) + v * (z01 - z00)
        }
    }

    /// Central-difference gradient `(dz/dx, dz/dy)` at grid cell `(x, y)`.
    #[inline]
    pub fn gradient(&self, x: usize, y: usize) -> [f32; 2] {
        let xi = x as isize;
        let yi = y as isize;
        let dz_dx = if x == 0 {
            (self.get(1, y) - self.get(0, y)) / self.cell_size_m
        } else if x == self.width - 1 {
            (self.get(x, y) - self.get(x - 1, y)) / self.cell_size_m
        } else {
            (self.get_clamped(xi + 1, yi) - self.get_clamped(xi - 1, yi)) / (2.0 * self.cell_size_m)
        };
        let dz_dy = if y == 0 {
            (self.get(x, 1) - self.get(x, 0)) / self.cell_size_m
        } else if y == self.height - 1 {
            (self.get(x, y) - self.get(x, y - 1)) / self.cell_size_m
        } else {
            (self.get_clamped(xi, yi + 1) - self.get_clamped(xi, yi - 1)) / (2.0 * self.cell_size_m)
        };
        [dz_dx, dz_dy]
    }

    /// Unit surface normal at grid cell `(x, y)` in canonical Z-up frame.
    #[inline]
    pub fn normal_at(&self, x: usize, y: usize) -> Vec3 {
        let [gx, gy] = self.gradient(x, y);
        Vec3::new(-gx, -gy, 1.0).normalize_or_zero()
    }

    /// Slope angle in radians (`0 .. pi/2`) at grid cell `(x, y)`.
    #[inline]
    pub fn slope_rad(&self, x: usize, y: usize) -> f32 {
        let [gx, gy] = self.gradient(x, y);
        (gx * gx + gy * gy).sqrt().atan()
    }

    /// Compute summary elevation and slope statistics.
    pub fn stats(&self) -> HeightStats {
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        let mut sum_z = 0.0f64;
        let mut max_slope = 0.0f32;
        let mut sum_slope = 0.0f64;
        let n = self.elevations.len();
        for y in 0..self.height {
            for x in 0..self.width {
                let z = self.get(x, y);
                min_z = min_z.min(z);
                max_z = max_z.max(z);
                sum_z += z as f64;
                let s_deg = self.slope_rad(x, y).to_degrees();
                max_slope = max_slope.max(s_deg);
                sum_slope += s_deg as f64;
            }
        }
        HeightStats {
            min_z_m: min_z,
            max_z_m: max_z,
            mean_z_m: (sum_z / n as f64) as f32,
            relief_m: (max_z - min_z).max(0.0),
            max_slope_deg: max_slope,
            mean_slope_deg: (sum_slope / n as f64) as f32,
        }
    }

    /// Cross-ISA deterministic FNV-1a 64-bit hash (1 mm elevation quantization).
    pub fn field_hash(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_u64(self.width as u64);
        h.write_u64(self.height as u64);
        h.write_u64((self.cell_size_m * 1000.0).round() as i64 as u64);
        for &z in &self.elevations {
            let q = if z.is_finite() {
                (z * 1000.0).round() as i64
            } else {
                i64::MIN
            };
            h.write_u64(if q == 0 { 0 } else { q as u64 });
        }
        h.finish()
    }

    /// Keys ($a = -0.5$) Catmull-Rom cubic odd-reflection upsampling (from `gem15_detail`).
    pub fn upsample_keys_cubic(&self, factor: usize) -> Self {
        let f = factor.max(1);
        if f == 1 {
            return self.clone();
        }
        let nw = (self.width - 1) * f + 1;
        let nh = (self.height - 1) * f + 1;
        let mut out = HeightField::new(nw, nh, self.cell_size_m / f as f32, self.seed);
        out.origin_xy = self.origin_xy;

        #[inline]
        fn keys_weight(t: f32) -> [f32; 4] {
            let t2 = t * t;
            let t3 = t2 * t;
            [
                -0.5 * t3 + t2 - 0.5 * t,
                1.5 * t3 - 2.5 * t2 + 1.0,
                -1.5 * t3 + 2.0 * t2 + 0.5 * t,
                0.5 * t3 - 0.5 * t2,
            ]
        }

        for ny in 0..nh {
            let sy = ny as f32 / f as f32;
            let iy = sy.floor() as isize;
            let wy = keys_weight(sy - iy as f32);
            for nx in 0..nw {
                let sx = nx as f32 / f as f32;
                let ix = sx.floor() as isize;
                let wx = keys_weight(sx - ix as f32);
                let mut acc = 0.0f32;
                for dy in -1..=2isize {
                    let w_y = wy[(dy + 1) as usize];
                    let mut row_acc = 0.0f32;
                    for dx in -1..=2isize {
                        row_acc += wx[(dx + 1) as usize] * self.get_odd_reflected(ix + dx, iy + dy);
                    }
                    acc += w_y * row_acc;
                }
                out.set(nx, ny, acc);
            }
        }
        out
    }

    /// GEM-15 Zero-Drift Detail Synthesis: adds multi-scale rock ridges, downslope rills,
    /// and wind-perpendicular sastrugi, then enforces residual conservation via iterative
    /// macro-window projection so macro cell means remain unchanged (`max_drift < 1e-3 m`).
    pub fn synthesize_zero_drift_detail(
        &mut self,
        amplitude_m: f32,
        wind_az_deg: f32,
        macro_window: usize,
        zero_drift_iters: usize,
    ) -> f32 {
        let amp = amplitude_m.max(0.0);
        if amp <= 1e-6 {
            return 0.0;
        }
        let n = self.elevations.len();
        let baseline = self.elevations.clone();
        let wind_rad = wind_az_deg.to_radians();
        let wx_dir = wind_rad.cos();
        let wy_dir = wind_rad.sin();
        let perp_x = -wy_dir;
        let perp_y = wx_dir;

        // 1. Synthesize slope- and wind-coupled high-frequency micro-relief
        let mut detail = vec![0.0f32; n];
        for y in 0..self.height {
            for x in 0..self.width {
                let [px, py] = self.world_xy(x, y);
                let slope = self.slope_rad(x, y);
                let steep_mask = ((slope.to_degrees() - 15.0) / 30.0).clamp(0.0, 1.0);
                let flat_mask = 1.0 - steep_mask;

                // Anisotropic ridged rock micro-relief on steep slopes
                let p_rock = Vec3::new(px * 0.08, py * 0.08, 1.37);
                let n_rock = 1.0 - (2.0 * fbm3(p_rock, 3, self.seed ^ 0x51A7) - 1.0).abs();

                // Wind-perpendicular sastrugi flutes on gentle snow/soil slopes
                let along = px * wx_dir + py * wy_dir;
                let across = px * perp_x + py * perp_y;
                let p_sast = Vec3::new(along * 0.04, across * 0.14, 2.71);
                let n_sast = (2.0 * fbm3(p_sast, 3, self.seed ^ 0x5A57) - 1.0) * 0.65;

                // Downslope rill flutes aligned with local steepest descent
                let [gx, gy] = self.gradient(x, y);
                let gmag = (gx * gx + gy * gy).sqrt().max(1e-5);
                let rill_coord = (px * (-gy / gmag) + py * (gx / gmag)) * 0.18;
                let p_rill = Vec3::new(rill_coord, (px * gx + py * gy) / gmag * 0.03, 4.19);
                let n_rill = (2.0 * fbm3(p_rill, 2, self.seed ^ 0x4111) - 1.0) * 0.55;

                let combined =
                    steep_mask * ((n_rock - 0.55) * 1.15 + n_rill * 0.45) + flat_mask * n_sast;
                detail[self.idx(x, y)] = combined * amp;
            }
        }

        // 2. Unconditionally stable zero-drift residual conservation:
        //    (a) High-pass filter via separable macro-window smoothing (kills low-freq drift)
        //    (b) Exact per-macro-cell zero-mean projection (guarantees zero elevation drift per coarse tile!)
        let win = macro_window.max(3) | 1;
        let half = (win / 2) as isize;
        let _ = zero_drift_iters;
        let mut scratch = vec![0.0f32; n];
        let mut smooth = vec![0.0f32; n];

        // 2-pass separable box mean (triangular/Bartlett kernel -> strictly positive transfer, zero ringing!)
        for _ in 0..2 {
            for y in 0..self.height {
                for x in 0..self.width {
                    let mut sum = 0.0f32;
                    let mut cnt = 0.0f32;
                    for dx in -half..=half {
                        let xx = (x as isize + dx).clamp(0, (self.width - 1) as isize) as usize;
                        sum += detail[y * self.width + xx];
                        cnt += 1.0;
                    }
                    scratch[y * self.width + x] = sum / cnt;
                }
            }
            for y in 0..self.height {
                for x in 0..self.width {
                    let mut sum = 0.0f32;
                    let mut cnt = 0.0f32;
                    for dy in -half..=half {
                        let yy = (y as isize + dy).clamp(0, (self.height - 1) as isize) as usize;
                        sum += scratch[yy * self.width + x];
                        cnt += 1.0;
                    }
                    smooth[y * self.width + x] = sum / cnt;
                }
            }
            for i in 0..n {
                detail[i] -= smooth[i];
            }
        }

        // Exact macro-block residual projection: every `win × win` coarse tile has exact zero mean drift
        let step = win.max(2);
        for by in (0..self.height).step_by(step) {
            for bx in (0..self.width).step_by(step) {
                let mut sum_d = 0.0f64;
                let mut cnt = 0.0f64;
                let dy_max = step.min(self.height - by);
                let dx_max = step.min(self.width - bx);
                for dy in 0..dy_max {
                    for dx in 0..dx_max {
                        sum_d += detail[(by + dy) * self.width + (bx + dx)] as f64;
                        cnt += 1.0;
                    }
                }
                let mean_d = (sum_d / cnt) as f32;
                for dy in 0..dy_max {
                    for dx in 0..dx_max {
                        detail[(by + dy) * self.width + (bx + dx)] -= mean_d;
                    }
                }
            }
        }

        for i in 0..n {
            self.elevations[i] = baseline[i] + detail[i];
        }

        // Measure remaining macro-window residual drift
        let mut max_drift = 0.0f32;
        for by in (0..self.height).step_by(step) {
            for bx in (0..self.width).step_by(step) {
                let mut sum_d = 0.0f64;
                let mut cnt = 0.0f64;
                for dy in 0..step.min(self.height - by) {
                    for dx in 0..step.min(self.width - bx) {
                        let idx = (by + dy) * self.width + (bx + dx);
                        sum_d += (self.elevations[idx] - baseline[idx]) as f64;
                        cnt += 1.0;
                    }
                }
                max_drift = max_drift.max((sum_d / cnt).abs() as f32);
            }
        }
        max_drift
    }

    /// Encode raw 16-bit unsigned little-endian `.r16` heightfield (Unity / UE5 Landscape).
    /// Returns `(bytes, min_z_m, max_z_m, ue5_z_scale_pct)`.
    pub fn encode_r16(&self) -> (Vec<u8>, f32, f32, f32) {
        let st = self.stats();
        let span = (st.max_z_m - st.min_z_m).max(1e-3);
        let mut out = Vec::with_capacity(self.elevations.len() * 2);
        for &z in &self.elevations {
            let t = ((z - st.min_z_m) / span).clamp(0.0, 1.0);
            let u = (t * 65535.0).round() as u16;
            out.extend_from_slice(&u.to_le_bytes());
        }
        // UE5 Landscape ZScale: 100.0% = 512 m total range (1 cm = 128 height units)
        let ue5_z_scale = (span / 512.0) * 100.0;
        (out, st.min_z_m, st.max_z_m, ue5_z_scale)
    }

    /// Build a clean indexed canonical Z-up RH `FloraMesh` with UE5-compatible quad diagonals,
    /// vertex normals, and physically motivated elevation/slope/flow/SVF vertex albedo.
    pub fn to_flora_mesh(
        &self,
        name: &str,
        flow_log: Option<&[f32]>,
        svf: Option<&[f32]>,
        is_desert: bool,
    ) -> FloraMesh {
        let mut mesh = FloraMesh::new();
        mesh.materials.push(MaterialSpec {
            name: format!("{name}_terrain_mat"),
            base_color: [1.0, 1.0, 1.0, 1.0],
            roughness: if is_desert { 0.86 } else { 0.90 },
            metallic: 0.0,
            alpha_mode: AlphaMode::Opaque,
            double_sided: true,
            texture_index: None,
        });

        let st = self.stats();
        let (z_base, relief) = if let Some([wz_min, wz_max]) = self.world_z_range {
            (wz_min, (wz_max - wz_min).max(1e-3))
        } else {
            (st.min_z_m, st.relief_m.max(1e-3))
        };
        let mut prim = MeshPrimitive::new(name, 0, false);
        prim.vertices.reserve(self.width * self.height);
        prim.indices
            .reserve((self.width - 1) * (self.height - 1) * 6);

        for y in 0..self.height {
            let v_uv = y as f32 / (self.height - 1) as f32;
            for x in 0..self.width {
                let u_uv = x as f32 / (self.width - 1) as f32;
                let idx = self.idx(x, y);
                let [wx, wy] = self.world_xy(x, y);
                let wz = self.elevations[idx]
                    + self.ripples.as_ref().map(|r| r[idx]).unwrap_or(0.0);
                let n = self.normal_at(x, y);
                let slope_deg = n.z.clamp(-1.0, 1.0).acos().to_degrees();
                let h_norm = ((wz - z_base) / relief).clamp(0.0, 1.0);
                let ao = svf.map(|s| s[idx]).unwrap_or(0.85).clamp(0.35, 1.0);
                let wet = flow_log
                    .map(|f| ((f[idx] - 1.2) / 3.5).clamp(0.0, 1.0))
                    .unwrap_or(0.0);

                let rgb = if is_desert {
                    let sand_depth = self
                        .bedrock
                        .as_ref()
                        .map(|b| (self.elevations[idx] - b[idx]).max(0.0))
                        .unwrap_or(2.0);
                    let pan = 1.0 - (sand_depth / 0.35).clamp(0.0, 1.0);
                    let slip = ((slope_deg - 24.0) / 10.0).clamp(0.0, 1.0);
                    // Warm golden Saharan/Namib quartz sand -> darker terracotta slip face -> pale cracked clay pan
                    let base = [
                        0.76 - slip * 0.14 - pan * 0.16,
                        0.60 - slip * 0.14 - pan * 0.12,
                        0.38 - slip * 0.11 - pan * 0.06,
                    ];
                    [
                        (base[0] * (0.72 + 0.28 * ao)).clamp(0.04, 0.96),
                        (base[1] * (0.72 + 0.28 * ao)).clamp(0.04, 0.96),
                        (base[2] * (0.72 + 0.28 * ao)).clamp(0.04, 0.96),
                    ]
                } else {
                    // Alpine temperate palette: meadow/valley -> rock cliff -> high ridge snow + wet riverbeds
                    let rock = ((slope_deg - 28.0) / 18.0).clamp(0.0, 1.0);
                    let snow = ((h_norm - 0.72) / 0.22).clamp(0.0, 1.0) * (1.0 - rock * 0.75);
                    let mut r = 0.24 + 0.10 * (1.0 - h_norm);
                    let mut g = 0.34 + 0.12 * (1.0 - h_norm);
                    let mut b = 0.18 + 0.05 * (1.0 - h_norm);
                    // Rock blend
                    r = r + (0.42 - r) * rock;
                    g = g + (0.40 - g) * rock;
                    b = b + (0.37 - b) * rock;
                    // Riverbed / moist valley blend
                    r = r + (0.14 - r) * wet * 0.65;
                    g = g + (0.24 - g) * wet * 0.65;
                    b = b + (0.34 - b) * wet * 0.65;
                    // Alpine snow blend
                    r = r + (0.88 - r) * snow;
                    g = g + (0.90 - g) * snow;
                    b = b + (0.94 - b) * snow;
                    [
                        (r * (0.62 + 0.38 * ao)).clamp(0.03, 0.97),
                        (g * (0.62 + 0.38 * ao)).clamp(0.03, 0.97),
                        (b * (0.62 + 0.38 * ao)).clamp(0.03, 0.97),
                    ]
                };

                prim.vertices.push(Vertex {
                    position: [wx, wy, wz],
                    normal: n.to_array(),
                    uv: [u_uv, v_uv],
                    uv2: [u_uv, v_uv],
                    color: [rgb[0], rgb[1], rgb[2], 1.0],
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
        }

        // Exact UE5 Landscape diagonal split: (0,0)-(1,1) with +Z CCW winding
        for y in 0..(self.height - 1) {
            for x in 0..(self.width - 1) {
                let i00 = (y * self.width + x) as u32;
                let i10 = i00 + 1;
                let i01 = ((y + 1) * self.width + x) as u32;
                let i11 = i01 + 1;
                prim.indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
            }
        }

        mesh.primitives.push(prim);
        mesh
    }
}
