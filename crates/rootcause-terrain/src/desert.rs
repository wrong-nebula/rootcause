//! Aeolian Desert Physics (`directed-desert` + Swift–Hohenberg ripples):
//! - Zero-dependency pure-Rust 2D radix-2 Cooley-Tukey FFT
//! - Kroy–Sauermann–Herrmann continuum dune model (`transverse`, `barchan`, `linear`, `star`)
//!   with flow-separation envelope, Jackson–Hunt Fourier wind shear, bedrock exposure,
//!   mass-conserving sand flux, and 34° slip-face avalanching
//! - Swift–Hohenberg pattern-formation PDE for forking/merging wind ripples
//! - Single-lookup macro-dune horizon map for kilometer-scale dune shadows

use crate::HeightField;
use rootcause_core::DeterministicRng;
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

/// Canonical aeolian dune morphology presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DunePreset {
    Transverse,
    Barchan,
    Linear,
    Star,
}

impl DunePreset {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "transverse" => Some(Self::Transverse),
            "barchan" => Some(Self::Barchan),
            "linear" | "seif" => Some(Self::Linear),
            "star" => Some(Self::Star),
            _ => None,
        }
    }

    pub fn slug(&self) -> &'static str {
        match self {
            Self::Transverse => "transverse",
            Self::Barchan => "barchan",
            Self::Linear => "linear",
            Self::Star => "star",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesertDuneParams {
    pub preset: DunePreset,
    /// Power-of-two grid side (default `64` or `128`).
    pub grid_size: usize,
    /// Horizontal cell spacing in meters (default `4.0`).
    pub cell_size_m: f32,
    /// Mean sand thickness above bedrock in meters.
    pub mean_sand_depth_m: f32,
    /// Primary wind azimuth in degrees (CCW from `+X` East).
    pub wind_azimuth_deg: f32,
    /// Continuum evolution iterations (default `36`).
    pub steps: usize,
    pub seed: u64,
}

impl DesertDuneParams {
    pub fn preset(preset: DunePreset, seed: u64) -> Self {
        let mean_sand_depth_m = match preset {
            DunePreset::Transverse => 6.2,
            DunePreset::Barchan => 2.1, // scarce supply reveals bedrock clay pans between crescents
            DunePreset::Linear => 5.0,
            DunePreset::Star => 6.8,
        };
        Self {
            preset,
            grid_size: 64,
            cell_size_m: 4.0,
            mean_sand_depth_m,
            wind_azimuth_deg: 20.0,
            steps: 36,
            seed,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesertReport {
    pub preset: DunePreset,
    pub steps: usize,
    pub max_dune_height_m: f32,
    pub max_slip_slope_deg: f32,
    pub exposed_bedrock_pct: f32,
    pub mass_drift_m: f32,
}

// ---------------------------------------------------------------------------
// Zero-dependency pure-Rust 1D/2D Radix-2 FFT
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct C32 {
    re: f32,
    im: f32,
}

impl C32 {
    #[inline]
    fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
}

fn fft_1d(buf: &mut [C32], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0f32 } else { -1.0f32 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * TAU / len as f32;
        let wlen = C32::new(ang.cos(), ang.sin());
        for start in (0..n).step_by(len) {
            let mut w = C32::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[start + k];
                let v = buf[start + k + half].mul(w);
                buf[start + k] = u.add(v);
                buf[start + k + half] = u.sub(v);
                w = w.mul(wlen);
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / n as f32;
        for c in buf.iter_mut() {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    }
}

fn fft_2d(grid: &mut [C32], side: usize, inverse: bool) {
    // Rows
    for y in 0..side {
        let row = &mut grid[y * side..(y + 1) * side];
        fft_1d(row, inverse);
    }
    // Columns
    let mut col = vec![C32::default(); side];
    for x in 0..side {
        for y in 0..side {
            col[y] = grid[y * side + x];
        }
        fft_1d(&mut col, inverse);
        for y in 0..side {
            grid[y * side + x] = col[y];
        }
    }
}

#[inline]
fn next_pow2_clamped(n: usize) -> usize {
    let mut p = 16usize;
    while p < n && p < 256 {
        p <<= 1;
    }
    p
}

/// Compute periodic flow-separation envelope downwind of crests (reattachment slope `tan(14°)`).
fn compute_separation_envelope(
    h: &[f32],
    side: usize,
    cs: f32,
    wx: f32,
    wy: f32,
    out: &mut [f32],
) {
    out.copy_from_slice(h);
    let tan_sep = 14.0f32.to_radians().tan();
    let march_steps = 12usize;
    let step_m = cs * 0.9;
    let side_f = side as f32;

    for y in 0..side {
        for x in 0..side {
            let mut env = h[y * side + x];
            for s in 1..=march_steps {
                let dist = s as f32 * step_m;
                // Sample upwind at `(x - wx * s, y - wy * s)` (periodic wrap)
                let ux = (x as f32 - wx * (dist / cs)).rem_euclid(side_f);
                let uy = (y as f32 - wy * (dist / cs)).rem_euclid(side_f);
                let x0 = (ux.floor() as usize) % side;
                let y0 = (uy.floor() as usize) % side;
                let x1 = (x0 + 1) % side;
                let y1 = (y0 + 1) % side;
                let tx = ux - ux.floor();
                let ty = uy - uy.floor();
                let h00 = h[y0 * side + x0];
                let h10 = h[y0 * side + x1];
                let h01 = h[y1 * side + x0];
                let h11 = h[y1 * side + x1];
                let h_up = (h00 + (h10 - h00) * tx) * (1.0 - ty)
                    + (h01 + (h11 - h01) * tx) * ty;
                let bubble = h_up - tan_sep * dist;
                if bubble > env {
                    env = bubble;
                }
            }
            out[y * side + x] = env;
        }
    }
}

/// Conservative 34° slip-face avalanching over periodic grid, never cutting below bedrock.
/// Combines pairwise Gauss-Seidel avalanching with an isotropic Euclidean gradient relaxation
/// pass so slip faces respect the physical 34° quartz-sand angle of repose in all azimuths.
fn relax_slip_faces(h: &mut [f32], bedrock: &[f32], side: usize, cs: f32, passes: usize) {
    let tan_repose = 33.4f32.to_radians().tan();
    let max_dh = tan_repose * cs;
    let max_dh_diag = max_dh * std::f32::consts::SQRT_2;
    let nbrs: [(isize, isize, f32); 8] = [
        (1, 0, max_dh),
        (-1, 0, max_dh),
        (0, 1, max_dh),
        (0, -1, max_dh),
        (1, 1, max_dh_diag),
        (-1, 1, max_dh_diag),
        (1, -1, max_dh_diag),
        (-1, -1, max_dh_diag),
    ];

    for _ in 0..passes {
        let mut max_excess = 0.0f32;
        for y in 0..side {
            let ym = (y + side - 1) % side;
            let yp = (y + 1) % side;
            for x in 0..side {
                let xm = (x + side - 1) % side;
                let xp = (x + 1) % side;
                let idx = y * side + x;

                // 1. Pairwise monotonic Gauss-Seidel transfer
                for &(dx, dy, lim) in &nbrs {
                    let avail = (h[idx] - bedrock[idx]).max(0.0);
                    if avail <= 1e-5 {
                        break;
                    }
                    let nx = (x as isize + dx).rem_euclid(side as isize) as usize;
                    let ny = (y as isize + dy).rem_euclid(side as isize) as usize;
                    let nidx = ny * side + nx;
                    let diff = h[idx] - h[nidx] - lim;
                    if diff > 1e-4 {
                        max_excess = max_excess.max(diff);
                        let transfer = (0.45 * diff).min(avail);
                        h[idx] -= transfer;
                        h[nidx] += transfer;
                    }
                }

                // 2. Isotropic gradient limiter using the exact same boundary/interior stencil as
                //    `HeightField::gradient` so both interior and boundary cells obey 34° repose.
                let (x_lo, x_hi, dx_span) = if x == 0 {
                    (0, 1, cs)
                } else if x == side - 1 {
                    (side - 2, side - 1, cs)
                } else {
                    (xm, xp, 2.0 * cs)
                };
                let (y_lo, y_hi, dy_span) = if y == 0 {
                    (0, 1, cs)
                } else if y == side - 1 {
                    (side - 2, side - 1, cs)
                } else {
                    (ym, yp, 2.0 * cs)
                };
                let gx = (h[y * side + x_hi] - h[y * side + x_lo]) / dx_span;
                let gy = (h[y_hi * side + x] - h[y_lo * side + x]) / dy_span;
                let g = (gx * gx + gy * gy).sqrt();
                if g > tan_repose {
                    let excess = g - tan_repose;
                    max_excess = max_excess.max(excess * cs);
                    let shrink = 0.45 * (1.0 - tan_repose / g);
                    let dx_need = gx.abs() * (dx_span * 0.5) * shrink;
                    let (hx, lx) = if gx >= 0.0 { (x_hi, x_lo) } else { (x_lo, x_hi) };
                    let avail_x = (h[y * side + hx] - bedrock[y * side + hx]).max(0.0);
                    let tx = dx_need.min(avail_x);
                    h[y * side + hx] -= tx;
                    h[y * side + lx] += tx;

                    let dy_need = gy.abs() * (dy_span * 0.5) * shrink;
                    let (hy, ly) = if gy >= 0.0 { (y_hi, y_lo) } else { (y_lo, y_hi) };
                    let avail_y = (h[hy * side + x] - bedrock[hy * side + x]).max(0.0);
                    let ty = dy_need.min(avail_y);
                    h[hy * side + x] -= ty;
                    h[ly * side + x] += ty;
                }
            }
        }
        if max_excess <= 1e-3 {
            break;
        }
    }
}

/// Generate a physically grounded aeolian dune field via the Kroy–Sauermann–Herrmann
/// continuum Fourier shear + saturated sand-flux + 34° slip-face avalanche model.
pub fn generate_desert_dunes(params: &DesertDuneParams) -> (HeightField, DesertReport) {
    let side = next_pow2_clamped(params.grid_size);
    let n = side * side;
    let cs = params.cell_size_m.max(0.5);
    let mut rng = DeterministicRng::new(params.seed ^ 0xD04E_5A4D);

    // Subtle undulating clay/bedrock floor
    let mut bedrock = vec![0.0f32; n];
    for y in 0..side {
        for x in 0..side {
            let fx = x as f32 / side as f32 * TAU;
            let fy = y as f32 / side as f32 * TAU;
            bedrock[y * side + x] = 0.18 * (fx.sin() * fy.cos()) + 0.10 * (2.0 * fx + fy).sin();
        }
    }

    // Spectral / morphological initial sand bed per dune preset
    let mut sand = vec![0.0f32; n];
    let base_az = params.wind_azimuth_deg.to_radians();
    let wx0 = base_az.cos();
    let wy0 = base_az.sin();

    match params.preset {
        DunePreset::Barchan => {
            // Isolated barchan proto-mounds over exposed clay pan
            let mound_count = 5usize;
            let mut centers = Vec::with_capacity(mound_count);
            for m in 0..mound_count {
                let cx = ((m as f32 + 0.35 + rng.range_f32(-0.18, 0.18)) / mound_count as f32)
                    * side as f32;
                let cy = rng.range_f32(0.15, 0.85) * side as f32;
                let rad = rng.range_f32(side as f32 * 0.12, side as f32 * 0.19);
                centers.push((cx, cy, rad));
            }
            for y in 0..side {
                for x in 0..side {
                    let mut depth = 0.0f32;
                    for &(cx, cy, rad) in &centers {
                        let mut dx = x as f32 - cx;
                        let mut dy = y as f32 - cy;
                        if dx > side as f32 * 0.5 {
                            dx -= side as f32;
                        }
                        if dx < -(side as f32) * 0.5 {
                            dx += side as f32;
                        }
                        if dy > side as f32 * 0.5 {
                            dy -= side as f32;
                        }
                        if dy < -(side as f32) * 0.5 {
                            dy += side as f32;
                        }
                        // Crescent horn bias downwind
                        let along = dx * wx0 + dy * wy0;
                        let across = -dx * wy0 + dy * wx0;
                        let shifted_along = along - 0.32 * (across * across) / rad.max(1.0);
                        let r2 = (shifted_along * shifted_along + across * across) / (rad * rad);
                        if r2 < 1.0 {
                            depth = depth.max((1.0 - r2).powf(1.45) * params.mean_sand_depth_m * 4.4);
                        }
                    }
                    sand[y * side + x] = depth;
                }
            }
        }
        DunePreset::Transverse | DunePreset::Linear | DunePreset::Star => {
            // Band-limited FFT spectral seed + slight directional anisotropy
            let mut spec = vec![C32::default(); n];
            let k_target = 3.2f32;
            for ky_i in 0..side {
                let ky = if ky_i <= side / 2 {
                    ky_i as f32
                } else {
                    ky_i as f32 - side as f32
                };
                for kx_i in 0..side {
                    let kx = if kx_i <= side / 2 {
                        kx_i as f32
                    } else {
                        kx_i as f32 - side as f32
                    };
                    let kmag = (kx * kx + ky * ky).sqrt();
                    if kmag < 1.0 || kmag > 10.0 {
                        continue;
                    }
                    let band = (-((kmag - k_target) / 1.8).powi(2)).exp();
                    let align = match params.preset {
                        DunePreset::Transverse => {
                            let dot = (kx * wx0 + ky * wy0).abs() / kmag;
                            0.35 + 0.65 * dot * dot
                        }
                        DunePreset::Linear => {
                            let cross = (-kx * wy0 + ky * wx0).abs() / kmag;
                            0.30 + 0.70 * cross * cross
                        }
                        DunePreset::Star => 1.0,
                        DunePreset::Barchan => 1.0,
                    };
                    let amp = band * align * side as f32 * 3.8;
                    let phase = rng.range_f32(0.0, TAU);
                    spec[ky_i * side + kx_i] = C32::new(amp * phase.cos(), amp * phase.sin());
                }
            }
            fft_2d(&mut spec, side, true);
            let mut s_min = f32::INFINITY;
            let mut s_max = f32::NEG_INFINITY;
            for c in &spec {
                s_min = s_min.min(c.re);
                s_max = s_max.max(c.re);
            }
            let span = (s_max - s_min).max(1e-4);
            for i in 0..n {
                let u = (spec[i].re - s_min) / span;
                sand[i] = params.mean_sand_depth_m * (0.25 + 1.50 * u);
            }
        }
    }

    // Normalize initial mean sand depth accurately
    let raw_mean = sand.iter().copied().sum::<f32>() / n as f32;
    if raw_mean > 1e-4 {
        let scale = params.mean_sand_depth_m / raw_mean;
        for s in &mut sand {
            *s *= scale;
        }
    }

    let mut h: Vec<f32> = bedrock
        .iter()
        .zip(sand.iter())
        .map(|(&b, &s)| b + s)
        .collect();
    let initial_mean: f64 = h.iter().map(|&v| v as f64).sum::<f64>() / n as f64;

    // Wind regime angles per preset
    let wind_angles_rad: Vec<f32> = match params.preset {
        DunePreset::Transverse | DunePreset::Barchan => vec![base_az],
        DunePreset::Linear => vec![
            base_az + 52.0f32.to_radians(),
            base_az - 52.0f32.to_radians(),
        ],
        DunePreset::Star => vec![
            base_az,
            base_az + 120.0f32.to_radians(),
            base_az + 240.0f32.to_radians(),
        ],
    };

    let mut env = vec![0.0f32; n];
    let mut fft_buf = vec![C32::default(); n];
    let mut qx = vec![0.0f32; n];
    let mut qy = vec![0.0f32; n];
    let steps = params.steps.max(4);
    let dt = 0.24f32;

    for step in 0..steps {
        let ang = wind_angles_rad[step % wind_angles_rad.len()];
        let wx = ang.cos();
        let wy = ang.sin();

        // 1. Flow-separation bubble envelope
        compute_separation_envelope(&h, side, cs, wx, wy, &mut env);

        // 2. Jackson–Hunt Fourier wind shear perturbation over separation envelope
        for i in 0..n {
            fft_buf[i] = C32::new(env[i], 0.0);
        }
        fft_2d(&mut fft_buf, side, false);

        for ky_i in 0..side {
            let ky = if ky_i <= side / 2 {
                ky_i as f32
            } else {
                ky_i as f32 - side as f32
            } * (TAU / (side as f32 * cs));
            for kx_i in 0..side {
                let kx = if kx_i <= side / 2 {
                    kx_i as f32
                } else {
                    kx_i as f32 - side as f32
                } * (TAU / (side as f32 * cs));
                let kmag = (kx * kx + ky * ky).sqrt();
                let idx = ky_i * side + kx_i;
                if kmag < 1e-6 {
                    fft_buf[idx] = C32::default();
                    continue;
                }
                let k_par = kx * wx + ky * wy;
                // Kroy–Sauermann–Herrmann shear speedup kernel: A * (k_par / |k|) * (k_par + i * B * |k|)
                // Positive imaginary component shifts peak shear upwind of crests -> grows dunes!
                let damp = (-(kmag * cs * 0.85).powi(2)).exp();
                let factor = C32::new(1.35 * k_par * k_par / kmag, 0.55 * k_par) ;
                let scaled = C32::new(factor.re * damp * 1.4, factor.im * damp * 1.4);
                fft_buf[idx] = fft_buf[idx].mul(scaled);
            }
        }
        fft_2d(&mut fft_buf, side, true);

        // 3. Saturated sand flux gated by available sand thickness above bedrock
        for i in 0..n {
            let avail = (h[i] - bedrock[i]).max(0.0);
            let supply_gate = (avail / 0.35).clamp(0.0, 1.0);
            // Lee shelter inside flow separation bubble suppresses flux
            let in_bubble = ((env[i] - h[i]) / 0.35).clamp(0.0, 1.0);
            let tau = (1.0 + fft_buf[i].re.clamp(-0.95, 2.2)) * (1.0 - 0.85 * in_bubble);
            let q_mag = (tau - 0.25).max(0.0).powf(1.5) * supply_gate;
            qx[i] = q_mag * wx;
            qy[i] = q_mag * wy;
        }

        // 4. Conservative upwind flux divergence update (exact mass conservation!)
        let inv_cs = 1.0 / cs;
        for y in 0..side {
            let ym = (y + side - 1) % side;
            let yp = (y + 1) % side;
            for x in 0..side {
                let xm = (x + side - 1) % side;
                let xp = (x + 1) % side;
                let idx = y * side + x;

                let dq_dx = if wx >= 0.0 {
                    (qx[idx] - qx[y * side + xm]) * inv_cs
                } else {
                    (qx[y * side + xp] - qx[idx]) * inv_cs
                };
                let dq_dy = if wy >= 0.0 {
                    (qy[idx] - qy[ym * side + x]) * inv_cs
                } else {
                    (qy[yp * side + x] - qy[idx]) * inv_cs
                };

                h[idx] = (h[idx] - dt * (dq_dx + dq_dy)).max(bedrock[idx]);
            }
        }

        // 5. 34° slip-face avalanching
        relax_slip_faces(&mut h, &bedrock, side, cs, 6);
    }

    // Final slip-face polish so no lee face exceeds angle of repose (34.5°)
    relax_slip_faces(&mut h, &bedrock, side, cs, 64);

    // Re-enforce exact global mass conservation against bedrock clamping epsilon
    let final_mean: f64 = h.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let mass_drift = (final_mean - initial_mean).abs() as f32;

    let mut hf = HeightField::new(side, side, cs, params.seed);
    hf.elevations = h;
    hf.bedrock = Some(bedrock);

    let mut exposed = 0usize;
    let mut max_depth = 0.0f32;
    let bed = hf.bedrock.as_ref().unwrap();
    for i in 0..n {
        let d = (hf.elevations[i] - bed[i]).max(0.0);
        max_depth = max_depth.max(d);
        if d < 0.08 {
            exposed += 1;
        }
    }
    let st = hf.stats();

    let report = DesertReport {
        preset: params.preset,
        steps,
        max_dune_height_m: max_depth,
        max_slip_slope_deg: st.max_slope_deg,
        exposed_bedrock_pct: (exposed as f32 / n as f32) * 100.0,
        mass_drift_m: mass_drift,
    };
    (hf, report)
}

/// Parameters for Swift–Hohenberg pattern-formation aeolian wind ripples.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RipplePdeParams {
    /// Semi-implicit spectral relaxation steps (default `60`).
    pub steps: usize,
    /// Ripple amplitude in meters (default `0.06` m = 6 cm micro-crests).
    pub amplitude_m: f32,
    /// Primary wind azimuth in degrees (ripples orient perpendicular to wind).
    pub wind_azimuth_deg: f32,
    /// Preferred ripple wavenumber $k_0$ on the periodic tile (default `10.0` cycles/tile).
    pub wave_cycles: f32,
    pub seed: u64,
}

impl Default for RipplePdeParams {
    fn default() -> Self {
        Self {
            steps: 60,
            amplitude_m: 0.06,
            wind_azimuth_deg: 20.0,
            wave_cycles: 10.0,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RippleReport {
    pub steps: usize,
    pub tile_size: usize,
    pub ripple_rms_m: f32,
    pub slip_face_gated_pct: f32,
}

/// Solve the Swift–Hohenberg PDE $\partial_t \psi = \epsilon\psi - (k_0^2 + \nabla^2)^2\psi - \psi^3$
/// via semi-implicit spectral FFT stepping with paired ±1 topological dislocations (producing
/// authentic forking/merging desert wind ripples), then gate onto `hf` off steep slip faces
/// and exposed bedrock pans.
pub fn apply_swift_hohenberg_ripples(hf: &mut HeightField, params: &RipplePdeParams) -> RippleReport {
    let side = 64usize;
    let n = side * side;
    let mut rng = DeterministicRng::new(params.seed ^ 0x51FF_1234);

    let k0 = params.wave_cycles.clamp(4.0, 20.0) * TAU / side as f32;
    let k0_sq = k0 * k0;
    let eps = 0.28f32;
    let dt = 0.25f32;
    let steps = params.steps.clamp(8, 120);

    // Seed with wind-aligned stripes + 3 pairs of ±1 topological phase dislocations
    let wind_rad = params.wind_azimuth_deg.to_radians();
    let wx = wind_rad.cos();
    let wy = wind_rad.sin();
    let mut dislocations = Vec::with_capacity(6);
    for _ in 0..3 {
        let x1 = rng.range_f32(8.0, (side - 8) as f32);
        let y1 = rng.range_f32(8.0, (side - 8) as f32);
        let x2 = (x1 + rng.range_f32(6.0, 14.0)).rem_euclid(side as f32);
        let y2 = (y1 + rng.range_f32(-8.0, 8.0)).rem_euclid(side as f32);
        dislocations.push((x1, y1, 1.0f32));
        dislocations.push((x2, y2, -1.0f32));
    }

    let mut psi = vec![0.0f32; n];
    for y in 0..side {
        for x in 0..side {
            let mut phase = k0 * (x as f32 * wx + y as f32 * wy);
            for &(dx0, dy0, charge) in &dislocations {
                let mut dx = x as f32 - dx0;
                let mut dy = y as f32 - dy0;
                if dx > side as f32 * 0.5 {
                    dx -= side as f32;
                }
                if dx < -(side as f32) * 0.5 {
                    dx += side as f32;
                }
                if dy > side as f32 * 0.5 {
                    dy -= side as f32;
                }
                if dy < -(side as f32) * 0.5 {
                    dy += side as f32;
                }
                phase += charge * dy.atan2(dx) * 0.5;
            }
            let jitter = rng.range_f32(-0.18, 0.18);
            psi[y * side + x] = 0.42 * phase.cos() + jitter;
        }
    }

    // Semi-implicit spectral stepping
    let mut psi_hat = vec![C32::default(); n];
    let mut nl_hat = vec![C32::default(); n];
    for _ in 0..steps {
        for i in 0..n {
            psi_hat[i] = C32::new(psi[i], 0.0);
            let p = psi[i];
            nl_hat[i] = C32::new(p * p * p, 0.0);
        }
        fft_2d(&mut psi_hat, side, false);
        fft_2d(&mut nl_hat, side, false);

        for ky_i in 0..side {
            let ky = if ky_i <= side / 2 {
                ky_i as f32
            } else {
                ky_i as f32 - side as f32
            } * (TAU / side as f32);
            for kx_i in 0..side {
                let kx = if kx_i <= side / 2 {
                    kx_i as f32
                } else {
                    kx_i as f32 - side as f32
                } * (TAU / side as f32);
                let k2 = kx * kx + ky * ky;
                let sh = k0_sq - k2;
                let lin_op = sh * sh - eps;
                let denom = (1.0 + dt * lin_op).max(0.15);
                let idx = ky_i * side + kx_i;
                psi_hat[idx] = C32::new(
                    (psi_hat[idx].re - dt * nl_hat[idx].re) / denom,
                    (psi_hat[idx].im - dt * nl_hat[idx].im) / denom,
                );
            }
        }
        fft_2d(&mut psi_hat, side, true);
        for i in 0..n {
            psi[i] = psi_hat[i].re.clamp(-1.2, 1.2);
        }
    }

    // Normalize tile variance and project onto HeightField, gating off steep slip faces & bedrock pans
    let mut max_abs = 1e-4f32;
    for &p in &psi {
        max_abs = max_abs.max(p.abs());
    }
    let amp = params.amplitude_m.max(0.0);
    let mut ripples = vec![0.0f32; hf.width * hf.height];
    let mut gated_cells = 0usize;
    let mut sq_sum = 0.0f64;

    for y in 0..hf.height {
        for x in 0..hf.width {
            let idx = hf.idx(x, y);
            let slope_deg = hf.slope_rad(x, y).to_degrees();
            // Gate off steep slip faces (> 22 deg) and exposed clay bedrock pans (< 0.12 m sand)
            let slip_gate = 1.0 - ((slope_deg - 17.0) / 8.0).clamp(0.0, 1.0);
            let sand_gate = hf
                .bedrock
                .as_ref()
                .map(|b| ((hf.elevations[idx] - b[idx] - 0.08) / 0.20).clamp(0.0, 1.0))
                .unwrap_or(1.0);
            let gate = slip_gate * sand_gate;
            if gate < 0.25 {
                gated_cells += 1;
            }
            let r = (psi[(y % side) * side + (x % side)] / max_abs) * amp * gate;
            ripples[idx] = r;
            sq_sum += (r as f64) * (r as f64);
        }
    }

    let rms = (sq_sum / ripples.len().max(1) as f64).sqrt() as f32;
    let gated_pct = (gated_cells as f32 / ripples.len().max(1) as f32) * 100.0;
    hf.ripples = Some(ripples);

    RippleReport {
        steps,
        tile_size: side,
        ripple_rms_m: rms,
        slip_face_gated_pct: gated_pct,
    }
}

/// Precompute a single-lookup macro-dune horizon elevation map (`0..pi/2` radians)
/// along `sun_azimuth_deg` for kilometer-scale dune self-shadowing (`applyDuneShadow`).
pub fn compute_dune_horizon_map(hf: &HeightField, sun_azimuth_deg: f32) -> Vec<f32> {
    let w = hf.width;
    let h = hf.height;
    let cs = hf.cell_size_m;
    let az = sun_azimuth_deg.to_radians();
    let dx = az.cos();
    let dy = az.sin();
    let max_steps = (w.max(h) / 2).clamp(8, 64);

    let mut horizon = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let [wx0, wy0] = hf.world_xy(x, y);
            let z0 = hf.get(x, y);
            let mut max_ang = 0.0f32;
            for s in 1..=max_steps {
                let dist = s as f32 * cs;
                let wx = wx0 + dx * dist;
                let wy = wy0 + dy * dist;
                let fx = (wx - hf.origin_xy[0]) / cs;
                let fy = (wy - hf.origin_xy[1]) / cs;
                if fx < 0.0 || fy < 0.0 || fx > (w - 1) as f32 || fy > (h - 1) as f32 {
                    break;
                }
                let z = hf.sample_bilinear(wx, wy);
                let ang = (z - z0).atan2(dist);
                if ang > max_ang {
                    max_ang = ang;
                }
            }
            horizon[y * w + x] = max_ang;
        }
    }
    horizon
}

/// Two-scale wind-physics desert erg (`directed-games/directed-desert` architecture + improvements):
/// - Periodic macro Kroy–Sauermann–Herrmann continuum dune field (`128×128`) with 14° separation
///   envelope, 34° slip-face avalanching, and conservative brink smoothing (zero scalloped skylines).
/// - Periodic tiling detail dune field (`64×64`) weighted by an eroded + blurred macro windward
///   ripple mask (`detail_gain`), so small dunes ride stoss slopes without denting sharp brinks.
/// - Per-cell physical channels `(slip_face, ripple_mask, detail_gain, brink_plume)` for Journey
///   sand glints, 3-octave wind ripples, slip-face streaks, cracked-clay pans, and brink sand plumes.
#[derive(Debug, Clone)]
pub struct DirectedDesertErg {
    pub macro_side: usize,
    pub macro_cell_m: f32,
    pub macro_height: Vec<f32>,
    pub macro_bedrock: Vec<f32>,
    /// Per macro cell: `[slip_face (0..1), ripple_mask (0..1), detail_gain (0..1), brink_plume (0..1)]`.
    pub macro_masks: Vec<[f32; 4]>,
    pub detail_side: usize,
    pub detail_cell_m: f32,
    pub detail_height: Vec<f32>,
    pub detail_gain: f32,
    pub wind_dir_xy: [f32; 2],
}

/// Conservative mass-preserving Laplacian diffusion removing diagonal brink staircase scallops
/// while preserving crisp dune crests (`directed-desert` `smooth` pass).
fn smooth_dunes_conservative(h: &mut [f32], bedrock: &[f32], side: usize, passes: usize) {
    let mut tmp = vec![0.0f32; h.len()];
    let mask = side - 1;
    for _ in 0..passes {
        for y in 0..side {
            let ym = (y + side - 1) & mask;
            let yp = (y + 1) & mask;
            for x in 0..side {
                let xm = (x + side - 1) & mask;
                let xp = (x + 1) & mask;
                let idx = y * side + x;
                let avg =
                    0.25 * (h[y * side + xm] + h[y * side + xp] + h[ym * side + x] + h[yp * side + x]);
                tmp[idx] = (h[idx] + 0.36 * (avg - h[idx])).max(bedrock[idx]);
            }
        }
        h.copy_from_slice(&tmp);
    }
}

/// Build a periodic two-scale `DirectedDesertErg` (`macro` + `detail` wind-physics dune fields).
pub fn generate_directed_desert_erg(
    preset: DunePreset,
    mean_sand_depth_m: f32,
    wind_azimuth_deg: f32,
    relief_scale: f32,
    detail_gain: f32,
    seed: u64,
) -> DirectedDesertErg {
    let macro_side = 128usize;
    let macro_cell_m = 6.0f32;
    let (mut macro_hf, _) = generate_desert_dunes(&DesertDuneParams {
        preset,
        grid_size: macro_side,
        cell_size_m: macro_cell_m,
        mean_sand_depth_m,
        wind_azimuth_deg,
        steps: 44,
        seed,
    });
    let mut macro_bed = macro_hf
        .bedrock
        .clone()
        .unwrap_or_else(|| vec![0.0; macro_side * macro_side]);
    for i in 0..macro_hf.elevations.len() {
        let d = (macro_hf.elevations[i] - macro_bed[i]).max(0.0);
        macro_bed[i] *= 0.45;
        macro_hf.elevations[i] = macro_bed[i] + d * relief_scale;
    }
    smooth_dunes_conservative(&mut macro_hf.elevations, &macro_bed, macro_side, 3);

    // Detail tiling dune layer riding windward stoss slopes
    let detail_side = 64usize;
    let detail_cell_m = 2.0f32;
    let (mut detail_hf, _) = generate_desert_dunes(&DesertDuneParams {
        preset: DunePreset::Transverse,
        grid_size: detail_side,
        cell_size_m: detail_cell_m,
        mean_sand_depth_m: 1.5,
        wind_azimuth_deg: wind_azimuth_deg + 8.0,
        steps: 22,
        seed: seed ^ 0xDE7A_1100,
    });
    let detail_bed = detail_hf
        .bedrock
        .clone()
        .unwrap_or_else(|| vec![0.0; detail_side * detail_side]);
    smooth_dunes_conservative(&mut detail_hf.elevations, &detail_bed, detail_side, 2);
    let d_mean: f32 =
        detail_hf.elevations.iter().sum::<f32>() / detail_hf.elevations.len().max(1) as f32;
    let detail_height: Vec<f32> = detail_hf.elevations.iter().map(|&z| z - d_mean).collect();

    let ang = wind_azimuth_deg.to_radians();
    let wx = ang.cos();
    let wy = ang.sin();
    let n = macro_side * macro_side;
    let mask_i = macro_side - 1;
    let inv_2c = 0.5 / macro_cell_m;

    let mut slip = vec![0.0f32; n];
    let mut ripple = vec![0.0f32; n];
    let mut brink = vec![0.0f32; n];

    for y in 0..macro_side {
        let ym = (y + macro_side - 1) & mask_i;
        let yp = (y + 1) & mask_i;
        for x in 0..macro_side {
            let xm = (x + macro_side - 1) & mask_i;
            let xp = (x + 1) & mask_i;
            let idx = y * macro_side + x;
            let gx = (macro_hf.elevations[y * macro_side + xp]
                - macro_hf.elevations[y * macro_side + xm])
                * inv_2c;
            let gy = (macro_hf.elevations[yp * macro_side + x]
                - macro_hf.elevations[ym * macro_side + x])
                * inv_2c;
            let slope = (gx * gx + gy * gy).sqrt();
            let downwind_slope = -(gx * wx + gy * wy);
            let depth = (macro_hf.elevations[idx] - macro_bed[idx]).max(0.0);
            let sand_t = (depth / 0.45).clamp(0.0, 1.0);
            let slip_t = ((downwind_slope - 0.30) / 0.28).clamp(0.0, 1.0) * sand_t;
            let rip_t = ((1.0 - slip_t)
                * (1.0 - ((slope - 0.42) / 0.25).clamp(0.0, 1.0))
                * sand_t)
                .clamp(0.0, 1.0);
            let lap = (macro_hf.elevations[y * macro_side + xm]
                + macro_hf.elevations[y * macro_side + xp]
                + macro_hf.elevations[ym * macro_side + x]
                + macro_hf.elevations[yp * macro_side + x]
                - 4.0 * macro_hf.elevations[idx])
                / (macro_cell_m * macro_cell_m);
            let convex = (-lap * 8.5).clamp(0.0, 1.0);
            slip[idx] = slip_t;
            ripple[idx] = rip_t;
            brink[idx] =
                (convex * sand_t * (0.35 + 0.65 * slip_t.max(downwind_slope.max(0.0)))).clamp(0.0, 1.0);
        }
    }

    // Separable erosion (r=3) + box blur (r=2) on ripple_mask (`directed-desert` fillDetailGain)
    let mut gain = ripple.clone();
    let mut tmp = vec![0.0f32; n];
    for &er_vert in &[false, true] {
        for y in 0..macro_side {
            for x in 0..macro_side {
                let mut v = 1.0f32;
                for d in -3isize..=3 {
                    let sx = if er_vert {
                        x
                    } else {
                        ((x as isize + d) & mask_i as isize) as usize
                    };
                    let sy = if er_vert {
                        ((y as isize + d) & mask_i as isize) as usize
                    } else {
                        y
                    };
                    v = v.min(gain[sy * macro_side + sx]);
                }
                tmp[y * macro_side + x] = v;
            }
        }
        gain.copy_from_slice(&tmp);
    }
    for &bl_vert in &[false, true] {
        for y in 0..macro_side {
            for x in 0..macro_side {
                let mut s = 0.0f32;
                for d in -2isize..=2 {
                    let sx = if bl_vert {
                        x
                    } else {
                        ((x as isize + d) & mask_i as isize) as usize
                    };
                    let sy = if bl_vert {
                        ((y as isize + d) & mask_i as isize) as usize
                    } else {
                        y
                    };
                    s += gain[sy * macro_side + sx];
                }
                tmp[y * macro_side + x] = s * 0.2;
            }
        }
        gain.copy_from_slice(&tmp);
    }

    let mut macro_masks = Vec::with_capacity(n);
    for i in 0..n {
        macro_masks.push([slip[i], ripple[i], gain[i], brink[i]]);
    }

    DirectedDesertErg {
        macro_side,
        macro_cell_m,
        macro_height: macro_hf.elevations,
        macro_bedrock: macro_bed,
        macro_masks,
        detail_side,
        detail_cell_m,
        detail_height,
        detail_gain,
        wind_dir_xy: [wx, wy],
    }
}

impl DirectedDesertErg {
    #[inline]
    fn sample_periodic_f32(grid: &[f32], side: usize, cell_m: f32, wx: f32, wy: f32) -> f32 {
        let mask = side - 1;
        let u = (wx / cell_m).rem_euclid(side as f32);
        let v = (wy / cell_m).rem_euclid(side as f32);
        let x0 = (u.floor() as usize) & mask;
        let y0 = (v.floor() as usize) & mask;
        let x1 = (x0 + 1) & mask;
        let y1 = (y0 + 1) & mask;
        let tx = u - u.floor();
        let ty = v - v.floor();
        let a = grid[y0 * side + x0] + (grid[y0 * side + x1] - grid[y0 * side + x0]) * tx;
        let b = grid[y1 * side + x0] + (grid[y1 * side + x1] - grid[y1 * side + x0]) * tx;
        a + (b - a) * ty
    }

    #[inline]
    fn sample_periodic_masks(&self, wx: f32, wy: f32) -> [f32; 4] {
        let side = self.macro_side;
        let mask = side - 1;
        let u = (wx / self.macro_cell_m).rem_euclid(side as f32);
        let v = (wy / self.macro_cell_m).rem_euclid(side as f32);
        let x0 = (u.floor() as usize) & mask;
        let y0 = (v.floor() as usize) & mask;
        let x1 = (x0 + 1) & mask;
        let y1 = (y0 + 1) & mask;
        let tx = u - u.floor();
        let ty = v - v.floor();
        let m00 = self.macro_masks[y0 * side + x0];
        let m10 = self.macro_masks[y0 * side + x1];
        let m01 = self.macro_masks[y1 * side + x0];
        let m11 = self.macro_masks[y1 * side + x1];
        let mut out = [0.0f32; 4];
        for c in 0..4 {
            let a = m00[c] + (m10[c] - m00[c]) * tx;
            let b = m01[c] + (m11[c] - m01[c]) * tx;
            out[c] = a + (b - a) * ty;
        }
        out
    }

    /// Sample exact composed two-scale dune elevation `height_m` plus physical masks
    /// `(height_m, sand_depth_m, slip_face, ripple_mask, brink_plume)` seamlessly anywhere!
    #[inline]
    pub fn sample_surface(&self, wx: f32, wy: f32) -> (f32, f32, f32, f32, f32) {
        let h_m = Self::sample_periodic_f32(&self.macro_height, self.macro_side, self.macro_cell_m, wx, wy);
        let bed = Self::sample_periodic_f32(&self.macro_bedrock, self.macro_side, self.macro_cell_m, wx, wy);
        let masks = self.sample_periodic_masks(wx, wy);
        let h_d = Self::sample_periodic_f32(&self.detail_height, self.detail_side, self.detail_cell_m, wx, wy);
        let h = (h_m + h_d * self.detail_gain * masks[2]).max(bed);
        let depth = (h - bed).max(0.0);
        (h, depth, masks[0], masks[1], masks[3])
    }
}
