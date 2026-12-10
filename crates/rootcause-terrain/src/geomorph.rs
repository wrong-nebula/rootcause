//! PALIMPSEST Geomorphometry Suite:
//! - Tarboton (1997) continuous $D_\infty$ flow direction & upslope drainage area
//! - Zakšek et al. (2011) 16-azimuth Sky-View Factor (SVF)
//! - Yokoyama et al. (2002) Positive/Negative Openness ($\Phi_L, \Psi_L, I_L$)
//! - Chiba et al. (2008) Red Relief Image Map (RRIM)
//! - Hesse (2010) Local Relief Model (LRM)

use crate::HeightField;
use serde::{Deserialize, Serialize};
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// Tarboton (1997) 8 triangular facets around cell `e0`:
/// `(e1_dx, e1_dy, e2_dx, e2_dy, af_sign, ac_quadrant)`
/// such that global flow angle (CCW from +X East) is `af * r + ac * pi/2`.
const TARBOTON_FACETS: [(isize, isize, isize, isize, f32, f32); 8] = [
    (1, 0, 1, 1, 1.0, 0.0),    // Facet 0: E  -> NE [0, pi/4]
    (0, 1, 1, 1, -1.0, 1.0),   // Facet 1: N  -> NE [pi/4, pi/2]
    (0, 1, -1, 1, 1.0, 1.0),   // Facet 2: N  -> NW [pi/2, 3pi/4]
    (-1, 0, -1, 1, -1.0, 2.0), // Facet 3: W  -> NW [3pi/4, pi]
    (-1, 0, -1, -1, 1.0, 2.0), // Facet 4: W  -> SW [pi, 5pi/4]
    (0, -1, -1, -1, -1.0, 3.0),// Facet 5: S  -> SW [5pi/4, 3pi/2]
    (0, -1, 1, -1, 1.0, 3.0),  // Facet 6: S  -> SE [3pi/2, 7pi/4]
    (1, 0, 1, -1, -1.0, 4.0),  // Facet 7: E  -> SE [7pi/4, 2pi]
];

/// Output of Tarboton (1997) continuous $D_\infty$ flow analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DInfFlow {
    /// Flow azimuth in radians `[0, 2*pi)` CCW from `+X` East (`-1.0` for flat/boundary).
    pub flow_angle_rad: Vec<f32>,
    /// Maximum facet downslope tangent `dz/ds`.
    pub flow_slope: Vec<f32>,
    /// Accumulated upslope contributing area in $\text{m}^2$.
    pub upslope_area_m2: Vec<f32>,
    /// Natural log of contributing area normalized by cell area (`ln(A / A_cell)`).
    pub log_flow_area: Vec<f32>,
}

/// Compute Tarboton (1997) continuous $D_\infty$ flow direction and proportional upslope area.
pub fn compute_dinf_flow(hf: &HeightField) -> DInfFlow {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let d1 = hf.cell_size_m;
    let d2 = hf.cell_size_m;
    let diag = (d1 * d1 + d2 * d2).sqrt();
    let cell_area = d1 * d1;

    let mut flow_angle_rad = vec![-1.0f32; n];
    let mut flow_slope = vec![0.0f32; n];
    // Per cell: two receiver indices + proportional weights `(i1, w1, i2, w2)`
    let mut routing: Vec<(usize, f32, usize, f32)> = vec![(0, 0.0, 0, 0.0); n];

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if x == 0 || y == 0 || x == w - 1 || y == h - 1 {
                continue;
            }
            let e0 = hf.elevations[idx];
            let mut best_s = 0.0f32;
            let mut best_angle = -1.0f32;
            let mut best_route = (idx, 0.0, idx, 0.0);

            for &(dx1, dy1, dx2, dy2, af, ac) in &TARBOTON_FACETS {
                let i1 = (y as isize + dy1) as usize * w + (x as isize + dx1) as usize;
                let i2 = (y as isize + dy2) as usize * w + (x as isize + dx2) as usize;
                let e1 = hf.elevations[i1];
                let e2 = hf.elevations[i2];

                let s1 = (e0 - e1) / d1;
                let s2 = (e1 - e2) / d2;
                let (r, s) = if s1 <= 0.0 && (e0 - e2) <= 0.0 {
                    continue;
                } else {
                    let r_raw = s2.atan2(s1);
                    if r_raw < 0.0 {
                        (0.0, s1)
                    } else if r_raw > FRAC_PI_4 {
                        (FRAC_PI_4, (e0 - e2) / diag)
                    } else {
                        (r_raw, (s1 * s1 + s2 * s2).sqrt())
                    }
                };

                if s > best_s {
                    best_s = s;
                    let mut ang = af * r + ac * FRAC_PI_2;
                    if ang < 0.0 {
                        ang += TAU;
                    }
                    if ang >= TAU {
                        ang -= TAU;
                    }
                    best_angle = ang;
                    let w2 = (r / FRAC_PI_4).clamp(0.0, 1.0);
                    let w1 = 1.0 - w2;
                    best_route = (i1, w1, i2, w2);
                }
            }

            if best_s > 0.0 {
                flow_angle_rad[idx] = best_angle;
                flow_slope[idx] = best_s;
                routing[idx] = best_route;
            }
        }
    }

    // Topological accumulation in descending elevation order
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        hf.elevations[b]
            .total_cmp(&hf.elevations[a])
            .then_with(|| a.cmp(&b))
    });

    let mut area = vec![cell_area; n];
    for &idx in &order {
        if flow_slope[idx] <= 0.0 {
            continue;
        }
        let (i1, w1, i2, w2) = routing[idx];
        let a = area[idx];
        if w1 > 0.0 && hf.elevations[i1] < hf.elevations[idx] {
            area[i1] += a * w1;
        }
        if w2 > 0.0 && hf.elevations[i2] < hf.elevations[idx] {
            area[i2] += a * w2;
        }
    }

    let log_flow_area: Vec<f32> = area.iter().map(|&a| (a / cell_area).max(1.0).ln()).collect();

    DInfFlow {
        flow_angle_rad,
        flow_slope,
        upslope_area_m2: area,
        log_flow_area,
    }
}

/// Zakšek et al. (2011) Sky-View Factor (`1.0` = flat/open sky, `0.0` = fully enclosed pit).
///
/// Integrates maximum positive horizon elevation angle $\gamma_k$ across `azimuths`
/// directions (default `16`) up to `radius_m`: $\text{SVF} = 1 - \frac{1}{N}\sum \sin\gamma_k$.
pub fn compute_svf(hf: &HeightField, radius_m: f32, azimuths: usize) -> Vec<f32> {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let az_count = azimuths.max(8);
    let cs = hf.cell_size_m;
    let step_len = cs * 0.5;
    let max_steps = ((radius_m / step_len).ceil() as usize).clamp(4, 128);

    let dirs: Vec<(f32, f32)> = (0..az_count)
        .map(|k| {
            let ang = (k as f32) * TAU / (az_count as f32);
            (ang.cos(), ang.sin())
        })
        .collect();

    let mut svf = vec![1.0f32; n];
    let eval_row = |y: usize, row_out: &mut [f32]| {
        for (x, out_cell) in row_out.iter_mut().enumerate() {
            let [wx0, wy0] = hf.world_xy(x, y);
            let z0 = hf.get(x, y);
            let mut sum_sin = 0.0f32;

            for &(dx, dy) in &dirs {
                let mut max_tan = 0.0f32;
                // Start at dist = cs (s = 2) to avoid sub-cell bilinear bulge at sharp local extrema
                for s in 2..=max_steps {
                    let dist = s as f32 * step_len;
                    let wx = wx0 + dx * dist;
                    let wy = wy0 + dy * dist;
                    // Stop once ray leaves grid bounds
                    let fx = (wx - hf.origin_xy[0]) / cs;
                    let fy = (wy - hf.origin_xy[1]) / cs;
                    if fx < 0.0 || fy < 0.0 || fx > (w - 1) as f32 || fy > (h - 1) as f32 {
                        break;
                    }
                    let z = hf.sample_bilinear(wx, wy);
                    let tan_g = (z - z0) / dist;
                    if tan_g > max_tan {
                        max_tan = tan_g;
                    }
                }
                // sin(atan(t)) = t / sqrt(1 + t^2)
                sum_sin += max_tan / (1.0 + max_tan * max_tan).sqrt();
            }

            *out_cell = (1.0 - sum_sin / az_count as f32).clamp(0.0, 1.0);
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    if n >= 1024 && w > 0 {
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
            .clamp(1, 8);
        if threads > 1 {
            let rows_per_chunk = h.div_ceil(threads).max(1);
            std::thread::scope(|scope| {
                let eval_ref = &eval_row;
                for (chunk_idx, chunk) in svf.chunks_mut(rows_per_chunk * w).enumerate() {
                    let y0 = chunk_idx * rows_per_chunk;
                    scope.spawn(move || {
                        for (dy, row) in chunk.chunks_exact_mut(w).enumerate() {
                            eval_ref(y0 + dy, row);
                        }
                    });
                }
            });
            return svf;
        }
    }

    for (y, row) in svf.chunks_exact_mut(w.max(1)).enumerate() {
        if w > 0 {
            eval_row(y, row);
        }
    }
    svf
}

/// Yokoyama et al. (2002) Positive & Negative Openness + Differential Openness $I_L$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpennessMap {
    /// Positive openness $\Phi_L$ in radians `[0, pi]` (high on ridges/peaks).
    pub positive_rad: Vec<f32>,
    /// Negative openness $\Psi_L$ in radians `[0, pi]` (high in valleys/pits).
    pub negative_rad: Vec<f32>,
    /// Differential openness $I_L = (\Phi_L - \Psi_L) / 2$ (Chiba RRIM convexity channel).
    pub differential_rad: Vec<f32>,
}

/// Compute Yokoyama et al. (2002) 8-azimuth positive, negative, and differential openness.
pub fn compute_openness(hf: &HeightField, radius_m: f32) -> OpennessMap {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let cs = hf.cell_size_m;
    let max_steps = ((radius_m / cs).ceil() as usize).clamp(2, 48);

    let dirs: [(f32, f32); 8] = [
        (1.0, 0.0),
        (std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2),
        (0.0, 1.0),
        (-std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2),
        (-1.0, 0.0),
        (-std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2),
        (0.0, -1.0),
        (std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2),
    ];

    let mut positive_rad = vec![FRAC_PI_2; n];
    let mut negative_rad = vec![FRAC_PI_2; n];
    let mut differential_rad = vec![0.0f32; n];

    let eval_row = |y: usize, pos_row: &mut [f32], neg_row: &mut [f32], diff_row: &mut [f32]| {
        for x in 0..w {
            let [wx0, wy0] = hf.world_xy(x, y);
            let z0 = hf.get(x, y);
            let mut sum_pos = 0.0f32;
            let mut sum_neg = 0.0f32;

            for &(dx, dy) in &dirs {
                let mut max_elev = -FRAC_PI_2;
                let mut min_elev = FRAC_PI_2;
                let mut hit_any = false;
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
                    let beta = (z - z0).atan2(dist);
                    if beta > max_elev {
                        max_elev = beta;
                    }
                    if beta < min_elev {
                        min_elev = beta;
                    }
                    hit_any = true;
                }
                if hit_any {
                    sum_pos += (FRAC_PI_2 - max_elev).clamp(0.0, PI);
                    sum_neg += (FRAC_PI_2 + min_elev).clamp(0.0, PI);
                } else {
                    sum_pos += FRAC_PI_2;
                    sum_neg += FRAC_PI_2;
                }
            }
            let pos = sum_pos / 8.0;
            let neg = sum_neg / 8.0;
            pos_row[x] = pos;
            neg_row[x] = neg;
            diff_row[x] = 0.5 * (pos - neg);
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    let ran_parallel = if n >= 1024 && w > 0 {
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
            .clamp(1, 8);
        if threads > 1 {
            let rows_per_chunk = h.div_ceil(threads).max(1);
            let chunk_len = rows_per_chunk * w;
            std::thread::scope(|scope| {
                let eval_ref = &eval_row;
                for (chunk_idx, ((p_ch, n_ch), d_ch)) in positive_rad
                    .chunks_mut(chunk_len)
                    .zip(negative_rad.chunks_mut(chunk_len))
                    .zip(differential_rad.chunks_mut(chunk_len))
                    .enumerate()
                {
                    let y0 = chunk_idx * rows_per_chunk;
                    scope.spawn(move || {
                        for (dy, ((pr, nr), dr)) in p_ch
                            .chunks_exact_mut(w)
                            .zip(n_ch.chunks_exact_mut(w))
                            .zip(d_ch.chunks_exact_mut(w))
                            .enumerate()
                        {
                            eval_ref(y0 + dy, pr, nr, dr);
                        }
                    });
                }
            });
            true
        } else {
            false
        }
    } else {
        false
    };
    #[cfg(target_arch = "wasm32")]
    let ran_parallel = false;

    if !ran_parallel && w > 0 {
        for y in 0..h {
            let r0 = y * w;
            let r1 = r0 + w;
            eval_row(
                y,
                &mut positive_rad[r0..r1],
                &mut negative_rad[r0..r1],
                &mut differential_rad[r0..r1],
            );
        }
    }

    OpennessMap {
        positive_rad,
        negative_rad,
        differential_rad,
    }
}

/// Hesse (2010) Local Relief Model (LRM): elevation minus smoothed macro trend.
pub fn compute_lrm(hf: &HeightField, kernel_radius_cells: usize) -> Vec<f32> {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let r = kernel_radius_cells.clamp(1, 24) as isize;

    let mut tmp = vec![0.0f32; n];
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for dx in -r..=r {
                let xx = (x as isize + dx).clamp(0, (w - 1) as isize) as usize;
                sum += hf.elevations[y * w + xx];
                cnt += 1.0;
            }
            tmp[y * w + x] = sum / cnt;
        }
    }

    let mut lrm = vec![0.0f32; n];
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for dy in -r..=r {
                let yy = (y as isize + dy).clamp(0, (h - 1) as isize) as usize;
                sum += tmp[yy * w + x];
                cnt += 1.0;
            }
            let trend = sum / cnt;
            lrm[y * w + x] = hf.elevations[y * w + x] - trend;
        }
    }
    lrm
}

/// Chiba et al. (2008) Red Relief Image Map (RRIM) RGBA pixels (`width * height * 4`).
/// Zero illumination bias: brightness encodes differential openness (ridges bright, gullies dark),
/// crimson saturation encodes local slope angle (`0°` neutral → `50°+` deep red).
pub fn compute_rrim_rgba(hf: &HeightField, openness: &OpennessMap) -> Vec<u8> {
    let w = hf.width;
    let h = hf.height;
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            // Differential openness typically spans [-0.45, +0.45] rad
            let diff_norm = ((openness.differential_rad[idx] / 0.42) * 0.5 + 0.5).clamp(0.05, 0.98);
            let slope_deg = hf.slope_rad(x, y).to_degrees();
            let red_sat = (slope_deg / 48.0).clamp(0.0, 1.0);

            let lum = diff_norm;
            let r = (lum * (1.0 - 0.12 * red_sat) + 0.20 * red_sat).clamp(0.0, 1.0);
            let g = (lum * (1.0 - 0.82 * red_sat)).clamp(0.0, 1.0);
            let b = (lum * (1.0 - 0.86 * red_sat)).clamp(0.0, 1.0);

            let p = idx * 4;
            rgba[p] = (r * 255.0).round() as u8;
            rgba[p + 1] = (g * 255.0).round() as u8;
            rgba[p + 2] = (b * 255.0).round() as u8;
            rgba[p + 3] = 255;
        }
    }
    rgba
}

/// Aggregated geomorphometry telemetry & diagnostic layers for a `HeightField`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeomorphSuite {
    pub dinf: DInfFlow,
    pub svf: Vec<f32>,
    pub openness: OpennessMap,
    pub lrm: Vec<f32>,
    pub mean_svf: f32,
    pub max_upslope_area_m2: f32,
}

impl GeomorphSuite {
    pub fn compute(hf: &HeightField) -> Self {
        let diag_r = (hf.cell_size_m * 12.0).max(20.0);
        let dinf = compute_dinf_flow(hf);
        let svf = compute_svf(hf, diag_r, 16);
        let openness = compute_openness(hf, diag_r);
        let lrm = compute_lrm(hf, 5);
        let mean_svf = svf.iter().copied().sum::<f32>() / svf.len().max(1) as f32;
        let max_upslope_area_m2 = dinf.upslope_area_m2.iter().copied().fold(0.0f32, f32::max);
        Self {
            dinf,
            svf,
            openness,
            lrm,
            mean_svf,
            max_upslope_area_m2,
        }
    }
}
