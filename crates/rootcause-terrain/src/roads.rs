//! Terrain-Following Switchback Roads, Mountain Trails & River Fords (`road_network`).
//!
//! Uses deterministic slope-penalized Dijkstra pathfinding on a `HeightField` (8-neighbor +
//! knight-move 16-neighbor directions for smooth natural switchback angles), penalizes slopes
//! exceeding `max_grade_deg` and deep water cells, grades a smooth cut-and-fill roadbed into
//! a cloned/mutated `HeightField` with Roering aging, computes a continuous road-clearance mask
//! (`0..1`) for `rootcause-eco`, and generates a terrain-snapped road/bridge ribbon `FloraMesh`.

use crate::erosion::{roering_soil_creep, RoeringCreepParams};
use crate::water::GeneratedWaterNetwork;
use crate::HeightField;
use glam::Vec3;
use rootcause_core::{AlphaMode, FloraMesh, MaterialSpec, MeshPrimitive, Vertex};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Surface material style for generated roads & mountain trails.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoadStyle {
    Gravel,
    DirtTrail,
    Cobble,
    Asphalt,
}

impl RoadStyle {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "gravel" | "road" | "alpine" => Some(Self::Gravel),
            "dirt" | "trail" | "dirt_trail" | "path" => Some(Self::DirtTrail),
            "cobble" | "stone" | "roman" => Some(Self::Cobble),
            "asphalt" | "paved" => Some(Self::Asphalt),
            _ => None,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Gravel => "gravel",
            Self::DirtTrail => "dirt_trail",
            Self::Cobble => "cobble",
            Self::Asphalt => "asphalt",
        }
    }
}

/// Parameters controlling switchback road / trail pathfinding and earthwork grading.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoadNetworkParams {
    /// Start world `(x, y)` in meters (`None` = automatic southwest valley entry).
    pub start_xy_m: Option<[f32; 2]>,
    /// End world `(x, y)` in meters (`None` = automatic northeast mountain pass / shoulder).
    pub end_xy_m: Option<[f32; 2]>,
    /// Roadway surface width in meters (default `4.5`).
    pub width_m: f32,
    /// Target maximum comfortable road grade in degrees (default `12.0` -> ~21% grade; steeper triggers switchbacks).
    pub max_grade_deg: f32,
    /// Road surface archetype (`gravel`, `dirt_trail`, `cobble`, `asphalt`).
    pub style: RoadStyle,
    /// Whether to grade a cut-and-fill embankment into the terrain heightfield copy (default `true`).
    pub carve_earthworks: bool,
    /// Roering soil-creep embankment aging duration in years (default `35.0`).
    pub age_years: f32,
}

impl Default for RoadNetworkParams {
    fn default() -> Self {
        Self {
            start_xy_m: None,
            end_xy_m: None,
            width_m: 4.5,
            max_grade_deg: 12.0,
            style: RoadStyle::Gravel,
            carve_earthworks: true,
            age_years: 35.0,
        }
    }
}

/// Quantitative road engineering summary emitted by `inspect(name, "road")`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoadReport {
    pub style: RoadStyle,
    pub total_length_m: f32,
    pub waypoints: usize,
    pub max_grade_deg: f32,
    pub mean_grade_deg: f32,
    pub switchback_turns: usize,
    pub bridge_segments: usize,
    pub cleared_cells: usize,
    pub start_xy_m: [f32; 2],
    pub end_xy_m: [f32; 2],
}

/// Complete generated road/trail output: centerline, terrain-clearance mask, graded terrain copy,
/// engineering report, and terrain-snapped road/bridge ribbon `FloraMesh`.
#[derive(Debug, Clone)]
pub struct GeneratedRoadNetwork {
    pub width: usize,
    pub height: usize,
    pub cell_size_m: f32,
    pub centerline_xyz: Vec<[f32; 3]>,
    pub is_bridge: Vec<bool>,
    /// Per-cell road clearance mask (`0.0` = forest ok, `1.0` = roadway center) aligned with `HeightField`.
    pub road_mask: Vec<f32>,
    /// Copy of input `HeightField` with cut-and-fill roadbed graded in (when `carve_earthworks == true`).
    pub graded_heightfield: HeightField,
    pub report: RoadReport,
    pub mesh: FloraMesh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NodeState {
    cost_q: u64,
    idx: usize,
}

impl Ord for NodeState {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost_q.cmp(&self.cost_q).then_with(|| other.idx.cmp(&self.idx))
    }
}

impl PartialOrd for NodeState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Find a natural switchback road/trail across `hf`, optionally bridging/fording `water`,
/// grade the roadbed into a terrain copy, build the `road_mask`, and emit a snapped `FloraMesh`.
pub fn generate_road_network(
    name: &str,
    hf: &HeightField,
    water: Option<&GeneratedWaterNetwork>,
    params: &RoadNetworkParams,
) -> GeneratedRoadNetwork {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let cs = hf.cell_size_m;

    let world_to_grid = |xy: [f32; 2]| -> (usize, usize) {
        let gx = ((xy[0] - hf.origin_xy[0]) / cs).round().clamp(1.0, (w - 2) as f32) as usize;
        let gy = ((xy[1] - hf.origin_xy[1]) / cs).round().clamp(1.0, (h - 2) as f32) as usize;
        (gx, gy)
    };

    // Automatic endpoints when omitted: southwest lower bench -> northeast upper saddle
    let (sx, sy) = if let Some(sxy) = params.start_xy_m {
        world_to_grid(sxy)
    } else {
        ((w / 8).clamp(1, w - 2), (h / 8).clamp(1, h - 2))
    };
    let (ex, ey) = if let Some(exy) = params.end_xy_m {
        world_to_grid(exy)
    } else {
        ((w * 7 / 8).clamp(1, w - 2), (h * 7 / 8).clamp(1, h - 2))
    };

    let start_idx = sy * w + sx;
    let end_idx = ey * w + ex;

    // 16-neighbor offsets (8 cardinal/diagonal + 8 knight moves) for smooth switchback angles
    const DIRS: [(isize, isize); 16] = [
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (1, -1), (-1, 1), (-1, -1),
        (2, 1), (2, -1), (-2, 1), (-2, -1),
        (1, 2), (-1, 2), (1, -2), (-1, -2),
    ];

    let max_grade_tan = params.max_grade_deg.clamp(3.0, 35.0).to_radians().tan();
    let mut dist = vec![f64::INFINITY; n];
    let mut prev = vec![usize::MAX; n];
    let mut heap = BinaryHeap::with_capacity(n / 2);

    dist[start_idx] = 0.0;
    heap.push(NodeState { cost_q: 0, idx: start_idx });

    while let Some(NodeState { cost_q, idx }) = heap.pop() {
        let d_cur = cost_q as f64 * 1e-4;
        if d_cur > dist[idx] + 1e-3 {
            continue;
        }
        if idx == end_idx {
            break;
        }
        let cx = (idx % w) as isize;
        let cy = (idx / w) as isize;
        let z0 = hf.elevations[idx];

        for &(dx, dy) in &DIRS {
            let nx = cx + dx;
            let ny = cy + dy;
            if nx < 1 || nx >= (w as isize - 1) || ny < 1 || ny >= (h as isize - 1) {
                continue;
            }
            let nidx = ny as usize * w + nx as usize;
            let horiz = ((dx * dx + dy * dy) as f32).sqrt() * cs;
            let z1 = hf.elevations[nidx];
            let grade = (z1 - z0).abs() / horiz.max(1e-3);

            // Steep-grade penalty forces realistic switchbacks instead of straight cliff climbs
            let excess = (grade - max_grade_tan).max(0.0);
            let grade_mult = 1.0 + (grade / max_grade_tan).powf(2.0) * 1.4 + excess * excess * 48.0;

            // Cross-slope sidehill penalty (avoids narrow knife-edge cliffs)
            let [gx, gy] = hf.gradient(nx as usize, ny as usize);
            let local_slope = (gx * gx + gy * gy).sqrt();
            let cliff_mult = if local_slope > 0.72 {
                1.0 + (local_slope - 0.72) * 18.0
            } else {
                1.0
            };

            // Water crossing penalty: strongly avoids deep lakes while allowing narrow river bridges
            let water_pen = if let Some(wn) = water {
                let d = wn.depth_m.get(nidx).copied().unwrap_or(0.0);
                if d > 1.8 {
                    14.0 + d * 8.0
                } else if d > 0.05 {
                    3.2 + d * 2.5
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let step_cost = horiz as f64 * (grade_mult as f64 * cliff_mult as f64 + water_pen as f64);
            let cand = dist[idx] + step_cost;
            if cand < dist[nidx] {
                dist[nidx] = cand;
                prev[nidx] = idx;
                heap.push(NodeState {
                    cost_q: (cand.min(1e12) * 1e4) as u64,
                    idx: nidx,
                });
            }
        }
    }

    // Reconstruct raw grid path
    let mut raw_pts: Vec<[f32; 2]> = Vec::new();
    let mut cur = end_idx;
    if prev[cur] != usize::MAX || cur == start_idx {
        while cur != usize::MAX {
            let x = cur % w;
            let y = cur / w;
            raw_pts.push(hf.world_xy(x, y));
            if cur == start_idx {
                break;
            }
            cur = prev[cur];
        }
        raw_pts.reverse();
    } else {
        // Fallback straight corridor if unreachable
        let sxy = hf.world_xy(sx, sy);
        let exy = hf.world_xy(ex, ey);
        for k in 0..=24 {
            let t = k as f32 / 24.0;
            raw_pts.push([sxy[0] + (exy[0] - sxy[0]) * t, sxy[1] + (exy[1] - sxy[1]) * t]);
        }
    }

    // 2. Chaikin corner-cutting smoothing (2 passes) for graceful highway / trail curves
    let mut smooth_xy = raw_pts;
    for _ in 0..2 {
        if smooth_xy.len() < 3 {
            break;
        }
        let mut next = Vec::with_capacity(smooth_xy.len() * 2);
        next.push(smooth_xy[0]);
        for pair in smooth_xy.windows(2) {
            let a = pair[0];
            let b = pair[1];
            next.push([a[0] * 0.75 + b[0] * 0.25, a[1] * 0.75 + b[1] * 0.25]);
            next.push([a[0] * 0.25 + b[0] * 0.75, a[1] * 0.25 + b[1] * 0.75]);
        }
        next.push(*smooth_xy.last().unwrap());
        smooth_xy = next;
    }

    // 3. Build graded heightfield + road_mask + vertical profile smoothing
    let mut graded = hf.clone();
    let half_w = (params.width_m * 0.5).clamp(0.75, 16.0);
    let shoulder_w = half_w + cs * 1.15;

    let mut centerline_xyz: Vec<[f32; 3]> = smooth_xy
        .iter()
        .map(|&[wx, wy]| {
            let wz = hf.sample_unreal_triangles(wx as f64, wy as f64) as f32;
            [wx, wy, wz]
        })
        .collect();

    // Smooth longitudinal road elevation (3 passes) so vertical grades flow gently
    for _ in 0..3 {
        let prev_z: Vec<f32> = centerline_xyz.iter().map(|p| p[2]).collect();
        for i in 1..centerline_xyz.len().saturating_sub(1) {
            centerline_xyz[i][2] = prev_z[i - 1] * 0.25 + prev_z[i] * 0.5 + prev_z[i + 1] * 0.25;
        }
    }

    // Elevate bridge segments cleanly over water surface
    let mut is_bridge = vec![false; centerline_xyz.len()];
    if let Some(wn) = water {
        for (i, p) in centerline_xyz.iter_mut().enumerate() {
            let (gx, gy) = world_to_grid([p[0], p[1]]);
            let ci = gy * w + gx;
            if wn.depth_m[ci] > 0.12 {
                is_bridge[i] = true;
                p[2] = p[2].max(wn.surface_z_m[ci] + 0.65);
            }
        }
    }

    // Compute road_mask & grade cut-and-fill embankment into `graded`
    let mut road_mask = vec![0.0f32; n];
    let mut cleared_cells = 0usize;
    let margin_sq = (shoulder_w + cs).powi(2);

    for y in 0..h {
        for x in 0..w {
            let [wx, wy] = hf.world_xy(x, y);
            let mut best_d2 = margin_sq;
            let mut best_z = hf.get(x, y);
            let mut best_bridge = false;

            for seg in 0..centerline_xyz.len().saturating_sub(1) {
                let a = centerline_xyz[seg];
                let b = centerline_xyz[seg + 1];
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let l2 = dx * dx + dy * dy;
                let t = if l2 > 1e-6 {
                    (((wx - a[0]) * dx + (wy - a[1]) * dy) / l2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let px = a[0] + dx * t;
                let py = a[1] + dy * t;
                let d2 = (wx - px) * (wx - px) + (wy - py) * (wy - py);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_z = a[2] + (b[2] - a[2]) * t;
                    best_bridge = is_bridge[seg] || is_bridge[seg + 1];
                }
            }

            if best_d2 < margin_sq {
                let d = best_d2.sqrt();
                let idx = y * w + x;
                let mask_val = if d <= half_w {
                    1.0
                } else {
                    let u = ((d - half_w) / (shoulder_w - half_w).max(1e-3)).clamp(0.0, 1.0);
                    let s = u * u * (3.0 - 2.0 * u);
                    1.0 - s
                };
                road_mask[idx] = mask_val;
                if mask_val > 0.2 {
                    cleared_cells += 1;
                }
                if params.carve_earthworks && !best_bridge && mask_val > 0.0 {
                    let z_old = graded.elevations[idx];
                    graded.elevations[idx] = z_old + (best_z - z_old) * mask_val;
                }
            }
        }
    }

    if params.carve_earthworks && params.age_years > 1.0 {
        roering_soil_creep(
            &mut graded,
            &RoeringCreepParams {
                diffusivity_k: 0.01,
                critical_slope_sc: 1.25,
                duration_yr: params.age_years.clamp(1.0, 200.0),
                max_steps: 40,
            },
        );
    }

    // Re-snap non-bridge road centerline to graded terrain so ribbon sits flush (+0.08m lift)
    for (i, p) in centerline_xyz.iter_mut().enumerate() {
        if !is_bridge[i] {
            p[2] = graded.sample_unreal_triangles(p[0] as f64, p[1] as f64) as f32;
        }
    }

    // 4. Compute quantitative road telemetry (length, grades, switchback turns)
    let mut total_length_m = 0.0f32;
    let mut max_grade_deg = 0.0f32;
    let mut grade_sum = 0.0f32;
    let mut grade_cnt = 0usize;
    let mut switchback_turns = 0usize;
    let mut turn_accum = 0.0f32;
    let mut prev_dir: Option<[f32; 2]> = None;

    for pair in centerline_xyz.windows(2) {
        let dx = pair[1][0] - pair[0][0];
        let dy = pair[1][1] - pair[0][1];
        let dz = pair[1][2] - pair[0][2];
        let h_len = (dx * dx + dy * dy).sqrt();
        let len = (h_len * h_len + dz * dz).sqrt();
        total_length_m += len;
        if h_len > 1e-3 {
            let g_deg = (dz.abs() / h_len).atan().to_degrees();
            max_grade_deg = max_grade_deg.max(g_deg);
            grade_sum += g_deg;
            grade_cnt += 1;

            let dir = [dx / h_len, dy / h_len];
            if let Some(pd) = prev_dir {
                let dot = (pd[0] * dir[0] + pd[1] * dir[1]).clamp(-1.0, 1.0);
                let ang = dot.acos().to_degrees();
                turn_accum += ang;
                if turn_accum >= 85.0 {
                    switchback_turns += 1;
                    turn_accum = 0.0;
                }
            }
            prev_dir = Some(dir);
        }
    }

    let bridge_segments = is_bridge.iter().filter(|&&b| b).count();
    let mesh = build_road_ribbon_mesh(name, &centerline_xyz, &is_bridge, half_w, params.style);

    let report = RoadReport {
        style: params.style,
        total_length_m,
        waypoints: centerline_xyz.len(),
        max_grade_deg,
        mean_grade_deg: grade_sum / grade_cnt.max(1) as f32,
        switchback_turns,
        bridge_segments,
        cleared_cells,
        start_xy_m: [centerline_xyz[0][0], centerline_xyz[0][1]],
        end_xy_m: [
            centerline_xyz.last().unwrap()[0],
            centerline_xyz.last().unwrap()[1],
        ],
    };

    GeneratedRoadNetwork {
        width: w,
        height: h,
        cell_size_m: cs,
        centerline_xyz,
        is_bridge,
        road_mask,
        graded_heightfield: graded,
        report,
        mesh,
    }
}

fn build_road_ribbon_mesh(
    name: &str,
    pts: &[[f32; 3]],
    is_bridge: &[bool],
    half_w: f32,
    style: RoadStyle,
) -> FloraMesh {
    let mut mesh = FloraMesh::new();
    let (base_rgb, edge_rgb, rough) = match style {
        RoadStyle::Gravel => ([0.52, 0.49, 0.43], [0.38, 0.36, 0.29], 0.90),
        RoadStyle::DirtTrail => ([0.44, 0.35, 0.25], [0.30, 0.29, 0.20], 0.94),
        RoadStyle::Cobble => ([0.48, 0.47, 0.46], [0.34, 0.34, 0.32], 0.82),
        RoadStyle::Asphalt => ([0.20, 0.21, 0.23], [0.42, 0.41, 0.38], 0.72),
    };
    let bridge_rgb = [0.42, 0.32, 0.22]; // timber/stone bridge deck

    mesh.materials.push(MaterialSpec {
        name: format!("{name}_{}_road_mat", style.slug()),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: rough,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: true,
        texture_index: None,
    });

    let mut prim = MeshPrimitive::new(name, 0, false);
    if pts.len() < 2 {
        mesh.primitives.push(prim);
        return mesh;
    }

    // 4-vertex cross section per station: [left_shoulder, left_lane, right_lane, right_shoulder]
    let offsets = [-half_w * 1.15, -half_w * 0.75, half_w * 0.75, half_w * 1.15];
    let z_lifts = [-0.04, 0.08, 0.08, -0.04];
    let u_vals = [0.0f32, 0.18, 0.82, 1.0];

    let mut dist_s = 0.0f32;
    for i in 0..pts.len() {
        let p = Vec3::from_array(pts[i]);
        let tan = if i == 0 {
            Vec3::from_array(pts[1]) - p
        } else if i + 1 == pts.len() {
            p - Vec3::from_array(pts[i - 1])
        } else {
            Vec3::from_array(pts[i + 1]) - Vec3::from_array(pts[i - 1])
        };
        if i > 0 {
            dist_s += (p - Vec3::from_array(pts[i - 1])).length();
        }
        let fwd_xy = Vec3::new(tan.x, tan.y, 0.0).normalize_or_zero();
        let right = Vec3::new(fwd_xy.y, -fwd_xy.x, 0.0).normalize_or_zero();
        let n = Vec3::Z;
        let bridge = is_bridge[i];

        for k in 0..4 {
            let pos = p + right * offsets[k] + Vec3::Z * (if bridge { 0.14 } else { z_lifts[k] });
            let rgb = if bridge {
                bridge_rgb
            } else if k == 0 || k == 3 {
                edge_rgb
            } else {
                base_rgb
            };
            prim.vertices.push(Vertex {
                position: pos.to_array(),
                normal: n.to_array(),
                uv: [u_vals[k], dist_s / (half_w * 2.0).max(1.0)],
                uv2: [u_vals[k], if bridge { 1.0 } else { 0.0 }],
                color: [rgb[0], rgb[1], rgb[2], 1.0],
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }

    for i in 0..(pts.len() - 1) {
        let r0 = (i * 4) as u32;
        let r1 = ((i + 1) * 4) as u32;
        for k in 0..3u32 {
            prim.indices.extend_from_slice(&[
                r0 + k,
                r0 + k + 1,
                r1 + k + 1,
                r0 + k,
                r1 + k + 1,
                r1 + k,
            ]);
        }
    }

    mesh.primitives.push(prim);
    mesh
}
