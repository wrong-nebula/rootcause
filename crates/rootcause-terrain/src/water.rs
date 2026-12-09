//! Procedural Hydrological Water Network:
//! - Rivers & braided valley streams derived directly from Tarboton (1997) $D_\infty$ upslope area
//! - Alpine lakes & glacial tarns from Barnes (2014) Priority-Flood depression basins + optional valley lake level
//! - Rapids & waterfall cascade detection from stream-power slope steepness
//! - Trimmed water-surface `FloraMesh` with Beer-Lambert depth absorption colors, foam, and `uv2` flow vectors

use crate::{compute_dinf_flow, priority_flood, HeightField};
use glam::Vec3;
use rootcause_core::{AlphaMode, FloraMesh, MaterialSpec, MeshPrimitive, Vertex};
use serde::{Deserialize, Serialize};

/// Parameters controlling hydrological water extraction on a `HeightField`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaterNetworkParams {
    /// Fraction of maximum upslope drainage area (`0.005..=0.5`, default `0.035`) to initiate rivers.
    pub river_threshold: f32,
    /// Minimum Priority-Flood depression depth in meters (`0.1..=20.0`, default `0.6`) to form a natural lake.
    pub lake_min_depth_m: f32,
    /// Optional explicit valley lake water-table elevation above terrain `min_z` in meters (`0.0` = disabled).
    pub valley_lake_height_m: f32,
    /// Slope angle in degrees (`10..=60`, default `24.0`) above which rivers foam into rapids / waterfalls.
    pub waterfall_slope_deg: f32,
    /// Maximum river surface depth offset above terrain bed in meters (default `1.2`).
    pub max_river_depth_m: f32,
}

impl Default for WaterNetworkParams {
    fn default() -> Self {
        Self {
            river_threshold: 0.035,
            lake_min_depth_m: 0.6,
            valley_lake_height_m: 6.0,
            waterfall_slope_deg: 24.0,
            max_river_depth_m: 1.2,
        }
    }
}

/// Quantitative hydrology summary emitted by `inspect(..., "water")`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaterReport {
    pub river_cells: usize,
    pub lake_cells: usize,
    pub waterfall_cells: usize,
    pub water_area_m2: f32,
    pub water_coverage_pct: f32,
    pub max_depth_m: f32,
    pub max_discharge_m2: f32,
    pub lake_surface_z_m: f32,
}

/// Complete hydrological water output: grids, report, and render-ready water surface `FloraMesh`.
#[derive(Debug, Clone)]
pub struct GeneratedWaterNetwork {
    pub width: usize,
    pub height: usize,
    pub cell_size_m: f32,
    /// Water depth above terrain bed in meters (`0.0` on dry cells).
    pub depth_m: Vec<f32>,
    /// Absolute water surface elevation in meters (Z-up).
    pub surface_z_m: Vec<f32>,
    /// Aerated foam / rapids factor (`0..1`).
    pub foam: Vec<f32>,
    /// 2D flow velocity vectors `(vx, vy)` in m/s (encoded into mesh `uv2` for flowmap shaders).
    pub flow_vel: Vec<[f32; 2]>,
    pub report: WaterReport,
    pub mesh: FloraMesh,
}

/// Extract rivers, alpine lakes, and waterfall cascades directly from a `HeightField`.
pub fn generate_water_network(
    name: &str,
    hf: &HeightField,
    params: &WaterNetworkParams,
) -> GeneratedWaterNetwork {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let cs = hf.cell_size_m;
    let stats = hf.stats();

    // 1. Priority-Flood on a clone to detect natural closed depressions (alpine tarns/lakes)
    let mut filled = hf.clone();
    priority_flood(&mut filled, 1e-4);

    // 2. Tarboton D-infinity continuous flow accumulation on the drained surface
    let flow = compute_dinf_flow(&filled);
    let max_area = flow
        .upslope_area_m2
        .iter()
        .copied()
        .fold(cs * cs, f32::max);
    let river_cutoff = (max_area * params.river_threshold.clamp(0.002, 0.5)).max(cs * cs * 6.0);
    let wf_tan = params.waterfall_slope_deg.clamp(8.0, 65.0).to_radians().tan();

    let valley_lake_z = if params.valley_lake_height_m > 0.05 {
        stats.min_z_m + params.valley_lake_height_m
    } else {
        f32::NEG_INFINITY
    };

    let mut depth_m = vec![0.0f32; n];
    let mut surface_z_m = hf.elevations.clone();
    let mut foam = vec![0.0f32; n];
    let mut flow_vel = vec![[0.0f32; 2]; n];
    let mut is_river = vec![false; n];
    let mut is_lake = vec![false; n];
    let mut is_waterfall = vec![false; n];

    for i in 0..n {
        let z_raw = hf.elevations[i];
        let z_fill = filled.elevations[i];
        let basin_d = (z_fill - z_raw).max(0.0);
        let valley_d = (valley_lake_z - z_raw).max(0.0);
        let lake_d = if basin_d >= params.lake_min_depth_m {
            basin_d.max(valley_d)
        } else {
            valley_d
        };

        let area = flow.upslope_area_m2[i];
        let slope = flow.flow_slope[i];
        let ang = flow.flow_angle_rad[i];

        if lake_d > 0.05 {
            is_lake[i] = true;
            depth_m[i] = lake_d;
            surface_z_m[i] = z_raw + lake_d;
            if lake_d < 0.45 {
                // Gentle shoreline foam
                foam[i] = ((0.45 - lake_d) / 0.45) * 0.25;
            }
        }

        if area >= river_cutoff {
            is_river[i] = true;
            let q_norm = ((area - river_cutoff) / (max_area - river_cutoff).max(1.0)).clamp(0.0, 1.0);
            let river_d = (0.28 + params.max_river_depth_m * q_norm.sqrt()).max(0.28);
            if river_d > depth_m[i] {
                depth_m[i] = river_d;
                surface_z_m[i] = z_raw + river_d;
            }
            let speed = (0.6 + 4.5 * slope.sqrt() * (0.4 + 0.6 * q_norm)).clamp(0.2, 6.0);
            if ang >= 0.0 {
                flow_vel[i] = [ang.cos() * speed, ang.sin() * speed];
            }
            if slope >= wf_tan {
                is_waterfall[i] = true;
                foam[i] = foam[i].max(((slope - wf_tan) / (wf_tan * 0.6).max(0.1)).clamp(0.55, 1.0));
            } else {
                // Subtle turbulent rapids foam in steeper reaches
                let rapid = ((slope - wf_tan * 0.45) / (wf_tan * 0.55).max(0.05)).clamp(0.0, 0.55);
                foam[i] = foam[i].max(rapid * (0.35 + 0.65 * q_norm));
            }
        }
    }

    // 3. Smoothly widen rivers by 1 bank shoulder cell so stream ribbons read cleanly on coarse grids
    let orig_depth = depth_m.clone();
    let orig_surf = surface_z_m.clone();
    let orig_vel = flow_vel.clone();
    let orig_foam = foam.clone();
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            if orig_depth[idx] > 0.0 {
                continue;
            }
            let mut max_nd = 0.0f32;
            let mut sum_surf = 0.0f32;
            let mut sum_vx = 0.0f32;
            let mut sum_vy = 0.0f32;
            let mut max_f = 0.0f32;
            let mut cnt = 0usize;
            for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let ni = (y as isize + dy) as usize * w + (x as isize + dx) as usize;
                if is_river[ni] && orig_depth[ni] > 0.35 {
                    max_nd = max_nd.max(orig_depth[ni]);
                    sum_surf += orig_surf[ni];
                    sum_vx += orig_vel[ni][0];
                    sum_vy += orig_vel[ni][1];
                    max_f = max_f.max(orig_foam[ni]);
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let avg_surf = sum_surf / cnt as f32;
                // Only spill onto bank if cell isn't a sheer cliff far above the channel
                if hf.elevations[idx] <= avg_surf + cs * 0.35 {
                    let bank_d = (max_nd * 0.38).max(0.14);
                    depth_m[idx] = bank_d;
                    surface_z_m[idx] = hf.elevations[idx].max(avg_surf - 0.12) + 0.10;
                    flow_vel[idx] = [sum_vx / cnt as f32, sum_vy / cnt as f32];
                    foam[idx] = (max_f * 0.55).max(0.18);
                }
            }
        }
    }

    // 4. Tally hydrology metrics
    let mut river_cells = 0usize;
    let mut lake_cells = 0usize;
    let mut waterfall_cells = 0usize;
    let mut wet_cells = 0usize;
    let mut max_depth_m = 0.0f32;
    for i in 0..n {
        if is_river[i] {
            river_cells += 1;
        }
        if is_lake[i] {
            lake_cells += 1;
        }
        if is_waterfall[i] {
            waterfall_cells += 1;
        }
        if depth_m[i] > 0.0 {
            wet_cells += 1;
            max_depth_m = max_depth_m.max(depth_m[i]);
        }
    }
    let water_area_m2 = wet_cells as f32 * cs * cs;
    let water_coverage_pct = (wet_cells as f32 / n.max(1) as f32) * 100.0;

    // 5. Build trimmed Z-up RH `FloraMesh` covering only wet quads (plus shoreline skirt)
    let mesh = build_water_mesh(name, hf, &depth_m, &surface_z_m, &foam, &flow_vel);

    let report = WaterReport {
        river_cells,
        lake_cells,
        waterfall_cells,
        water_area_m2,
        water_coverage_pct,
        max_depth_m,
        max_discharge_m2: max_area,
        lake_surface_z_m: if valley_lake_z.is_finite() {
            valley_lake_z
        } else {
            stats.min_z_m
        },
    };

    GeneratedWaterNetwork {
        width: w,
        height: h,
        cell_size_m: cs,
        depth_m,
        surface_z_m,
        foam,
        flow_vel,
        report,
        mesh,
    }
}

fn build_water_mesh(
    name: &str,
    hf: &HeightField,
    depth_m: &[f32],
    surface_z_m: &[f32],
    foam: &[f32],
    flow_vel: &[[f32; 2]],
) -> FloraMesh {
    let w = hf.width;
    let h = hf.height;
    let mut mesh = FloraMesh::new();
    mesh.materials.push(MaterialSpec {
        name: format!("{name}_water_mat"),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.09,
        metallic: 0.02,
        alpha_mode: AlphaMode::Opaque,
        double_sided: true,
        texture_index: None,
    });

    let mut prim = MeshPrimitive::new(name, 0, false);
    let mut remap = vec![u32::MAX; w * h];
    let inv_w = 1.0 / (w - 1).max(1) as f32;
    let inv_h = 1.0 / (h - 1).max(1) as f32;

    let mut emit_vertex = |x: usize, y: usize, prim: &mut MeshPrimitive| -> u32 {
        let idx = y * w + x;
        if remap[idx] != u32::MAX {
            return remap[idx];
        }
        let [wx, wy] = hf.world_xy(x, y);
        let d = depth_m[idx];
        // Shoreline dry corners tuck 0.22m below bed so the water sheet seals cleanly into banks
        let wz = if d > 0.0 {
            surface_z_m[idx]
        } else {
            hf.elevations[idx] - 0.22
        };

        // Smooth water surface normal from neighbor surface heights
        let xl = x.saturating_sub(1);
        let xr = (x + 1).min(w - 1);
        let yd = y.saturating_sub(1);
        let yu = (y + 1).min(h - 1);
        let dzdx = (surface_z_m[y * w + xr] - surface_z_m[y * w + xl])
            / (((xr - xl).max(1) as f32) * hf.cell_size_m);
        let dzdy = (surface_z_m[yu * w + x] - surface_z_m[yd * w + x])
            / (((yu - yd).max(1) as f32) * hf.cell_size_m);
        let normal = Vec3::new(-dzdx * 0.45, -dzdy * 0.45, 1.0).normalize();

        // Beer-Lambert glacial water absorption + aerated whitewater rapids/waterfall foam
        let abs_t = (1.0 - (-d * 0.42).exp()).clamp(0.0, 1.0);
        let shallow = Vec3::new(0.11, 0.42, 0.46); // turquoise alpine shallows
        let deep = Vec3::new(0.025, 0.10, 0.20);   // deep glacial navy-blue
        let foam_col = Vec3::new(0.86, 0.91, 0.94);
        let water_rgb = shallow.lerp(deep, abs_t).lerp(foam_col, foam[idx].clamp(0.0, 1.0));

        let mut vtx = Vertex::new(
            Vec3::new(wx, wy, wz),
            normal,
            [x as f32 * inv_w, y as f32 * inv_h],
            [water_rgb.x, water_rgb.y, water_rgb.z, 1.0],
            [0; 4],
            [1.0, 0.0, 0.0, 0.0],
        );
        // Pack normalized flow velocity vector into `TEXCOORD_1` for GPU flowmap shaders
        vtx.uv2 = flow_vel[idx];
        let vid = prim.vertices.len() as u32;
        prim.vertices.push(vtx);
        remap[idx] = vid;
        vid
    };

    for y in 0..(h - 1) {
        for x in 0..(w - 1) {
            let i00 = y * w + x;
            let i10 = i00 + 1;
            let i01 = i00 + w;
            let i11 = i01 + 1;
            if depth_m[i00] > 0.0 || depth_m[i10] > 0.0 || depth_m[i01] > 0.0 || depth_m[i11] > 0.0 {
                let v00 = emit_vertex(x, y, &mut prim);
                let v10 = emit_vertex(x + 1, y, &mut prim);
                let v01 = emit_vertex(x, y + 1, &mut prim);
                let v11 = emit_vertex(x + 1, y + 1, &mut prim);
                prim.indices.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
            }
        }
    }

    mesh.primitives.push(prim);
    mesh
}
