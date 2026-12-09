//! Procedural 3D Superformula (Gielis 2003) leaves with botanical margin teeth/lobes,
//! 2D space-colonization venation (Runions et al. 2005), midrib arch, cross-cupping, and edge curl.

use glam::{Vec2, Vec3};
use rootcause_core::{
    AlphaMode, DeterministicRng, FloraMesh, MaterialSpec, MeshPrimitive, TextureImage, Vertex,
};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

/// Botanical leaf margin morphology applied atop the Gielis Superformula contour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeafMargin {
    /// Smooth unbroken margin (e.g. tropical, laurel, magnolia).
    Entire,
    /// Asymmetric forward-pointing saw teeth (e.g. beech, cherry).
    Serrate,
    /// Outward-pointing symmetrical triangular teeth (e.g. chestnut, birch).
    Dentate,
    /// Rounded scalloped margin (e.g. beech undulation, geranium).
    Crenate,
    /// Deep sinusoidal bays / lobes (e.g. oak, maple).
    Lobed,
}

impl LeafMargin {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "entire" => Some(Self::Entire),
            "serrate" => Some(Self::Serrate),
            "dentate" => Some(Self::Dentate),
            "crenate" => Some(Self::Crenate),
            "lobed" => Some(Self::Lobed),
            _ => None,
        }
    }
}

/// Built-in 3D Superformula leaf presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeafPreset {
    Beech,
    Oak,
    Maple,
    Birch,
    Tropical,
}

impl LeafPreset {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "beech" => Some(Self::Beech),
            "oak" => Some(Self::Oak),
            "maple" => Some(Self::Maple),
            "birch" => Some(Self::Birch),
            "tropical" => Some(Self::Tropical),
            _ => None,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Beech => "beech",
            Self::Oak => "oak",
            Self::Maple => "maple",
            Self::Birch => "birch",
            Self::Tropical => "tropical",
        }
    }
}

/// Gielis (2003) Superformula + 3D lamina deformation parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuperformulaParams {
    pub name: String,
    pub m: f32,
    pub n1: f32,
    pub n2: f32,
    pub n3: f32,
    pub a: f32,
    pub b: f32,
    /// Blade length in meters (excluding petiole).
    pub length_m: f32,
    /// Maximum blade half-width in meters.
    pub half_width_m: f32,
    /// Petiole stalk length in meters.
    pub petiole_len_m: f32,
    pub margin: LeafMargin,
    pub teeth_count: f32,
    pub teeth_depth: f32,
    /// Midrib longitudinal arch amplitude (positive arches up then droops toward tip).
    pub midrib_arch: f32,
    /// Cross-blade V/U cupping amplitude.
    pub cross_cupping: f32,
    /// Subtle upward/downward curl at blade margin (`|v| -> 1`).
    pub edge_curl: f32,
    /// Linear RGB base blade color.
    pub color_base: [f32; 3],
    /// Linear RGB sunlit tip blade color.
    pub color_tip: [f32; 3],
    /// Linear RGB vein highlight color.
    pub vein_color: [f32; 3],
}

impl SuperformulaParams {
    pub fn preset(preset: LeafPreset) -> Self {
        match preset {
            LeafPreset::Beech => Self {
                name: "beech_leaf".to_string(),
                m: 2.0,
                n1: 1.45,
                n2: 1.75,
                n3: 1.25,
                a: 1.0,
                b: 0.92,
                length_m: 0.11,
                half_width_m: 0.038,
                petiole_len_m: 0.014,
                margin: LeafMargin::Crenate,
                teeth_count: 7.0,
                teeth_depth: 0.022,
                midrib_arch: 0.012,
                cross_cupping: 0.008,
                edge_curl: -0.003,
                color_base: [0.10, 0.22, 0.055],
                color_tip: [0.16, 0.30, 0.075],
                vein_color: [0.24, 0.34, 0.11],
            },
            LeafPreset::Oak => Self {
                name: "oak_leaf".to_string(),
                m: 2.0,
                n1: 1.35,
                n2: 1.9,
                n3: 1.15,
                a: 1.0,
                b: 1.05,
                length_m: 0.145,
                half_width_m: 0.052,
                petiole_len_m: 0.016,
                margin: LeafMargin::Lobed,
                teeth_count: 5.0,
                teeth_depth: 0.34,
                midrib_arch: 0.016,
                cross_cupping: 0.010,
                edge_curl: 0.004,
                color_base: [0.09, 0.20, 0.05],
                color_tip: [0.17, 0.28, 0.06],
                vein_color: [0.26, 0.34, 0.12],
            },
            LeafPreset::Maple => Self {
                name: "maple_leaf".to_string(),
                m: 5.0,
                n1: 1.15,
                n2: 1.85,
                n3: 1.85,
                a: 1.0,
                b: 1.0,
                length_m: 0.14,
                half_width_m: 0.078,
                petiole_len_m: 0.045,
                margin: LeafMargin::Dentate,
                teeth_count: 14.0,
                teeth_depth: 0.13,
                midrib_arch: 0.012,
                cross_cupping: 0.012,
                edge_curl: -0.005,
                color_base: [0.42, 0.14, 0.04],
                color_tip: [0.64, 0.22, 0.05],
                vein_color: [0.56, 0.28, 0.09],
            },
            LeafPreset::Birch => Self {
                name: "birch_leaf".to_string(),
                m: 2.0,
                n1: 1.15,
                n2: 1.45,
                n3: 1.10,
                a: 1.0,
                b: 0.95,
                length_m: 0.085,
                half_width_m: 0.036,
                petiole_len_m: 0.018,
                margin: LeafMargin::Dentate,
                teeth_count: 15.0,
                teeth_depth: 0.11,
                midrib_arch: 0.009,
                cross_cupping: 0.006,
                edge_curl: -0.002,
                color_base: [0.13, 0.27, 0.06],
                color_tip: [0.22, 0.36, 0.08],
                vein_color: [0.28, 0.38, 0.12],
            },
            LeafPreset::Tropical => Self {
                name: "tropical_leaf".to_string(),
                m: 2.0,
                n1: 1.85,
                n2: 2.1,
                n3: 1.4,
                a: 1.0,
                b: 0.85,
                length_m: 0.26,
                half_width_m: 0.072,
                petiole_len_m: 0.035,
                margin: LeafMargin::Entire,
                teeth_count: 0.0,
                teeth_depth: 0.0,
                midrib_arch: 0.036,
                cross_cupping: 0.018,
                edge_curl: -0.006,
                color_base: [0.07, 0.24, 0.05],
                color_tip: [0.14, 0.34, 0.07],
                vein_color: [0.22, 0.40, 0.10],
            },
        }
    }

    /// Evaluate Gielis (2003) Superformula polar radius `r(theta)`.
    #[inline]
    pub fn superformula_r(&self, theta: f32) -> f32 {
        let t = self.m * theta * 0.25;
        let term1 = (t.cos() / self.a.max(1e-3)).abs().powf(self.n2);
        let term2 = (t.sin() / self.b.max(1e-3)).abs().powf(self.n3);
        let sum = (term1 + term2).max(1e-6);
        sum.powf(-1.0 / self.n1.max(0.1)).clamp(0.05, 3.0)
    }

    /// Evaluate normalized blade half-width `w(u)` in `[0..1]` along longitudinal coordinate `u in [0..1]`.
    pub fn blade_half_width_norm(&self, u: f32) -> f32 {
        let u = u.clamp(0.0, 1.0);
        if u <= 1e-4 || u >= 1.0 - 1e-4 {
            return 0.0;
        }
        // Map u in (0, 1) -> polar angle theta in (0, PI) and combine Superformula with botanical ovate envelope.
        let theta = (u - 0.5) * PI;
        let sf = self.superformula_r(theta);
        let sf_norm = (sf / self.superformula_r(0.0).max(1e-3)).clamp(0.2, 1.8);
        let envelope = (u.powf(0.58) * (1.0 - u).powf(0.76)) * 2.75;

        // Margin teeth / lobes modulation (tapered smoothly to 0 at base & tip)
        let taper_ends = (u * (1.0 - u) * 4.0).clamp(0.0, 1.0).powf(0.65);
        let phase = u * self.teeth_count * TAU;
        let margin_mod = match self.margin {
            LeafMargin::Entire => 1.0,
            LeafMargin::Serrate => {
                // Asymmetric saw-tooth leaning toward leaf apex
                let saw = (phase / TAU).fract();
                let tooth = if saw < 0.72 {
                    saw / 0.72
                } else {
                    1.0 - (saw - 0.72) / 0.28
                };
                1.0 + self.teeth_depth * taper_ends * (tooth * 2.0 - 1.0)
            }
            LeafMargin::Dentate => {
                let tri = 1.0 - 2.0 * ((phase / TAU).fract() - 0.5).abs();
                1.0 + self.teeth_depth * taper_ends * (tri * 2.0 - 1.0)
            }
            LeafMargin::Crenate => {
                let scallop = (phase * 0.5).sin().abs();
                1.0 + self.teeth_depth * taper_ends * (scallop * 2.0 - 1.0)
            }
            LeafMargin::Lobed => {
                // Deep smooth botanical bays (oak / maple style)
                let wave = (phase - PI * 0.5).sin();
                1.0 + self.teeth_depth * taper_ends * wave
            }
        };

        (envelope * sf_norm * margin_mod).clamp(0.0, 1.35)
    }
}

/// A single 2D vein segment produced by space-colonization inside the Superformula leaf blade.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VeinSegment {
    pub start: Vec2, // normalized leaf space: x in [-1..1] across width, y in [0..1] along length
    pub end: Vec2,
    pub parent: Option<usize>,
    pub radius: f32,
}

/// Complete 2D space-colonization venation network inside a leaf contour.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeafVenation {
    pub segments: Vec<VeinSegment>,
    pub auxin_count: usize,
}

impl LeafVenation {
    /// Sample normalized vein intensity `[0..1]` at normalized blade coordinates `(x_across, y_along)`.
    pub fn sample_intensity(&self, p: Vec2) -> f32 {
        let mut best = 0.0f32;
        for seg in &self.segments {
            let d = dist_point_to_seg_2d(p, seg.start, seg.end);
            let w = (seg.radius * 2.2).max(0.008);
            if d < w {
                let v = (1.0 - d / w).powf(1.3);
                if v > best {
                    best = v;
                }
            }
        }
        best
    }
}

/// Generate a 2D space-colonization vein network (Runions et al. 2005) strictly inside `params`'s leaf blade.
pub fn generate_leaf_venation(params: &SuperformulaParams, seed: u64) -> LeafVenation {
    let mut rng = DeterministicRng::new(seed ^ 0xAE14_002D);

    // 1. Scatter auxin attractors strictly inside the Superformula contour.
    let mut auxins: Vec<Vec2> = Vec::with_capacity(140);
    let mut attempts = 0usize;
    while auxins.len() < 120 && attempts < 1400 {
        attempts += 1;
        let y = rng.range_f32(0.06, 0.96);
        let half_w = params.blade_half_width_norm(y);
        if half_w < 0.05 {
            continue;
        }
        let x = rng.signed_f32() * half_w * 0.94;
        let cand = Vec2::new(x, y);
        // Keep slight Poisson spacing between auxin sources
        if auxins.iter().all(|a| a.distance_squared(cand) > 0.0028) {
            auxins.push(cand);
        }
    }
    let auxin_count = auxins.len();

    // 2. Seed primary midrib vein nodes from base (0, 0) up to (0, 0.92)
    let mut nodes: Vec<Vec2> = Vec::with_capacity(220);
    let mut segments: Vec<VeinSegment> = Vec::with_capacity(220);
    let mid_steps = 10usize;
    nodes.push(Vec2::new(0.0, 0.0));
    for i in 1..=mid_steps {
        let y = (i as f32 / mid_steps as f32) * 0.92;
        let p = Vec2::new(0.0, y);
        segments.push(VeinSegment {
            start: nodes[i - 1],
            end: p,
            parent: if i == 1 { None } else { Some(i - 2) },
            radius: 0.012,
        });
        nodes.push(p);
    }

    // 3. Runions space colonization iterations growing secondary & tertiary veins toward auxins
    let step_len = 0.058f32;
    let attract_r2 = 0.34f32 * 0.34f32;
    let kill_r2 = 0.062f32 * 0.062f32;
    let mut active_auxins = auxins;

    for _iter in 0..22 {
        if active_auxins.is_empty() || segments.len() >= 180 {
            break;
        }
        let mut pull_dir = vec![Vec2::ZERO; nodes.len()];
        let mut pull_cnt = vec![0u32; nodes.len()];

        for &a in &active_auxins {
            let mut best_i = None;
            let mut best_d2 = attract_r2;
            for (ni, &n) in nodes.iter().enumerate() {
                let d2 = n.distance_squared(a);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_i = Some(ni);
                }
            }
            if let Some(ni) = best_i {
                let dir = (a - nodes[ni]).normalize_or_zero();
                pull_dir[ni] += dir;
                pull_cnt[ni] += 1;
            }
        }

        let mut grew = false;
        let prev_len = nodes.len();
        for ni in 0..prev_len {
            if pull_cnt[ni] == 0 {
                continue;
            }
            let avg_dir = pull_dir[ni].normalize_or_zero();
            if avg_dir.length_squared() < 0.25 {
                continue;
            }
            let next_p = nodes[ni] + avg_dir * step_len;
            // Enforce staying strictly inside the Superformula contour
            if next_p.y <= 0.01 || next_p.y >= 0.99 {
                continue;
            }
            let hw = params.blade_half_width_norm(next_p.y);
            if next_p.x.abs() > hw * 0.98 {
                continue;
            }
            // Prevent duplicate overlapping vein tips
            if nodes.iter().any(|&ex| ex.distance_squared(next_p) < 0.0009) {
                continue;
            }
            let parent_seg = if ni == 0 { None } else { Some(ni - 1) };
            segments.push(VeinSegment {
                start: nodes[ni],
                end: next_p,
                parent: parent_seg,
                radius: 0.0045,
            });
            nodes.push(next_p);
            grew = true;
        }

        if !grew {
            break;
        }

        // Remove satisfied auxins within kill distance
        active_auxins.retain(|&a| nodes.iter().all(|&n| n.distance_squared(a) > kill_r2));
    }

    // 4. Bottom-up pipe-model vein radius accumulation (`r^2.2`) so midrib & main veins thicken naturally
    let sn = segments.len();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); sn];
    for (i, seg) in segments.iter().enumerate() {
        if let Some(p) = seg.parent {
            if p < sn && p != i {
                children[p].push(i);
            }
        }
    }
    for i in (0..sn).rev() {
        if !children[i].is_empty() {
            let sum: f32 = children[i]
                .iter()
                .map(|&c| segments[c].radius.powf(2.2))
                .sum();
            segments[i].radius = segments[i]
                .radius
                .max(sum.powf(1.0 / 2.2))
                .min(0.022);
        }
    }

    LeafVenation {
        segments,
        auxin_count,
    }
}

/// Output of standalone 3D Superformula leaf generation (mesh + 2D venation metadata).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedLeaf3D {
    pub params: SuperformulaParams,
    pub venation: LeafVenation,
    pub mesh: FloraMesh,
}

/// Generate a standalone hero 3D Superformula leaf mesh (with petiole + curved veined blade) in canonical Z-up meters.
pub fn generate_leaf3d(params: &SuperformulaParams, seed: u64) -> GeneratedLeaf3D {
    let venation = generate_leaf_venation(params, seed);
    let mut mesh = FloraMesh::new();
    mesh.materials.push(MaterialSpec {
        name: format!("{}_mat", params.name),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.44,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: true,
        texture_index: None,
    });

    let mut prim = MeshPrimitive::new(&params.name, 0, true);
    append_leaf3d_instance(
        &mut prim,
        params,
        Some(&venation),
        Vec3::ZERO,
        Vec3::X,
        Vec3::Z,
        1.0,
        [1.0, 1.0, 1.0, 1.0],
        0,
        18,
        6,
    );
    mesh.primitives.push(prim);

    GeneratedLeaf3D {
        params: params.clone(),
        venation,
        mesh,
    }
}

/// Append an oriented 3D Superformula leaf instance (petiole + curved, cupped, edge-curled, veined blade)
/// directly into a `MeshPrimitive`. Works both for standalone hero leaves (`u_steps=18, v_half=6`)
/// and lightweight tree-canopy 3D leaves (`u_steps=7, v_half=2`).
#[allow(clippy::too_many_arguments)]
pub fn append_leaf3d_instance(
    prim: &mut MeshPrimitive,
    params: &SuperformulaParams,
    venation: Option<&LeafVenation>,
    origin: Vec3,
    forward: Vec3,
    up_hint: Vec3,
    scale: f32,
    tint: [f32; 4],
    joint_id: u16,
    u_steps: usize,
    v_half_steps: usize,
) {
    let fwd = forward.normalize_or_zero();
    if fwd.length_squared() < 0.5 {
        return;
    }
    let mut right = fwd.cross(up_hint).normalize_or_zero();
    if right.length_squared() < 0.5 {
        let alt = if fwd.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        right = fwd.cross(alt).normalize_or_zero();
    }
    let up = right.cross(fwd).normalize_or_zero();

    let u_steps = u_steps.max(4);
    let v_half = v_half_steps.max(1);
    let cols = v_half * 2 + 1;
    let s = scale.max(0.05);
    let petiole_l = params.petiole_len_m * s;
    let blade_l = params.length_m * s;
    let half_w = params.half_width_m * s;
    let arch = params.midrib_arch * s;
    let cup = params.cross_cupping * s;
    let curl = params.edge_curl * s;

    let joints = [joint_id, 0, 0, 0];
    let weights = [1.0, 0.0, 0.0, 0.0];

    // 1. Petiole stalk strip from origin -> blade base
    if petiole_l > 1e-4 {
        let p_w = (half_w * 0.07).clamp(0.0012, 0.006);
        let base_v = prim.vertices.len() as u32;
        let pcol = [
            params.vein_color[0] * 0.72 * tint[0],
            params.vein_color[1] * 0.72 * tint[1],
            params.vein_color[2] * 0.72 * tint[2],
            1.0,
        ];
        let p0 = origin;
        let p1 = origin + fwd * petiole_l + up * (arch * 0.12);
        prim.vertices
            .push(Vertex::new(p0 - right * p_w, up, [0.48, 1.0], pcol, joints, weights));
        prim.vertices
            .push(Vertex::new(p0 + right * p_w, up, [0.52, 1.0], pcol, joints, weights));
        prim.vertices
            .push(Vertex::new(p1 + right * (p_w * 0.75), up, [0.52, 0.95], pcol, joints, weights));
        prim.vertices
            .push(Vertex::new(p1 - right * (p_w * 0.75), up, [0.48, 0.95], pcol, joints, weights));
        prim.indices.extend_from_slice(&[
            base_v, base_v + 1, base_v + 2,
            base_v, base_v + 2, base_v + 3,
        ]);
    }

    // 2. Curved 3D Superformula blade grid with midrib arch, V/U cupping, edge curl & venation relief
    let blade_origin = origin + fwd * petiole_l + up * (arch * 0.12);
    let grid_base = prim.vertices.len() as u32;
    let mut positions: Vec<Vec3> = Vec::with_capacity((u_steps + 1) * cols);

    for r in 0..=u_steps {
        let u = r as f32 / u_steps as f32;
        let w_norm = params.blade_half_width_norm(u);
        let w_m = half_w * w_norm;
        // Midrib arch rises gently through mid-blade then arches downward at tip
        let z_arch = arch * ((u * PI).sin() - 0.55 * u * u);

        for c in 0..cols {
            let v = (c as f32 / v_half as f32) - 1.0; // [-1..1]
            let av = v.abs();
            // Cross-cupping trough + margin edge curl
            let z_cup = cup * av.powf(1.35) * w_norm;
            let z_curl = curl * (av.powf(3.0)) * w_norm;

            // Optional 2D space-colonization vein relief & color blend
            let vein = if let Some(ven) = venation {
                ven.sample_intensity(Vec2::new(v * w_norm, u))
            } else {
                // Fast analytic midrib + pinnate vein approximation for lightweight tree-scale leaves
                let mid = (1.0 - (av * 7.0).clamp(0.0, 1.0)) * 0.85;
                let lat = (((u * 8.0 - av * 1.6) * TAU).cos() * 0.5 + 0.5).powf(5.0) * 0.35;
                (mid + lat).clamp(0.0, 1.0)
            };
            let z_vein = vein * (0.0014 * s);

            let pos = blade_origin
                + fwd * (u * blade_l)
                + right * (v * w_m)
                + up * (z_arch + z_cup + z_curl + z_vein);
            positions.push(pos);

            let base_c = [
                params.color_base[0] + (params.color_tip[0] - params.color_base[0]) * u,
                params.color_base[1] + (params.color_tip[1] - params.color_base[1]) * u,
                params.color_base[2] + (params.color_tip[2] - params.color_base[2]) * u,
            ];
            let mix = (vein * 0.65).clamp(0.0, 0.75);
            let col = [
                ((base_c[0] * (1.0 - mix) + params.vein_color[0] * mix) * tint[0]).clamp(0.0, 1.5),
                ((base_c[1] * (1.0 - mix) + params.vein_color[1] * mix) * tint[1]).clamp(0.0, 1.5),
                ((base_c[2] * (1.0 - mix) + params.vein_color[2] * mix) * tint[2]).clamp(0.0, 1.5),
                1.0,
            ];

            let uv_u = 0.5 + 0.5 * v * w_norm.min(1.0);
            let uv_v = 1.0 - u;
            prim.vertices
                .push(Vertex::new(pos, up, [uv_u, uv_v], col, joints, weights));
        }
    }

    // Compute smooth per-vertex normals from grid neighbors
    for r in 0..=u_steps {
        for c in 0..cols {
            let idx = r * cols + c;
            let p_u0 = positions[r.saturating_sub(1) * cols + c];
            let p_u1 = positions[(r + 1).min(u_steps) * cols + c];
            let p_v0 = positions[r * cols + c.saturating_sub(1)];
            let p_v1 = positions[r * cols + (c + 1).min(cols - 1)];
            let du = p_u1 - p_u0;
            let dv = p_v1 - p_v0;
            let n = dv.cross(du).normalize_or_zero();
            let n_final = if n.length_squared() > 0.25 {
                if n.dot(up) >= 0.0 { n } else { -n }
            } else {
                up
            };
            prim.vertices[(grid_base as usize) + idx].normal = n_final.to_array();
        }
    }

    // Emit triangles skipping zero-area pinched base/tip degenerate triangles
    for r in 0..u_steps {
        for c in 0..(cols - 1) {
            let i00 = grid_base + (r * cols + c) as u32;
            let i01 = grid_base + (r * cols + c + 1) as u32;
            let i10 = grid_base + ((r + 1) * cols + c) as u32;
            let i11 = grid_base + ((r + 1) * cols + c + 1) as u32;
            if r > 0 {
                prim.indices.extend_from_slice(&[i00, i01, i11]);
            }
            if r + 1 < u_steps {
                prim.indices.extend_from_slice(&[i00, i11, i10]);
            }
        }
    }
}

/// Rasterize a single Superformula + space-colonization veined leaf onto a 128×128 RGBA texture.
pub fn rasterize_superformula_leaf_texture(
    params: &SuperformulaParams,
    venation: &LeafVenation,
    size: u32,
) -> TextureImage {
    let w = size.max(32);
    let h = size.max(32);
    let mut rgba = vec![0u8; (w * h * 4) as usize];

    for y in 0..h {
        let v_img = (y as f32 + 0.5) / h as f32;
        let u_leaf = (1.0 - v_img - 0.06) / 0.88;
        for x in 0..w {
            let u_img = (x as f32 + 0.5) / w as f32;
            let x_leaf = (u_img - 0.5) * 2.15;
            if !(0.0..=1.0).contains(&u_leaf) {
                continue;
            }
            let hw = params.blade_half_width_norm(u_leaf);
            if hw <= 1e-4 {
                continue;
            }
            let d_norm = x_leaf.abs() / hw;
            if d_norm <= 1.0 {
                let aa = ((1.0 - d_norm) * 8.0).clamp(0.0, 1.0);
                let vein = venation.sample_intensity(Vec2::new(x_leaf, u_leaf));
                let mix = (vein * 0.65).clamp(0.0, 0.75);
                let mut rgb_lin = [0.0f32; 3];
                for c in 0..3 {
                    let b = params.color_base[c] + (params.color_tip[c] - params.color_base[c]) * u_leaf;
                    rgb_lin[c] = b * (1.0 - mix) + params.vein_color[c] * mix;
                }
                let idx = ((y * w + x) * 4) as usize;
                for c in 0..3 {
                    let srgb = rgb_lin[c].clamp(0.0, 1.0).powf(1.0 / 2.2);
                    rgba[idx + c] = (srgb * 255.0).round().clamp(0.0, 255.0) as u8;
                }
                rgba[idx + 3] = (aa * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    let mean_rgb = [
        (params.color_base[0].powf(1.0 / 2.2) * 255.0) as u8,
        (params.color_base[1].powf(1.0 / 2.2) * 255.0) as u8,
        (params.color_base[2].powf(1.0 / 2.2) * 255.0) as u8,
    ];
    crate::foliage::bleed_transparent_rgb(&mut rgba, w, h, mean_rgb, 10);

    TextureImage {
        name: format!("{}_tex", params.name),
        width: w,
        height: h,
        rgba,
    }
}

#[inline]
fn dist_point_to_seg_2d(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let d2 = ab.length_squared();
    if d2 < 1e-8 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / d2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}
