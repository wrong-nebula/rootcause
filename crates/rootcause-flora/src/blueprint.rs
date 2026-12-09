//! Dual-View Orthographic Blueprint Guidance & Envelope-Pruned Space Colonization (M1.2):
//! - Front (X×Z) + Top (X×Y) orthographic canopy masks & 2D primary branch polylines
//! - Pure-Rust lightweight SVG blueprint parser (`<ellipse>`, `<circle>`, `<polygon>`, `<polyline>`, `<path>`)
//! - 2D -> 3D primary branch lifting + Runions (2007) envelope-pruned space colonization strictly inside lobes
//! - M1.2 Verification Gates: Front/Top Silhouette IoU & zero-floating-leaves audit

use crate::{BotanicalSkeleton, BranchSegment};
use glam::{Vec2, Vec3};
use rootcause_core::{AlphaMode, DeterministicRng, FloraMesh};
use serde::{Deserialize, Serialize};

/// 2D orthographic silhouette mask (`u` left->right `[0..1]`, `v` bottom->top `[0..1]`)
/// plus optional 2D skeleton guide polylines.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrthoMask {
    pub width: u32,
    pub height: u32,
    /// Row-major `y * width + x` (`y = 0` is bottom `v = 0.0`, `y = height-1` is top `v = 1.0`).
    pub canopy: Vec<bool>,
    /// Normalized `[u, v]` primary branch polylines parsed from the blueprint view.
    pub branch_strokes: Vec<Vec<[f32; 2]>>,
}

impl OrthoMask {
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.max(8);
        let h = height.max(8);
        Self {
            width: w,
            height: h,
            canopy: vec![false; (w * h) as usize],
            branch_strokes: Vec::new(),
        }
    }

    #[inline]
    pub fn sample(&self, u: f32, v: f32) -> bool {
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return false;
        }
        let x = ((u * self.width as f32).floor() as u32).min(self.width - 1);
        let y = ((v * self.height as f32).floor() as u32).min(self.height - 1);
        self.canopy[(y * self.width + x) as usize]
    }

    pub fn set(&mut self, x: u32, y: u32, val: bool) {
        if x < self.width && y < self.height {
            self.canopy[(y * self.width + x) as usize] = val;
        }
    }

    pub fn filled_count(&self) -> usize {
        self.canopy.iter().filter(|&&b| b).count()
    }

    /// Rasterize an axis-aligned ellipse in normalized `[0..1] × [0..1]` space into the canopy mask.
    pub fn fill_ellipse(&mut self, cx: f32, cy: f32, rx: f32, ry: f32) {
        let rx = rx.max(1e-4);
        let ry = ry.max(1e-4);
        for y in 0..self.height {
            let v = (y as f32 + 0.5) / self.height as f32;
            let dy = (v - cy) / ry;
            if dy.abs() > 1.0 {
                continue;
            }
            for x in 0..self.width {
                let u = (x as f32 + 0.5) / self.width as f32;
                let dx = (u - cx) / rx;
                if dx * dx + dy * dy <= 1.0 {
                    self.set(x, y, true);
                }
            }
        }
    }

    /// Rasterize a closed 2D polygon (normalized `[u, v]` vertices) via even-odd scanline fill.
    pub fn fill_polygon(&mut self, pts: &[[f32; 2]]) {
        if pts.len() < 3 {
            return;
        }
        for y in 0..self.height {
            let v = (y as f32 + 0.5) / self.height as f32;
            for x in 0..self.width {
                let u = (x as f32 + 0.5) / self.width as f32;
                if point_in_polygon(u, v, pts) {
                    self.set(x, y, true);
                }
            }
        }
    }

    /// Parse a lightweight SVG orthographic blueprint into an `OrthoMask`.
    /// Green shapes (`green`, `#0..`, `rgb(...)` with `g > r && g > b`, or `class="canopy"`) fill
    /// the canopy mask; non-green `<polyline>`/`<path>` strokes register as primary branch guides.
    pub fn from_svg(svg: &str, width: u32, height: u32) -> Result<Self, String> {
        let mut mask = Self::new(width, height);
        let (vb_x, vb_y, vb_w, vb_h) = parse_svg_viewbox(svg);
        let norm_pt = |sx: f32, sy: f32| -> [f32; 2] {
            let u = ((sx - vb_x) / vb_w).clamp(0.0, 1.0);
            // Flip SVG Y-down -> canonical blueprint V-up
            let v = (1.0 - (sy - vb_y) / vb_h).clamp(0.0, 1.0);
            [u, v]
        };

        // Scan opening XML tags `<tag ...>`
        let mut rest = svg;
        while let Some(lt) = rest.find('<') {
            rest = &rest[lt + 1..];
            let Some(gt) = rest.find('>') else { break };
            let tag = &rest[..gt];
            rest = &rest[gt + 1..];
            let trimmed = tag.trim();
            if trimmed.starts_with('/') || trimmed.starts_with('!') || trimmed.starts_with('?') {
                continue;
            }
            let name = trimmed
                .split(|c: char| c.is_whitespace() || c == '/')
                .next()
                .unwrap_or("");
            let is_canopy = tag_is_canopy(trimmed);

            match name {
                "circle" => {
                    if let (Some(cx), Some(cy), Some(r)) = (
                        attr_f32(trimmed, "cx"),
                        attr_f32(trimmed, "cy"),
                        attr_f32(trimmed, "r"),
                    ) {
                        let [u, v] = norm_pt(cx, cy);
                        mask.fill_ellipse(u, v, r / vb_w, r / vb_h);
                    }
                }
                "ellipse" => {
                    if let (Some(cx), Some(cy), Some(rx), Some(ry)) = (
                        attr_f32(trimmed, "cx"),
                        attr_f32(trimmed, "cy"),
                        attr_f32(trimmed, "rx"),
                        attr_f32(trimmed, "ry"),
                    ) {
                        let [u, v] = norm_pt(cx, cy);
                        mask.fill_ellipse(u, v, rx / vb_w, ry / vb_h);
                    }
                }
                "polygon" => {
                    if let Some(pts_str) = attr_str(trimmed, "points") {
                        let pts: Vec<[f32; 2]> = parse_number_pairs(pts_str)
                            .into_iter()
                            .map(|(x, y)| norm_pt(x, y))
                            .collect();
                        mask.fill_polygon(&pts);
                    }
                }
                "polyline" => {
                    if let Some(pts_str) = attr_str(trimmed, "points") {
                        let pts: Vec<[f32; 2]> = parse_number_pairs(pts_str)
                            .into_iter()
                            .map(|(x, y)| norm_pt(x, y))
                            .collect();
                        if is_canopy && pts.len() >= 3 {
                            mask.fill_polygon(&pts);
                        } else if pts.len() >= 2 {
                            mask.branch_strokes.push(pts);
                        }
                    }
                }
                "path" => {
                    if let Some(d_str) = attr_str(trimmed, "d") {
                        let pts: Vec<[f32; 2]> = parse_svg_path_points(d_str)
                            .into_iter()
                            .map(|(x, y)| norm_pt(x, y))
                            .collect();
                        if is_canopy && pts.len() >= 3 {
                            mask.fill_polygon(&pts);
                        } else if pts.len() >= 2 {
                            mask.branch_strokes.push(pts);
                        }
                    }
                }
                _ => {}
            }
        }

        if mask.filled_count() == 0 && mask.branch_strokes.is_empty() {
            return Err("SVG blueprint contained no recognized canopy shapes or branch strokes".to_string());
        }
        Ok(mask)
    }
}

/// Complete dual-view orthographic blueprint (`front`: X×Z, optional `top`: X×Y) in canonical meters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DualViewBlueprint {
    pub name: String,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub front: OrthoMask,
    pub top: Option<OrthoMask>,
}

impl DualViewBlueprint {
    /// Convert world canonical point `p` -> normalized `(ux, uy, uz)` in `[0..1]³`.
    #[inline]
    pub fn world_to_norm(&self, p: Vec3) -> Vec3 {
        let span = (self.bounds_max - self.bounds_min).max(Vec3::splat(1e-3));
        (p - self.bounds_min) / span
    }

    /// Convert normalized `(ux, uy, uz)` in `[0..1]³` -> canonical world point.
    #[inline]
    pub fn norm_to_world(&self, uvw: Vec3) -> Vec3 {
        self.bounds_min + uvw * (self.bounds_max - self.bounds_min)
    }

    /// Test whether a 3D point lies inside the dual-view visual hull (`front && top`).
    #[inline]
    pub fn contains_canopy(&self, p: Vec3) -> bool {
        let uvw = self.world_to_norm(p);
        if !self.front.sample(uvw.x, uvw.z) {
            return false;
        }
        if let Some(top) = &self.top {
            top.sample(uvw.x, uvw.y)
        } else {
            // Single-view fallback: radial bounding volume centered on front silhouette x-axis
            let dy = (uvw.y - 0.5).abs();
            dy <= 0.42
        }
    }

    /// Built-in iconic asymmetric Scots pine dual-view blueprint benchmark
    /// modeled on `docs/research/assets/pine_blueprint_dualview.jpg`.
    pub fn scots_pine_benchmark(height_m: f32) -> Self {
        let h = height_m.clamp(4.0, 28.0);
        let half_w = h * 0.44;
        let bounds_min = Vec3::new(-half_w, -half_w, 0.0);
        let bounds_max = Vec3::new(half_w, half_w, h);

        let mut front = OrthoMask::new(96, 96);
        let mut top = OrthoMask::new(96, 96);

        // Front (X×Z) asymmetric tiered Scots pine canopy lobes:
        // Low-left accent pad, mid-right sweeping pad, mid-left tiered pad, upper-right broad shelf, crown dome
        front.fill_ellipse(0.24, 0.50, 0.13, 0.065);
        front.fill_ellipse(0.74, 0.61, 0.17, 0.065);
        front.fill_ellipse(0.32, 0.69, 0.17, 0.072);
        front.fill_ellipse(0.72, 0.76, 0.21, 0.078);
        front.fill_ellipse(0.41, 0.85, 0.20, 0.088);
        front.fill_ellipse(0.50, 0.91, 0.17, 0.075);

        // Front 2D primary branch polylines (trunk + 5 asymmetric limbs)
        front.branch_strokes.push(vec![
            [0.50, 0.00],
            [0.49, 0.20],
            [0.50, 0.42],
            [0.53, 0.58],
            [0.57, 0.72],
            [0.50, 0.84],
            [0.46, 0.90],
        ]);
        front.branch_strokes.push(vec![[0.50, 0.46], [0.36, 0.48], [0.24, 0.50]]);
        front.branch_strokes.push(vec![[0.54, 0.58], [0.64, 0.60], [0.76, 0.61]]);
        front.branch_strokes.push(vec![[0.55, 0.67], [0.42, 0.68], [0.30, 0.70]]);
        front.branch_strokes.push(vec![[0.56, 0.73], [0.68, 0.75], [0.80, 0.77]]);
        front.branch_strokes.push(vec![[0.50, 0.83], [0.40, 0.85], [0.32, 0.87]]);

        // Top (X×Y) asymmetric 5-lobe cloud silhouette with distinct negative-space channels
        top.fill_ellipse(0.24, 0.58, 0.14, 0.14); // matches low-left pad
        top.fill_ellipse(0.75, 0.42, 0.18, 0.16); // matches mid-right pad
        top.fill_ellipse(0.33, 0.34, 0.17, 0.16); // matches mid-left pad
        top.fill_ellipse(0.72, 0.66, 0.20, 0.17); // matches upper-right broad shelf
        top.fill_ellipse(0.45, 0.74, 0.20, 0.18); // matches upper dome crown
        top.fill_ellipse(0.50, 0.52, 0.14, 0.14); // central crown bridge

        // Top 2D branch projections
        top.branch_strokes.push(vec![[0.50, 0.50], [0.36, 0.55], [0.24, 0.58]]);
        top.branch_strokes.push(vec![[0.50, 0.50], [0.64, 0.46], [0.76, 0.42]]);
        top.branch_strokes.push(vec![[0.50, 0.50], [0.40, 0.40], [0.30, 0.34]]);
        top.branch_strokes.push(vec![[0.50, 0.50], [0.64, 0.60], [0.78, 0.66]]);
        top.branch_strokes.push(vec![[0.50, 0.50], [0.46, 0.64], [0.42, 0.74]]);

        Self {
            name: "scots_pine_dualview_benchmark".to_string(),
            bounds_min,
            bounds_max,
            front,
            top: Some(top),
        }
    }
}

/// Result of dual-view branch lifting + envelope-pruned space colonization.
#[derive(Debug, Clone)]
pub struct ColonizedSkeleton {
    pub segments: Vec<BranchSegment>,
    /// Terminal foliage anchor tips `(segment_id, world_tip, growth_dir, scale_hint)` strictly inside the canopy hull.
    pub foliage_tips: Vec<(u32, Vec3, Vec3, f32)>,
    pub attractors_total: usize,
    pub attractors_reached: usize,
}

/// Lift 2D front+top primary branch paths into 3D and run Runions (2007) envelope-pruned space colonization
/// strictly inside the dual-view canopy visual hull.
pub fn colonize_dual_view_blueprint(
    bp: &DualViewBlueprint,
    seed: u64,
    age: f32,
) -> ColonizedSkeleton {
    let mut rng = DeterministicRng::new(seed ^ 0x59AC_EC01);
    let age = age.clamp(0.05, 1.0);
    let span = bp.bounds_max - bp.bounds_min;
    let h = span.z.max(2.0);
    let mut segments: Vec<BranchSegment> = Vec::with_capacity(320);

    // 1. Lift trunk polyline from front stroke #0 (or vertical slightly crooked default trunk) anchored at z=0.
    let trunk_stroke: Vec<[f32; 2]> = bp
        .front
        .branch_strokes
        .first()
        .cloned()
        .filter(|s| s.len() >= 2 && (s.last().unwrap()[1] - s[0][1]).abs() > 0.35)
        .unwrap_or_else(|| {
            vec![
                [0.50, 0.00],
                [0.49, 0.22],
                [0.51, 0.48],
                [0.53, 0.72],
                [0.49, 0.88],
            ]
        });

    let mut trunk_ids: Vec<u32> = Vec::new();
    let mut prev_id: Option<u32> = None;
    let mut prev_p = Vec3::new(0.0, 0.0, 0.0);

    for (idx, &[ux, uz]) in trunk_stroke.iter().enumerate() {
        if idx == 0 {
            let p0 = bp.norm_to_world(Vec3::new(ux, 0.50, 0.0));
            prev_p = Vec3::new(p0.x, p0.y, 0.0);
            continue;
        }
        // Subtle phototropic Y wander keeping trunk centered in top mask
        let uy = 0.50 + 0.03 * (uz * std::f32::consts::PI * 1.4).sin();
        let next_p = bp.norm_to_world(Vec3::new(ux, uy, uz));
        if prev_p.distance(next_p) < 0.08 {
            continue;
        }
        let id = segments.len() as u32;
        segments.push(BranchSegment {
            id,
            parent: prev_id,
            order: 0,
            start: prev_p,
            end: next_p,
            r_base: 0.22 * (1.0 - 0.65 * uz).max(0.05),
            r_tip: 0.18 * (1.0 - 0.65 * uz).max(0.04),
            is_petiole: false,
            foliage_mass_kg: 0.0,
        });
        trunk_ids.push(id);
        prev_p = next_p;
        prev_id = Some(id);
    }

    // 2. Ground-gripping root buttresses at z = 0.0
    if let Some(&root_trunk) = trunk_ids.first() {
        let base_pt = segments[root_trunk as usize].start;
        let base_r = (h * 0.022).clamp(0.10, 0.34);
        for k in 0..5usize {
            let az = (k as f32 / 5.0) * std::f32::consts::TAU + rng.signed_f32() * 0.2;
            let d = Vec3::new(az.cos(), az.sin(), 0.0);
            let r_len = base_r * rng.range_f32(2.6, 3.6);
            let id = segments.len() as u32;
            segments.push(BranchSegment {
                id,
                parent: Some(root_trunk),
                order: 1,
                start: base_pt + Vec3::new(0.0, 0.0, (base_r * 1.1).min(0.42)),
                end: base_pt + d * r_len,
                r_base: base_r * 0.40,
                r_tip: base_r * 0.10,
                is_petiole: false,
                foliage_mass_kg: 0.0,
            });
        }
    }

    // 3. Lift front+top primary branch strokes into 3D space.
    let mut growth_seeds: Vec<usize> = Vec::new();
    let front_limbs = if bp.front.branch_strokes.len() > 1 {
        &bp.front.branch_strokes[1..]
    } else {
        &[]
    };
    let top_strokes: &[Vec<[f32; 2]>] = bp
        .top
        .as_ref()
        .map(|t| t.branch_strokes.as_slice())
        .unwrap_or(&[]);

    for (li, f_stroke) in front_limbs.iter().enumerate() {
        if f_stroke.len() < 2 {
            continue;
        }
        // Match against best top-view stroke by endpoint X proximity
        let f_end_x = f_stroke.last().unwrap()[0];
        let matched_top = top_strokes.iter().min_by(|a, b| {
            let da = (a.last().map(|p| p[0]).unwrap_or(0.5) - f_end_x).abs();
            let db = (b.last().map(|p| p[0]).unwrap_or(0.5) - f_end_x).abs();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });

        let attach_z = bp.bounds_min.z + f_stroke[0][1] * span.z;
        let parent_trunk = trunk_ids
            .iter()
            .copied()
            .min_by(|&a, &b| {
                let da = (segments[a as usize].end.z - attach_z).abs();
                let db = (segments[b as usize].end.z - attach_z).abs();
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(0);

        let mut cur_parent = parent_trunk;
        let mut cur_p = segments[parent_trunk as usize].end;

        for step in 1..f_stroke.len() {
            let frac = step as f32 / (f_stroke.len() - 1) as f32;
            let [ux, uz] = f_stroke[step];
            let uy = if let Some(ts) = matched_top {
                sample_stroke_2d(ts, frac)[1]
            } else {
                // Pick a deterministic Y inside the top mask column at `ux`
                sample_top_y_for_x(bp, ux, li as u64 ^ seed)
            };
            let next_p = bp.norm_to_world(Vec3::new(ux, uy, uz));
            if cur_p.distance(next_p) < 0.12 {
                continue;
            }
            let id = segments.len() as u32;
            segments.push(BranchSegment {
                id,
                parent: Some(cur_parent),
                order: 1,
                start: cur_p,
                end: next_p,
                r_base: 0.075 * (1.0 - 0.45 * frac),
                r_tip: 0.045 * (1.0 - 0.45 * frac),
                is_petiole: false,
                foliage_mass_kg: 0.0,
            });
            growth_seeds.push(id as usize);
            cur_p = next_p;
            cur_parent = id;
        }
    }

    // Always include upper trunk segments as colonization seeds in case blueprint has only canopy masks.
    for &tid in trunk_ids.iter().skip(trunk_ids.len() / 2) {
        growth_seeds.push(tid as usize);
    }

    // 4. Scatter 3D attraction points strictly inside the dual-view visual hull (`front && top`).
    let mut attractors: Vec<Vec3> = Vec::with_capacity(680);
    let target_attractors = 640usize;
    let mut attempts = 0usize;
    let min_spacing2 = (h * 0.025).powi(2);

    while attractors.len() < target_attractors && attempts < 24_000 {
        attempts += 1;
        let uvw = Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32());
        let cand = bp.norm_to_world(uvw);
        if !bp.contains_canopy(cand) {
            continue;
        }
        if attractors.iter().all(|a| a.distance_squared(cand) >= min_spacing2) {
            attractors.push(cand);
        }
    }
    let attractors_total = attractors.len();

    // 5. Runions (2007) Envelope-Pruned Space Colonization:
    // Grows branching twigs from `growth_seeds` into every canopy lobe, using half-step boundary
    // backoff so colonized tips hug the exact blueprint silhouette cleanly.
    let step_len = (h * 0.032).clamp(0.24, 0.48);
    let attract_r = (h * 0.42).clamp(2.4, 6.5);
    let attract_r2 = attract_r * attract_r;
    let kill_r2 = (step_len * 1.18).powi(2);

    let mut active_nodes: Vec<usize> = growth_seeds;
    let mut active_attractors = attractors;
    let mut colonized_tips: Vec<(u32, Vec3, Vec3, f32)> = Vec::new();

    for _iter in 0..42 {
        if active_attractors.is_empty() || segments.len() >= 680 {
            break;
        }
        let mut pull_dir = vec![Vec3::ZERO; active_nodes.len()];
        let mut pull_cnt = vec![0u32; active_nodes.len()];

        for &attr in &active_attractors {
            let mut best_local = None;
            let mut best_d2 = attract_r2;
            for (li, &seg_idx) in active_nodes.iter().enumerate() {
                let d2 = segments[seg_idx].end.distance_squared(attr);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_local = Some(li);
                }
            }
            if let Some(li) = best_local {
                let seg_idx = active_nodes[li];
                let d = (attr - segments[seg_idx].end).normalize_or_zero();
                pull_dir[li] += d;
                pull_cnt[li] += 1;
            }
        }

        let mut spawned = Vec::new();
        for (li, &seg_idx) in active_nodes.iter().enumerate() {
            if pull_cnt[li] == 0 {
                continue;
            }
            let start = segments[seg_idx].end;
            let parent_in = bp.contains_canopy(start);
            let dir = (pull_dir[li] / pull_cnt[li] as f32).normalize_or_zero();
            if dir.length_squared() < 0.25 {
                continue;
            }
            let mut next_p = start + dir * step_len;
            let mut next_in = bp.contains_canopy(next_p);

            // Envelope-pruning with half-step boundary backoff:
            if parent_in && !next_in {
                let half_p = start + dir * (step_len * 0.5);
                if bp.contains_canopy(half_p) {
                    next_p = half_p;
                    next_in = true;
                } else {
                    continue;
                }
            }
            // Avoid crowding duplicate nodes
            if active_nodes
                .iter()
                .any(|&other| segments[other].end.distance_squared(next_p) < (step_len * 0.38).powi(2))
            {
                continue;
            }

            let new_order = (segments[seg_idx].order + 1).min(3);
            let id = segments.len() as u32;
            segments.push(BranchSegment {
                id,
                parent: Some(seg_idx as u32),
                order: new_order,
                start,
                end: next_p,
                r_base: 0.016,
                r_tip: 0.010,
                is_petiole: false,
                foliage_mass_kg: if next_in { 0.55 } else { 0.0 },
            });
            spawned.push(id as usize);
            if next_in {
                colonized_tips.push((id, next_p, dir, 0.65 + 0.35 * age));
            }
        }

        if spawned.is_empty() {
            break;
        }
        active_nodes.extend(spawned);

        active_attractors.retain(|&attr| {
            active_nodes
                .iter()
                .all(|&si| segments[si].end.distance_squared(attr) > kill_r2)
        });
    }

    // Include any primary limb endpoints that already lie inside the canopy hull
    for seg in &segments {
        if seg.order >= 1 && bp.contains_canopy(seg.end) {
            if !colonized_tips.iter().any(|&(id, _, _, _)| id == seg.id) {
                let d = (seg.end - seg.start).normalize_or_zero();
                colonized_tips.push((seg.id, seg.end, d, 0.65 + 0.35 * age));
            }
        }
    }

    let attractors_reached = attractors_total.saturating_sub(active_attractors.len());
    ColonizedSkeleton {
        segments,
        foliage_tips: colonized_tips,
        attractors_total,
        attractors_reached,
    }
}

/// M1.2 Verification Gate: Front & Top orthographic silhouette IoU against the blueprint canopy masks.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SilhouetteIouReport {
    pub front_iou: f32,
    pub top_iou: f32,
    pub mean_iou: f32,
    pub front_coverage: f32,
    pub top_coverage: f32,
}

/// Orthographically project all foliage geometry in `mesh` onto `blueprint`'s Front (X×Z) and Top (X×Y) masks
/// and compute exact Intersection-over-Union (IoU) against the target canopy masks.
pub fn compute_dual_view_silhouette_iou(
    mesh: &FloraMesh,
    bp: &DualViewBlueprint,
) -> SilhouetteIouReport {
    let mut front_gen = OrthoMask::new(bp.front.width, bp.front.height);
    let mut top_gen = bp
        .top
        .as_ref()
        .map(|t| OrthoMask::new(t.width, t.height));

    for prim in &mesh.primitives {
        if !prim.is_foliage {
            continue;
        }
        let mat = &mesh.materials[prim.material_index];
        let tex = mat.texture_index.and_then(|ti| mesh.textures.get(ti));
        let cutoff = match mat.alpha_mode {
            AlphaMode::Opaque => 0.0,
            AlphaMode::Mask { cutoff } => cutoff,
        };

        for tri in prim.indices.chunks_exact(3) {
            let v0 = &prim.vertices[tri[0] as usize];
            let v1 = &prim.vertices[tri[1] as usize];
            let v2 = &prim.vertices[tri[2] as usize];
            let n0 = bp.world_to_norm(Vec3::from_array(v0.position));
            let n1 = bp.world_to_norm(Vec3::from_array(v1.position));
            let n2 = bp.world_to_norm(Vec3::from_array(v2.position));

            rasterize_tri_to_mask(
                &mut front_gen,
                [n0.x, n0.z],
                [n1.x, n1.z],
                [n2.x, n2.z],
                v0.uv,
                v1.uv,
                v2.uv,
                tex,
                cutoff,
            );
            if let Some(tg) = top_gen.as_mut() {
                rasterize_tri_to_mask(
                    tg,
                    [n0.x, n0.y],
                    [n1.x, n1.y],
                    [n2.x, n2.y],
                    v0.uv,
                    v1.uv,
                    v2.uv,
                    tex,
                    cutoff,
                );
            }
        }
    }

    let (front_iou, front_coverage) = mask_iou(&front_gen, &bp.front);
    let (top_iou, top_coverage) = if let (Some(tg), Some(tb)) = (&top_gen, &bp.top) {
        mask_iou(tg, tb)
    } else {
        (front_iou, front_coverage)
    };
    let mean_iou = 0.5 * (front_iou + top_iou);

    SilhouetteIouReport {
        front_iou,
        top_iou,
        mean_iou,
        front_coverage,
        top_coverage,
    }
}

/// M1.2 Verification Gate: Audit every foliage vertex to ensure zero floating leaves/cards.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FloatingLeafReport {
    pub total_foliage_vertices: usize,
    pub floating_vertices: usize,
    pub max_distance_to_skeleton_m: f32,
}

/// Verify that every foliage vertex lies within `max_allowed_dist_m` of its bound skeleton segment
/// (guarantees zero disconnected/floating leaves or spray cards).
pub fn audit_floating_leaves(
    mesh: &FloraMesh,
    skeleton: &BotanicalSkeleton,
    max_allowed_dist_m: f32,
) -> FloatingLeafReport {
    let mut total = 0usize;
    let mut floating = 0usize;
    let mut max_d = 0.0f32;

    if skeleton.segments.is_empty() {
        return FloatingLeafReport {
            total_foliage_vertices: 0,
            floating_vertices: 0,
            max_distance_to_skeleton_m: 0.0,
        };
    }

    for prim in &mesh.primitives {
        if !prim.is_foliage {
            continue;
        }
        for v in &prim.vertices {
            total += 1;
            let p = Vec3::from_array(v.position);
            let seg_idx = v.joints[0] as usize;
            let d = if let Some(seg) = skeleton.segments.get(seg_idx) {
                dist_point_to_seg_3d(p, seg.start, seg.end)
            } else {
                f32::INFINITY
            };
            max_d = max_d.max(d);
            if d > max_allowed_dist_m {
                floating += 1;
            }
        }
    }

    FloatingLeafReport {
        total_foliage_vertices: total,
        floating_vertices: floating,
        max_distance_to_skeleton_m: max_d,
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_tri_to_mask(
    mask: &mut OrthoMask,
    a: [f32; 2],
    b: [f32; 2],
    c: [f32; 2],
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
    tex: Option<&rootcause_core::TextureImage>,
    cutoff: f32,
) {
    let w = mask.width as f32;
    let h = mask.height as f32;
    let ax = a[0] * w;
    let ay = a[1] * h;
    let bx = b[0] * w;
    let by = b[1] * h;
    let cx = c[0] * w;
    let cy = c[1] * h;

    let area = (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
    if area.abs() < 1e-4 {
        return;
    }
    let inv = 1.0 / area;

    let min_x = ax.min(bx).min(cx).floor().max(0.0) as u32;
    let max_x = (ax.max(bx).max(cx).ceil() as u32).min(mask.width - 1);
    let min_y = ay.min(by).min(cy).floor().max(0.0) as u32;
    let max_y = (ay.max(by).max(cy).ceil() as u32).min(mask.height - 1);
    if min_x > max_x || min_y > max_y {
        return;
    }

    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let w0 = ((px - bx) * (cy - by) - (py - by) * (cx - bx)) * inv;
            let w1 = ((px - cx) * (ay - cy) - (py - cy) * (ax - cx)) * inv;
            let w2 = 1.0 - w0 - w1;
            if w0 < -1e-3 || w1 < -1e-3 || w2 < -1e-3 {
                continue;
            }
            if let Some(img) = tex {
                let u = w0 * uv0[0] + w1 * uv1[0] + w2 * uv2[0];
                let v = w0 * uv0[1] + w1 * uv1[1] + w2 * uv2[1];
                if img.sample_rgba(u, v)[3] < cutoff {
                    continue;
                }
            }
            mask.set(x, y, true);
        }
    }
}

fn mask_iou(gen: &OrthoMask, target: &OrthoMask) -> (f32, f32) {
    let mut inter = 0usize;
    let mut union = 0usize;
    let mut tgt = 0usize;
    for (&g, &t) in gen.canopy.iter().zip(target.canopy.iter()) {
        if g && t {
            inter += 1;
        }
        if g || t {
            union += 1;
        }
        if t {
            tgt += 1;
        }
    }
    let iou = if union > 0 { inter as f32 / union as f32 } else { 0.0 };
    let cov = if tgt > 0 { inter as f32 / tgt as f32 } else { 0.0 };
    (iou, cov)
}

fn sample_stroke_2d(pts: &[[f32; 2]], t: f32) -> [f32; 2] {
    if pts.len() == 1 {
        return pts[0];
    }
    let f = t.clamp(0.0, 1.0) * (pts.len() - 1) as f32;
    let i = (f.floor() as usize).min(pts.len() - 2);
    let lt = f - i as f32;
    [
        pts[i][0] + (pts[i + 1][0] - pts[i][0]) * lt,
        pts[i][1] + (pts[i + 1][1] - pts[i][1]) * lt,
    ]
}

fn sample_top_y_for_x(bp: &DualViewBlueprint, ux: f32, seed: u64) -> f32 {
    if let Some(top) = &bp.top {
        let mut ys = Vec::new();
        for y in 0..top.height {
            let v = (y as f32 + 0.5) / top.height as f32;
            if top.sample(ux, v) {
                ys.push(v);
            }
        }
        if !ys.is_empty() {
            return ys[(seed as usize) % ys.len()];
        }
    }
    0.50
}

fn point_in_polygon(x: f32, y: f32, poly: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let [xi, yi] = poly[i];
        let [xj, yj] = poly[j];
        let intersects = ((yi > y) != (yj > y))
            && (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

#[inline]
pub(crate) fn dist_point_to_seg_3d(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let d2 = ab.length_squared();
    if d2 < 1e-8 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / d2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

// --- Lightweight pure-Rust SVG parsing helpers ---

fn parse_svg_viewbox(svg: &str) -> (f32, f32, f32, f32) {
    if let Some(vb) = attr_str(svg, "viewBox") {
        let nums = parse_numbers(vb);
        if nums.len() >= 4 && nums[2] > 0.0 && nums[3] > 0.0 {
            return (nums[0], nums[1], nums[2], nums[3]);
        }
    }
    let w = attr_f32(svg, "width").unwrap_or(100.0).max(1.0);
    let h = attr_f32(svg, "height").unwrap_or(100.0).max(1.0);
    (0.0, 0.0, w, h)
}

fn attr_str<'a>(tag: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("{key}=");
    let idx = tag.find(&pat)?;
    let after = tag[idx + pat.len()..].trim_start();
    let quote = after.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let rest = &after[1..];
    let end = rest.find(quote)?;
    Some(&rest[..end])
}

fn attr_f32(tag: &str, key: &str) -> Option<f32> {
    let s = attr_str(tag, key)?;
    let cleaned = s.trim().trim_end_matches("px");
    cleaned.parse::<f32>().ok()
}

fn tag_is_canopy(tag: &str) -> bool {
    let lower = tag.to_ascii_lowercase();
    if lower.contains("canopy") || lower.contains("green") || lower.contains("foliage") {
        return true;
    }
    for key in ["fill", "stroke"] {
        if let Some(val) = attr_str(&lower, key) {
            if let Some(hex) = val.strip_prefix('#') {
                if hex.len() == 6 {
                    if let (Ok(r), Ok(g), Ok(b)) = (
                        u8::from_str_radix(&hex[0..2], 16),
                        u8::from_str_radix(&hex[2..4], 16),
                        u8::from_str_radix(&hex[4..6], 16),
                    ) {
                        if g > r.saturating_add(16) && g > b.saturating_add(16) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

fn parse_numbers(s: &str) -> Vec<f32> {
    s.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|tok| !tok.is_empty())
        .filter_map(|tok| tok.parse::<f32>().ok())
        .collect()
}

fn parse_number_pairs(s: &str) -> Vec<(f32, f32)> {
    let nums = parse_numbers(s);
    nums.chunks_exact(2).map(|c| (c[0], c[1])).collect()
}

fn parse_svg_path_points(d: &str) -> Vec<(f32, f32)> {
    let mut pts = Vec::new();
    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in d.chars() {
        if ch.is_ascii_alphabetic() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            tokens.push(ch.to_string());
        } else if ch.is_whitespace() || ch == ',' {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }

    let mut i = 0usize;
    let mut pos = Vec2::ZERO;
    let mut cmd = 'M';
    while i < tokens.len() {
        if tokens[i].len() == 1 && tokens[i].chars().next().unwrap().is_ascii_alphabetic() {
            cmd = tokens[i].chars().next().unwrap();
            i += 1;
            if cmd == 'Z' || cmd == 'z' {
                continue;
            }
        }
        let next_f = |idx: &mut usize| -> Option<f32> {
            let v = tokens.get(*idx)?.parse::<f32>().ok()?;
            *idx += 1;
            Some(v)
        };
        match cmd {
            'M' | 'L' => {
                if let (Some(x), Some(y)) = (next_f(&mut i), next_f(&mut i)) {
                    pos = Vec2::new(x, y);
                    pts.push((pos.x, pos.y));
                    if cmd == 'M' {
                        cmd = 'L';
                    }
                } else {
                    break;
                }
            }
            'm' | 'l' => {
                if let (Some(dx), Some(dy)) = (next_f(&mut i), next_f(&mut i)) {
                    pos += Vec2::new(dx, dy);
                    pts.push((pos.x, pos.y));
                    if cmd == 'm' {
                        cmd = 'l';
                    }
                } else {
                    break;
                }
            }
            'H' => {
                if let Some(x) = next_f(&mut i) {
                    pos.x = x;
                    pts.push((pos.x, pos.y));
                } else {
                    break;
                }
            }
            'V' => {
                if let Some(y) = next_f(&mut i) {
                    pos.y = y;
                    pts.push((pos.x, pos.y));
                } else {
                    break;
                }
            }
            'Q' => {
                if let (Some(cx), Some(cy), Some(ex), Some(ey)) = (
                    next_f(&mut i),
                    next_f(&mut i),
                    next_f(&mut i),
                    next_f(&mut i),
                ) {
                    let p0 = pos;
                    let p1 = Vec2::new(cx, cy);
                    let p2 = Vec2::new(ex, ey);
                    for s in 1..=4 {
                        let t = s as f32 / 4.0;
                        let omt = 1.0 - t;
                        let p = p0 * (omt * omt) + p1 * (2.0 * omt * t) + p2 * (t * t);
                        pts.push((p.x, p.y));
                    }
                    pos = p2;
                } else {
                    break;
                }
            }
            'C' => {
                if let (Some(c1x), Some(c1y), Some(c2x), Some(c2y), Some(ex), Some(ey)) = (
                    next_f(&mut i),
                    next_f(&mut i),
                    next_f(&mut i),
                    next_f(&mut i),
                    next_f(&mut i),
                    next_f(&mut i),
                ) {
                    let p0 = pos;
                    let p1 = Vec2::new(c1x, c1y);
                    let p2 = Vec2::new(c2x, c2y);
                    let p3 = Vec2::new(ex, ey);
                    for s in 1..=5 {
                        let t = s as f32 / 5.0;
                        let omt = 1.0 - t;
                        let p = p0 * (omt * omt * omt)
                            + p1 * (3.0 * omt * omt * t)
                            + p2 * (3.0 * omt * t * t)
                            + p3 * (t * t * t);
                        pts.push((p.x, p.y));
                    }
                    pos = p3;
                } else {
                    break;
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    pts
}
