//! Watertight (`NM=0, B=0`) generalized-cylinder branch tube mesher using Bishop parallel-transport frames.

use crate::BranchSegment;
use glam::Vec3;
use rootcause_core::{MeshPrimitive, Vertex};
use std::f32::consts::TAU;

/// Style parameters controlling how a skeleton's wood/stem tubes are meshed.
#[derive(Debug, Clone, Copy)]
pub struct TubeStyle {
    /// Base bark color at `z = 0` (linear RGB).
    pub base_color: [f32; 3],
    /// Upper bark color near crown / upper bole (linear RGB).
    pub upper_color: [f32; 3],
    /// Normalized height (`z / max_z`) where lower-to-upper bark transition starts.
    pub transition_start: f32,
    /// Normalized height where transition finishes.
    pub transition_end: f32,
    /// Sinusoidal root-flare fluting amplitude on trunk base (0.0 for smooth pseudostem).
    pub root_flute_amp: f32,
    /// Number of flutes around trunk base.
    pub root_flute_lobes: f32,
    /// Ringed sheath modulation amplitude (for herbaceous banana pseudostem).
    pub ring_ridge_amp: f32,
    /// Ring frequency in cycles per meter.
    pub ring_ridge_freq: f32,
}

impl Default for TubeStyle {
    fn default() -> Self {
        Self {
            base_color: [0.12, 0.11, 0.09],
            upper_color: [0.15, 0.14, 0.11],
            transition_start: 0.2,
            transition_end: 0.7,
            root_flute_amp: 0.14,
            root_flute_lobes: 5.0,
            ring_ridge_amp: 0.0,
            ring_ridge_freq: 0.0,
        }
    }
}

struct Station {
    pos: Vec3,
    radius: f32,
    seg_a: u16,
    seg_b: u16,
    weight_a: f32,
    v_coord: f32,
    is_trunk_base: bool,
}

/// Append watertight closed generalized-cylinder branch tubes (`NM=0, B=0`) into `prim`.
pub fn append_branch_tubes(
    prim: &mut MeshPrimitive,
    segments: &[BranchSegment],
    style: TubeStyle,
    max_height: f32,
) {
    if segments.is_empty() {
        return;
    }

    let n = segments.len();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, seg) in segments.iter().enumerate() {
        if let Some(p) = seg.parent {
            let pidx = p as usize;
            if pidx < n && pidx != idx {
                children[pidx].push(idx);
            }
        }
    }

    // Dominant child for each segment = child with largest r_base (same is_petiole preferred).
    let mut dominant_child: Vec<Option<usize>> = vec![None; n];
    for (pidx, kids) in children.iter().enumerate() {
        if kids.is_empty() {
            continue;
        }
        let parent_petiole = segments[pidx].is_petiole;
        let best = kids
            .iter()
            .copied()
            .max_by(|&a, &b| {
                let sa = &segments[a];
                let sb = &segments[b];
                let bonus_a = if sa.is_petiole == parent_petiole { 1.0 } else { 0.5 };
                let bonus_b = if sb.is_petiole == parent_petiole { 1.0 } else { 0.5 };
                (sa.r_base * bonus_a)
                    .partial_cmp(&(sb.r_base * bonus_b))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        dominant_child[pidx] = best;
    }

    let mut is_dominant = vec![false; n];
    for &dom in dominant_child.iter().flatten() {
        is_dominant[dom] = true;
    }

    // Build continuous chains starting from roots and non-dominant lateral branches.
    let mut visited = vec![false; n];
    for start_idx in 0..n {
        if visited[start_idx] {
            continue;
        }
        if segments[start_idx].parent.is_some() && is_dominant[start_idx] {
            continue;
        }
        let mut chain = Vec::new();
        let mut cur = Some(start_idx);
        while let Some(ci) = cur {
            if visited[ci] {
                break;
            }
            visited[ci] = true;
            chain.push(ci);
            cur = dominant_child[ci];
        }
        mesh_chain(prim, segments, &chain, style, max_height.max(0.5));
    }
}

fn mesh_chain(
    prim: &mut MeshPrimitive,
    segments: &[BranchSegment],
    chain: &[usize],
    style: TubeStyle,
    max_height: f32,
) {
    if chain.is_empty() {
        return;
    }

    let first = &segments[chain[0]];
    // High-lobe fluted stems (saguaro cactus, 12 ribs) need fluting along the
    // whole stem/arm and enough radial segments to resolve every lobe.
    let flute_whole = style.root_flute_amp > 0.0 && style.root_flute_lobes >= 10.0;
    let radial_segs: usize = if flute_whole {
        (style.root_flute_lobes as usize * 4).max(16)
    } else if first.order == 0 && !first.is_petiole {
        12
    } else if first.order == 1 {
        8
    } else if first.order == 2 {
        6
    } else {
        5
    };

    let mut stations: Vec<Station> = Vec::with_capacity(chain.len() + 2);
    let mut v_accum = 0.0f32;

    // Slight base embed inside parent limb for lateral branches so there are zero visual gaps.
    let first_dir = (first.end - first.start).normalize_or_zero();
    let embed = if let Some(pid) = first.parent {
        if let Some(pseg) = segments.get(pid as usize) {
            (pseg.r_tip * 0.40).min(first.length() * 0.45)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let start_pos = if embed > 1e-4 && first_dir.length_squared() > 0.5 {
        first.start - first_dir * embed
    } else {
        first.start
    };
    let start_r = (first.r_base * if embed > 1e-4 { 1.08 } else { 1.0 }).max(0.0025);
    let root_base = first.parent.is_none() && first.order == 0 && !first.is_petiole;

    stations.push(Station {
        pos: start_pos,
        radius: start_r,
        seg_a: first.id as u16,
        seg_b: first.parent.unwrap_or(first.id) as u16,
        weight_a: if first.parent.is_some() { 0.65 } else { 1.0 },
        v_coord: 0.0,
        is_trunk_base: root_base,
    });

    for (k, &sidx) in chain.iter().enumerate() {
        let seg = &segments[sidx];
        let seg_len = seg.length();
        if seg_len < 1e-4 {
            continue;
        }
        v_accum += seg_len / (seg.r_base.max(0.01) * TAU);

        // Add subtle intermediate flare ring near trunk base for organic taper
        if k == 0 && root_base && style.root_flute_amp > 0.01 && seg_len > 0.3 {
            let t_mid = 0.25;
            let p_mid = seg.start.lerp(seg.end, t_mid);
            let r_mid = (seg.r_base + (seg.r_tip - seg.r_base) * t_mid).max(0.0025);
            stations.push(Station {
                pos: p_mid,
                radius: r_mid,
                seg_a: seg.id as u16,
                seg_b: seg.id as u16,
                weight_a: 1.0,
                v_coord: v_accum * t_mid,
                is_trunk_base: false,
            });
        }

        let next_seg = chain.get(k + 1).map(|&ni| &segments[ni]);
        let (r_end, seg_b, weight_a) = if let Some(ns) = next_seg {
            let blended_r = 0.5 * (seg.r_tip + ns.r_base);
            (blended_r.max(0.0025), ns.id as u16, 0.5)
        } else {
            (seg.r_tip.max(0.0020), seg.id as u16, 1.0)
        };

        if let Some(last) = stations.last() {
            if last.pos.distance(seg.end) < 1e-4 {
                continue;
            }
        }

        stations.push(Station {
            pos: seg.end,
            radius: r_end,
            seg_a: seg.id as u16,
            seg_b,
            weight_a,
            v_coord: v_accum,
            is_trunk_base: false,
        });
    }

    if stations.len() < 2 {
        return;
    }

    // Compute per-station tangents & Bishop parallel-transport frames.
    let m = stations.len();
    let mut tangents: Vec<Vec3> = Vec::with_capacity(m);
    for i in 0..m {
        let t = if i == 0 {
            stations[1].pos - stations[0].pos
        } else if i + 1 == m {
            stations[i].pos - stations[i - 1].pos
        } else {
            let d0 = (stations[i].pos - stations[i - 1].pos).normalize_or_zero();
            let d1 = (stations[i + 1].pos - stations[i].pos).normalize_or_zero();
            let avg = d0 + d1;
            if avg.length_squared() > 1e-6 {
                avg
            } else {
                d1
            }
        };
        let t = t.normalize_or_zero();
        tangents.push(if t.length_squared() > 0.5 { t } else { Vec3::Z });
    }

    let mut normals: Vec<Vec3> = Vec::with_capacity(m);
    let mut binormals: Vec<Vec3> = Vec::with_capacity(m);

    let t0 = tangents[0];
    let ref_vec = if t0.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let mut n_cur = ref_vec.cross(t0).normalize_or_zero();
    if n_cur.length_squared() < 0.5 {
        n_cur = Vec3::Y;
    }
    let mut b_cur = t0.cross(n_cur).normalize_or_zero();
    normals.push(n_cur);
    binormals.push(b_cur);

    for i in 1..m {
        let t_prev = tangents[i - 1];
        let t_next = tangents[i];
        let axis = t_prev.cross(t_next);
        let axis_len = axis.length();
        if axis_len > 1e-5 {
            let dot = t_prev.dot(t_next).clamp(-1.0, 1.0);
            let angle = dot.acos();
            let rot = glam::Quat::from_axis_angle(axis / axis_len, angle);
            n_cur = (rot * n_cur).normalize_or_zero();
        }
        // Re-orthogonalize strictly to t_next.
        n_cur = (n_cur - t_next * n_cur.dot(t_next)).normalize_or_zero();
        if n_cur.length_squared() < 0.5 {
            let alt = if t_next.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            n_cur = alt.cross(t_next).normalize_or_zero();
        }
        b_cur = t_next.cross(n_cur).normalize_or_zero();
        normals.push(n_cur);
        binormals.push(b_cur);
    }

    // Emit side rings (`radial_segs + 1` verts per ring for clean UV wrap).
    let cols = radial_segs + 1;
    let ring_base_vertex = prim.vertices.len() as u32;

    for i in 0..m {
        let st = &stations[i];
        let n_vec = normals[i];
        let b_vec = binormals[i];
        let h_norm = (st.pos.z / max_height).clamp(0.0, 1.0);
        let blend = if style.transition_end > style.transition_start {
            ((h_norm - style.transition_start) / (style.transition_end - style.transition_start))
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let smooth_blend = blend * blend * (3.0 - 2.0 * blend);
        let base_rgb = [
            style.base_color[0] + (style.upper_color[0] - style.base_color[0]) * smooth_blend,
            style.base_color[1] + (style.upper_color[1] - style.base_color[1]) * smooth_blend,
            style.base_color[2] + (style.upper_color[2] - style.base_color[2]) * smooth_blend,
        ];
        // Subtle grounding AO near z = 0
        let ground_ao = (0.78 + 0.22 * (st.pos.z / 0.9).clamp(0.0, 1.0)).clamp(0.75, 1.0);
        let ring_mod = if style.ring_ridge_amp > 0.0 {
            1.0 + style.ring_ridge_amp * (st.pos.z * style.ring_ridge_freq * TAU).sin()
        } else {
            1.0
        };

        let joints = if st.seg_a == st.seg_b {
            [st.seg_a, 0, 0, 0]
        } else {
            [st.seg_a, st.seg_b, 0, 0]
        };
        let weights = if st.seg_a == st.seg_b {
            [1.0, 0.0, 0.0, 0.0]
        } else {
            [st.weight_a, 1.0 - st.weight_a, 0.0, 0.0]
        };

        for j in 0..cols {
            let theta = if j == radial_segs {
                0.0
            } else {
                (j as f32 / radial_segs as f32) * TAU
            };
            let dir = n_vec * theta.cos() + b_vec * theta.sin();
            let flute = if (st.is_trunk_base || flute_whole) && style.root_flute_amp > 0.0 {
                let taper = if st.is_trunk_base { 1.0 } else { 0.9 };
                1.0 + style.root_flute_amp * taper * (theta * style.root_flute_lobes).cos()
            } else {
                1.0
            };
            let r = (st.radius * flute * ring_mod).max(0.0018);
            let pos = st.pos + dir * r;
            let u = j as f32 / radial_segs as f32;
            let shade = 0.92 + 0.08 * (theta * 3.0 + st.v_coord * 1.7).sin();
            let col = [
                (base_rgb[0] * ground_ao * shade).clamp(0.0, 1.0),
                (base_rgb[1] * ground_ao * shade).clamp(0.0, 1.0),
                (base_rgb[2] * ground_ao * shade).clamp(0.0, 1.0),
                1.0,
            ];
            prim.vertices
                .push(Vertex::new(pos, dir, [u, st.v_coord], col, joints, weights));
        }
    }

    // Side quad triangles (outward CCW: normal = v_theta x tangent).
    for i in 0..(m - 1) {
        let r0 = ring_base_vertex + (i * cols) as u32;
        let r1 = ring_base_vertex + ((i + 1) * cols) as u32;
        for j in 0..radial_segs {
            let j0 = j as u32;
            let j1 = (j + 1) as u32;
            prim.indices.push(r0 + j0);
            prim.indices.push(r0 + j1);
            prim.indices.push(r1 + j1);

            prim.indices.push(r0 + j0);
            prim.indices.push(r1 + j1);
            prim.indices.push(r1 + j0);
        }
    }

    // Bottom watertight cap (half-edges oppose ring 0 side edge: j1 -> j0, normal = -t0).
    let bot_center_idx = prim.vertices.len() as u32;
    let st0 = &stations[0];
    let bot_col = [
        style.base_color[0] * 0.78,
        style.base_color[1] * 0.78,
        style.base_color[2] * 0.78,
        1.0,
    ];
    prim.vertices.push(Vertex::new(
        st0.pos,
        -tangents[0],
        [0.5, 0.0],
        bot_col,
        [st0.seg_a, 0, 0, 0],
        [1.0, 0.0, 0.0, 0.0],
    ));
    for j in 0..radial_segs {
        let j0 = ring_base_vertex + j as u32;
        let j1 = ring_base_vertex + (j + 1) as u32;
        prim.indices.push(bot_center_idx);
        prim.indices.push(j1);
        prim.indices.push(j0);
    }

    // Top watertight cap (half-edges oppose last ring side edge: j0 -> j1, normal = +t_last).
    let top_center_idx = prim.vertices.len() as u32;
    let st_last = &stations[m - 1];
    let top_ring = ring_base_vertex + ((m - 1) * cols) as u32;
    let top_col = [
        style.upper_color[0],
        style.upper_color[1],
        style.upper_color[2],
        1.0,
    ];
    prim.vertices.push(Vertex::new(
        st_last.pos,
        tangents[m - 1],
        [0.5, st_last.v_coord],
        top_col,
        [st_last.seg_a, 0, 0, 0],
        [1.0, 0.0, 0.0, 0.0],
    ));
    for j in 0..radial_segs {
        let j0 = top_ring + j as u32;
        let j1 = top_ring + (j + 1) as u32;
        prim.indices.push(top_center_idx);
        prim.indices.push(j0);
        prim.indices.push(j1);
    }
}
