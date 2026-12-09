//! Hero Species #3: Banana Plant (`Musa acuminata`).
//! - Continuous ontogenetic `age` (`0.0..=1.0`: sapling -> juvenile -> mature)
//! - Ringed herbaceous pseudostem + dried lower leaf-sheath skirt at older ages
//! - Golden-angle (`137.5°`) phyllotactic spiral of arching fronds with anisotropic petioles (`is_petiole = true`)
//! - Real geometric **wind-split lamina tears**, V-trough cross-cupping, drooping senescent lower fronds
//! - Hanging curved inflorescence stalk + green banana fruit hands + maroon bract bell (`age >= 0.45`)

use crate::species::TreeParams;
use crate::tube::{append_branch_tubes, TubeStyle};
use crate::{
    enforce_allometry_and_pipe_model, BotanicalSkeleton, BranchSegment, GeneratedFlora, SpeciesPreset,
};
use glam::Vec3;
use rootcause_core::{
    audit_manifold, AlphaMode, DeterministicRng, FloraMesh, MaterialSpec, MeshPrimitive, Vertex,
};
use std::f32::consts::TAU;

struct FrondMeta {
    petiole_seg_ids: Vec<u32>,
    spine_pts: Vec<Vec3>,
    az_dir: Vec3,
    blade_half_w: f32,
    maturity: f32,    // 0.0 = newest upright shoot, 1.0 = oldest drooping senescent frond
    senescent: bool,
    tear_seed: u64,
}

pub fn generate(params: &TreeParams) -> GeneratedFlora {
    let mut rng = DeterministicRng::new(params.seed ^ 0xBA4A_4A03);
    let age = params.age.clamp(0.05, 1.0);

    // Smooth ontogenetic growth curves matching `banana_ontogeny.jpg`
    let stem_h = params
        .height_m
        .map(|h| h * 0.58)
        .unwrap_or_else(|| 0.42 + 1.75 * age.powf(0.88));
    let stem_r_base = (0.045 + 0.115 * age.powf(0.82)).max(0.04);
    let stem_r_top = stem_r_base * 0.62;

    let mut segments: Vec<BranchSegment> = Vec::with_capacity(128);

    // 1. Herbaceous ringed pseudostem grounded cleanly at z = 0.0.
    let stem_steps = 6usize;
    let lean_az = rng.range_f32(0.0, TAU);
    let lean_dir = Vec3::new(lean_az.cos(), lean_az.sin(), 0.0);
    let mut stem_ids: Vec<u32> = Vec::with_capacity(stem_steps);
    let mut cur_p = Vec3::ZERO;
    let mut prev_id: Option<u32> = None;

    for i in 0..stem_steps {
        let t0 = i as f32 / stem_steps as f32;
        let t1 = (i + 1) as f32 / stem_steps as f32;
        let lean = t1 * t1 * stem_h * 0.035;
        let next_p = lean_dir * lean + Vec3::new(0.0, 0.0, t1 * stem_h);
        let r0 = stem_r_base + (stem_r_top - stem_r_base) * t0;
        let r1 = stem_r_base + (stem_r_top - stem_r_base) * t1;
        let id = segments.len() as u32;
        segments.push(BranchSegment {
            id,
            parent: prev_id,
            order: 0,
            start: cur_p,
            end: next_p,
            r_base: r0,
            r_tip: r1,
            is_petiole: false,
            foliage_mass_kg: 0.0,
        });
        stem_ids.push(id);
        cur_p = next_p;
        prev_id = Some(id);
    }

    let crown_id = *stem_ids.last().unwrap();
    let crown_pos = segments[crown_id as usize].end;

    // 2. Phyllotactic spiral of arching fronds (`4` on sapling -> `12` on mature plant).
    let frond_count = (4.0 + 8.5 * age).round() as usize;
    let golden_angle = 2.399_963_2f32; // ~137.5°
    let base_az = rng.range_f32(0.0, TAU);

    let mut fronds: Vec<FrondMeta> = Vec::with_capacity(frond_count);

    for f in 0..frond_count {
        // f = 0 is newest upright top frond; f = frond_count - 1 is oldest lower drooping frond
        let maturity = if frond_count > 1 {
            f as f32 / (frond_count - 1) as f32
        } else {
            0.0
        };
        let senescent = age > 0.28 && maturity > 0.76;

        let az = base_az + (f as f32) * golden_angle + rng.signed_f32() * 0.14;
        let az_dir = Vec3::new(az.cos(), az.sin(), 0.0);

        // Attach slightly lower down the upper pseudostem sheath for older fronds
        let attach_t = (1.0 - maturity * 0.24).clamp(0.72, 1.0);
        let attach_idx = ((attach_t * (stem_steps - 1) as f32).round() as usize).min(stem_steps - 1);
        let parent_stem = stem_ids[attach_idx];
        let attach_pos = segments[parent_stem as usize].end;

        // Frond length & width scale strongly with ontogenetic age
        let base_frond_len = (0.58 + 1.38 * age.powf(0.85)) * (0.84 + 0.28 * (1.0 - (maturity - 0.45).abs()));
        let blade_half_w = (0.12 + 0.23 * age.powf(0.85)) * (0.82 + 0.24 * (1.0 - (maturity - 0.4).abs()));

        // Initial launch elevation: upright ~76° for newest leaf, gracefully arching ~36° mid, drooping ~-12° senescent
        let start_elev = if maturity < 0.18 {
            rng.range_f32(1.12, 1.34)
        } else if senescent {
            rng.range_f32(-0.08, 0.24)
        } else {
            (0.95 - maturity * 0.85).clamp(0.18, 1.08) + rng.signed_f32() * 0.08
        };

        // Arch curvature along the midrib (droops strongly on mature & senescent fronds)
        let arch_drop = if maturity < 0.18 {
            0.35
        } else if senescent {
            1.65 + rng.range_f32(0.1, 0.35)
        } else {
            0.78 + maturity * 0.55
        };

        let petiole_steps = 5usize;
        let seg_len = base_frond_len / petiole_steps as f32;
        let petiole_r0 = (0.016 + 0.022 * age).max(0.014);

        let mut p = attach_pos;
        let mut pid = parent_stem;
        let mut spine_pts = vec![p];
        let mut petiole_seg_ids = Vec::with_capacity(petiole_steps);

        for s in 0..petiole_steps {
            let frac = (s as f32 + 0.5) / petiole_steps as f32;
            let elev = start_elev - arch_drop * frac.powf(1.35);
            let dir = (az_dir * elev.cos() + Vec3::new(0.0, 0.0, elev.sin())).normalize_or_zero();
            let next_p = p + dir * seg_len;
            let r0 = petiole_r0 * (1.0 - 0.66 * (s as f32 / petiole_steps as f32)).max(0.006);
            let r1 = petiole_r0 * (1.0 - 0.66 * ((s + 1) as f32 / petiole_steps as f32)).max(0.005);

            let id = segments.len() as u32;
            segments.push(BranchSegment {
                id,
                parent: Some(pid),
                order: 1,
                start: p,
                end: next_p,
                r_base: r0,
                r_tip: r1,
                // Anisotropic U-channel petiole (Ennos 2000 / Tadrist 2016: k_twist << k_bend)
                is_petiole: true,
                foliage_mass_kg: if s >= 1 { 0.18 * (0.4 + 0.6 * age) } else { 0.0 },
            });
            petiole_seg_ids.push(id);
            spine_pts.push(next_p);
            p = next_p;
            pid = id;
        }

        fronds.push(FrondMeta {
            petiole_seg_ids,
            spine_pts,
            az_dir,
            blade_half_w,
            maturity,
            senescent,
            tear_seed: rng.next_u64(),
        });
    }

    // 3. Optional hanging inflorescence peduncle + fruit bunch (`age >= 0.45`, matching `banana_ontogeny.jpg`).
    let mut fruit_stalk_tip: Option<(u32, Vec3, Vec3)> = None;
    let mut fruit_hand_anchors: Vec<(u32, Vec3, Vec3)> = Vec::new();
    if age >= 0.45 {
        let stalk_az = base_az + 1.85;
        let stalk_dir = Vec3::new(stalk_az.cos(), stalk_az.sin(), 0.0);
        let stalk_scale = ((age - 0.40) / 0.60).clamp(0.25, 1.0);
        let stalk_pts = [
            crown_pos,
            crown_pos + stalk_dir * (0.18 * stalk_scale + 0.08) + Vec3::new(0.0, 0.0, 0.08),
            crown_pos + stalk_dir * (0.28 * stalk_scale + 0.11) - Vec3::new(0.0, 0.0, 0.22 * stalk_scale + 0.08),
            crown_pos + stalk_dir * (0.27 * stalk_scale + 0.11) - Vec3::new(0.0, 0.0, 0.62 * stalk_scale + 0.16),
        ];
        let mut pid = crown_id;
        for s in 0..3 {
            let id = segments.len() as u32;
            segments.push(BranchSegment {
                id,
                parent: Some(pid),
                order: 1,
                start: stalk_pts[s],
                end: stalk_pts[s + 1],
                r_base: 0.022 * (0.7 + 0.3 * stalk_scale),
                r_tip: 0.016 * (0.7 + 0.3 * stalk_scale),
                is_petiole: false,
                foliage_mass_kg: if s == 2 { 1.8 * stalk_scale } else { 0.4 * stalk_scale },
            });
            if s >= 1 {
                fruit_hand_anchors.push((id, stalk_pts[s].lerp(stalk_pts[s + 1], 0.45), stalk_dir));
                fruit_hand_anchors.push((id, stalk_pts[s + 1], stalk_dir));
            }
            pid = id;
        }
        fruit_stalk_tip = Some((pid, stalk_pts[3], stalk_dir));
    }

    // Enforce McMahon buckling floor for herbaceous banana tissue (E=1.2 GPa, rho=880 kg/m³).
    enforce_allometry_and_pipe_model(&mut segments, 2.3, 1.2e9, 880.0, 4.35);

    // Build FloraMesh:
    // Prim 0 = watertight pseudostem + petioles + fruit stalk (wood/stem manifold)
    // Prim 1 = wind-split banana lamina blades (two-sided foliage)
    // Prim 2 = dried lower sheath skirt + green banana fruit pods + maroon bell bract (detail)
    let mut mesh = FloraMesh::new();
    mesh.materials.push(MaterialSpec {
        name: "banana_pseudostem_petiole".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.72,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });
    mesh.textures.push(crate::foliage::original::blade_surface(params.species));
    mesh.materials.push(MaterialSpec {
        name: "banana_frond_blade".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.46,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: true,
        texture_index: Some(0),
    });
    mesh.materials.push(MaterialSpec {
        name: "banana_fruit_and_sheath".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.62,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: true,
        texture_index: None,
    });

    let mut stem_prim = MeshPrimitive::new("banana_stem_and_petioles", 0, false);
    append_branch_tubes(
        &mut stem_prim,
        &segments,
        TubeStyle {
            // Fibrous tan-green pseudostem base -> fresh lime-green upper sheaths & petioles
            base_color: [0.34, 0.30, 0.18],
            upper_color: [0.22, 0.42, 0.11],
            transition_start: 0.08,
            transition_end: 0.65,
            root_flute_amp: 0.04,
            root_flute_lobes: 6.0,
            ring_ridge_amp: 0.055,
            ring_ridge_freq: 4.2,
        },
        stem_h * 1.4,
    );
    let wood_manifold = audit_manifold(&stem_prim.vertices, &stem_prim.indices);

    // 4. Construct broad paddle blades with V-trough cross-cupping and real geometric wind-split tears.
    let mut blade_prim = MeshPrimitive::new("banana_blades", 1, true);
    for frond in &fronds {
        append_banana_blade(&mut blade_prim, frond, age);
    }

    // 5. Dried lower sheath skirt (fibrous brown strips hugging the lower pseudostem) + fruit hands + maroon bell bud.
    let mut detail_prim = MeshPrimitive::new("banana_sheaths_and_fruit", 2, false);
    if age > 0.22 {
        let skirt_strips = (8.0 + 10.0 * age) as usize;
        for s in 0..skirt_strips {
            let az = (s as f32 / skirt_strips as f32) * TAU + rng.signed_f32() * 0.16;
            let z_top = stem_h * rng.range_f32(0.42, 0.78);
            let strip_h = stem_h * rng.range_f32(0.22, 0.36);
            let r_here = stem_r_base * rng.range_f32(0.84, 0.98);
            let d_rad = Vec3::new(az.cos(), az.sin(), 0.0);
            let d_tan = Vec3::new(-az.sin(), az.cos(), 0.0);
            let flare = rng.range_f32(0.015, 0.045);
            let w_strip = r_here * 0.42;
            let p0 = d_rad * r_here + Vec3::new(0.0, 0.0, z_top);
            let p1 = d_rad * (r_here + flare) + Vec3::new(0.0, 0.0, (z_top - strip_h).max(0.03));
            let col = [
                rng.range_f32(0.16, 0.24),
                rng.range_f32(0.11, 0.17),
                rng.range_f32(0.05, 0.09),
                1.0,
            ];
            let base = detail_prim.vertices.len() as u32;
            let joint = [stem_ids[1] as u16, 0, 0, 0];
            let weight = [1.0, 0.0, 0.0, 0.0];
            detail_prim
                .vertices
                .push(Vertex::new(p0 - d_tan * w_strip, d_rad, [0.0, 0.0], col, joint, weight));
            detail_prim
                .vertices
                .push(Vertex::new(p0 + d_tan * w_strip, d_rad, [1.0, 0.0], col, joint, weight));
            detail_prim.vertices.push(Vertex::new(
                p1 + d_tan * (w_strip * 0.45),
                d_rad,
                [1.0, 1.0],
                col,
                joint,
                weight,
            ));
            detail_prim.vertices.push(Vertex::new(
                p1 - d_tan * (w_strip * 0.45),
                d_rad,
                [0.0, 1.0],
                col,
                joint,
                weight,
            ));
            detail_prim.indices.extend_from_slice(&[
                base, base + 1, base + 2,
                base, base + 2, base + 3,
            ]);
        }
    }

    if let Some((bell_seg, bell_pos, _)) = fruit_stalk_tip {
        let scale = ((age - 0.40) / 0.60).clamp(0.3, 1.0);
        // Green banana hands (curved pods radiating from the peduncle)
        for (h_idx, &(seg_id, hand_pos, stalk_dir)) in fruit_hand_anchors.iter().enumerate() {
            let pods = 7usize;
            for k in 0..pods {
                let az = (k as f32 / pods as f32) * TAU + h_idx as f32 * 0.4;
                let dir = (Vec3::new(az.cos(), az.sin(), 0.0) * 0.85 + stalk_dir * 0.15)
                    .normalize_or_zero();
                let pod_len = (0.11 + 0.07 * scale) * (1.0 - 0.08 * h_idx as f32);
                let pod_r = 0.017 * (0.75 + 0.25 * scale);
                let p_mid = hand_pos + dir * (pod_len * 0.55) - Vec3::new(0.0, 0.0, 0.03);
                let p_tip = hand_pos + dir * pod_len + Vec3::new(0.0, 0.0, 0.025);
                append_banana_pod(
                    &mut detail_prim,
                    hand_pos + dir * 0.02,
                    p_mid,
                    p_tip,
                    pod_r,
                    [0.24, 0.46, 0.11, 1.0],
                    seg_id as u16,
                );
            }
        }
        // Iconic maroon/purple teardrop terminal bract bell hanging at peduncle tip
        append_banana_pod(
            &mut detail_prim,
            bell_pos,
            bell_pos - Vec3::new(0.0, 0.0, 0.10 * scale + 0.04),
            bell_pos - Vec3::new(0.0, 0.0, 0.22 * scale + 0.07),
            0.042 * scale + 0.018,
            [0.34, 0.07, 0.15, 1.0],
            bell_seg as u16,
        );
    }

    mesh.primitives.push(stem_prim);
    mesh.primitives.push(blade_prim);
    if !detail_prim.vertices.is_empty() {
        mesh.primitives.push(detail_prim);
    }

    let skeleton = BotanicalSkeleton {
        species: SpeciesPreset::Banana,
        age,
        season: params.season,
        segments,
    };
    let floating_leaves = crate::blueprint::audit_floating_leaves(&mesh, &skeleton, 1.25);

    GeneratedFlora {
        skeleton,
        mesh,
        wood_manifold,
        floating_leaves,
        silhouette_iou: None,
    }
}

fn sample_polyline(pts: &[Vec3], t: f32) -> (Vec3, Vec3, usize) {
    let n = pts.len().saturating_sub(1).max(1);
    let f = t.clamp(0.0, 1.0) * n as f32;
    let idx = (f.floor() as usize).min(n - 1);
    let local_t = (f - idx as f32).clamp(0.0, 1.0);
    let p = pts[idx].lerp(pts[idx + 1], local_t);
    let tangent = (pts[idx + 1] - pts[idx]).normalize_or_zero();
    (p, tangent, idx)
}

fn append_banana_blade(prim: &mut MeshPrimitive, frond: &FrondMeta, age: f32) {
    let mut rng = DeterministicRng::new(frond.tear_seed);
    let strips = 22usize; // along blade length [0.22..1.0]
    let t_start = 0.20f32;
    let t_end = 1.00f32;

    // Determine wind-split tears separately on left (-1) and right (+1) blade wings!
    // Tear probability increases with plant age & frond maturity (saplings stay mostly intact).
    let tear_prob = if frond.maturity < 0.16 {
        0.04 * age
    } else if frond.senescent {
        0.34 * age + 0.12
    } else {
        0.24 * age * (0.35 + 0.65 * frond.maturity)
    };

    for side_sign in [-1.0f32, 1.0f32] {
        let mut tear_after = vec![false; strips];
        for i in 2..(strips - 2) {
            if rng.next_f32() < tear_prob && !tear_after[i - 1] {
                tear_after[i] = true;
            }
        }

        // Partition strip indices into independent torn ribbon lobes `[start..=end]`
        let mut lobes: Vec<(usize, usize)> = Vec::new();
        let mut lobe_start = 0usize;
        for i in 0..strips {
            if tear_after[i] || i + 1 == strips {
                lobes.push((lobe_start, i + 1));
                lobe_start = i + 1;
            }
        }

        for (l_start, l_end) in lobes {
            if l_end <= l_start {
                continue;
            }
            let lobe_droop = if l_start > 0 {
                rng.range_f32(0.02, 0.11) * (0.4 + 0.6 * frond.maturity)
            } else {
                0.0
            };
            let lobe_twist = if l_start > 0 {
                rng.signed_f32() * 0.18
            } else {
                0.0
            };

            // Slight angular separation gap at tear boundaries so slits are crisp geometric cuts
            let rows = l_end - l_start + 1;
            let mut row_starts: Vec<u32> = Vec::with_capacity(rows);

            for r in 0..rows {
                let step_i = l_start + r;
                let u_along = step_i as f32 / strips as f32;
                let t = t_start + (t_end - t_start) * u_along.clamp(0.0, 1.0);
                let (mid_p, tangent, seg_idx) = sample_polyline(&frond.spine_pts, t);
                let joint_id = frond.petiole_seg_ids[seg_idx.min(frond.petiole_seg_ids.len() - 1)] as u16;

                let side_raw = tangent.cross(Vec3::Z).normalize_or_zero();
                let side = if side_raw.length_squared() > 0.25 {
                    side_raw * side_sign
                } else {
                    Vec3::new(-frond.az_dir.y, frond.az_dir.x, 0.0) * side_sign
                };
                let up_local = (side * side_sign).cross(tangent).normalize_or_zero();
                let up_vec = if up_local.z >= 0.0 { up_local } else { -up_local };

                // Broad paddle lamina width profile with crisp pointed banana apex
                let width_profile = (u_along.powf(0.52) * (1.0 - u_along).powf(0.62)) * 2.38;
                let w_here = (frond.blade_half_w * width_profile).max(0.005);

                // 3 cross-blade stations: 0 = midrib (continuous!), 1 = mid-wing (cupped up), 2 = outer margin
                let row_v0 = prim.vertices.len() as u32;
                row_starts.push(row_v0);

                for c in 0..3 {
                    let v_across = c as f32 / 2.0;
                    let cup_z = match c {
                        0 => 0.0,
                        1 => w_here * 0.17,
                        _ => w_here * (0.04 - lobe_droop * 1.45),
                    };
                    // Crisp V-shaped wind-split tear: zero gap at midrib (c=0), widening naturally toward outer margin (c=2)!
                    let tear_edge_slit = if (r == 0 && l_start > 0) || (r + 1 == rows && l_end < strips) {
                        let dir_in = if r == 0 { 1.0 } else { -1.0 };
                        let gap_mag = (0.018 + 0.036 * age) * v_across.powf(1.25);
                        tangent * (dir_in * gap_mag)
                    } else {
                        Vec3::ZERO
                    };
                    let pos = mid_p
                        + side * (w_here * v_across)
                        + up_vec * (cup_z + lobe_twist * v_across * 0.09)
                        + tear_edge_slit;

                    let n_dir = (up_vec + side * (0.28 * (v_across - 0.35))).normalize_or_zero();
                    let col = banana_blade_color(frond.maturity, frond.senescent, u_along, v_across);
                    prim.vertices.push(Vertex::new(
                        pos,
                        n_dir,
                        [v_across, u_along],
                        col,
                        [joint_id, 0, 0, 0],
                        [1.0, 0.0, 0.0, 0.0],
                    ));
                }
            }

            // Connect consecutive rows in this lobe
            for r in 0..(rows - 1) {
                let a = row_starts[r];
                let b = row_starts[r + 1];
                for c in 0..2u32 {
                    if side_sign > 0.0 {
                        prim.indices.extend_from_slice(&[
                            a + c, a + c + 1, b + c + 1,
                            a + c, b + c + 1, b + c,
                        ]);
                    } else {
                        prim.indices.extend_from_slice(&[
                            a + c, b + c + 1, a + c + 1,
                            a + c, b + c, b + c + 1,
                        ]);
                    }
                }
            }
        }
    }
}

fn banana_blade_color(maturity: f32, senescent: bool, u_along: f32, v_across: f32) -> [f32; 4] {
    if senescent {
        // Drooping lower fronds fade to olive-ochre / warm dried tan along outer margins
        let dry = (0.35 + 0.55 * v_across + 0.25 * u_along).clamp(0.0, 1.0);
        [
            0.28 + 0.24 * dry,
            0.34 + 0.04 * (1.0 - dry),
            0.10 + 0.06 * dry,
            1.0,
        ]
    } else if maturity < 0.22 {
        // Fresh emerging sunlit lime-green blades
        [
            0.22 + 0.08 * (1.0 - v_across),
            0.52 + 0.10 * (1.0 - v_across),
            0.09,
            1.0,
        ]
    } else {
        // Lush deep tropical banana green with paler sunlit midrib
        let midrib_glow = (1.0 - v_across) * 0.14;
        [
            0.12 + midrib_glow * 0.8 + 0.04 * u_along,
            0.38 + midrib_glow * 1.1 + 0.05 * (1.0 - maturity),
            0.07 + midrib_glow * 0.2,
            1.0,
        ]
    }
}

/// Append a small 6-sided closed banana pod or terminal bract bell.
fn append_banana_pod(
    prim: &mut MeshPrimitive,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    mid_r: f32,
    col: [f32; 4],
    joint_id: u16,
) {
    let dir = (p2 - p0).normalize_or_zero();
    let ref_v = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let n = ref_v.cross(dir).normalize_or_zero();
    let b = dir.cross(n).normalize_or_zero();
    let segs = 6usize;

    let stations = [(p0, mid_r * 0.35), (p1, mid_r), (p2, mid_r * 0.22)];
    let base = prim.vertices.len() as u32;
    let joints = [joint_id, 0, 0, 0];
    let weights = [1.0, 0.0, 0.0, 0.0];

    for (s_i, &(center, r)) in stations.iter().enumerate() {
        for j in 0..segs {
            let th = (j as f32 / segs as f32) * TAU;
            let rad_dir = n * th.cos() + b * th.sin();
            prim.vertices.push(Vertex::new(
                center + rad_dir * r,
                rad_dir,
                [j as f32 / segs as f32, s_i as f32 / 2.0],
                col,
                joints,
                weights,
            ));
        }
    }
    for s_i in 0..2u32 {
        let r0 = base + s_i * segs as u32;
        let r1 = base + (s_i + 1) * segs as u32;
        for j in 0..segs as u32 {
            let jn = (j + 1) % segs as u32;
            prim.indices.extend_from_slice(&[
                r0 + j, r0 + jn, r1 + jn,
                r0 + j, r1 + jn, r1 + j,
            ]);
        }
    }
    // End caps
    let c0 = prim.vertices.len() as u32;
    prim.vertices.push(Vertex::new(p0, -dir, [0.5, 0.0], col, joints, weights));
    let c2 = prim.vertices.len() as u32;
    prim.vertices.push(Vertex::new(p2, dir, [0.5, 1.0], col, joints, weights));
    let r_top = base + 2 * segs as u32;
    for j in 0..segs as u32 {
        let jn = (j + 1) % segs as u32;
        prim.indices.extend_from_slice(&[c0, base + jn, base + j]);
        prim.indices.extend_from_slice(&[c2, r_top + j, r_top + jn]);
    }
}
