//! Pure-Rust glTF 2.0 binary (`.glb`) exporter:
//! - Automatic canonical Z-up RH meters -> glTF 2.0 Y-up RH meters conversion
//! - Multi-primitive PBR metallic-roughness materials (`OPAQUE` bark/wood, `MASK` + `doubleSided` foliage)
//! - Embedded procedural PNG textures + vertex colors (`COLOR_0`)
//! - Full hierarchical skeletal skinning (`nodes`, `skins`, `inverseBindMatrices`, `JOINTS_0`, `WEIGHTS_0`)

use crate::png::encode_rgba_png;
use crate::terrain_pbr::PrebakedTerrainPbr;
use crate::textures::{classify_material, generate_procedural_pbr_maps};
use glam::{Mat4, Quat, Vec3};
use rootcause_core::{AlphaMode, EngineTarget, FloraMesh, TextureImage};
use rootcause_physics::{BiomechRig, SkinRig, WindSimulation};
use serde_json::{json, Value};

/// Export metadata embedded under `asset.extras.rootcause` in the `.glb`.
#[derive(Debug, Clone)]
pub struct GlbMetadata {
    pub name: String,
    pub species: String,
    pub seed: u64,
    pub age: f32,
    pub season: String,
    pub lint_clean: bool,
    /// Procedural PBR map resolution in px (0 = engine default 512).
    pub pbr_tex_res: u32,
}

/// Export a canonical `FloraMesh` + `SkinRig` (+ optional `BiomechRig` summary) to glTF 2.0 `.glb` bytes.
pub fn export_flora_glb(
    mesh: &FloraMesh,
    skin: &SkinRig,
    biomech: Option<&BiomechRig>,
    meta: &GlbMetadata,
) -> Vec<u8> {
    export_flora_glb_animated(mesh, skin, biomech, None, meta)
}

/// Export a canonical `FloraMesh` + `SkinRig` + optional baked Quigley `WindSimulation` animation clip
/// to glTF 2.0 `.glb` bytes (with `TEXCOORD_1` Pivot Painter 2.0 UVs and Y-up RH skeletal animation).
pub fn export_flora_glb_animated(
    mesh: &FloraMesh,
    skin: &SkinRig,
    biomech: Option<&BiomechRig>,
    wind_sim: Option<&WindSimulation>,
    meta: &GlbMetadata,
) -> Vec<u8> {
    export_flora_glb_with_terrain_pbr(mesh, skin, biomech, wind_sim, None, meta)
}

/// Export a canonical `FloraMesh` to glTF 2.0 `.glb` bytes, optionally binding prebaked
/// high-resolution (`1024²`–`2048²`) multi-layer terrain PBR maps directly onto material `0`.
pub fn export_flora_glb_with_terrain_pbr(
    mesh: &FloraMesh,
    skin: &SkinRig,
    biomech: Option<&BiomechRig>,
    wind_sim: Option<&WindSimulation>,
    terrain_pbr: Option<&PrebakedTerrainPbr>,
    meta: &GlbMetadata,
) -> Vec<u8> {
    // Clone, remap vertex joint indices into `0..skin.joints.len()`, bake universal PBR
    // albedo, and synthesize seamless procedural PBR detail maps (albedo/normal/roughness).
    let mut remapped = mesh.clone();
    remapped.remap_joints(&skin.segment_to_joint);

    let mut tex_repeat: Vec<bool> = vec![false; remapped.textures.len()];
    let mut mat_extra_normal: Vec<Option<(usize, f32)>> = vec![None; remapped.materials.len()];
    let mut mat_extra_mr: Vec<Option<usize>> = vec![None; remapped.materials.len()];
    let mut mat_extra_ao: Vec<Option<usize>> = vec![None; remapped.materials.len()];

    if let Some(pbr) = terrain_pbr {
        if !remapped.materials.is_empty() {
            let ai = remapped.textures.len();
            remapped.textures.push(pbr.albedo.clone());
            tex_repeat.push(false);
            let ni = remapped.textures.len();
            remapped.textures.push(pbr.normal.clone());
            tex_repeat.push(false);
            let mri = remapped.textures.len();
            remapped.textures.push(pbr.metallic_roughness.clone());
            tex_repeat.push(false);

            remapped.materials[0].texture_index = Some(ai);
            remapped.materials[0].base_color = [1.0, 1.0, 1.0, 1.0];
            remapped.materials[0].roughness = 1.0;
            remapped.materials[0].metallic = 0.0;
            mat_extra_normal[0] = Some((ni, pbr.normal_scale));
            mat_extra_mr[0] = Some(mri);
            mat_extra_ao[0] = Some(mri);

            for prim in &mut remapped.primitives {
                if prim.material_index == 0 {
                    for v in &mut prim.vertices {
                        v.color = [1.0, 1.0, 1.0, v.color[3]];
                    }
                }
            }
        }
    }

    bake_universal_pbr_albedo(&mut remapped, meta.pbr_tex_res);
    tex_repeat.resize(remapped.textures.len(), false);
    mat_extra_normal.resize(remapped.materials.len(), None);
    mat_extra_mr.resize(remapped.materials.len(), None);
    mat_extra_ao.resize(remapped.materials.len(), None);

    let mut mat_is_foliage = vec![false; remapped.materials.len()];
    for prim in &remapped.primitives {
        if prim.material_index < mat_is_foliage.len() && prim.is_foliage {
            mat_is_foliage[prim.material_index] = true;
        }
    }
    for mi in 0..remapped.materials.len() {
        if mat_extra_normal[mi].is_some() {
            continue; // Already bound to high-res PrebakedTerrainPbr
        }
        let has_mask = matches!(remapped.materials[mi].alpha_mode, AlphaMode::Mask { .. });
        let kind = classify_material(
            &meta.species,
            &remapped.materials[mi].name,
            mat_is_foliage[mi],
            has_mask,
        );
        if let Some(kind) = kind {
            let include_albedo = remapped.materials[mi].texture_index.is_none();
            let maps = generate_procedural_pbr_maps(
                kind,
                &remapped.materials[mi].name,
                remapped.materials[mi].roughness,
                remapped.materials[mi].metallic,
                meta.seed ^ (mi as u64).wrapping_mul(0x9E37_79B9),
                include_albedo,
                meta.pbr_tex_res,
            );
            if let Some(albedo_tex) = maps.albedo {
                let ti = remapped.textures.len();
                remapped.textures.push(albedo_tex);
                tex_repeat.push(maps.repeat_sampler);
                remapped.materials[mi].texture_index = Some(ti);
            }
            let ni = remapped.textures.len();
            remapped.textures.push(maps.normal);
            tex_repeat.push(maps.repeat_sampler);
            mat_extra_normal[mi] = Some((ni, maps.normal_scale));

            let mri = remapped.textures.len();
            remapped.textures.push(maps.metallic_roughness);
            tex_repeat.push(maps.repeat_sampler);
            mat_extra_mr[mi] = Some(mri);
        }
    }

    let mut bin: Vec<u8> = Vec::with_capacity(256 * 1024);
    let mut buffer_views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();

    let push_bytes = |bin: &mut Vec<u8>,
                      views: &mut Vec<Value>,
                      bytes: &[u8],
                      target: Option<u32>|
     -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let offset = bin.len();
        bin.extend_from_slice(bytes);
        let idx = views.len();
        let mut bv = json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": bytes.len()
        });
        if let Some(t) = target {
            bv["target"] = json!(t);
        }
        views.push(bv);
        idx
    };

    // 1. Pack embedded procedural PNG textures (encoded concurrently in deterministic slot order)
    let encoded_pngs: Vec<Vec<u8>> = {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if remapped.textures.len() > 1 {
                std::thread::scope(|scope| {
                    let handles: Vec<_> = remapped
                        .textures
                        .iter()
                        .map(|tex| scope.spawn(move || encode_rgba_png(tex.width, tex.height, &tex.rgba)))
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("PNG encoder worker panicked"))
                        .collect()
                })
            } else {
                remapped
                    .textures
                    .iter()
                    .map(|tex| encode_rgba_png(tex.width, tex.height, &tex.rgba))
                    .collect()
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            remapped
                .textures
                .iter()
                .map(|tex| encode_rgba_png(tex.width, tex.height, &tex.rgba))
                .collect()
        }
    };

    let mut images_json: Vec<Value> = Vec::with_capacity(remapped.textures.len());
    let mut textures_json: Vec<Value> = Vec::with_capacity(remapped.textures.len());
    for ((ti, tex), png_bytes) in remapped.textures.iter().enumerate().zip(encoded_pngs.iter()) {
        let bv_idx = push_bytes(&mut bin, &mut buffer_views, png_bytes, None);
        let img_idx = images_json.len();
        images_json.push(json!({
            "name": tex.name,
            "bufferView": bv_idx,
            "mimeType": "image/png"
        }));
        let sampler_idx = if tex_repeat.get(ti).copied().unwrap_or(false) {
            1
        } else {
            0
        };
        textures_json.push(json!({
            "sampler": sampler_idx,
            "source": img_idx
        }));
    }

    // 2. Materials
    let mut materials_json: Vec<Value> = Vec::with_capacity(remapped.materials.len());
    for (mi, mat) in remapped.materials.iter().enumerate() {
        let roughness_factor = if mat_extra_mr[mi].is_some() {
            1.0
        } else {
            mat.roughness
        };
        let mut pbr = json!({
            "baseColorFactor": mat.base_color,
            "roughnessFactor": roughness_factor,
            "metallicFactor": mat.metallic
        });
        if let Some(ti) = mat.texture_index {
            pbr["baseColorTexture"] = json!({ "index": ti });
        }
        if let Some(mri) = mat_extra_mr[mi] {
            pbr["metallicRoughnessTexture"] = json!({ "index": mri });
        }
        let mut m = json!({
            "name": mat.name,
            "pbrMetallicRoughness": pbr,
            "doubleSided": mat.double_sided
        });
        if let Some((ni, scale)) = mat_extra_normal[mi] {
            m["normalTexture"] = json!({ "index": ni, "scale": scale });
        }
        if let Some(aoi) = mat_extra_ao[mi] {
            m["occlusionTexture"] = json!({ "index": aoi, "strength": 0.80 });
        }
        match mat.alpha_mode {
            AlphaMode::Opaque => {
                m["alphaMode"] = json!("OPAQUE");
            }
            AlphaMode::Mask { cutoff } => {
                m["alphaMode"] = json!("MASK");
                m["alphaCutoff"] = json!(cutoff);
            }
        }
        materials_json.push(m);
    }

    // 3. Mesh primitives (converted from canonical Z-up RH -> glTF Y-up RH via EngineTarget::ThreeJs)
    let mut primitives_json: Vec<Value> = Vec::new();
    for prim in &remapped.primitives {
        if prim.vertices.is_empty() || prim.indices.is_empty() {
            continue;
        }
        let vcount = prim.vertices.len();
        let mut pos_bytes = Vec::with_capacity(vcount * 12);
        let mut norm_bytes = Vec::with_capacity(vcount * 12);
        let mut tan_bytes = Vec::with_capacity(vcount * 16);
        let mut uv_bytes = Vec::with_capacity(vcount * 8);
        let mut uv2_bytes = Vec::with_capacity(vcount * 8);
        let mut col_bytes = Vec::with_capacity(vcount * 16);
        let mut joint_bytes = Vec::with_capacity(vcount * 8);
        let mut weight_bytes = Vec::with_capacity(vcount * 16);

        let mut pos_yup = Vec::with_capacity(vcount);
        let mut norm_yup = Vec::with_capacity(vcount);
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];

        for v in &prim.vertices {
            let p_yup = EngineTarget::ThreeJs.convert_point(Vec3::from_array(v.position));
            let n_yup = EngineTarget::ThreeJs.convert_direction(Vec3::from_array(v.normal));
            pos_yup.push(p_yup);
            norm_yup.push(n_yup);
            let pa = p_yup.to_array();
            for c in 0..3 {
                min_p[c] = min_p[c].min(pa[c]);
                max_p[c] = max_p[c].max(pa[c]);
                pos_bytes.extend_from_slice(&pa[c].to_le_bytes());
                norm_bytes.extend_from_slice(&n_yup.to_array()[c].to_le_bytes());
            }
            for &u in &v.uv {
                uv_bytes.extend_from_slice(&u.to_le_bytes());
            }
            for &u in &v.uv2 {
                uv2_bytes.extend_from_slice(&u.to_le_bytes());
            }
            for &c in &v.color {
                col_bytes.extend_from_slice(&c.to_le_bytes());
            }
            for &j in &v.joints {
                joint_bytes.extend_from_slice(&j.to_le_bytes());
            }
            for &w in &v.weights {
                weight_bytes.extend_from_slice(&w.to_le_bytes());
            }
        }

        // Compute smooth per-vertex glTF 2.0 TANGENT (VEC4) in Y-up space for tangent-space normal maps
        let mut tan_acc_vec = vec![Vec3::ZERO; vcount];
        let mut bitan_acc_vec = vec![Vec3::ZERO; vcount];
        for tri in prim.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= vcount || i1 >= vcount || i2 >= vcount {
                continue;
            }
            let e1 = pos_yup[i1] - pos_yup[i0];
            let e2 = pos_yup[i2] - pos_yup[i0];
            let uv0 = prim.vertices[i0].uv;
            let uv1 = prim.vertices[i1].uv;
            let uv2 = prim.vertices[i2].uv;
            let du1 = uv1[0] - uv0[0];
            let dv1 = uv1[1] - uv0[1];
            let du2 = uv2[0] - uv0[0];
            let dv2 = uv2[1] - uv0[1];
            let det = du1 * dv2 - du2 * dv1;
            if det.abs() > 1e-8 {
                let r = 1.0 / det;
                let t = (e1 * dv2 - e2 * dv1) * r;
                let b = (e2 * du1 - e1 * du2) * r;
                tan_acc_vec[i0] += t;
                tan_acc_vec[i1] += t;
                tan_acc_vec[i2] += t;
                bitan_acc_vec[i0] += b;
                bitan_acc_vec[i1] += b;
                bitan_acc_vec[i2] += b;
            }
        }
        for i in 0..vcount {
            let n = norm_yup[i].normalize_or_zero();
            let t_raw = tan_acc_vec[i];
            let t_ortho = t_raw - n * n.dot(t_raw);
            let (t, w) = if t_ortho.length_squared() > 1e-10 {
                let tn = t_ortho.normalize();
                let w = if n.cross(tn).dot(bitan_acc_vec[i]) < 0.0 {
                    -1.0f32
                } else {
                    1.0f32
                };
                (tn, w)
            } else {
                let fallback = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                (fallback.cross(n).normalize_or_zero(), 1.0f32)
            };
            for &c in &[t.x, t.y, t.z, w] {
                tan_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }

        let mut idx_bytes = Vec::with_capacity(prim.indices.len() * 4);
        for &idx in &prim.indices {
            idx_bytes.extend_from_slice(&idx.to_le_bytes());
        }

        let pos_bv = push_bytes(&mut bin, &mut buffer_views, &pos_bytes, Some(34962));
        let norm_bv = push_bytes(&mut bin, &mut buffer_views, &norm_bytes, Some(34962));
        let tan_bv = push_bytes(&mut bin, &mut buffer_views, &tan_bytes, Some(34962));
        let uv_bv = push_bytes(&mut bin, &mut buffer_views, &uv_bytes, Some(34962));
        let uv2_bv = push_bytes(&mut bin, &mut buffer_views, &uv2_bytes, Some(34962));
        let col_bv = push_bytes(&mut bin, &mut buffer_views, &col_bytes, Some(34962));
        let joint_bv = push_bytes(&mut bin, &mut buffer_views, &joint_bytes, Some(34962));
        let weight_bv = push_bytes(&mut bin, &mut buffer_views, &weight_bytes, Some(34962));
        let idx_bv = push_bytes(&mut bin, &mut buffer_views, &idx_bytes, Some(34963));

        let pos_acc = accessors.len();
        accessors.push(json!({
            "bufferView": pos_bv,
            "componentType": 5126, // FLOAT
            "count": vcount,
            "type": "VEC3",
            "min": min_p,
            "max": max_p
        }));

        let norm_acc = accessors.len();
        accessors.push(json!({
            "bufferView": norm_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC3"
        }));

        let tan_acc = accessors.len();
        accessors.push(json!({
            "bufferView": tan_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC4"
        }));

        let uv_acc = accessors.len();
        accessors.push(json!({
            "bufferView": uv_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC2"
        }));

        let uv2_acc = accessors.len();
        accessors.push(json!({
            "bufferView": uv2_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC2"
        }));

        let col_acc = accessors.len();
        accessors.push(json!({
            "bufferView": col_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC4"
        }));

        let joint_acc = accessors.len();
        accessors.push(json!({
            "bufferView": joint_bv,
            "componentType": 5123, // UNSIGNED_SHORT
            "count": vcount,
            "type": "VEC4"
        }));

        let weight_acc = accessors.len();
        accessors.push(json!({
            "bufferView": weight_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC4"
        }));

        let idx_acc = accessors.len();
        accessors.push(json!({
            "bufferView": idx_bv,
            "componentType": 5125, // UNSIGNED_INT
            "count": prim.indices.len(),
            "type": "SCALAR"
        }));

        primitives_json.push(json!({
            "attributes": {
                "POSITION": pos_acc,
                "NORMAL": norm_acc,
                "TANGENT": tan_acc,
                "TEXCOORD_0": uv_acc,
                "TEXCOORD_1": uv2_acc,
                "COLOR_0": col_acc,
                "JOINTS_0": joint_acc,
                "WEIGHTS_0": weight_acc
            },
            "indices": idx_acc,
            "material": prim.material_index,
            "mode": 4
        }));
    }

    // 4. Skeletal skinning nodes & inverseBindMatrices (converted to glTF Y-up RH meters)
    let has_skin = !skin.joints.is_empty();
    let mut nodes_json: Vec<Value> = Vec::new();
    let mut skins_json: Vec<Value> = Vec::new();

    if has_skin {
        let mut ibm_bytes = Vec::with_capacity(skin.joints.len() * 64);
        for j in &skin.joints {
            let world_yup = EngineTarget::ThreeJs.convert_point(j.world_pos);
            let ibm = Mat4::from_translation(-world_yup);
            for &f in ibm.as_ref() {
                ibm_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        let ibm_bv = push_bytes(&mut bin, &mut buffer_views, &ibm_bytes, None);
        let ibm_acc = accessors.len();
        accessors.push(json!({
            "bufferView": ibm_bv,
            "componentType": 5126,
            "count": skin.joints.len(),
            "type": "MAT4"
        }));

        // Node 0: root container; Node 1: skinned mesh; Nodes 2..2+J: joints
        let joint_node_offset = 2usize;
        let mut root_children = vec![1usize];
        let mut joint_children: Vec<Vec<usize>> = vec![Vec::new(); skin.joints.len()];
        let mut joint_node_indices: Vec<usize> = Vec::with_capacity(skin.joints.len());

        for (ji, j) in skin.joints.iter().enumerate() {
            let node_id = joint_node_offset + ji;
            joint_node_indices.push(node_id);
            if let Some(pj) = j.parent_joint {
                joint_children[pj].push(node_id);
            } else {
                root_children.push(node_id);
            }
        }

        nodes_json.push(json!({
            "name": meta.name,
            "children": root_children
        }));
        nodes_json.push(json!({
            "name": format!("{}_mesh", meta.name),
            "mesh": 0,
            "skin": 0
        }));

        for (ji, j) in skin.joints.iter().enumerate() {
            let t_yup = EngineTarget::ThreeJs.convert_point(j.local_translation);
            let mut n = json!({
                "name": j.name,
                "translation": t_yup.to_array()
            });
            if !joint_children[ji].is_empty() {
                n["children"] = json!(joint_children[ji]);
            }
            nodes_json.push(n);
        }

        skins_json.push(json!({
            "name": format!("{}_skin", meta.name),
            "inverseBindMatrices": ibm_acc,
            "skeleton": joint_node_offset,
            "joints": joint_node_indices
        }));
    } else {
        nodes_json.push(json!({
            "name": meta.name,
            "mesh": 0
        }));
    }

    // 5. Optional baked Quigley wind skeletal animation clip (glTF 2.0 `animations`)
    let mut animations_json: Vec<Value> = Vec::new();
    if has_skin {
        if let Some(sim) = wind_sim {
            if sim.frames.len() >= 2 {
                let mut time_bytes = Vec::with_capacity(sim.frames.len() * 4);
                let t_min = sim.frames.first().unwrap().time_s;
                let t_max = sim.frames.last().unwrap().time_s;
                for f in &sim.frames {
                    time_bytes.extend_from_slice(&f.time_s.to_le_bytes());
                }
                let time_bv = push_bytes(&mut bin, &mut buffer_views, &time_bytes, None);
                let time_acc = accessors.len();
                accessors.push(json!({
                    "bufferView": time_bv,
                    "componentType": 5126,
                    "count": sim.frames.len(),
                    "type": "SCALAR",
                    "min": [t_min],
                    "max": [t_max]
                }));

                let mut channels = Vec::with_capacity(skin.joints.len());
                let mut samplers = Vec::with_capacity(skin.joints.len());
                let joint_node_offset = 2usize;

                for (ji, j) in skin.joints.iter().enumerate() {
                    let seg_id = j.segment_id as usize;
                    let mut rot_bytes = Vec::with_capacity(sim.frames.len() * 16);
                    for f in &sim.frames {
                        let q_zup = f
                            .local_rotations
                            .get(seg_id)
                            .copied()
                            .unwrap_or(Quat::IDENTITY)
                            .normalize();
                        // Basis change B: (x, y, z) -> (x, z, -y) (det = +1 pure rotation)
                        let q_yup = Quat::from_xyzw(q_zup.x, q_zup.z, -q_zup.y, q_zup.w).normalize();
                        for &c in &q_yup.to_array() {
                            rot_bytes.extend_from_slice(&c.to_le_bytes());
                        }
                    }
                    let rot_bv = push_bytes(&mut bin, &mut buffer_views, &rot_bytes, None);
                    let rot_acc = accessors.len();
                    accessors.push(json!({
                        "bufferView": rot_bv,
                        "componentType": 5126,
                        "count": sim.frames.len(),
                        "type": "VEC4"
                    }));
                    let sampler_idx = samplers.len();
                    samplers.push(json!({
                        "input": time_acc,
                        "output": rot_acc,
                        "interpolation": "LINEAR"
                    }));
                    channels.push(json!({
                        "sampler": sampler_idx,
                        "target": {
                            "node": joint_node_offset + ji,
                            "path": "rotation"
                        }
                    }));
                }

                animations_json.push(json!({
                    "name": "wind_gust",
                    "channels": channels,
                    "samplers": samplers
                }));
            }
        }
    }

    // Pad BIN chunk to 4-byte boundary
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let mut rc_extras = json!({
        "species": meta.species,
        "seed": meta.seed,
        "age": meta.age,
        "season": meta.season,
        "lint_clean": meta.lint_clean,
        "joint_count": skin.joints.len()
    });
    if let Some(b) = biomech {
        rc_extras["total_mass_kg"] = json!(b.total_mass_kg);
        rc_extras["min_buckling_safety"] = json!(b.min_buckling_safety);
        rc_extras["max_preload_angle_deg"] = json!(b.max_preload_angle_deg);
    }
    if let Some(sim) = wind_sim {
        rc_extras["wind_max_tip_sway_m"] = json!(sim.max_tip_sway_m);
        rc_extras["wind_max_petiole_twist_deg"] = json!(sim.max_petiole_twist_deg);
    }

    let mut gltf = json!({
        "asset": {
            "version": "2.0",
            "generator": "rootcause 0.1.0",
            "extras": { "rootcause": rc_extras }
        },
        "scene": 0,
        "scenes": [{ "name": "RootcauseScene", "nodes": [0] }],
        "nodes": nodes_json,
        "meshes": [{ "name": meta.name, "primitives": primitives_json }],
        "materials": materials_json,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{ "byteLength": bin.len() }]
    });

    if !skins_json.is_empty() {
        gltf["skins"] = json!(skins_json);
    }
    if !animations_json.is_empty() {
        gltf["animations"] = json!(animations_json);
    }
    if !images_json.is_empty() {
        gltf["images"] = json!(images_json);
        gltf["textures"] = json!(textures_json);
        gltf["samplers"] = json!([
            {
                "magFilter": 9729, // LINEAR
                "minFilter": 9987, // LINEAR_MIPMAP_LINEAR
                "wrapS": 33071,    // CLAMP_TO_EDGE
                "wrapT": 33071
            },
            {
                "magFilter": 9729, // LINEAR
                "minFilter": 9987, // LINEAR_MIPMAP_LINEAR
                "wrapS": 10497,    // REPEAT (tileable bark/rock/moss/water PBR maps)
                "wrapT": 10497
            }
        ]);
    }

    let mut json_bytes = serde_json::to_vec(&gltf).expect("glTF JSON serialization is infallible");
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(0x20); // RFC glTF 2.0 requires space padding for JSON chunk
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    // 12-byte GLB header
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
    glb.extend_from_slice(&2u32.to_le_bytes()); // version 2
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON chunk
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
    glb.extend_from_slice(&json_bytes);
    // BIN chunk
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
    glb.extend_from_slice(&bin);
    glb
}

fn linear_to_srgb_u8(c: f32) -> u8 {
    let x = c.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Ensure untextured primitives carrying linear vertex colors (`COLOR_0`) render with accurate
/// albedo across both `COLOR_0`-multiplying engines (Three.js, Godot, UE5, Unity) and
/// `baseColor`-driven path tracers (e.g. `jolteon` OpenPBR):
/// - Clean `[0,1]^2` UV sheets (terrains, dunes, snowfields, leaf sheets): rasterize linear
///   `v.color * mat.base_color` into a deterministic `128x128` sRGB `baseColorTexture` and
///   reset `baseColorFactor` and `COLOR_0` to `[1,1,1,1]` (zero double-darkening).
/// - Volumetric / non-sheet primitives (bark, marching-tetrahedra rock, 3D moss): factor
///   channel-wise `max(v.color)` into `mat.base_color` and normalize `COLOR_0 /= max` so
///   `baseColorFactor * COLOR_0` remains mathematically identical while `baseColorFactor` alone
///   carries the true material color instead of `[1,1,1,1]`.
fn bake_universal_pbr_albedo(mesh: &mut FloraMesh, tex_res: u32) {
    let prim_count = mesh.primitives.len();
    for pi in 0..prim_count {
        if mesh.primitives[pi].vertices.is_empty() || mesh.primitives[pi].indices.len() < 3 {
            continue;
        }
        let mat_idx = mesh.primitives[pi].material_index;
        if mat_idx >= mesh.materials.len() || mesh.materials[mat_idx].texture_index.is_some() {
            continue;
        }

        let (mut sum_c, mut max_c) = ([0.0f64; 3], [0.0f32; 3]);
        let (mut u_min, mut u_max) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut v_min, mut v_max) = (f32::INFINITY, f32::NEG_INFINITY);
        for v in &mesh.primitives[pi].vertices {
            for c in 0..3 {
                let cv = v.color[c].clamp(0.0, 1.0);
                sum_c[c] += cv as f64;
                if cv > max_c[c] {
                    max_c[c] = cv;
                }
            }
            u_min = u_min.min(v.uv[0]);
            u_max = u_max.max(v.uv[0]);
            v_min = v_min.min(v.uv[1]);
            v_max = v_max.max(v.uv[1]);
        }
        let n = mesh.primitives[pi].vertices.len() as f64;
        let mean = [(sum_c[0] / n) as f32, (sum_c[1] / n) as f32, (sum_c[2] / n) as f32];
        let diff_from_white = (1.0 - mean[0]).abs() + (1.0 - mean[1]).abs() + (1.0 - mean[2]).abs();
        if diff_from_white < 0.04 {
            continue;
        }

        // Clone material if shared by another primitive so adjustments stay isolated
        let shared = mesh
            .primitives
            .iter()
            .enumerate()
            .any(|(oi, op)| oi != pi && op.material_index == mat_idx);
        let own_mat_idx = if shared {
            let cloned = mesh.materials[mat_idx].clone();
            mesh.materials.push(cloned);
            let ni = mesh.materials.len() - 1;
            mesh.primitives[pi].material_index = ni;
            ni
        } else {
            mat_idx
        };

        let is_unit_uv_sheet = u_min >= -0.02
            && u_max <= 1.02
            && v_min >= -0.02
            && v_max <= 1.02
            && (u_max - u_min) >= 0.55
            && (v_max - v_min) >= 0.55;

        let base = mesh.materials[own_mat_idx].base_color;
        if is_unit_uv_sheet {
            // Vertex-colour bake resolution: engine default 512 (was 128 —
            // a 128 px sheet stretched across a 100 m terrain read as a
            // blurred colour smear at 1080p); overridable with `tex_res(N)`.
            let res = if tex_res == 0 { 512usize } else { (tex_res as usize).clamp(64, 2048) };
            let mut accum = vec![[0.0f32; 4]; res * res];
            let prim = &mesh.primitives[pi];
            for tri in prim.indices.chunks_exact(3) {
                let v0 = &prim.vertices[tri[0] as usize];
                let v1 = &prim.vertices[tri[1] as usize];
                let v2 = &prim.vertices[tri[2] as usize];
                let x0 = v0.uv[0] * (res - 1) as f32;
                let y0 = v0.uv[1] * (res - 1) as f32;
                let x1 = v1.uv[0] * (res - 1) as f32;
                let y1 = v1.uv[1] * (res - 1) as f32;
                let x2 = v2.uv[0] * (res - 1) as f32;
                let y2 = v2.uv[1] * (res - 1) as f32;
                let area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
                if area.abs() < 1e-6 {
                    continue;
                }
                let inv_area = 1.0 / area;
                let min_x = x0.min(x1).min(x2).floor().clamp(0.0, (res - 1) as f32) as usize;
                let max_x = x0.max(x1).max(x2).ceil().clamp(0.0, (res - 1) as f32) as usize;
                let min_y = y0.min(y1).min(y2).floor().clamp(0.0, (res - 1) as f32) as usize;
                let max_y = y0.max(y1).max(y2).ceil().clamp(0.0, (res - 1) as f32) as usize;
                for py in min_y..=max_y {
                    let cy = py as f32;
                    for px in min_x..=max_x {
                        let cx = px as f32;
                        let w0 = ((x1 - cx) * (y2 - cy) - (x2 - cx) * (y1 - cy)) * inv_area;
                        let w1 = ((x2 - cx) * (y0 - cy) - (x0 - cx) * (y2 - cy)) * inv_area;
                        let w2 = 1.0 - w0 - w1;
                        if w0 >= -0.02 && w1 >= -0.02 && w2 >= -0.02 {
                            let idx = py * res + px;
                            let r = (w0 * v0.color[0] + w1 * v1.color[0] + w2 * v2.color[0]) * base[0];
                            let g = (w0 * v0.color[1] + w1 * v1.color[1] + w2 * v2.color[1]) * base[1];
                            let b = (w0 * v0.color[2] + w1 * v1.color[2] + w2 * v2.color[2]) * base[2];
                            accum[idx][0] += r;
                            accum[idx][1] += g;
                            accum[idx][2] += b;
                            accum[idx][3] += 1.0;
                        }
                    }
                }
            }
            // 2-pass neighbor fill for any uncovered border texels
            for _ in 0..2 {
                let prev = accum.clone();
                for py in 0..res {
                    for px in 0..res {
                        let idx = py * res + px;
                        if prev[idx][3] > 0.0 {
                            continue;
                        }
                        let mut s = [0.0f32; 4];
                        for dy in -1i32..=1 {
                            for dx in -1i32..=1 {
                                let nx = px as i32 + dx;
                                let ny = py as i32 + dy;
                                if nx >= 0 && nx < res as i32 && ny >= 0 && ny < res as i32 {
                                    let p = prev[ny as usize * res + nx as usize];
                                    if p[3] > 0.0 {
                                        s[0] += p[0] / p[3];
                                        s[1] += p[1] / p[3];
                                        s[2] += p[2] / p[3];
                                        s[3] += 1.0;
                                    }
                                }
                            }
                        }
                        if s[3] > 0.0 {
                            accum[idx] = s;
                        }
                    }
                }
            }
            let fallback = [mean[0] * base[0], mean[1] * base[1], mean[2] * base[2]];
            let mut rgba = vec![255u8; res * res * 4];
            for (i, a) in accum.iter().enumerate() {
                let (r, g, b) = if a[3] > 0.0 {
                    (a[0] / a[3], a[1] / a[3], a[2] / a[3])
                } else {
                    (fallback[0], fallback[1], fallback[2])
                };
                rgba[i * 4] = linear_to_srgb_u8(r);
                rgba[i * 4 + 1] = linear_to_srgb_u8(g);
                rgba[i * 4 + 2] = linear_to_srgb_u8(b);
                rgba[i * 4 + 3] = 255;
            }
            let tex_idx = mesh.textures.len();
            mesh.textures.push(TextureImage {
                name: format!("{}_albedo", mesh.materials[own_mat_idx].name),
                width: res as u32,
                height: res as u32,
                rgba,
            });
            mesh.materials[own_mat_idx].texture_index = Some(tex_idx);
            mesh.materials[own_mat_idx].base_color = [1.0, 1.0, 1.0, base[3]];
            for v in &mut mesh.primitives[pi].vertices {
                v.color = [1.0, 1.0, 1.0, v.color[3]];
            }
        } else {
            // Factor channel-wise max(v.color) into baseColorFactor and normalize COLOR_0
            // so `baseColorFactor * COLOR_0` is invariant while `baseColorFactor` alone is accurate.
            let scale = [
                max_c[0].clamp(0.02, 1.0),
                max_c[1].clamp(0.02, 1.0),
                max_c[2].clamp(0.02, 1.0),
            ];
            mesh.materials[own_mat_idx].base_color = [
                (base[0] * scale[0]).clamp(0.0, 1.0),
                (base[1] * scale[1]).clamp(0.0, 1.0),
                (base[2] * scale[2]).clamp(0.0, 1.0),
                base[3],
            ];
            for v in &mut mesh.primitives[pi].vertices {
                v.color[0] = (v.color[0] / scale[0]).clamp(0.0, 1.0);
                v.color[1] = (v.color[1] / scale[1]).clamp(0.0, 1.0);
                v.color[2] = (v.color[2] / scale[2]).clamp(0.0, 1.0);
            }
        }
    }
}
