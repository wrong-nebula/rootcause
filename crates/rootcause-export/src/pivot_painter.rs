//! Pivot Painter 2.0 Baker (2× floating-point EXR hierarchy textures + `TEXCOORD_1` / UV2 channel).
//! Compatible with Unreal Engine 5 (`PivotPainter2FoliageShader`) and portable Three.js / Godot 4 / Unity shaders.

use crate::exr::encode_rgba32f_exr;
use rootcause_core::{EngineTarget, FloraMesh};
use rootcause_flora::BotanicalSkeleton;
use rootcause_physics::BiomechRig;
use serde::{Deserialize, Serialize};

/// Metadata contract accompanying the two Pivot Painter 2.0 EXR textures.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PivotPainter2Metadata {
    pub schema: String,
    pub target: EngineTarget,
    pub width: u32,
    pub height: u32,
    pub bone_count: usize,
    pub uv_channel: u32,
    pub pos_idx_exr: String,
    pub dir_ext_exr: String,
    /// Per-bone hierarchy depth (`0 = trunk`, `1 = primary`, `2 = secondary`, `3+ = twig/petiole`) & stiffness.
    pub bones: Vec<Pp2BoneEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pp2BoneEntry {
    pub index: u32,
    pub parent: u32,
    pub order: u8,
    pub is_petiole: bool,
    pub k_bend: f32,
    pub k_twist: f32,
    pub habel_c2: f32,
    pub habel_c4: f32,
}

/// Complete Pivot Painter 2.0 bake result (2 EXR byte buffers + JSON metadata + texture dimensions).
#[derive(Debug, Clone)]
pub struct PivotPainter2Bundle {
    pub width: u32,
    pub height: u32,
    /// Texture 1 (`RGBA32F` EXR): `RGB` = world pivot position (in target frame), `A` = parent bone index.
    pub pos_idx_exr_bytes: Vec<u8>,
    /// Texture 2 (`RGBA32F` EXR): `RGB` = normalized branch axis vector (in target frame), `A` = extent length.
    pub dir_ext_exr_bytes: Vec<u8>,
    pub metadata: PivotPainter2Metadata,
}

/// Bake Pivot Painter 2.0 textures (`pos_idx` + `dir_ext` RGBA32F OpenEXR) from a skeleton & biomech rig,
/// and populate `TEXCOORD_1` (`Vertex.uv2`) on `mesh` pointing each vertex to its owning hierarchy bone texel.
pub fn bake_pivot_painter_2(
    mesh: &mut FloraMesh,
    skeleton: &BotanicalSkeleton,
    rig: &BiomechRig,
    target: EngineTarget,
    asset_stem: &str,
) -> PivotPainter2Bundle {
    let n = skeleton.segments.len().max(1);
    let width = (n.next_power_of_two()).clamp(4, 64) as u32;
    let height = (((n as u32) + width - 1) / width).next_power_of_two().max(1);
    let total_px = (width * height) as usize;

    let mut pos_idx_px = vec![[0.0f32; 4]; total_px];
    let mut dir_ext_px = vec![[0.0f32, 0.0, 1.0, 0.0]; total_px];
    let mut bone_entries = Vec::with_capacity(skeleton.segments.len());

    let unit_scale = match target {
        EngineTarget::Unreal5 => 100.0f32, // centimeters
        _ => 1.0f32,                       // meters
    };

    for (i, seg) in skeleton.segments.iter().enumerate() {
        let pivot = target.convert_point(seg.start);
        let parent_id = seg.parent.unwrap_or(seg.id);
        pos_idx_px[i] = [pivot.x, pivot.y, pivot.z, parent_id as f32];

        let dir = target.convert_direction(seg.end - seg.start);
        let extent = seg.length() * unit_scale;
        dir_ext_px[i] = [dir.x, dir.y, dir.z, extent];

        if let Some(b) = rig.bones.get(i) {
            bone_entries.push(Pp2BoneEntry {
                index: seg.id,
                parent: parent_id,
                order: seg.order,
                is_petiole: seg.is_petiole,
                k_bend: b.stiffness.k_bend,
                k_twist: b.stiffness.k_twist,
                habel_c2: b.habel_c2,
                habel_c4: b.habel_c4,
            });
        }
    }

    // Stamp exact normalized texel center UV2 (`TEXCOORD_1`) onto every mesh vertex
    // using the vertex's raw segment ID `v.joints[0]` before skinning remap!
    assign_pivot_painter_uv2(mesh, width, height, skeleton.segments.len());

    let pos_idx_exr_bytes = encode_rgba32f_exr(width, height, &pos_idx_px);
    let dir_ext_exr_bytes = encode_rgba32f_exr(width, height, &dir_ext_px);

    let metadata = PivotPainter2Metadata {
        schema: "pivot_painter_2.0".to_string(),
        target,
        width,
        height,
        bone_count: skeleton.segments.len(),
        uv_channel: 1,
        pos_idx_exr: format!("{asset_stem}_pp2_pos_idx.exr"),
        dir_ext_exr: format!("{asset_stem}_pp2_dir_ext.exr"),
        bones: bone_entries,
    };

    PivotPainter2Bundle {
        width,
        height,
        pos_idx_exr_bytes,
        dir_ext_exr_bytes,
        metadata,
    }
}

/// Write Pivot Painter 2.0 texel-center coordinates into `Vertex.uv2` (`TEXCOORD_1`).
pub fn assign_pivot_painter_uv2(
    mesh: &mut FloraMesh,
    tex_width: u32,
    tex_height: u32,
    bone_count: usize,
) {
    let w = tex_width.max(1) as usize;
    let h = tex_height.max(1) as usize;
    let max_idx = bone_count.saturating_sub(1);
    for prim in &mut mesh.primitives {
        for v in &mut prim.vertices {
            let idx = (v.joints[0] as usize).min(max_idx);
            let px = idx % w;
            let py = idx / w;
            v.uv2 = [
                (px as f32 + 0.5) / w as f32,
                (py as f32 + 0.5) / h as f32,
            ];
        }
    }
}
