//! Physically calibrated `hypbr` PBR material card registry & `llms.txt` catalog.
//!
//! Binds real-world measured reflectance, roughness, metallic, IOR, and subsurface hints
//! onto procedural flora, geology, terrain, and snow meshes without external textures.

use crate::{FloraMesh, MaterialSpec};
use serde::{Deserialize, Serialize};

/// One physically calibrated `hypbr` PBR material card.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HypbrMaterialCard {
    pub id: &'static str,
    pub category: &'static str,
    /// Linear sRGB base reflectance `[r, g, b]` calibrated to real-world albedo bounds.
    pub base_color: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub ior: f32,
    /// Optional subsurface scattering / translucency weight (`0..1`).
    pub sss_weight: f32,
    pub summary: &'static str,
}

/// Built-in physically calibrated `hypbr` catalog covering all Rootcause domains.
pub const HYPBR_CATALOG: &[HypbrMaterialCard] = &[
    HypbrMaterialCard {
        id: "alpine_granite",
        category: "geology",
        base_color: [0.46, 0.44, 0.42],
        roughness: 0.86,
        metallic: 0.0,
        ior: 1.54,
        sss_weight: 0.0,
        summary: "Coarse alpine biotite granite with speckled quartz-feldspar reflectance",
    },
    HypbrMaterialCard {
        id: "helvetic_limestone",
        category: "geology",
        base_color: [0.54, 0.53, 0.49],
        roughness: 0.84,
        metallic: 0.0,
        ior: 1.56,
        sss_weight: 0.0,
        summary: "Pale buff-grey Malm/Quinten marine limestone",
    },
    HypbrMaterialCard {
        id: "red_sandstone",
        category: "geology",
        base_color: [0.62, 0.40, 0.24],
        roughness: 0.90,
        metallic: 0.0,
        ior: 1.52,
        sss_weight: 0.0,
        summary: "Iron-oxide cross-bedded Navajo/Colorado ochre sandstone",
    },
    HypbrMaterialCard {
        id: "columnar_basalt",
        category: "geology",
        base_color: [0.19, 0.20, 0.22],
        roughness: 0.76,
        metallic: 0.0,
        ior: 1.58,
        sss_weight: 0.0,
        summary: "Dark fine-grained mafic volcanic basalt",
    },
    HypbrMaterialCard {
        id: "fjord_moss",
        category: "flora",
        base_color: [0.21, 0.36, 0.11],
        roughness: 0.95,
        metallic: 0.0,
        ior: 1.38,
        sss_weight: 0.25,
        summary: "Velvety damp nordic bryophyte cushion moss",
    },
    HypbrMaterialCard {
        id: "scots_pine_bark",
        category: "flora",
        base_color: [0.44, 0.28, 0.19],
        roughness: 0.91,
        metallic: 0.0,
        ior: 1.46,
        sss_weight: 0.0,
        summary: "Flaky cinnamon-orange upper Scots pine bark",
    },
    HypbrMaterialCard {
        id: "beech_bark",
        category: "flora",
        base_color: [0.35, 0.34, 0.28],
        roughness: 0.85,
        metallic: 0.0,
        ior: 1.45,
        sss_weight: 0.0,
        summary: "Smooth elephant-grey European beech bark (calibrated 88,87,71 sRGB)",
    },
    HypbrMaterialCard {
        id: "beech_foliage_summer",
        category: "flora",
        base_color: [0.34, 0.41, 0.23],
        roughness: 0.62,
        metallic: 0.0,
        ior: 1.42,
        sss_weight: 0.45,
        summary: "Calibrated summer European beech leaf reflectance (86,104,58 sRGB)",
    },
    HypbrMaterialCard {
        id: "saharan_sand",
        category: "terrain",
        base_color: [0.76, 0.60, 0.38],
        roughness: 0.87,
        metallic: 0.0,
        ior: 1.54,
        sss_weight: 0.05,
        summary: "Warm quartz aeolian dune sand with micro-glint specular",
    },
    HypbrMaterialCard {
        id: "alpine_powder_snow",
        category: "atmosphere",
        base_color: [0.91, 0.94, 0.98],
        roughness: 0.58,
        metallic: 0.0,
        ior: 1.31,
        sss_weight: 0.72,
        summary: "Fresh low-compaction crystalline alpine powder snow",
    },
    HypbrMaterialCard {
        id: "weathered_concrete",
        category: "architecture",
        base_color: [0.48, 0.47, 0.44],
        roughness: 0.88,
        metallic: 0.0,
        ior: 1.50,
        sss_weight: 0.0,
        summary: "Brutalist/polar-station weathered architectural concrete (`forma` bridge)",
    },
];

/// Look up a physically calibrated `hypbr` material card by ID (case-insensitive).
pub fn lookup_hypbr_card(id: &str) -> Option<&'static HypbrMaterialCard> {
    let key = id.trim().to_ascii_lowercase();
    HYPBR_CATALOG.iter().find(|c| c.id == key)
}

/// Compact `llms.txt` catalog string for zero-search agent material selection.
pub fn hypbr_llms_txt() -> String {
    let mut out = String::from("# hypbr Physically Calibrated PBR Material Cards\n");
    for c in HYPBR_CATALOG {
        out.push_str(&format!(
            "- {} [{}]: rgb=({:.2},{:.2},{:.2}) rough={:.2} ior={:.2} sss={:.2} — {}\n",
            c.id,
            c.category,
            c.base_color[0],
            c.base_color[1],
            c.base_color[2],
            c.roughness,
            c.ior,
            c.sss_weight,
            c.summary
        ));
    }
    out
}

/// Bind a `hypbr` material card onto the primary material of `mesh` (preserving vertex AO/strata
/// tint while calibrating base reflectance & roughness to physical PBR bounds).
pub fn apply_hypbr_card(mesh: &mut FloraMesh, card: &HypbrMaterialCard) {
    if mesh.materials.is_empty() {
        mesh.materials.push(MaterialSpec {
            name: format!("hypbr_{}", card.id),
            base_color: [card.base_color[0], card.base_color[1], card.base_color[2], 1.0],
            roughness: card.roughness,
            metallic: card.metallic,
            alpha_mode: crate::AlphaMode::Opaque,
            double_sided: false,
            texture_index: None,
        });
        return;
    }
    let mat = &mut mesh.materials[0];
    mat.name = format!("hypbr_{}", card.id);
    mat.roughness = card.roughness;
    mat.metallic = card.metallic;
    // Gently shift vertex colors of primitive 0 toward the calibrated card chroma while preserving AO
    if let Some(prim) = mesh.primitives.first_mut() {
        for v in &mut prim.vertices {
            let lum = (0.299 * v.color[0] + 0.587 * v.color[1] + 0.114 * v.color[2]).clamp(0.18, 1.0);
            let scale = (lum / 0.50).clamp(0.45, 1.45);
            v.color[0] = (card.base_color[0] * scale).clamp(0.03, 0.98);
            v.color[1] = (card.base_color[1] * scale).clamp(0.03, 0.98);
            v.color[2] = (card.base_color[2] * scale).clamp(0.03, 0.98);
        }
    }
}
