//! Pigment variation shared by the mesh and annual growth viewer.
//! Multipliers operate in linear RGB. Lighting remains a renderer input.
use crate::{GeneratedFlora, Season, SpeciesPreset};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

#[derive(Deserialize, Serialize)]
pub struct LeafReference {
    pub slug: String,
    pub page: String,
    pub caption: Option<String>,
    pub credit: Option<String>,
    /// Rounded hue of a reviewed green leaf region. Camera color is illustrative.
    pub green_hue_deg: Option<u16>,
    /// Normalized top-left and bottom-right of the reviewed sample.
    pub sample_region: Option<[f32; 4]>,
}

pub fn reference(species: SpeciesPreset) -> Option<&'static LeafReference> {
    static REFERENCES: OnceLock<Vec<LeafReference>> = OnceLock::new();
    REFERENCES
        .get_or_init(|| {
            serde_json::from_str(include_str!("leaf_references.json"))
                .expect("valid leaf references")
        })
        .iter()
        .find(|r| r.slug == species.slug())
}

pub fn palette(species: SpeciesPreset, season: Season) -> [[f32; 3]; 9] {
    let hue = reference(species)
        .and_then(|r| r.green_hue_deg)
        .unwrap_or(98);
    let cool = ((f32::from(hue) - 98.) / 45.).clamp(-1., 1.);
    // A weak, bounded hue bias avoids transferring exposure or white balance.
    let autumn = season == Season::Autumn && !species.keeps_winter_foliage();
    let bias = if autumn { 0. } else { cool };
    std::array::from_fn(|i| {
        let t = i as f32 / 8.;
        let color = if autumn {
            [0.79 + 0.21 * t, 0.55 + 0.45 * t, 0.72 - 0.19 * t]
        } else {
            [
                0.67 + 0.33 * t - 0.12 * bias,
                0.81 + 0.19 * t,
                0.93 - 0.29 * t + 0.13 * bias,
            ]
        };
        color.map(|v| v.clamp(0., 1.))
    })
}

fn noise(seed: u64, id: usize) -> f32 {
    let mut x = seed ^ (id as u64).wrapping_mul(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((x ^ (x >> 31)) >> 40) as f32 / 16_777_215.
}

/// Carry one pigment tendency along a branch axis, with smaller shoot-to-shoot
/// differences. Indices 1..=9 select palette entries; zero denotes bare wood.
pub(crate) fn tones(seed: u64, joints: impl Iterator<Item = (Option<usize>, u8)>) -> Vec<u8> {
    let mut axes: Vec<(u8, f32)> = Vec::with_capacity(joints.size_hint().0);
    joints
        .enumerate()
        .map(|(i, (parent, order))| {
            let axis = parent
                .and_then(|p| axes.get(p))
                .filter(|a| a.0 == order)
                .map_or_else(|| noise(seed, i), |a| a.1);
            axes.push((order, axis));
            let t = 0.65 * axis + 0.35 * noise(seed ^ 0x64ca3b50, i);
            1 + (t * 8.).round() as u8
        })
        .collect()
}

pub(crate) fn apply(tree: &mut GeneratedFlora, seed: u64) {
    let skeleton = &tree.skeleton;
    let colors = palette(skeleton.species, skeleton.season);
    let tones = tones(
        seed,
        skeleton
            .segments
            .iter()
            .map(|s| (s.parent.map(|i| i as usize), s.order)),
    );
    for primitive in tree.mesh.primitives.iter_mut().filter(|p| p.is_foliage) {
        for vertex in &mut primitive.vertices {
            let joint = usize::from(vertex.joints[0]);
            if let Some(tone) = tones.get(joint) {
                for (channel, factor) in vertex.color[..3]
                    .iter_mut()
                    .zip(colors[usize::from(*tone) - 1])
                {
                    *channel = (*channel * factor).clamp(0., 1.);
                }
            }
        }
    }
}

/// Dust upward-facing foliage pads and upper boughs with crisp winter snow (`snow_load in 0..=1`),
/// matching frosted alpine conifers in winter weather scenes.
pub fn apply_snow_dusting(tree: &mut GeneratedFlora, snow_load: f32) {
    let load = snow_load.clamp(0.0, 1.0);
    if load <= 0.01 {
        return;
    }
    let aabb = tree.mesh.aabb();
    let min_z = aabb.min.z;
    let span_z = (aabb.max.z - aabb.min.z).max(0.1);
    let snow_rgb = [0.94f32, 0.96, 1.0];
    for prim in tree.mesh.primitives.iter_mut().filter(|p| p.is_foliage) {
        for v in &mut prim.vertices {
            let h01 = ((v.position[2] - min_z) / span_z).clamp(0.0, 1.0);
            let up_facing = (v.normal[2].max(0.0)).powf(1.4);
            let w = (load * up_facing * (0.30 + 0.70 * h01) * 1.15).clamp(0.0, 0.85);
            for c in 0..3 {
                v.color[c] = v.color[c] * (1.0 - w) + snow_rgb[c] * w;
            }
        }
    }
}
