mod catalog_foliage;

use crate::foliage::{
    append_folded_spray_card, beech_target_mean_rgb, original::shoot_texture,
};
use crate::tube::{append_branch_tubes, TubeStyle};
use crate::{audit_floating_leaves, BotanicalSkeleton, GeneratedFlora, Season, SpeciesPreset};
use glam::Vec3;
use rootcause_core::{audit_manifold, AlphaMode, FloraMesh, MaterialSpec, MeshPrimitive};

pub(crate) fn build(skeleton: BotanicalSkeleton, seed: u64) -> GeneratedFlora {
    let mut mesh = FloraMesh::new();
    let bark = MaterialSpec {
        name: "growth_bark".into(),
        base_color: [1.; 4],
        roughness: 0.8,
        metallic: 0.,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    };
    mesh.materials.push(bark.clone());
    let mut wood = MeshPrimitive::new("growth_wood", 0, false);
    let height = skeleton.segments.iter().map(|s| s.end.z).fold(0., f32::max);
    append_branch_tubes(&mut wood, &skeleton.segments, TubeStyle::default(), height);
    let wood_manifold = audit_manifold(&wood.vertices, &wood.indices);
    mesh.primitives.push(wood);
    if (skeleton.season != Season::Winter || skeleton.species.keeps_winter_foliage())
        && skeleton.age > 0.
    {
        let magnolia = skeleton.species == SpeciesPreset::SouthernMagnolia;
        let card_width = match skeleton.species {
            SpeciesPreset::Catalog(id) => catalog_foliage::width_ratio(id.profile().foliage),
            _ => 1.,
        };
        let texture = match skeleton.species {
            SpeciesPreset::Catalog(id) => {
                catalog_foliage::texture(id.profile(), skeleton.season, seed)
            }
            species => {
                let season = skeleton.season;
                let green = match (species, season) {
                    (SpeciesPreset::SouthernMagnolia, _) => [48, 84, 52],
                    (SpeciesPreset::LiveOak, _) => [74, 99, 53],
                    (SpeciesPreset::NorwaySpruce, _) => [95, 136, 96],
                    (SpeciesPreset::EuropeanLarch, Season::Autumn) => [195, 153, 55],
                    (SpeciesPreset::EuropeanLarch, Season::Spring) => [125, 163, 75],
                    (SpeciesPreset::EuropeanLarch, _) => [86, 126, 60],
                    (SpeciesPreset::SilverBirch, Season::Autumn) => [216, 178, 48],
                    (SpeciesPreset::JapaneseMaple, Season::Autumn) => [188, 68, 44],
                    (SpeciesPreset::AmericanElm, Season::Autumn) => [181, 150, 62],
                    (SpeciesPreset::JapaneseMaple, Season::Summer) => [79, 129, 66],
                    (SpeciesPreset::SilverBirch, Season::Summer) => [96, 138, 62],
                    _ => beech_target_mean_rgb(season),
                };
                shoot_texture(species, season, green, seed)
            }
        };
        mesh.textures.push(if skeleton.species == SpeciesPreset::EuropeanBeech {
            super::beech_foliage::branchlet_texture(texture, seed)
        } else {
            texture
        });
        mesh.materials.push(MaterialSpec {
            name: "growth_leaves".into(),
            roughness: match skeleton.species {
                SpeciesPreset::SouthernMagnolia => 0.34,
                SpeciesPreset::LiveOak => 0.43,
                SpeciesPreset::AmericanElm => 0.68,
                _ => 0.58,
            },
            alpha_mode: AlphaMode::Mask { cutoff: 0.42 },
            double_sided: true,
            texture_index: Some(0),
            ..bark
        });
        let mut leaves = MeshPrimitive::new("growth_sprays", 1, true);
        for s in &skeleton.segments {
            if s.foliage_mass_kg == 0. {
                continue;
            }
            let direction = (s.end - s.start).normalize();
            let size = s.length().clamp(0.12, 0.38);
            let side = direction.any_orthonormal_vector();
            if skeleton.species == SpeciesPreset::EuropeanBeech {
                let fan = super::beech_foliage::SprayFan::new(
                    s.id as usize,
                    seed,
                    s.start,
                    s.end,
                    height,
                );
                for (t, forward, reach) in fan.sprays() {
                    let up = forward.cross(Vec3::Z).normalize().cross(forward);
                    let base = s.start.lerp(s.end, t) + up * (0.35 * 0.065 * reach);
                    append_folded_spray_card(
                        &mut leaves,
                        base,
                        forward,
                        Vec3::Z,
                        reach * 0.85,
                        reach,
                        reach * 0.065,
                        [1.; 4],
                        s.id as u16,
                    );
                }
                continue;
            }
            if magnolia {
                let cross = direction.cross(side);
                for leaf in 0..8 {
                    let t = (leaf as f32 + 0.5) / 8.;
                    let azimuth = leaf as f32 * 2.4 + s.id as f32;
                    let outward = side * azimuth.cos() + cross * azimuth.sin();
                    let forward = (direction * 0.32 + outward).normalize();
                    let length = (size * 0.8).clamp(0.14, 0.27);
                    append_folded_spray_card(
                        &mut leaves,
                        s.start.lerp(s.end, t),
                        forward,
                        Vec3::Z,
                        length * 0.46,
                        length,
                        length * 0.06,
                        [1.; 4],
                        s.id as u16,
                    );
                }
                continue;
            }
            if skeleton.species == SpeciesPreset::NorwaySpruce {
                // Lush overlapping feathery spruce needle boughs along every lateral whorl branch
                // (eliminates bare twig skeletons and builds plush sunlit conical spruce silhouettes!)
                let bough_sz = (s.length().max(0.22) * 1.45).clamp(0.42, 0.92);
                let horiz = Vec3::new(direction.x, direction.y, 0.0).normalize_or_zero();
                let horiz = if horiz.length_squared() > 0.25 { horiz } else { Vec3::X };
                let lat = Vec3::new(-horiz.y, horiz.x, 0.0);
                // 7 layered overlapping feathery needle shoots per spruce branch segment
                let layout: [(f32, f32, f32, f32, f32); 7] = [
                    (0.18, -0.78, -0.14, 0.92, 0.86),
                    (0.28,  0.78, -0.14, 0.92, 0.86),
                    (0.48, -0.62,  0.08, 1.04, 0.96),
                    (0.56,  0.62,  0.08, 1.04, 0.96),
                    (0.74, -0.42,  0.18, 0.98, 1.04),
                    (0.82,  0.42,  0.18, 0.98, 1.04),
                    (0.96,  0.00, -0.18, 1.08, 1.08),
                ];
                for &(t, sp_lat, sp_z, sc, shade) in &layout {
                    let fwd = (direction * 0.72 + lat * sp_lat + Vec3::Z * sp_z).normalize_or_zero();
                    let up_h = (Vec3::Z + lat * (sp_lat * 0.35)).normalize_or_zero();
                    let w = bough_sz * 0.95 * sc;
                    let l = bough_sz * 1.15 * sc;
                    append_folded_spray_card(
                        &mut leaves,
                        s.start.lerp(s.end, t),
                        fwd,
                        up_h,
                        w,
                        l,
                        bough_sz * 0.16,
                        [shade * 0.94, shade * 1.06, shade * 0.90, 1.0],
                        s.id as u16,
                    );
                }
                continue;
            }
            for (t, spread) in [(0.35, -0.9), (0.65, 0.9), (1.0, 0.0)] {
                append_folded_spray_card(
                    &mut leaves,
                    s.start.lerp(s.end, t),
                    (direction + side * spread).normalize(),
                    Vec3::Z,
                    size * card_width,
                    size * 1.1,
                    size * 0.12,
                    [1.; 4],
                    s.id as u16,
                );
            }
        }
        mesh.primitives.push(leaves);
    }
    // Beech cards represent a whole leafy branchlet. Its rooted base is on the
    // host axis, and its far corner includes half the width as well as its reach.
    let max_reach = if skeleton.species == SpeciesPreset::EuropeanBeech {
        super::beech_foliage::MAX_REACH_M * 1.1
    } else if skeleton.species == SpeciesPreset::NorwaySpruce {
        1.45
    } else {
        0.5
    };
    let mut floating_leaves = audit_floating_leaves(&mesh, &skeleton, max_reach);
    if skeleton.species == SpeciesPreset::EuropeanBeech {
        if let Some(leaves) = mesh.primitives.iter_mut().find(|p| p.is_foliage) {
            let hosts = skeleton.segments.iter().filter(|s| s.foliage_mass_kg > 0.).map(|s| (s.id as usize, s.end));
            for route in super::crown_gaps::extensions(hosts, seed) {
                route.cards(|id, socket, shoot| {
                    let start = leaves.vertices.len();
                    let length = shoot.length();
                    append_folded_spray_card(leaves, socket, shoot / length, Vec3::Z, length * super::crown_gaps::WIDTH, length, 0., [1.;4], id as u16);
                    let card = &leaves.vertices[start..];
                    let base = (Vec3::from(card[1].position) + Vec3::from(card[2].position)) * 0.5;
                    let host = &skeleton.segments[id];
                    floating_leaves.total_foliage_vertices += card.len();
                    if base.distance(socket) > 1e-4 { floating_leaves.floating_vertices += card.len(); }
                    for v in card {
                        let d = crate::blueprint::dist_point_to_seg_3d(Vec3::from(v.position), host.start, host.end);
                        floating_leaves.max_distance_to_skeleton_m = floating_leaves.max_distance_to_skeleton_m.max(d);
                    }
                });
            }
        }
    }
    GeneratedFlora {
        skeleton,
        mesh,
        wood_manifold,
        floating_leaves,
        silhouette_iou: None,
    }
}
