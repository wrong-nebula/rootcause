//! Mature branch guides reconstructed from the supplied single-view species study.
//! Records are a parent index and normalized x, depth, height and radius (1/16000).
//! The first is the root anchor. Depth and the hierarchy at crossings are inferred.
use crate::{BotanicalSkeleton, BranchSegment, GeneratedFlora, SpeciesPreset, TreeParams};
use glam::Vec3;
use rootcause_core::DeterministicRng;

pub(crate) fn generate(params: &TreeParams) -> GeneratedFlora {
    let (guide, mature_height, modulus, density): (&[u8], f32, f32, f32) = match params.species {
        SpeciesPreset::LiveOak => (include_bytes!("live_oak.branches"), 25., 10.0e9, 810.),
        SpeciesPreset::AmericanElm => (include_bytes!("american_elm.branches"), 23., 9.2e9, 580.),
        SpeciesPreset::NorwaySpruce => (include_bytes!("norway_spruce.branches"), 15., 9.6e9, 450.),
        _ => unreachable!("reference species dispatch"),
    };
    let age = params.age.clamp(0.05, 1.);
    let height = params.height_m.unwrap_or(mature_height * age.powf(0.8));
    let mut rng = DeterministicRng::new(params.seed);
    let twist = if params.seed == 42 {
        0.
    } else {
        rng.range_f32(-0.85, 0.85)
    };
    let lean = if params.seed == 42 {
        0.
    } else {
        rng.range_f32(-0.07, 0.07)
    };
    let mut points = Vec::with_capacity(guide.len() / 10);
    let mut radii = Vec::with_capacity(points.capacity());
    let mut parents = Vec::with_capacity(points.capacity());
    for row in guide.chunks_exact(10) {
        let scalar = |offset| i16::from_le_bytes([row[offset], row[offset + 1]]) as f32 / 16000.;
        let parent = u16::from_le_bytes([row[0], row[1]]) as usize;
        let (x, y, z) = (scalar(2), scalar(4), scalar(6));
        let (s, c) = (twist * (0.35 + z)).sin_cos();
        let spread = (0.60 + age * 0.40) * height;
        points.push(Vec3::new(
            (x * c - y * s) * spread + lean * z * z * height,
            (x * s + y * c) * spread,
            z * height,
        ));
        radii.push((scalar(8) * height * age.powf(0.20)).max(0.003));
        parents.push(parent);
    }
    let mut size = vec![1usize; points.len()];
    let mut leader = vec![None; points.len()];
    for i in (1..points.len()).rev() {
        let p = parents[i];
        size[p] += size[i];
        if leader[p].is_none_or(|child| size[i] > size[child]) {
            leader[p] = Some(i);
        }
    }
    let mut segments: Vec<BranchSegment> = Vec::with_capacity(points.len());
    // Guide point zero is the ground anchor. Point i ends segment i - 1.
    for i in 1..points.len() {
        let p = parents[i];
        let parent = p.checked_sub(1);
        let order = parent.map_or(0, |id| segments[id].order + u8::from(leader[p] != Some(i)));
        let r_tip = radii[i];
        let r_base = if leader[p] == Some(i) {
            radii[p]
        } else {
            radii[p].min(r_tip * 1.15)
        };
        segments.push(BranchSegment {
            id: (i - 1) as u32,
            parent: parent.map(|j| j as u32),
            order,
            start: points[p],
            end: points[i],
            r_base,
            r_tip,
            is_petiole: false,
            foliage_mass_kg: if (leader[i].is_none()
                || (params.species == SpeciesPreset::NorwaySpruce
                    && order >= 1
                    && points[i].z > height * 0.10))
                && (params.season != crate::Season::Winter || params.species.keeps_winter_foliage())
            {
                if params.species == SpeciesPreset::NorwaySpruce {
                    0.038
                } else {
                    0.025
                }
            } else {
                0.
            },
        });
    }
    let mut skeleton = BotanicalSkeleton {
        species: params.species,
        age,
        season: params.season,
        segments,
    };
    let reach = skeleton.effective_reaches();
    for (segment, reach) in skeleton.segments.iter_mut().zip(reach) {
        segment.r_base = segment
            .r_base
            .max(crate::buckling_radius(reach, 4.05, modulus, density));
    }
    crate::growth::mesh::build(skeleton, params.seed)
}

#[cfg(test)]
mod tests {
    #[test]
    fn species_guides_have_one_anchor_and_connected_nonzero_branches() {
        for bytes in [
            include_bytes!("live_oak.branches").as_slice(),
            include_bytes!("american_elm.branches").as_slice(),
            include_bytes!("norway_spruce.branches").as_slice(),
        ] {
            assert_eq!(bytes.len() % 10, 0);
            assert_eq!(&bytes[2..8], &[0; 6]);
            let mut trunk_count = 0;
            let mut top = 0;
            for (i, row) in bytes.chunks_exact(10).enumerate().skip(1) {
                let parent = u16::from_le_bytes([row[0], row[1]]) as usize;
                assert!(parent < i);
                assert_ne!(row[2..8], bytes[parent * 10 + 2..parent * 10 + 8]);
                assert!(u16::from_le_bytes([row[8], row[9]]) > 0);
                top = top.max(i16::from_le_bytes([row[6], row[7]]));
                trunk_count += usize::from(parent == 0);
            }
            assert_eq!(top, 16000);
            assert_eq!(trunk_count, 1);
        }
    }
}
