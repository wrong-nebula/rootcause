//! Foliage silhouettes on the same four-triangle, joint-bound cards as the
//! existing annual trees. One texture describes a leaf or a short leafy shoot.
//! Counts and dimensions are representative drawing choices at this mesh LOD.
use crate::foliage::bleed_transparent_rgb;
use crate::growth::catalog::{Foliage, Profile};
use crate::Season;
use glam::Vec2;
use rootcause_core::{DeterministicRng, TextureImage};
use std::f32::consts::PI;

const SIDE: usize = 128;

struct Spray {
    rgba: Vec<u8>,
    tint: [u8; 3],
    rng: DeterministicRng,
    toothed: bool,
    pointed_lobes: bool,
    arched_veins: bool,
    fresh_tips: bool,
    flat_needles: bool,
}

impl Spray {
    // Coordinates are in texels, with +y running from the petiole to the tip.
    // Paint an organ only inside its bounding box. Small leaflets stay cheap.
    fn stroke(&mut self, base: Vec2, tip: Vec2, width: f32, shade: f32, blade: bool, lobes: u8) {
        let axis = tip - base;
        let len = axis.length();
        let dir = axis / len;
        // One coherent displacement and pigment shift per organ. Resampling
        // inside the pixel loop would break veins and turn the lamina speckled.
        let bend = self.rng.range_f32(-1., 1.)
            * if blade && width < 2. {
                0.07 * len
            } else {
                0.22 * width
            };
        let pigment = self.rng.range_f32(-0.10, 0.10);
        let tooth_phase = self.rng.next_f32();
        let teeth = (len * 0.32).clamp(5., 18.);
        let young = if self.fresh_tips {
            (base.y / SIDE as f32).powi(2)
        } else {
            0.
        };
        let min = (base.min(tip) - width - bend.abs() - 1.).max(Vec2::ZERO);
        let max = (base.max(tip) + width + bend.abs() + 1.).min(Vec2::splat(SIDE as f32 - 1.));
        for y in min.y as usize..=max.y as usize {
            for x in min.x as usize..=max.x as usize {
                let d = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - base;
                let t = d.dot(dir) / len;
                if !(0.0..=1.).contains(&t) {
                    continue;
                }
                let signed = dir.perp_dot(d) - bend * (PI * t).sin();
                let across = signed.abs();
                let mut radius = width;
                if blade {
                    radius *= if self.flat_needles && width < 2. {
                        (1. - (2. * t - 1.).powi(8)).max(0.).sqrt()
                    } else {
                        (PI * t).sin().max(0.).powf(0.72)
                    };
                    if lobes > 0 {
                        let phase =
                            (f32::from(lobes) * t + if signed < 0. { 0.16 } else { 0. }).fract();
                        let tip = if self.pointed_lobes {
                            1. - (phase - 0.62).abs() * 1.8
                        } else {
                            (0.5 - 0.5 * (2. * PI * phase).cos()).sqrt()
                        };
                        radius *= 0.48 + 0.52 * tip;
                    } else if self.toothed && width >= 4. {
                        let tooth = (t * teeth + tooth_phase).fract();
                        radius *= 0.88 + 0.12 * tooth;
                    }
                }
                let alpha = (radius - across + 0.5).clamp(0., 1.);
                if alpha == 0. {
                    continue;
                }
                let index = ((SIDE - 1 - y) * SIDE + x) * 4;
                let transverse = (across / radius.max(1.)).min(1.);
                let midrib = (1. - across / (0.55 + 0.03 * width)).clamp(0., 1.);
                let secondary = if blade && width >= 4. {
                    let sweep = if self.arched_veins {
                        transverse * transverse * 1.6
                    } else {
                        transverse * 0.92
                    };
                    let row = (t * 6.2 - sweep + tooth_phase).rem_euclid(1.);
                    (1. - row.min(1. - row) * 10.).max(0.) * (1. - transverse * 0.65)
                } else {
                    0.
                };
                let vein = 0.17 * midrib + 0.090 * secondary;
                let light = shade + pigment + 0.075 * t - 0.085 * transverse
                    + 0.032 * (signed / radius.max(1.))
                    + vein;
                self.rgba[index] = (self.tint[0] as f32 * light + 12. * young + 5. * vein) as u8;
                self.rgba[index + 1] = (self.tint[1] as f32 * light + 16. * young) as u8;
                self.rgba[index + 2] = (self.tint[2] as f32 * light - 7. * pigment) as u8;
                // Warm petioles, unequal chlorophyll along the blade and a
                // slightly yellower growing edge are visible even in flat light.
                let warmth = if blade { 3. * t + 6. * pigment } else { 14. };
                self.rgba[index] = (self.rgba[index] as f32 + warmth) as u8;
                self.rgba[index + 2] = (self.rgba[index + 2] as f32 - warmth * 0.42) as u8;
                self.rgba[index + 3] = self.rgba[index + 3].max((255. * alpha) as u8);
            }
        }
    }

    fn stem(&mut self, a: Vec2, b: Vec2, width: f32) {
        self.stroke(a, b, width, 0.70, false, 0);
    }

    fn blade(&mut self, a: Vec2, b: Vec2, width: f32, lobes: u8) {
        self.stroke(a, b, width, 0.91, true, lobes);
    }

    /// Paint a single continuous blade from one half of its outline. Coordinates
    /// are in texels relative to the petiole centre, bottom to apex. This keeps
    /// overhanging lobes and basal notches that a width-per-row curve would lose.
    fn outline(&mut self, edge: &[(f32, f32)], veins: &[(f32, f32, f32)], toothed: bool) {
        let base = Vec2::new(64., edge[0].1);
        self.stem(Vec2::new(64., 0.), base, 1.45);
        let half = |side: f32, rng: &mut DeterministicRng| {
            let span = rng.range_f32(0.94, 1.04);
            let lift = rng.range_f32(-2., 2.);
            let mut points = Vec::new();
            for (index, &(x, y)) in edge.iter().enumerate() {
                if toothed && index > 0 {
                    let prev = edge[index - 1];
                    let count = ((x - prev.0).hypot(y - prev.1) / 4.5) as usize;
                    for j in 1..=count {
                        let t = j as f32 / (count + 1) as f32;
                        let radius = prev.0 + (x - prev.0) * t;
                        let h = prev.1 + (y - prev.1) * t;
                        points.push(Vec2::new(
                            64. + side * (radius * span + 1.0),
                            h + lift * radius / 50. + 0.65,
                        ));
                        points.push(Vec2::new(
                            64. + side * (radius * span - 0.3),
                            h + lift * radius / 50. + 1.25,
                        ));
                    }
                }
                points.push(Vec2::new(64. + side * x * span, y + lift * x / 50.));
            }
            points
        };
        let mut poly = half(1., &mut self.rng);
        poly.extend(half(-1., &mut self.rng).into_iter().rev().skip(1));
        let top = edge.last().unwrap().1;
        let lateral: Vec<_> = veins
            .iter()
            .flat_map(|&(y, x, h)| {
                [-1., 1.].map(|sign| (Vec2::new(64., y), Vec2::new(64. + sign * x, h)))
            })
            .collect();
        let pigment = self.rng.range_f32(-0.04, 0.04);
        let mut intersections = Vec::with_capacity(poly.len());
        for row in 0..SIDE {
            intersections.clear();
            let y = row as f32 + 0.5;
            for (&a, &b) in poly.iter().zip(poly.iter().cycle().skip(1)) {
                if (a.y > y) != (b.y > y) {
                    intersections.push(a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y));
                }
            }
            intersections.sort_by(f32::total_cmp);
            for pair in intersections.chunks_exact(2) {
                for col in
                    (pair[0].floor().max(0.) as usize)..(pair[1].ceil().min(SIDE as f32) as usize)
                {
                    let v = Vec2::new(col as f32 + 0.5, y);
                    let alpha = (v.x - pair[0] + 0.5).min(pair[1] - v.x + 0.5).clamp(0., 1.);
                    let t = ((y - base.y) / (top - base.y)).clamp(0., 1.);
                    let x = v.x - 64.;
                    let mut rib = (1. - x.abs() / (1.25 - 0.7 * t)).max(0.);
                    for &(a, b) in &lateral {
                        let ab = b - a;
                        let k = ((v - a).dot(ab) / ab.length_squared()).clamp(0., 1.);
                        let dist = v.distance(a + ab * k);
                        rib = rib.max((1. - dist / 1.10).max(0.) * (1. - 0.70 * k));
                    }
                    let minor = ((y * 0.59 - x.abs() * 0.28).sin().max(0.)).powi(9);
                    let light =
                        0.84 + 0.14 * t + 0.04 * x / 54. + pigment + 0.26 * rib + 0.025 * minor;
                    let k = ((SIDE - 1 - row) * SIDE + col) * 4;
                    for (c, base) in self.tint.iter().enumerate() {
                        self.rgba[k + c] =
                            (*base as f32 * light + if c == 0 { 6. * rib } else { 0. }) as u8;
                    }
                    self.rgba[k + 3] = self.rgba[k + 3].max((alpha * 255.) as u8);
                }
            }
        }
    }

    fn pinnate(&mut self, base: Vec2, tip: Vec2, pairs: usize, reach: f32) {
        self.stem(base, tip, 1.);
        let axis = tip - base;
        let dir = axis.normalize();
        let side = dir.perp();
        for i in 0..pairs {
            let t = (i as f32 + 1.) / (pairs as f32 + 1.);
            let a = base + t * axis;
            let length = reach * (0.7 + 0.3 * (PI * t).sin());
            for sign in [-1., 1.] {
                self.blade(a, a + length * (0.5 * dir + sign * side), length * 0.19, 0);
            }
        }
        self.blade(tip - 0.10 * axis, tip + dir * reach * 0.45, reach * 0.19, 0);
    }

    fn needles(&mut self, base: Vec2, tip: Vec2, radial: bool, feather: bool) {
        self.stem(base, tip, if feather { 0.9 } else { 1.6 });
        let count = if feather { 25 } else { 19 };
        for i in 0..count {
            let t = (i as f32 + 0.5) / count as f32;
            for sign in [-1., 1.] {
                let len = (10. + 26. * (PI * t).sin()) * self.rng.range_f32(0.81, 1.13);
                let slope = if feather { 0.28 } else { 0.62 };
                let pitch = slope + self.rng.range_f32(-0.20, 0.28);
                let a = base.lerp(tip, t) + Vec2::Y * self.rng.range_f32(-1.7, 1.7);
                self.blade(
                    a,
                    a + Vec2::new(sign * len, len * pitch),
                    if feather { 0.9 } else { 1.75 },
                    0,
                );
                if radial {
                    let reach = self.rng.range_f32(-0.55, 0.55);
                    self.blade(a, a + len * Vec2::new(reach, 0.86), 1.4, 0);
                }
            }
        }
    }

    fn clustered_needles(&mut self, base: Vec2, tip: Vec2, fascicle: Option<usize>) {
        self.stem(base, tip, 1.5);
        // Pine fascicles share a short sheath and point forward together.
        // Cedar and larch short shoots instead bear many radiating needles.
        for i in 0..11 {
            let t = (i as f32 + 0.5) / 12.;
            let side = if i % 2 == 0 { -1. } else { 1. };
            let axis = base.lerp(tip, t);
            let hub = axis + Vec2::new(side * (6. + 8. * (PI * t).sin()), 5.);
            self.stem(axis, hub, 0.95);
            let n = fascicle.unwrap_or(13);
            for j in 0..n {
                let centered = j as f32 / (n - 1) as f32 - 0.5;
                let a = if fascicle.is_some() {
                    side * 0.77 + centered * 0.48
                } else {
                    centered * 4.9
                };
                let a = a + self.rng.range_f32(-0.14, 0.14);
                let len = self.rng.range_f32(0.74, 1.0)
                    * if fascicle.is_some() {
                        26. + 20. * (1. - t)
                    } else {
                        15. + 6. * (PI * t).sin()
                    };
                self.blade(hub, hub + len * Vec2::new(a.sin(), a.cos()), 0.82, 0);
            }
        }
    }

    fn scaly_shoot(&mut self, base: Vec2, tip: Vec2) {
        self.stem(base, tip, 1.4);
        let axis = tip - base;
        let dir = axis.normalize();
        for i in 0..7 {
            let a = base + axis * (i as f32 / 8.);
            for sign in [-1., 1.] {
                let end = a + dir * (4. + 0.08 * axis.length()) + dir.perp() * sign * 1.9;
                self.blade(a, end, 2.1, 0);
            }
        }
    }
}

pub(super) fn width_ratio(form: Foliage) -> f32 {
    match form {
        Foliage::Needles | Foliage::Scales => 0.72,
        Foliage::Compound => 0.88,
        _ => 1.,
    }
}

pub(super) fn texture(profile: &Profile, season: Season, seed: u64) -> TextureImage {
    let genus = profile.latin.split_whitespace().next().unwrap_or("");
    let tint = match (season, profile.evergreen) {
        (Season::Autumn, false)
            if matches!(
                genus,
                "Acer" | "Cornus" | "Liquidambar" | "Nyssa" | "Oxydendrum"
            ) =>
        {
            [166, 90, 46]
        }
        (Season::Autumn, false) if matches!(genus, "Quercus" | "Fagus") => [153, 110, 65],
        (Season::Summer | Season::Winter, true) if profile.latin == "Picea pungens" => {
            [90, 126, 129]
        }
        (Season::Autumn, false) if matches!(genus, "Taxodium" | "Metasequoia") => [168, 110, 60],
        (Season::Autumn, false) => [187, 150, 63],
        (Season::Spring, _) => [109, 148, 73],
        (_, true) => [71, 109, 70],
        _ => [82, 121, 64],
    };
    let name = format!("{}_foliage_{season:?}", profile.slug).to_lowercase();
    let slug_seed = profile
        .slug
        .bytes()
        .fold(seed, |hash, b| hash.rotate_left(7) ^ u64::from(b));
    let mut spray = Spray {
        rgba: vec![0; SIDE * SIDE * 4],
        tint,
        rng: DeterministicRng::new(slug_seed),
        toothed: matches!(
            genus,
            "Fagus"
                | "Betula"
                | "Tilia"
                | "Celtis"
                | "Zelkova"
                | "Carpinus"
                | "Alnus"
                | "Prunus"
                | "Castanea"
                | "Morus"
                | "Broussonetia"
                | "Aesculus"
                | "Juglans"
                | "Carya"
                | "Eriobotrya"
                | "Arbutus"
                | "Oxydendrum"
                | "Koelreuteria"
        ),
        pointed_lobes: matches!(
            profile.latin.as_str(),
            "Quercus rubra" | "Quercus palustris"
        ),
        arched_veins: genus == "Cornus",
        fresh_tips: season == Season::Spring,
        flat_needles: matches!(genus, "Abies" | "Tsuga"),
    };
    let base = Vec2::new(64., 0.);
    let tip = Vec2::new(64., 115.);
    match profile.foliage {
        Foliage::Needles if genus == "Pinus" => {
            let count = match profile.latin.as_str() {
                "Pinus strobus" | "Pinus parviflora" => 5,
                "Pinus taeda" | "Pinus palustris" | "Pinus ponderosa" => 3,
                _ => 2,
            };
            spray.clustered_needles(base, tip - Vec2::Y * 11., Some(count));
        }
        Foliage::Needles if matches!(genus, "Larix" | "Cedrus") => {
            spray.clustered_needles(base, tip, None)
        }
        Foliage::Needles => spray.needles(
            base,
            tip,
            matches!(genus, "Picea" | "Cryptomeria"),
            matches!(genus, "Taxodium" | "Metasequoia"),
        ),
        Foliage::Scales => {
            spray.scaly_shoot(base, tip);
            for i in 0..4 {
                let a = base.lerp(tip, 0.12 + i as f32 * 0.18);
                for sign in [-1., 1.] {
                    let b = a + Vec2::new(sign * (47. - i as f32 * 7.), 35.);
                    spray.scaly_shoot(a, b);
                    for split in [0.38, 0.66] {
                        let fork = a.lerp(b, split);
                        spray.scaly_shoot(fork, fork + Vec2::new(sign * 7., 16. - 4. * split));
                    }
                }
            }
        }
        Foliage::Compound if genus == "Aesculus" || profile.latin == "Acer griseum" => {
            let hub = Vec2::new(64., 32.);
            spray.stem(base, hub, 1.5);
            let count = if genus == "Aesculus" { 5 } else { 3 };
            for i in 0..count {
                let u = 2. * i as f32 / (count - 1) as f32 - 1.;
                let a = u * 1.05;
                let length = 89. - 27. * u.abs();
                let axis = Vec2::new(a.sin(), a.cos());
                let petiolule = hub + 8. * axis;
                spray.stem(hub, petiolule, 0.9);
                spray.blade(petiolule, hub + length * axis, 8.5, 0);
            }
        }
        Foliage::Compound if matches!(genus, "Jacaranda" | "Delonix" | "Gymnocladus") => {
            spray.stem(base, tip, 1.3);
            for i in 0..4 {
                let a = base.lerp(tip, 0.12 + i as f32 * 0.19);
                for sign in [-1., 1.] {
                    spray.pinnate(a, a + Vec2::new(sign * (44. - i as f32 * 5.), 22.), 5, 8.);
                }
            }
            spray.pinnate(tip - Vec2::Y * 25., tip, 3, 7.);
        }
        Foliage::Compound => {
            let pairs = if matches!(profile.latin.as_str(), "Acer negundo" | "Carya ovata") {
                2
            } else {
                5
            };
            spray.pinnate(base, tip - Vec2::Y * 7., pairs, 37.);
        }
        Foliage::Lobed if matches!(genus, "Acer" | "Liquidambar" | "Firmiana" | "Platanus") => {
            let star = genus == "Liquidambar";
            let deep = star || profile.latin == "Acer saccharinum";
            let sinus = if deep { 21. } else { 33. };
            let outline = [
                (0., 31.),
                (16., 23.),
                (28., 25.),
                (36., 21.),
                (34., 32.),
                (48., 35.),
                (35., 44.),
                (sinus, 51.),
                (45., 54.),
                (46., 62.),
                (58., 78.),
                (43., 72.),
                (40., 78.),
                (28., 69.),
                (if deep { 10. } else { 17. }, 68.),
                (19., 91.),
                (13., 87.),
                (9., 102.),
                (6., 100.),
                (0., 122.),
            ];
            spray.outline(
                &outline,
                &[
                    (31., 49., 36.),
                    (33., 55., 76.),
                    (61., 18., 90.),
                    (80., 10., 102.),
                ],
                false,
            );
        }
        Foliage::Lobed if genus == "Liriodendron" => {
            spray.outline(
                &[
                    (0., 31.),
                    (18., 26.),
                    (31., 31.),
                    (50., 26.),
                    (42., 40.),
                    (33., 52.),
                    (41., 54.),
                    (50., 64.),
                    (53., 104.),
                    (38., 97.),
                    (20., 93.),
                    (0., 91.),
                ],
                &[
                    (33., 48., 29.),
                    (47., 41., 56.),
                    (60., 49., 83.),
                    (73., 42., 99.),
                ],
                false,
            );
        }
        Foliage::Lobed if genus == "Quercus" => {
            let edge: &[(f32, f32)] = if spray.pointed_lobes {
                &[
                    (0., 19.),
                    (11., 29.),
                    (16., 30.),
                    (24., 28.),
                    (22., 42.),
                    (15., 47.),
                    (23., 49.),
                    (36., 48.),
                    (34., 54.),
                    (36., 63.),
                    (26., 65.),
                    (18., 72.),
                    (29., 73.),
                    (36., 82.),
                    (30., 84.),
                    (29., 95.),
                    (22., 93.),
                    (14., 91.),
                    (15., 100.),
                    (11., 108.),
                    (8., 104.),
                    (0., 122.),
                ]
            } else {
                &[
                    (0., 19.),
                    (6., 24.),
                    (10., 31.),
                    (16., 32.),
                    (22., 31.),
                    (25., 34.),
                    (25., 38.),
                    (18., 44.),
                    (12., 47.),
                    (13., 50.),
                    (20., 51.),
                    (31., 51.),
                    (35., 54.),
                    (36., 59.),
                    (33., 63.),
                    (21., 67.),
                    (18., 71.),
                    (20., 75.),
                    (30., 77.),
                    (33., 80.),
                    (33., 86.),
                    (29., 90.),
                    (24., 90.),
                    (15., 86.),
                    (13., 88.),
                    (15., 96.),
                    (14., 101.),
                    (9., 103.),
                    (7., 108.),
                    (6., 114.),
                    (3., 119.),
                    (0., 120.),
                ]
            };
            spray.outline(
                edge,
                &[
                    (25., 23., 34.),
                    (37., 32., 55.),
                    (52., 31., 79.),
                    (68., 23., 89.),
                    (85., 12., 101.),
                ],
                false,
            );
        }
        Foliage::Broad if genus == "Ilex" => {
            spray.outline(
                &[
                    (0., 19.),
                    (12., 21.),
                    (26., 19.),
                    (24., 27.),
                    (23., 34.),
                    (34., 41.),
                    (28., 44.),
                    (27., 53.),
                    (34., 65.),
                    (27., 66.),
                    (23., 74.),
                    (25., 88.),
                    (20., 85.),
                    (13., 91.),
                    (0., 122.),
                ],
                &[
                    (25., 26., 21.),
                    (34., 33., 42.),
                    (48., 32., 65.),
                    (62., 24., 86.),
                    (78., 13., 90.),
                ],
                false,
            );
        }
        Foliage::Broad if matches!(genus, "Cercis" | "Tilia" | "Cercidiphyllum" | "Paulownia") => {
            spray.outline(
                &[
                    (0., 40.),
                    (8., 29.),
                    (20., 22.),
                    (32., 22.),
                    (44., 29.),
                    (50., 43.),
                    (50., 55.),
                    (46., 69.),
                    (37., 81.),
                    (24., 93.),
                    (12., 101.),
                    (0., 119.),
                ],
                &[
                    (40., 42., 31.),
                    (41., 47., 59.),
                    (42., 37., 81.),
                    (60., 25., 91.),
                    (78., 13., 102.),
                ],
                matches!(genus, "Tilia" | "Cercidiphyllum"),
            );
        }
        Foliage::Lobed if matches!(genus, "Sassafras" | "Broussonetia") => {
            let hub = Vec2::new(64., 32.);
            spray.stem(base, hub, 1.3);
            spray.blade(hub, Vec2::new(68., 120.), 25., 0);
            spray.blade(hub + Vec2::Y * 7., Vec2::new(110., 88.), 16., 0);
            if spray.rng.next_f32() > 0.4 {
                spray.blade(hub + Vec2::Y * 10., Vec2::new(18., 92.), 15., 0);
            }
        }
        Foliage::Fan => {
            let hub = Vec2::new(64., 27.);
            spray.stem(base, hub, 1.4);
            for i in -26..=26 {
                let a = i as f32 / 26. * 0.9;
                let length = 71. - 7. * (-40. * a * a).exp();
                spray.blade(hub, hub + length * Vec2::new(a.sin(), a.cos()), 3., 0);
            }
        }
        Foliage::Broad | Foliage::Lobed => {
            // A woody spray bearing several simple leaves. Aesculus, for
            // comparison, has one palmately compound leaf per card above.
            let lobes = if profile.foliage == Foliage::Lobed {
                4
            } else {
                0
            };
            let width = if matches!(genus, "Magnolia" | "Diospyros") {
                16.
            } else if matches!(genus, "Olea" | "Melaleuca" | "Eucalyptus")
                || profile.latin == "Quercus phellos"
            {
                4.
            } else {
                12.
            };
            spray.stem(base, tip, 1.2);
            for i in 0..6 {
                let sign = if i % 2 == 0 { -1. } else { 1. };
                let a = base.lerp(tip, 0.10 + i as f32 * 0.13);
                let b = a + Vec2::new(sign * (45. - i as f32 * 2.), 26.);
                spray.blade(a, b, width, lobes);
            }
            spray.blade(
                tip - Vec2::Y * 21.,
                tip + Vec2::Y * 11.,
                0.78 * width,
                lobes,
            );
        }
    }
    // Bend the whole shoot gently from its attachment so the petioles and
    // laminae stay connected. The displacement is monotonic along the card.
    let lean = spray.rng.range_f32(-4.8, 4.8);
    for (y, row) in spray.rgba.chunks_exact_mut(SIDE * 4).enumerate() {
        let t = (SIDE - 1 - y) as f32 / (SIDE - 1) as f32;
        let shift = (lean * t * t).round() as isize;
        if shift > 0 {
            row.rotate_right(4 * shift as usize);
            row[..4 * shift as usize].fill(0);
        } else if shift < 0 {
            let count = 4 * shift.unsigned_abs();
            row.rotate_left(count);
            row[4 * SIDE - count..].fill(0);
        }
    }
    bleed_transparent_rgb(&mut spray.rgba, SIDE as u32, SIDE as u32, tint, 8);
    TextureImage {
        name,
        width: SIDE as u32,
        height: SIDE as u32,
        rgba: spray.rgba,
    }
}

#[cfg(test)]
mod tests {
    use crate::{growth::grow_tree, Season, SpeciesPreset};
    use std::collections::HashSet;

    #[test]
    fn foliage_families_have_distinct_masks_and_keep_the_card_budget() {
        let mut masks = HashSet::new();
        for name in [
            "eastern_white_pine",
            "fraser_fir",
            "hinoki_cypress",
            "sugar_maple",
            "white_oak",
            "american_beech",
            "horse_chestnut",
            "jacaranda",
            "black_walnut",
        ] {
            let species = SpeciesPreset::parse(name).expect(name);
            let (tree, _) = grow_tree(species, 42, 6, true, false, Season::Summer).unwrap();
            let shoots = tree
                .skeleton
                .segments
                .iter()
                .filter(|s| s.foliage_mass_kg > 0.)
                .count();
            assert!(shoots > 0, "{name}");
            assert_eq!(
                tree.mesh.primitives[1].indices.len(),
                shoots * 12 * 3,
                "{name}"
            );
            assert_eq!(tree.floating_leaves.floating_vertices, 0, "{name}");
            let image = &tree.mesh.textures[0];
            let mask: Vec<bool> = image
                .rgba
                .chunks_exact(4)
                .map(|pixel| pixel[3] >= 107)
                .collect();
            assert!(mask.contains(&true) && mask.contains(&false), "{name}");
            assert!(
                masks.insert(mask),
                "{name} repeated a different family's mask"
            );
        }
    }
}
