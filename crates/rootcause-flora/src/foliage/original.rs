//! Original species' leaf and shoot silhouettes. Dimensions are in texture
//! pixels. Positive Y points from the attached end of the card to its tip.
use super::{bleed_transparent_rgb, calibrate_mean_rgb};
use crate::{Season, SpeciesPreset};
use glam::Vec2;
use rootcause_core::{DeterministicRng, TextureImage};
use std::f32::consts::{PI, TAU};

const SIZE: usize = 128;

#[derive(Clone, Copy)]
enum Blade {
    Twig,
    Needle,
    Oval,
    Beech,
    Birch,
    Elm,
    Willow,
    MapleLobe,
}

struct Canvas {
    rgba: Vec<u8>,
    green: [u8; 3],
}

impl Canvas {
    fn new(green: [u8; 3]) -> Self {
        Self {
            rgba: vec![0; SIZE * SIZE * 4],
            green,
        }
    }

    fn paint(&mut self, blade: Blade, base: Vec2, tip: Vec2, half_width: f32, light: f32) {
        let axis = tip - base;
        let length = axis.length();
        let dir = axis / length;
        let lo = (base.min(tip) - half_width - 1.).max(Vec2::ZERO);
        let hi = (base.max(tip) + half_width + 1.).min(Vec2::splat(SIZE as f32 - 1.));
        for y in lo.y as usize..=hi.y as usize {
            for x in lo.x as usize..=hi.x as usize {
                let offset = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - base;
                let along = offset.dot(dir) / length;
                let across = dir.perp_dot(offset);
                // The elm's two basal halves meet the petiole at different levels.
                let t = if matches!(blade, Blade::Elm) && across > 0. {
                    along - 0.12 * (1. - along).max(0.)
                } else {
                    along
                };
                if !(0.0..=1.0).contains(&t) {
                    continue;
                }
                let shape = match blade {
                    Blade::Twig => 1. - 0.42 * t,
                    Blade::Needle => (1. - t).powf(0.50),
                    Blade::Birch => (t / 0.28).min((1. - t) / 0.72).max(0.).powf(0.78),
                    Blade::MapleLobe => (t / 0.31).min((1. - t) / 0.69).max(0.).powf(0.88),
                    Blade::Beech | Blade::Elm | Blade::Willow | Blade::Oval => {
                        (PI * t).sin().max(0.).powf(0.73) * (1.12 - 0.24 * t)
                    }
                };
                let teeth = match blade {
                    Blade::Elm | Blade::Birch => {
                        1. - 0.13 * (t * 11.).fract() - 0.05 * (t * 22.).fract()
                    }
                    Blade::MapleLobe | Blade::Willow => 1. - 0.06 * (t * 12.).fract(),
                    Blade::Beech => 1. + 0.025 * (t * 7. * TAU).sin(),
                    _ => 1.,
                };
                let radius = half_width * shape * teeth;
                let coverage = (radius - across.abs() + 0.5).clamp(0., 1.);
                if coverage <= 0. {
                    continue;
                }
                let is_blade = !matches!(blade, Blade::Needle | Blade::Twig);
                let mut value = light * (0.94 + 0.1 * t);
                if is_blade {
                    let midrib = (1. - across.abs() / 1.1).max(0.);
                    let veins = (t * 7. - across.abs() * 0.12).fract();
                    let ridge = (1. - (veins - 0.5).abs() * 8.).max(0.);
                    value += 0.15 * midrib + 0.08 * ridge + 0.04 * across.signum();
                }
                let src = if matches!(blade, Blade::Twig) {
                    [88, 81, 57]
                } else {
                    self.green
                };
                let k = ((SIZE - 1 - y) * SIZE + x) * 4;
                let prev = self.rgba[k + 3] as f32 / 255.;
                let alpha = coverage + prev * (1. - coverage);
                for (c, channel) in src.iter().enumerate() {
                    let old = self.rgba[k + c] as f32;
                    self.rgba[k + c] = ((value * *channel as f32 * coverage
                        + old * prev * (1. - coverage))
                        / alpha)
                        .round() as u8;
                }
                self.rgba[k + 3] = (255. * alpha).round() as u8;
            }
        }
    }

    fn twig(&mut self, base: Vec2, tip: Vec2, radius: f32) {
        self.paint(Blade::Twig, base, tip, radius, 1.);
    }

    fn finish(mut self, name: String) -> TextureImage {
        calibrate_mean_rgb(&mut self.rgba, self.green);
        bleed_transparent_rgb(&mut self.rgba, SIZE as u32, SIZE as u32, self.green, 8);
        TextureImage {
            name,
            width: SIZE as u32,
            height: SIZE as u32,
            rgba: self.rgba,
        }
    }
}

fn leafy_spray(canvas: &mut Canvas, species: SpeciesPreset, rng: &mut DeterministicRng) {
    use SpeciesPreset::*;
    let (blade, pairs, length, width) = match species {
        EuropeanBeech => (Blade::Beech, 3, 43., 12.),
        AmericanElm => (Blade::Elm, 3, 46., 14.),
        SilverBirch => (Blade::Birch, 4, 38., 13.),
        WeepingWillow => (Blade::Willow, 5, 48., 5.),
        LiveOak => (Blade::Oval, 4, 37., 10.),
        _ => unreachable!("unsupported broadleaf spray"),
    };
    let base = Vec2::new(63., 0.);
    let bend = rng.range_f32(-8., 8.);
    let elbow = Vec2::new(63. + bend, 51.);
    let tip = Vec2::new(65. - 0.4 * bend, 111.);
    let axis = |t: f32| {
        if t < 0.5 {
            base.lerp(elbow, 2. * t)
        } else {
            elbow.lerp(tip, 2. * t - 1.)
        }
    };
    canvas.twig(base, elbow, 1.55);
    canvas.twig(elbow, tip, 1.05);
    for i in 0..pairs * 2 {
        let t = (i as f32 + 1.) / (pairs * 2 + 2) as f32;
        let side = if i % 2 == 0 { -1. } else { 1. };
        let node = axis(t);
        let dir = Vec2::new(
            side * rng.range_f32(0.65, 0.9),
            rng.range_f32(0.10, 0.55) + 0.43 * t,
        )
        .normalize();
        let start = node + dir * if species == SilverBirch { 5. } else { 2. };
        canvas.twig(node, start, 0.9);
        canvas.paint(
            blade,
            start,
            start + dir * length * (1.17 - 0.28 * t) * rng.range_f32(0.93, 1.06),
            width * (1.08 - 0.18 * t),
            rng.range_f32(0.86, 1.06),
        );
    }
    canvas.paint(blade, axis(0.81), Vec2::new(70., 126.), width * 0.8, 1.07);
}

/// Creosote bush (Larrea tridentata): many small resinous olive-green
/// leaflets in opposite pairs along a twig. The shrub previously reused the
/// alpine-shrub needle pad (21% alpha coverage), so bushes read as sparse
/// dark spikes; this spray covers ~40% of the card and reads as leafy scrub.
fn creosote_spray(canvas: &mut Canvas, rng: &mut DeterministicRng) {
    // Creosote scrub: many small, narrow, grey-green leaflets along wiry twigs
    // (broad 22 px leaves read as a lush tropical shrub in arid scenes).
    let base = Vec2::new(63., 0.);
    let tip = Vec2::new(64., 122.);
    canvas.twig(base, tip, 1.3);
    for i in 0..16 {
        let t = (i as f32 + 0.5) / 17.0;
        let node = base.lerp(tip, t);
        for side in [-1., 1.] {
            let dir = Vec2::new(side * rng.range_f32(0.55, 0.95), rng.range_f32(0.35, 0.75)).normalize();
            let start = node + dir * 2.;
            canvas.twig(node, start, 0.7);
            let len = 15.0 * (1.08 - 0.25 * t) * rng.range_f32(0.92, 1.08);
            canvas.paint(Blade::Oval, start, start + dir * len, 4.2, rng.range_f32(0.86, 1.06));
            let mid = start + dir * (len * 0.50);
            let dir2 = Vec2::new(side * rng.range_f32(0.10, 0.50), rng.range_f32(0.60, 0.95)).normalize();
            canvas.paint(Blade::Oval, mid, mid + dir2 * len * 0.65, 3.4, rng.range_f32(0.82, 1.02));
            let outer = start + dir * (len * 0.95);
            let dir3 = Vec2::new(side * rng.range_f32(0.15, 0.60), rng.range_f32(0.55, 0.95)).normalize();
            canvas.paint(Blade::Oval, outer, outer + dir3 * len * 0.50, 3.0, rng.range_f32(0.80, 1.0));
        }
    }
    canvas.paint(Blade::Oval, tip - Vec2::new(0., 4.), tip + Vec2::new(0., 4.), 3.0, 1.05);
}

fn maple(canvas: &mut Canvas, rng: &mut DeterministicRng) {
    let base = Vec2::new(63., 0.);
    let fork = Vec2::new(63., 32.);
    let tip = Vec2::new(64., 88.);
    canvas.twig(base, fork, 1.45);
    canvas.twig(fork, tip, 1.1);
    // Three pairs of opposite palmate leaves along the shoot (fork, mid and
    // upper) — one pair left the spray 83% see-through alpha, so canopies
    // read as pale grey sky showing through the cards.
    for (anchor, scale) in [(fork, 1.0f32), (fork.lerp(tip, 0.30), 0.92), (fork.lerp(tip, 0.60), 0.82), (fork.lerp(tip, 0.86), 0.70)] {
        for side in [-1., 1.] {
            let direction = Vec2::new(side * 0.72, 0.70);
            let palm = anchor + direction * 20. * scale;
            canvas.twig(anchor, palm, 1.);
            canvas.paint(
                Blade::Oval,
                palm - direction * 4. * scale,
                palm + direction * 20. * scale,
                9. * scale,
                1.,
            );
            for lobe in -3i32..=3 {
                let a = lobe as f32 * 0.39;
                let dir = Vec2::from_angle(a).rotate(direction);
                let len = (46. - 4.4 * lobe.abs() as f32) * scale * rng.range_f32(0.95, 1.04);
                canvas.paint(
                    Blade::MapleLobe,
                    palm,
                    palm + dir * len,
                    len * 0.24,
                    0.94 + 0.025 * lobe as f32,
                );
            }
        }
    }
}

fn needle_shoot(canvas: &mut Canvas, species: SpeciesPreset, rng: &mut DeterministicRng) {
    use SpeciesPreset::*;
    let base = Vec2::new(60., 0.);
    let tip = Vec2::new(67., 105.);
    canvas.twig(base, tip, 1.8);
    if species == EuropeanLarch {
        // Larch spur shoots: denser needle rosettes (coverage 25% -> ~50%) so
        // autumn larches read as foliage, not bare poles with detached cards.
        for i in 0..12 {
            let t = (i as f32 + 0.7) / 13.;
            let spur = base.lerp(tip, t) + Vec2::new(if i % 2 == 0 { -5. } else { 5. }, 2.);
            canvas.twig(base.lerp(tip, t), spur, 1.);
            for k in 0..60 {
                let a = k as f32 * TAU / 60. + rng.range_f32(-0.10, 0.10);
                let reach = rng.range_f32(24., 38.) * (0.65 + 0.35 * (PI * t).sin());
                let direction = Vec2::from_angle(a) * Vec2::new(1., 0.65) + Vec2::Y * 0.48;
                canvas.paint(
                    Blade::Needle,
                    spur,
                    spur + direction * reach,
                    2.3,
                    rng.range_f32(0.8, 1.15),
                );
            }
        }
        return;
    }
    if species == CoastalRedwood {
        // The shaded short shoots in the reference form flattened lateral sprays.
        for (node, side) in [(base.lerp(tip, 0.29), -1.), (base.lerp(tip, 0.43), 1.)] {
            let end = node + Vec2::new(43. * side, 40.);
            canvas.twig(node, end, 1.);
            let dir = (end - node).normalize();
            for i in 0..26 {
                let t = (i as f32 + 0.5) / 27.;
                let origin = node.lerp(end, t);
                let flank = if i % 2 == 0 { 1. } else { -1. };
                let reach = 15. * (0.60 + 0.4 * (PI * t).sin());
                canvas.paint(
                    Blade::Needle,
                    origin,
                    origin + (dir.perp() * flank + 0.58 * dir) * reach,
                    1.35,
                    rng.range_f32(0.86, 1.04),
                );
            }
        }
    }
    let fascicle = matches!(species, ScotsPine | AlpineShrub);
    let count = if fascicle { 170 } else if species == NorwaySpruce { 780 } else { 108 };
    for i in 0..count {
        let t = (i as f32 + 0.5) / count as f32;
        let node = base.lerp(tip, t);
        let side = if i % 2 == 0 { -1. } else { 1. };
        let length = match species {
            CoastalRedwood => 34. * (0.48 + 0.52 * (PI * t).sin()),
            NorwaySpruce => rng.range_f32(30., 58.),
            AlpineShrub => rng.range_f32(22., 36.),
            _ => rng.range_f32(32., 52.),
        };
        let elevation = match species {
            CoastalRedwood => 0.15 + 0.5 * t,
            NorwaySpruce => rng.range_f32(-0.45, 1.2),
            _ => rng.range_f32(0.25, 1.3),
        };
        for k in 0..if fascicle { 4 } else { 1 } {
            let dir = Vec2::new(side, elevation + k as f32 * 0.18).normalize();
            let projection = if species == NorwaySpruce {
                // Needles encircle spruce shoots. Foreshorten the ones facing the viewer
                // (kept mild: strong foreshortening left the shoot see-through).
                Vec2::new(0.78 + 0.22 * (i as f32 * 2.40).cos().abs(), 1.)
            } else {
                Vec2::ONE
            };
            let end = node + dir * projection * length * (1. - 0.40 * t.powi(3));
            canvas.paint(
                Blade::Needle,
                node,
                end,
                if species == CoastalRedwood {
                    1.9
                } else if species == NorwaySpruce {
                    4.2
                } else if fascicle {
                    2.6
                } else {
                    1.4
                },
                rng.range_f32(0.80, 1.16),
            );
        }
    }
}

pub(crate) fn shoot_texture(
    species: SpeciesPreset,
    season: Season,
    green: [u8; 3],
    seed: u64,
) -> TextureImage {
    let mut image = Canvas::new(green);
    let mut rng = DeterministicRng::new(seed ^ 0xE1AF_D4A7);
    match species {
        SpeciesPreset::JapaneseMaple => maple(&mut image, &mut rng),
        SpeciesPreset::ScotsPine
        | SpeciesPreset::CoastalRedwood
        | SpeciesPreset::AlpineShrub
        | SpeciesPreset::NorwaySpruce
        | SpeciesPreset::EuropeanLarch => needle_shoot(&mut image, species, &mut rng),
        SpeciesPreset::SouthernMagnolia => {
            let start = Vec2::new(63., 7.);
            image.twig(Vec2::new(64., 0.), start, 2.);
            image.paint(Blade::Oval, start, Vec2::new(65., 126.), 51., 1.);
        }
        SpeciesPreset::CreosoteShrub => creosote_spray(&mut image, &mut rng),
        _ => leafy_spray(&mut image, species, &mut rng),
    }
    let name = if species == SpeciesPreset::EuropeanBeech {
        format!("beech_spray_{season:?}").to_lowercase()
    } else if species == SpeciesPreset::ScotsPine {
        String::from("scots_pine_needles")
    } else {
        format!("{}_{season:?}_foliage", species.slug()).to_lowercase()
    };
    image.finish(name)
}

/// Translucent gaps between pinnae are cut into the original arched frond
/// surface; existing vertices supply the frond's summer-to-tip gradient.
pub(crate) fn fern_frond() -> TextureImage {
    let mut canvas = Canvas::new([224, 231, 215]);
    let base = Vec2::new(64., 0.);
    let tip = Vec2::new(64., 127.);
    canvas.paint(Blade::Needle, base, tip, 1.8, 1.05);
    for i in 0..14 {
        let t = (i as f32 + 0.5) / 14.;
        let reach = 58. * (0.83 + 0.17 * (PI * t).sin());
        for side in [-1., 1.] {
            let pinna = base.lerp(tip, t) + Vec2::Y * side * 0.8;
            let end = pinna + Vec2::new(side * reach, 7.5);
            canvas.paint(Blade::Needle, pinna, end, 1.1, 0.93);
            for k in 0..11 {
                let q = (k as f32 + 0.55) / 11.;
                let origin = pinna.lerp(end, q);
                let length = 5.8 * (1. - 0.55 * q);
                for face in [-1., 1.] {
                    canvas.paint(
                        Blade::Oval,
                        origin,
                        origin + Vec2::new(side * 3.3, face * length),
                        2.35,
                        0.90 + q * 0.1,
                    );
                }
            }
        }
    }
    canvas.finish("fern_pinnules".into())
}

/// Neutrally tinted detail for the two meshes whose blade shape, veins' UV
/// axes and seasonal coloration are already supplied by the geometry.
pub(crate) fn blade_surface(species: SpeciesPreset) -> TextureImage {
    let mut rgba = Vec::with_capacity(SIZE * SIZE * 4);
    for y in 0..SIZE {
        let v = (y as f32 + 0.5) / SIZE as f32;
        for x in 0..SIZE {
            let u = (x as f32 + 0.5) / SIZE as f32;
            let light = if species == SpeciesPreset::Banana {
                // Each side of the banana blade has u=0 at the common midrib.
                let ribs = (TAU * (v * 39. - u * 1.6)).cos().max(0.).powi(4);
                0.86 + 0.09 * ribs + 0.05 * (-u * 26.).exp()
            } else {
                let ribs = (TAU * u * 6.).cos().max(0.).powi(3);
                0.86 + 0.11 * ribs + 0.03 * v
            };
            let shade = (255. * light).round() as u8;
            rgba.extend_from_slice(&[shade, shade, shade, 255]);
        }
    }
    TextureImage {
        name: format!("{}_blade_ribs", species.slug()),
        width: SIZE as u32,
        height: SIZE as u32,
        rgba,
    }
}
