//! Foliage-only reconstruction of leafy spray systems on fine beech axes.
//! See docs/original-foliage-references.md for the evidence and scale assumptions.
use glam::Vec3;
use rootcause_core::DeterministicRng;
use serde::Serialize;
use std::f32::consts::TAU;

pub(super) const MAX_REACH_M: f32 = 1.45;

#[derive(Clone, Copy, Serialize)]
pub(super) struct SprayFan {
    pub(super) phase: f32,
    pub(super) reach: f32,
    pub(super) lift: f32,
    pub(super) count: u8,
}

impl SprayFan {
    pub(super) fn new(id: usize, seed: u64, start: Vec3, end: Vec3, height: f32) -> Self {
        let mut rng = DeterministicRng::new(seed ^ (id as u64).wrapping_mul(0x9e3779b97f4a7c15));
        let axis = end - start;
        let exposure = ((end.z + 0.55 * end.truncate().length()) / height.max(0.1)).clamp(0., 1.);
        let juvenile = (height / 3.).clamp(0.32, 1.);
        Self {
            phase: axis.y.atan2(axis.x) + rng.range_f32(0., TAU),
            reach: juvenile * rng.range_f32(0.55, MAX_REACH_M),
            lift: rng.range_f32(-0.28, 0.05) + 0.85 * exposure * exposure,
            count: 1 + (axis.length() / 0.09).ceil().clamp(1., 4.) as u8,
        }
    }

    pub(super) fn sprays(self) -> impl Iterator<Item = (f32, Vec3, f32)> {
        (0..self.count).map(move |i| {
            let t = (f32::from(i) + 0.5) / f32::from(self.count);
            let angle = self.phase + f32::from(i) * 2.3999631;
            let (sin, cos) = angle.sin_cos();
            let lift = self.lift + 0.48 * (angle + self.phase).sin();
            let direction = Vec3::new(cos, sin, lift).normalize();
            (t, direction, self.reach * (0.91 + 0.09 * cos))
        })
    }
}

pub(super) fn texture_stem_bend(seed: u64) -> f32 {
    DeterministicRng::new(seed ^ 0xabe5_b512).range_f32(-0.08, 0.08)
}

/// Assemble small leafy shoots along a branchlet. Increasing the spread of a
/// spray thus adds individual leaves at their original scale on mature trees.
pub(super) fn branchlet_texture(
    source: rootcause_core::TextureImage,
    seed: u64,
) -> rootcause_core::TextureImage {
    use glam::Vec2;
    use rootcause_core::TextureImage;
    const N: usize = 512;
    let mut rgba = vec![0; N * N * 4];
    let mut rng = DeterministicRng::new(seed ^ 0xabe5_b512);
    let bend = rng.range_f32(-0.08, 0.08);
    let stem = |t: f32| Vec2::new(0.5 + bend * (t * std::f32::consts::PI).sin(), 1. - t);
    for row in 0..N {
        let t = 1. - (row as f32 + 0.5) / N as f32;
        if t > 0.84 {
            continue;
        }
        let x = (stem(t).x * N as f32) as usize;
        let half = if t < 0.5 { 1 } else { 0 };
        for col in x - half..=x + half {
            let i = (row * N + col) * 4;
            rgba[i..i + 4].copy_from_slice(&[90, 83, 61, 255]);
        }
    }

    for j in 0..18 {
        let t = 0.03 + 0.81 * (j as f32 + rng.range_f32(0.0, 0.55)) / 17.55;
        let origin = stem(t);
        let side = if j % 2 == 0 { -1. } else { 1. };
        let heading =
            Vec2::new(side * rng.range_f32(0.58, 1.), -rng.range_f32(0.45, 1.)).normalize();
        let across = Vec2::new(-heading.y, heading.x);
        let envelope = (std::f32::consts::PI * t).sin().max(0.).sqrt();
        let available = (0.98 - t) / (-heading.y + 0.36 * across.y.abs());
        let length = ((0.16 + 0.23 * envelope) * rng.range_f32(0.83, 1.05)).min(available);
        let width = length * 0.72;
        let tip = origin + heading * length;
        let lo = ((origin.min(tip) - across.abs() * width * 0.5) * N as f32)
            .floor()
            .max(Vec2::ZERO);
        let hi = ((origin.max(tip) + across.abs() * width * 0.5) * N as f32)
            .ceil()
            .min(Vec2::splat(N as f32));
        for y in lo.y as usize..hi.y as usize {
            for x in lo.x as usize..hi.x as usize {
                let delta = (Vec2::new(x as f32, y as f32) + Vec2::splat(0.5)) / N as f32 - origin;
                let u = 0.5 + delta.dot(across) / width;
                let v = 1. - delta.dot(heading) / length;
                if !(0.0..=1.).contains(&u) || !(0.0..=1.).contains(&v) {
                    continue;
                }
                let sample = source.sample_rgba(u, v);
                if sample[3] <= 0. {
                    continue;
                }
                let i = (y * N + x) * 4;
                let old_alpha = rgba[i + 3] as f32 / 255.;
                let remain = old_alpha * (1. - sample[3]);
                let alpha = sample[3] + remain;
                for c in 0..3 {
                    rgba[i + c] = ((255. * sample[c] * sample[3] + rgba[i + c] as f32 * remain)
                        / alpha)
                        .round() as u8;
                }
                rgba[i + 3] = (255. * alpha).round() as u8;
            }
        }
    }
    // Hold the leaf colour through transparent pixels for filtered/mipmapped exports.
    let mean = crate::foliage::measure_opaque_mean_rgb(&source.rgba);
    for px in rgba.chunks_exact_mut(4).filter(|p| p[3] == 0) {
        px[..3].copy_from_slice(&mean.map(|v| v.round() as u8));
    }
    TextureImage {
        name: format!("{}_branchlet", source.name),
        width: N as u32,
        height: N as u32,
        rgba,
    }
}
