//! Energy-conserving multi-scale HDR bloom and subtle photographic film grain.
//!
//! Uses a Jimenez (2014) 13-tap downsample / 9-tap tent-filter upsample pyramid over linear
//! radiance, mixed via `lerp(scene, bloom, strength)` so uniform radiance fields conserve energy
//! exactly while bright solar disks, water glitter, and backlit cloud rims gain a wide, soft halo.

use glam::Vec3;

/// Configuration for the multi-scale energy-conserving HDR bloom pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BloomParams {
    /// Fraction of incident linear light scattered into the bloom veil (`0.0` disables bloom).
    pub strength: f32,
    /// Per-level upsample blend (`0..1`); higher values shift more energy into the widest mip levels.
    pub spread: f32,
    /// Linear luminance up to which bloom input is strictly 1:1 linear (exact energy conservation).
    pub knee: f32,
    /// Asymptotic luminance ceiling for the C¹ firefly/solar-disk shoulder entering the bloom pyramid.
    pub max_luma: f32,
    /// Maximum number of half-resolution pyramid levels (default `6`, reaching ~64 px radius).
    pub levels: usize,
}

impl Default for BloomParams {
    fn default() -> Self {
        Self {
            strength: 0.03,
            spread: 0.68,
            knee: 8.0,
            max_luma: 64.0,
            levels: 6,
        }
    }
}

/// Default subtle monochrome film grain amplitude in display sRGB units (`~1.5 / 255`).
pub const DEFAULT_FILM_GRAIN: f32 = 0.006;

#[inline]
fn luma(c: Vec3) -> f32 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

/// Hue-preserving C¹ shoulder: identity for `luma <= knee`, smoothly approaching `max_luma`
/// above it so extreme solar-disk spikes (`~10^4`) bloom cleanly without blowing out the frame.
#[inline]
fn soft_shoulder(c: Vec3, knee: f32, max_luma: f32) -> Vec3 {
    let c = c.max(Vec3::ZERO);
    let y = luma(c);
    if !y.is_finite() {
        return Vec3::ZERO;
    }
    if y <= knee || max_luma <= knee {
        return c;
    }
    let span = max_luma - knee;
    let excess = y - knee;
    let y_out = knee + span * (excess / (excess + span));
    c * (y_out / y)
}

#[inline]
fn sample_bilinear_clamped(src: &[Vec3], w: usize, h: usize, u: f32, v: f32) -> Vec3 {
    let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = (fx.floor() as usize).min(w - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y0 = (fy.floor() as usize).min(h - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let a = src[y0 * w + x0].lerp(src[y0 * w + x1], tx);
    let b = src[y1 * w + x0].lerp(src[y1 * w + x1], tx);
    a.lerp(b, ty)
}

/// Jimenez (2014) 13-tap downsample filter: 4 inner diagonal taps (`0.125`), 1 center (`0.125`),
/// 4 cardinal taps (`0.0625`), and 4 outer diagonal taps (`0.03125`), weights summing to `1.0`.
fn downsample_13tap(src: &[Vec3], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<Vec3> {
    let mut dst = vec![Vec3::ZERO; dw * dh];
    let du = 1.0 / sw as f32;
    let dv = 1.0 / sh as f32;
    for y in 0..dh {
        let v = (y as f32 + 0.5) / dh as f32;
        let row = y * dw;
        for x in 0..dw {
            let u = (x as f32 + 0.5) / dw as f32;
            let s = |ox: f32, oy: f32| sample_bilinear_clamped(src, sw, sh, u + ox * du, v + oy * dv);

            let a = s(-2.0, -2.0);
            let b = s(0.0, -2.0);
            let c = s(2.0, -2.0);
            let d = s(-1.0, -1.0);
            let e = s(1.0, -1.0);
            let f = s(-2.0, 0.0);
            let g = s(0.0, 0.0);
            let h = s(2.0, 0.0);
            let i = s(-1.0, 1.0);
            let j = s(1.0, 1.0);
            let k = s(-2.0, 2.0);
            let l = s(0.0, 2.0);
            let m = s(2.0, 2.0);

            dst[row + x] = (d + e + i + j) * 0.125
                + g * 0.125
                + (b + f + h + l) * 0.0625
                + (a + c + k + m) * 0.03125;
        }
    }
    dst
}

/// 9-tap `3×3` tent upsample filter `[1, 2, 1; 2, 4, 2; 1, 2, 1] / 16` at radius `1` source texel.
#[inline]
fn sample_tent_3x3(src: &[Vec3], sw: usize, sh: usize, u: f32, v: f32) -> Vec3 {
    let du = 1.0 / sw as f32;
    let dv = 1.0 / sh as f32;
    let s = |ox: f32, oy: f32| sample_bilinear_clamped(src, sw, sh, u + ox * du, v + oy * dv);
    let corners = s(-1.0, -1.0) + s(1.0, -1.0) + s(-1.0, 1.0) + s(1.0, 1.0);
    let edges = s(0.0, -1.0) + s(-1.0, 0.0) + s(1.0, 0.0) + s(0.0, 1.0);
    let center = s(0.0, 0.0);
    (corners + edges * 2.0 + center * 4.0) * (1.0 / 16.0)
}

/// Apply wide, soft, energy-conserving HDR bloom in-place on a `width × height` linear RGB buffer.
///
/// Direct scene light is left unclamped; only the scattered fraction (`params.strength`) passes
/// through the soft-shouldered multi-scale pyramid, keeping uniform scenes strictly energy-conserving.
pub fn apply_hdr_bloom(buf: &mut [Vec3], width: usize, height: usize, params: BloomParams) {
    let strength = params.strength.clamp(0.0, 1.0);
    if strength <= 0.0 || width < 2 || height < 2 || params.levels == 0 {
        return;
    }
    assert_eq!(
        buf.len(),
        width * height,
        "bloom buffer length {} does not match {width}×{height}",
        buf.len()
    );

    let spread = params.spread.clamp(0.0, 1.0);
    let src: Vec<Vec3> = buf
        .iter()
        .map(|&c| soft_shoulder(c, params.knee, params.max_luma))
        .collect();

    // Downsample chain: mip[0] is W/2 × H/2, mip[k] halves each step.
    let mut mips: Vec<(usize, usize, Vec<Vec3>)> = Vec::with_capacity(params.levels);
    let mut prev_w = width;
    let mut prev_h = height;
    for level in 0..params.levels {
        let nw = (prev_w / 2).max(1);
        let nh = (prev_h / 2).max(1);
        let prev_slice: &[Vec3] = if level == 0 {
            &src
        } else {
            &mips[level - 1].2
        };
        let next = downsample_13tap(prev_slice, prev_w, prev_h, nw, nh);
        mips.push((nw, nh, next));
        prev_w = nw;
        prev_h = nh;
        if nw <= 2 && nh <= 2 {
            break;
        }
    }

    // Progressive tent upsample from coarsest mip back to mip[0].
    for level in (0..mips.len().saturating_sub(1)).rev() {
        let (cw, ch) = (mips[level + 1].0, mips[level + 1].1);
        let (dw, dh) = (mips[level].0, mips[level].1);
        let (left, right) = mips.split_at_mut(level + 1);
        let coarse = &right[0].2;
        let fine = &mut left[level].2;
        for y in 0..dh {
            let v = (y as f32 + 0.5) / dh as f32;
            let row = y * dw;
            for x in 0..dw {
                let u = (x as f32 + 0.5) / dw as f32;
                let up = sample_tent_3x3(coarse, cw, ch, u, v);
                fine[row + x] = fine[row + x].lerp(up, spread);
            }
        }
    }

    // Final tent upsample from mip[0] into the full-resolution HDR buffer.
    let (mw, mh, ref mip0) = mips[0];
    for y in 0..height {
        let v = (y as f32 + 0.5) / height as f32;
        let row = y * width;
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            let bloom = sample_tent_3x3(mip0, mw, mh, u, v);
            let orig = buf[row + x].max(Vec3::ZERO);
            buf[row + x] = orig.lerp(bloom, strength);
        }
    }
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

/// Deterministic, zero-mean triangular-PDF film grain offset in display sRGB units.
///
/// Attenuates softly toward clipped highlights while breaking up 8-bit quantization bands in
/// smooth sky and twilight gradients.
#[inline]
#[must_use]
pub fn film_grain_delta(px: usize, py: usize, display_luma: f32, amount: f32) -> f32 {
    if amount <= 0.0 {
        return 0.0;
    }
    let key = (px as u32).wrapping_mul(0x9E37_79B9) ^ (py as u32).wrapping_mul(0x85EB_CA6B);
    let r1 = (hash_u32(key ^ 0xA3C5_9AC3) >> 8) as f32 * (1.0 / 16_777_216.0);
    let r2 = (hash_u32(key ^ 0x517C_C1B7) >> 8) as f32 * (1.0 / 16_777_216.0);
    // Triangular PDF in [-1, 1], zero mean, smoother than uniform noise.
    let tpdf = r1 + r2 - 1.0;
    let tone_weight = 1.0 - 0.65 * display_luma.clamp(0.0, 1.0);
    tpdf * amount * tone_weight
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloom_conserves_energy_on_uniform_field() {
        let (w, h) = (64, 48);
        let fill = Vec3::new(0.45, 0.72, 1.15);
        let mut buf = vec![fill; w * h];
        apply_hdr_bloom(&mut buf, w, h, BloomParams::default());
        for (i, c) in buf.iter().enumerate() {
            assert!(
                (*c - fill).abs().max_element() < 1e-4,
                "pixel {i} drifted on uniform field: got {c:?}, expected {fill:?}"
            );
        }
    }

    #[test]
    fn bloom_spreads_bright_impulse_and_conserves_total_energy() {
        let (w, h) = (96, 96);
        let mut buf = vec![Vec3::ZERO; w * h];
        let cx = w / 2;
        let cy = h / 2;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let idx = (cy as isize + dy) as usize * w + (cx as isize + dx) as usize;
                buf[idx] = Vec3::new(3.0, 2.4, 1.8);
            }
        }
        let before: Vec3 = buf.iter().copied().sum();
        apply_hdr_bloom(&mut buf, w, h, BloomParams { strength: 0.12, ..BloomParams::default() });
        let after: Vec3 = buf.iter().copied().sum();
        for c in 0..3 {
            let rel = (after[c] - before[c]).abs() / before[c];
            assert!(rel < 0.02, "channel {c} energy not conserved: before={}, after={}", before[c], after[c]);
        }
        let halo_near = buf[cy * w + (cx + 4)].x;
        let halo_far = buf[cy * w + (cx + 16)].x;
        assert!(halo_near > halo_far && halo_far > 1e-5, "bloom should decay smoothly: near={halo_near}, far={halo_far}");
    }

    #[test]
    fn bloom_softly_caps_extreme_solar_disk_without_blowing_out_frame() {
        let (w, h) = (128, 96);
        let bg = Vec3::new(0.15, 0.30, 0.65);
        let mut buf = vec![bg; w * h];
        // Simulate a 40,000-radiance solar disk patch in the center.
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                let y = ((h / 2) as isize + dy) as usize;
                let x = ((w / 2) as isize + dx) as usize;
                buf[y * w + x] = Vec3::new(40_000.0, 36_000.0, 28_000.0);
            }
        }
        apply_hdr_bloom(&mut buf, w, h, BloomParams::default());
        let near = buf[(h / 2) * w + (w / 2 + 4)];
        let corner = buf[0];
        assert!(near.x > bg.x + 0.05, "sun disk should produce visible nearby glow: {near:?}");
        assert!(near.x < 4.0, "sun disk glow should not blow out violently: {near:?}");
        assert!((corner - bg).abs().max_element() < 0.05, "distant sky should stay intact: {corner:?}");
    }

    #[test]
    fn bloom_strength_zero_is_noop() {
        let mut buf = vec![Vec3::new(0.2, 1.5, 10.0); 16];
        let orig = buf.clone();
        apply_hdr_bloom(&mut buf, 4, 4, BloomParams { strength: 0.0, ..BloomParams::default() });
        assert_eq!(buf, orig);
    }

    #[test]
    fn film_grain_is_deterministic_zero_mean_and_bounded() {
        let amount = 0.008;
        let mut sum = 0.0f32;
        let mut n = 0usize;
        for py in 0..64 {
            for px in 0..64 {
                let d1 = film_grain_delta(px, py, 0.3, amount);
                let d2 = film_grain_delta(px, py, 0.3, amount);
                assert_eq!(d1, d2);
                assert!(d1.abs() <= amount);
                sum += d1;
                n += 1;
            }
        }
        let mean = sum / n as f32;
        assert!(mean.abs() < 5e-4, "grain should be zero-mean, got {mean}");
    }
}
