//! Physically based textured PBR material library (`albedo`, tangent-space `normal`, `roughness`,
//! `ao`, and `height` maps) with full mipmap pyramids, Deliot–Heitz (2019) stochastic hex-tiling,
//! Whiteout triplanar projection for steep cliffs, and height-lerp multi-layer blending.
//!
//! On native targets, [`PbrMaterialLibrary::load_default`] automatically loads real scanned /
//! photogrammetry CC0 PBR texture packs from `ROOTCAUSE_PBR_DIR` or `assets/pbr/<slot>/` (standard
//! Poly Haven / AmbientCG / glTF PNG naming) using our zero-dependency [`crate::decode_png`].
//! Missing slots and `wasm32` targets fall back cleanly to deterministic `256²` multi-scale PBR
//! maps so binaries stay compact and bit-deterministic everywhere.

#[cfg(not(target_arch = "wasm32"))]
use crate::decode_png;
use glam::{Vec2, Vec3};
use rootcause_core::TextureImage;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Mutex;
use std::sync::{Arc, OnceLock};

/// Canonical natural surface slots used across Rootcause's 15 biomes and terrain PBR bakers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PbrMaterialSlot {
    CoastalDryGrass,
    BasaltCliff,
    MeadowGrass,
    ForestFloor,
    AlpineGranite,
    DesertSand,
    SnowPack,
    AsphaltRoad,
}

impl PbrMaterialSlot {
    pub const ALL: [Self; 8] = [
        Self::CoastalDryGrass,
        Self::BasaltCliff,
        Self::MeadowGrass,
        Self::ForestFloor,
        Self::AlpineGranite,
        Self::DesertSand,
        Self::SnowPack,
        Self::AsphaltRoad,
    ];

    /// Directory name under `assets/pbr/` for this material slot.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::CoastalDryGrass => "coastal_dry_grass",
            Self::BasaltCliff => "basalt_cliff",
            Self::MeadowGrass => "meadow_grass",
            Self::ForestFloor => "forest_floor",
            Self::AlpineGranite => "alpine_granite",
            Self::DesertSand => "desert_sand",
            Self::SnowPack => "snow_pack",
            Self::AsphaltRoad => "asphalt_road",
        }
    }

    /// Real-world physical metre span of one tile for this material.
    #[must_use]
    pub const fn default_tile_size_m(self) -> f32 {
        match self {
            Self::CoastalDryGrass => 2.8,
            Self::BasaltCliff => 4.5,
            Self::MeadowGrass => 2.6,
            Self::ForestFloor => 2.4,
            Self::AlpineGranite => 4.8,
            Self::DesertSand => 2.8,
            Self::SnowPack => 3.8,
            Self::AsphaltRoad => 3.2,
        }
    }

    /// Tangent-space normal perturbation strength for this material.
    #[must_use]
    pub const fn default_normal_strength(self) -> f32 {
        match self {
            Self::CoastalDryGrass => 1.15,
            Self::BasaltCliff => 1.55,
            Self::MeadowGrass => 1.00,
            Self::ForestFloor => 1.15,
            Self::AlpineGranite => 1.45,
            Self::DesertSand => 0.42,
            Self::SnowPack => 0.65,
            Self::AsphaltRoad => 0.70,
        }
    }

    /// Whether random 90° hex-tile rotations should be avoided because the scanned material has
    /// strong directional anisotropy (wind-aligned sand ripples or horizontal rock strata).
    #[must_use]
    const fn preserve_orientation(self) -> bool {
        matches!(self, Self::DesertSand | Self::AlpineGranite)
    }
}

/// Origin of a loaded [`PbrMaterialSet`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PbrMaterialOrigin {
    ScannedDisk,
    ProceduralFallback,
}

/// Compact diagnostic summary of one loaded PBR material slot (for `inspect`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PbrSlotInfo {
    pub slot: PbrMaterialSlot,
    pub origin: PbrMaterialOrigin,
    pub resolution: [u32; 2],
    pub mip_levels: usize,
    pub tile_size_m: f32,
}

/// Packed 8-byte PBR texel (`sRGB albedo`, `tangent normal XY`, `roughness`, `ao`, `height`).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct PbrTexel {
    r: u8,
    g: u8,
    b: u8,
    nx: u8,
    ny: u8,
    rough: u8,
    ao: u8,
    height: u8,
}

/// Single mip level inside a [`PbrMaterialSet`].
#[derive(Debug, Clone)]
struct PbrMipLevel {
    width: usize,
    height: usize,
    texels: Vec<PbrTexel>,
}

/// Evaluated physically linear PBR material sample at a world surface point.
#[derive(Debug, Clone, Copy)]
pub struct PbrSample {
    /// Linear sRGB diffuse reflectance (`[0, 1]^3`).
    pub albedo_lin: Vec3,
    /// Perturbed world-space unit surface normal.
    pub normal_world: Vec3,
    /// Physically linear roughness (`0.04..=1.0`).
    pub roughness: f32,
    /// Micro-cavity ambient occlusion (`0.0..=1.0`).
    pub ao: f32,
    /// Relative surface height (`0.0..=1.0`) for height-lerp blending.
    pub height: f32,
}

impl PbrSample {
    /// Convert linear reflectance to display-encoded sRGB (`gamma 2.2`, matching `biome_world.rs`).
    #[inline]
    #[must_use]
    pub fn albedo_srgb(self) -> [f32; 3] {
        [
            self.albedo_lin.x.clamp(0.0, 1.0).powf(1.0 / 2.2),
            self.albedo_lin.y.clamp(0.0, 1.0).powf(1.0 / 2.2),
            self.albedo_lin.z.clamp(0.0, 1.0).powf(1.0 / 2.2),
        ]
    }
}

/// Precomputed sRGB `[0..=255]` → linear `f32` LUT (exact IEC 61966-2-1 transfer).
fn srgb_to_lin_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let s = i as f32 / 255.0;
            *slot = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
        }
        t
    })
}

#[inline]
fn lin_to_srgb_u8(c: f32) -> u8 {
    let x = c.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Complete mipmapped tileable PBR texture set ready for fast stochastic hex-tiled & triplanar
/// CPU/WASM rendering and terrain PBR baking.
#[derive(Debug, Clone)]
pub struct PbrMaterialSet {
    pub slot: PbrMaterialSlot,
    pub origin: PbrMaterialOrigin,
    pub tile_size_m: f32,
    pub normal_strength: f32,
    mean_albedo_lin: Vec3,
    mean_rough: f32,
    mean_ao: f32,
    mean_height: f32,
    mips: Vec<PbrMipLevel>,
}

impl PbrMaterialSet {
    /// Construct a mipmapped [`PbrMaterialSet`] from raw aligned RGBA8 maps.
    ///
    /// `normal`, `roughness`, `ao`, and `height` are optional; if omitted, physically reasonable
    /// channels are synthesized from `albedo` (and `arm` if supplied as `[R=AO, G=Roughness, B=Metal]`).
    #[must_use]
    pub fn from_images(
        slot: PbrMaterialSlot,
        origin: PbrMaterialOrigin,
        albedo: &TextureImage,
        normal: Option<&TextureImage>,
        roughness: Option<&TextureImage>,
        ao: Option<&TextureImage>,
        height: Option<&TextureImage>,
        arm: Option<&TextureImage>,
    ) -> Self {
        let w = albedo.width.max(1) as usize;
        let h = albedo.height.max(1) as usize;
        let lut = srgb_to_lin_lut();

        let sample_chan = |img: &TextureImage, x: usize, y: usize, ch: usize| -> u8 {
            let sx = (x * img.width as usize / w).min(img.width as usize - 1);
            let sy = (y * img.height as usize / h).min(img.height as usize - 1);
            img.rgba[(sy * img.width as usize + sx) * 4 + ch]
        };

        // Precompute grayscale height fallback from albedo luminance if no explicit height map
        let mut h_fallback = Vec::new();
        if height.is_none() {
            h_fallback.resize(w * h, 128u8);
            for y in 0..h {
                for x in 0..w {
                    let o = (y * w + x) * 4;
                    let r = lut[albedo.rgba[o] as usize];
                    let g = lut[albedo.rgba[o + 1] as usize];
                    let b = lut[albedo.rgba[o + 2] as usize];
                    let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).powf(0.5);
                    h_fallback[y * w + x] = (luma * 255.0).clamp(0.0, 255.0) as u8;
                }
            }
        }

        let mut base = Vec::with_capacity(w * h);
        let mut sum_alb = Vec3::ZERO;
        let mut sum_rough = 0.0f64;
        let mut sum_ao = 0.0f64;
        let mut sum_h = 0.0f64;

        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 4;
                let r = albedo.rgba[o];
                let g = albedo.rgba[o + 1];
                let b = albedo.rgba[o + 2];

                let (nx, ny) = if let Some(n_img) = normal {
                    (sample_chan(n_img, x, y, 0), sample_chan(n_img, x, y, 1))
                } else {
                    // Derive tangent normal from height gradient if no normal map was provided
                    let h_at = |xx: usize, yy: usize| -> f32 {
                        let xm = xx % w;
                        let ym = yy % h;
                        if let Some(hi) = height {
                            sample_chan(hi, xm, ym, 0) as f32 / 255.0
                        } else {
                            h_fallback[ym * w + xm] as f32 / 255.0
                        }
                    };
                    let dx = (h_at(x + 1, y) - h_at(x + w - 1, y)) * 2.4;
                    let dy = (h_at(x, y + 1) - h_at(x, y + h - 1)) * 2.4;
                    let n = Vec3::new(-dx, -dy, 1.0).normalize();
                    (
                        ((n.x * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                        ((n.y * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                    )
                };

                let rough = if let Some(r_img) = roughness {
                    sample_chan(r_img, x, y, 0)
                } else if let Some(arm_img) = arm {
                    sample_chan(arm_img, x, y, 1)
                } else {
                    216u8 // ~0.85 natural matte default
                };

                let ao_v = if let Some(a_img) = ao {
                    sample_chan(a_img, x, y, 0)
                } else if let Some(arm_img) = arm {
                    sample_chan(arm_img, x, y, 0)
                } else {
                    255u8
                };

                let hv = if let Some(h_img) = height {
                    sample_chan(h_img, x, y, 0)
                } else {
                    h_fallback[y * w + x]
                };

                sum_alb += Vec3::new(lut[r as usize], lut[g as usize], lut[b as usize]);
                sum_rough += rough as f64 / 255.0;
                sum_ao += ao_v as f64 / 255.0;
                sum_h += hv as f64 / 255.0;

                base.push(PbrTexel {
                    r,
                    g,
                    b,
                    nx,
                    ny,
                    rough,
                    ao: ao_v,
                    height: hv,
                });
            }
        }

        let inv_n = 1.0 / (w * h) as f32;
        let mean_albedo_lin = sum_alb * inv_n;
        let mean_rough = (sum_rough * inv_n as f64) as f32;
        let mean_ao = (sum_ao * inv_n as f64) as f32;
        let mean_height = (sum_h * inv_n as f64) as f32;

        // Build full box-filtered mip pyramid with linear-light albedo averaging and Toksvig
        // roughness widening as normal detail filters out.
        let mut mips = vec![PbrMipLevel {
            width: w,
            height: h,
            texels: base,
        }];
        while let Some(prev) = mips.last() {
            if prev.width <= 8 || prev.height <= 8 {
                break;
            }
            let nw = (prev.width / 2).max(1);
            let nh = (prev.height / 2).max(1);
            let mut next = Vec::with_capacity(nw * nh);
            for y in 0..nh {
                for x in 0..nw {
                    let mut alb = Vec3::ZERO;
                    let mut nrm = Vec3::ZERO;
                    let mut r_acc = 0.0f32;
                    let mut ao_acc = 0.0f32;
                    let mut h_acc = 0.0f32;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let sx = (x * 2 + dx).min(prev.width - 1);
                            let sy = (y * 2 + dy).min(prev.height - 1);
                            let t = prev.texels[sy * prev.width + sx];
                            alb += Vec3::new(lut[t.r as usize], lut[t.g as usize], lut[t.b as usize]);
                            let nx = t.nx as f32 / 127.5 - 1.0;
                            let ny = t.ny as f32 / 127.5 - 1.0;
                            let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
                            nrm += Vec3::new(nx, ny, nz);
                            r_acc += t.rough as f32 / 255.0;
                            ao_acc += t.ao as f32 / 255.0;
                            h_acc += t.height as f32 / 255.0;
                        }
                    }
                    alb *= 0.25;
                    let n_mean = nrm * 0.25;
                    let n_len = n_mean.length().clamp(0.05, 1.0);
                    let n_unit = n_mean / n_len;
                    // Toksvig variance-to-roughness widening prevents far-hill specular aliasing
                    let toksvig = ((1.0 - n_len) / n_len.max(0.25)).min(0.35);
                    let rough_w = ((r_acc * 0.25).powi(2) + toksvig * 0.25).sqrt().clamp(0.04, 1.0);

                    next.push(PbrTexel {
                        r: lin_to_srgb_u8(alb.x),
                        g: lin_to_srgb_u8(alb.y),
                        b: lin_to_srgb_u8(alb.z),
                        nx: ((n_unit.x * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                        ny: ((n_unit.y * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                        rough: (rough_w * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                        ao: ((ao_acc * 0.25) * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                        height: ((h_acc * 0.25) * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                    });
                }
            }
            mips.push(PbrMipLevel {
                width: nw,
                height: nh,
                texels: next,
            });
        }

        Self {
            slot,
            origin,
            tile_size_m: slot.default_tile_size_m(),
            normal_strength: slot.default_normal_strength(),
            mean_albedo_lin,
            mean_rough,
            mean_ao,
            mean_height,
            mips,
        }
    }

    /// Resolution `[width, height]` of mip 0.
    #[must_use]
    pub fn resolution(&self) -> [u32; 2] {
        let m = &self.mips[0];
        [m.width as u32, m.height as u32]
    }

    /// Mean linear reflectance across mip 0 (used for contrast-preserving biome color modulation).
    #[inline]
    #[must_use]
    pub fn mean_albedo_lin(&self) -> Vec3 {
        self.mean_albedo_lin
    }

    #[must_use]
    pub fn info(&self) -> PbrSlotInfo {
        PbrSlotInfo {
            slot: self.slot,
            origin: self.origin.clone(),
            resolution: self.resolution(),
            mip_levels: self.mips.len(),
            tile_size_m: self.tile_size_m,
        }
    }

    /// Bilinear sample of one mip level returning `(albedo_lin, tangent_nxy, rough, ao, height)`.
    #[inline]
    fn sample_mip(&self, lvl: usize, u: f32, v: f32) -> (Vec3, Vec2, f32, f32, f32) {
        let m = &self.mips[lvl.min(self.mips.len() - 1)];
        let lut = srgb_to_lin_lut();
        let fx = u.rem_euclid(1.0) * m.width as f32;
        let fy = v.rem_euclid(1.0) * m.height as f32;
        let x0 = (fx.floor() as usize) % m.width;
        let y0 = (fy.floor() as usize) % m.height;
        let x1 = (x0 + 1) % m.width;
        let y1 = (y0 + 1) % m.height;
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();

        let t00 = m.texels[y0 * m.width + x0];
        let t10 = m.texels[y0 * m.width + x1];
        let t01 = m.texels[y1 * m.width + x0];
        let t11 = m.texels[y1 * m.width + x1];

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        let alb = Vec3::new(lut[t00.r as usize], lut[t00.g as usize], lut[t00.b as usize]) * w00
            + Vec3::new(lut[t10.r as usize], lut[t10.g as usize], lut[t10.b as usize]) * w10
            + Vec3::new(lut[t01.r as usize], lut[t01.g as usize], lut[t01.b as usize]) * w01
            + Vec3::new(lut[t11.r as usize], lut[t11.g as usize], lut[t11.b as usize]) * w11;

        let nx = (t00.nx as f32 * w00 + t10.nx as f32 * w10 + t01.nx as f32 * w01 + t11.nx as f32 * w11)
            / 127.5
            - 1.0;
        let ny = (t00.ny as f32 * w00 + t10.ny as f32 * w10 + t01.ny as f32 * w01 + t11.ny as f32 * w11)
            / 127.5
            - 1.0;
        let rough = (t00.rough as f32 * w00
            + t10.rough as f32 * w10
            + t01.rough as f32 * w01
            + t11.rough as f32 * w11)
            / 255.0;
        let ao = (t00.ao as f32 * w00 + t10.ao as f32 * w10 + t01.ao as f32 * w01 + t11.ao as f32 * w11)
            / 255.0;
        let height = (t00.height as f32 * w00
            + t10.height as f32 * w10
            + t01.height as f32 * w01
            + t11.height as f32 * w11)
            / 255.0;

        (alb, Vec2::new(nx, ny), rough, ao, height)
    }

    /// Trilinear distance-filtered sample at UV `(u, v)` with mip `lod`.
    #[inline]
    fn sample_trilinear(&self, u: f32, v: f32, lod: f32) -> (Vec3, Vec2, f32, f32, f32) {
        let max_lvl = (self.mips.len() - 1) as f32;
        let l = lod.clamp(0.0, max_lvl);
        let l0 = l.floor() as usize;
        let l1 = (l0 + 1).min(self.mips.len() - 1);
        let f = l - l0 as f32;
        if l0 == l1 || f < 1e-3 {
            return self.sample_mip(l0, u, v);
        }
        let a = self.sample_mip(l0, u, v);
        let b = self.sample_mip(l1, u, v);
        (
            a.0.lerp(b.0, f),
            a.1.lerp(b.1, f),
            a.2 + (b.2 - a.2) * f,
            a.3 + (b.3 - a.3) * f,
            a.4 + (b.4 - a.4) * f,
        )
    }

    /// Compute trilinear mip LOD from a world-space pixel footprint in metres for a given tile span.
    #[inline]
    fn lod_for_footprint_at_tile(&self, footprint_m: f32, tile_m: f32) -> f32 {
        let base_res = self.mips[0].width as f32;
        // Negative bias (-0.75) preserves crisp photogrammetry micro-detail under 2x SSAA.
        let texels_per_pixel = (footprint_m / tile_m.max(0.1)) * base_res;
        if texels_per_pixel <= 1.0 {
            0.0
        } else {
            (texels_per_pixel.log2() - 0.75).max(0.0)
        }
    }

    /// Deliot & Heitz (2019) stochastic hex-tiled planar sample at an explicit physical tile span
    /// `tile_m` with variance-preserving contrast restoration.
    #[inline]
    fn sample_planar_hex_at_tile(
        &self,
        px: f32,
        py: f32,
        footprint_m: f32,
        tile_m: f32,
        octave_offset: Vec2,
    ) -> (Vec3, Vec2, f32, f32, f32) {
        let lod = self.lod_for_footprint_at_tile(footprint_m, tile_m);
        let inv_tile = 1.0 / tile_m.max(0.1);
        let uv = Vec2::new(px * inv_tile + octave_offset.x, py * inv_tile + octave_offset.y);

        // Skew square UV into equilateral triangle lattice (Deliot & Heitz 2019)
        const SKEW_X: f32 = 1.154_700_5; // 2 / sqrt(3)
        const SKEW_Y: f32 = 0.577_350_26; // 1 / sqrt(3)
        let s = Vec2::new(uv.x * SKEW_X, uv.y + uv.x * SKEW_Y);
        let vx = s.x.floor();
        let vy = s.y.floor();
        let fx = s.x - vx;
        let fy = s.y - vy;
        let fz = 1.0 - fx - fy;

        let (v1, v2, v3, w1, w2, w3) = if fz > 0.0 {
            (
                (vx as i32, vy as i32),
                (vx as i32 + 1, vy as i32),
                (vx as i32, vy as i32 + 1),
                fz,
                fx,
                fy,
            )
        } else {
            (
                (vx as i32 + 1, vy as i32 + 1),
                (vx as i32 + 1, vy as i32),
                (vx as i32, vy as i32 + 1),
                -fz,
                1.0 - fy,
                1.0 - fx,
            )
        };

        let sample_v = |cell: (i32, i32)| -> (Vec3, Vec2, f32, f32, f32) {
            let h = hash_cell_u32(cell.0, cell.1);
            let ox = ((h & 0xFFFF) as f32) / 65535.0;
            let oy = (((h >> 16) & 0xFFFF) as f32) / 65535.0;
            // Random 90° quadrant rotation breaks isotropic tile axes; directional/stratified slots
            // (sand ripples, cliff strata) restrict to 0°/180° to avoid cross-hatched artefacts.
            let rot = if self.slot.preserve_orientation() {
                ((h >> 28) & 1) * 2
            } else {
                (h >> 28) & 3
            };
            let (ru, rv) = match rot {
                1 => (-uv.y, uv.x),
                2 => (-uv.x, -uv.y),
                3 => (uv.y, -uv.x),
                _ => (uv.x, uv.y),
            };
            let (alb, nxy, rough, ao, height) = self.sample_trilinear(ru + ox, rv + oy, lod);
            // Rotate sampled tangent normal back into world planar axes
            let rn = match rot {
                1 => Vec2::new(nxy.y, -nxy.x),
                2 => Vec2::new(-nxy.x, -nxy.y),
                3 => Vec2::new(-nxy.y, nxy.x),
                _ => nxy,
            };
            (alb, rn, rough, ao, height)
        };

        let mut alb_avg = Vec3::ZERO;
        let mut nxy_avg = Vec2::ZERO;
        let mut rough_avg = 0.0f32;
        let mut ao_avg = 0.0f32;
        let mut h_avg = 0.0f32;
        let mut w_sum = 0.0f32;
        let mut w_sq = 0.0f32;

        for (cell, w) in [(v1, w1), (v2, w2), (v3, w3)] {
            if w > 0.015 {
                let sv = sample_v(cell);
                alb_avg += sv.0 * w;
                nxy_avg += sv.1 * w;
                rough_avg += sv.2 * w;
                ao_avg += sv.3 * w;
                h_avg += sv.4 * w;
                w_sum += w;
                w_sq += w * w;
            }
        }
        let inv_w = 1.0 / w_sum.max(1e-5);
        alb_avg *= inv_w;
        nxy_avg *= inv_w;
        rough_avg *= inv_w;
        ao_avg *= inv_w;
        h_avg *= inv_w;

        // Contrast-preserving variance restoration factor `1 / sqrt(sum(w_i^2))`
        let inv_norm = (w_sum / w_sq.sqrt().max(1e-4)).min(1.65);

        let alb = (self.mean_albedo_lin + (alb_avg - self.mean_albedo_lin) * inv_norm)
            .clamp(Vec3::splat(0.005), Vec3::splat(0.98));

        let nxy = nxy_avg * inv_norm;
        let rough = (self.mean_rough + (rough_avg - self.mean_rough) * inv_norm).clamp(0.04, 0.99);
        let ao = (self.mean_ao + (ao_avg - self.mean_ao) * inv_norm).clamp(0.15, 1.0);
        let height = (self.mean_height + (h_avg - self.mean_height) * inv_norm).clamp(0.0, 1.0);

        (alb, nxy, rough, ao, height)
    }

    /// Distance-adaptive multi-octave Deliot–Heitz hex-tiled planar sample.
    ///
    /// Automatically steps across logarithmic `4×` tile octaves (`1×`, `4×`, `16×`) as the camera
    /// footprint grows, keeping crisp photogrammetry texture & normal relief from 1 m close-ups
    /// out to 1 km aerial views without mip-blur mush or tiling grids. Uses a compact crossfade
    /// band (`0.72..1.0`) so >70% of pixels execute a single octave lookup.
    #[inline]
    fn sample_planar_hex(
        &self,
        px: f32,
        py: f32,
        footprint_m: f32,
    ) -> (Vec3, Vec2, f32, f32, f32) {
        let base_tile = self.tile_size_m.max(0.1);
        // Step up one 4x macro octave whenever the near tile's texel footprint exceeds ~3.5% of tile span
        let ratio = (footprint_m / (base_tile * 0.032)).max(1.0);
        let oct_f = (ratio.log2() * 0.5).clamp(0.0, 2.0); // log4(ratio) in [0, 2]
        let oct0 = oct_f.floor() as u32;
        let frac = oct_f - oct0 as f32;

        let tile0 = base_tile * (1u32 << (oct0 * 2)) as f32;
        let off0 = Vec2::new(oct0 as f32 * 0.371, oct0 as f32 * 0.619);

        if oct0 >= 2 || frac < 0.72 {
            return self.sample_planar_hex_at_tile(px, py, footprint_m, tile0, off0);
        }
        let oct1 = oct0 + 1;
        let tile1 = base_tile * (1u32 << (oct1 * 2)) as f32;
        let off1 = Vec2::new(oct1 as f32 * 0.371, oct1 as f32 * 0.619);

        let a = self.sample_planar_hex_at_tile(px, py, footprint_m, tile0, off0);
        let b = self.sample_planar_hex_at_tile(px, py, footprint_m, tile1, off1);
        let t = smoothstep(0.72, 1.0, frac);
        // Slight contrast restoration across the octave crossfade
        let boost = (1.0 / (t * t + (1.0 - t) * (1.0 - t)).sqrt()).min(1.28);
        let alb_mix = a.0.lerp(b.0, t);
        let alb = (self.mean_albedo_lin + (alb_mix - self.mean_albedo_lin) * boost)
            .clamp(Vec3::splat(0.005), Vec3::splat(0.98));
        (
            alb,
            a.1.lerp(b.1, t) * boost,
            (a.2 + (b.2 - a.2) * t).clamp(0.04, 0.99),
            (a.3 + (b.3 - a.3) * t).clamp(0.15, 1.0),
            (a.4 + (b.4 - a.4) * t).clamp(0.0, 1.0),
        )
    }

    /// Fast single-tap planar sample used for minor (`bw < 0.22`) triplanar blend axes.
    #[inline]
    fn sample_planar_minor(
        &self,
        px: f32,
        py: f32,
        footprint_m: f32,
    ) -> (Vec3, Vec2, f32, f32, f32) {
        let base_tile = self.tile_size_m.max(0.1);
        let ratio = (footprint_m / (base_tile * 0.032)).max(1.0);
        let oct = ((ratio.log2() * 0.5).round() as u32).min(2);
        let tile_m = base_tile * (1u32 << (oct * 2)) as f32;
        let lod = self.lod_for_footprint_at_tile(footprint_m, tile_m);
        let inv_tile = 1.0 / tile_m.max(0.1);
        self.sample_trilinear(px * inv_tile, py * inv_tile, lod)
    }

    /// Sample this PBR material at world position `(wx, wy, wz)` with macro surface normal
    /// `world_normal` (Z-up) and pixel footprint `footprint_m`.
    ///
    /// Uses single-plane stochastic hex-tiling on gentle slopes (`|nz| > 0.86`) and full 3-axis
    /// Whiteout triplanar projection on steeper slopes & vertical cliffs to prevent UV stretching.
    #[must_use]
    pub fn sample_triplanar(
        &self,
        wx: f32,
        wy: f32,
        wz: f32,
        world_normal: Vec3,
        footprint_m: f32,
    ) -> PbrSample {
        let n = world_normal.normalize_or(Vec3::Z);
        let ns = self.normal_strength;

        // Gentle slopes (<~30 deg): top-down XY projection dominates (>85% of |n|^4 weight)
        if n.z.abs() > 0.86 {
            let (alb, nxy, rough, ao, height) = self.sample_planar_hex(wx, wy, footprint_m);
            let perturbed = Vec3::new(n.x + nxy.x * ns, n.y + nxy.y * ns, n.z).normalize_or(n);
            return PbrSample {
                albedo_lin: alb,
                normal_world: perturbed,
                roughness: rough,
                ao,
                height,
            };
        }

        // Sharp |n|^4 triplanar blend weights (skip tiny <8% sliver projections and renormalize)
        let mut bw = Vec3::new(n.x.abs().powi(4), n.y.abs().powi(4), n.z.abs().powi(4));
        if bw.x < 0.08 {
            bw.x = 0.0;
        }
        if bw.y < 0.08 {
            bw.y = 0.0;
        }
        if bw.z < 0.08 {
            bw.z = 0.0;
        }
        let sum = (bw.x + bw.y + bw.z).max(1e-6);
        bw /= sum;

        let mut alb = Vec3::ZERO;
        let mut n_acc = Vec3::ZERO;
        let mut rough = 0.0f32;
        let mut ao = 0.0f32;
        let mut height = 0.0f32;

        // Z-projection (top/bottom XY plane)
        if bw.z > 0.0 {
            let (a, nxy, r, o, h) = if bw.z >= 0.22 {
                self.sample_planar_hex(wx, wy, footprint_m)
            } else {
                self.sample_planar_minor(wx, wy, footprint_m)
            };
            let nw = Vec3::new(n.x + nxy.x * ns, n.y + nxy.y * ns, n.z);
            alb += a * bw.z;
            n_acc += nw * bw.z;
            rough += r * bw.z;
            ao += o * bw.z;
            height += h * bw.z;
        }
        // X-projection (east/west YZ cliff wall)
        if bw.x > 0.0 {
            let (a, nxy, r, o, h) = if bw.x >= 0.22 {
                self.sample_planar_hex(wy, wz, footprint_m)
            } else {
                self.sample_planar_minor(wy, wz, footprint_m)
            };
            let nw = Vec3::new(n.x, n.y + nxy.x * ns, n.z + nxy.y * ns);
            alb += a * bw.x;
            n_acc += nw * bw.x;
            rough += r * bw.x;
            ao += o * bw.x;
            height += h * bw.x;
        }
        // Y-projection (north/south XZ cliff wall)
        if bw.y > 0.0 {
            let (a, nxy, r, o, h) = if bw.y >= 0.22 {
                self.sample_planar_hex(wx, wz, footprint_m)
            } else {
                self.sample_planar_minor(wx, wz, footprint_m)
            };
            let nw = Vec3::new(n.x + nxy.x * ns, n.y, n.z + nxy.y * ns);
            alb += a * bw.y;
            n_acc += nw * bw.y;
            rough += r * bw.y;
            ao += o * bw.y;
            height += h * bw.y;
        }

        PbrSample {
            albedo_lin: alb.clamp(Vec3::splat(0.005), Vec3::splat(0.98)),
            normal_world: n_acc.normalize_or(n),
            roughness: rough.clamp(0.04, 0.99),
            ao: ao.clamp(0.15, 1.0),
            height: height.clamp(0.0, 1.0),
        }
    }
}

/// Modulate a scanned PBR linear albedo toward a biome's macro target color while preserving
/// high-frequency photogrammetry contrast, organic micro-colour shifts, and crevices.
#[inline]
#[must_use]
pub fn tint_pbr_albedo(
    sample_lin: Vec3,
    mean_lin: Vec3,
    target_lin: Vec3,
    strength: f32,
) -> Vec3 {
    let s = strength.clamp(0.0, 1.0);
    if s <= 0.001 {
        return sample_lin;
    }
    let ratio = Vec3::new(
        (target_lin.x / mean_lin.x.max(0.03)).clamp(0.35, 2.6),
        (target_lin.y / mean_lin.y.max(0.03)).clamp(0.35, 2.6),
        (target_lin.z / mean_lin.z.max(0.03)).clamp(0.35, 2.6),
    );
    sample_lin
        .lerp(sample_lin * ratio, s)
        .clamp(Vec3::splat(0.005), Vec3::splat(0.98))
}

/// Height-lerp blend between two PBR material samples `base` and `overlay` (`weight` in `0..=1`,
/// `contrast` controls transition sharpness, e.g. `0.18`).
///
/// Material features with higher relative `height` break through cleanly (rock outcrops poking
/// through coastal grass, snow settling in rock crevices) instead of muddy alpha fades.
#[inline]
#[must_use]
pub fn height_lerp_pbr(base: PbrSample, overlay: PbrSample, weight: f32, contrast: f32) -> PbrSample {
    let w = weight.clamp(0.0, 1.0);
    if w <= 0.001 {
        return base;
    }
    if w >= 0.999 {
        return overlay;
    }
    let c = contrast.clamp(0.04, 0.6);
    let h_a = base.height + (1.0 - w);
    let h_b = overlay.height + w;
    let t = smoothstep(-c, c, h_b - h_a);
    PbrSample {
        albedo_lin: base.albedo_lin.lerp(overlay.albedo_lin, t),
        normal_world: base.normal_world.lerp(overlay.normal_world, t).normalize_or(base.normal_world),
        roughness: base.roughness + (overlay.roughness - base.roughness) * t,
        ao: base.ao + (overlay.ao - base.ao) * t,
        height: base.height + (overlay.height - base.height) * t,
    }
}

#[inline]
fn hash_cell_u32(ix: i32, iy: i32) -> u32 {
    let mut h = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as u32).wrapping_mul(668_265_263))
        ^ 0x9E37_79B9;
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^ (h >> 16)
}

/// Complete library of all 8 natural PBR terrain material slots.
#[derive(Debug, Clone)]
pub struct PbrMaterialLibrary {
    slots: BTreeMap<PbrMaterialSlot, PbrMaterialSet>,
    source_dir: Option<String>,
}

impl PbrMaterialLibrary {
    /// Load the cached default PBR material library (auto-discovering scanned CC0 textures from
    /// `ROOTCAUSE_PBR_DIR` or `assets/pbr/`, falling back per-slot to built-in `256²` PBR sets).
    pub fn default_shared() -> Arc<Self> {
        static DEFAULT: OnceLock<Arc<PbrMaterialLibrary>> = OnceLock::new();
        DEFAULT.get_or_init(|| Arc::new(Self::load_default())).clone()
    }

    /// Load a PBR library from an optional custom directory (cached by path on native targets).
    pub fn load_for_dir(custom_dir: Option<&str>) -> Arc<Self> {
        let Some(dir) = custom_dir.filter(|s| !s.trim().is_empty()) else {
            return Self::default_shared();
        };
        #[cfg(target_arch = "wasm32")]
        {
            let _ = dir;
            Self::default_shared()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            static CACHE: OnceLock<Mutex<BTreeMap<String, Arc<PbrMaterialLibrary>>>> =
                OnceLock::new();
            let cache = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
            let mut guard = cache.lock().expect("pbr cache lock poisoned");
            if let Some(existing) = guard.get(dir) {
                return existing.clone();
            }
            let lib = Arc::new(Self::load_from_dir(Path::new(dir)));
            guard.insert(dir.to_string(), lib.clone());
            lib
        }
    }

    /// Load using auto-discovered disk pack (`ROOTCAUSE_PBR_DIR` or `assets/pbr/`) with built-in
    /// fallbacks for any missing slots.
    #[must_use]
    pub fn load_default() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(dir) = discover_pbr_dir() {
                return Self::load_from_dir(&dir);
            }
        }
        Self::builtin_fallback()
    }

    /// Load every available scanned PBR material folder under `dir`, filling missing slots with
    /// high-detail built-in procedural fallback PBR maps.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn load_from_dir(dir: &Path) -> Self {
        let mut slots = BTreeMap::new();
        for slot in PbrMaterialSlot::ALL {
            let slot_dir = dir.join(slot.slug());
            let mat = load_slot_from_disk(slot, &slot_dir)
                .unwrap_or_else(|| synthesize_fallback_pbr(slot, 256));
            slots.insert(slot, mat);
        }
        Self {
            slots,
            source_dir: Some(dir.display().to_string()),
        }
    }

    /// Pure-Rust zero-disk built-in PBR library (`256²` seamless mipmapped PBR sets).
    #[must_use]
    pub fn builtin_fallback() -> Self {
        let mut slots = BTreeMap::new();
        for slot in PbrMaterialSlot::ALL {
            slots.insert(slot, synthesize_fallback_pbr(slot, 256));
        }
        Self {
            slots,
            source_dir: None,
        }
    }

    /// Access one material slot.
    #[inline]
    #[must_use]
    pub fn get(&self, slot: PbrMaterialSlot) -> &PbrMaterialSet {
        self.slots
            .get(&slot)
            .expect("PbrMaterialLibrary always populates all PbrMaterialSlot variants")
    }

    /// Count how many slots came from real scanned/photogrammetry disk textures.
    #[must_use]
    pub fn scanned_slot_count(&self) -> usize {
        self.slots
            .values()
            .filter(|m| m.origin == PbrMaterialOrigin::ScannedDisk)
            .count()
    }

    /// Optional disk directory that backed this library.
    #[must_use]
    pub fn source_dir(&self) -> Option<&str> {
        self.source_dir.as_deref()
    }

    /// Diagnostic summary of all slots for `inspect`.
    #[must_use]
    pub fn slot_infos(&self) -> Vec<PbrSlotInfo> {
        self.slots.values().map(PbrMaterialSet::info).collect()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn discover_pbr_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("ROOTCAUSE_PBR_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("assets/pbr"));
        if let Some(p) = cwd.parent() {
            candidates.push(p.join("assets/pbr"));
            if let Some(gp) = p.parent() {
                candidates.push(gp.join("assets/pbr"));
            }
        }
    }
    candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/pbr"));
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            candidates.push(p.join("assets/pbr"));
            if let Some(gp) = p.parent().and_then(|x| x.parent()) {
                candidates.push(gp.join("assets/pbr"));
            }
        }
    }
    candidates.into_iter().find(|p| p.is_dir())
}

#[cfg(not(target_arch = "wasm32"))]
fn load_slot_from_disk(slot: PbrMaterialSlot, slot_dir: &Path) -> Option<PbrMaterialSet> {
    if !slot_dir.is_dir() {
        return None;
    }
    let entries: Vec<PathBuf> = std::fs::read_dir(slot_dir)
        .ok()?
        .filter_map(|e| e.ok().map(|de| de.path()))
        .filter(|p| {
            p.extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("png"))
                .unwrap_or(false)
        })
        .collect();

    let find_map = |patterns: &[&str]| -> Option<TextureImage> {
        for pat in patterns {
            if let Some(path) = entries.iter().find(|p| {
                let stem = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                stem == *pat || stem.contains(pat)
            }) {
                if let Ok(bytes) = std::fs::read(path) {
                    if let Ok(img) = decode_png(&bytes) {
                        return Some(img);
                    }
                }
            }
        }
        None
    };

    let albedo = find_map(&["albedo", "diff", "color", "basecolor", "col"])?;
    let normal = find_map(&["normal", "nor_gl", "normalgl", "nor"]);
    let arm = find_map(&["arm", "orm"]);
    let roughness = find_map(&["roughness", "rough"]);
    let ao = find_map(&["ao", "ambientocclusion"]);
    let height = find_map(&["height", "disp", "displacement"]);

    Some(PbrMaterialSet::from_images(
        slot,
        PbrMaterialOrigin::ScannedDisk,
        &albedo,
        normal.as_ref(),
        roughness.as_ref(),
        ao.as_ref(),
        height.as_ref(),
        arm.as_ref(),
    ))
}

// ─────────────────────────────────────────────────────────────────────────────
// High-Detail Built-in Seamless 256² PBR Fallback Synthesizer (WASM & Offline)
// ─────────────────────────────────────────────────────────────────────────────

#[inline]
fn p_hash(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut h = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as u32).wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(2_246_822_519));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

#[inline]
fn p_noise(u: f32, v: f32, px: i32, py: i32, seed: u32) -> f32 {
    let fx = u.rem_euclid(1.0) * px as f32;
    let fy = v.rem_euclid(1.0) * py as f32;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let ux = tx * tx * tx * (tx * (tx * 6.0 - 15.0) + 10.0);
    let uy = ty * ty * ty * (ty * (ty * 6.0 - 15.0) + 10.0);
    let x0m = x0.rem_euclid(px);
    let y0m = y0.rem_euclid(py);
    let x1m = (x0m + 1) % px;
    let y1m = (y0m + 1) % py;
    let a = p_hash(x0m, y0m, seed);
    let b = p_hash(x1m, y0m, seed);
    let c = p_hash(x0m, y1m, seed);
    let d = p_hash(x1m, y1m, seed);
    (a + (b - a) * ux) * (1.0 - uy) + (c + (d - c) * ux) * uy
}

#[inline]
fn p_fbm(u: f32, v: f32, bx: i32, by: i32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let (mut px, mut py) = (bx.max(1), by.max(1));
    for o in 0..octaves {
        sum += amp * p_noise(u, v, px, py, seed.wrapping_add(o * 1013));
        norm += amp;
        amp *= 0.5;
        px *= 2;
        py *= 2;
    }
    sum / norm.max(1e-6)
}

#[inline]
fn p_voronoi(u: f32, v: f32, px: i32, py: i32, seed: u32) -> (f32, f32, f32) {
    let fx = u.rem_euclid(1.0) * px as f32;
    let fy = v.rem_euclid(1.0) * py as f32;
    let ix = fx.floor() as i32;
    let iy = fy.floor() as i32;
    let mut d1 = 9.0f32;
    let mut d2 = 9.0f32;
    let mut id = 0.5f32;
    for oy in -1..=1 {
        for ox in -1..=1 {
            let cx = (ix + ox).rem_euclid(px);
            let cy = (iy + oy).rem_euclid(py);
            let jx = p_hash(cx, cy, seed);
            let jy = p_hash(cx, cy, seed ^ 0x55AA_1234);
            let dx = (ix + ox) as f32 + jx - fx;
            let dy = (iy + oy) as f32 + jy - fy;
            let d = (dx * dx + dy * dy).sqrt();
            if d < d1 {
                d2 = d1;
                d1 = d;
                id = p_hash(cx, cy, seed ^ 0x9E37_79B9);
            } else if d < d2 {
                d2 = d;
            }
        }
    }
    (d1, (d2 - d1).clamp(0.0, 1.0), id)
}

fn synthesize_fallback_pbr(slot: PbrMaterialSlot, res: usize) -> PbrMaterialSet {
    let mut alb = vec![0u8; res * res * 4];
    let mut nrm = vec![0u8; res * res * 4];
    let mut rgh = vec![0u8; res * res * 4];
    let mut ao = vec![0u8; res * res * 4];
    let mut hgt = vec![0u8; res * res * 4];
    let mut hf = vec![0.5f32; res * res];

    let seed = (slot as u32).wrapping_mul(0x9E37_79B9) ^ 0x4242_1337;

    for y in 0..res {
        let v = y as f32 / res as f32;
        for x in 0..res {
            let u = x as f32 / res as f32;
            let idx = y * res + x;
            let (col_lin, h_val, r_val, ao_val) = match slot {
                PbrMaterialSlot::CoastalDryGrass => {
                    // Sun-cured golden-tan blades, wind-combed tufts, dark dry earth crevices
                    let w1 = p_fbm(u, v, 6, 6, 4, seed);
                    let blades = p_fbm(u * 1.0 + w1 * 0.08, v * 1.0, 24, 6, 4, seed ^ 11);
                    let fine = p_fbm(u, v, 32, 32, 3, seed ^ 23);
                    let clump = p_fbm(u, v, 8, 8, 3, seed ^ 37);
                    let h = (blades * 0.45 + clump * 0.35 + fine * 0.20).clamp(0.0, 1.0);
                    let soil = Vec3::new(0.055, 0.044, 0.028);
                    let olive = Vec3::new(0.088, 0.095, 0.032);
                    let straw = Vec3::new(0.295, 0.215, 0.072);
                    let bleached = Vec3::new(0.410, 0.335, 0.145);
                    let c0 = soil.lerp(olive, smoothstep(0.22, 0.55, clump));
                    let c1 = c0.lerp(straw, smoothstep(0.32, 0.72, h));
                    let col = c1.lerp(bleached, smoothstep(0.68, 0.92, blades * 0.7 + fine * 0.3) * 0.65);
                    let rough = (0.94 - h * 0.14 + (1.0 - fine) * 0.06).clamp(0.70, 0.98);
                    let ao_v = (0.45 + 0.55 * smoothstep(0.15, 0.72, h)).clamp(0.35, 1.0);
                    (col, h, rough, ao_v)
                }
                PbrMaterialSlot::BasaltCliff => {
                    // Dark fractured coastal basalt with angular Voronoi blocks, fissures & lichen
                    let (_, edge, cid) = p_voronoi(u, v, 8, 8, seed);
                    let (_, edge2, _) = p_voronoi(u, v, 18, 12, seed ^ 51);
                    let strata = p_fbm(u * 0.5, v * 2.0, 4, 16, 4, seed ^ 71);
                    let grain = p_fbm(u, v, 28, 28, 3, seed ^ 89);
                    let crack = smoothstep(0.03, 0.14, edge) * smoothstep(0.02, 0.10, edge2);
                    let h = (crack * (0.55 + 0.30 * strata + 0.15 * grain)).clamp(0.0, 1.0);
                    let crevice = Vec3::new(0.015, 0.016, 0.018);
                    let dark_rock = Vec3::new(0.048, 0.050, 0.054) * (0.78 + 0.44 * cid);
                    let weathered = Vec3::new(0.135, 0.128, 0.115);
                    let col = crevice
                        .lerp(dark_rock, crack)
                        .lerp(weathered, smoothstep(0.62, 0.90, strata * 0.6 + grain * 0.4) * crack * 0.55);
                    let rough = (0.86 - crack * 0.18 + (1.0 - grain) * 0.10).clamp(0.54, 0.96);
                    let ao_v = (0.28 + 0.72 * crack).clamp(0.22, 1.0);
                    (col, h, rough, ao_v)
                }
                PbrMaterialSlot::MeadowGrass => {
                    let clump = p_fbm(u, v, 8, 8, 4, seed);
                    let blades = p_fbm(u, v, 28, 12, 3, seed ^ 19);
                    let fine = p_fbm(u, v, 36, 36, 2, seed ^ 29);
                    let h = (clump * 0.45 + blades * 0.35 + fine * 0.20).clamp(0.0, 1.0);
                    let deep = Vec3::new(0.025, 0.062, 0.014);
                    let mid = Vec3::new(0.068, 0.138, 0.026);
                    let tip = Vec3::new(0.145, 0.215, 0.042);
                    let col = deep
                        .lerp(mid, smoothstep(0.24, 0.66, h))
                        .lerp(tip, smoothstep(0.64, 0.92, blades) * 0.6);
                    (col, h, (0.88 - h * 0.12).clamp(0.68, 0.96), (0.48 + 0.52 * h).clamp(0.4, 1.0))
                }
                PbrMaterialSlot::ForestFloor => {
                    let humus = p_fbm(u, v, 8, 8, 4, seed);
                    let needles = p_fbm(u, v, 24, 10, 4, seed ^ 43);
                    let moss = smoothstep(0.56, 0.80, p_fbm(u, v, 6, 6, 3, seed ^ 61));
                    let h = (humus * 0.5 + needles * 0.5).clamp(0.0, 1.0);
                    let dirt = Vec3::new(0.045, 0.032, 0.019);
                    let litter = Vec3::new(0.115, 0.072, 0.034);
                    let moss_c = Vec3::new(0.058, 0.112, 0.024);
                    let col = dirt.lerp(litter, smoothstep(0.32, 0.78, needles)).lerp(moss_c, moss * 0.65);
                    (col, h, (0.92 - moss * 0.06).clamp(0.74, 0.98), (0.42 + 0.58 * h).clamp(0.35, 1.0))
                }
                PbrMaterialSlot::AlpineGranite => {
                    let (_, edge, cid) = p_voronoi(u, v, 7, 7, seed);
                    let speckle = p_fbm(u, v, 32, 32, 3, seed ^ 97);
                    let macro_r = p_fbm(u, v, 6, 6, 4, seed ^ 103);
                    let crack = smoothstep(0.02, 0.12, edge);
                    let h = (crack * (0.55 + 0.30 * macro_r + 0.15 * speckle)).clamp(0.0, 1.0);
                    let crevice = Vec3::new(0.032, 0.034, 0.038);
                    let stone = Vec3::new(0.145, 0.148, 0.156) * (0.80 + 0.40 * cid);
                    let quartz = Vec3::new(0.34, 0.35, 0.36);
                    let col = crevice
                        .lerp(stone, crack)
                        .lerp(quartz, smoothstep(0.66, 0.92, speckle) * crack * 0.55);
                    (col, h, (0.82 - crack * 0.14).clamp(0.56, 0.94), (0.34 + 0.66 * crack).clamp(0.28, 1.0))
                }
                PbrMaterialSlot::DesertSand => {
                    let ripple = 0.5 + 0.5 * ((v * 14.0 * std::f32::consts::TAU + p_fbm(u, v, 4, 4, 3, seed) * 3.5).sin());
                    let grain = p_fbm(u, v, 48, 48, 2, seed ^ 131);
                    let h = (ripple * 0.75 + grain * 0.25).clamp(0.0, 1.0);
                    let trough = Vec3::new(0.32, 0.21, 0.105);
                    let crest = Vec3::new(0.54, 0.39, 0.21);
                    let col = trough.lerp(crest, smoothstep(0.15, 0.88, h));
                    (col, h, (0.86 - grain * 0.12).clamp(0.68, 0.94), (0.72 + 0.28 * ripple).clamp(0.65, 1.0))
                }
                PbrMaterialSlot::SnowPack => {
                    let drift = p_fbm(u, v, 6, 4, 4, seed);
                    let crystal = p_fbm(u, v, 40, 40, 2, seed ^ 149);
                    let h = (drift * 0.72 + crystal * 0.28).clamp(0.0, 1.0);
                    let shade = Vec3::new(0.70, 0.78, 0.88);
                    let sun = Vec3::new(0.92, 0.95, 0.98);
                    let col = shade.lerp(sun, smoothstep(0.22, 0.80, h));
                    (col, h, (0.56 - crystal * 0.16).clamp(0.34, 0.68), (0.82 + 0.18 * h).clamp(0.75, 1.0))
                }
                PbrMaterialSlot::AsphaltRoad => {
                    let agg = p_fbm(u, v, 36, 36, 3, seed);
                    let wear = p_fbm(u, v, 6, 6, 3, seed ^ 163);
                    let h = (agg * 0.75 + wear * 0.25).clamp(0.0, 1.0);
                    let tar = Vec3::new(0.042, 0.044, 0.047);
                    let grit = Vec3::new(0.115, 0.116, 0.118);
                    let col = tar.lerp(grit, smoothstep(0.45, 0.86, agg));
                    (col, h, (0.82 - wear * 0.16).clamp(0.55, 0.94), (0.62 + 0.38 * agg).clamp(0.55, 1.0))
                }
            };

            hf[idx] = h_val;
            let o = idx * 4;
            alb[o] = lin_to_srgb_u8(col_lin.x);
            alb[o + 1] = lin_to_srgb_u8(col_lin.y);
            alb[o + 2] = lin_to_srgb_u8(col_lin.z);
            alb[o + 3] = 255;

            let rv = (r_val * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            rgh[o..o + 4].copy_from_slice(&[rv, rv, rv, 255]);
            let av = (ao_val * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            ao[o..o + 4].copy_from_slice(&[av, av, av, 255]);
            let hv = (h_val * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            hgt[o..o + 4].copy_from_slice(&[hv, hv, hv, 255]);
        }
    }

    // Periodic central-difference tangent-space normal map
    let bump = match slot {
        PbrMaterialSlot::BasaltCliff | PbrMaterialSlot::AlpineGranite => 3.2,
        PbrMaterialSlot::CoastalDryGrass | PbrMaterialSlot::ForestFloor => 2.4,
        _ => 1.8,
    };
    for y in 0..res {
        let ym = (y + res - 1) % res;
        let yp = (y + 1) % res;
        for x in 0..res {
            let xm = (x + res - 1) % res;
            let xp = (x + 1) % res;
            let dx = (hf[y * res + xp] - hf[y * res + xm]) * bump;
            let dy = (hf[yp * res + x] - hf[ym * res + x]) * bump;
            let n = Vec3::new(-dx, -dy, 1.0).normalize();
            let o = (y * res + x) * 4;
            nrm[o] = ((n.x * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            nrm[o + 1] = ((n.y * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            nrm[o + 2] = ((n.z * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            nrm[o + 3] = 255;
        }
    }

    let mk = |name: &str, rgba: Vec<u8>| TextureImage {
        name: name.to_string(),
        width: res as u32,
        height: res as u32,
        rgba,
    };
    PbrMaterialSet::from_images(
        slot,
        PbrMaterialOrigin::ProceduralFallback,
        &mk("albedo", alb),
        Some(&mk("normal", nrm)),
        Some(&mk("roughness", rgh)),
        Some(&mk("ao", ao)),
        Some(&mk("height", hgt)),
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode_rgba_png;

    #[test]
    fn pbr_material_library_loads_from_disk_png_pack_and_samples_triplanar() {
        let tmp = std::env::temp_dir().join("rootcause_pbr_disk_pack_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let grass_dir = tmp.join("coastal_dry_grass");
        std::fs::create_dir_all(&grass_dir).expect("create test pbr dir");

        let res = 32u32;
        let mut alb = vec![0u8; (res * res * 4) as usize];
        let mut nrm = vec![0u8; (res * res * 4) as usize];
        let mut arm = vec![0u8; (res * res * 4) as usize];
        let mut disp = vec![0u8; (res * res * 4) as usize];
        for y in 0..res {
            for x in 0..res {
                let o = ((y * res + x) * 4) as usize;
                alb[o] = 180;
                alb[o + 1] = 150;
                alb[o + 2] = 80;
                alb[o + 3] = 255;
                nrm[o] = 140;
                nrm[o + 1] = 128;
                nrm[o + 2] = 250;
                nrm[o + 3] = 255;
                arm[o] = 220; // AO
                arm[o + 1] = 210; // Roughness
                arm[o + 2] = 0;
                arm[o + 3] = 255;
                let h = (((x + y) * 7) & 255) as u8;
                disp[o..o + 4].copy_from_slice(&[h, h, h, 255]);
            }
        }
        std::fs::write(grass_dir.join("albedo.png"), encode_rgba_png(res, res, &alb)).unwrap();
        std::fs::write(grass_dir.join("nor_gl.png"), encode_rgba_png(res, res, &nrm)).unwrap();
        std::fs::write(grass_dir.join("arm.png"), encode_rgba_png(res, res, &arm)).unwrap();
        std::fs::write(grass_dir.join("disp.png"), encode_rgba_png(res, res, &disp)).unwrap();

        let lib = PbrMaterialLibrary::load_from_dir(&tmp);
        assert_eq!(lib.scanned_slot_count(), 1);
        let grass = lib.get(PbrMaterialSlot::CoastalDryGrass);
        assert_eq!(grass.origin, PbrMaterialOrigin::ScannedDisk);
        assert_eq!(grass.resolution(), [32, 32]);

        let s_flat = grass.sample_triplanar(12.3, -4.7, 2.0, Vec3::Z, 0.05);
        assert!(s_flat.albedo_lin.x > s_flat.albedo_lin.z);
        assert!((s_flat.normal_world.length() - 1.0).abs() < 1e-4);
        assert!((s_flat.roughness - 210.0 / 255.0).abs() < 0.08);

        let cliff = lib.get(PbrMaterialSlot::BasaltCliff);
        let s_wall = cliff.sample_triplanar(4.2, 8.1, 15.0, Vec3::new(0.85, 0.45, 0.25).normalize(), 0.12);
        assert!((s_wall.normal_world.length() - 1.0).abs() < 1e-4);

        let blended = height_lerp_pbr(s_wall, s_flat, 0.5, 0.18);
        assert!((blended.normal_world.length() - 1.0).abs() < 1e-4);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn pbr_default_library_discovers_repo_cc0_scanned_pack() {
        let lib = PbrMaterialLibrary::load_default();
        assert_eq!(
            lib.scanned_slot_count(),
            PbrMaterialSlot::ALL.len(),
            "expected all 8 CC0 scanned PBR material slots in assets/pbr/ to load"
        );
        for slot in PbrMaterialSlot::ALL {
            let mat = lib.get(slot);
            assert_eq!(mat.origin, PbrMaterialOrigin::ScannedDisk, "slot {:?}", slot);
            let [w, h] = mat.resolution();
            assert!(w >= 128 && h >= 128, "slot {:?} resolution {}x{}", slot, w, h);

            let mut min_h = 1.0f32;
            let mut max_h = 0.0f32;
            let mut min_l = 1.0f32;
            let mut max_l = 0.0f32;
            for i in 0..16 {
                let x = i as f32 * 0.73;
                let y = i as f32 * 0.41;
                let s = mat.sample_triplanar(x, y, 3.0, Vec3::Z, 0.04);
                assert!((s.normal_world.length() - 1.0).abs() < 1e-3);
                min_h = min_h.min(s.height);
                max_h = max_h.max(s.height);
                let lum = s.albedo_lin.dot(Vec3::new(0.2126, 0.7152, 0.0722));
                min_l = min_l.min(lum);
                max_l = max_l.max(lum);
            }
            assert!(
                max_h - min_h > 0.02,
                "slot {:?} displacement height map appears flat ({min_h}..{max_h})",
                slot
            );
            assert!(
                max_l - min_l > 0.005,
                "slot {:?} albedo appears flat ({min_l}..{max_l})",
                slot
            );
        }
    }
}
