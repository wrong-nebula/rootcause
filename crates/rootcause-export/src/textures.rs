//! Pure-Rust deterministic procedural PBR texture synthesis (`baseColor`, tangent-space `normal`,
//! and glTF 2.0 `metallicRoughness` maps) for bark, rocks/cliffs, habitat moss, terrain micro-relief,
//! desert sand ripples, and capillary water surfaces.
//!
//! All textures are `C^2`-seamless periodic over `[0, 1)^2` and 100% deterministic across native
//! and `wasm32` targets.

use rootcause_core::TextureImage;

/// Semantic material archetype inferred for procedural PBR texture generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProceduralMaterialKind {
    BarkPine,
    BarkBeech,
    BarkBirch,
    BarkRedwood,
    BarkMaple,
    BarkWillow,
    BarkBanana,
    BarkStem,
    RockGranite,
    RockSandstone,
    RockLimestone,
    RockBasalt,
    RockSlate,
    RockFjord,
    Moss,
    WaterSurface,
    TerrainMicro,
    DesertSand,
}

/// Generated seamless PBR texture set for a single glTF material.
#[derive(Debug, Clone)]
pub struct ProceduralPbrMaps {
    /// Optional sRGB albedo detail map (`None` if the material already has a baked `baseColorTexture`).
    pub albedo: Option<TextureImage>,
    /// Linear tangent-space normal map (`R=nx, G=ny, B=nz, A=255`).
    pub normal: TextureImage,
    /// glTF 2.0 metallic-roughness map (`R=ao_hint, G=roughness, B=metallic, A=255`).
    pub metallic_roughness: TextureImage,
    /// Recommended glTF `normalTexture.scale`.
    pub normal_scale: f32,
    /// Whether textures should sample with `REPEAT` wrapping (true for bark/rock/moss/water/terrain detail).
    pub repeat_sampler: bool,
}

/// Classify a primitive/material into a procedural PBR recipe, or `None` for foliage/alpha-masked cards.
pub fn classify_material(
    species: &str,
    mat_name: &str,
    is_foliage: bool,
    has_alpha_mask: bool,
) -> Option<ProceduralMaterialKind> {
    if is_foliage || has_alpha_mask {
        return None;
    }
    let sp = species.to_ascii_lowercase();
    let mn = mat_name.to_ascii_lowercase();

    if mn.contains("moss") {
        return Some(ProceduralMaterialKind::Moss);
    }
    if sp.contains("water") || mn.contains("water") {
        return Some(ProceduralMaterialKind::WaterSurface);
    }
    if sp.starts_with("desert_") || mn.contains("sand") && sp.contains("desert") {
        return Some(ProceduralMaterialKind::DesertSand);
    }
    if sp.starts_with("terrain_") || sp.starts_with("snow_") || sp.starts_with("eco_") {
        return Some(ProceduralMaterialKind::TerrainMicro);
    }
    if sp.contains("sandstone") || mn.contains("sandstone") {
        return Some(ProceduralMaterialKind::RockSandstone);
    }
    if sp.contains("limestone") || mn.contains("limestone") {
        return Some(ProceduralMaterialKind::RockLimestone);
    }
    if sp.contains("basalt") || mn.contains("basalt") {
        return Some(ProceduralMaterialKind::RockBasalt);
    }
    if sp.contains("slate") || mn.contains("slate") {
        return Some(ProceduralMaterialKind::RockSlate);
    }
    if sp.contains("fjord") || mn.contains("fjord") {
        return Some(ProceduralMaterialKind::RockFjord);
    }
    if sp.starts_with("rock_") || sp.starts_with("cliffs_") || mn.contains("granite") || mn.contains("rock") {
        return Some(ProceduralMaterialKind::RockGranite);
    }
    if sp.contains("birch") {
        return Some(ProceduralMaterialKind::BarkBirch);
    }
    if sp.contains("redwood") {
        return Some(ProceduralMaterialKind::BarkRedwood);
    }
    if sp.contains("beech") {
        return Some(ProceduralMaterialKind::BarkBeech);
    }
    if sp.contains("maple") {
        return Some(ProceduralMaterialKind::BarkMaple);
    }
    if sp.contains("willow") {
        return Some(ProceduralMaterialKind::BarkWillow);
    }
    if sp.contains("banana") {
        return Some(ProceduralMaterialKind::BarkBanana);
    }
    if sp.contains("pine") || mn.contains("bark") || mn.contains("wood") {
        return Some(ProceduralMaterialKind::BarkPine);
    }
    if sp.contains("fern") || sp.contains("shrub") || sp.contains("grass") {
        return Some(ProceduralMaterialKind::BarkStem);
    }
    None
}

/// Deterministic integer-hashed 2D periodic lattice noise in `[0, 1]`.
#[inline]
fn hash2(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut h = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as u32).wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(2_246_822_519));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

#[inline]
fn smooth5(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// `C^2`-seamless periodic value noise over `[0, 1)^2` with integer periods `(px, py)`.
#[inline]
fn periodic_noise(u: f32, v: f32, px: i32, py: i32, seed: u32) -> f32 {
    let fx = u.rem_euclid(1.0) * px as f32;
    let fy = v.rem_euclid(1.0) * py as f32;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = smooth5(fx - x0 as f32);
    let ty = smooth5(fy - y0 as f32);
    let x0m = x0.rem_euclid(px);
    let y0m = y0.rem_euclid(py);
    let x1m = (x0m + 1) % px;
    let y1m = (y0m + 1) % py;

    let a = hash2(x0m, y0m, seed);
    let b = hash2(x1m, y0m, seed);
    let c = hash2(x0m, y1m, seed);
    let d = hash2(x1m, y1m, seed);
    let ab = a + (b - a) * tx;
    let cd = c + (d - c) * tx;
    ab + (cd - ab) * ty
}

#[inline]
fn periodic_fbm(u: f32, v: f32, bx: i32, by: i32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut px = bx.max(1);
    let mut py = by.max(1);
    for o in 0..octaves {
        sum += amp * periodic_noise(u, v, px, py, seed.wrapping_add(o * 1013));
        norm += amp;
        amp *= 0.5;
        px *= 2;
        py *= 2;
    }
    sum / norm.max(1e-6)
}

#[inline]
fn periodic_ridged(u: f32, v: f32, bx: i32, by: i32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut px = bx.max(1);
    let mut py = by.max(1);
    for o in 0..octaves {
        let n = periodic_noise(u, v, px, py, seed.wrapping_add(o * 1619));
        let r = 1.0 - (2.0 * n - 1.0).abs();
        sum += amp * r * r;
        norm += amp;
        amp *= 0.5;
        px *= 2;
        py *= 2;
    }
    sum / norm.max(1e-6)
}

#[inline]
fn linear_to_srgb_u8(c: f32) -> u8 {
    let x = c.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Synthesize a deterministic, seamless `128x128` PBR map set for `kind`.
///
/// When `include_albedo` is `true`, `albedo` is a neutral-mean (`~0.92`) multiplicative sRGB
/// modulation map that adds crisp bark/rock grain, fissures, and lenticels while preserving
/// `baseColorFactor * COLOR_0` species hues across both OpenPBR (`jolteon`) and real-time engines.
pub fn generate_procedural_pbr_maps(
    kind: ProceduralMaterialKind,
    mat_name: &str,
    base_roughness: f32,
    base_metallic: f32,
    seed: u64,
    include_albedo: bool,
    tex_res: u32,
) -> ProceduralPbrMaps {
    // Resolution is caller-controlled: `tex_res(N)` in the pipe (0 = engine
    // default 512, was hardcoded 128 — 128 px tiled over a 100 m terrain or a
    // large boulder read as blurred clay at 1080p). Bump slope is rescaled so
    // normals keep the same strength as the 128 px calibration.
    let res = if tex_res == 0 { 512usize } else { (tex_res as usize).clamp(64, 2048) };
    let res_scale = res as f32 / 128.0;
    let s32 = (seed as u32) ^ ((seed >> 32) as u32) ^ 0x9E37_79B9;

    let mut height = vec![0.5f32; res * res];
    let mut rough = vec![base_roughness.clamp(0.04, 0.99); res * res];
    let mut albedo_lin = vec![[1.0f32; 3]; res * res];

    let (bump_strength, normal_scale) = match kind {
        ProceduralMaterialKind::BarkPine => (3.4, 1.05),
        ProceduralMaterialKind::BarkRedwood => (4.2, 1.15),
        ProceduralMaterialKind::BarkWillow => (3.8, 1.1),
        ProceduralMaterialKind::BarkBirch => (1.8, 0.85),
        ProceduralMaterialKind::BarkBeech => (1.3, 0.75),
        ProceduralMaterialKind::BarkMaple => (1.7, 0.8),
        ProceduralMaterialKind::BarkBanana => (1.6, 0.8),
        ProceduralMaterialKind::BarkStem => (1.2, 0.7),
        ProceduralMaterialKind::RockGranite => (3.2, 1.0),
        ProceduralMaterialKind::RockSandstone => (3.4, 1.05),
        ProceduralMaterialKind::RockLimestone => (2.8, 0.95),
        ProceduralMaterialKind::RockBasalt => (3.0, 1.0),
        ProceduralMaterialKind::RockSlate => (2.6, 0.95),
        ProceduralMaterialKind::RockFjord => (3.3, 1.05),
        ProceduralMaterialKind::Moss => (2.4, 0.9),
        ProceduralMaterialKind::WaterSurface => (1.1, 0.55),
        ProceduralMaterialKind::TerrainMicro => (2.1, 0.75),
        ProceduralMaterialKind::DesertSand => (1.8, 0.7),
    };

    let eval_texel = |px: usize, py: usize| -> (f32, f32, [f32; 3]) {
        let u = px as f32 / res as f32;
        let v = py as f32 / res as f32;
        match kind {
            ProceduralMaterialKind::BarkPine => {
                // Plated scaly reddish-brown pine bark with deep vertical fissures
                let warp = (periodic_fbm(u, v, 4, 2, 3, s32) - 0.5) * 0.14;
                let plates = periodic_ridged(u + warp, v, 8, 3, 4, s32 ^ 11);
                let micro = periodic_fbm(u, v, 24, 12, 2, s32 ^ 29);
                let h = (plates * 0.78 + micro * 0.22).clamp(0.0, 1.0);
                let crevice = (1.0 - plates).powf(1.8);
                let r = (base_roughness - 0.08 + crevice * 0.18 + micro * 0.06).clamp(0.58, 0.98);
                let shade = 0.56 + 0.44 * h;
                let alb = [
                    (shade * (1.06 - crevice * 0.18)).clamp(0.18, 1.0),
                    (shade * (0.94 - crevice * 0.22)).clamp(0.14, 1.0),
                    (shade * (0.86 - crevice * 0.26)).clamp(0.12, 1.0),
                ];
                (h, r, alb)
            }
            ProceduralMaterialKind::BarkRedwood => {
                // Deep vertical fibrous cinnamon furrows
                let warp = (periodic_fbm(u, v, 3, 2, 3, s32) - 0.5) * 0.10;
                let furrow = periodic_ridged(u + warp, v, 14, 2, 4, s32 ^ 37);
                let fiber = periodic_fbm(u, v, 36, 4, 2, s32 ^ 53);
                let h = (furrow * 0.76 + fiber * 0.24).clamp(0.0, 1.0);
                let r = (0.78 + (1.0 - h) * 0.20).clamp(0.72, 0.99);
                let shade = 0.48 + 0.52 * h;
                let alb = [
                    (shade * 1.12).clamp(0.18, 1.0),
                    (shade * 0.88).clamp(0.12, 1.0),
                    (shade * 0.78).clamp(0.10, 1.0),
                ];
                (h, r, alb)
            }
            ProceduralMaterialKind::BarkBirch => {
                // Iconic papery white birch bark with dark horizontal lenticel dashes & subtle peel
                let grain = periodic_fbm(u, v, 4, 14, 3, s32 ^ 71);
                let lenticel_raw =
                    periodic_noise(u, v, 4, 32, s32 ^ 89) * periodic_noise(u + 0.25, v, 8, 24, s32 ^ 97);
                let lenticel = ((lenticel_raw - 0.44) * 5.2).clamp(0.0, 1.0);
                let peel = (periodic_ridged(u, v, 3, 10, 3, s32 ^ 113) - 0.65).max(0.0) * 1.6;
                let h = (0.68 + grain * 0.18 - lenticel * 0.45 - peel * 0.18).clamp(0.0, 1.0);
                let r = (0.58 + lenticel * 0.34 + grain * 0.12).clamp(0.45, 0.97);
                let dark = 1.0 - lenticel * 0.78;
                let tint = 0.86 + grain * 0.14;
                let alb = [
                    (tint * dark).clamp(0.12, 1.0),
                    (tint * dark * 0.98).clamp(0.11, 1.0),
                    (tint * dark * 0.94).clamp(0.10, 1.0),
                ];
                (h, r, alb)
            }
            ProceduralMaterialKind::BarkBeech => {
                // Smooth silver-gray elephant-skin bark with fine horizontal growth rings & lichen
                let ring = periodic_fbm(u, v, 4, 16, 3, s32 ^ 131);
                let lichen = (periodic_fbm(u, v, 10, 10, 3, s32 ^ 149) - 0.58).max(0.0) * 2.2;
                let h = (0.52 + (ring - 0.5) * 0.42 + lichen * 0.16).clamp(0.0, 1.0);
                let r = (base_roughness - 0.06 + (1.0 - ring) * 0.14 + lichen * 0.12).clamp(0.55, 0.96);
                let s = 0.80 + 0.20 * h;
                let alb = [
                    (s * (1.0 - lichen * 0.08)).clamp(0.25, 1.0),
                    (s * (1.0 + lichen * 0.06)).clamp(0.25, 1.0),
                    (s * (0.98 - lichen * 0.06)).clamp(0.25, 1.0),
                ];
                (h, r, alb)
            }
            ProceduralMaterialKind::BarkMaple
            | ProceduralMaterialKind::BarkBanana
            | ProceduralMaterialKind::BarkStem => {
                let striation = periodic_fbm(u, v, 16, 4, 3, s32 ^ 173);
                let fine = periodic_fbm(u, v, 24, 12, 2, s32 ^ 191);
                let h = (striation * 0.65 + fine * 0.35).clamp(0.0, 1.0);
                let r = (base_roughness - 0.08 + (1.0 - h) * 0.18).clamp(0.45, 0.96);
                let s = 0.74 + 0.26 * h;
                (h, r, [s, s, s * 0.97])
            }
            ProceduralMaterialKind::BarkWillow => {
                // Interlaced diamond-braided willow fissures
                let diag1 = periodic_ridged(u + v * 0.4, v, 10, 4, 3, s32 ^ 211);
                let diag2 = periodic_ridged(u - v * 0.4, v, 10, 4, 3, s32 ^ 227);
                let h = (diag1.max(diag2) * 0.82 + periodic_fbm(u, v, 20, 12, 2, s32 ^ 239) * 0.18)
                    .clamp(0.0, 1.0);
                let r = (0.74 + (1.0 - h) * 0.22).clamp(0.66, 0.98);
                let s = 0.58 + 0.42 * h;
                (h, r, [s, s * 0.97, s * 0.92])
            }
            ProceduralMaterialKind::RockGranite | ProceduralMaterialKind::RockFjord => {
                // Crystalline quartz/feldspar/biotite speckles + fracture micro-facets
                let facet = periodic_ridged(u, v, 6, 6, 4, s32 ^ 307);
                let crystal = periodic_noise(u, v, 48, 48, s32 ^ 317);
                let biotite = if crystal < 0.22 {
                    0.55
                } else if crystal > 0.84 {
                    1.12
                } else {
                    0.96
                };
                let h = (facet * 0.72 + crystal * 0.28).clamp(0.0, 1.0);
                let r = (base_roughness - 0.10 + (1.0 - facet) * 0.18 + if crystal > 0.84 { -0.14 } else { 0.0 })
                    .clamp(0.42, 0.98);
                let s = (0.72 + 0.28 * facet) * biotite;
                (
                    h,
                    r,
                    [s.clamp(0.25, 1.0), s.clamp(0.25, 1.0), (s * 1.01).clamp(0.25, 1.0)],
                )
            }
            ProceduralMaterialKind::RockSandstone => {
                // Horizontal cross-bedded sedimentary micro-laminae + quartz sand grit
                let warp = (periodic_fbm(u, v, 4, 4, 3, s32 ^ 347) - 0.5) * 0.12;
                let strata = (0.5 + 0.5 * ((v + warp) * std::f32::consts::TAU * 6.0).sin()) * 0.55
                    + periodic_fbm(u, v + warp, 4, 16, 3, s32 ^ 359) * 0.45;
                let grit = periodic_noise(u, v, 40, 40, s32 ^ 373);
                let h = (strata * 0.74 + grit * 0.26).clamp(0.0, 1.0);
                let r = (0.78 + (1.0 - strata) * 0.18 + grit * 0.04).clamp(0.70, 0.99);
                let s = 0.70 + 0.30 * h;
                (
                    h,
                    r,
                    [
                        (s * 1.05).clamp(0.25, 1.0),
                        (s * 0.97).clamp(0.22, 1.0),
                        (s * 0.88).clamp(0.18, 1.0),
                    ],
                )
            }
            ProceduralMaterialKind::RockLimestone => {
                // Dolomitic bedding + karst solution micro-pitting
                let base = periodic_fbm(u, v, 6, 10, 4, s32 ^ 401);
                let pits = periodic_ridged(u, v, 14, 14, 3, s32 ^ 419);
                let h = (base * 0.62 + pits * 0.38).clamp(0.0, 1.0);
                let r = (0.76 + (1.0 - h) * 0.20).clamp(0.68, 0.98);
                let s = 0.76 + 0.24 * h;
                (h, r, [s, s * 0.99, s * 0.96])
            }
            ProceduralMaterialKind::RockBasalt => {
                // Dense dark volcanic micro-grain + crisp angular fracture planes
                let frac = periodic_ridged(u, v, 8, 8, 4, s32 ^ 443);
                let grain = periodic_noise(u, v, 36, 36, s32 ^ 457);
                let h = (frac * 0.78 + grain * 0.22).clamp(0.0, 1.0);
                let r = (0.62 + (1.0 - frac) * 0.26).clamp(0.48, 0.94);
                let s = 0.68 + 0.32 * h;
                (h, r, [s * 0.97, s * 0.98, s * 1.03])
            }
            ProceduralMaterialKind::RockSlate => {
                // Fine parallel metamorphic cleavage striations with subtle satin sheen
                let cleave = periodic_ridged(u, v, 4, 20, 4, s32 ^ 479);
                let sheen = periodic_fbm(u, v, 8, 24, 2, s32 ^ 491);
                let h = (cleave * 0.72 + sheen * 0.28).clamp(0.0, 1.0);
                let r = (0.50 + (1.0 - cleave) * 0.28).clamp(0.42, 0.88);
                let s = 0.72 + 0.28 * h;
                (h, r, [s * 0.96, s * 0.99, s * 1.04])
            }
            ProceduralMaterialKind::Moss => {
                // Velvety bryophyte tuft micro-cells
                let tuft = periodic_fbm(u, v, 18, 18, 4, s32 ^ 521);
                let h = tuft.clamp(0.0, 1.0);
                let r = (0.90 + (1.0 - h) * 0.08).clamp(0.86, 0.99);
                let s = 0.68 + 0.32 * h;
                (h, r, [s * 0.94, (s * 1.05).clamp(0.2, 1.0), s * 0.86])
            }
            ProceduralMaterialKind::WaterSurface => {
                // Multi-directional capillary ripples + wind wavelets (6-10x frequency across sheet)
                let w1 = (u * std::f32::consts::TAU * 8.0 + v * std::f32::consts::TAU * 4.0).sin();
                let w2 = (u * std::f32::consts::TAU * 5.0 - v * std::f32::consts::TAU * 9.0 + 1.3).sin();
                let n = periodic_fbm(u, v, 12, 12, 3, s32 ^ 563);
                let h = (0.5 + 0.16 * w1 + 0.14 * w2 + (n - 0.5) * 0.52).clamp(0.0, 1.0);
                let r = (0.06 + n * 0.08).clamp(0.04, 0.22);
                (h, r, [1.0, 1.0, 1.0])
            }
            ProceduralMaterialKind::TerrainMicro => {
                // High-frequency alpine scree / meadow micro-relief detail
                let scree = periodic_ridged(u, v, 16, 16, 4, s32 ^ 601);
                let micro = periodic_fbm(u, v, 32, 32, 2, s32 ^ 613);
                let h = (scree * 0.65 + micro * 0.35).clamp(0.0, 1.0);
                let r = (base_roughness - 0.06 + (1.0 - scree) * 0.14).clamp(0.62, 0.98);
                (h, r, [1.0, 1.0, 1.0])
            }
            ProceduralMaterialKind::DesertSand => {
                // Fine aeolian wind-ripple micro-waves + quartz sand glint
                let warp = (periodic_fbm(u, v, 6, 6, 2, s32 ^ 641) - 0.5) * 0.08;
                let ripple = 0.5 + 0.5 * ((u + warp) * std::f32::consts::TAU * 14.0).sin();
                let sparkle = periodic_noise(u, v, 48, 48, s32 ^ 653);
                let h = (ripple * 0.72 + sparkle * 0.28).clamp(0.0, 1.0);
                let r = (0.72 + (1.0 - ripple) * 0.16 - if sparkle > 0.90 { 0.22 } else { 0.0 })
                    .clamp(0.45, 0.95);
                (h, r, [1.0, 1.0, 1.0])
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
            .clamp(1, 8);
        let rows_per_chunk = res.div_ceil(threads).max(1);
        let chunk_len = rows_per_chunk * res;
        std::thread::scope(|scope| {
            let eval_ref = &eval_texel;
            for (chunk_idx, ((h_ch, r_ch), a_ch)) in height
                .chunks_mut(chunk_len)
                .zip(rough.chunks_mut(chunk_len))
                .zip(albedo_lin.chunks_mut(chunk_len))
                .enumerate()
            {
                let y0 = chunk_idx * rows_per_chunk;
                scope.spawn(move || {
                    for (dy, ((hr, rr), ar)) in h_ch
                        .chunks_exact_mut(res)
                        .zip(r_ch.chunks_exact_mut(res))
                        .zip(a_ch.chunks_exact_mut(res))
                        .enumerate()
                    {
                        let py = y0 + dy;
                        for px in 0..res {
                            let (hv, rv, av) = eval_ref(px, py);
                            hr[px] = hv;
                            rr[px] = rv;
                            ar[px] = av;
                        }
                    }
                });
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    for py in 0..res {
        for px in 0..res {
            let idx = py * res + px;
            let (hv, rv, av) = eval_texel(px, py);
            height[idx] = hv;
            rough[idx] = rv;
            albedo_lin[idx] = av;
        }
    }

    // Build tangent-space normal map via periodic central differences
    let mut normal_rgba = vec![255u8; res * res * 4];
    let mut mr_rgba = vec![255u8; res * res * 4];
    let met_u8 = (base_metallic.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;

    for py in 0..res {
        let ym = (py + res - 1) % res;
        let yp = (py + 1) % res;
        for px in 0..res {
            let xm = (px + res - 1) % res;
            let xp = (px + 1) % res;
            let idx = py * res + px;

            let dx = (height[py * res + xp] - height[py * res + xm]) * bump_strength * res_scale;
            let dy = (height[yp * res + px] - height[ym * res + px]) * bump_strength * res_scale;
            let nx = -dx;
            let ny = -dy;
            let nz = 1.0f32;
            let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();

            let o = idx * 4;
            normal_rgba[o] = ((nx * inv_len * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            normal_rgba[o + 1] = ((ny * inv_len * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            normal_rgba[o + 2] = ((nz * inv_len * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            normal_rgba[o + 3] = 255;

            // glTF 2.0 metallicRoughnessTexture: R = AO hint, G = roughness, B = metallic
            let ao_hint = (0.72 + 0.28 * height[idx]).clamp(0.0, 1.0);
            mr_rgba[o] = (ao_hint * 255.0 + 0.5) as u8;
            mr_rgba[o + 1] = (rough[idx].clamp(0.04, 1.0) * 255.0 + 0.5) as u8;
            mr_rgba[o + 2] = met_u8;
            mr_rgba[o + 3] = 255;
        }
    }

    let albedo = if include_albedo {
        let mut rgba = vec![255u8; res * res * 4];
        for (i, rgb) in albedo_lin.iter().enumerate() {
            rgba[i * 4] = linear_to_srgb_u8(rgb[0]);
            rgba[i * 4 + 1] = linear_to_srgb_u8(rgb[1]);
            rgba[i * 4 + 2] = linear_to_srgb_u8(rgb[2]);
            rgba[i * 4 + 3] = 255;
        }
        Some(TextureImage {
            name: format!("{mat_name}_proc_albedo"),
            width: res as u32,
            height: res as u32,
            rgba,
        })
    } else {
        None
    };

    ProceduralPbrMaps {
        albedo,
        normal: TextureImage {
            name: format!("{mat_name}_proc_normal"),
            width: res as u32,
            height: res as u32,
            rgba: normal_rgba,
        },
        metallic_roughness: TextureImage {
            name: format!("{mat_name}_proc_mr"),
            width: res as u32,
            height: res as u32,
            rgba: mr_rgba,
        },
        normal_scale,
        repeat_sampler: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_pbr_maps_are_seamless_unit_normals_and_deterministic() {
        let a = generate_procedural_pbr_maps(
            ProceduralMaterialKind::BarkBirch,
            "birch_bark",
            0.78,
            0.0,
            42,
            true,
            0,
        );
        let b = generate_procedural_pbr_maps(
            ProceduralMaterialKind::BarkBirch,
            "birch_bark",
            0.78,
            0.0,
            42,
            true,
            0,
        );
        assert_eq!(a.albedo, b.albedo);
        assert_eq!(a.normal, b.normal);
        assert_eq!(a.metallic_roughness, b.metallic_roughness);
        assert!(a.albedo.is_some());

        // Check every tangent-space normal has positive Z and near-unit length
        for px in a.normal.rgba.chunks_exact(4) {
            let nx = px[0] as f32 / 255.0 * 2.0 - 1.0;
            let ny = px[1] as f32 / 255.0 * 2.0 - 1.0;
            let nz = px[2] as f32 / 255.0 * 2.0 - 1.0;
            assert!(nz > 0.1, "tangent normal nz should point outward, got {nz}");
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!((len - 1.0).abs() < 0.03, "non-unit normal len={len}");
        }
    }
}
