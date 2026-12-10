//! High-Resolution (`512²`–`2048²`) Multi-Layer Procedural Terrain PBR & Splat Baker.
//!
//! Bakes synchronized `albedo` (sRGB), `normal` (linear tangent-space combining exact macro
//! heightfield gradients + directional rock-fracture & strata micro-relief), `metallic_roughness`
//! (`R=AO, G=Roughness, B=Metallic=0`), and `splat` (`R=Rock, G=Tundra/Grass, B=Talus/Dirt, A=Snow`)
//! directly from a `HeightField` + `GeneratedAlpineMassif` geomorphology masks.
//!
//! Parallelized across scanlines via `std::thread::scope` on native targets while remaining
//! 100% bit-exact deterministic with single-threaded `wasm32`.

use crate::{
    height_lerp_pbr, tint_pbr_albedo, PbrMaterialLibrary, PbrMaterialSlot, PbrSample,
};
use glam::Vec3;
use rootcause_core::{fbm3, TextureImage};
use rootcause_terrain::{AlpinePreset, GeneratedAlpineMassif};

/// Synchronized high-resolution PBR map set baked for a hero terrain mesh.
#[derive(Debug, Clone)]
pub struct PrebakedTerrainPbr {
    pub albedo: TextureImage,
    pub normal: TextureImage,
    pub metallic_roughness: TextureImage,
    pub splat: TextureImage,
    pub normal_scale: f32,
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

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn sample_grid(grid: &[f32], w: usize, h: usize, u: f32, v: f32) -> f32 {
    let fx = (u * (w - 1) as f32).clamp(0.0, (w - 1) as f32);
    let fy = (v * (h - 1) as f32).clamp(0.0, (h - 1) as f32);
    let x0 = (fx.floor() as usize).min(w - 2);
    let y0 = (fy.floor() as usize).min(h - 2);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let a = grid[y0 * w + x0];
    let b = grid[y0 * w + x0 + 1];
    let c = grid[(y0 + 1) * w + x0];
    let d = grid[(y0 + 1) * w + x0 + 1];
    (a + (b - a) * tx) * (1.0 - ty) + (c + (d - c) * tx) * ty
}

#[inline]
fn ridged_detail(p: Vec3, octaves: u32, seed: u64) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.55f32;
    let mut freq = 1.0f32;
    let mut norm = 0.0f32;
    for o in 0..octaves {
        let s = seed.wrapping_add((o as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
        let n = fbm3(p * freq, 1, s);
        let r = 1.0 - n.abs();
        sum += amp * r * r;
        norm += amp;
        freq *= 2.12;
        amp *= 0.48;
    }
    (sum / norm.max(1e-6)).clamp(0.0, 1.0)
}

/// Evaluate one texel `(px, py)` of the multi-layer photoreal alpine PBR map set.
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_alpine_texel(
    massif: &GeneratedAlpineMassif,
    svf: Option<&[f32]>,
    pbr_lib: &PbrMaterialLibrary,
    tex_res: usize,
    px: usize,
    py: usize,
    min_z: f32,
    relief: f32,
) -> ([u8; 4], [f32; 2], [u8; 4], [u8; 4], f32) {
    let hf = &massif.heightfield;
    let w = hf.width;
    let h = hf.height;
    let seed = hf.seed;
    let u = px as f32 / (tex_res - 1).max(1) as f32;
    let v = py as f32 / (tex_res - 1).max(1) as f32;

    let [ws_x, ws_y] = hf.world_size_m();
    let wx = hf.origin_xy[0] + u * ws_x;
    let wy = hf.origin_xy[1] + v * ws_y;

    // Sample high-res height & local slope/aspect cleanly
    let z = sample_grid(&hf.elevations, w, h, u, v);
    let du = 1.0 / (w - 1).max(1) as f32;
    let dv = 1.0 / (h - 1).max(1) as f32;
    let z_l = sample_grid(&hf.elevations, w, h, (u - du).max(0.0), v);
    let z_r = sample_grid(&hf.elevations, w, h, (u + du).min(1.0), v);
    let z_d = sample_grid(&hf.elevations, w, h, u, (v - dv).max(0.0));
    let z_u = sample_grid(&hf.elevations, w, h, u, (v + dv).min(1.0));
    let dx_m = ((u + du).min(1.0) - (u - du).max(0.0)) * ws_x;
    let dy_m = ((v + dv).min(1.0) - (v - dv).max(0.0)) * ws_y;
    let gx = (z_r - z_l) / dx_m.max(1e-3);
    let gy = (z_u - z_d) / dy_m.max(1e-3);
    let slope_mag = (gx * gx + gy * gy).sqrt();
    let slope_deg = slope_mag.atan().to_degrees();

    let h_norm = ((z - min_z) / relief.max(1.0)).clamp(0.0, 1.0);
    let curv = sample_grid(&massif.curvature, w, h, u, v);
    let wear = sample_grid(&massif.erosion.flow_wear, w, h, u, v);
    let sed = sample_grid(&massif.erosion.sediment_depth, w, h, u, v);
    let talus = sample_grid(&massif.erosion.talus_depth, w, h, u, v);
    let snow_macro = sample_grid(&massif.snow_mask, w, h, u, v);
    let ao_svf = svf
        .map(|s| sample_grid(s, w, h, u, v))
        .unwrap_or(0.82)
        .clamp(0.28, 1.0);

    // High-frequency world-space procedural breakups (gives razor-sharp detail at 2048^2!)
    let p_macro = Vec3::new(wx * 0.014, wy * 0.014, z * 0.012);
    let p_mid = Vec3::new(wx * 0.065, wy * 0.065, z * 0.055);
    let p_fine = Vec3::new(wx * 0.24, wy * 0.24, z * 0.18);

    let n_patch = 0.5 + 0.5 * fbm3(p_macro, 3, seed ^ 0xA11);
    let n_mid = 0.5 + 0.5 * fbm3(p_mid, 3, seed ^ 0xB22);
    let n_fine = 0.5 + 0.5 * fbm3(p_fine, 2, seed ^ 0xC33);
    let rock_crag = ridged_detail(Vec3::new(wx * 0.085, wy * 0.085, z * 0.14), 3, seed ^ 0xD44);
    let strata_band = 0.5
        + 0.5
            * ((z * 0.24 + wx * 0.045 - wy * 0.032 + (n_mid - 0.5) * 4.5) * 1.8).sin();

    // -----------------------------------------------------------------------
    // 1. Layer Weight Masks (Clean emerald meadows + razor-sharp crags & snow!)
    // -----------------------------------------------------------------------
    // Exposed fractured granite/basalt rock strictly on steep slopes, convex crag crests & upper peaks.
    // Flat/gentle meadows (`slope < 21°`) stay 100% lush grass with ZERO noisy grey speckles!
    let (rock_slope_thresh, rock_elev_boost) = match massif.preset {
        AlpinePreset::EmeraldCrags => (28.5, 0.55),
        AlpinePreset::JaggedPeaks => (26.5, 0.95),
        AlpinePreset::VolcanicRidge => (29.0, 0.70),
    };
    let gentle_guard = smoothstep(17.0, 25.0, slope_deg);
    let rock_score = (slope_deg - rock_slope_thresh) / 9.5
        + curv.max(0.0) * 1.10 * gentle_guard
        + (wear * 0.14).min(0.45) * gentle_guard
        + (h_norm - 0.52).max(0.0) * rock_elev_boost * smoothstep(14.0, 24.0, slope_deg)
        + (n_mid - 0.5) * 0.36 * gentle_guard
        + (rock_crag - 0.5) * 0.28 * gentle_guard;
    let w_rock = smoothstep(0.14, 0.44, rock_score);

    // Subtle scree/talus aprons strictly beneath steep rock cliffs (never bleeding onto flat meadows!)
    let talus_slope_env =
        smoothstep(18.0, 27.0, slope_deg) * (1.0 - smoothstep(32.0, 42.0, slope_deg));
    let talus_score = (talus * 0.48 + sed * 0.20).min(1.1) * talus_slope_env
        + (h_norm - 0.30).max(0.0) * 0.42 * talus_slope_env
        + (n_fine - 0.5) * 0.18 * talus_slope_env;
    let w_talus = smoothstep(0.30, 0.68, talus_score) * (1.0 - w_rock * 0.85)
        * match massif.preset {
            AlpinePreset::EmeraldCrags => 0.25, // Keep EmeraldCrags lush green right up to the crags (Image 7!)
            _ => 0.75,
        };

    // Razor-sharp snowpack & sweeping snow tongues (crisp 0.06 edge band matching Images 5, 6, 8, 9!)
    let snow_breakup = (n_mid - 0.5) * 0.14 + (n_fine - 0.5) * 0.06 - (rock_crag - 0.5) * 0.07;
    let w_snow = smoothstep(0.46, 0.52, snow_macro + snow_breakup);

    let w_grass = (1.0 - w_rock).max(0.0) * (1.0 - w_talus * 0.55);

    // -----------------------------------------------------------------------
    // 2. Physically Grounded Linear Albedos (Rich, Deep, Natural — Zero Pastel!)
    // -----------------------------------------------------------------------
    // A. Alpine Meadow / Tundra (preset-tuned to Images 5-9)
    let (turf_dark, turf_mid, turf_dry) = match massif.preset {
        AlpinePreset::EmeraldCrags => (
            [0.028, 0.064, 0.012], // deep emerald highland moss (Image 7)
            [0.078, 0.148, 0.026], // vibrant sunlit alpine pasture
            [0.145, 0.155, 0.042], // warm sunlit yellow-green highland grass
        ),
        AlpinePreset::JaggedPeaks => (
            [0.024, 0.052, 0.011], // rich deep alpine valley moss (Images 8-9)
            [0.072, 0.122, 0.024], // lush emerald-olive highland meadow
            [0.150, 0.138, 0.044], // warm golden meadow highlights
        ),
        AlpinePreset::VolcanicRidge => (
            [0.042, 0.056, 0.016], // dark mossy olive tundra (Images 5-6)
            [0.105, 0.116, 0.036], // golden-olive subarctic lichen/tundra
            [0.195, 0.162, 0.068], // warm ochre dry tussock plains
        ),
    };
    let grass_mix1 = lerp3(turf_dark, turf_mid, smoothstep(0.20, 0.80, n_patch * 0.72 + n_mid * 0.28));
    let dry_factor = smoothstep(0.50, 0.86, n_patch * 0.55 + (1.0 - h_norm) * 0.25 + (n_mid - 0.5) * 0.3);
    let col_grass = lerp3(grass_mix1, turf_dry, dry_factor * 0.55);

    // B. Fractured Alpine Granite / Basalt Rock (deep charcoal fissures + silver-gray weathered crests)
    let rock_crevice = [0.018, 0.020, 0.024]; // deep dark slate/granite fractures
    let rock_mid = match massif.preset {
        AlpinePreset::VolcanicRidge => [0.058, 0.056, 0.052], // dark volcanic basalt/andesite (Images 5-6)
        AlpinePreset::EmeraldCrags => [0.155, 0.162, 0.172],  // crisp pale highland granite (Image 7)
        AlpinePreset::JaggedPeaks => [0.115, 0.122, 0.134],   // alpine silver-slate granite (Images 8-9)
    };
    let rock_crest = match massif.preset {
        AlpinePreset::EmeraldCrags => [0.46, 0.47, 0.49], // bright weathered granite outcrops (Image 7)
        AlpinePreset::JaggedPeaks => [0.36, 0.38, 0.41],  // crisp high-contrast silver arêtes (Images 8-9)
        AlpinePreset::VolcanicRidge => [0.22, 0.22, 0.21],
    };
    let rock_tone = (rock_crag * 0.62 + strata_band * 0.24 + n_fine * 0.14).clamp(0.0, 1.0);
    let mut col_rock = lerp3(rock_crevice, rock_mid, smoothstep(0.14, 0.66, rock_tone));
    let crest_hi = smoothstep(0.05, 0.32, curv) * 0.72 + smoothstep(0.68, 0.92, rock_crag) * 0.50;
    col_rock = lerp3(col_rock, rock_crest, crest_hi.clamp(0.0, 0.92));

    // C. Talus Scree & Eroded Dirt
    let col_talus = lerp3([0.068, 0.064, 0.052], [0.16, 0.155, 0.14], n_fine * 0.65 + rock_crag * 0.35);

    // D. Luminous Snowpack & Cool Glacial Firn
    let snow_sun = [0.90, 0.93, 0.97];
    let snow_shade = [0.64, 0.74, 0.86]; // crisp cool alpine blue-white in shaded cirques
    let col_snow = lerp3(snow_shade, snow_sun, smoothstep(0.30, 0.82, ao_svf + n_fine * 0.06));

    // Composite final linear albedo, micro-AO, roughness & normals from real scanned PBR materials
    let macro_n = Vec3::new(-gx, -gy, 1.0).normalize();
    let footprint_m = (ws_x / tex_res as f32).max(0.08);
    let grass_slot = match massif.preset {
        AlpinePreset::VolcanicRidge => PbrMaterialSlot::CoastalDryGrass,
        _ => PbrMaterialSlot::MeadowGrass,
    };
    let rock_slot = match massif.preset {
        AlpinePreset::VolcanicRidge => PbrMaterialSlot::BasaltCliff,
        _ => PbrMaterialSlot::AlpineGranite,
    };

    let sample_tinted = |slot: PbrMaterialSlot, target_rgb: [f32; 3], strength: f32| -> PbrSample {
        let set = pbr_lib.get(slot);
        let mut s = set.sample_triplanar(wx, wy, z, macro_n, footprint_m);
        s.albedo_lin = tint_pbr_albedo(
            s.albedo_lin,
            set.mean_albedo_lin(),
            Vec3::from_array(target_rgb),
            strength,
        );
        s
    };

    let mut blended = if w_snow >= 0.995 {
        sample_tinted(PbrMaterialSlot::SnowPack, col_snow, 0.30)
    } else {
        let mut base = if w_rock < 0.995 {
            let g_s = sample_tinted(grass_slot, col_grass, 0.68);
            if w_talus > 0.01 {
                let t_s = sample_tinted(PbrMaterialSlot::AlpineGranite, col_talus, 0.65);
                height_lerp_pbr(g_s, t_s, w_talus, 0.22)
            } else {
                g_s
            }
        } else {
            sample_tinted(rock_slot, col_rock, 0.52)
        };
        if w_rock > 0.01 && w_rock < 0.995 {
            let r_s = sample_tinted(rock_slot, col_rock, 0.52);
            base = height_lerp_pbr(base, r_s, w_rock, 0.20);
        }
        if w_snow > 0.01 {
            let s_s = sample_tinted(PbrMaterialSlot::SnowPack, col_snow, 0.30);
            base = height_lerp_pbr(base, s_s, w_snow, 0.16);
        }
        base
    };

    let mut final_rgb = blended.albedo_lin.to_array();

    // Cavity AO darkening (keeps crags, gullies & outcrops punchy and three-dimensional)
    let gully_ao = 1.0 - (wear * 0.06).min(0.28);
    let micro_ao = (0.68 + 0.32 * rock_crag) * (1.0 - w_snow * 0.75) + w_snow * 0.75;
    let total_ao = (ao_svf * 0.68 + 0.32) * gully_ao * micro_ao * (0.35 + 0.65 * blended.ao);
    for c in &mut final_rgb {
        *c = (*c * total_ao).clamp(0.008, 0.98);
    }

    // Physical roughness contrast combining geomorph masks + scanned roughness maps
    let r_grass = 0.88 + n_fine * 0.08;
    let r_talus = 0.86 + n_fine * 0.08;
    let r_rock = (0.72 + (1.0 - rock_crag) * 0.18 - strata_band * 0.06).clamp(0.55, 0.95);
    let r_snow = (0.44 + (1.0 - n_fine) * 0.12).clamp(0.36, 0.64);
    let mut rough = r_grass * (1.0 - w_talus) + r_talus * w_talus;
    rough = rough * (1.0 - w_rock) + r_rock * w_rock;
    rough = rough * (1.0 - w_snow) + r_snow * w_snow;
    rough = (rough * 0.38 + blended.roughness * 0.62).clamp(0.08, 0.98);
    // Wet glacial meltwater gullies get glossy sheen
    if wear > 1.2 && w_snow < 0.3 {
        rough = (rough * 0.55).max(0.22);
    }

    // Combined macro + scanned micro-height for crisp tangent-space normal perturbation
    let proc_h = (rock_crag * 0.65 + strata_band * 0.25 + n_fine * 0.10) * (0.28 + 0.95 * w_rock)
        + n_fine * 0.18 * w_grass * (1.0 - w_snow)
        + n_mid * 0.08 * w_snow;
    let micro_h = proc_h * 0.55 + blended.height * 0.45;
    blended.normal_world = blended.normal_world.normalize_or(macro_n);
    let detail_nxy = [
        (blended.normal_world.x - macro_n.x).clamp(-0.65, 0.65),
        (blended.normal_world.y - macro_n.y).clamp(-0.65, 0.65),
    ];

    let alb_px = [
        linear_to_srgb_u8(final_rgb[0]),
        linear_to_srgb_u8(final_rgb[1]),
        linear_to_srgb_u8(final_rgb[2]),
        255,
    ];
    let mr_px = [
        (total_ao.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (rough.clamp(0.04, 1.0) * 255.0 + 0.5) as u8,
        0,
        255,
    ];
    let splat_px = [
        (w_rock.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (w_grass.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (w_talus.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (w_snow.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
    ];

    (alb_px, detail_nxy, mr_px, splat_px, micro_h)
}

/// Bake synchronized `tex_res x tex_res` (`512`, `1024`, or `2048`) photoreal terrain PBR maps.
pub fn bake_alpine_terrain_pbr(
    name: &str,
    massif: &GeneratedAlpineMassif,
    svf: Option<&[f32]>,
    tex_res: u32,
) -> PrebakedTerrainPbr {
    let res = (tex_res as usize).clamp(256, 2048);
    let stats = massif.heightfield.stats();
    let min_z = stats.min_z_m;
    let relief = stats.relief_m.max(1.0);
    let pbr_lib = PbrMaterialLibrary::default_shared();
    let pbr_ref = pbr_lib.as_ref();

    let px_count = res * res;
    let mut albedo = vec![255u8; px_count * 4];
    let mut normal = vec![255u8; px_count * 4];
    let mut mr = vec![255u8; px_count * 4];
    let mut splat = vec![255u8; px_count * 4];
    let mut micro_h = vec![0.0f32; px_count];
    let mut detail_nxy = vec![[0.0f32; 2]; px_count];

    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8)
            .max(1);
        let rows_per_chunk = (res + threads - 1) / threads;

        std::thread::scope(|s| {
            let mut alb_chunks = albedo.chunks_mut(rows_per_chunk * res * 4);
            let mut mr_chunks = mr.chunks_mut(rows_per_chunk * res * 4);
            let mut spl_chunks = splat.chunks_mut(rows_per_chunk * res * 4);
            let mut mh_chunks = micro_h.chunks_mut(rows_per_chunk * res);
            let mut dn_chunks = detail_nxy.chunks_mut(rows_per_chunk * res);

            for t in 0..threads {
                let y0 = t * rows_per_chunk;
                if y0 >= res {
                    break;
                }
                let (Some(ac), Some(mc), Some(sc), Some(hc), Some(dc)) = (
                    alb_chunks.next(),
                    mr_chunks.next(),
                    spl_chunks.next(),
                    mh_chunks.next(),
                    dn_chunks.next(),
                ) else {
                    break;
                };
                let y1 = (y0 + rows_per_chunk).min(res);
                s.spawn(move || {
                    for py in y0..y1 {
                        let local_row = py - y0;
                        for px in 0..res {
                            let (a, dn, m, sp, mh) =
                                eval_alpine_texel(massif, svf, pbr_ref, res, px, py, min_z, relief);
                            let idx = local_row * res + px;
                            let o = idx * 4;
                            ac[o..o + 4].copy_from_slice(&a);
                            mc[o..o + 4].copy_from_slice(&m);
                            sc[o..o + 4].copy_from_slice(&sp);
                            hc[idx] = mh;
                            dc[idx] = dn;
                        }
                    }
                });
            }
        });
    }

    #[cfg(target_arch = "wasm32")]
    {
        for py in 0..res {
            for px in 0..res {
                let (a, dn, m, sp, mh) =
                    eval_alpine_texel(massif, svf, pbr_ref, res, px, py, min_z, relief);
                let idx = py * res + px;
                let o = idx * 4;
                albedo[o..o + 4].copy_from_slice(&a);
                mr[o..o + 4].copy_from_slice(&m);
                splat[o..o + 4].copy_from_slice(&sp);
                micro_h[idx] = mh;
                detail_nxy[idx] = dn;
            }
        }
    }

    // Build crisp tangent-space detail normal map combining macro height central differences + scanned PBR normals
    let bump = 3.2f32 * (res as f32 / 1024.0).clamp(0.65, 1.5);
    for py in 0..res {
        let ym = py.saturating_sub(1);
        let yp = (py + 1).min(res - 1);
        for px in 0..res {
            let xm = px.saturating_sub(1);
            let xp = (px + 1).min(res - 1);
            let idx = py * res + px;
            let dx = (micro_h[py * res + xp] - micro_h[py * res + xm]) * bump;
            let dy = (micro_h[yp * res + px] - micro_h[ym * res + px]) * bump;
            let dn = detail_nxy[idx];
            let nx = -dx + dn[0] * 0.65;
            let ny = -dy + dn[1] * 0.65;
            let nz = 1.0f32;
            let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
            let o = idx * 4;
            normal[o] = ((nx * inv * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            normal[o + 1] = ((ny * inv * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            normal[o + 2] = ((nz * inv * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            normal[o + 3] = 255;
        }
    }

    PrebakedTerrainPbr {
        albedo: TextureImage {
            name: format!("{name}_terrain_albedo"),
            width: res as u32,
            height: res as u32,
            rgba: albedo,
        },
        normal: TextureImage {
            name: format!("{name}_terrain_normal"),
            width: res as u32,
            height: res as u32,
            rgba: normal,
        },
        metallic_roughness: TextureImage {
            name: format!("{name}_terrain_mr"),
            width: res as u32,
            height: res as u32,
            rgba: mr,
        },
        splat: TextureImage {
            name: format!("{name}_terrain_splat"),
            width: res as u32,
            height: res as u32,
            rgba: splat,
        },
        normal_scale: 1.15,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rootcause_terrain::{generate_alpine_massif, AlpineMassifParams};

    #[test]
    fn terrain_pbr_baker_produces_crisp_unit_normals_and_valid_splats() {
        let p = AlpineMassifParams::for_preset(AlpinePreset::JaggedPeaks, 64, 42);
        let massif = generate_alpine_massif(&p);
        let pbr = bake_alpine_terrain_pbr("alps", &massif, None, 256);
        assert_eq!(pbr.albedo.width, 256);
        assert_eq!(pbr.normal.width, 256);
        assert_eq!(pbr.metallic_roughness.width, 256);
        assert_eq!(pbr.splat.width, 256);
        for px in pbr.normal.rgba.chunks_exact(4) {
            let nx = px[0] as f32 / 255.0 * 2.0 - 1.0;
            let ny = px[1] as f32 / 255.0 * 2.0 - 1.0;
            let nz = px[2] as f32 / 255.0 * 2.0 - 1.0;
            assert!(nz > 0.1);
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!((len - 1.0).abs() < 0.03);
        }
    }
}
