//! Sky-only lookdev: renders the physical sky, cloud layers and camera glare to a binary PPM.
//!
//! cargo run --release -p rootcause-atmo --example sky_lookdev -- preset=fair elev=14 az=200 out=sky.ppm
//!
//! Keys (all optional): `preset` `elev` `az` (sun, degrees), `pitch` (camera, default 14),
//! `yaw` (camera azimuth relative to the sun, default -25; positive turns left), `fov`
//! (horizontal, default 80), `w` `h` (default 480×270), `low` `mid` `high` (cloud covers),
//! `haze`, `wind` (surface wind, m/s), `t` (scene time, s), `ev` (exposure compensation, stops), `vig` (corner vignette, 0..1), `seed`, `out`. The ground below the horizon is flat dark grey. Rendering uses 4
//! threads; tonemapping matches the biome renderer (exposure, ACES fit, gamma 2.2).

use glam::Vec3;
use rootcause_atmo::{
    aces_filmic, apply_hdr_bloom, film_grain_delta, sky_edge_pixels, BloomParams, WeatherPreset,
    WorldWeather, DEFAULT_FILM_GRAIN, SKY_AA_OFFSETS,
};
use std::collections::HashMap;
use std::io::Write;

fn main() {
    let kv: HashMap<String, String> = std::env::args()
        .skip(1)
        .filter_map(|a| a.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
        .collect();
    let f = |k: &str, d: f32| kv.get(k).and_then(|v| v.parse().ok()).unwrap_or(d);
    let preset = WeatherPreset::parse(kv.get("preset").map(String::as_str).unwrap_or("fair")).expect("unknown preset");
    let out = kv.get("out").cloned().unwrap_or_else(|| "sky.ppm".into());

    let mut w = WorldWeather::from_preset(preset, f("seed", 42.0) as u64);
    w.sun_elev_deg = f("elev", 30.0);
    w.sun_az_deg = f("az", 200.0);
    w.cloud_cover = f("low", w.cloud_cover);
    w.mid_cloud_cover = f("mid", w.mid_cloud_cover);
    w.high_cloud_cover = f("high", w.high_cloud_cover);
    w.haze = f("haze", w.haze);
    w.wind_mps = f("wind", w.wind_mps);
    w.time_s = f("t", 0.0);
    w.refresh_physical_sky();
    w.exposure *= 2f32.powf(f("ev", 0.0));
    let lt = w.surface_lighting();
    eprintln!(
        "lighting: E_sun {:?}  E_sky(up) {:?}  E_sky(side, toward sun) {:?}  cloud T {:.2}",
        lt.sun_irradiance.to_array(),
        lt.sky_irradiance(Vec3::Z).to_array(),
        lt.sky_irradiance(Vec3::new(lt.sun_dir.x, lt.sun_dir.y, 0.0).normalize()).to_array(),
        lt.mean_cloud_transmittance
    );
    eprintln!(
        "exposure {:.3}  sun_vis {:.2}  sun_rgb {:?}  ambient {:?}  zenith {:?}",
        w.exposure,
        w.sun_visibility,
        w.sun_rgb,
        w.ambient_rgb,
        (w.evaluate_sky_radiance(Vec3::Z) / w.evaluate_sky_radiance(Vec3::Z).y).to_array()
    );

    let (width, height) = (f("w", 480.0) as usize, f("h", 270.0) as usize);
    let yaw = (w.sun_az_deg + f("yaw", -25.0)).to_radians();
    let p = f("pitch", 14.0).to_radians();
    let fwd = Vec3::new(yaw.cos() * p.cos(), yaw.sin() * p.cos(), p.sin());
    let right = fwd.cross(Vec3::Z).normalize();
    let up = right.cross(fwd);
    let tan_h = (f("fov", 80.0) * 0.5).to_radians().tan();
    let tan_v = tan_h * height as f32 / width as f32;
    let sky = w.sky();
    let vig = f("vig", 0.0);
    let bloom = f("bloom", BloomParams::default().strength);
    let grain = f("grain", DEFAULT_FILM_GRAIN);

    let ray = |x: f32, y: f32| {
        let nx = 2.0 * x / width as f32 - 1.0;
        let ny = 1.0 - 2.0 * y / height as f32;
        (fwd + right * (nx * tan_h) + up * (ny * tan_v)).normalize()
    };
    let radiance = |rd: Vec3| {
        if rd.z < 0.0 {
            Vec3::splat(0.02) + w.sun_glare(&sky, rd) * w.exposure
        } else {
            (w.sky_radiance_at(&sky, rd, true) + w.sun_glare(&sky, rd)) * w.exposure
        }
    };
    let display_luma = |l: Vec3| {
        let t = aces_filmic(l.to_array());
        (0.2126 * t[0] + 0.7152 * t[1] + 0.0722 * t[2]).powf(1.0 / 2.2)
    };
    let threads = 4;
    let rows = height.div_ceil(threads);

    // One sample per pixel, in linear light.
    let mut lin = vec![Vec3::ZERO; width * height];
    std::thread::scope(|sc| {
        for (ci, chunk) in lin.chunks_mut(rows * width).enumerate() {
            let (ray, radiance) = (&ray, &radiance);
            sc.spawn(move || {
                for (k, l) in chunk.iter_mut().enumerate() {
                    let i = ci * rows * width + k;
                    *l = radiance(ray((i % width) as f32 + 0.5, (i / width) as f32 + 0.5));
                }
            });
        }
    });
    // Supersample cloud silhouettes and other sharp sky detail (`aa=0` turns it off).
    if f("aa", 1.0) > 0.0 {
        let value: Vec<f32> = lin.iter().map(|&l| display_luma(l)).collect();
        let is_sky: Vec<bool> = (0..width * height)
            .map(|i| ray((i % width) as f32 + 0.5, (i / width) as f32 + 0.5).z >= 0.0)
            .collect();
        let picked = sky_edge_pixels(width, height, &value, &is_sky, f("aa_thresh", 0.12));
        let per = picked.len().div_ceil(threads).max(1);
        let results: Vec<Vec<(usize, Vec3)>> = std::thread::scope(|sc| {
            let handles: Vec<_> = picked
                .chunks(per)
                .map(|part| {
                    let (ray, radiance, lin) = (&ray, &radiance, &lin);
                    sc.spawn(move || {
                        part.iter()
                            .map(|&i| {
                                let (x, y) = ((i % width) as f32 + 0.5, (i / width) as f32 + 0.5);
                                let mut acc = lin[i];
                                for (ox, oy) in SKY_AA_OFFSETS {
                                    acc += radiance(ray(x + ox, y + oy));
                                }
                                (i, acc / 5.0)
                            })
                            .collect()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (i, l) in results.into_iter().flatten() {
            lin[i] = l;
        }
        eprintln!("aa: supersampled {} of {} pixels", picked.len(), width * height);
    }

    if bloom > 0.0 {
        apply_hdr_bloom(&mut lin, width, height, BloomParams { strength: bloom, ..BloomParams::default() });
    }

    let mut px = vec![0u8; width * height * 3];
    for (i, &l) in lin.iter().enumerate() {
        let (x, y) = (i % width, i / width);
        let nx = 2.0 * (x as f32 + 0.5) / width as f32 - 1.0;
        let ny = 1.0 - 2.0 * (y as f32 + 0.5) / height as f32;
        // Lens vignette: falls off with the squared radius, `vig` at the corners.
        let t = aces_filmic((l * (1.0 - vig * 0.5 * (nx * nx + ny * ny))).to_array());
        let g_rgb = [
            t[0].max(0.0).powf(1.0 / 2.2),
            t[1].max(0.0).powf(1.0 / 2.2),
            t[2].max(0.0).powf(1.0 / 2.2),
        ];
        let luma = 0.2126 * g_rgb[0] + 0.7152 * g_rgb[1] + 0.0722 * g_rgb[2];
        let g_off = film_grain_delta(x, y, luma, grain);
        for c in 0..3 {
            px[i * 3 + c] = ((g_rgb[c] + g_off).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }
    let mut file = std::fs::File::create(&out).expect("create output");
    write!(file, "P6\n{width} {height}\n255\n").unwrap();
    file.write_all(&px).unwrap();
}
