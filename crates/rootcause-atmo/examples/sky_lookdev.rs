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
use rootcause_atmo::{aces_filmic, WeatherPreset, WorldWeather};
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

    let mut px = vec![0u8; width * height * 3];
    let threads = 4;
    let rows = height.div_ceil(threads);
    std::thread::scope(|sc| {
        for (ci, chunk) in px.chunks_mut(rows * width * 3).enumerate() {
            let (w, sky) = (&w, &sky);
            sc.spawn(move || {
                for (ri, row) in chunk.chunks_mut(width * 3).enumerate() {
                    let y = ci * rows + ri;
                    let ny = 1.0 - 2.0 * (y as f32 + 0.5) / height as f32;
                    for x in 0..width {
                        let nx = 2.0 * (x as f32 + 0.5) / width as f32 - 1.0;
                        let rd = (fwd + right * (nx * tan_h) + up * (ny * tan_v)).normalize();
                        let l = if rd.z < 0.0 {
                            Vec3::splat(0.02) + w.sun_glare(sky, rd) * w.exposure
                        } else {
                            (w.evaluate_sky_radiance(rd) + w.sun_glare(sky, rd)) * w.exposure
                        };
                        // Lens vignette: falls off with the squared radius, `vig` at the corners.
                        let l = l * (1.0 - vig * 0.5 * (nx * nx + ny * ny));
                        let t = aces_filmic(l.to_array());
                        for c in 0..3 {
                            row[x * 3 + c] = (t[c].powf(1.0 / 2.2) * 255.0 + 0.5) as u8;
                        }
                    }
                }
            });
        }
    });
    let mut file = std::fs::File::create(&out).expect("create output");
    write!(file, "P6\n{width} {height}\n255\n").unwrap();
    file.write_all(&px).unwrap();
}
