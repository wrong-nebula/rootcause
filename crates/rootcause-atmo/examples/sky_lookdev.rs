//! Sky-only lookdev: renders the physical sky + cloud deck for one weather preset to a binary PPM.
//!
//! cargo run --release -p rootcause-atmo --example sky_lookdev -- fair 30 200 out.ppm [pitch_deg] [yaw_offset_deg]
//!
//! The camera sits at the viewer altitude, looks along the sun azimuth plus `yaw_offset_deg`
//! (default -25), pitched up by `pitch_deg` (default 14), 80° horizontal FOV, 480×270, 4 threads.
//! Tonemapping matches the biome renderer: exposure, then Narkowicz ACES, then gamma 2.2.

use glam::Vec3;
use rootcause_atmo::{WeatherPreset, WorldWeather};
use std::io::Write;

fn aces(x: f32) -> f32 {
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let preset = WeatherPreset::parse(args.get(1).map(String::as_str).unwrap_or("fair")).expect("unknown preset");
    let elev: f32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(30.0);
    let az: f32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(200.0);
    let out = args.get(4).cloned().unwrap_or_else(|| "sky.ppm".into());
    let pitch: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(14.0);
    let yaw_off: f32 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(-25.0);

    let mut w = WorldWeather::from_preset(preset, 42);
    w.sun_elev_deg = elev;
    w.sun_az_deg = az;
    w.refresh_physical_sky();
    eprintln!("exposure {:.3}  sun_rgb {:?}  horizon {:?}  ambient {:?}", w.exposure, w.sun_rgb, w.sky_horizon_rgb, w.ambient_rgb);

    let (width, height) = (480usize, 270usize);
    let yaw = (az + yaw_off).to_radians();
    let p = pitch.to_radians();
    let fwd = Vec3::new(yaw.cos() * p.cos(), yaw.sin() * p.cos(), p.sin());
    let right = fwd.cross(Vec3::Z).normalize();
    let up = right.cross(fwd);
    let tan_h = (40.0f32).to_radians().tan();
    let tan_v = tan_h * height as f32 / width as f32;

    let mut px = vec![0u8; width * height * 3];
    let threads = 4;
    let rows = height.div_ceil(threads);
    std::thread::scope(|sc| {
        for (ci, chunk) in px.chunks_mut(rows * width * 3).enumerate() {
            let w = &w;
            sc.spawn(move || {
                for (ri, row) in chunk.chunks_mut(width * 3).enumerate() {
                    let y = ci * rows + ri;
                    let ny = 1.0 - 2.0 * (y as f32 + 0.5) / height as f32;
                    for x in 0..width {
                        let nx = 2.0 * (x as f32 + 0.5) / width as f32 - 1.0;
                        let rd = (fwd + right * (nx * tan_h) + up * (ny * tan_v)).normalize();
                        let l = if rd.z < 0.0 {
                            Vec3::splat(0.02) // dark ground plane
                        } else {
                            w.evaluate_sky_radiance(rd) * w.exposure
                        };
                        for c in 0..3 {
                            row[x * 3 + c] = (aces(l[c]).powf(1.0 / 2.2) * 255.0 + 0.5) as u8;
                        }
                    }
                }
            });
        }
    });
    let mut f = std::fs::File::create(&out).expect("create output");
    write!(f, "P6\n{width} {height}\n255\n").unwrap();
    f.write_all(&px).unwrap();
}
