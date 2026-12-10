//! Export a Step-3 physical cloud lighting ground-truth dataset (`cloud_dataset.bin`)
//! for training the 512-MAC Grassi Neural Volumetric Cloud MLP (`13 -> 16 -> 16 -> 3`, SqReLU)
//! in Google Colab (`experiments/neural_clouds/train_grassi_mlp.ipynb`).
//!
//! Run:
//!   cargo run --release -p rootcause-atmo --example export_cloud_dataset -- \
//!     --samples 120000 --out experiments/neural_clouds/cloud_dataset.bin

use glam::Vec3;
use rootcause_atmo::{GeneratedNeuralClouds, NeuralCloudParams};
use rootcause_core::DeterministicRng;
use std::f32::consts::PI;
use std::fs;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut target_samples: usize = 120_000;
    let mut out_path = PathBuf::from("experiments/neural_clouds/cloud_dataset.bin");

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--samples" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    target_samples = v;
                }
                i += 2;
            }
            "--out" => {
                if let Some(p) = args.get(i + 1) {
                    out_path = PathBuf::from(p);
                }
                i += 2;
            }
            _ => i += 1,
        }
    }

    // Diverse physical cloud regimes: scattered fair cumulus, broken stratocumulus, dense decks,
    // low golden-hour sun through high noon.
    let coverages = [0.25f32, 0.42, 0.58, 0.74, 0.88];
    let sun_elevs = [8.0f32, 16.0, 28.0, 44.0, 64.0];
    let seeds = [7u64, 19, 42, 101];
    let total_configs = coverages.len() * sun_elevs.len() * seeds.len();
    let per_config = (target_samples / total_configs).max(64);

    let mut rng = DeterministicRng::new(0x5EED_C10D);
    let mut rows: Vec<[f32; 16]> = Vec::with_capacity(per_config * total_configs);

    for &cov in &coverages {
        for &elev in &sun_elevs {
            for &seed in &seeds {
                let az = rng.range_f32(0.0, 360.0);
                let clouds = GeneratedNeuralClouds::generate(&NeuralCloudParams {
                    coverage: cov,
                    sun_elev_deg: elev,
                    sun_azimuth_deg: az,
                    seed,
                });

                let mut collected = 0usize;
                let mut attempts = 0usize;
                let max_attempts = per_config * 24;
                while collected < per_config && attempts < max_attempts {
                    attempts += 1;
                    let uvw = Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32());
                    let d = clouds.sample_mip(uvw, 0);
                    // Keep occupied cloud voxels + 10% wispy boundary samples
                    if d < 0.015 && rng.next_f32() > 0.06 {
                        continue;
                    }

                    // Importance-sample view directions: 35% near forward silver-lining cone
                    // (`cos_t` in `[0.65, 1.0]`), 65% uniform over the upper hemisphere.
                    let view_dir = if rng.next_f32() < 0.35 {
                        let cos_a = rng.range_f32(0.65, 1.0);
                        let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
                        let phi = rng.range_f32(0.0, 2.0 * PI);
                        let ref_v = if clouds.sun_dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
                        let t1 = clouds.sun_dir.cross(ref_v).normalize();
                        let t2 = clouds.sun_dir.cross(t1).normalize();
                        (clouds.sun_dir * cos_a + (t1 * phi.cos() + t2 * phi.sin()) * sin_a)
                            .normalize()
                    } else {
                        let z = rng.range_f32(-0.2, 1.0);
                        let r = (1.0 - z * z).max(0.0).sqrt();
                        let phi = rng.range_f32(0.0, 2.0 * PI);
                        Vec3::new(r * phi.cos(), r * phi.sin(), z).normalize()
                    };

                    let x = clouds.descriptor_13(uvw, view_dir);
                    let y = clouds.eval_step3_ground_truth(uvw, view_dir);
                    let mut row = [0.0f32; 16];
                    row[..13].copy_from_slice(&x);
                    row[13..16].copy_from_slice(&y);
                    rows.push(row);
                    collected += 1;
                }
            }
        }
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("create dataset parent dir");
    }

    let n = rows.len() as u32;
    let mut bytes = Vec::with_capacity(16 + rows.len() * 64);
    bytes.extend_from_slice(b"RCCD");
    bytes.extend_from_slice(&1u32.to_le_bytes()); // version
    bytes.extend_from_slice(&n.to_le_bytes());
    bytes.extend_from_slice(&16u32.to_le_bytes()); // floats per row (13 inputs + 3 targets)
    for row in &rows {
        for v in row {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    fs::write(&out_path, &bytes).expect("write dataset bin");

    // Print dataset summary stats
    let mut mean_y = [0.0f64; 3];
    let mut max_y = [0.0f32; 3];
    for row in &rows {
        for c in 0..3 {
            mean_y[c] += row[13 + c] as f64;
            max_y[c] = max_y[c].max(row[13 + c]);
        }
    }
    let inv_n = 1.0 / rows.len().max(1) as f64;
    println!(
        "Exported {} samples ({:.2} MB) to {}\n  sun_multi_scatter: mean={:.4} max={:.4}\n  sky_ambient:       mean={:.4} max={:.4}\n  ground_bounce:     mean={:.4} max={:.4}",
        rows.len(),
        bytes.len() as f64 / (1024.0 * 1024.0),
        out_path.display(),
        mean_y[0] * inv_n,
        max_y[0],
        mean_y[1] * inv_n,
        max_y[1],
        mean_y[2] * inv_n,
        max_y[2],
    );
}
