//! Real-World DEM & Heightmap Ingestion (`import_heightmap`):
//! - Raw 16-bit unsigned little-endian `.r16` / `.raw` heightmaps (UE5 / Unity / World Machine / Gaea / QGIS)
//! - ESRI ASCII Grid (`.asc`) open GIS DEM format (USGS 3DEP / Copernicus / SwissALTI3D) with automatic
//!   `NODATA_value` neighbor-diffusion hole filling
//! - Built-in zero-dependency real-geography benchmark DEMs (`matterhorn`, `grand_canyon`) for WASM & offline testing

use crate::HeightField;
use glam::Vec3;
use rootcause_core::fbm3;

/// Load a raw 16-bit unsigned little-endian `.r16` / `.raw` heightmap buffer into a `HeightField`.
pub fn load_heightfield_r16(
    bytes: &[u8],
    width: usize,
    height: usize,
    cell_size_m: f32,
    min_z_m: f32,
    max_z_m: f32,
    seed: u64,
) -> Result<HeightField, String> {
    if width < 2 || height < 2 {
        return Err("r16 heightmap dimensions must be >= 2x2".to_string());
    }
    let expected = width * height * 2;
    if bytes.len() < expected {
        return Err(format!(
            "r16 buffer too small: got {} bytes, expected at least {} bytes for {}x{}",
            bytes.len(),
            expected,
            width,
            height
        ));
    }
    let mut hf = HeightField::new(width, height, cell_size_m, seed);
    let span = (max_z_m - min_z_m).max(1e-3);
    for i in 0..(width * height) {
        let u = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
        hf.elevations[i] = min_z_m + (u as f32 / 65535.0) * span;
    }
    Ok(hf)
}

/// Parse an ESRI ASCII Grid (`.asc`) DEM text file into a canonical Z-up meter `HeightField`.
/// Automatically fills any `NODATA_value` holes via iterative neighbor averaging.
pub fn load_heightfield_esri_asc(text: &str, seed: u64) -> Result<HeightField, String> {
    let mut ncols: Option<usize> = None;
    let mut nrows: Option<usize> = None;
    let mut xll: f32 = 0.0;
    let mut yll: f32 = 0.0;
    let mut cellsize: f32 = 1.0;
    let mut nodata: f32 = -9999.0;
    let mut values: Vec<f32> = Vec::new();

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(first) = parts.next() else {
            continue;
        };
        match first.to_ascii_lowercase().as_str() {
            "ncols" => {
                ncols = parts.next().and_then(|v| v.parse::<usize>().ok());
            }
            "nrows" => {
                nrows = parts.next().and_then(|v| v.parse::<usize>().ok());
            }
            "xllcorner" | "xllcenter" => {
                if let Some(v) = parts.next().and_then(|s| s.parse::<f32>().ok()) {
                    xll = v;
                }
            }
            "yllcorner" | "yllcenter" => {
                if let Some(v) = parts.next().and_then(|s| s.parse::<f32>().ok()) {
                    yll = v;
                }
            }
            "cellsize" => {
                if let Some(v) = parts.next().and_then(|s| s.parse::<f32>().ok()) {
                    cellsize = v.max(0.01);
                }
            }
            "nodata_value" => {
                if let Some(v) = parts.next().and_then(|s| s.parse::<f32>().ok()) {
                    nodata = v;
                }
            }
            _ => {
                // Elevation data row
                if let Ok(v) = first.parse::<f32>() {
                    values.push(v);
                }
                for tok in parts {
                    if let Ok(v) = tok.parse::<f32>() {
                        values.push(v);
                    }
                }
            }
        }
    }

    let w = ncols.ok_or_else(|| "ESRI .asc missing `ncols` header".to_string())?;
    let h = nrows.ok_or_else(|| "ESRI .asc missing `nrows` header".to_string())?;
    if w < 2 || h < 2 {
        return Err("ESRI .asc dimensions must be >= 2x2".to_string());
    }
    if values.len() < w * h {
        return Err(format!(
            "ESRI .asc expected {} elevation values, found {}",
            w * h,
            values.len()
        ));
    }

    // ESRI ASCII row 0 is the NORTHERNMOST row -> flip Y into canonical +Y North HeightField
    let mut hf = HeightField::new(w, h, cellsize, seed);
    hf.origin_xy = [xll, yll];
    let mut valid = vec![true; w * h];
    let mut sum_valid = 0.0f64;
    let mut cnt_valid = 0usize;

    for row in 0..h {
        let dst_y = h - 1 - row;
        for col in 0..w {
            let v = values[row * w + col];
            let di = dst_y * w + col;
            if !v.is_finite() || (v - nodata).abs() < 1e-3 {
                valid[di] = false;
                hf.elevations[di] = 0.0;
            } else {
                hf.elevations[di] = v;
                sum_valid += v as f64;
                cnt_valid += 1;
            }
        }
    }

    // Iterative neighbor fill for any NODATA holes
    let mean_z = if cnt_valid > 0 {
        (sum_valid / cnt_valid as f64) as f32
    } else {
        0.0
    };
    if cnt_valid < w * h {
        for _ in 0..16 {
            let mut changed = false;
            let prev_z = hf.elevations.clone();
            let prev_v = valid.clone();
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    if prev_v[i] {
                        continue;
                    }
                    let mut s = 0.0f32;
                    let mut c = 0usize;
                    for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                        let nx = x as isize + dx;
                        let ny = y as isize + dy;
                        if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                            let ni = ny as usize * w + nx as usize;
                            if prev_v[ni] {
                                s += prev_z[ni];
                                c += 1;
                            }
                        }
                    }
                    if c > 0 {
                        hf.elevations[i] = s / c as f32;
                        valid[i] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for i in 0..(w * h) {
            if !valid[i] {
                hf.elevations[i] = mean_z;
            }
        }
    }

    Ok(hf)
}

/// Generate a built-in real-geography-inspired benchmark DEM (`matterhorn` or `grand_canyon`)
/// so WASM and offline agent tests can exercise the full `import_heightmap(...)` pipeline.
pub fn synthesize_demo_dem(preset: &str, size: usize, cell_size_m: f32, seed: u64) -> HeightField {
    let n = size.clamp(16, 256);
    let cs = cell_size_m.clamp(1.0, 64.0);
    let mut hf = HeightField::new(n, n, cs, seed);
    let half = 0.5 * (n - 1) as f32 * cs;
    let is_canyon = preset.to_ascii_lowercase().contains("canyon");

    for y in 0..n {
        for x in 0..n {
            let [wx, wy] = hf.world_xy(x, y);
            let nx = wx / half.max(1.0);
            let ny = wy / half.max(1.0);
            let z = if is_canyon {
                // Stratified Colorado-Plateau canyon with meandering inner gorge & terraced benches
                let meander = (ny * 2.6).sin() * 0.24 + fbm3(Vec3::new(nx * 1.4, ny * 1.4, 2.0), 3, seed) * 0.14;
                let dist = (nx - meander).abs();
                let raw_wall = ((dist - 0.10) / 0.52).clamp(0.0, 1.0);
                // Stepped sedimentary terraces (Redwall / Coconino benches)
                let terraces = (raw_wall * 5.0).floor() / 5.0 * 0.35 + raw_wall * 0.65;
                let rim = 175.0 * terraces
                    + fbm3(Vec3::new(wx * 0.012, wy * 0.012, 4.1), 4, seed ^ 0xCA01) * 14.0;
                rim.max(0.0)
            } else {
                // Pyramidal Matterhorn-like glacial horn with 4 radiating sharp arêtes + cirques
                let r = (nx * nx + ny * ny).sqrt();
                let theta = ny.atan2(nx);
                let aretes = (theta * 2.0).cos().abs().powf(0.55); // 4 sharp radiating ridges
                let horn = (1.0 - (r * 0.92).clamp(0.0, 1.0)).powf(1.35) * (0.62 + 0.38 * aretes);
                let detail = fbm3(Vec3::new(wx * 0.016, wy * 0.016, 1.3), 4, seed ^ 0xA19E) * 18.0;
                (horn * 260.0 + detail + 18.0).max(0.0)
            };
            hf.set(x, y, z);
        }
    }
    hf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dem_r16_roundtrip_and_esri_asc_nodata_fill() {
        let src = synthesize_demo_dem("matterhorn", 32, 6.0, 42);
        let (r16, min_z, max_z, _) = src.encode_r16();
        let loaded = load_heightfield_r16(&r16, 32, 32, 6.0, min_z, max_z, 42).unwrap();
        let mut max_err = 0.0f32;
        for i in 0..src.elevations.len() {
            max_err = max_err.max((src.elevations[i] - loaded.elevations[i]).abs());
        }
        assert!(max_err < 0.02, "r16 roundtrip error too high: {max_err} m");

        let asc = "\
ncols 4
nrows 4
xllcorner 100.0
yllcorner 200.0
cellsize 10.0
NODATA_value -9999
10 20 30 40
12 -9999 32 42
14 24 34 44
16 26 36 46
";
        let hf_asc = load_heightfield_esri_asc(asc, 7).unwrap();
        assert_eq!(hf_asc.width, 4);
        assert_eq!(hf_asc.height, 4);
        assert_eq!(hf_asc.origin_xy, [100.0, 200.0]);
        // Row 1 col 1 in ESRI (top-down) maps to y = 2, x = 1 in canonical +Y North; filled cleanly from neighbors!
        let filled = hf_asc.get(1, 2);
        assert!((filled - 22.0).abs() < 0.5, "expected NODATA filled ~22.0, got {filled}");
    }
}
