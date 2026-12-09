//! External `jolteon` CLI pipe adapter (zero-vendoring interop).
//!
//! Dynamically discovers the live `jolteon` binary (`JOLTEON_BIN`, `PATH`, or sibling
//! `../jolteon/target/release/jolteon`) and pipes in-memory `.glb` bytes over stdin so
//! Rootcause automatically benefits from every future `jolteon` release (new MetalRR banks,
//! OpenPBR updates, faster HW-BVH, and new `--strict` invariants) without recompiling.

use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JolteonRenderOptions {
    /// Engine mode: `"pt"` (Cycles-Lite), `"fast"` (EEVEE-Lite), or `"realtime"`.
    pub mode: String,
    /// Compute backend: `"auto"` (prefers Apple Metal 3 when enabled), `"gpu"`, or `"cpu"`.
    pub backend: String,
    /// Output resolution `WxH` (e.g. `"640x640"`, `"1024x1024"`).
    pub res: String,
    /// Path tracer samples per pixel (used in `pt` mode).
    pub spp: u32,
    /// Jolteon environment preset or `.hdr` path (`clear_day_sky`, `golden_hour_sky`, `arch_overcast`, `studio_soft`, etc.).
    pub env: String,
    /// Tone mapper (`agx`, `agx_punchy`, `pbr_neutral`, `aces`, `standard`).
    pub tone: String,
    /// Optional contact sheet mode (`None`, `Some("4view")`, `Some("turn6")`).
    pub sheet: Option<String>,
    /// Optional camera orbit azimuth / elevation degrees.
    pub az_deg: Option<f32>,
    pub el_deg: Option<f32>,
    /// Enforce Jolteon's 9-invariant mathematical render oracle (`--strict`).
    pub strict: bool,
    /// Optional linear OpenEXR 2.0 + Cryptomatte output path.
    pub exr_path: Option<PathBuf>,
    /// Arbitrary forward-compatible pass-through flags for future `jolteon` features.
    pub extra_args: Vec<String>,
}

impl Default for JolteonRenderOptions {
    fn default() -> Self {
        Self {
            mode: "pt".to_string(),
            backend: "auto".to_string(),
            res: "640x640".to_string(),
            spp: 16,
            env: "clear_day_sky".to_string(),
            tone: "agx".to_string(),
            sheet: None,
            az_deg: Some(36.0),
            el_deg: Some(20.0),
            strict: true,
            exr_path: None,
            extra_args: Vec::new(),
        }
    }
}

impl JolteonRenderOptions {
    /// Choose a physically appropriate default Jolteon lighting preset for a Rootcause asset species.
    pub fn for_species(species: &str, mode: &str) -> Self {
        let env = if species.starts_with("desert_")
            || species.contains("sandstone")
            || species.starts_with("world_13_desert")
        {
            "golden_hour_sky"
        } else if species.contains("snow")
            || species.contains("fjord")
            || species.contains("slate")
            || species.starts_with("world_11_tundra")
        {
            "arch_overcast"
        } else if species.starts_with("leaf_") {
            "studio_soft"
        } else {
            "clear_day_sky"
        };
        let (az, el, extra_args, tone) = if species.starts_with("world_") {
            // Full-scene biome world framing for Apple Metal 3 path tracing (`--lens 35 --fill 1.48`)
            let (az_w, el_w, env_rot) = if species.contains("desert") {
                (28.0, 14.0, "48")
            } else if species.contains("mangroves") || species.contains("flooded") {
                (18.0, 22.0, "30")
            } else if species.contains("conifer") || species.contains("taiga") || species.contains("montane") {
                (22.0, 16.0, "55")
            } else {
                (30.0, 19.0, "42")
            };
            (
                az_w,
                el_w,
                vec![
                    "--fill".to_string(),
                    "2.45".to_string(),
                    "--lens".to_string(),
                    "42".to_string(),
                    "--env-rot".to_string(),
                    env_rot.to_string(),
                ],
                "agx_punchy".to_string(),
            )
        } else if species.starts_with("terrain_alpine_") {
            // Monumental hero mountain framing: sky horizon visible behind peaks, tight hero fill,
            // side-raking alpine sunlight, AgX Punchy
            let (az_preset, el_preset) = if species.contains("jagged") {
                (16.0, 10.5)
            } else if species.contains("volcanic") {
                (28.0, 18.0)
            } else {
                (24.0, 20.0)
            };
            (
                az_preset,
                el_preset,
                vec![
                    "--fill".to_string(),
                    "1.55".to_string(),
                    "--lens".to_string(),
                    "38".to_string(),
                    "--env-rot".to_string(),
                    "62".to_string(),
                ],
                "agx_punchy".to_string(),
            )
        } else if species.starts_with("terrain_") || species.starts_with("desert_") || species.contains("snow") {
            (40.0, 32.0, Vec::new(), "agx".to_string())
        } else {
            (36.0, 18.0, Vec::new(), "agx".to_string())
        };
        Self {
            mode: mode.to_string(),
            env: env.to_string(),
            tone,
            az_deg: Some(az),
            el_deg: Some(el),
            extra_args,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JolteonRenderReport {
    pub jolteon_bin: String,
    pub mode: String,
    pub env: String,
    pub output_png: String,
    pub strict_passed: bool,
    pub exit_code: i32,
    pub telemetry: String,
}

/// Discover the live `jolteon` binary without vendoring:
/// 1. `JOLTEON_BIN` environment variable
/// 2. `jolteon` on `PATH`
/// 3. Sibling conductor workspace (`../jolteon/target/release/jolteon`, `../jolteon/target/debug/jolteon`)
pub fn discover_jolteon_bin() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("JOLTEON_BIN") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }

    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("jolteon");
            if cand.is_file() {
                return Some(cand);
            }
            let cand_exe = dir.join("jolteon.exe");
            if cand_exe.is_file() {
                return Some(cand_exe);
            }
        }
    }

    // Sibling repo candidates relative to CWD and relative to the rootcause executable
    let mut bases = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        bases.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            bases.push(p.to_path_buf());
            if let Some(gp) = p.parent() {
                bases.push(gp.to_path_buf());
                if let Some(ggp) = gp.parent() {
                    bases.push(ggp.to_path_buf());
                }
            }
        }
    }

    for base in bases {
        for rel in [
            "../jolteon/target/release/jolteon",
            "../../jolteon/target/release/jolteon",
            "../jolteon/target/debug/jolteon",
        ] {
            let cand = base.join(rel);
            if cand.is_file() {
                return Some(cand.canonicalize().unwrap_or(cand));
            }
        }
    }
    None
}

/// Pipe in-memory `.glb` bytes directly into `jolteon render - --format glb ... --out <out_png>`.
pub fn render_glb_with_jolteon(
    glb_bytes: &[u8],
    out_png: &Path,
    opts: &JolteonRenderOptions,
) -> Result<JolteonRenderReport, String> {
    let bin = discover_jolteon_bin().ok_or_else(|| {
        "jolteon binary not found — set JOLTEON_BIN, add `jolteon` to PATH, or build ../jolteon (`cargo build --release --features gpu --bin jolteon`)".to_string()
    })?;

    if let Some(parent) = out_png.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {e}"))?;
        }
    }

    let mut cmd = Command::new(&bin);
    cmd.args([
        "render",
        "-",
        "--format",
        "glb",
        "--mode",
        &opts.mode,
        "--backend",
        &opts.backend,
        "--res",
        &opts.res,
        "--spp",
        &opts.spp.to_string(),
        "--env",
        &opts.env,
        "--tone",
        &opts.tone,
        "--out",
    ])
    .arg(out_png);

    if let Some(sheet) = &opts.sheet {
        cmd.args(["--sheet", sheet]);
    }
    if let Some(az) = opts.az_deg {
        cmd.args(["--az", &format!("{az:.1}")]);
    }
    if let Some(el) = opts.el_deg {
        cmd.args(["--el", &format!("{el:.1}")]);
    }
    if opts.strict {
        cmd.arg("--strict");
    } else {
        cmd.arg("--no-strict");
    }
    if let Some(exr) = &opts.exr_path {
        cmd.arg("--exr").arg(exr);
    }
    for extra in &opts.extra_args {
        cmd.arg(extra);
    }

    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn jolteon ({}): {e}", bin.display()))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(glb_bytes)
            .map_err(|e| format!("failed piping GLB bytes into jolteon stdin: {e}"))?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| format!("waiting for jolteon failed: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    let telemetry = match (stdout.is_empty(), stderr.is_empty()) {
        (false, false) => format!("{stdout}\n{stderr}"),
        (false, true) => stdout,
        (true, false) => stderr,
        (true, true) => String::new(),
    };
    let code = output.status.code().unwrap_or(-1);
    let strict_passed = output.status.success() && !telemetry.contains("strict=FAIL");

    if !out_png.exists() {
        return Err(format!(
            "jolteon exited with code {code} without writing {}: {telemetry}",
            out_png.display()
        ));
    }

    Ok(JolteonRenderReport {
        jolteon_bin: bin.display().to_string(),
        mode: opts.mode.clone(),
        env: opts.env.clone(),
        output_png: out_png.display().to_string(),
        strict_passed,
        exit_code: code,
        telemetry,
    })
}

/// Build an inside-world `Jolteon-Pipe` (`.jolt`) script that imports a scaled biome `.glb` and
/// positions a physical eye-level (`street`) or aerial (`air`) camera inside the composed 3D world
/// for hardware-raytraced Apple Metal 3 path tracing via `jolteon eval`.
#[allow(clippy::too_many_arguments)]
pub fn build_biome_world_jolt_script(
    glb_path: &Path,
    world: &crate::GeneratedBiomeWorld,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    view: &str,
    opts: &JolteonRenderOptions,
) -> String {
    let (s_pos, s_tgt, s_fov, a_pos, a_tgt, a_fov) = crate::biome_world_eval_cameras(world);
    let (raw_pos, raw_tgt, fov) = if view.eq_ignore_ascii_case("air") {
        (a_pos, a_tgt, a_fov)
    } else {
        (s_pos, s_tgt, s_fov)
    };

    // Match the exact uniform studio-volume normalization applied by `jolteon_glb` (`48.0 / diag`)
    let ext = [
        aabb_max[0] - aabb_min[0],
        aabb_max[1] - aabb_min[1],
        aabb_max[2] - aabb_min[2],
    ];
    let diag = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt();
    let (cx, cy, min_z, sc) = if diag.is_finite() && diag > 80.0 {
        (
            0.5 * (aabb_min[0] + aabb_max[0]),
            0.5 * (aabb_min[1] + aabb_max[1]),
            aabb_min[2],
            48.0 / diag,
        )
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };

    let xform = |p: [f32; 3]| -> [f32; 3] {
        [
            (p[0] - cx) * sc,
            (p[1] - cy) * sc,
            (p[2] - min_z) * sc,
        ]
    };
    let mut cp = xform(raw_pos);
    let ct = xform(raw_tgt);
    // Lift street eye slightly so Metal 3 BVH ray origin clears triangle ground tolerance cleanly
    if !view.eq_ignore_ascii_case("air") {
        cp[2] += (0.85 * sc).max(0.04);
    }

    let (rw, rh) = opts
        .res
        .split_once('x')
        .and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?)))
        .unwrap_or((768, 480));
    let sun_el = world.weather.sun_elev_deg.clamp(8.0, 75.0);
    let sun_az = world.weather.sun_az_deg;
    let sun_pow = (world.weather.sun_strength * 5.2).clamp(0.8, 7.0);
    let sun_temp = if world.weather.sun_elev_deg < 24.0 { 4600 } else { 5800 };
    let env_name = match world.weather.preset {
        rootcause_atmo::WeatherPreset::Overcast
        | rootcause_atmo::WeatherPreset::FogWhiteout
        | rootcause_atmo::WeatherPreset::RainStorm => "arch_overcast",
        _ => opts.env.as_str(),
    };
    let glb_escaped = glb_path.display().to_string().replace('\\', "/").replace('"', "\\\"");
    let strict_s = if opts.strict { "true" } else { "false" };

    format!(
        "import(\"{glb_escaped}\", as=\"world\") | hero(false)\n\
         env(\"{env_name}\", sun_el={sun_el:.1}, sun_az={sun_az:.1})\n\
         sun_light(\"sun\", az={sun_az:.1}, el={sun_el:.1}, power={sun_pow:.2}, temp={sun_temp}, angle=0.53)\n\
         camera(fov={fov:.1}, pos=({:.4},{:.4},{:.4}), target=({:.4},{:.4},{:.4}))\n\
         render(engine=\"{}\", res=({rw},{rh}), spp={}, tone=\"{}\", denoise=\"atrous\", strict={strict_s})\n",
        cp[0], cp[1], cp[2], ct[0], ct[1], ct[2], opts.mode, opts.spp, opts.tone
    )
}

/// Pipe an in-memory `.glb` + generated inside-world `.jolt` camera scene into `jolteon eval`
/// for hardware-raytraced Apple Metal 3 eye-level (`street`) or aerial (`air`) path tracing!
pub fn render_jolt_scene_with_jolteon(
    glb_bytes: &[u8],
    world: &crate::GeneratedBiomeWorld,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    view: &str,
    out_png: &Path,
    opts: &JolteonRenderOptions,
) -> Result<JolteonRenderReport, String> {
    let bin = discover_jolteon_bin().ok_or_else(|| {
        "jolteon binary not found — set JOLTEON_BIN, add `jolteon` to PATH, or build ../jolteon".to_string()
    })?;
    if let Some(parent) = out_png.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {e}"))?;
        }
    }
    let tmp_glb = out_png.with_extension("tmp_jolteon_scene.glb");
    let tmp_jolt = out_png.with_extension("jolt");
    std::fs::write(&tmp_glb, glb_bytes).map_err(|e| format!("write temp glb: {e}"))?;
    // Jolteon resolves `import(...)` relative to the script's folder, and the
    // GLB sits beside the script: import it by file name, or a relative
    // `--out-dir` is applied twice (`out/x/out/x/...glb`).
    let glb_name = tmp_glb.file_name().map(Path::new).unwrap_or(&tmp_glb);
    let script = build_biome_world_jolt_script(glb_name, world, aabb_min, aabb_max, view, opts);
    std::fs::write(&tmp_jolt, &script).map_err(|e| format!("write temp jolt: {e}"))?;

    let mut cmd = Command::new(&bin);
    cmd.arg("eval")
        .arg(&tmp_jolt)
        .args(["--backend", &opts.backend, "--out"])
        .arg(out_png);
    if !opts.strict {
        cmd.arg("--no-strict");
    }

    let output = cmd
        .output()
        .map_err(|e| format!("failed to run jolteon eval ({}): {e}", bin.display()))?;
    let _ = std::fs::remove_file(&tmp_glb);
    let _ = std::fs::remove_file(&tmp_jolt);

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    let telemetry = match (stdout.is_empty(), stderr.is_empty()) {
        (false, false) => format!("{stdout}\n{stderr}"),
        (false, true) => stdout,
        (true, false) => stderr,
        (true, true) => String::new(),
    };
    let code = output.status.code().unwrap_or(-1);
    let strict_passed = output.status.success() && !telemetry.contains("strict=FAIL");

    if !out_png.exists() {
        return Err(format!(
            "jolteon eval exited with code {code} without writing {}: {telemetry}",
            out_png.display()
        ));
    }

    Ok(JolteonRenderReport {
        jolteon_bin: bin.display().to_string(),
        mode: format!("{}:{view}", opts.mode),
        env: opts.env.clone(),
        output_png: out_png.display().to_string(),
        strict_passed,
        exit_code: code,
        telemetry,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn species_defaults_pick_matching_sky_and_camera() {
        let dune = JolteonRenderOptions::for_species("desert_barchan", "pt");
        assert_eq!(dune.env, "golden_hour_sky");
        assert_eq!(dune.el_deg, Some(32.0));
        assert!(dune.strict);

        let fjord = JolteonRenderOptions::for_species("geo_fjord_overhang", "fast");
        assert_eq!(fjord.env, "arch_overcast");
        assert_eq!(fjord.mode, "fast");

        let pine = JolteonRenderOptions::for_species("scots_pine", "pt");
        assert_eq!(pine.env, "clear_day_sky");
        assert_eq!(pine.el_deg, Some(18.0));

        let leaf = JolteonRenderOptions::for_species("leaf_oak", "pt");
        assert_eq!(leaf.env, "studio_soft");
    }
}
