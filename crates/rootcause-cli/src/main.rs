mod mcp;

use rootcause_core::{EngineTarget, ROOTCAUSE_PIPE_GBNF, ROOTCAUSE_PIPE_SPEC};
use rootcause_export::{
    bake_pivot_painter_2, discover_jolteon_bin, encode_rgba_png, export_flora_glb,
    export_flora_glb_animated, export_impostor_bundle, render_glb_with_jolteon,
    render_jolt_scene_with_jolteon, render_manifest_json, render_quad_studio_png,
    render_wind_contact_sheet_png, GlbMetadata, JolteonRenderOptions, RootcauseSession,
    SMART_IMPOSTOR_GLSL, SMART_IMPOSTOR_HLSL, SMART_IMPOSTOR_MSL, SMART_IMPOSTOR_WGSL,
};
use rootcause_flora::{
    generate_flora, generate_leaf3d, DualViewBlueprint, ForestStratum, LeafMargin, LeafMode,
    LeafPreset, OrthoMask, Season, SpeciesPreset, SuperformulaParams, TreeParams,
};
use rootcause_impostor::{ImpostorBakeConfig, ImpostorProxyKind};
use rootcause_physics::{
    build_biomech_rig, build_skin_rig, deform_mesh_for_frame, generate_habel_wind_texture,
    lint_skeleton, sample_contact_sheet_indices, simulate_quigley_wind, verify_static_equilibrium,
    SkinRig, WindParams,
};
use rootcause_terrain::{
    generate_world_tile, measure_tile_seam_error_m, GeomorphSuite, WorldTileParams,
};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

const SPEC_SUMMARY: &str = "\
Rootcause v0.1.0 — Headless Pure-Rust Procedural Nature & World Engine (flora + wind + impostors + terra + geo + eco + atmo + world stack)
Canonical frame: meters, right-handed Z-up (+X East, +Y North, +Z Up)
Tree catalog: run rootcause species for additional species names and their sources
Original presets: scots_pine | european_beech | banana | coastal_redwood | silver_birch | japanese_maple | weeping_willow | live_oak | american_elm | norway_spruce | european_larch | southern_magnolia | fern | alpine_shrub | tussock_grass
Leaves:  beech | oak | maple | birch | tropical
Targets: three_js | godot4 | unity | unreal5

CLI commands:
  rootcause species                                    Print the research catalog with species profiles and sources
  rootcause spec                                       Print compact engine & Rootcause-Pipe DSL spec
  rootcause gbnf                                       Print Rootcause-Pipe GBNF grammar for constrained decoding
  rootcause eval     <-e script | file.rcp> [options]  Evaluate Rootcause-Pipe script (+ optional --out glb,quad_png,...)
  rootcause jolteon  <-e script | file.rcp | --which>  Pipe GLB into external conductor/jolteon path tracer (no vendoring)
  rootcause init-kit <godot4|unity|unreal5|threejs|blender> [--out-dir] Scaffold drop-in game engine importer, sky & Tangram 6+1 shader kit
  rootcause batch    [--tiles NxM] [--jobs J] [--out-dir] Parallel multi-core streaming world-tile baker + seam audit
  rootcause mcp                                        Run 4-tool stdio MCP server (eval, inspect, tx, export)
  rootcause generate <species> [options]               Export .glb, 4-view _quad.png, _rig.json, manifest
  rootcause wind     <species> [options]               Run Quigley gust sim -> animated .glb, PP2 2xEXR, 8-frame sheet
  rootcause bake     <species> [options]               Bake hemi-octahedral impostor atlases, proxy .glb, shader & audit
  rootcause render   <species> [options] --out <png>   Render zero-GPU 4-view studio PNG preview
  rootcause inspect  <species> [options]               Print JSON geometry, manifold, biomech, IoU & lint audit
  rootcause lint     <species> [options]               Run deterministic lint (0 tokens when clean)
  rootcause population <species|--all> [options]       Grow --seeds N (100) individuals; fail traits where >5% disagree with the profile (0 tokens when clean, --report for full JSON)
  rootcause leaf     <preset>  [options]               Generate hero 3D Superformula leaf + 2D veins (.glb + quad PNG)
  rootcause manifest-demo                              Print example rootcause_manifest.json
";

struct CliOpts {
    params: TreeParams,
    target: EngineTarget,
    out_dir: PathBuf,
    out_file: Option<PathBuf>,
    size_px: u32,
    name_override: Option<String>,
    min_safety: f32,
    wind_mean_mps: f32,
    wind_gust_mps: f32,
    wind_duration_s: f32,
    impostor_grid_side: u32,
    impostor_cell_px: u32,
    impostor_proxy: ImpostorProxyKind,
}

fn parse_species_opts(args: &[String]) -> Result<CliOpts, String> {
    let species_str = args
        .first()
        .ok_or_else(|| "missing <species> (for example european_beech or white_oak); see rootcause species".to_string())?;
    let species = SpeciesPreset::parse(species_str)
        .ok_or_else(|| format!("unknown species `{species_str}` — see --help and rootcause species"))?;

    let mut params = TreeParams::preset(species, 42);
    let mut target = EngineTarget::ThreeJs;
    let mut out_dir = PathBuf::from("out");
    let mut out_file = None;
    let mut size_px = 1024u32;
    let mut name_override = None;
    let mut min_safety = 4.0f32;
    let mut wind_mean_mps = 6.5f32;
    let mut wind_gust_mps = 14.0f32;
    let mut wind_duration_s = 4.0f32;
    let mut impostor_grid_side = 8u32;
    let mut impostor_cell_px = 96u32;
    let mut impostor_proxy = ImpostorProxyKind::Strips8;
    let mut blueprint_demo = false;
    let mut bp_front_path: Option<PathBuf> = None;
    let mut bp_top_path: Option<PathBuf> = None;

    let mut i = 1usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: usize| -> Result<&str, String> {
            args.get(idx + 1)
                .map(|s| s.as_str())
                .ok_or_else(|| format!("missing value for `{flag}`"))
        };
        match flag {
            "--seed" => {
                params.seed = next_val(i)?
                    .parse::<u64>()
                    .map_err(|_| "invalid --seed u64".to_string())?;
                i += 2;
            }
            "--age" => {
                params.age = next_val(i)?
                    .parse::<f32>()
                    .map_err(|_| "invalid --age f32".to_string())?
                    .clamp(0.05, 1.0);
                i += 2;
            }
            "--season" => {
                let v = next_val(i)?;
                params.season = Season::parse(v)
                    .ok_or_else(|| format!("unknown --season `{v}`"))?;
                i += 2;
            }
            "--stratum" => {
                let v = next_val(i)?;
                params.stratum = ForestStratum::parse(v)
                    .ok_or_else(|| format!("unknown --stratum `{v}`"))?;
                i += 2;
            }
            "--leaves" => {
                let v = next_val(i)?;
                params.leaf_mode = LeafMode::parse(v)
                    .ok_or_else(|| format!("unknown --leaves `{v}` — use spray_card or leaf3d"))?;
                i += 2;
            }
            "--blueprint-demo" => {
                blueprint_demo = true;
                i += 1;
            }
            "--blueprint-front" => {
                bp_front_path = Some(PathBuf::from(next_val(i)?));
                i += 2;
            }
            "--blueprint-top" => {
                bp_top_path = Some(PathBuf::from(next_val(i)?));
                i += 2;
            }
            "--height" => {
                let h = next_val(i)?
                    .parse::<f32>()
                    .map_err(|_| "invalid --height f32".to_string())?;
                params.height_m = Some(h.max(0.4));
                i += 2;
            }
            "--target" => {
                let v = next_val(i)?;
                target = EngineTarget::parse(v)
                    .ok_or_else(|| format!("unknown --target `{v}`"))?;
                i += 2;
            }
            "--size" => {
                size_px = next_val(i)?
                    .parse::<u32>()
                    .map_err(|_| "invalid --size u32".to_string())?;
                i += 2;
            }
            "--out-dir" => {
                out_dir = PathBuf::from(next_val(i)?);
                i += 2;
            }
            "--out" => {
                out_file = Some(PathBuf::from(next_val(i)?));
                i += 2;
            }
            "--name" => {
                name_override = Some(next_val(i)?.to_string());
                i += 2;
            }
            "--min-safety" => {
                min_safety = next_val(i)?
                    .parse::<f32>()
                    .map_err(|_| "invalid --min-safety f32".to_string())?;
                i += 2;
            }
            "--mean" => {
                wind_mean_mps = next_val(i)?
                    .parse::<f32>()
                    .map_err(|_| "invalid --mean f32".to_string())?;
                i += 2;
            }
            "--gust" => {
                wind_gust_mps = next_val(i)?
                    .parse::<f32>()
                    .map_err(|_| "invalid --gust f32".to_string())?;
                i += 2;
            }
            "--duration" => {
                wind_duration_s = next_val(i)?
                    .parse::<f32>()
                    .map_err(|_| "invalid --duration f32".to_string())?;
                i += 2;
            }
            "--views" => {
                let v = next_val(i)?
                    .parse::<u32>()
                    .map_err(|_| "invalid --views u32 (use 64 or 144)".to_string())?;
                impostor_grid_side = ((v as f32).sqrt().round() as u32).clamp(4, 16);
                i += 2;
            }
            "--cell-px" => {
                impostor_cell_px = next_val(i)?
                    .parse::<u32>()
                    .map_err(|_| "invalid --cell-px u32".to_string())?;
                i += 2;
            }
            "--proxy" => {
                let v = next_val(i)?;
                impostor_proxy = ImpostorProxyKind::parse(v)
                    .ok_or_else(|| format!("unknown --proxy `{v}` — use quad, strips8, radial_star, or convex_hull"))?;
                i += 2;
            }
            other => return Err(format!("unknown option `{other}`")),
        }
    }

    if let Some(front_p) = bp_front_path {
        let front_svg = fs::read_to_string(&front_p)
            .map_err(|e| format!("failed reading --blueprint-front: {e}"))?;
        let front = OrthoMask::from_svg(&front_svg, 96, 96)?;
        let top = if let Some(top_p) = bp_top_path {
            let top_svg = fs::read_to_string(&top_p)
                .map_err(|e| format!("failed reading --blueprint-top: {e}"))?;
            Some(OrthoMask::from_svg(&top_svg, 96, 96)?)
        } else {
            None
        };
        let h = params.height_m.unwrap_or(14.0);
        let hw = h * 0.44;
        params.dual_view = Some(DualViewBlueprint {
            name: front_p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("svg_blueprint")
                .to_string(),
            bounds_min: glam::Vec3::new(-hw, -hw, 0.0),
            bounds_max: glam::Vec3::new(hw, hw, h),
            front,
            top,
        });
    } else if blueprint_demo {
        let h = params.height_m.unwrap_or(14.0);
        params.dual_view = Some(DualViewBlueprint::scots_pine_benchmark(h));
    }

    Ok(CliOpts {
        params,
        target,
        out_dir,
        out_file,
        size_px,
        name_override,
        min_safety,
        wind_mean_mps,
        wind_gust_mps,
        wind_duration_s,
        impostor_grid_side,
        impostor_cell_px,
        impostor_proxy,
    })
}

fn asset_stem(opts: &CliOpts) -> String {
    if let Some(n) = &opts.name_override {
        return n.clone();
    }
    opts.params.species.slug().to_string()
}

fn footer_tag(opts: &CliOpts, tris: usize, nm: usize, clean: bool) -> String {
    format!(
        "{} SEED={} AGE={:.2} TRIS={} NM={} {}",
        opts.params.species.slug().to_ascii_uppercase(),
        opts.params.seed,
        opts.params.age,
        tris,
        nm,
        if clean { "LINT=OK" } else { "LINT=WARN" }
    )
}

fn run_leaf_cmd(args: &[String]) {
    let preset_str = match args.first() {
        Some(s) => s.as_str(),
        None => {
            eprintln!("error: missing <preset> (beech | oak | maple | birch | tropical)");
            std::process::exit(2);
        }
    };
    let preset = match LeafPreset::parse(preset_str) {
        Some(p) => p,
        None => {
            eprintln!("error: unknown leaf preset `{preset_str}`");
            std::process::exit(2);
        }
    };

    let mut params = SuperformulaParams::preset(preset);
    let mut seed = 42u64;
    let mut out_dir = PathBuf::from("out");
    let mut size_px = 1024u32;
    let mut name_override: Option<String> = None;

    let mut i = 1usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let val = args.get(i + 1).map(|s| s.as_str());
        match (flag, val) {
            ("--seed", Some(v)) => {
                seed = v.parse().unwrap_or(42);
                i += 2;
            }
            ("--margin", Some(v)) => {
                if let Some(m) = LeafMargin::parse(v) {
                    params.margin = m;
                } else {
                    eprintln!("error: unknown --margin `{v}`");
                    std::process::exit(2);
                }
                i += 2;
            }
            ("--size", Some(v)) => {
                size_px = v.parse().unwrap_or(1024);
                i += 2;
            }
            ("--out-dir", Some(v)) => {
                out_dir = PathBuf::from(v);
                i += 2;
            }
            ("--name", Some(v)) => {
                name_override = Some(v.to_string());
                i += 2;
            }
            _ => {
                eprintln!("error: unknown or incomplete option `{flag}`");
                std::process::exit(2);
            }
        }
    }

    let stem = name_override.unwrap_or_else(|| format!("leaf_{}", preset.slug()));
    let leaf = generate_leaf3d(&params, seed);
    fs::create_dir_all(&out_dir).expect("create out dir");

    let empty_skin = SkinRig {
        joints: Vec::new(),
        segment_to_joint: Vec::new(),
    };
    let meta = GlbMetadata {
        name: stem.clone(),
        species: format!("leaf_{}", preset.slug()),
        seed,
        age: 1.0,
        season: "summer".to_string(),
        lint_clean: true,
        pbr_tex_res: 0,
    };
    let glb_bytes = export_flora_glb(&leaf.mesh, &empty_skin, None, &meta);
    let png_bytes = render_quad_studio_png(
        &leaf.mesh,
        &format!(
            "LEAF3D {} MARGIN={:?} VEINS={} TRIS={}",
            preset.slug().to_ascii_uppercase(),
            params.margin,
            leaf.venation.segments.len(),
            leaf.mesh.total_triangles()
        ),
        size_px,
    );

    let glb_path = out_dir.join(format!("{stem}.glb"));
    let png_path = out_dir.join(format!("{stem}_quad.png"));
    fs::write(&glb_path, &glb_bytes).expect("write leaf glb");
    fs::write(&png_path, &png_bytes).expect("write leaf png");

    let summary = json!({
        "asset": stem,
        "preset": preset.slug(),
        "margin": params.margin,
        "seed": seed,
        "auxins": leaf.venation.auxin_count,
        "vein_segments": leaf.venation.segments.len(),
        "vertices": leaf.mesh.total_vertices(),
        "triangles": leaf.mesh.total_triangles(),
        "glb_bytes": glb_bytes.len(),
        "png_bytes": png_bytes.len(),
        "outputs": {
            "glb": glb_path,
            "quad_png": png_path
        }
    });
    println!("{}", serde_json::to_string_pretty(&summary).unwrap());
}

fn run_population_cmd(args: &[String]) {
    use rootcause_flora::population::{check_population_with, Observation, PopulationConfig};
    let mut config = PopulationConfig::default();
    let mut species: Vec<SpeciesPreset> = Vec::new();
    let mut min_safety = 4.0f32;
    let mut full_report = false;
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let value = args.get(i + 1).map(|s| s.as_str());
        let parsed = |what: &str| -> f64 {
            value.and_then(|v| v.parse::<f64>().ok()).unwrap_or_else(|| {
                eprintln!("error: `{flag}` needs a numeric {what}");
                std::process::exit(2);
            })
        };
        match flag {
            "--all" => {
                species = SpeciesPreset::all();
                i += 1;
                continue;
            }
            "--report" => {
                full_report = true;
                i += 1;
                continue;
            }
            "--seeds" => config.individuals = (parsed("count") as usize).max(1),
            "--first-seed" => config.first_seed = parsed("seed") as u64,
            "--age" => config.age = (parsed("age") as f32).clamp(0.05, 1.0),
            "--max-disagree" => config.max_disagree_fraction = (parsed("fraction") as f32).clamp(0., 1.),
            "--height-tol" => config.height_tolerance = (parsed("fraction") as f32).max(0.),
            "--spread-tol" => config.spread_tolerance = (parsed("fraction") as f32).max(0.),
            "--threads" => config.threads = parsed("count") as usize,
            "--min-safety" => min_safety = parsed("margin") as f32,
            slug if !slug.starts_with("--") => {
                let Some(s) = SpeciesPreset::parse(slug) else {
                    eprintln!("error: unknown species `{slug}` — see rootcause species");
                    std::process::exit(2);
                };
                species.push(s);
                i += 1;
                continue;
            }
            _ => {
                eprintln!("error: unknown option `{flag}`");
                std::process::exit(2);
            }
        }
        i += 2;
    }
    if species.is_empty() {
        eprintln!("usage: rootcause population <species...|--all> [--seeds 100] [--first-seed 1] [--age 1.0] [--max-disagree 0.05] [--height-tol 0.25] [--spread-tol 0.30] [--min-safety 4.0] [--threads N] [--report]");
        std::process::exit(2);
    }

    let structural = |flora: &rootcause_flora::GeneratedFlora| {
        let issues = lint_skeleton("population", &flora.skeleton, min_safety);
        vec![Observation::new(
            "structural_lint_issues",
            format!("invariant: lint_skeleton clean (buckling margin {min_safety}, grounded, connected)"),
            None,
            Some(0.),
            issues.len() as f32,
        )]
    };
    let started = Instant::now();
    let mut reports = Vec::new();
    let mut failed = 0usize;
    for s in &species {
        let report = check_population_with(*s, &config, structural);
        if !report.pass {
            failed += 1;
        }
        eprintln!(
            "{:28} {} ({} seeds)",
            report.species,
            if report.pass { "ok" } else { "FAIL" },
            report.individuals
        );
        reports.push(report);
    }
    eprintln!(
        "{}/{} species consistent in {:.1}s",
        species.len() - failed,
        species.len(),
        started.elapsed().as_secs_f32()
    );
    if full_report {
        println!("{}", serde_json::to_string_pretty(&json!({ "config": config, "species": reports })).unwrap());
    } else if failed > 0 {
        let failing: Vec<_> = reports
            .iter()
            .filter(|r| !r.pass)
            .map(|r| json!({ "species": r.species, "individuals": r.individuals, "failing": r.failing().collect::<Vec<_>>() }))
            .collect();
        println!("{}", serde_json::to_string_pretty(&failing).unwrap());
    }
    if failed > 0 {
        std::process::exit(1);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("spec");

    match cmd {
        "species" => println!("{}", serde_json::to_string_pretty(rootcause_flora::growth::catalog::profiles()).unwrap()),
        "spec" => {
            print!("{SPEC_SUMMARY}\n{ROOTCAUSE_PIPE_SPEC}");
        }
        "gbnf" => print!("{ROOTCAUSE_PIPE_GBNF}"),
        "mcp" => mcp::run_stdio_mcp_server(),
        "eval" => {
            let mut script_opt: Option<String> = None;
            let mut out_dir = PathBuf::from("out");
            let mut out_formats: Vec<String> = Vec::new();
            let mut target_override: Option<EngineTarget> = None;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "-e" | "--expr" => {
                        script_opt = args.get(i + 1).cloned();
                        i += 2;
                    }
                    "--out-dir" => {
                        if let Some(d) = args.get(i + 1) {
                            out_dir = PathBuf::from(d);
                        }
                        i += 2;
                    }
                    "--out" => {
                        if let Some(f) = args.get(i + 1) {
                            out_formats.extend(f.split(',').filter(|s| !s.is_empty()).map(|s| s.to_string()));
                        }
                        i += 2;
                    }
                    "--target" => {
                        if let Some(t) = args.get(i + 1) {
                            match EngineTarget::parse(t) {
                                Some(parsed) => target_override = Some(parsed),
                                None => {
                                    eprintln!("error: unknown --target `{t}`");
                                    std::process::exit(2);
                                }
                            }
                        }
                        i += 2;
                    }
                    path => {
                        match fs::read_to_string(path) {
                            Ok(s) => script_opt = Some(s),
                            Err(e) => {
                                eprintln!("error reading `{path}`: {e}");
                                std::process::exit(2);
                            }
                        }
                        i += 1;
                    }
                }
            }
            let script = match script_opt {
                Some(s) => s,
                None => {
                    eprintln!("usage: rootcause eval <-e \"script\" | file.rcp> [--target unreal5|godot4|three_js|unity] [--out glb,quad_png,sky,...] [--out-dir ./out]");
                    std::process::exit(2);
                }
            };
            let mut session = RootcauseSession::new();
            match session.eval_script(&script) {
                Ok(mut report) => {
                    let effective_target = target_override.unwrap_or(report.target);
                    report.target = effective_target;
                    if !out_formats.is_empty() {
                        let want_manifest = out_formats.iter().any(|f| f == "manifest");
                        let per_asset_formats: Vec<String> = out_formats
                            .iter()
                            .filter(|f| f.as_str() != "manifest")
                            .cloned()
                            .collect();
                        let mut files = Vec::new();
                        for item in &report.changed {
                            if !per_asset_formats.is_empty() {
                                match session.export_asset_to_dir(&item.name, &out_dir, Some(effective_target), &per_asset_formats) {
                                    Ok(f) => files.extend(f),
                                    Err(e) => {
                                        eprintln!("export error: {e}");
                                        std::process::exit(1);
                                    }
                                }
                            }
                        }
                        if want_manifest {
                            if let Err(e) = fs::create_dir_all(&out_dir) {
                                eprintln!("export error creating out_dir: {e}");
                                std::process::exit(1);
                            }
                            let mut unique_names: Vec<String> = Vec::new();
                            for p in &files {
                                if let Some(fname) = std::path::Path::new(p)
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                {
                                    if !unique_names.iter().any(|u| u == fname) {
                                        unique_names.push(fname.to_string());
                                    }
                                }
                            }
                            let manifest_path = out_dir.join("rootcause_manifest.json");
                            let manifest_json = render_manifest_json(
                                report.seed,
                                report.target,
                                unique_names,
                            );
                            if let Err(e) = fs::write(&manifest_path, manifest_json) {
                                eprintln!("export error writing manifest: {e}");
                                std::process::exit(1);
                            }
                            files.push(manifest_path.display().to_string());
                        }
                        report.exported_files = files;
                    }
                    println!("{}", serde_json::to_string_pretty(&report).unwrap());
                }
                Err(e) => {
                    eprintln!("eval error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "jolteon" => {
            let mut script_opt: Option<String> = None;
            let mut out_dir = PathBuf::from("out");
            let mut mode = "pt".to_string();
            let mut backend = "auto".to_string();
            let mut res = "640x640".to_string();
            let mut spp = 16u32;
            let mut env_override: Option<String> = None;
            let mut tone = "agx".to_string();
            let mut sheet: Option<String> = None;
            let mut view_override: Option<String> = None;
            let mut strict = true;
            let mut extra_args: Vec<String> = Vec::new();
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--" => {
                        extra_args.extend(args[i + 1..].iter().cloned());
                        break;
                    }
                    "-e" | "--expr" => {
                        script_opt = args.get(i + 1).cloned();
                        i += 2;
                    }
                    "--out-dir" => {
                        if let Some(d) = args.get(i + 1) {
                            out_dir = PathBuf::from(d);
                        }
                        i += 2;
                    }
                    "--mode" => {
                        if let Some(m) = args.get(i + 1) {
                            mode = m.clone();
                        }
                        i += 2;
                    }
                    "--backend" => {
                        if let Some(b) = args.get(i + 1) {
                            backend = b.clone();
                        }
                        i += 2;
                    }
                    "--res" => {
                        if let Some(r) = args.get(i + 1) {
                            res = r.clone();
                        }
                        i += 2;
                    }
                    "--spp" => {
                        if let Some(s) = args.get(i + 1).and_then(|v| v.parse().ok()) {
                            spp = s;
                        }
                        i += 2;
                    }
                    "--env" => {
                        env_override = args.get(i + 1).cloned();
                        i += 2;
                    }
                    "--tone" => {
                        if let Some(t) = args.get(i + 1) {
                            tone = t.clone();
                        }
                        i += 2;
                    }
                    "--sheet" => {
                        sheet = args.get(i + 1).cloned();
                        i += 2;
                    }
                    "--view" => {
                        view_override = args.get(i + 1).cloned();
                        i += 2;
                    }
                    "--no-strict" => {
                        strict = false;
                        i += 1;
                    }
                    "--which" => {
                        match discover_jolteon_bin() {
                            Some(p) => println!("{}", p.display()),
                            None => {
                                eprintln!("jolteon binary not found (set JOLTEON_BIN or build ../jolteon)");
                                std::process::exit(1);
                            }
                        }
                        return;
                    }
                    path => {
                        match fs::read_to_string(path) {
                            Ok(s) => script_opt = Some(s),
                            Err(e) => {
                                eprintln!("error reading `{path}`: {e}");
                                std::process::exit(2);
                            }
                        }
                        i += 1;
                    }
                }
            }
            let script = match script_opt {
                Some(s) => s,
                None => {
                    eprintln!("usage: rootcause jolteon <-e \"script\" | file.rcp | --which> [--mode pt|fast|realtime] [--backend auto|cpu|gpu] [--res 640x640] [--spp 16] [--env preset] [--sheet 4view|turn6] [--out-dir ./out] [-- <extra jolteon args>]");
                    std::process::exit(2);
                }
            };
            let mut session = RootcauseSession::new();
            let eval_rep = match session.eval_script(&script) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("eval error: {e}");
                    std::process::exit(1);
                }
            };
            let mut reports = Vec::new();
            for item in &eval_rep.changed {
                if item.triangles == 0 {
                    continue;
                }
                let mut opts = JolteonRenderOptions::for_species(&item.species, &mode);
                opts.backend = backend.clone();
                opts.res = res.clone();
                opts.spp = spp;
                opts.tone = tone.clone();
                opts.sheet = sheet.clone();
                opts.strict = strict;
                opts.extra_args.extend(extra_args.clone());
                if let Some(e) = &env_override {
                    opts.env = e.clone();
                }
                let glb = match session.export_asset_bytes(&item.name, "jolteon_glb", None) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("glb export error for `{}`: {e}", item.name);
                        std::process::exit(1);
                    }
                };
                let out_png = if let Some(ref view) = view_override {
                    out_dir.join(format!("{}_jolteon_{}.png", item.name, view))
                } else {
                    out_dir.join(format!("{}_jolteon_{}.png", item.name, mode))
                };
                let render_res = if let Some(ref view) = view_override {
                    if let Some(rec) = session.get_asset(&item.name) {
                        if let Some(bw) = rec.atmo.as_ref().and_then(|a| a.biome_world.as_deref()) {
                            let aabb = rec.mesh.aabb();
                            render_jolt_scene_with_jolteon(
                                &glb,
                                bw,
                                aabb.min.to_array(),
                                aabb.max.to_array(),
                                view,
                                &out_png,
                                &opts,
                            )
                        } else {
                            render_glb_with_jolteon(&glb, &out_png, &opts)
                        }
                    } else {
                        render_glb_with_jolteon(&glb, &out_png, &opts)
                    }
                } else {
                    render_glb_with_jolteon(&glb, &out_png, &opts)
                };
                match render_res {
                    Ok(rep) => reports.push(rep),
                    Err(e) => {
                        eprintln!("jolteon render error for `{}`: {e}", item.name);
                        std::process::exit(1);
                    }
                }
            }
            println!("{}", serde_json::to_string_pretty(&reports).unwrap());
        }
        "manifest-demo" => {
            println!(
                "{}",
                render_manifest_json(
                    42,
                    EngineTarget::ThreeJs,
                    vec!["scots_pine.glb".to_string(), "scots_pine_quad.png".to_string()]
                )
            );
        }
        "leaf" => run_leaf_cmd(&args[2..]),
        "bake" => {
            let opts = match parse_species_opts(&args[2..]) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(2);
                }
            };
            let stem = asset_stem(&opts);
            let flora = generate_flora(&opts.params);
            let cfg = ImpostorBakeConfig {
                grid_side: opts.impostor_grid_side,
                cell_px: opts.impostor_cell_px,
                proxy: opts.impostor_proxy,
                depth_parallax: true,
                coverage_preserving_mips: true,
                bake_normal_spread: true,
            };
            let season_str = format!("{:?}", opts.params.season).to_lowercase();
            let bundle = export_impostor_bundle(
                &flora.mesh,
                &stem,
                opts.params.species.slug(),
                opts.params.seed,
                opts.params.age,
                &season_str,
                &cfg,
                opts.target,
            );

            fs::create_dir_all(&opts.out_dir).expect("create out dir");
            let albedo_path = opts.out_dir.join(&bundle.manifest.textures.albedo_coverage);
            let normal_path = opts.out_dir.join(&bundle.manifest.textures.normal_spread);
            let depth_path = opts.out_dir.join(&bundle.manifest.textures.depth_skyvis);
            let proxy_path = opts.out_dir.join(&bundle.manifest.proxy_glb);
            let lut_path = opts.out_dir.join(&bundle.manifest.tangram_lut_bin);
            let kit_path = opts.out_dir.join(format!("{stem}.impostor.json"));
            let shader_path = opts.out_dir.join(&bundle.shader_filename);
            let manifest_path = opts.out_dir.join("rootcause_manifest.json");

            fs::write(&albedo_path, &bundle.albedo_png).expect("write albedo atlas");
            fs::write(&normal_path, &bundle.normal_png).expect("write normal atlas");
            fs::write(&depth_path, &bundle.depth_vis_png).expect("write depth_vis atlas");
            fs::write(&proxy_path, &bundle.proxy_glb).expect("write proxy glb");
            fs::write(&lut_path, &bundle.tangram_lut_bin).expect("write tangram lut bin");
            fs::write(&kit_path, serde_json::to_string_pretty(&bundle.manifest).unwrap())
                .expect("write impostor json");
            fs::write(&shader_path, &bundle.shader_source).expect("write shader");
            let rc_manifest = render_manifest_json(
                opts.params.seed,
                opts.target,
                vec![
                    bundle.manifest.textures.albedo_coverage.clone(),
                    bundle.manifest.textures.normal_spread.clone(),
                    bundle.manifest.textures.depth_skyvis.clone(),
                    bundle.manifest.proxy_glb.clone(),
                    bundle.manifest.tangram_lut_bin.clone(),
                    format!("{stem}.impostor.json"),
                    bundle.shader_filename.clone(),
                ],
            );
            fs::write(&manifest_path, rc_manifest).expect("write rootcause_manifest.json");

            let summary = json!({
                "asset": stem,
                "species": opts.params.species.slug(),
                "target": opts.target,
                "grid_side": bundle.manifest.grid_side,
                "view_count": bundle.manifest.view_count,
                "cell_size": bundle.manifest.cell_size,
                "atlas_size": bundle.manifest.atlas_size,
                "crop_aspect": bundle.manifest.crop_aspect,
                "recommended_swap_distance_m": bundle.manifest.recommended_swap_distance_m,
                "proxy_kind": bundle.manifest.proxy_kind,
                "depth_leak_texels": bundle.manifest.depth_leak_texels,
                "mip_stats": bundle.manifest.mip_stats,
                "overdraw_audit": bundle.manifest.overdraw_audit,
                "tangram_report": bundle.manifest.tangram_report,
                "albedo_png_bytes": bundle.albedo_png.len(),
                "normal_png_bytes": bundle.normal_png.len(),
                "depth_vis_png_bytes": bundle.depth_vis_png.len(),
                "proxy_glb_bytes": bundle.proxy_glb.len(),
                "tangram_lut_bytes": bundle.tangram_lut_bin.len(),
                "shader_file": bundle.shader_filename,
                "lint_issues": bundle.lint_issues,
                "outputs": {
                    "albedo_atlas": albedo_path,
                    "normal_atlas": normal_path,
                    "depth_vis_atlas": depth_path,
                    "proxy_glb": proxy_path,
                    "tangram_lut_bin": lut_path,
                    "impostor_json": kit_path,
                    "shader": shader_path,
                    "manifest": manifest_path
                }
            });
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        }
        "wind" => {
            let opts = match parse_species_opts(&args[2..]) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(2);
                }
            };
            let stem = asset_stem(&opts);
            let mut flora = generate_flora(&opts.params);
            let rig = build_biomech_rig(&flora.skeleton);
            let eq = verify_static_equilibrium(&rig, &flora.skeleton);
            let skin = build_skin_rig(&flora.skeleton, 128);
            let issues = lint_skeleton(&stem, &flora.skeleton, opts.min_safety);
            let lint_clean = issues.is_empty()
                && flora.wood_manifold.is_watertight()
                && flora.floating_leaves.floating_vertices == 0;

            let wind_params = WindParams {
                mean_speed_mps: opts.wind_mean_mps,
                gust_speed_mps: opts.wind_gust_mps,
                duration_s: opts.wind_duration_s,
                seed: opts.params.seed,
                ..WindParams::default()
            };
            let sim = simulate_quigley_wind(&flora.skeleton, &rig, &wind_params);

            // Bake Pivot Painter 2.0 2xEXR + stamp TEXCOORD_1 onto mesh vertices before GLB export
            let pp2 = bake_pivot_painter_2(&mut flora.mesh, &flora.skeleton, &rig, opts.target, &stem);
            let habel_tex = generate_habel_wind_texture(64, &wind_params);
            let habel_png = encode_rgba_png(habel_tex.width, habel_tex.height, &habel_tex.rgba);

            // Render 8-frame locked-camera studio wind contact sheet
            let sample_idxs = sample_contact_sheet_indices(sim.frames.len(), 8);
            let mut sheet_frames = Vec::with_capacity(8);
            for fi in sample_idxs {
                let f = &sim.frames[fi];
                let deformed = deform_mesh_for_frame(&flora.mesh, &skin, f);
                sheet_frames.push((f.time_s, f.gust_speed_mps, deformed));
            }
            let sheet_png = render_wind_contact_sheet_png(
                &sheet_frames,
                &format!(
                    "{} QUIGLEY WIND MEAN={:.1} GUST={:.1}M/S MAX_SWAY={:.2}M TWIST={:.1}DEG",
                    opts.params.species.slug().to_ascii_uppercase(),
                    wind_params.mean_speed_mps,
                    wind_params.gust_speed_mps,
                    sim.max_tip_sway_m,
                    sim.max_petiole_twist_deg
                ),
                (opts.size_px / 3).clamp(256, 400),
            );

            let meta = GlbMetadata {
                name: format!("{stem}_wind"),
                species: opts.params.species.slug().to_string(),
                seed: opts.params.seed,
                age: opts.params.age,
                season: format!("{:?}", opts.params.season).to_lowercase(),
                lint_clean,
                pbr_tex_res: 0,
            };
            let glb_bytes = export_flora_glb_animated(&flora.mesh, &skin, Some(&rig), Some(&sim), &meta);

            fs::create_dir_all(&opts.out_dir).expect("create out dir");
            let glb_path = opts.out_dir.join(format!("{stem}_wind.glb"));
            let sheet_path = opts.out_dir.join(format!("{stem}_wind_sheet.png"));
            let pos_exr_path = opts.out_dir.join(format!("{stem}_pp2_pos_idx.exr"));
            let dir_exr_path = opts.out_dir.join(format!("{stem}_pp2_dir_ext.exr"));
            let pp2_json_path = opts.out_dir.join(format!("{stem}_pp2.json"));
            let habel_path = opts.out_dir.join(format!("{stem}_habel_wind.png"));

            fs::write(&glb_path, &glb_bytes).expect("write wind glb");
            fs::write(&sheet_path, &sheet_png).expect("write wind contact sheet");
            fs::write(&pos_exr_path, &pp2.pos_idx_exr_bytes).expect("write pp2 pos exr");
            fs::write(&dir_exr_path, &pp2.dir_ext_exr_bytes).expect("write pp2 dir exr");
            fs::write(&pp2_json_path, serde_json::to_string_pretty(&pp2.metadata).unwrap())
                .expect("write pp2 json");
            fs::write(&habel_path, &habel_png).expect("write habel wind png");

            let summary = json!({
                "asset": stem,
                "species": opts.params.species.slug(),
                "seed": opts.params.seed,
                "frames": sim.frames.len(),
                "skin_joints": skin.joints.len(),
                "hsu_settled_error_m": eq.settled_max_error_m,
                "hsu_unpreloaded_sag_m": eq.unpreloaded_max_sag_m,
                "max_tip_sway_m": sim.max_tip_sway_m,
                "max_petiole_twist_deg": sim.max_petiole_twist_deg,
                "pp2_dims": [pp2.width, pp2.height],
                "pp2_pos_exr_bytes": pp2.pos_idx_exr_bytes.len(),
                "pp2_dir_exr_bytes": pp2.dir_ext_exr_bytes.len(),
                "glb_bytes": glb_bytes.len(),
                "sheet_png_bytes": sheet_png.len(),
                "lint_issues": issues,
                "outputs": {
                    "wind_glb": glb_path,
                    "wind_sheet_png": sheet_path,
                    "pp2_pos_idx_exr": pos_exr_path,
                    "pp2_dir_ext_exr": dir_exr_path,
                    "pp2_json": pp2_json_path,
                    "habel_wind_png": habel_path
                }
            });
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        }
        "generate" => {
            let opts = match parse_species_opts(&args[2..]) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(2);
                }
            };
            let stem = asset_stem(&opts);
            let flora = generate_flora(&opts.params);
            let rig = build_biomech_rig(&flora.skeleton);
            let eq = verify_static_equilibrium(&rig, &flora.skeleton);
            let skin = build_skin_rig(&flora.skeleton, 128);
            let issues = lint_skeleton(&stem, &flora.skeleton, opts.min_safety);
            let lint_clean = issues.is_empty()
                && flora.wood_manifold.is_watertight()
                && flora.floating_leaves.floating_vertices == 0;

            if let Err(e) = fs::create_dir_all(&opts.out_dir) {
                eprintln!("error creating output dir: {e}");
                std::process::exit(1);
            }

            let glb_path = opts.out_dir.join(format!("{stem}.glb"));
            let png_path = opts.out_dir.join(format!("{stem}_quad.png"));
            let rig_path = opts.out_dir.join(format!("{stem}_rig.json"));
            let manifest_path = opts.out_dir.join("rootcause_manifest.json");

            let meta = GlbMetadata {
                name: stem.clone(),
                species: opts.params.species.slug().to_string(),
                seed: opts.params.seed,
                age: opts.params.age,
                season: format!("{:?}", opts.params.season).to_lowercase(),
                lint_clean,
                pbr_tex_res: 0,
            };
            let glb_bytes = export_flora_glb(&flora.mesh, &skin, Some(&rig), &meta);
            let png_bytes = render_quad_studio_png(
                &flora.mesh,
                &footer_tag(
                    &opts,
                    flora.mesh.total_triangles(),
                    flora.wood_manifold.non_manifold_edges,
                    lint_clean,
                ),
                opts.size_px,
            );
            let rig_json = serde_json::to_string_pretty(&rig).expect("rig json");
            let manifest_json = render_manifest_json(
                opts.params.seed,
                opts.target,
                vec![
                    format!("{stem}.glb"),
                    format!("{stem}_quad.png"),
                    format!("{stem}_rig.json"),
                ],
            );

            fs::write(&glb_path, &glb_bytes).expect("write glb");
            fs::write(&png_path, &png_bytes).expect("write quad png");
            fs::write(&rig_path, &rig_json).expect("write rig json");
            fs::write(&manifest_path, &manifest_json).expect("write manifest");

            let aabb = flora.mesh.aabb();
            let summary = json!({
                "asset": stem,
                "species": opts.params.species.slug(),
                "seed": opts.params.seed,
                "age": opts.params.age,
                "season": format!("{:?}", opts.params.season).to_lowercase(),
                "stratum": format!("{:?}", opts.params.stratum).to_lowercase(),
                "leaf_mode": opts.params.leaf_mode,
                "segments": flora.skeleton.segments.len(),
                "skin_joints": skin.joints.len(),
                "vertices": flora.mesh.total_vertices(),
                "triangles": flora.mesh.total_triangles(),
                "wood_nm": flora.wood_manifold.non_manifold_edges,
                "wood_boundary": flora.wood_manifold.boundary_edges,
                "floating_leaves": flora.floating_leaves,
                "silhouette_iou": flora.silhouette_iou,
                "aabb_min": aabb.min.to_array(),
                "aabb_max": aabb.max.to_array(),
                "total_mass_kg": rig.total_mass_kg,
                "min_buckling_safety": rig.min_buckling_safety,
                "max_preload_angle_deg": rig.max_preload_angle_deg,
                "hsu_settled_error_m": eq.settled_max_error_m,
                "hsu_unpreloaded_sag_m": eq.unpreloaded_max_sag_m,
                "glb_bytes": glb_bytes.len(),
                "png_bytes": png_bytes.len(),
                "lint_issues": issues,
                "outputs": {
                    "glb": glb_path,
                    "quad_png": png_path,
                    "rig_json": rig_path,
                    "manifest": manifest_path
                }
            });
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        }
        "render" => {
            let opts = match parse_species_opts(&args[2..]) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(2);
                }
            };
            let stem = asset_stem(&opts);
            let flora = generate_flora(&opts.params);
            let issues = lint_skeleton(&stem, &flora.skeleton, opts.min_safety);
            let clean = issues.is_empty()
                && flora.wood_manifold.is_watertight()
                && flora.floating_leaves.floating_vertices == 0;
            let out_path = opts
                .out_file
                .clone()
                .unwrap_or_else(|| opts.out_dir.join(format!("{stem}_quad.png")));
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            let png_bytes = render_quad_studio_png(
                &flora.mesh,
                &footer_tag(
                    &opts,
                    flora.mesh.total_triangles(),
                    flora.wood_manifold.non_manifold_edges,
                    clean,
                ),
                opts.size_px,
            );
            fs::write(&out_path, &png_bytes).expect("write quad png");
            println!(
                "rendered {} ({} bytes, {} tris, NM={})",
                out_path.display(),
                png_bytes.len(),
                flora.mesh.total_triangles(),
                flora.wood_manifold.non_manifold_edges
            );
        }
        "inspect" => {
            let opts = match parse_species_opts(&args[2..]) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(2);
                }
            };
            let stem = asset_stem(&opts);
            let flora = generate_flora(&opts.params);
            let rig = build_biomech_rig(&flora.skeleton);
            let eq = verify_static_equilibrium(&rig, &flora.skeleton);
            let skin = build_skin_rig(&flora.skeleton, 128);
            let issues = lint_skeleton(&stem, &flora.skeleton, opts.min_safety);
            let aabb = flora.mesh.aabb();
            let report = json!({
                "species": opts.params.species.slug(),
                "seed": opts.params.seed,
                "age": opts.params.age,
                "season": format!("{:?}", opts.params.season).to_lowercase(),
                "stratum": format!("{:?}", opts.params.stratum).to_lowercase(),
                "leaf_mode": opts.params.leaf_mode,
                "geometry_hash": format!("{:016x}", flora.mesh.geometry_hash()),
                "segments": flora.skeleton.segments.len(),
                "skin_joints": skin.joints.len(),
                "vertices": flora.mesh.total_vertices(),
                "triangles": flora.mesh.total_triangles(),
                "wood_manifold": flora.wood_manifold,
                "floating_leaves": flora.floating_leaves,
                "silhouette_iou": flora.silhouette_iou,
                "aabb_min": aabb.min.to_array(),
                "aabb_max": aabb.max.to_array(),
                "total_mass_kg": rig.total_mass_kg,
                "min_buckling_safety": rig.min_buckling_safety,
                "max_preload_angle_deg": rig.max_preload_angle_deg,
                "hsu_equilibrium": eq,
                "lint": issues
            });
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
        }
        "population" => run_population_cmd(&args[2..]),
        "lint" => {
            let opts = match parse_species_opts(&args[2..]) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(2);
                }
            };
            let stem = asset_stem(&opts);
            let flora = generate_flora(&opts.params);
            let issues = lint_skeleton(&stem, &flora.skeleton, opts.min_safety);
            if !flora.wood_manifold.is_watertight() {
                eprintln!("NON_MANIFOLD_WOOD: {:?}", flora.wood_manifold);
                std::process::exit(1);
            }
            if flora.floating_leaves.floating_vertices > 0 {
                eprintln!("FLOATING_LEAVES: {:?}", flora.floating_leaves);
                std::process::exit(1);
            }
            if !issues.is_empty() {
                println!("{}", serde_json::to_string_pretty(&issues).unwrap());
                std::process::exit(1);
            }
        }
        "init-kit" => {
            let engine = args.get(2).map(|s| s.as_str()).unwrap_or("");
            let mut out_dir: Option<PathBuf> = None;
            let mut i = 3usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--out-dir" | "-o" => {
                        if let Some(d) = args.get(i + 1) {
                            out_dir = Some(PathBuf::from(d));
                        }
                        i += 2;
                    }
                    other => {
                        out_dir = Some(PathBuf::from(other));
                        i += 1;
                    }
                }
            }
            let files: Vec<(&str, &str)> = match engine {
                "godot4" | "godot" => vec![
                    ("addons/rootcause/plugin.cfg", include_str!("../../../integrations/godot4/addons/rootcause/plugin.cfg")),
                    ("addons/rootcause/rootcause_world_importer.gd", include_str!("../../../integrations/godot4/addons/rootcause/rootcause_world_importer.gd")),
                    ("addons/rootcause/godot4_impostor.gdshader", include_str!("../../../shaders/godot4_impostor.gdshader")),
                    ("addons/rootcause/godot4_sky.gdshader", include_str!("../../../shaders/godot4_sky.gdshader")),
                    ("addons/rootcause/smart_impostor_rt.rchit.glsl", SMART_IMPOSTOR_GLSL),
                    ("addons/rootcause/README.md", include_str!("../../../integrations/godot4/README.md")),
                ],
                "threejs" | "three_js" => vec![
                    ("rootcause_sky.mjs", include_str!("../../../integrations/threejs/rootcause_sky.mjs")),
                    ("threejs_sky.glsl", include_str!("../../../shaders/threejs_sky.glsl")),
                    ("threejs_impostor.glsl", include_str!("../../../shaders/threejs_impostor.glsl")),
                    ("threejs_water.glsl", include_str!("../../../shaders/threejs_water.glsl")),
                    ("README.md", include_str!("../../../integrations/threejs/README.md")),
                ],
                "unity" => vec![
                    ("Runtime/RootcauseTangramForest.cs", include_str!("../../../integrations/unity/Runtime/RootcauseTangramForest.cs")),
                    ("Shaders/unity_impostor.hlsl", include_str!("../../../shaders/unity_impostor.hlsl")),
                    ("Shaders/smart_impostor_rt.hlsl", SMART_IMPOSTOR_HLSL),
                    ("README.md", include_str!("../../../integrations/unity/README.md")),
                ],
                "unreal5" | "ue5" | "unreal" => vec![
                    ("RootcauseWorldImport.py", include_str!("../../../integrations/unreal5/RootcauseWorldImport.py")),
                    ("unreal5_impostor.hlsl", include_str!("../../../shaders/unreal5_impostor.hlsl")),
                    ("smart_impostor_rt.hlsl", SMART_IMPOSTOR_HLSL),
                    ("README.md", include_str!("../../../integrations/unreal5/README.md")),
                ],
                "blender" => vec![
                    ("rootcause_cycles_import.py", include_str!("../../../integrations/blender/rootcause_cycles_import.py")),
                    ("smart_impostor_rt.wgsl", SMART_IMPOSTOR_WGSL),
                    ("smart_impostor_rt.metal", SMART_IMPOSTOR_MSL),
                    ("README.md", include_str!("../../../integrations/blender/README.md")),
                ],
                _ => {
                    eprintln!("usage: rootcause init-kit <godot4|unity|unreal5|threejs|blender> [--out-dir ./kit]");
                    std::process::exit(2);
                }
            };
            let root = out_dir.unwrap_or_else(|| PathBuf::from(format!("rootcause_{engine}_kit")));
            let mut written = Vec::new();
            for (rel, content) in files {
                let dst = root.join(rel);
                if let Some(p) = dst.parent() {
                    fs::create_dir_all(p).expect("create kit dir");
                }
                fs::write(&dst, content).expect("write kit file");
                written.push(dst.display().to_string());
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "engine": engine,
                    "out_dir": root.display().to_string(),
                    "files": written
                }))
                .unwrap()
            );
        }
        "batch" => {
            let mut tiles_x: i32 = 2;
            let mut tiles_y: i32 = 2;
            let mut size: usize = 49;
            let mut cell_m: f32 = 5.0;
            let mut peak_m: f32 = 165.0;
            let mut erode_stages: usize = 6;
            let mut seed: u64 = 42;
            let mut jobs: usize = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            let mut target = EngineTarget::Unreal5;
            let mut out_dir = PathBuf::from("out_world_batch");

            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--tiles" => {
                        if let Some(v) = args.get(i + 1) {
                            if let Some((a, b)) = v.split_once('x').or_else(|| v.split_once('X')) {
                                tiles_x = a.parse::<i32>().unwrap_or(2).clamp(1, 16);
                                tiles_y = b.parse::<i32>().unwrap_or(2).clamp(1, 16);
                            } else if let Ok(n) = v.parse::<i32>() {
                                tiles_x = n.clamp(1, 16);
                                tiles_y = n.clamp(1, 16);
                            }
                        }
                        i += 2;
                    }
                    "--size" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                            size = v.clamp(16, 256);
                        }
                        i += 2;
                    }
                    "--cell-m" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                            cell_m = v.clamp(0.5, 64.0);
                        }
                        i += 2;
                    }
                    "--peak-m" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                            peak_m = v.clamp(10.0, 2500.0);
                        }
                        i += 2;
                    }
                    "--erode-stages" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                            erode_stages = v.min(24);
                        }
                        i += 2;
                    }
                    "--seed" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                            seed = v;
                        }
                        i += 2;
                    }
                    "--jobs" | "-j" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                            jobs = v.clamp(1, 64);
                        }
                        i += 2;
                    }
                    "--target" => {
                        if let Some(t) = args.get(i + 1).and_then(|s| EngineTarget::parse(s)) {
                            target = t;
                        }
                        i += 2;
                    }
                    "--out-dir" | "-o" => {
                        if let Some(d) = args.get(i + 1) {
                            out_dir = PathBuf::from(d);
                        }
                        i += 2;
                    }
                    _ => {
                        i += 1;
                    }
                }
            }

            fs::create_dir_all(&out_dir).expect("create batch out dir");
            let t0 = Instant::now();
            let mut coords: Vec<(i32, i32)> = Vec::new();
            for ty in 0..tiles_y {
                for tx in 0..tiles_x {
                    coords.push((tx, ty));
                }
            }

            let total_tiles = coords.len();
            let worker_count = jobs.min(total_tiles.max(1));
            let queue = Mutex::new(coords.into_iter());
            let results: Mutex<Vec<((i32, i32), rootcause_terrain::HeightField, serde_json::Value, Vec<String>)>> =
                Mutex::new(Vec::with_capacity(total_tiles));
            let empty_skin = SkinRig {
                joints: Vec::new(),
                segment_to_joint: Vec::new(),
            };

            std::thread::scope(|s| {
                for _ in 0..worker_count {
                    s.spawn(|| loop {
                        let next_coord = {
                            let mut q = queue.lock().unwrap();
                            q.next()
                        };
                        let Some((tx, ty)) = next_coord else {
                            break;
                        };
                        let tile_name = format!("tile_{tx}_{ty}");
                        let params = WorldTileParams {
                            tile_x: tx,
                            tile_y: ty,
                            size,
                            cell_size_m: cell_m,
                            peak_height_m: peak_m,
                            erode_stages,
                            seed,
                            ..WorldTileParams::default()
                        };
                        let (hf, rep) = generate_world_tile(&params);
                        let geo = GeomorphSuite::compute(&hf);
                        let mesh = hf.to_flora_mesh(
                            &tile_name,
                            Some(&geo.dinf.log_flow_area),
                            Some(&geo.svf),
                            false,
                        );
                        let glb = export_flora_glb(
                            &mesh,
                            &empty_skin,
                            None,
                            &GlbMetadata {
                                name: tile_name.clone(),
                                species: "terrain_world_tile".to_string(),
                                seed,
                                age: 1.0,
                                season: "summer".to_string(),
                                lint_clean: true,
                                pbr_tex_res: 0,
                            },
                        );
                        let (r16, min_z, max_z, ue5_z_scale) = hf.encode_r16();
                        let glb_name = format!("{tile_name}.glb");
                        let r16_name = format!("{tile_name}_height.r16");
                        fs::write(out_dir.join(&glb_name), &glb).expect("write tile glb");
                        fs::write(out_dir.join(&r16_name), &r16).expect("write tile r16");

                        let entry = json!({
                            "name": tile_name,
                            "tile_x": tx,
                            "tile_y": ty,
                            "origin_xy_m": rep.origin_xy_m,
                            "tile_span_m": rep.tile_span_m,
                            "elevation_range_m": [min_z, max_z],
                            "ue5_z_scale_pct": ue5_z_scale,
                            "vertices": mesh.total_vertices(),
                            "triangles": mesh.total_triangles(),
                            "glb": glb_name,
                            "height_r16": r16_name
                        });
                        results.lock().unwrap().push(((tx, ty), hf, entry, vec![glb_name, r16_name]));
                    });
                }
            });

            let mut done = results.into_inner().unwrap();
            done.sort_by_key(|((tx, ty), _, _, _)| (*ty, *tx));

            // Global boundary seam audit across every adjacent east & north tile pair
            let mut max_seam_err_m = 0.0f32;
            let mut seams_checked = 0usize;
            for ((tx, ty), hf_a, _, _) in &done {
                if let Some((_, hf_e, _, _)) = done.iter().find(|((x, y), _, _, _)| *x == tx + 1 && *y == *ty) {
                    max_seam_err_m = max_seam_err_m.max(measure_tile_seam_error_m(hf_a, hf_e, true));
                    seams_checked += 1;
                }
                if let Some((_, hf_n, _, _)) = done.iter().find(|((x, y), _, _, _)| *x == *tx && *y == ty + 1) {
                    max_seam_err_m = max_seam_err_m.max(measure_tile_seam_error_m(hf_a, hf_n, false));
                    seams_checked += 1;
                }
            }

            let mut tile_entries = Vec::with_capacity(done.len());
            let mut all_files = Vec::new();
            for (_, _, entry, files) in done {
                tile_entries.push(entry);
                all_files.extend(files);
            }
            all_files.push("rootcause_world_tiles.json".to_string());

            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let world_doc = json!({
                "schema_version": "1.0.0",
                "seed": seed,
                "target": target,
                "grid": [tiles_x, tiles_y],
                "tile_size": size,
                "cell_size_m": cell_m,
                "jobs": worker_count,
                "elapsed_ms": (elapsed_ms * 10.0).round() / 10.0,
                "seams_checked": seams_checked,
                "max_seam_error_m": max_seam_err_m,
                "tiles": tile_entries
            });
            fs::write(
                out_dir.join("rootcause_world_tiles.json"),
                serde_json::to_string_pretty(&world_doc).unwrap(),
            )
            .expect("write world tiles json");
            fs::write(
                out_dir.join("rootcause_manifest.json"),
                render_manifest_json(seed, target, all_files),
            )
            .expect("write merged batch manifest");
            println!("{}", serde_json::to_string_pretty(&world_doc).unwrap());
        }
        other => {
            eprintln!("unknown subcommand `{other}` — try `rootcause spec`");
            std::process::exit(2);
        }
    }
}
