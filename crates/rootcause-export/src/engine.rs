//! O(1) Copy-on-Write transactional scene store & `Rootcause-Pipe` evaluator.
//! Shared identically across native CLI, 4-tool stdio MCP server, and `rootcause-wasm`.

use crate::{
    bake_alpine_terrain_pbr, bake_pivot_painter_2, build_composed_biome_world,
    encode_rcsi_instances, export_flora_glb, export_flora_glb_animated,
    export_flora_glb_with_terrain_pbr, export_heightfield_exr, export_impostor_bundle,
    export_smart_impostor_bundle, export_terrain_rrim_png, export_terrain_splat_png,
    render_biome_street_air_png, render_ecosystem_map_png, render_lookdev_6frame_sheet,
    render_neural_clouds_png, render_quad_studio_png, render_snow_diagnostic_png,
    render_terrain_diagnostic_png, render_water_diagnostic_png, render_weather_fjord_4way_png,
    render_wind_contact_sheet_png, sky_shader_for_target, BiomeWorldParams, ExportedImpostorBundle,
    ExportedSmartImposterBundle, GeneratedBiomeWorld, GlbMetadata, PivotPainter2Bundle,
    PrebakedTerrainPbr, GODOT4_SKY_GDSHADER, SMART_IMPOSTOR_GLSL, SMART_IMPOSTOR_HLSL,
    SMART_IMPOSTOR_MSL, SMART_IMPOSTOR_WGSL, THREEJS_SKY_GLSL,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::{
    discover_jolteon_bin, impostor_shader_for_target, render_glb_with_jolteon,
    render_jolt_scene_with_jolteon, render_manifest_json, JolteonRenderOptions,
};
use rootcause_atmo::{
    build_grassi_cloud_mlp_512mac, build_impostor_relight_mlp, build_snow_sss_mlp,
    simulate_snow_field, GeneratedNeuralClouds, GeneratedSnowField, NeuralCloudParams,
    PhysicalSkyExport, SnowFieldParams, WeatherPreset, WorldWeather,
};
use rootcause_core::{
    apply_hypbr_card, build_lod_chain, hypbr_llms_txt, lookup_hypbr_card, parse_pipe, EngineTarget,
    FloraMesh, LintIssue, ManifoldReport, Pipeline, Statement, HYPBR_CATALOG, ROOTCAUSE_PIPE_GBNF,
    ROOTCAUSE_PIPE_SPEC,
};
use rootcause_eco::{
    classify_planet_biome, clear_ecosystem_along_road, export_instances_csv, export_instances_json,
    simulate_ecosystem, BiomePreset, DesertSubBiome, EcoInstance, EcosystemParams,
    EcosystemSummary, WwfBiome,
};
#[cfg(not(target_arch = "wasm32"))]
use rootcause_flora::OrthoMask;
use rootcause_flora::{
    generate_flora, generate_leaf3d, BotanicalSkeleton, DualViewBlueprint, FloatingLeafReport,
    ForestStratum, LeafMargin, LeafMode, LeafPreset, Season, SilhouetteIouReport, SpeciesPreset,
    SuperformulaParams, TreeParams,
};
use rootcause_flora::growth::{grow_tree, GrowthFrame};
use rootcause_impostor::{ImpostorBakeConfig, ImpostorProxyKind};
use rootcause_physics::{
    build_biomech_rig, build_skin_rig, deform_mesh_for_frame, lint_skeleton,
    sample_contact_sheet_indices, simulate_quigley_wind, verify_static_equilibrium, BiomechRig,
    EquilibriumReport, SkinRig, WindParams, WindSimulation,
};
use rootcause_geology::{
    extract_terrain_cliffs, generate_rock, lint_geology, CliffAnchor, CliffExtractParams,
    JointNetwork, MossReport, RockParams, RockPreset, StrataConfig,
};
#[cfg(not(target_arch = "wasm32"))]
use rootcause_terrain::load_heightfield_r16;
use rootcause_terrain::{
    apply_swift_hohenberg_ripples, cloth_simulation_filter, erode_alpine_coupled, erode_analytical,
    generate_alpine_massif, generate_desert_dunes, generate_road_network, generate_uplift_ridge,
    generate_water_network, generate_world_tile, lint_terrain, load_heightfield_esri_asc,
    roering_soil_creep, stamp_earthwork_pad, synthesize_demo_dem, synthesize_demo_lidar_cloud,
    AlpineMassifParams, AlpinePreset, AnalyticalErosionParams, CreepReport, CsfParams, CsfReport,
    DesertDuneParams, DesertReport, DunePreset, EarthworkReport, ErosionMasks, ErosionReport,
    GeneratedRoadNetwork, GeneratedWaterNetwork, GeomorphSuite, HeightField,
    HydraulicDropletParams, RipplePdeParams, RippleReport, RoadNetworkParams, RoadStyle,
    RoeringCreepParams, StampPadParams, ThermalTalusParams, UpliftParams, WaterNetworkParams,
    WorldTileParams,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::Arc;

/// Evaluated terrain/desert state stored inside an `AssetRecord`.
#[derive(Clone)]
pub struct TerrainBundle {
    pub heightfield: HeightField,
    pub geomorph: GeomorphSuite,
    pub is_desert: bool,
    pub erosion: Option<ErosionReport>,
    pub creep: Option<CreepReport>,
    pub desert: Option<DesertReport>,
    pub ripples: Option<RippleReport>,
    pub earthwork: Option<EarthworkReport>,
    pub lidar_csf: Option<CsfReport>,
    pub zero_drift_max_m: Option<f32>,
    pub hydraulic_masks: Option<ErosionMasks>,
    pub pbr: Option<PrebakedTerrainPbr>,
}

/// Evaluated rock/cliff geology state stored inside an `AssetRecord`.
#[derive(Clone)]
pub struct GeologyBundle {
    pub lithology: RockPreset,
    pub strata: Option<StrataConfig>,
    pub joints: Option<JointNetwork>,
    pub moss: Option<MossReport>,
    pub burial_depth_m: f32,
    pub anchors: Vec<CliffAnchor>,
    pub total_t_terminations: usize,
}

/// Evaluated ecological succession state stored inside an `AssetRecord`.
#[derive(Clone)]
pub struct EcoBundle {
    pub heightfield: HeightField,
    pub geomorph: GeomorphSuite,
    pub cliffs: Vec<CliffAnchor>,
    pub instances: Vec<EcoInstance>,
    pub summary: EcosystemSummary,
}

/// Evaluated snowpack, hydrological water network, or neural volumetric cloud state stored inside an `AssetRecord`.
#[derive(Clone)]
pub struct AtmoBundle {
    pub heightfield: Option<HeightField>,
    pub snow: Option<GeneratedSnowField>,
    pub clouds: Option<GeneratedNeuralClouds>,
    pub water: Option<GeneratedWaterNetwork>,
    pub road: Option<GeneratedRoadNetwork>,
    pub biome_world: Option<Box<GeneratedBiomeWorld>>,
}

/// Immutable evaluated asset stored inside the O(1) CoW scene map.
#[derive(Clone)]
pub struct AssetRecord {
    pub name: String,
    pub species: String,
    pub seed: u64,
    pub age: f32,
    pub season: String,
    pub mesh: FloraMesh,
    pub skeleton: Option<BotanicalSkeleton>,
    pub growth_frames: Vec<GrowthFrame>,
    pub wood_manifold: ManifoldReport,
    pub floating_leaves: Option<FloatingLeafReport>,
    pub silhouette_iou: Option<SilhouetteIouReport>,
    pub biomech: Option<BiomechRig>,
    pub equilibrium: Option<EquilibriumReport>,
    pub skin: SkinRig,
    pub wind: Option<WindSimulation>,
    pub pp2: Option<PivotPainter2Bundle>,
    pub impostor: Option<ExportedImpostorBundle>,
    pub smart_impostor: Option<ExportedSmartImposterBundle>,
    pub terrain: Option<TerrainBundle>,
    pub geology: Option<GeologyBundle>,
    pub eco: Option<EcoBundle>,
    pub atmo: Option<AtmoBundle>,
    pub lod_ratios: Vec<f32>,
    pub lint: Vec<LintIssue>,
}

/// Compact delta summary emitted by `eval` (0-token-when-clean lint: omits `lint` when empty!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetSummary {
    pub name: String,
    pub species: String,
    pub seed: u64,
    pub geometry_hash: String,
    pub vertices: usize,
    pub triangles: usize,
    pub skin_joints: usize,
    pub wood_nm: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_buckling_safety: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hsu_settled_error_m: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub silhouette_mean_iou: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wind_max_sway_m: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub impostor_savings_pct: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub terrain_relief_m: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub terrain_mean_svf: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub terrain_max_slope_deg: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rock_boundary_edges: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rock_t_terminations: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moss_coverage_pct: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eco_instances: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snow_covered_pct: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cloud_mlp_macs: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub water_coverage_pct: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub road_length_m: Option<f32>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub lint: Vec<LintIssue>,
}

impl AssetRecord {
    pub fn summary(&self) -> AssetSummary {
        let impostor_savings_pct = self.impostor.as_ref().map(|imp| {
            let a = &imp.manifest.overdraw_audit;
            match imp.manifest.proxy_kind {
                ImpostorProxyKind::Quad => a.quad.savings_vs_quad_pct,
                ImpostorProxyKind::Strips8 => a.strips8.savings_vs_quad_pct,
                ImpostorProxyKind::RadialStar => a.radial_star.savings_vs_quad_pct,
                ImpostorProxyKind::ConvexHull => a.convex_hull.savings_vs_quad_pct,
                ImpostorProxyKind::Tangram6 => a.tangram6.savings_vs_quad_pct,
                ImpostorProxyKind::SmartAabb => a.convex_hull.savings_vs_quad_pct,
            }
        });
        let terrain_stats = self.terrain.as_ref().map(|t| t.heightfield.stats());
        AssetSummary {
            name: self.name.clone(),
            species: self.species.clone(),
            seed: self.seed,
            geometry_hash: format!("{:016x}", self.mesh.geometry_hash()),
            vertices: self.mesh.total_vertices(),
            triangles: self.mesh.total_triangles(),
            skin_joints: self.skin.joints.len(),
            wood_nm: self.wood_manifold.non_manifold_edges,
            min_buckling_safety: self.biomech.as_ref().map(|b| b.min_buckling_safety),
            hsu_settled_error_m: self.equilibrium.as_ref().map(|e| e.settled_max_error_m),
            silhouette_mean_iou: self.silhouette_iou.as_ref().map(|s| s.mean_iou),
            wind_max_sway_m: self.wind.as_ref().map(|w| w.max_tip_sway_m),
            impostor_savings_pct,
            terrain_relief_m: terrain_stats.map(|s| s.relief_m),
            terrain_mean_svf: self.terrain.as_ref().map(|t| t.geomorph.mean_svf),
            terrain_max_slope_deg: terrain_stats.map(|s| s.max_slope_deg),
            rock_boundary_edges: self.geology.as_ref().map(|_| self.wood_manifold.boundary_edges),
            rock_t_terminations: self.geology.as_ref().map(|g| g.total_t_terminations),
            moss_coverage_pct: self
                .geology
                .as_ref()
                .and_then(|g| g.moss.as_ref().map(|m| m.coverage_pct)),
            eco_instances: self.eco.as_ref().map(|e| e.summary.instance_count),
            snow_covered_pct: self
                .atmo
                .as_ref()
                .and_then(|a| a.snow.as_ref().map(|s| s.report.snow_covered_pct)),
            cloud_mlp_macs: self
                .atmo
                .as_ref()
                .and_then(|a| a.clouds.as_ref().map(|c| c.report.mlp_macs)),
            water_coverage_pct: self
                .atmo
                .as_ref()
                .and_then(|a| a.water.as_ref().map(|w| w.report.water_coverage_pct)),
            road_length_m: self
                .atmo
                .as_ref()
                .and_then(|a| a.road.as_ref().map(|r| r.report.total_length_m)),
            lint: self.lint.clone(),
        }
    }
}

/// Delta-first report returned by evaluating a `Rootcause-Pipe` script.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub seed: u64,
    pub target: EngineTarget,
    pub changed: Vec<AssetSummary>,
    pub total_assets: usize,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub exported_files: Vec<String>,
}

/// O(1) Copy-on-Write scene snapshot (cloning copies only 1 `Arc` pointer!).
#[derive(Clone)]
pub struct SceneSnapshot {
    pub seed: u64,
    pub target: EngineTarget,
    /// Procedural PBR texture resolution for GLB export (0 = engine default 512).
    pub tex_res: u32,
    pub assets: Arc<BTreeMap<String, Arc<AssetRecord>>>,
}

impl Default for SceneSnapshot {
    fn default() -> Self {
        Self {
            seed: 42,
            target: EngineTarget::ThreeJs,
            tex_res: 0,
            assets: Arc::new(BTreeMap::new()),
        }
    }
}

/// Most undo steps a session keeps. Older steps are dropped first.
///
/// Snapshots share unchanged assets, but each step still holds the assets it replaced
/// (a grown tree is several MB), so an uncapped history grows without bound in a
/// long-lived `rootcause mcp` process.
pub const MAX_UNDO_DEPTH: usize = 32;

/// State saved by `tx begin` so `rollback` can put back the scene and its history.
struct TxFrame {
    scene: SceneSnapshot,
    undo: VecDeque<SceneSnapshot>,
    redo: Vec<SceneSnapshot>,
}

/// Transactional pure-Rust Rootcause session (shared by CLI, stdio MCP server, and WASM).
pub struct RootcauseSession {
    current: SceneSnapshot,
    tx_stack: Vec<TxFrame>,
    undo_stack: VecDeque<SceneSnapshot>,
    redo_stack: Vec<SceneSnapshot>,
    anon_counter: u32,
}

impl Default for RootcauseSession {
    fn default() -> Self {
        Self::new()
    }
}

impl RootcauseSession {
    pub fn new() -> Self {
        Self {
            current: SceneSnapshot::default(),
            tx_stack: Vec::new(),
            undo_stack: VecDeque::new(),
            redo_stack: Vec::new(),
            anon_counter: 0,
        }
    }

    /// Record `snapshot` as the newest undo step, dropping the oldest past [`MAX_UNDO_DEPTH`].
    fn push_undo(&mut self, snapshot: SceneSnapshot) {
        self.undo_stack.push_back(snapshot);
        while self.undo_stack.len() > MAX_UNDO_DEPTH {
            self.undo_stack.pop_front();
        }
    }

    pub fn get_asset(&self, name: &str) -> Option<Arc<AssetRecord>> {
        self.current.assets.get(name).cloned()
    }

    pub fn asset_names(&self) -> Vec<String> {
        self.current.assets.keys().cloned().collect()
    }

    /// Execute an O(1) Copy-on-Write transaction command (`begin`, `commit`, `rollback`, `undo`, `redo`, `status`, `reset`).
    pub fn tx(&mut self, op: &str) -> Result<Value, String> {
        match op {
            "begin" => {
                // O(1) Arc clones; the history copies are at most MAX_UNDO_DEPTH pointers.
                self.tx_stack.push(TxFrame {
                    scene: self.current.clone(),
                    undo: self.undo_stack.clone(),
                    redo: self.redo_stack.clone(),
                });
                Ok(json!({ "ok": true, "op": "begin", "tx_depth": self.tx_stack.len() }))
            }
            "commit" => {
                if self.tx_stack.pop().is_none() {
                    return Err("no active transaction to commit".to_string());
                }
                Ok(json!({ "ok": true, "op": "commit", "tx_depth": self.tx_stack.len() }))
            }
            "rollback" => {
                let frame = self
                    .tx_stack
                    .pop()
                    .ok_or_else(|| "no active transaction to rollback".to_string())?;
                // Put back the history too, so rolled-back evals leave no undo steps behind.
                self.current = frame.scene;
                self.undo_stack = frame.undo;
                self.redo_stack = frame.redo;
                Ok(json!({
                    "ok": true,
                    "op": "rollback",
                    "tx_depth": self.tx_stack.len(),
                    "assets": self.asset_names()
                }))
            }
            "undo" => {
                let prev = self
                    .undo_stack
                    .pop_back()
                    .ok_or_else(|| "undo stack is empty".to_string())?;
                self.redo_stack.push(self.current.clone());
                self.current = prev;
                Ok(json!({
                    "ok": true,
                    "op": "undo",
                    "undo_depth": self.undo_stack.len(),
                    "assets": self.asset_names()
                }))
            }
            "redo" => {
                let next = self
                    .redo_stack
                    .pop()
                    .ok_or_else(|| "redo stack is empty".to_string())?;
                self.push_undo(self.current.clone());
                self.current = next;
                Ok(json!({
                    "ok": true,
                    "op": "redo",
                    "redo_depth": self.redo_stack.len(),
                    "assets": self.asset_names()
                }))
            }
            "reset" => {
                self.current = SceneSnapshot::default();
                self.tx_stack.clear();
                self.undo_stack.clear();
                self.redo_stack.clear();
                self.anon_counter = 0;
                Ok(json!({ "ok": true, "op": "reset", "assets": [] }))
            }
            "status" => Ok(json!({
                "seed": self.current.seed,
                "target": self.current.target,
                "tx_depth": self.tx_stack.len(),
                "undo_depth": self.undo_stack.len(),
                "redo_depth": self.redo_stack.len(),
                "assets": self.asset_names()
            })),
            other => Err(format!(
                "unknown tx op `{other}` — use begin, commit, rollback, undo, redo, status, or reset"
            )),
        }
    }

    /// Evaluate a `Rootcause-Pipe` script in the active CoW scene and return delta-first telemetry.
    pub fn eval_script(&mut self, script: &str) -> Result<EvalReport, String> {
        let program = parse_pipe(script).map_err(|e| e.to_string())?;
        // Push O(1) CoW undo snapshot before mutating state
        let prior = self.current.clone();
        let mut next_state = self.current.clone();
        let mut changed = Vec::new();

        for stmt in &program.statements {
            match stmt {
                Statement::Directive(call) => match call.name.as_str() {
                    "units" => {
                        let u = call
                            .pos(0)
                            .and_then(|v| v.as_str())
                            .unwrap_or("m");
                        if u != "m" && u != "meters" {
                            return Err(format!("canonical units must be \"m\", got `{u}`"));
                        }
                    }
                    "seed" => {
                        let s = call
                            .pos(0)
                            .and_then(|v| v.as_u64())
                            .ok_or_else(|| "seed(...) requires a non-negative integer".to_string())?;
                        next_state.seed = s;
                    }
                    "target" => {
                        let t_str = call
                            .pos(0)
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| "target(...) requires a string target".to_string())?;
                        next_state.target = EngineTarget::parse(t_str)
                            .ok_or_else(|| format!("unknown target `{t_str}`"))?;
                    }
                    "tex_res" => {
                        let r = call
                            .pos(0)
                            .and_then(|v| v.as_u64())
                            .ok_or_else(|| "tex_res(...) requires an integer pixel size".to_string())?;
                        next_state.tex_res = (r as u32).clamp(64, 2048);
                    }
                    other => return Err(format!("unknown directive `{other}`")),
                },
                Statement::Binding { name, pipeline } => {
                    let rec = evaluate_pipeline(
                        name,
                        pipeline,
                        next_state.seed,
                        next_state.target,
                        &next_state.assets,
                    )?;
                    changed.push(rec.summary());
                    Arc::make_mut(&mut next_state.assets).insert(name.clone(), Arc::new(rec));
                }
                Statement::Expr(pipeline) => {
                    self.anon_counter += 1;
                    let name = format!("asset_{}", self.anon_counter);
                    let rec = evaluate_pipeline(
                        &name,
                        pipeline,
                        next_state.seed,
                        next_state.target,
                        &next_state.assets,
                    )?;
                    changed.push(rec.summary());
                    Arc::make_mut(&mut next_state.assets).insert(name, Arc::new(rec));
                }
            }
        }

        self.push_undo(prior);
        self.redo_stack.clear();
        self.current = next_state;

        Ok(EvalReport {
            seed: self.current.seed,
            target: self.current.target,
            changed,
            total_assets: self.current.assets.len(),
            exported_files: Vec::new(),
        })
    }

    /// Inspect scene assets, biomechanical details, impostor audits, or compact DSL spec.
    pub fn inspect(&self, name: Option<&str>, detail: &str) -> Result<Value, String> {
        match detail {
            "species" => return Ok(json!({ "profiles": rootcause_flora::growth::catalog::profiles() })),
            "spec" => return Ok(json!({ "spec": ROOTCAUSE_PIPE_SPEC })),
            "gbnf" => return Ok(json!({ "gbnf": ROOTCAUSE_PIPE_GBNF })),
            "materials" => {
                return Ok(json!({
                    "llms_txt": hypbr_llms_txt(),
                    "cards": HYPBR_CATALOG
                }));
            }
            "jolteon" => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let bin = discover_jolteon_bin();
                    return Ok(json!({
                        "available": bin.is_some(),
                        "bin": bin.map(|p| p.display().to_string()),
                        "formats": ["jolteon_pt", "jolteon_fast", "jolteon_rt", "jolteon_sheet", "jolteon_turn6", "jolteon_street", "jolteon_air"]
                    }));
                }
                #[cfg(target_arch = "wasm32")]
                {
                    return Ok(json!({
                        "available": false,
                        "reason": "external jolteon CLI pipe runs on native targets; use Three.js WebGPU playground or jolteon-wasm in browser"
                    }));
                }
            }
            "list" => {
                let items: Vec<AssetSummary> =
                    self.current.assets.values().map(|a| a.summary()).collect();
                return Ok(json!({
                    "seed": self.current.seed,
                    "target": self.current.target,
                    "assets": items
                }));
            }
            _ => {}
        }

        let target_name = match name {
            Some(n) => n.to_string(),
            None => self
                .current
                .assets
                .keys()
                .next_back()
                .cloned()
                .ok_or_else(|| "scene is empty — call eval(...) first".to_string())?,
        };
        let rec = self
            .current
            .assets
            .get(&target_name)
            .ok_or_else(|| format!("asset `{target_name}` not found in scene"))?;

        match detail {
            "summary" | "" => {
                let aabb = rec.mesh.aabb();
                let mut val = json!({
                    "summary": rec.summary(),
                    "aabb_min": aabb.min.to_array(),
                    "aabb_max": aabb.max.to_array(),
                    "wood_manifold": rec.wood_manifold,
                    "floating_leaves": rec.floating_leaves,
                    "silhouette_iou": rec.silhouette_iou,
                    "lod_ratios": rec.lod_ratios
                });
                if !rec.lint.is_empty() {
                    val["lint"] = json!(rec.lint);
                }
                Ok(val)
            }
            "biomech" => Ok(json!({
                "name": rec.name,
                "biomech": rec.biomech,
                "equilibrium": rec.equilibrium,
                "skin_joints": rec.skin.joints.len(),
                "wind_max_sway_m": rec.wind.as_ref().map(|w| w.max_tip_sway_m),
                "wind_max_petiole_twist_deg": rec.wind.as_ref().map(|w| w.max_petiole_twist_deg),
                "pp2": rec.pp2.as_ref().map(|p| &p.metadata)
            })),
            "impostor" => {
                let imp = rec
                    .impostor
                    .as_ref()
                    .ok_or_else(|| format!("asset `{target_name}` has no baked impostor — pipe `| impostor(...)`"))?;
                Ok(serde_json::to_value(&imp.manifest).unwrap())
            }
            "smart_impostor" => {
                let simp = rec
                    .smart_impostor
                    .as_ref()
                    .ok_or_else(|| format!("asset `{target_name}` has no SmartImposter AABB bake — pipe `| smart_impostor(...)` or `| impostor(proxy=\"smart_aabb\")`"))?;
                Ok(serde_json::to_value(&simp.manifest).unwrap())
            }
            "lods" => {
                let ratios = if rec.lod_ratios.len() > 1 {
                    rec.lod_ratios.as_slice()
                } else {
                    &[1.0, 0.4, 0.15]
                };
                let (_, lod_meta) = build_lod_chain(&rec.name, &rec.mesh, ratios);
                Ok(serde_json::to_value(&lod_meta).unwrap())
            }
            query if query == "growth" || query.starts_with("growth/") => {
                let last = rec.growth_frames.len().checked_sub(1)
                    .ok_or("annual frames require grow_tree(..., record=true)")?;
                let year = match query.strip_prefix("growth/") {
                    Some(raw) => raw.parse::<usize>().map_err(|_| "invalid growth year")?,
                    None => last,
                };
                let frame = rec.growth_frames.get(year).ok_or("growth year outside recorded range")?;
                Ok(json!({ "year": year, "last_year": last, "frame": frame }))
            }
            "foliage" => {
                let tree = rec.skeleton.as_ref().ok_or("asset has no botanical skeleton")?;
                Ok(json!({
                    "palette": rootcause_flora::canopy_color::palette(tree.species, tree.season),
                    "reference": rootcause_flora::canopy_color::reference(tree.species),
                    "has_texture": rec.mesh.primitives.iter().any(|p| p.is_foliage && rec.mesh.materials[p.material_index].texture_index.is_some())
                }))
            }
            "branches" => {
                let skeleton = rec.skeleton.as_ref().ok_or("asset has no botanical skeleton")?;
                Ok(json!({ "species": skeleton.species, "segments": skeleton.segments }))
            }
            "skeleton" => Ok(json!({
                "name": rec.name,
                "segment_count": rec.skeleton.as_ref().map(|s| s.segments.len()).unwrap_or(0),
                "skin_joints": rec.skin.joints.len()
            })),
            "terrain" => {
                let ter = rec
                    .terrain
                    .as_ref()
                    .ok_or_else(|| format!("asset `{target_name}` is not a terrain asset"))?;
                let (_, min_z, max_z, ue5_z_scale) = ter.heightfield.encode_r16();
                let pbr_lib = rec
                    .atmo
                    .as_ref()
                    .and_then(|a| a.biome_world.as_deref())
                    .map(|bw| bw.pbr_materials.clone())
                    .or_else(|| ter.pbr.as_ref().map(|_| crate::PbrMaterialLibrary::default_shared()));
                Ok(json!({
                    "name": rec.name,
                    "grid": [ter.heightfield.width, ter.heightfield.height],
                    "cell_size_m": ter.heightfield.cell_size_m,
                    "origin_xy_m": ter.heightfield.origin_xy,
                    "tile_coords": ter.heightfield.tile_coords,
                    "world_size_m": ter.heightfield.world_size_m(),
                    "field_hash": format!("{:016x}", ter.heightfield.field_hash()),
                    "stats": ter.heightfield.stats(),
                    "ue5_z_scale_pct": ue5_z_scale,
                    "elevation_range_m": [min_z, max_z],
                    "mean_svf": ter.geomorph.mean_svf,
                    "max_upslope_area_m2": ter.geomorph.max_upslope_area_m2,
                    "is_desert": ter.is_desert,
                    "erosion": ter.erosion,
                    "creep": ter.creep,
                    "desert": ter.desert,
                    "ripples": ter.ripples,
                    "earthwork": ter.earthwork,
                    "lidar_csf": ter.lidar_csf,
                    "zero_drift_max_m": ter.zero_drift_max_m,
                    "hydraulic_erosion": ter.hydraulic_masks.as_ref().map(|m| json!({
                        "max_wear_m": m.max_wear_m,
                        "max_talus_m": m.max_talus_m,
                        "mean_delta_m": m.mean_delta_m
                    })),
                    "pbr_texture_res": ter.pbr.as_ref().map(|p| p.albedo.width),
                    "pbr_materials": pbr_lib.as_ref().map(|lib| json!({
                        "source_dir": lib.source_dir(),
                        "scanned_slots": lib.scanned_slot_count(),
                        "total_slots": crate::PbrMaterialSlot::ALL.len(),
                        "slots": lib.slot_infos()
                    }))
                }))
            }
            "geology" => {
                let geo = rec
                    .geology
                    .as_ref()
                    .ok_or_else(|| format!("asset `{target_name}` is not a geology/rock asset"))?;
                Ok(json!({
                    "name": rec.name,
                    "lithology": geo.lithology,
                    "manifold": rec.wood_manifold,
                    "watertight": rec.wood_manifold.is_watertight(),
                    "strata": geo.strata,
                    "open_joints": geo.joints.as_ref().map(|j| j.open_count),
                    "closed_veins": geo.joints.as_ref().map(|j| j.closed_vein_count),
                    "t_terminations": geo.total_t_terminations,
                    "moss": geo.moss,
                    "burial_depth_m": geo.burial_depth_m,
                    "cliff_anchors": geo.anchors
                }))
            }
            "ecology" => {
                let eco = rec
                    .eco
                    .as_ref()
                    .ok_or_else(|| format!("asset `{target_name}` is not an ecosystem asset"))?;
                Ok(json!({
                    "name": rec.name,
                    "summary": eco.summary,
                    "sample_instances": eco.instances.iter().take(5).collect::<Vec<_>>()
                }))
            }
            "atmosphere" => {
                let atmo = rec
                    .atmo
                    .as_ref()
                    .ok_or_else(|| format!("asset `{target_name}` is not an atmosphere/snow/water asset"))?;
                Ok(json!({
                    "name": rec.name,
                    "snow": atmo.snow.as_ref().map(|s| &s.report),
                    "clouds": atmo.clouds.as_ref().map(|c| &c.report),
                    "water": atmo.water.as_ref().map(|w| &w.report),
                    "road": atmo.road.as_ref().map(|r| &r.report),
                    "sky": asset_sky_export(rec, self.current.target)
                }))
            }
            "sky" => {
                let sky = asset_sky_export(rec, self.current.target)
                    .ok_or_else(|| format!("asset `{target_name}` has no physical sky/weather state"))?;
                serde_json::to_value(&sky).map_err(|e| format!("sky serialization error: {e}"))
            }
            "water" => {
                let water = rec
                    .atmo
                    .as_ref()
                    .and_then(|a| a.water.as_ref())
                    .ok_or_else(|| format!("asset `{target_name}` is not a water_network asset"))?;
                Ok(json!({
                    "name": rec.name,
                    "water": water.report
                }))
            }
            "road" => {
                let road = rec
                    .atmo
                    .as_ref()
                    .and_then(|a| a.road.as_ref())
                    .ok_or_else(|| format!("asset `{target_name}` is not a road_network asset"))?;
                Ok(json!({
                    "name": rec.name,
                    "road": road.report
                }))
            }
            "lookdev" => {
                let (_png, report) = render_lookdev_6frame_sheet(&rec.mesh, 224);
                Ok(json!({
                    "name": rec.name,
                    "lookdev": report
                }))
            }
            other => Err(format!(
                "unknown inspect detail `{other}` — use summary, biomech, impostor, skeleton, terrain, geology, ecology, atmosphere, sky, lookdev, materials, list, spec, or gbnf"
            )),
        }
    }

    /// Pure-memory export of a named asset in a single format (works identically on Native & WASM!).
    pub fn export_asset_bytes(
        &self,
        name: &str,
        format: &str,
        target_override: Option<EngineTarget>,
    ) -> Result<Vec<u8>, String> {
        let rec = self
            .current
            .assets
            .get(name)
            .ok_or_else(|| format!("asset `{name}` not found"))?;
        let target = target_override.unwrap_or(self.current.target);
        let meta = GlbMetadata {
            name: rec.name.clone(),
            species: rec.species.clone(),
            seed: rec.seed,
            age: rec.age,
            season: rec.season.clone(),
            lint_clean: rec.lint.is_empty(),
            pbr_tex_res: self.current.tex_res,
        };

        match format {
            "glb" => Ok(export_flora_glb_with_terrain_pbr(
                &rec.mesh,
                &rec.skin,
                rec.biomech.as_ref(),
                None,
                rec.terrain.as_ref().and_then(|t| t.pbr.as_ref()),
                &meta,
            )),
            "jolteon_glb" => {
                // Studio lookdev GLB for external `jolteon` path tracer:
                // 1. For water/road overlays, composite the underlying terrain underneath so dry ridges
                //    never appear as empty holes around rivers or roads.
                // 2. Uniformly scale large terrains (diag > 80m) into a 48m studio volume so jolteon's
                //    auto-camera stays well inside its 1000m ray far-clip (zero back-edge clipping).
                let is_overlay_composite = rec
                    .atmo
                    .as_ref()
                    .filter(|a| a.water.is_some() || a.road.is_some())
                    .and_then(|a| a.heightfield.as_ref())
                    .is_some();
                let mut preview_mesh = if let Some(hf) = rec
                    .atmo
                    .as_ref()
                    .filter(|a| a.water.is_some() || a.road.is_some())
                    .and_then(|a| a.heightfield.as_ref())
                {
                    let geo = GeomorphSuite::compute(hf);
                    let mut combined = hf.to_flora_mesh(
                        &format!("{}_terrain", rec.name),
                        Some(&geo.dinf.log_flow_area),
                        Some(&geo.svf),
                        false,
                    );
                    let mat_offset = combined.materials.len();
                    let tex_offset = combined.textures.len();
                    combined.textures.extend(rec.mesh.textures.clone());
                    for mut m in rec.mesh.materials.clone() {
                        if let Some(ti) = m.texture_index {
                            m.texture_index = Some(ti + tex_offset);
                        }
                        combined.materials.push(m);
                    }
                    for mut p in rec.mesh.primitives.clone() {
                        p.material_index += mat_offset;
                        combined.primitives.push(p);
                    }
                    combined
                } else {
                    rec.mesh.clone()
                };

                let aabb = preview_mesh.aabb();
                let ext = aabb.max - aabb.min;
                let diag = ext.length();
                if diag.is_finite() && diag > 80.0 && rec.skin.joints.is_empty() {
                    let s = 48.0 / diag;
                    let cx = 0.5 * (aabb.min.x + aabb.max.x);
                    let cy = 0.5 * (aabb.min.y + aabb.max.y);
                    let min_z = aabb.min.z;
                    for prim in &mut preview_mesh.primitives {
                        for v in &mut prim.vertices {
                            v.position[0] = (v.position[0] - cx) * s;
                            v.position[1] = (v.position[1] - cy) * s;
                            v.position[2] = (v.position[2] - min_z) * s;
                        }
                    }
                }
                let pbr_ref = if is_overlay_composite {
                    None
                } else {
                    rec.terrain.as_ref().and_then(|t| t.pbr.as_ref())
                };
                Ok(export_flora_glb_with_terrain_pbr(
                    &preview_mesh,
                    &rec.skin,
                    rec.biomech.as_ref(),
                    None,
                    pbr_ref,
                    &meta,
                ))
            }
            "wind_glb" => Ok(export_flora_glb_animated(
                &rec.mesh,
                &rec.skin,
                rec.biomech.as_ref(),
                rec.wind.as_ref(),
                &meta,
            )),
            "lod1_glb" | "lod2_glb" | "lod3_glb" => {
                let lvl = match format {
                    "lod1_glb" => 1usize,
                    "lod2_glb" => 2usize,
                    _ => 3usize,
                };
                let ratios = if rec.lod_ratios.len() > 1 {
                    rec.lod_ratios.as_slice()
                } else {
                    &[1.0, 0.4, 0.15]
                };
                let (lods, _) = build_lod_chain(&rec.name, &rec.mesh, ratios);
                let chosen = lods
                    .iter()
                    .find(|l| l.level == lvl)
                    .ok_or_else(|| format!("asset `{name}` does not define LOD{lvl}"))?;
                Ok(export_flora_glb(
                    &chosen.mesh,
                    &rec.skin,
                    rec.biomech.as_ref(),
                    &meta,
                ))
            }
            "lods_json" => {
                let ratios = if rec.lod_ratios.len() > 1 {
                    rec.lod_ratios.as_slice()
                } else {
                    &[1.0, 0.4, 0.15]
                };
                let (_, lod_meta) = build_lod_chain(&rec.name, &rec.mesh, ratios);
                Ok(serde_json::to_vec_pretty(&lod_meta).unwrap())
            }
            "foliage_png" => {
                let texture = rec.mesh.primitives.iter().filter(|p| p.is_foliage)
                    .find_map(|p| rec.mesh.materials[p.material_index].texture_index)
                    .and_then(|i| rec.mesh.textures.get(i)).ok_or("asset has no textured foliage in this season")?;
                Ok(crate::encode_rgba_png(texture.width, texture.height, &texture.rgba))
            }
            "quad_png" => Ok(render_quad_studio_png(
                &rec.mesh,
                &format!(
                    "{} SEED={} TRIS={} NM={} {}",
                    rec.name.to_ascii_uppercase(),
                    rec.seed,
                    rec.mesh.total_triangles(),
                    rec.wood_manifold.non_manifold_edges,
                    if rec.lint.is_empty() { "LINT=OK" } else { "LINT=WARN" }
                ),
                1024,
            )),
            "lookdev6_png" => Ok(render_lookdev_6frame_sheet(&rec.mesh, 320).0),
            "wind_sheet_png" => {
                let sim = rec
                    .wind
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` has no wind simulation — pipe `| wind(...)`"))?;
                let idxs = sample_contact_sheet_indices(sim.frames.len(), 8);
                let frames: Vec<_> = idxs
                    .into_iter()
                    .map(|fi| {
                        let f = &sim.frames[fi];
                        (f.time_s, f.gust_speed_mps, deform_mesh_for_frame(&rec.mesh, &rec.skin, f))
                    })
                    .collect();
                Ok(render_wind_contact_sheet_png(
                    &frames,
                    &format!("{} WIND SWAY={:.2}M", rec.name.to_ascii_uppercase(), sim.max_tip_sway_m),
                    320,
                ))
            }
            "pp2_pos_exr" => rec
                .pp2
                .as_ref()
                .map(|p| p.pos_idx_exr_bytes.clone())
                .ok_or_else(|| format!("asset `{name}` has no PP2 bake")),
            "pp2_dir_exr" => rec
                .pp2
                .as_ref()
                .map(|p| p.dir_ext_exr_bytes.clone())
                .ok_or_else(|| format!("asset `{name}` has no PP2 bake")),
            "impostor_albedo_png" => rec
                .impostor
                .as_ref()
                .map(|i| i.albedo_png.clone())
                .ok_or_else(|| format!("asset `{name}` has no impostor bake")),
            "impostor_normal_png" => rec
                .impostor
                .as_ref()
                .map(|i| i.normal_png.clone())
                .ok_or_else(|| format!("asset `{name}` has no impostor bake")),
            "impostor_depth_png" => rec
                .impostor
                .as_ref()
                .map(|i| i.depth_vis_png.clone())
                .ok_or_else(|| format!("asset `{name}` has no impostor bake")),
            "impostor_proxy_glb" => rec
                .impostor
                .as_ref()
                .map(|i| i.proxy_glb.clone())
                .ok_or_else(|| format!("asset `{name}` has no impostor bake")),
            "impostor_tangram_lut" => rec
                .impostor
                .as_ref()
                .map(|i| i.tangram_lut_bin.clone())
                .ok_or_else(|| format!("asset `{name}` has no impostor bake")),
            "impostor_json" => rec
                .impostor
                .as_ref()
                .map(|i| serde_json::to_vec_pretty(&i.manifest).unwrap())
                .ok_or_else(|| format!("asset `{name}` has no impostor bake")),
            "smart_impostor_albedo_png" => rec
                .smart_impostor
                .as_ref()
                .map(|s| s.albedo_cov_png.clone())
                .ok_or_else(|| format!("asset `{name}` has no SmartImposter bake")),
            "smart_impostor_normal_png" => rec
                .smart_impostor
                .as_ref()
                .map(|s| s.normal_trans_png.clone())
                .ok_or_else(|| format!("asset `{name}` has no SmartImposter bake")),
            "smart_impostor_depth_png" => rec
                .smart_impostor
                .as_ref()
                .map(|s| s.depth_thick_sky_snow_png.clone())
                .ok_or_else(|| format!("asset `{name}` has no SmartImposter bake")),
            "smart_impostor_box_glb" => rec
                .smart_impostor
                .as_ref()
                .map(|s| s.proxy_box_glb.clone())
                .ok_or_else(|| format!("asset `{name}` has no SmartImposter bake")),
            "smart_impostor_compare_png" => rec
                .smart_impostor
                .as_ref()
                .map(|s| s.comparison_png.clone())
                .ok_or_else(|| format!("asset `{name}` has no SmartImposter bake")),
            "smart_impostor_json" => rec
                .smart_impostor
                .as_ref()
                .map(|s| serde_json::to_vec_pretty(&s.manifest).unwrap())
                .ok_or_else(|| format!("asset `{name}` has no SmartImposter bake")),
            "smart_impostor_wgsl" => Ok(SMART_IMPOSTOR_WGSL.as_bytes().to_vec()),
            "smart_impostor_msl" => Ok(SMART_IMPOSTOR_MSL.as_bytes().to_vec()),
            "smart_impostor_hlsl" => Ok(SMART_IMPOSTOR_HLSL.as_bytes().to_vec()),
            "smart_impostor_glsl" => Ok(SMART_IMPOSTOR_GLSL.as_bytes().to_vec()),
            "terrain_diag_png" => {
                let ter = rec
                    .terrain
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` is not a terrain asset"))?;
                Ok(render_terrain_diagnostic_png(
                    &ter.heightfield,
                    &rec.mesh,
                    &ter.geomorph,
                    ter.is_desert,
                    384,
                ))
            }
            "height_exr" => {
                let ter = rec
                    .terrain
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` is not a terrain asset"))?;
                Ok(export_heightfield_exr(&ter.heightfield))
            }
            "height_r16" => {
                let ter = rec
                    .terrain
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` is not a terrain asset"))?;
                Ok(ter.heightfield.encode_r16().0)
            }
            "splat_png" => {
                let ter = rec
                    .terrain
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` is not a terrain asset"))?;
                if let Some(pbr) = &ter.pbr {
                    Ok(crate::encode_rgba_png(
                        pbr.splat.width,
                        pbr.splat.height,
                        &pbr.splat.rgba,
                    ))
                } else {
                    Ok(export_terrain_splat_png(
                        &ter.heightfield,
                        &ter.geomorph,
                        ter.is_desert,
                    ))
                }
            }
            "albedo_png" => {
                let pbr = rec
                    .terrain
                    .as_ref()
                    .and_then(|t| t.pbr.as_ref())
                    .ok_or_else(|| format!("asset `{name}` has no prebaked terrain PBR maps — use `alpine_massif(...)`"))?;
                Ok(crate::encode_rgba_png(
                    pbr.albedo.width,
                    pbr.albedo.height,
                    &pbr.albedo.rgba,
                ))
            }
            "normal_png" => {
                let pbr = rec
                    .terrain
                    .as_ref()
                    .and_then(|t| t.pbr.as_ref())
                    .ok_or_else(|| format!("asset `{name}` has no prebaked terrain PBR maps — use `alpine_massif(...)`"))?;
                Ok(crate::encode_rgba_png(
                    pbr.normal.width,
                    pbr.normal.height,
                    &pbr.normal.rgba,
                ))
            }
            "mr_png" => {
                let pbr = rec
                    .terrain
                    .as_ref()
                    .and_then(|t| t.pbr.as_ref())
                    .ok_or_else(|| format!("asset `{name}` has no prebaked terrain PBR maps — use `alpine_massif(...)`"))?;
                Ok(crate::encode_rgba_png(
                    pbr.metallic_roughness.width,
                    pbr.metallic_roughness.height,
                    &pbr.metallic_roughness.rgba,
                ))
            }
            "rrim_png" => {
                let ter = rec
                    .terrain
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` is not a terrain asset"))?;
                Ok(export_terrain_rrim_png(&ter.heightfield, &ter.geomorph))
            }
            "instances_json" => {
                let eco = rec
                    .eco
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` is not an ecosystem asset"))?;
                Ok(export_instances_json(&eco.instances, &eco.summary, target))
            }
            "instances_csv" => {
                let eco = rec
                    .eco
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` is not an ecosystem asset"))?;
                Ok(export_instances_csv(&eco.instances, target))
            }
            "instances_rcsi" => {
                let eco = rec
                    .eco
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` is not an ecosystem asset"))?;
                let (bytes, _species) = encode_rcsi_instances(&eco.instances, 55.0, 0.0);
                Ok(bytes)
            }
            "eco_map_png" => {
                let eco = rec
                    .eco
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` is not an ecosystem asset"))?;
                Ok(render_ecosystem_map_png(
                    &eco.heightfield,
                    &eco.geomorph,
                    &eco.instances,
                    &eco.cliffs,
                    512,
                ))
            }
            "snow_diag_png" => {
                let atmo = rec
                    .atmo
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` is not a snow asset"))?;
                let hf = atmo
                    .heightfield
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` has no snow heightfield"))?;
                let snow = atmo
                    .snow
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` has no snow simulation"))?;
                Ok(render_snow_diagnostic_png(hf, snow, 384))
            }
            "clouds_png" => {
                let clouds = rec
                    .atmo
                    .as_ref()
                    .and_then(|a| a.clouds.as_ref())
                    .ok_or_else(|| format!("asset `{name}` has no neural cloud field"))?;
                Ok(render_neural_clouds_png(clouds, 384, 256))
            }
            "water_diag_png" => {
                let atmo = rec
                    .atmo
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` is not a water asset"))?;
                let hf = atmo
                    .heightfield
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` has no water heightfield"))?;
                let water = atmo
                    .water
                    .as_ref()
                    .ok_or_else(|| format!("asset `{name}` has no water network"))?;
                Ok(render_water_diagnostic_png(hf, water, 384))
            }
            "cloud_wgsl" => Ok(build_grassi_cloud_mlp_512mac()
                .emit_wgsl("eval_grassi_cloud_mlp")
                .into_bytes()),
            "snow_sss_wgsl" => Ok(build_snow_sss_mlp()
                .emit_wgsl("eval_snow_sss_mlp")
                .into_bytes()),
            "impostor_relight_wgsl" => Ok(build_impostor_relight_mlp()
                .emit_wgsl("eval_impostor_relight_mlp")
                .into_bytes()),
            "sky_json" => {
                let sky = asset_sky_export(rec, target)
                    .ok_or_else(|| format!("asset `{name}` has no physical sky/weather state"))?;
                serde_json::to_vec_pretty(&sky).map_err(|e| format!("sky json error: {e}"))
            }
            "threejs_sky_glsl" => Ok(THREEJS_SKY_GLSL.as_bytes().to_vec()),
            "godot4_sky_gdshader" => Ok(GODOT4_SKY_GDSHADER.as_bytes().to_vec()),
            "sky_shader" => sky_shader_for_target(target)
                .map(|(_, src)| src.as_bytes().to_vec())
                .ok_or_else(|| {
                    format!("target `{target:?}` drives native sky components from `sky_json` without a custom shader")
                }),
            "street_air_png" => {
                let bw = rec
                    .atmo
                    .as_ref()
                    .and_then(|a| a.biome_world.as_deref())
                    .ok_or_else(|| {
                        format!(
                            "asset `{name}` is not a biome_world / planet_tile asset"
                        )
                    })?;
                Ok(render_biome_street_air_png(bw, 512, 320))
            }
            "weather_fjord_png" => Ok(render_weather_fjord_4way_png(560, 320, rec.seed)),
            other => Err(format!("unknown export format `{other}`")),
        }
    }

    /// Write requested asset export bundles to `out_dir` on disk (used by CLI `eval` & MCP `export`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn export_asset_to_dir(
        &self,
        name: &str,
        out_dir: &Path,
        target_override: Option<EngineTarget>,
        formats: &[String],
    ) -> Result<Vec<String>, String> {
        let rec = self
            .current
            .assets
            .get(name)
            .ok_or_else(|| format!("asset `{name}` not found"))?;
        std::fs::create_dir_all(out_dir).map_err(|e| format!("create_dir_all: {e}"))?;
        let target = target_override.unwrap_or(self.current.target);
        let mut written = Vec::new();

        let requested: Vec<String> = if formats.is_empty() {
            vec!["glb".to_string(), "quad_png".to_string(), "manifest".to_string()]
        } else {
            formats.to_vec()
        };

        for fmt in &requested {
            match fmt.as_str() {
                "glb" => {
                    let p = out_dir.join(format!("{name}.glb"));
                    let bytes = if rec.wind.is_some() {
                        self.export_asset_bytes(name, "wind_glb", Some(target))?
                    } else {
                        self.export_asset_bytes(name, "glb", Some(target))?
                    };
                    std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                    written.push(p.display().to_string());
                }
                "lods" => {
                    let ratios = if rec.lod_ratios.len() > 1 {
                        rec.lod_ratios.as_slice()
                    } else {
                        &[1.0, 0.4, 0.15]
                    };
                    let (lods, lod_meta) = build_lod_chain(&rec.name, &rec.mesh, ratios);
                    for lod in &lods {
                        let p = out_dir.join(format!("{name}_lod{}.glb", lod.level));
                        let lod_glb_meta = GlbMetadata {
                            name: rec.name.clone(),
                            species: rec.species.clone(),
                            seed: rec.seed,
                            age: rec.age,
                            season: rec.season.clone(),
                            lint_clean: rec.lint.is_empty(),
                            pbr_tex_res: self.current.tex_res,
                        };
                        let bytes = export_flora_glb(&lod.mesh, &rec.skin, rec.biomech.as_ref(), &lod_glb_meta);
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                    let pj = out_dir.join(format!("{name}_lods.json"));
                    std::fs::write(&pj, serde_json::to_string_pretty(&lod_meta).unwrap())
                        .map_err(|e| e.to_string())?;
                    written.push(pj.display().to_string());
                }
                "foliage_png" => {
                    let path = out_dir.join(format!("{name}_foliage.png"));
                    let png = self.export_asset_bytes(name, "foliage_png", Some(target))?;
                    std::fs::write(&path, png).map_err(|e| e.to_string())?;
                    written.push(path.display().to_string());
                }
                "quad_png" | "png" => {
                    let p = out_dir.join(format!("{name}_quad.png"));
                    let bytes = self.export_asset_bytes(name, "quad_png", Some(target))?;
                    std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                    written.push(p.display().to_string());
                }
                "lookdev6_png" | "lookdev6" => {
                    let p = out_dir.join(format!("{name}_lookdev6.png"));
                    let bytes = self.export_asset_bytes(name, "lookdev6_png", Some(target))?;
                    std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                    written.push(p.display().to_string());
                }
                "jolteon_pt"
                | "jolteon_fast"
                | "jolteon_rt"
                | "jolteon_sheet"
                | "jolteon_turn6"
                | "jolteon_street"
                | "jolteon_air" => {
                    let is_world_view = fmt == "jolteon_street" || fmt == "jolteon_air";
                    let (mode, sheet, suffix) = match fmt.as_str() {
                        "jolteon_pt" => ("pt", None, "jolteon_pt"),
                        "jolteon_fast" => ("fast", None, "jolteon_fast"),
                        "jolteon_rt" => ("realtime", None, "jolteon_rt"),
                        "jolteon_sheet" => ("fast", Some("4view".to_string()), "jolteon_4view"),
                        "jolteon_street" => ("pt", None, "jolteon_street"),
                        "jolteon_air" => ("pt", None, "jolteon_air"),
                        _ => ("fast", Some("turn6".to_string()), "jolteon_turn6"),
                    };
                    let mut opts = JolteonRenderOptions::for_species(&rec.species, mode);
                    opts.sheet = sheet;
                    let glb = self.export_asset_bytes(name, "jolteon_glb", Some(target))?;
                    let p = out_dir.join(format!("{name}_{suffix}.png"));
                    let rep = if is_world_view {
                        let bw = rec
                            .atmo
                            .as_ref()
                            .and_then(|a| a.biome_world.as_deref())
                            .ok_or_else(|| {
                                format!("asset `{name}` is not a biome_world — use `jolteon_pt` for general assets")
                            })?;
                        opts.res = "768x480".to_string();
                        opts.spp = 32;
                        let aabb = rec.mesh.aabb();
                        let view = if fmt == "jolteon_air" { "air" } else { "street" };
                        render_jolt_scene_with_jolteon(
                            &glb,
                            bw,
                            aabb.min.to_array(),
                            aabb.max.to_array(),
                            view,
                            &p,
                            &opts,
                        )?
                    } else {
                        render_glb_with_jolteon(&glb, &p, &opts)?
                    };
                    let rj = out_dir.join(format!("{name}_{suffix}.json"));
                    std::fs::write(&rj, serde_json::to_string_pretty(&rep).unwrap())
                        .map_err(|e| e.to_string())?;
                    written.push(p.display().to_string());
                    written.push(rj.display().to_string());
                }
                "wind_sheet" | "wind_sheet_png" => {
                    if rec.wind.is_some() {
                        let p = out_dir.join(format!("{name}_wind_sheet.png"));
                        let bytes = self.export_asset_bytes(name, "wind_sheet_png", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "pp2" => {
                    if let Some(pp2) = &rec.pp2 {
                        let p1 = out_dir.join(&pp2.metadata.pos_idx_exr);
                        let p2 = out_dir.join(&pp2.metadata.dir_ext_exr);
                        let pj = out_dir.join(format!("{name}_pp2.json"));
                        std::fs::write(&p1, &pp2.pos_idx_exr_bytes).map_err(|e| e.to_string())?;
                        std::fs::write(&p2, &pp2.dir_ext_exr_bytes).map_err(|e| e.to_string())?;
                        std::fs::write(&pj, serde_json::to_string_pretty(&pp2.metadata).unwrap())
                            .map_err(|e| e.to_string())?;
                        written.push(p1.display().to_string());
                        written.push(p2.display().to_string());
                        written.push(pj.display().to_string());
                    }
                }
                "impostor" => {
                    if let Some(imp) = &rec.impostor {
                        let pa = out_dir.join(&imp.manifest.textures.albedo_coverage);
                        let pn = out_dir.join(&imp.manifest.textures.normal_spread);
                        let pd = out_dir.join(&imp.manifest.textures.depth_skyvis);
                        let pg = out_dir.join(&imp.manifest.proxy_glb);
                        let pl = out_dir.join(&imp.manifest.tangram_lut_bin);
                        let pj = out_dir.join(format!("{name}.impostor.json"));
                        let (sh_name, sh_src) = impostor_shader_for_target(target);
                        let ps = out_dir.join(sh_name);
                        std::fs::write(&pa, &imp.albedo_png).map_err(|e| e.to_string())?;
                        std::fs::write(&pn, &imp.normal_png).map_err(|e| e.to_string())?;
                        std::fs::write(&pd, &imp.depth_vis_png).map_err(|e| e.to_string())?;
                        std::fs::write(&pg, &imp.proxy_glb).map_err(|e| e.to_string())?;
                        std::fs::write(&pl, &imp.tangram_lut_bin).map_err(|e| e.to_string())?;
                        std::fs::write(&pj, serde_json::to_string_pretty(&imp.manifest).unwrap())
                            .map_err(|e| e.to_string())?;
                        std::fs::write(&ps, sh_src).map_err(|e| e.to_string())?;
                        written.extend([pa, pn, pd, pg, pl, pj, ps].into_iter().map(|p| p.display().to_string()));
                    }
                }
                "smart_impostor" => {
                    if let Some(simp) = &rec.smart_impostor {
                        let pa = out_dir.join(&simp.manifest.files.albedo_cov);
                        let pn = out_dir.join(&simp.manifest.files.normal_trans);
                        let pd = out_dir.join(&simp.manifest.files.depth_thick_sky_snow);
                        let pg = out_dir.join(&simp.manifest.files.proxy_box_glb);
                        let pc = out_dir.join(format!("{name}_smart_compare.png"));
                        let pj = out_dir.join(format!("{name}.smart_impostor.json"));
                        let sw = out_dir.join(&simp.manifest.files.shader_wgsl);
                        let sm = out_dir.join(&simp.manifest.files.shader_msl);
                        let sh = out_dir.join(&simp.manifest.files.shader_hlsl);
                        let sg = out_dir.join(&simp.manifest.files.shader_glsl);
                        std::fs::write(&pa, &simp.albedo_cov_png).map_err(|e| e.to_string())?;
                        std::fs::write(&pn, &simp.normal_trans_png).map_err(|e| e.to_string())?;
                        std::fs::write(&pd, &simp.depth_thick_sky_snow_png).map_err(|e| e.to_string())?;
                        std::fs::write(&pg, &simp.proxy_box_glb).map_err(|e| e.to_string())?;
                        std::fs::write(&pc, &simp.comparison_png).map_err(|e| e.to_string())?;
                        std::fs::write(&pj, serde_json::to_string_pretty(&simp.manifest).unwrap())
                            .map_err(|e| e.to_string())?;
                        std::fs::write(&sw, SMART_IMPOSTOR_WGSL).map_err(|e| e.to_string())?;
                        std::fs::write(&sm, SMART_IMPOSTOR_MSL).map_err(|e| e.to_string())?;
                        std::fs::write(&sh, SMART_IMPOSTOR_HLSL).map_err(|e| e.to_string())?;
                        std::fs::write(&sg, SMART_IMPOSTOR_GLSL).map_err(|e| e.to_string())?;
                        written.extend(
                            [pa, pn, pd, pg, pc, pj, sw, sm, sh, sg]
                                .into_iter()
                                .map(|p| p.display().to_string()),
                        );
                    }
                }
                "smart_impostor_compare_png" => {
                    if rec.smart_impostor.is_some() {
                        let p = out_dir.join(format!("{name}_smart_compare.png"));
                        let bytes = self.export_asset_bytes(name, "smart_impostor_compare_png", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "terrain_diag_png" | "terrain_diag" => {
                    if rec.terrain.is_some() {
                        let p = out_dir.join(format!("{name}_terrain_diag.png"));
                        let bytes = self.export_asset_bytes(name, "terrain_diag_png", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "height_exr" => {
                    if rec.terrain.is_some() {
                        let p = out_dir.join(format!("{name}_height.exr"));
                        let bytes = self.export_asset_bytes(name, "height_exr", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "height_r16" => {
                    if rec.terrain.is_some() {
                        let p = out_dir.join(format!("{name}_height.r16"));
                        let bytes = self.export_asset_bytes(name, "height_r16", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "splat_png" => {
                    if rec.terrain.is_some() {
                        let p = out_dir.join(format!("{name}_splat.png"));
                        let bytes = self.export_asset_bytes(name, "splat_png", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "rrim_png" => {
                    if rec.terrain.is_some() {
                        let p = out_dir.join(format!("{name}_rrim.png"));
                        let bytes = self.export_asset_bytes(name, "rrim_png", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "albedo_png" => {
                    if rec.terrain.as_ref().and_then(|t| t.pbr.as_ref()).is_some() {
                        let p = out_dir.join(format!("{name}_albedo.png"));
                        let bytes = self.export_asset_bytes(name, "albedo_png", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "normal_png" => {
                    if rec.terrain.as_ref().and_then(|t| t.pbr.as_ref()).is_some() {
                        let p = out_dir.join(format!("{name}_normal.png"));
                        let bytes = self.export_asset_bytes(name, "normal_png", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "mr_png" => {
                    if rec.terrain.as_ref().and_then(|t| t.pbr.as_ref()).is_some() {
                        let p = out_dir.join(format!("{name}_mr.png"));
                        let bytes = self.export_asset_bytes(name, "mr_png", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "terrain_bundle" => {
                    if let Some(ter) = &rec.terrain {
                        let mut subs = vec!["glb", "terrain_diag_png", "height_exr", "height_r16", "splat_png", "rrim_png"];
                        if ter.pbr.is_some() {
                            subs.extend(["albedo_png", "normal_png", "mr_png"]);
                        }
                        for sub in subs {
                            let sub_files = self.export_asset_to_dir(name, out_dir, Some(target), &[sub.to_string()])?;
                            written.extend(sub_files);
                        }
                    }
                }
                "instances_json" => {
                    if rec.eco.is_some() {
                        let p = out_dir.join(format!("{name}_instances.json"));
                        let bytes = self.export_asset_bytes(name, "instances_json", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "instances_csv" => {
                    if rec.eco.is_some() {
                        let p = out_dir.join(format!("{name}_instances.csv"));
                        let bytes = self.export_asset_bytes(name, "instances_csv", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "instances_rcsi" => {
                    if rec.eco.is_some() {
                        let p = out_dir.join(format!("{name}_instances.rcsi"));
                        let bytes = self.export_asset_bytes(name, "instances_rcsi", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "eco_map_png" => {
                    if rec.eco.is_some() {
                        let p = out_dir.join(format!("{name}_eco_map.png"));
                        let bytes = self.export_asset_bytes(name, "eco_map_png", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "snow_diag_png" => {
                    if rec.atmo.as_ref().and_then(|a| a.snow.as_ref()).is_some() {
                        let p = out_dir.join(format!("{name}_snow_diag.png"));
                        let bytes = self.export_asset_bytes(name, "snow_diag_png", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "clouds_png" => {
                    if rec.atmo.as_ref().and_then(|a| a.clouds.as_ref()).is_some() {
                        let p = out_dir.join(format!("{name}_clouds.png"));
                        let bytes = self.export_asset_bytes(name, "clouds_png", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "water_diag_png" | "water_diag" => {
                    if rec.atmo.as_ref().and_then(|a| a.water.as_ref()).is_some() {
                        let p = out_dir.join(format!("{name}_water_diag.png"));
                        let bytes = self.export_asset_bytes(name, "water_diag_png", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "street_air_png" | "street_air" => {
                    if rec.atmo.as_ref().and_then(|a| a.biome_world.as_ref()).is_some() {
                        let p = out_dir.join(format!("{name}_street_air.png"));
                        let bytes = self.export_asset_bytes(name, "street_air_png", Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "weather_fjord_png" | "weather_fjord" => {
                    let p = out_dir.join(format!("{name}_weather_fjord.png"));
                    let bytes = self.export_asset_bytes(name, "weather_fjord_png", Some(target))?;
                    std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                    written.push(p.display().to_string());
                }
                "neural_wgsl" => {
                    for (fname, fmt) in [
                        ("grassi_neural_clouds_512mac.wgsl", "cloud_wgsl"),
                        ("snow_sss_mlp.wgsl", "snow_sss_wgsl"),
                        ("impostor_relight_mlp.wgsl", "impostor_relight_wgsl"),
                    ] {
                        let p = out_dir.join(fname);
                        let bytes = self.export_asset_bytes(name, fmt, Some(target))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "sky_json" => {
                    if let Some(sky) = asset_sky_export(rec, target) {
                        let p = out_dir.join(format!("{name}_sky.json"));
                        let bytes = serde_json::to_vec_pretty(&sky)
                            .map_err(|e| format!("sky json error: {e}"))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                    }
                }
                "sky" => {
                    if let Some(sky) = asset_sky_export(rec, target) {
                        let p = out_dir.join(format!("{name}_sky.json"));
                        let bytes = serde_json::to_vec_pretty(&sky)
                            .map_err(|e| format!("sky json error: {e}"))?;
                        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
                        written.push(p.display().to_string());
                        if let Some((sh_name, sh_src)) = sky_shader_for_target(target) {
                            let ps = out_dir.join(sh_name);
                            std::fs::write(&ps, sh_src).map_err(|e| e.to_string())?;
                            written.push(ps.display().to_string());
                        }
                    }
                }
                "world_bundle" => {
                    for sub in [
                        "glb",
                        "instances_json",
                        "instances_csv",
                        "eco_map_png",
                        "snow_diag_png",
                        "water_diag_png",
                        "clouds_png",
                        "sky",
                        "neural_wgsl",
                    ] {
                        let sub_files = self.export_asset_to_dir(name, out_dir, Some(target), &[sub.to_string()])?;
                        written.extend(sub_files);
                    }
                }
                "manifest" => {
                    let pm = out_dir.join("rootcause_manifest.json");
                    let manifest_json = render_manifest_json(
                        rec.seed,
                        target,
                        written
                            .iter()
                            .filter_map(|p| Path::new(p).file_name().and_then(|n| n.to_str()))
                            .map(|s| s.to_string())
                            .collect(),
                    );
                    std::fs::write(&pm, manifest_json).map_err(|e| e.to_string())?;
                    written.push(pm.display().to_string());
                }
                other => return Err(format!("unknown export bundle format `{other}`")),
            }
        }

        Ok(written)
    }
}

/// Derive the cross-engine [`PhysicalSkyExport`] payload for any asset carrying physical
/// weather (`biome_world`), neural volumetric clouds, or snowpack lighting.
fn asset_sky_export(rec: &AssetRecord, target: EngineTarget) -> Option<PhysicalSkyExport> {
    let atmo = rec.atmo.as_ref()?;
    if let Some(bw) = atmo.biome_world.as_deref() {
        return Some(bw.weather.to_sky_export(target));
    }
    if let Some(clouds) = atmo.clouds.as_ref() {
        let mut w = WorldWeather::from_preset(WeatherPreset::Fair, rec.seed);
        w.cloud_cover = (clouds.report.cloud_coverage_pct / 100.0).clamp(0.0, 1.0);
        w.sun_elev_deg = clouds.sun_dir.z.clamp(-1.0, 1.0).asin().to_degrees().clamp(-12.0, 89.0);
        w.sun_az_deg = clouds.sun_dir.y.atan2(clouds.sun_dir.x).to_degrees().rem_euclid(360.0);
        w.refresh_physical_sky();
        return Some(w.to_sky_export(target));
    }
    if let Some(snow) = atmo.snow.as_ref() {
        let preset = if snow.report.lighting.whiteout_extinction_m < 250.0 {
            WeatherPreset::FogWhiteout
        } else {
            WeatherPreset::WinterSnow
        };
        let mut w = WorldWeather::from_preset(preset, rec.seed);
        w.snow_load = (snow.report.snow_covered_pct / 100.0).clamp(0.0, 1.0);
        w.fog_density = (1.0 / snow.report.lighting.whiteout_extinction_m.max(20.0)).clamp(0.00042, 0.02);
        w.refresh_physical_sky();
        return Some(w.to_sky_export(target));
    }
    None
}

fn evaluate_pipeline(
    name: &str,
    pipeline: &Pipeline,
    default_seed: u64,
    target: EngineTarget,
    scene_assets: &BTreeMap<String, Arc<AssetRecord>>,
) -> Result<AssetRecord, String> {
    let head = pipeline
        .stages
        .first()
        .ok_or_else(|| "empty pipeline".to_string())?;

    if head.name == "leaf" {
        let preset_str = head
            .pos(0)
            .or_else(|| head.kw("preset"))
            .and_then(|v| v.as_str())
            .unwrap_or("oak");
        let preset = LeafPreset::parse(preset_str)
            .ok_or_else(|| format!("unknown leaf preset `{preset_str}`"))?;
        let mut params = SuperformulaParams::preset(preset);
        if let Some(m) = head.kw("margin").and_then(|v| v.as_str()) {
            params.margin = LeafMargin::parse(m)
                .ok_or_else(|| format!("unknown leaf margin `{m}`"))?;
        }
        let seed = head.kw("seed").and_then(|v| v.as_u64()).unwrap_or(default_seed);
        let leaf = generate_leaf3d(&params, seed);
        return Ok(AssetRecord {
            name: name.to_string(),
            species: format!("leaf_{}", preset.slug()),
            seed,
            age: 1.0,
            season: "summer".to_string(),
            mesh: leaf.mesh,
            skeleton: None,
            growth_frames: Vec::new(),
            wood_manifold: ManifoldReport::default(),
            floating_leaves: None,
            silhouette_iou: None,
            biomech: None,
            equilibrium: None,
            skin: SkinRig {
                joints: Vec::new(),
                segment_to_joint: Vec::new(),
            },
            wind: None,
            pp2: None,
            impostor: None,
        smart_impostor: None,
            terrain: None,
            geology: None,
            eco: None,
            atmo: None,
            lod_ratios: vec![1.0],
            lint: Vec::new(),
        });
    }

    if head.name == "rock" {
        return evaluate_rock_pipeline(name, pipeline, default_seed);
    }
    if head.name == "extract_cliffs" {
        return evaluate_extract_cliffs_pipeline(name, pipeline, default_seed, scene_assets);
    }
    if head.name == "ecosystem" {
        return evaluate_ecosystem_pipeline(name, pipeline, default_seed, scene_assets);
    }
    if head.name == "snow_field" {
        return evaluate_snow_pipeline(name, pipeline, default_seed, scene_assets);
    }
    if head.name == "water_network" {
        return evaluate_water_pipeline(name, pipeline, default_seed, scene_assets);
    }
    if head.name == "road_network" {
        return evaluate_road_pipeline(name, pipeline, default_seed, scene_assets);
    }
    if head.name == "neural_clouds" {
        return evaluate_clouds_pipeline(name, pipeline, default_seed);
    }
    if head.name == "biome_world" || head.name == "planet_tile" {
        return evaluate_biome_world_pipeline(name, pipeline, default_seed);
    }

    if head.name == "uplift_ridge"
        || head.name == "alpine_massif"
        || head.name == "world_tile"
        || head.name == "import_heightmap"
        || head.name == "desert_dunes"
        || head.name == "lidar_csf"
    {
        return evaluate_terrain_pipeline(name, pipeline, default_seed);
    }

    let annual = match (head.name.as_str(), head.kw("growth")) {
        ("grow_tree", _) => true,
        ("tree", Some(value)) => match value.as_str() {
            Some("annual") => true,
            Some("preset") => false,
            _ => return Err("tree growth must be annual or preset".into()),
        },
        _ => false,
    };
    if !annual && head.name != "tree" && head.name != "understory" {
        return Err(format!(
            "pipeline must start with `tree`, `grow_tree`, `understory`, `leaf`, `rock`, `extract_cliffs`, `uplift_ridge`, `alpine_massif`, `world_tile`, `import_heightmap`, `desert_dunes`, `lidar_csf`, `ecosystem`, `snow_field`, `water_network`, `road_network`, or `neural_clouds`, got `{}`",
            head.name
        ));
    }

    let sp_str = head
        .pos(0)
        .or_else(|| head.kw("species"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| "tree(...) requires a species string (scots_pine, european_beech, banana)".to_string())?;
    let species = SpeciesPreset::parse(sp_str)
        .ok_or_else(|| format!("unknown species `{sp_str}`"))?;
    let seed = head.kw("seed").and_then(|v| v.as_u64()).unwrap_or(default_seed);
    let mut params = TreeParams::preset(species, seed);

    if let Some(age) = head.kw("age").and_then(|v| v.as_f32()) {
        params.age = age.clamp(0.05, 1.0);
    }
    if let Some(h) = head.kw("height").and_then(|v| v.as_f32()) {
        params.height_m = Some(h.max(0.20));
    }
    if let Some(s) = head.kw("season").and_then(|v| v.as_str()) {
        params.season = Season::parse(s).ok_or_else(|| format!("unknown season `{s}`"))?;
    }
    if let Some(st) = head.kw("stratum").and_then(|v| v.as_str()) {
        params.stratum = ForestStratum::parse(st).ok_or_else(|| format!("unknown stratum `{st}`"))?;
    }
    if let Some(sl) = head.kw("snow_load").and_then(|v| v.as_f32()) {
        params.snow_load = sl.clamp(0.0, 1.0);
    }
    if !annual {
        params.scots_pine_habit = scots_pine_habit(head, species)?;
    }

    if annual {
        for arg in &head.args {
            if let Some(key) = &arg.name {
                if !(head.name == "tree" && key == "growth") && !matches!(key.as_str(), "species" | "seed" | "years" | "sag" | "record" | "season") {
                    return Err(format!("grow_tree does not support `{key}`"));
                }
            }
        }
    }
    let mut min_safety = 4.0f32;
    let mut max_joints = 128usize;
    let mut wind_cfg: Option<(WindParams, bool)> = None; // (params, bake_pp2)
    let mut impostor_cfg: Option<ImpostorBakeConfig> = None;
    let mut smart_impostor_cfg: Option<(u32, u32)> = None; // (grid_side, cell_px)
    let mut lod_ratios = vec![1.0f32];

    for stage in &pipeline.stages[1..] {
        match stage.name.as_str() {
            "guide_blueprint" | "leaves" if annual => {
                return Err(format!("grow_tree does not support the `{}` stage", stage.name));
            }
            "guide_blueprint" => {
                let h = params.height_m.unwrap_or(14.0);
                if stage.kw("demo").and_then(|v| v.as_bool()).unwrap_or(false) {
                    params.dual_view = Some(DualViewBlueprint::scots_pine_benchmark(h));
                } else {
                    #[cfg(not(target_arch = "wasm32"))]
                    if let Some(front_file) = stage.kw("front").and_then(|v| v.as_str()) {
                        if let Ok(front_svg) = std::fs::read_to_string(front_file) {
                            let front = OrthoMask::from_svg(&front_svg, 96, 96)?;
                            let top = stage
                                .kw("top")
                                .and_then(|v| v.as_str())
                                .and_then(|p| std::fs::read_to_string(p).ok())
                                .and_then(|s| OrthoMask::from_svg(&s, 96, 96).ok());
                            let hw = h * 0.44;
                            params.dual_view = Some(DualViewBlueprint {
                                name: front_file.to_string(),
                                bounds_min: glam::Vec3::new(-hw, -hw, 0.0),
                                bounds_max: glam::Vec3::new(hw, hw, h),
                                front,
                                top,
                            });
                        } else {
                            // Graceful fallback to built-in benchmark if referenced SVG path is illustrative
                            params.dual_view = Some(DualViewBlueprint::scots_pine_benchmark(h));
                        }
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        params.dual_view = Some(DualViewBlueprint::scots_pine_benchmark(h));
                    }
                }
            }
            "leaves" => {
                if let Some(m) = stage.kw("mode").and_then(|v| v.as_str()) {
                    params.leaf_mode =
                        LeafMode::parse(m).ok_or_else(|| format!("unknown leaves mode `{m}`"))?;
                }
                if let Some(s) = stage.kw("season").and_then(|v| v.as_str()) {
                    params.season =
                        Season::parse(s).ok_or_else(|| format!("unknown season `{s}`"))?;
                }
                if let Some(sl) = stage.kw("snow_load").and_then(|v| v.as_f32()) {
                    params.snow_load = sl.clamp(0.0, 1.0);
                }
            }
            "auto_rig" => {
                if let Some(b) = stage.kw("buckling_margin").and_then(|v| v.as_f32()) {
                    min_safety = b.max(1.0);
                }
                if let Some(j) = stage.kw("max_joints").and_then(|v| v.as_u32()) {
                    max_joints = (j as usize).clamp(4, 256);
                }
            }
            "wind" => {
                let mut wp = WindParams {
                    seed,
                    ..WindParams::default()
                };
                if let Some(m) = stage.kw("mean_mps").and_then(|v| v.as_f32()) {
                    wp.mean_speed_mps = m.max(0.0);
                }
                if let Some(g) = stage.kw("gust_mps").and_then(|v| v.as_f32()) {
                    wp.gust_speed_mps = g.max(0.0);
                }
                if let Some(d) = stage.kw("duration_s").and_then(|v| v.as_f32()) {
                    wp.duration_s = d.clamp(0.5, 12.0);
                }
                let pp2 = stage
                    .kw("mode")
                    .and_then(|v| v.as_str())
                    .map(|m| m.contains("pivot_painter"))
                    .unwrap_or(true);
                wind_cfg = Some((wp, pp2));
            }
            "lods" => {
                if let Some(ratios) = stage.kw("ratios").and_then(|v| v.as_f32_list()) {
                    if !ratios.is_empty() {
                        lod_ratios = ratios;
                    }
                }
            }
            "impostor" => {
                let mut cfg = ImpostorBakeConfig::default();
                if let Some(v) = stage.kw("views").and_then(|v| v.as_u32()) {
                    cfg.grid_side = ((v as f32).sqrt().round() as u32).clamp(4, 16);
                }
                if let Some(c) = stage.kw("cell_px").and_then(|v| v.as_u32()) {
                    cfg.cell_px = c.clamp(32, 256);
                } else {
                    cfg.cell_px = 64; // crisp fast default for interactive agent loops
                }
                if let Some(p) = stage.kw("proxy").and_then(|v| v.as_str()) {
                    cfg.proxy = ImpostorProxyKind::parse(p)
                        .ok_or_else(|| format!("unknown impostor proxy `{p}`"))?;
                }
                if let Some(b) = stage.kw("parallax").and_then(|v| v.as_bool()) {
                    cfg.depth_parallax = b;
                }
                if let Some(b) = stage.kw("normal_spread").and_then(|v| v.as_bool()) {
                    cfg.bake_normal_spread = b;
                }
                if let Some(b) = stage.kw("coverage_mips").and_then(|v| v.as_bool()) {
                    cfg.coverage_preserving_mips = b;
                }
                if cfg.proxy == ImpostorProxyKind::SmartAabb {
                    smart_impostor_cfg = Some((cfg.grid_side, cfg.cell_px));
                }
                impostor_cfg = Some(cfg);
            }
            "smart_impostor" => {
                let grid_side = stage
                    .kw("views")
                    .and_then(|v| v.as_u32())
                    .map(|v| ((v as f32).sqrt().round() as u32).clamp(4, 12))
                    .unwrap_or(8);
                let cell_px = stage
                    .kw("cell_px")
                    .and_then(|v| v.as_u32())
                    .map(|c| c.clamp(32, 256))
                    .unwrap_or(96);
                smart_impostor_cfg = Some((grid_side, cell_px));
            }
            other => return Err(format!("unknown pipe stage `{other}`")),
        }
    }

    let (mut flora, growth_frames) = if annual {
        let years = match head.kw("years") {
            None => 60,
            Some(rootcause_core::ArgValue::Num(n)) if n.fract() == 0. && (0.0..=60.0).contains(n) => *n as u8,
            _ => return Err("years must be an integer in 0..=60".into()),
        };
        let flag = |key, default| head.kw(key).map_or(Ok(default), |v| v.as_bool().ok_or_else(|| format!("{key} must be boolean")));
        params.age = years as f32 / 60.;
        grow_tree(species, seed, years, flag("sag", true)?, flag("record", false)?, params.season)?
    } else {
        (generate_flora(&params), Vec::new())
    };
    let rig = build_biomech_rig(&flora.skeleton);
    let eq = verify_static_equilibrium(&rig, &flora.skeleton);
    let skin = build_skin_rig(&flora.skeleton, max_joints);
    let mut lint = lint_skeleton(name, &flora.skeleton, min_safety);

    let mut wind_sim = None;
    let mut pp2_bundle = None;
    if let Some((wp, bake_pp2)) = wind_cfg {
        wind_sim = Some(simulate_quigley_wind(&flora.skeleton, &rig, &wp));
        if bake_pp2 {
            pp2_bundle = Some(bake_pivot_painter_2(
                &mut flora.mesh,
                &flora.skeleton,
                &rig,
                target,
                name,
            ));
        }
    }

    let season_str = format!("{:?}", params.season).to_lowercase();
    let mut imp_bundle = None;
    if let Some(icfg) = impostor_cfg {
        let bundle = export_impostor_bundle(
            &flora.mesh,
            name,
            species.slug(),
            seed,
            params.age,
            &season_str,
            &icfg,
            target,
        );
        lint.extend(bundle.lint_issues.iter().cloned());
        imp_bundle = Some(bundle);
    }
    let smart_imp_bundle = smart_impostor_cfg.map(|(grid_side, cell_px)| {
        export_smart_impostor_bundle(
            &flora.mesh,
            name,
            species.slug(),
            seed,
            params.age,
            &season_str,
            grid_side,
            cell_px,
        )
    });

    Ok(AssetRecord {
        name: name.to_string(),
        species: species.slug().to_string(),
        seed,
        age: params.age,
        season: season_str,
        mesh: flora.mesh,
        skeleton: Some(flora.skeleton),
        growth_frames,
        wood_manifold: flora.wood_manifold,
        floating_leaves: Some(flora.floating_leaves),
        silhouette_iou: flora.silhouette_iou,
        biomech: Some(rig),
        equilibrium: Some(eq),
        skin,
        wind: wind_sim,
        pp2: pp2_bundle,
        impostor: imp_bundle,
        smart_impostor: smart_imp_bundle,
        terrain: None,
        geology: None,
        eco: None,
        atmo: None,
        lod_ratios,
        lint,
    })
}

fn evaluate_rock_pipeline(
    name: &str,
    pipeline: &Pipeline,
    default_seed: u64,
) -> Result<AssetRecord, String> {
    let head = &pipeline.stages[0];
    let preset_str = head
        .pos(0)
        .or_else(|| head.kw("preset"))
        .and_then(|v| v.as_str())
        .unwrap_or("granite");
    let preset = RockPreset::parse(preset_str)
        .ok_or_else(|| format!("unknown rock preset `{preset_str}`"))?;
    let seed = head.kw("seed").and_then(|v| v.as_u64()).unwrap_or(default_seed);
    let mut params = RockParams::preset(preset, seed);

    if let Some(sz) = head.kw("size_m").and_then(|v| v.as_f32()) {
        params.size_m = sz.clamp(0.4, 60.0);
    }
    if let Some(j) = head.kw("joints").and_then(|v| v.as_u32()) {
        params.joint_families = (j as usize).min(3);
    }
    if let Some(s) = head.kw("strike").and_then(|v| v.as_f32()) {
        params.strata.strike_deg = s;
    }
    if let Some(d) = head.kw("dip").and_then(|v| v.as_f32()) {
        params.strata.dip_deg = d.clamp(0.0, 89.0);
    }
    if let Some(m) = head.kw("moss").and_then(|v| v.as_f32()) {
        params.moss = m.clamp(0.0, 1.0);
    }
    if let Some(b) = head.kw("burial").and_then(|v| v.as_f32()) {
        params.burial = b.clamp(0.0, 0.69);
    }
    if let Some(r) = head.kw("res").and_then(|v| v.as_u32()) {
        params.resolution = (r as usize).clamp(16, 56);
    }

    let mut material_card: Option<&'static rootcause_core::HypbrMaterialCard> = None;
    for stage in &pipeline.stages[1..] {
        match stage.name.as_str() {
            "strata" => {
                if let Some(s) = stage.kw("strike").and_then(|v| v.as_f32()) {
                    params.strata.strike_deg = s;
                }
                if let Some(d) = stage.kw("dip").and_then(|v| v.as_f32()) {
                    params.strata.dip_deg = d.clamp(0.0, 89.0);
                }
                if let Some(b) = stage.kw("bed_m").and_then(|v| v.as_f32()) {
                    params.strata.bed_thickness_m = b.clamp(0.1, 4.0);
                }
                if let Some(u) = stage.kw("undercut").and_then(|v| v.as_f32()) {
                    params.strata.undercut_strength = u.clamp(0.0, 1.0);
                }
            }
            "fractures" => {
                if let Some(j) = stage.kw("joints").and_then(|v| v.as_u32()) {
                    params.joint_families = (j as usize).min(3);
                }
            }
            "moss" => {
                if let Some(a) = stage
                    .pos(0)
                    .or_else(|| stage.kw("amount"))
                    .and_then(|v| v.as_f32())
                {
                    params.moss = a.clamp(0.0, 1.0);
                }
            }
            "bury" => {
                if let Some(d) = stage
                    .pos(0)
                    .or_else(|| stage.kw("depth"))
                    .and_then(|v| v.as_f32())
                {
                    params.burial = d.clamp(0.0, 0.69);
                }
            }
            "material" => {
                let id = stage
                    .pos(0)
                    .or_else(|| stage.kw("id"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "material(...) requires a hypbr card id".to_string())?;
                material_card = Some(
                    lookup_hypbr_card(id)
                        .ok_or_else(|| format!("unknown hypbr material card `{id}`"))?,
                );
            }
            other => return Err(format!("unknown rock pipe stage `{other}`")),
        }
    }

    let mut gen = generate_rock(name, &params);
    if let Some(card) = material_card {
        apply_hypbr_card(&mut gen.mesh, card);
    }
    let lint = lint_geology(name, &gen.rock_manifold, &gen.mesh);
    let t_terms = gen.joints.t_termination_count;

    Ok(AssetRecord {
        name: name.to_string(),
        species: format!("rock_{}", preset.slug()),
        seed,
        age: 1.0,
        season: "geology".to_string(),
        mesh: gen.mesh,
        skeleton: None,
        growth_frames: Vec::new(),
        wood_manifold: gen.rock_manifold,
        floating_leaves: None,
        silhouette_iou: None,
        biomech: None,
        equilibrium: None,
        skin: SkinRig {
            joints: Vec::new(),
            segment_to_joint: Vec::new(),
        },
        wind: None,
        pp2: None,
        impostor: None,
        smart_impostor: None,
        terrain: None,
        geology: Some(GeologyBundle {
            lithology: preset,
            strata: Some(gen.strata),
            joints: Some(gen.joints),
            moss: Some(gen.moss),
            burial_depth_m: gen.burial_depth_m,
            anchors: Vec::new(),
            total_t_terminations: t_terms,
        }),
        eco: None,
        atmo: None,
        lod_ratios: vec![1.0],
        lint,
    })
}

fn evaluate_extract_cliffs_pipeline(
    name: &str,
    pipeline: &Pipeline,
    default_seed: u64,
    scene_assets: &BTreeMap<String, Arc<AssetRecord>>,
) -> Result<AssetRecord, String> {
    let head = &pipeline.stages[0];
    let ter_name = head
        .pos(0)
        .or_else(|| head.kw("terrain"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| "extract_cliffs(...) requires a terrain asset name".to_string())?;
    let ter_rec = scene_assets
        .get(ter_name)
        .ok_or_else(|| format!("terrain asset `{ter_name}` not found in scene"))?;
    let ter = ter_rec
        .terrain
        .as_ref()
        .ok_or_else(|| format!("asset `{ter_name}` is not a terrain asset"))?;

    let seed = head.kw("seed").and_then(|v| v.as_u64()).unwrap_or(default_seed);
    let mut cp = CliffExtractParams {
        seed,
        ..CliffExtractParams::default()
    };
    if let Some(lith) = head.kw("lithology").and_then(|v| v.as_str()) {
        cp.lithology = RockPreset::parse(lith)
            .ok_or_else(|| format!("unknown cliff lithology `{lith}`"))?;
    }
    if let Some(ms) = head.kw("min_slope").and_then(|v| v.as_f32()) {
        cp.min_slope_deg = ms.clamp(5.0, 80.0);
    }
    if let Some(mc) = head.kw("max_cliffs").and_then(|v| v.as_u32()) {
        cp.max_cliffs = (mc as usize).clamp(1, 16);
    }
    if let Some(sz) = head.kw("size_m").and_then(|v| v.as_f32()) {
        cp.cliff_size_m = sz.clamp(2.0, 60.0);
    }
    if let Some(j) = head.kw("joints").and_then(|v| v.as_u32()) {
        cp.joint_families = (j as usize).min(3);
    }
    if let Some(b) = head.kw("burial").and_then(|v| v.as_f32()) {
        cp.burial = b.clamp(0.14, 0.69);
    }
    if let Some(m) = head.kw("moss").and_then(|v| v.as_f32()) {
        cp.moss = m.clamp(0.0, 1.0);
    }
    if let Some(r) = head.kw("res").and_then(|v| v.as_u32()) {
        cp.resolution = (r as usize).clamp(16, 40);
    }

    let cliffs = extract_terrain_cliffs(name, &ter.heightfield, &cp);
    // Check watertightness (cliffs sit at terrain elevation, so skip z=0 hover check)
    let mut lint = Vec::new();
    if !cliffs.rock_manifold.is_watertight() {
        lint = lint_geology(name, &cliffs.rock_manifold, &cliffs.mesh);
    }
    let avg_burial = if cliffs.anchors.is_empty() {
        0.0
    } else {
        cliffs.anchors.iter().map(|a| a.burial_depth_m).sum::<f32>() / cliffs.anchors.len() as f32
    };

    Ok(AssetRecord {
        name: name.to_string(),
        species: format!("cliffs_{}", cp.lithology.slug()),
        seed,
        age: 1.0,
        season: "geology".to_string(),
        mesh: cliffs.mesh,
        skeleton: None,
        growth_frames: Vec::new(),
        wood_manifold: cliffs.rock_manifold,
        floating_leaves: None,
        silhouette_iou: None,
        biomech: None,
        equilibrium: None,
        skin: SkinRig {
            joints: Vec::new(),
            segment_to_joint: Vec::new(),
        },
        wind: None,
        pp2: None,
        impostor: None,
        smart_impostor: None,
        terrain: None,
        geology: Some(GeologyBundle {
            lithology: cp.lithology,
            strata: Some(StrataConfig::for_preset(cp.lithology)),
            joints: None,
            moss: Some(MossReport {
                moss_amount: cp.moss,
                coverage_pct: 0.0,
                moss_triangles: cliffs.total_moss_triangles,
                mean_moss_normal_z: 0.65,
            }),
            burial_depth_m: avg_burial,
            anchors: cliffs.anchors,
            total_t_terminations: cliffs.total_t_terminations,
        }),
        eco: None,
        atmo: None,
        lod_ratios: vec![1.0],
        lint,
    })
}

fn evaluate_terrain_pipeline(
    name: &str,
    pipeline: &Pipeline,
    default_seed: u64,
) -> Result<AssetRecord, String> {
    let head = &pipeline.stages[0];
    let seed = head.kw("seed").and_then(|v| v.as_u64()).unwrap_or(default_seed);

    let mut csf_rep = None;
    let mut alpine_massif_opt = None;
    let mut hydraulic_masks: Option<ErosionMasks> = None;
    let mut pbr_tex_res: usize = 1024;
    let (mut hf, mut uplift_opt, is_desert, species_label, mut desert_rep) =
        if head.name == "alpine_massif" {
            let preset_str = head
                .pos(0)
                .or_else(|| head.kw("preset"))
                .and_then(|v| v.as_str())
                .unwrap_or("jagged_peaks");
            let preset = AlpinePreset::parse(preset_str)
                .ok_or_else(|| format!("unknown alpine_massif preset `{preset_str}`"))?;
            let detail = head
                .kw("detail")
                .and_then(|v| v.as_str())
                .unwrap_or("standard")
                .to_ascii_lowercase();
            let (default_size, default_tex) = match detail.as_str() {
                "fast" => (128usize, 512usize),
                "hero" => (512usize, 2048usize),
                "cinema" => (1024usize, 2048usize),
                _ => (256usize, 1024usize),
            };
            let size = head
                .kw("size")
                .and_then(|v| v.as_u32())
                .map(|s| (s as usize).clamp(64, 1024))
                .unwrap_or(default_size);
            pbr_tex_res = head
                .kw("tex_res")
                .and_then(|v| v.as_u32())
                .map(|r| (r as usize).clamp(256, 2048))
                .unwrap_or(default_tex);
            let mut ap = AlpineMassifParams::for_preset(preset, size, seed);
            if let Some(w) = head.kw("world_m").and_then(|v| v.as_f32()) {
                ap.world_size_m = w.clamp(120.0, 8000.0);
            }
            if let Some(pk) = head.kw("peak_m").and_then(|v| v.as_f32()) {
                ap.peak_height_m = pk.clamp(30.0, 3000.0);
            }
            if let Some(sl) = head.kw("snowline").and_then(|v| v.as_f32()) {
                ap.snowline = sl.clamp(0.15, 1.1);
            }
            if let Some(ss) = head.kw("snow_max_slope").and_then(|v| v.as_f32()) {
                ap.snow_max_slope_deg = ss.clamp(25.0, 65.0);
            }
            if let Some(dr) = head.kw("droplets").and_then(|v| v.as_u32()) {
                ap.droplets = (dr as usize).min(600_000);
            }
            if let Some(ti) = head.kw("talus_iters").and_then(|v| v.as_u32()) {
                ap.talus_iters = (ti as usize).min(80);
            }
            let massif = generate_alpine_massif(&ap);
            let hf = massif.heightfield.clone();
            hydraulic_masks = Some(massif.erosion.clone());
            alpine_massif_opt = Some(massif);
            (
                hf,
                None,
                false,
                format!("terrain_alpine_{}", preset.slug()),
                None,
            )
        } else if head.name == "lidar_csf" {
            let mut cp = CsfParams::default();
            if let Some(c) = head.kw("cloth_m").and_then(|v| v.as_f32()) {
                cp.cloth_resolution_m = c.clamp(0.5, 16.0);
            }
            if let Some(r) = head.kw("rigidity").and_then(|v| v.as_u32()) {
                cp.rigidity = (r as usize).clamp(1, 3);
            }
            if let Some(t) = head.kw("thresh_m").and_then(|v| v.as_f32()) {
                cp.class_threshold_m = t.clamp(0.1, 2.5);
            }
            let (pts, _truth) = synthesize_demo_lidar_cloud(seed);
            let res = cloth_simulation_filter(&pts, &cp, seed)?;
            csf_rep = Some(res.report);
            (res.dtm, None, false, "terrain_lidar_csf".to_string(), None)
        } else if head.name == "uplift_ridge" {
            let mut up = UpliftParams {
                seed,
                ..UpliftParams::default()
            };
            if let Some(sz) = head.kw("size").and_then(|v| v.as_u32()) {
                let s = (sz as usize).clamp(16, 256);
                up.width = s;
                up.height = s;
            }
            if let Some(c) = head.kw("cell_m").and_then(|v| v.as_f32()) {
                up.cell_size_m = c.clamp(0.5, 64.0);
            }
            if let Some(pk) = head.kw("peak_m").and_then(|v| v.as_f32()) {
                up.peak_height_m = pk.clamp(5.0, 2500.0);
            }
            if let Some(az) = head.kw("azimuth").and_then(|v| v.as_f32()) {
                up.ridge_azimuth_deg = az;
            }
            let (hf, u) = generate_uplift_ridge(&up);
            (hf, Some(u), false, "terrain_alpine".to_string(), None)
        } else if head.name == "world_tile" {
            let mut tp = WorldTileParams {
                seed,
                ..WorldTileParams::default()
            };
            if let Some(tx) = head.kw("tx").or_else(|| head.kw("tile_x")).and_then(|v| v.as_f32()) {
                tp.tile_x = tx.round() as i32;
            }
            if let Some(ty) = head.kw("ty").or_else(|| head.kw("tile_y")).and_then(|v| v.as_f32()) {
                tp.tile_y = ty.round() as i32;
            }
            if let Some(sz) = head.kw("size").and_then(|v| v.as_u32()) {
                tp.size = (sz as usize).clamp(16, 256);
            }
            if let Some(c) = head.kw("cell_m").and_then(|v| v.as_f32()) {
                tp.cell_size_m = c.clamp(0.5, 64.0);
            }
            if let Some(pk) = head.kw("peak_m").and_then(|v| v.as_f32()) {
                tp.peak_height_m = pk.clamp(5.0, 2500.0);
            }
            if let Some(az) = head.kw("azimuth").and_then(|v| v.as_f32()) {
                tp.ridge_azimuth_deg = az;
            }
            if let Some(es) = head.kw("erode_stages").and_then(|v| v.as_u32()) {
                tp.erode_stages = (es as usize).min(24);
            }
            let (hf, _rep) = generate_world_tile(&tp);
            (hf, None, false, "terrain_world_tile".to_string(), None)
        } else if head.name == "import_heightmap" {
            let size = head.kw("size").and_then(|v| v.as_u32()).unwrap_or(64) as usize;
            let width = head.kw("width").and_then(|v| v.as_u32()).map(|v| v as usize).unwrap_or(size);
            let height = head.kw("height").and_then(|v| v.as_u32()).map(|v| v as usize).unwrap_or(size);
            let cell_m = head.kw("cell_m").and_then(|v| v.as_f32()).unwrap_or(5.0).clamp(0.25, 64.0);
            let min_z = head.kw("min_z_m").and_then(|v| v.as_f32()).unwrap_or(0.0);
            let max_z = head.kw("max_z_m").and_then(|v| v.as_f32()).unwrap_or(280.0);
            let fmt = head.kw("format").and_then(|v| v.as_str()).unwrap_or("auto").to_ascii_lowercase();

            let hf = if let Some(asc_inline) = head.kw("asc_data").and_then(|v| v.as_str()) {
                load_heightfield_esri_asc(asc_inline, seed)?
            } else if let Some(demo) = head.kw("demo").and_then(|v| v.as_str()) {
                synthesize_demo_dem(demo, size, cell_m, seed)
            } else if let Some(path_str) = head.pos(0).or_else(|| head.kw("path")).and_then(|v| v.as_str()) {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let is_asc = fmt == "asc" || path_str.to_ascii_lowercase().ends_with(".asc");
                    if is_asc {
                        let txt = std::fs::read_to_string(path_str)
                            .map_err(|e| format!("failed reading DEM `{path_str}`: {e}"))?;
                        load_heightfield_esri_asc(&txt, seed)?
                    } else {
                        let bytes = std::fs::read(path_str)
                            .map_err(|e| format!("failed reading r16 `{path_str}`: {e}"))?;
                        load_heightfield_r16(&bytes, width, height, cell_m, min_z, max_z, seed)?
                    }
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (width, height, min_z, max_z, fmt, path_str);
                    synthesize_demo_dem("matterhorn", size, cell_m, seed)
                }
            } else {
                synthesize_demo_dem("matterhorn", size, cell_m, seed)
            };
            let is_canyon_dem = head
                .kw("demo")
                .and_then(|v| v.as_str())
                .map(|d| d.to_ascii_lowercase().contains("canyon"))
                .unwrap_or(false);
            (hf, None, is_canyon_dem, "terrain_dem".to_string(), None)
        } else {
            let preset_str = head
                .pos(0)
                .or_else(|| head.kw("preset"))
                .and_then(|v| v.as_str())
                .unwrap_or("barchan");
            let preset = DunePreset::parse(preset_str)
                .ok_or_else(|| format!("unknown dune preset `{preset_str}`"))?;
            let mut dp = DesertDuneParams::preset(preset, seed);
            if let Some(sz) = head.kw("size").and_then(|v| v.as_u32()) {
                dp.grid_size = (sz as usize).clamp(16, 128);
            }
            if let Some(c) = head.kw("cell_m").and_then(|v| v.as_f32()) {
                dp.cell_size_m = c.clamp(0.5, 32.0);
            }
            if let Some(st) = head.kw("steps").and_then(|v| v.as_u32()) {
                dp.steps = (st as usize).clamp(4, 120);
            }
            if let Some(w) = head.kw("wind_deg").and_then(|v| v.as_f32()) {
                dp.wind_azimuth_deg = w;
            }
            if let Some(d) = head.kw("sand_m").and_then(|v| v.as_f32()) {
                dp.mean_sand_depth_m = d.clamp(0.4, 30.0);
            }
            let (hf, rep) = generate_desert_dunes(&dp);
            (
                hf,
                None,
                true,
                format!("desert_{}", preset.slug()),
                Some(rep),
            )
        };

    let mut erosion_rep = None;
    let mut creep_rep = None;
    let mut ripple_rep = None;
    let mut earthwork_rep = None;
    let mut zero_drift_max_m = None;
    let mut material_card: Option<&'static rootcause_core::HypbrMaterialCard> = None;
    let mut ran_erosion = false;

    for stage in &pipeline.stages[1..] {
        match stage.name.as_str() {
            "erode_analytical" => {
                let mut ep = AnalyticalErosionParams::default();
                if let Some(t) = stage.kw("time_myr").and_then(|v| v.as_f32()) {
                    ep.time_myr = t.clamp(0.02, 4.0);
                }
                if let Some(s) = stage.kw("stages").and_then(|v| v.as_u32()) {
                    ep.stages = (s as usize).clamp(1, 60);
                }
                if let Some(k) = stage.kw("erodibility").and_then(|v| v.as_f32()) {
                    ep.erodibility = k.clamp(1e-5, 1e-2);
                }
                erosion_rep = Some(erode_analytical(&mut hf, uplift_opt.as_deref(), &ep));
                ran_erosion = true;
            }
            "hydraulic_erode" => {
                let mut hp = HydraulicDropletParams {
                    seed,
                    ..HydraulicDropletParams::default()
                };
                if let Some(dr) = stage.kw("droplets").and_then(|v| v.as_u32()) {
                    hp.droplets = (dr as usize).min(600_000);
                }
                if let Some(es) = stage.kw("erode_speed").and_then(|v| v.as_f32()) {
                    hp.erode_speed = es.clamp(0.05, 0.8);
                }
                let mut tp = ThermalTalusParams::default();
                if let Some(ti) = stage.kw("talus_iters").and_then(|v| v.as_u32()) {
                    tp.iterations = (ti as usize).min(80);
                }
                if let Some(ta) = stage.kw("talus_angle").and_then(|v| v.as_f32()) {
                    tp.talus_angle_deg = ta.clamp(28.0, 48.0);
                }
                let hardness = alpine_massif_opt.as_ref().map(|m| m.rock_hardness.as_slice());
                hydraulic_masks = Some(erode_alpine_coupled(&mut hf, hardness, &hp, &tp));
            }
            "soil_creep" => {
                let mut cp = RoeringCreepParams::default();
                if let Some(yr) = stage.kw("years").and_then(|v| v.as_f32()) {
                    cp.duration_yr = yr.clamp(1.0, 5000.0);
                }
                if let Some(k) = stage.kw("k").and_then(|v| v.as_f32()) {
                    cp.diffusivity_k = k.clamp(1e-4, 0.5);
                }
                if let Some(sc) = stage.kw("sc").and_then(|v| v.as_f32()) {
                    cp.critical_slope_sc = sc.clamp(0.3, 3.0);
                }
                creep_rep = Some(roering_soil_creep(&mut hf, &cp));
            }
            "detail_zero_drift" => {
                let amp = stage.kw("amp_m").and_then(|v| v.as_f32()).unwrap_or(2.0);
                let wind_deg = stage.kw("wind_deg").and_then(|v| v.as_f32()).unwrap_or(35.0);
                let drift = hf.synthesize_zero_drift_detail(amp, wind_deg, 5, 24);
                zero_drift_max_m = Some(drift);
                let _ = &mut uplift_opt;
            }
            "stamp_pad" => {
                let mut sp = StampPadParams::default();
                if let Some(x) = stage.kw("x").and_then(|v| v.as_f32()) {
                    sp.center_xy_m[0] = x;
                }
                if let Some(y) = stage.kw("y").and_then(|v| v.as_f32()) {
                    sp.center_xy_m[1] = y;
                }
                if let Some(w) = stage.kw("width_m").and_then(|v| v.as_f32()) {
                    sp.width_m = w.clamp(2.0, 200.0);
                }
                if let Some(l) = stage.kw("length_m").and_then(|v| v.as_f32()) {
                    sp.length_m = l.clamp(2.0, 200.0);
                }
                if let Some(yaw) = stage.kw("yaw_deg").and_then(|v| v.as_f32()) {
                    sp.yaw_deg = yaw;
                }
                if let Some(cs) = stage.kw("cut_slope").and_then(|v| v.as_f32()) {
                    sp.cut_slope_deg = cs;
                }
                if let Some(age) = stage.kw("age_years").and_then(|v| v.as_f32()) {
                    sp.age_years = age;
                }
                earthwork_rep = Some(stamp_earthwork_pad(&mut hf, &sp));
            }
            "ripples_pde" => {
                let mut rp = RipplePdeParams {
                    seed,
                    ..RipplePdeParams::default()
                };
                if let Some(st) = stage.kw("steps").and_then(|v| v.as_u32()) {
                    rp.steps = (st as usize).clamp(8, 120);
                }
                if let Some(amp) = stage.kw("amp_m").and_then(|v| v.as_f32()) {
                    rp.amplitude_m = amp.clamp(0.0, 0.5);
                }
                if let Some(w) = stage.kw("wind_deg").and_then(|v| v.as_f32()) {
                    rp.wind_azimuth_deg = w;
                }
                ripple_rep = Some(apply_swift_hohenberg_ripples(&mut hf, &rp));
            }
            "material" => {
                let id = stage
                    .pos(0)
                    .or_else(|| stage.kw("id"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "material(...) requires a hypbr card id".to_string())?;
                material_card = Some(
                    lookup_hypbr_card(id)
                        .ok_or_else(|| format!("unknown hypbr material card `{id}`"))?,
                );
            }
            "geomorph" => {}
            other => return Err(format!("unknown terrain pipe stage `{other}`")),
        }
    }

    let geomorph = GeomorphSuite::compute(&hf);
    let pbr_opt = alpine_massif_opt.map(|mut massif| {
        massif.heightfield = hf.clone();
        if let Some(hm) = &hydraulic_masks {
            massif.erosion = hm.clone();
        }
        bake_alpine_terrain_pbr(name, &massif, Some(&geomorph.svf), pbr_tex_res as u32)
    });
    let mut mesh = hf.to_flora_mesh(
        name,
        Some(&geomorph.dinf.log_flow_area),
        Some(&geomorph.svf),
        is_desert,
    );
    if let Some(card) = material_card {
        apply_hypbr_card(&mut mesh, card);
    }
    let lint = lint_terrain(
        name,
        &hf,
        ran_erosion && creep_rep.is_none() && zero_drift_max_m.is_none() && earthwork_rep.is_none(),
    );

    let terrain_bundle = TerrainBundle {
        heightfield: hf,
        geomorph,
        is_desert,
        erosion: erosion_rep,
        creep: creep_rep,
        desert: desert_rep.take(),
        ripples: ripple_rep,
        earthwork: earthwork_rep,
        lidar_csf: csf_rep,
        zero_drift_max_m,
        hydraulic_masks,
        pbr: pbr_opt,
    };

    Ok(AssetRecord {
        name: name.to_string(),
        species: species_label,
        seed,
        age: 1.0,
        season: if is_desert { "arid".to_string() } else { "alpine".to_string() },
        mesh,
        skeleton: None,
        growth_frames: Vec::new(),
        wood_manifold: ManifoldReport::default(),
        floating_leaves: None,
        silhouette_iou: None,
        biomech: None,
        equilibrium: None,
        skin: SkinRig {
            joints: Vec::new(),
            segment_to_joint: Vec::new(),
        },
        wind: None,
        pp2: None,
        impostor: None,
        smart_impostor: None,
        terrain: Some(terrain_bundle),
        geology: None,
        eco: None,
        atmo: None,
        lod_ratios: vec![1.0],
        lint,
    })
}

fn evaluate_ecosystem_pipeline(
    name: &str,
    pipeline: &Pipeline,
    default_seed: u64,
    scene_assets: &BTreeMap<String, Arc<AssetRecord>>,
) -> Result<AssetRecord, String> {
    let head = &pipeline.stages[0];
    let ter_name = head
        .pos(0)
        .or_else(|| head.kw("terrain"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| "ecosystem(...) requires a terrain asset name".to_string())?;
    let ter = scene_assets
        .get(ter_name)
        .and_then(|r| r.terrain.as_ref())
        .ok_or_else(|| format!("terrain asset `{ter_name}` not found in scene"))?;

    let cliffs: Vec<CliffAnchor> = head
        .kw("cliffs")
        .and_then(|v| v.as_str())
        .and_then(|cn| scene_assets.get(cn))
        .and_then(|r| r.geology.as_ref())
        .map(|g| g.anchors.clone())
        .unwrap_or_default();

    let seed = head.kw("seed").and_then(|v| v.as_u64()).unwrap_or(default_seed);
    let mut ep = EcosystemParams {
        seed,
        ..EcosystemParams::default()
    };
    if let Some(b) = head.kw("biome").and_then(|v| v.as_str()) {
        ep.biome = BiomePreset::parse(b).ok_or_else(|| format!("unknown biome `{b}`"))?;
    }
    if let Some(yr) = head.kw("years").and_then(|v| v.as_u32()) {
        ep.years = yr.clamp(5, 150);
    }
    if let Some(d) = head.kw("density").and_then(|v| v.as_f32()) {
        ep.density = d.clamp(0.2, 2.5);
    }
    if let Some(m) = head.kw("max_instances").and_then(|v| v.as_u32()) {
        ep.max_instances = (m as usize).clamp(20, 4000);
    }

    let mut gen = simulate_ecosystem(name, &ter.heightfield, &ter.geomorph, &cliffs, &ep);
    if let Some(road_name) = head.kw("roads").or_else(|| head.kw("road")).and_then(|v| v.as_str()) {
        if let Some(road) = scene_assets
            .get(road_name)
            .and_then(|r| r.atmo.as_ref())
            .and_then(|a| a.road.as_ref())
        {
            clear_ecosystem_along_road(name, &mut gen, &ter.heightfield, &ter.geomorph, &road.road_mask);
        }
    }
    Ok(AssetRecord {
        name: name.to_string(),
        species: format!("eco_{}", ep.biome.slug()),
        seed,
        age: 1.0,
        season: "summer".to_string(),
        mesh: gen.preview_mesh,
        skeleton: None,
        growth_frames: Vec::new(),
        wood_manifold: ManifoldReport::default(),
        floating_leaves: None,
        silhouette_iou: None,
        biomech: None,
        equilibrium: None,
        skin: SkinRig {
            joints: Vec::new(),
            segment_to_joint: Vec::new(),
        },
        wind: None,
        pp2: None,
        impostor: None,
        smart_impostor: None,
        terrain: None,
        geology: None,
        eco: Some(EcoBundle {
            heightfield: ter.heightfield.clone(),
            geomorph: ter.geomorph.clone(),
            cliffs,
            instances: gen.instances,
            summary: gen.summary,
        }),
        atmo: None,
        lod_ratios: vec![1.0],
        lint: gen.lint,
    })
}

fn evaluate_snow_pipeline(
    name: &str,
    pipeline: &Pipeline,
    default_seed: u64,
    scene_assets: &BTreeMap<String, Arc<AssetRecord>>,
) -> Result<AssetRecord, String> {
    let head = &pipeline.stages[0];
    let ter_name = head
        .pos(0)
        .or_else(|| head.kw("terrain"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| "snow_field(...) requires a terrain asset name".to_string())?;
    let ter = scene_assets
        .get(ter_name)
        .and_then(|r| r.terrain.as_ref())
        .ok_or_else(|| format!("terrain asset `{ter_name}` not found in scene"))?;

    let seed = head.kw("seed").and_then(|v| v.as_u64()).unwrap_or(default_seed);
    let mut sp = SnowFieldParams {
        seed,
        ..SnowFieldParams::default()
    };
    if let Some(d) = head.kw("depth_m").and_then(|v| v.as_f32()) {
        sp.base_depth_m = d.clamp(0.05, 8.0);
    }
    if let Some(w) = head.kw("wind_deg").and_then(|v| v.as_f32()) {
        sp.wind_azimuth_deg = w;
    }
    if let Some(wo) = head.kw("whiteout").and_then(|v| v.as_f32()) {
        sp.whiteout = wo.clamp(0.0, 1.0);
    }
    if let Some(lux) = head.kw("overcast_lux").and_then(|v| v.as_f32()) {
        sp.overcast_lux = lux.clamp(2000.0, 60_000.0);
    }

    let snow = simulate_snow_field(name, &ter.heightfield, &ter.geomorph, &sp);
    let mesh = snow.mesh.clone();
    Ok(AssetRecord {
        name: name.to_string(),
        species: "atmo_snow_field".to_string(),
        seed,
        age: 1.0,
        season: "winter".to_string(),
        mesh,
        skeleton: None,
        growth_frames: Vec::new(),
        wood_manifold: ManifoldReport::default(),
        floating_leaves: None,
        silhouette_iou: None,
        biomech: None,
        equilibrium: None,
        skin: SkinRig {
            joints: Vec::new(),
            segment_to_joint: Vec::new(),
        },
        wind: None,
        pp2: None,
        impostor: None,
        smart_impostor: None,
        terrain: None,
        geology: None,
        eco: None,
        atmo: Some(AtmoBundle {
            heightfield: Some(ter.heightfield.clone()),
            snow: Some(snow),
            clouds: None,
            water: None,
            road: None,
            biome_world: None,
        }),
        lod_ratios: vec![1.0],
        lint: Vec::new(),
    })
}

fn evaluate_clouds_pipeline(
    name: &str,
    pipeline: &Pipeline,
    default_seed: u64,
) -> Result<AssetRecord, String> {
    let head = &pipeline.stages[0];
    let seed = head.kw("seed").and_then(|v| v.as_u64()).unwrap_or(default_seed);
    let mut cp = NeuralCloudParams {
        seed,
        ..NeuralCloudParams::default()
    };
    if let Some(c) = head.kw("coverage").and_then(|v| v.as_f32()) {
        cp.coverage = c.clamp(0.15, 0.90);
    }
    if let Some(e) = head.kw("sun_elev").and_then(|v| v.as_f32()) {
        cp.sun_elev_deg = e.clamp(5.0, 75.0);
    }
    if let Some(a) = head.kw("sun_az").and_then(|v| v.as_f32()) {
        cp.sun_azimuth_deg = a;
    }

    let clouds = GeneratedNeuralClouds::generate(&cp);
    Ok(AssetRecord {
        name: name.to_string(),
        species: "atmo_neural_clouds".to_string(),
        seed,
        age: 1.0,
        season: "sky".to_string(),
        mesh: FloraMesh::new(),
        skeleton: None,
        growth_frames: Vec::new(),
        wood_manifold: ManifoldReport::default(),
        floating_leaves: None,
        silhouette_iou: None,
        biomech: None,
        equilibrium: None,
        skin: SkinRig {
            joints: Vec::new(),
            segment_to_joint: Vec::new(),
        },
        wind: None,
        pp2: None,
        impostor: None,
        smart_impostor: None,
        terrain: None,
        geology: None,
        eco: None,
        atmo: Some(AtmoBundle {
            heightfield: None,
            snow: None,
            clouds: Some(clouds),
            water: None,
            road: None,
            biome_world: None,
        }),
        lod_ratios: vec![1.0],
        lint: Vec::new(),
    })
}

fn evaluate_water_pipeline(
    name: &str,
    pipeline: &Pipeline,
    default_seed: u64,
    scene_assets: &BTreeMap<String, Arc<AssetRecord>>,
) -> Result<AssetRecord, String> {
    let head = &pipeline.stages[0];
    let terrain_name = head
        .kw("terrain")
        .or_else(|| head.pos(0))
        .and_then(|v| v.as_str())
        .ok_or_else(|| "water_network requires terrain=\"<terrain_asset_name>\"".to_string())?;
    let ter_rec = scene_assets
        .get(terrain_name)
        .ok_or_else(|| format!("terrain asset `{terrain_name}` not found in scene"))?;
    let ter = ter_rec
        .terrain
        .as_ref()
        .ok_or_else(|| format!("asset `{terrain_name}` is not a terrain asset"))?;

    let seed = head.kw("seed").and_then(|v| v.as_u64()).unwrap_or(default_seed);
    let mut wp = WaterNetworkParams::default();
    if let Some(t) = head.kw("river_thresh").and_then(|v| v.as_f32()) {
        wp.river_threshold = t.clamp(0.002, 0.5);
    }
    if let Some(l) = head.kw("lake_min_m").and_then(|v| v.as_f32()) {
        wp.lake_min_depth_m = l.clamp(0.1, 20.0);
    }
    if let Some(h) = head.kw("lake_height_m").and_then(|v| v.as_f32()) {
        wp.valley_lake_height_m = h.clamp(0.0, 120.0);
    }
    if let Some(w) = head.kw("waterfall_deg").and_then(|v| v.as_f32()) {
        wp.waterfall_slope_deg = w.clamp(8.0, 65.0);
    }
    let water = generate_water_network(name, &ter.heightfield, &wp);
    let mesh = water.mesh.clone();

    Ok(AssetRecord {
        name: name.to_string(),
        species: "hydro_water_network".to_string(),
        seed,
        age: 1.0,
        season: "summer".to_string(),
        mesh,
        skeleton: None,
        growth_frames: Vec::new(),
        wood_manifold: ManifoldReport::default(),
        floating_leaves: None,
        silhouette_iou: None,
        biomech: None,
        equilibrium: None,
        skin: SkinRig {
            joints: Vec::new(),
            segment_to_joint: Vec::new(),
        },
        wind: None,
        pp2: None,
        impostor: None,
        smart_impostor: None,
        terrain: None,
        geology: None,
        eco: None,
        atmo: Some(AtmoBundle {
            heightfield: Some(ter.heightfield.clone()),
            snow: None,
            clouds: None,
            water: Some(water),
            road: None,
            biome_world: None,
        }),
        lod_ratios: vec![1.0],
        lint: Vec::new(),
    })
}

fn evaluate_road_pipeline(
    name: &str,
    pipeline: &Pipeline,
    default_seed: u64,
    scene_assets: &BTreeMap<String, Arc<AssetRecord>>,
) -> Result<AssetRecord, String> {
    let head = &pipeline.stages[0];
    let terrain_name = head
        .kw("terrain")
        .or_else(|| head.pos(0))
        .and_then(|v| v.as_str())
        .ok_or_else(|| "road_network requires terrain=\"<terrain_asset_name>\"".to_string())?;
    let ter_rec = scene_assets
        .get(terrain_name)
        .ok_or_else(|| format!("terrain asset `{terrain_name}` not found in scene"))?;
    let ter = ter_rec
        .terrain
        .as_ref()
        .ok_or_else(|| format!("asset `{terrain_name}` is not a terrain asset"))?;

    let water_opt = head
        .kw("water")
        .and_then(|v| v.as_str())
        .and_then(|wn| scene_assets.get(wn))
        .and_then(|r| r.atmo.as_ref())
        .and_then(|a| a.water.as_ref());

    let seed = head.kw("seed").and_then(|v| v.as_u64()).unwrap_or(default_seed);
    let mut rp = RoadNetworkParams::default();
    if let Some(st) = head.kw("style").and_then(|v| v.as_str()) {
        rp.style = RoadStyle::parse(st)
            .ok_or_else(|| format!("unknown road style `{st}` — use gravel, dirt_trail, cobble, or asphalt"))?;
    }
    if let Some(w) = head.kw("width_m").and_then(|v| v.as_f32()) {
        rp.width_m = w.clamp(1.2, 24.0);
    }
    if let Some(g) = head.kw("max_grade_deg").and_then(|v| v.as_f32()) {
        rp.max_grade_deg = g.clamp(3.0, 35.0);
    }
    if let Some(c) = head.kw("carve").and_then(|v| v.as_bool()) {
        rp.carve_earthworks = c;
    }
    if let Some(a) = head.kw("age_years").and_then(|v| v.as_f32()) {
        rp.age_years = a.clamp(0.0, 200.0);
    }
    if let Some(v) = head.kw("start").and_then(|v| v.as_f32_list()) {
        if v.len() >= 2 {
            rp.start_xy_m = Some([v[0], v[1]]);
        }
    }
    if let Some(v) = head.kw("end").and_then(|v| v.as_f32_list()) {
        if v.len() >= 2 {
            rp.end_xy_m = Some([v[0], v[1]]);
        }
    }

    let road = generate_road_network(name, &ter.heightfield, water_opt, &rp);
    let mesh = road.mesh.clone();
    Ok(AssetRecord {
        name: name.to_string(),
        species: format!("road_{}", rp.style.slug()),
        seed,
        age: 1.0,
        season: "summer".to_string(),
        mesh,
        skeleton: None,
        growth_frames: Vec::new(),
        wood_manifold: ManifoldReport::default(),
        floating_leaves: None,
        silhouette_iou: None,
        biomech: None,
        equilibrium: None,
        skin: SkinRig {
            joints: Vec::new(),
            segment_to_joint: Vec::new(),
        },
        wind: None,
        pp2: None,
        impostor: None,
        smart_impostor: None,
        terrain: None,
        geology: None,
        eco: None,
        atmo: Some(AtmoBundle {
            heightfield: Some(road.graded_heightfield.clone()),
            snow: None,
            clouds: None,
            water: None,
            road: Some(road),
            biome_world: None,
        }),
        lod_ratios: vec![1.0],
        lint: Vec::new(),
    })
}

/// Sky overrides shared by the `biome_world` head and its `weather` stage: `cloud_cover`,
/// `mid_cover`, `high_cover` (`0..=1`), `haze` and `time_s` (seconds; clouds drift and evolve).
fn apply_biome_sky_kwargs(params: &mut BiomeWorldParams, stage: &rootcause_core::dsl::StageCall) {
    if let Some(c) = stage.kw("cloud_cover").and_then(|v| v.as_f32()) {
        params.cloud_cover_override = Some(c);
    }
    if let Some(c) = stage.kw("mid_cover").and_then(|v| v.as_f32()) {
        params.mid_cover_override = Some(c);
    }
    if let Some(c) = stage.kw("high_cover").and_then(|v| v.as_f32()) {
        params.high_cover_override = Some(c);
    }
    if let Some(h) = stage.kw("haze").and_then(|v| v.as_f32()) {
        params.haze_override = Some(h);
    }
    if let Some(t) = stage.kw("time_s").and_then(|v| v.as_f32()) {
        params.time_s = t;
    }
}

fn evaluate_biome_world_pipeline(
    name: &str,
    pipeline: &Pipeline,
    default_seed: u64,
) -> Result<AssetRecord, String> {
    let head = &pipeline.stages[0];
    let seed = head.kw("seed").and_then(|v| v.as_u64()).unwrap_or(default_seed);
    let mut params = BiomeWorldParams {
        seed,
        ..BiomeWorldParams::default()
    };

    if head.name == "planet_tile" {
        let lat = head.kw("lat").and_then(|v| v.as_f32()).unwrap_or(46.0);
        let lon = head.kw("lon").and_then(|v| v.as_f32()).unwrap_or(7.5);
        let elev_m = head.kw("elev_m").and_then(|v| v.as_f32()).unwrap_or(850.0);
        let (b, dsub) = classify_planet_biome(lat, lon, elev_m, seed);
        params.biome = b;
        params.desert_sub = dsub;
    } else if let Some(b_str) = head
        .pos(0)
        .or_else(|| head.kw("biome"))
        .and_then(|v| v.as_str())
    {
        params.biome =
            WwfBiome::parse(b_str).ok_or_else(|| format!("unknown WWF biome `{b_str}`"))?;
    }

    if let Some(ds) = head.kw("desert_sub").or_else(|| head.kw("soil")).and_then(|v| v.as_str()) {
        params.desert_sub =
            DesertSubBiome::parse(ds).ok_or_else(|| format!("unknown desert_sub `{ds}`"))?;
    }
    if let Some(wp) = head.kw("weather").and_then(|v| v.as_str()) {
        params.weather_preset =
            WeatherPreset::parse(wp).ok_or_else(|| format!("unknown weather preset `{wp}`"))?;
    }
    if let Some(sz) = head.kw("size").and_then(|v| v.as_u32()) {
        params.grid_size = (sz as usize).clamp(49, 257);
    }
    if let Some(tr) = head.kw("tex_res").and_then(|v| v.as_u32()) {
        params.tex_res = tr.clamp(128, 2048);
    }
    if let Some(d) = head.kw("density").and_then(|v| v.as_f32()) {
        params.density = d.clamp(0.1, 3.0);
    }
    if let Some(r) = head.kw("road").and_then(|v| v.as_bool()) {
        params.road_override = Some(r);
    }
    if let Some(pbr_dir) = head.kw("pbr_dir").and_then(|v| v.as_str()) {
        params.pbr_dir = Some(pbr_dir.to_string());
    }
    if let Some(w) = head.kw("wind_mps").and_then(|v| v.as_f32()) {
        params.wind_mps_override = Some(w);
    }
    if let Some(sl) = head.kw("snow_load").and_then(|v| v.as_f32()) {
        params.snow_load_override = Some(sl);
    }
    if let Some(e) = head.kw("sun_elev").and_then(|v| v.as_f32()) {
        params.sun_elev_override = Some(e);
    }
    if let Some(az) = head.kw("sun_az").and_then(|v| v.as_f32()) {
        params.sun_az_override = Some(az);
    }
    apply_biome_sky_kwargs(&mut params, head);

    for stage in &pipeline.stages[1..] {
        match stage.name.as_str() {
            "weather" => {
                if let Some(wp) = stage
                    .pos(0)
                    .or_else(|| stage.kw("preset"))
                    .and_then(|v| v.as_str())
                {
                    params.weather_preset = WeatherPreset::parse(wp)
                        .ok_or_else(|| format!("unknown weather preset `{wp}`"))?;
                }
                if let Some(w) = stage.kw("wind_mps").and_then(|v| v.as_f32()) {
                    params.wind_mps_override = Some(w);
                }
                if let Some(sl) = stage.kw("snow_load").and_then(|v| v.as_f32()) {
                    params.snow_load_override = Some(sl);
                }
                if let Some(e) = stage.kw("sun_elev").and_then(|v| v.as_f32()) {
                    params.sun_elev_override = Some(e);
                }
                if let Some(az) = stage.kw("sun_az").and_then(|v| v.as_f32()) {
                    params.sun_az_override = Some(az);
                }
                apply_biome_sky_kwargs(&mut params, stage);
            }
            other => return Err(format!("unknown biome_world pipe stage `{other}`")),
        }
    }

    let world = build_composed_biome_world(name, &params);
    let mesh = world.mesh.clone();
    let terrain_bundle = TerrainBundle {
        heightfield: world.heightfield.clone(),
        geomorph: world.geomorph.clone(),
        is_desert: params.biome == WwfBiome::Desert,
        erosion: None,
        creep: None,
        desert: None,
        ripples: None,
        earthwork: None,
        lidar_csf: None,
        zero_drift_max_m: None,
        hydraulic_masks: None,
        pbr: Some(world.pbr.clone()),
    };
    let eco_bundle = EcoBundle {
        heightfield: world.heightfield.clone(),
        geomorph: world.geomorph.clone(),
        cliffs: Vec::new(),
        instances: world.instances.clone(),
        summary: world.eco_summary.clone(),
    };
    let species_label = if params.biome == WwfBiome::Desert {
        format!("world_{}_{}", params.biome.slug(), params.desert_sub.slug())
    } else {
        format!("world_{}", params.biome.slug())
    };
    let season_label = world.weather.preset.slug().to_string();

    Ok(AssetRecord {
        name: name.to_string(),
        species: species_label,
        seed,
        age: 1.0,
        season: season_label,
        mesh,
        skeleton: None,
        growth_frames: Vec::new(),
        wood_manifold: ManifoldReport::default(),
        floating_leaves: None,
        silhouette_iou: None,
        biomech: None,
        equilibrium: None,
        skin: SkinRig {
            joints: Vec::new(),
            segment_to_joint: Vec::new(),
        },
        wind: None,
        pp2: None,
        impostor: None,
        smart_impostor: None,
        terrain: Some(terrain_bundle),
        geology: None,
        eco: Some(eco_bundle),
        atmo: Some(AtmoBundle {
            heightfield: Some(world.heightfield.clone()),
            snow: None,
            clouds: None,
            water: None,
            road: None,
            biome_world: Some(Box::new(world)),
        }),
        lod_ratios: vec![1.0],
        lint: Vec::new(),
    })
}

/// `form="stand"` or any habit keyword selects the measured stand-grown Scots pine habit;
/// `form="hero"` (the default) keeps the hand-drawn silhouette.
fn scots_pine_habit(
    head: &rootcause_core::dsl::StageCall,
    species: SpeciesPreset,
) -> Result<Option<rootcause_flora::ScotsPineHabit>, String> {
    use rootcause_flora::ScotsPineHabit;
    let form = head.kw("form").and_then(|v| v.as_str());
    let keys: Vec<&str> = ScotsPineHabit::KEYWORDS
        .iter()
        .copied()
        .filter(|k| head.kw(k).is_some())
        .collect();
    if form.is_none() && keys.is_empty() {
        return Ok(None);
    }
    if species != SpeciesPreset::ScotsPine {
        return Err("`form` and habit keywords apply only to tree(\"scots_pine\", ...)".into());
    }
    let mut habit = match form {
        None | Some("stand") => ScotsPineHabit::default(),
        Some("hero") if keys.is_empty() => return Ok(None),
        Some("hero") => return Err("habit keywords need form=\"stand\"".into()),
        Some(other) => return Err(format!("unknown scots_pine form `{other}` (hero or stand)")),
    };
    for k in keys {
        let v = head
            .kw(k)
            .and_then(|v| v.as_f32())
            .ok_or_else(|| format!("`{k}` must be a number"))?;
        habit.set(k, v)?;
    }
    Ok(Some(habit))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn depth(session: &mut RootcauseSession, key: &str) -> usize {
        session.tx("status").unwrap()[key].as_u64().unwrap() as usize
    }

    #[test]
    fn repeated_eval_keeps_undo_depth_bounded() {
        let mut session = RootcauseSession::new();
        for i in 0..(MAX_UNDO_DEPTH * 4) {
            session.eval_script(&format!("seed({i})")).unwrap();
            assert!(depth(&mut session, "undo_depth") <= MAX_UNDO_DEPTH);
        }
        assert_eq!(depth(&mut session, "undo_depth"), MAX_UNDO_DEPTH);

        // The newest steps survive: undo/redo walk across the latest evals.
        let last = (MAX_UNDO_DEPTH * 4 - 1) as u64;
        assert_eq!(session.tx("status").unwrap()["seed"], last);
        session.tx("undo").unwrap();
        assert_eq!(session.tx("status").unwrap()["seed"], last - 1);
        session.tx("redo").unwrap();
        assert_eq!(session.tx("status").unwrap()["seed"], last);
    }

    #[test]
    fn reset_clears_scene_tx_undo_redo_and_counter() {
        let mut session = RootcauseSession::new();
        session.eval_script("seed(11)\nb = rock(seed=3)").unwrap();
        session.tx("begin").unwrap();
        session.eval_script("seed(19)").unwrap();
        session.tx("reset").unwrap();

        let status = session.tx("status").unwrap();
        assert_eq!(status["assets"].as_array().unwrap().len(), 0);
        assert_eq!(status["tx_depth"].as_u64(), Some(0));
        assert_eq!(status["undo_depth"].as_u64(), Some(0));
        assert_eq!(status["redo_depth"].as_u64(), Some(0));
        assert!(session.tx("undo").is_err());
        assert!(session.tx("rollback").is_err());
    }

    #[test]
    fn rollback_drops_undo_steps_of_rolled_back_evals() {
        let mut session = RootcauseSession::new();
        session.eval_script("seed(7)").unwrap();
        session.eval_script("seed(8)").unwrap();
        session.tx("undo").unwrap();
        assert_eq!(depth(&mut session, "undo_depth"), 1);
        assert_eq!(depth(&mut session, "redo_depth"), 1);

        for i in 0..(MAX_UNDO_DEPTH * 2) {
            session.tx("begin").unwrap();
            session.eval_script(&format!("seed({})", 100 + i)).unwrap();
            session.eval_script("seed(1)").unwrap();
            session.tx("rollback").unwrap();
        }
        assert_eq!(depth(&mut session, "undo_depth"), 1);
        assert_eq!(depth(&mut session, "redo_depth"), 1);
        assert_eq!(depth(&mut session, "tx_depth"), 0);

        // History from before the transactions still works.
        session.tx("redo").unwrap();
        assert_eq!(session.tx("status").unwrap()["seed"], 8);
        session.tx("undo").unwrap();
        session.tx("undo").unwrap();
        assert_eq!(session.tx("status").unwrap()["seed"], 42);
    }

    #[test]
    fn committed_evals_stay_undoable() {
        let mut session = RootcauseSession::new();
        session.tx("begin").unwrap();
        session.eval_script("seed(5)").unwrap();
        session.tx("commit").unwrap();
        assert_eq!(depth(&mut session, "undo_depth"), 1);
        session.tx("undo").unwrap();
        assert_eq!(session.tx("status").unwrap()["seed"], 42);
    }
}
