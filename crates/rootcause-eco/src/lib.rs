//! `rootcause-eco` — Coupled climate/light/soil ecological succession, canopy competition,
//! exact UE5 `unreal_triangles` ground snapping (`< 1e-12 m`), and cross-engine scatter export
//! (`Three.js`, `Godot 4`, `Unity`, `Unreal Engine 5 PCG`).

pub mod biomes;
pub use biomes::{
    biome_profile, classify_planet_biome, sample_sub_biome_woody_mask, simulate_wwf_biome_scatter,
    BiomeProfile, BiomeSpeciesRule, DesertSubBiome, WwfBiome,
};

use glam::Vec3;
use rootcause_core::{
    AlphaMode, DeterministicRng, EngineTarget, FloraMesh, LintIssue, LintSeverity, MaterialSpec,
    MeshPrimitive, Vertex,
};
use rootcause_geology::CliffAnchor;
use rootcause_terrain::{GeomorphSuite, HeightField};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Ecological biome presets coupling flora species, rocks, and elevation/moisture niches.
/// Covers legacy presets plus all 14 WWF Terrestrial Ecoregion Biomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BiomePreset {
    Temperate,
    AlpineTimberline,
    Tropical,
    AridOasis,
    TropicalMoist,
    TropicalDry,
    TropicalConifer,
    TemperateBroadleaf,
    TemperateConifer,
    BorealTaiga,
    Savanna,
    TemperateGrassland,
    FloodedGrassland,
    MontaneGrassland,
    Tundra,
    Mediterranean,
    Desert,
    Mangroves,
    CoastalHeadland,
}

impl BiomePreset {
    pub fn from_wwf(w: WwfBiome) -> Self {
        match w {
            WwfBiome::TropicalMoist => Self::TropicalMoist,
            WwfBiome::TropicalDry => Self::TropicalDry,
            WwfBiome::TropicalConifer => Self::TropicalConifer,
            WwfBiome::TemperateBroadleaf => Self::TemperateBroadleaf,
            WwfBiome::TemperateConifer => Self::TemperateConifer,
            WwfBiome::BorealTaiga => Self::BorealTaiga,
            WwfBiome::Savanna => Self::Savanna,
            WwfBiome::TemperateGrassland => Self::TemperateGrassland,
            WwfBiome::FloodedGrassland => Self::FloodedGrassland,
            WwfBiome::MontaneGrassland => Self::MontaneGrassland,
            WwfBiome::Tundra => Self::Tundra,
            WwfBiome::Mediterranean => Self::Mediterranean,
            WwfBiome::Desert => Self::Desert,
            WwfBiome::Mangroves => Self::Mangroves,
            WwfBiome::CoastalHeadland => Self::CoastalHeadland,
        }
    }

    pub fn to_wwf(self) -> WwfBiome {
        match self {
            Self::Temperate | Self::TemperateBroadleaf => WwfBiome::TemperateBroadleaf,
            Self::AlpineTimberline | Self::TemperateConifer => WwfBiome::TemperateConifer,
            Self::Tropical | Self::TropicalMoist => WwfBiome::TropicalMoist,
            Self::AridOasis | Self::Desert => WwfBiome::Desert,
            Self::TropicalDry => WwfBiome::TropicalDry,
            Self::TropicalConifer => WwfBiome::TropicalConifer,
            Self::BorealTaiga => WwfBiome::BorealTaiga,
            Self::Savanna => WwfBiome::Savanna,
            Self::TemperateGrassland => WwfBiome::TemperateGrassland,
            Self::FloodedGrassland => WwfBiome::FloodedGrassland,
            Self::MontaneGrassland => WwfBiome::MontaneGrassland,
            Self::Tundra => WwfBiome::Tundra,
            Self::Mediterranean => WwfBiome::Mediterranean,
            Self::Mangroves => WwfBiome::Mangroves,
            Self::CoastalHeadland => WwfBiome::CoastalHeadland,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "temperate" | "forest" => Some(Self::Temperate),
            "alpine" | "alpine_timberline" | "timberline" => Some(Self::AlpineTimberline),
            "tropical" | "jungle" => Some(Self::Tropical),
            "arid" | "arid_oasis" | "oasis" => Some(Self::AridOasis),
            other => WwfBiome::parse(other).map(Self::from_wwf),
        }
    }

    pub fn slug(&self) -> &'static str {
        match self {
            Self::Temperate => "temperate",
            Self::AlpineTimberline => "alpine_timberline",
            Self::Tropical => "tropical",
            Self::AridOasis => "arid_oasis",
            other => other.to_wwf().slug(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcosystemParams {
    pub biome: BiomePreset,
    /// Annual ecological succession years (`5..=150`, default `60`).
    pub years: u32,
    /// Density multiplier (`0.2..=2.5`, default `1.0`).
    pub density: f32,
    /// Hard cap on total surviving instances (keeps WASM/JSON snappy, default `600`).
    pub max_instances: usize,
    pub seed: u64,
}

impl Default for EcosystemParams {
    fn default() -> Self {
        Self {
            biome: BiomePreset::Temperate,
            years: 60,
            density: 1.0,
            max_instances: 600,
            seed: 42,
        }
    }
}

/// One ecologically placed vegetation or boulder instance snapped to `unreal_triangles`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcoInstance {
    pub id: u32,
    pub species: String,
    pub stratum: String,
    pub age: f32,
    pub seed: u64,
    /// Canonical Z-up RH position in meters (`z == sample_unreal_triangles(x, y)`).
    pub position_m: [f32; 3],
    /// Normalized `[0..1]` terrain coordinates (for Unity `TreeInstance` & splat lookups).
    pub terrain_uv: [f32; 2],
    pub yaw_deg: f32,
    pub scale: f32,
    pub height_m: f32,
    pub crown_radius_m: f32,
    pub slope_deg: f32,
    pub soil_wetness: f32,
    pub svf: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcosystemSummary {
    pub biome: BiomePreset,
    pub years: u32,
    pub instance_count: usize,
    pub species_counts: BTreeMap<String, usize>,
    pub stratum_counts: BTreeMap<String, usize>,
    pub max_ground_snap_err_m: f64,
    pub mean_age: f32,
    pub canopy_cover_pct: f32,
}

#[derive(Debug, Clone)]
pub struct GeneratedEcosystem {
    pub instances: Vec<EcoInstance>,
    pub summary: EcosystemSummary,
    /// Lightweight preview mesh combining terrain + low-poly ecological canopy crowns for 3D inspection.
    pub preview_mesh: FloraMesh,
    pub lint: Vec<LintIssue>,
}

struct SpeciesNiche {
    name: &'static str,
    elev_range_norm: (f32, f32),
    max_slope_deg: f32,
    wetness_pref: f32,
    shade_tolerant: bool,
    mature_height_m: f32,
    crown_ratio: f32,
    is_rock: bool,
}

fn biome_niches(biome: BiomePreset) -> Vec<SpeciesNiche> {
    match biome {
        BiomePreset::Temperate => vec![
            SpeciesNiche {
                name: "european_beech",
                elev_range_norm: (0.02, 0.58),
                max_slope_deg: 32.0,
                wetness_pref: 0.55,
                shade_tolerant: true,
                mature_height_m: 16.5,
                crown_ratio: 0.34,
                is_rock: false,
            },
            SpeciesNiche {
                name: "scots_pine",
                elev_range_norm: (0.28, 0.84),
                max_slope_deg: 40.0,
                wetness_pref: 0.25,
                shade_tolerant: false,
                mature_height_m: 14.0,
                crown_ratio: 0.28,
                is_rock: false,
            },
            SpeciesNiche {
                name: "granite_boulder",
                elev_range_norm: (0.45, 0.98),
                max_slope_deg: 55.0,
                wetness_pref: 0.10,
                shade_tolerant: true,
                mature_height_m: 2.6,
                crown_ratio: 0.55,
                is_rock: true,
            },
        ],
        BiomePreset::AlpineTimberline => vec![
            SpeciesNiche {
                name: "scots_pine",
                elev_range_norm: (0.05, 0.72),
                max_slope_deg: 42.0,
                wetness_pref: 0.30,
                shade_tolerant: false,
                mature_height_m: 11.5,
                crown_ratio: 0.30,
                is_rock: false,
            },
            SpeciesNiche {
                name: "limestone_talus",
                elev_range_norm: (0.35, 1.00),
                max_slope_deg: 62.0,
                wetness_pref: 0.10,
                shade_tolerant: true,
                mature_height_m: 3.0,
                crown_ratio: 0.60,
                is_rock: true,
            },
        ],
        BiomePreset::Tropical => vec![
            SpeciesNiche {
                name: "banana",
                elev_range_norm: (0.00, 0.55),
                max_slope_deg: 28.0,
                wetness_pref: 0.72,
                shade_tolerant: true,
                mature_height_m: 4.8,
                crown_ratio: 0.48,
                is_rock: false,
            },
            SpeciesNiche {
                name: "european_beech",
                elev_range_norm: (0.18, 0.82),
                max_slope_deg: 36.0,
                wetness_pref: 0.55,
                shade_tolerant: true,
                mature_height_m: 18.0,
                crown_ratio: 0.38,
                is_rock: false,
            },
        ],
        BiomePreset::AridOasis => vec![
            SpeciesNiche {
                name: "banana",
                elev_range_norm: (0.00, 0.40),
                max_slope_deg: 22.0,
                wetness_pref: 0.65,
                shade_tolerant: false,
                mature_height_m: 3.8,
                crown_ratio: 0.45,
                is_rock: false,
            },
            SpeciesNiche {
                name: "sandstone_outcrop",
                elev_range_norm: (0.05, 0.95),
                max_slope_deg: 45.0,
                wetness_pref: 0.05,
                shade_tolerant: true,
                mature_height_m: 2.8,
                crown_ratio: 0.65,
                is_rock: true,
            },
        ],
        other => {
            let prof = biome_profile(other.to_wwf(), DesertSubBiome::Scrub);
            prof.species
                .into_iter()
                .map(|r| SpeciesNiche {
                    name: r.species,
                    elev_range_norm: (0.0, 0.96),
                    max_slope_deg: r.max_slope_deg,
                    wetness_pref: 0.45,
                    shade_tolerant: r.stratum != "canopy",
                    mature_height_m: r.max_height_m,
                    crown_ratio: r.crown_ratio,
                    is_rock: false,
                })
                .collect()
        }
    }
}

/// Simulate coupled multi-year ecological succession over `hf` + `geomorph` + optional `cliffs`.
/// Every surviving instance is snapped to `hf.sample_unreal_triangles(x, y)` (`< 1e-12 m`).
pub fn simulate_ecosystem(
    name: &str,
    hf: &HeightField,
    geo: &GeomorphSuite,
    cliffs: &[CliffAnchor],
    params: &EcosystemParams,
) -> GeneratedEcosystem {
    let mut rng = DeterministicRng::new(params.seed ^ 0xEC05_757E);
    let niches = biome_niches(params.biome);
    let stats = hf.stats();
    let relief = stats.relief_m.max(1.0);
    let [world_w, world_h] = hf.world_size_m();
    let world_area = (world_w * world_h).max(1.0);

    // Candidate pool scaled by terrain area, succession years, and density
    let years = params.years.clamp(5, 150);
    let cap = params.max_instances.clamp(20, 4000);
    let rounds = (years / 10).clamp(2, 12);
    let attempts_per_round = ((cap as f32 * 2.2 * params.density.clamp(0.2, 2.5)) / rounds as f32)
        .round() as usize;

    struct LivePlant {
        species_idx: usize,
        x: f64,
        y: f64,
        z: f64,
        uv: [f32; 2],
        age_years: f32,
        yaw_deg: f32,
        slope_deg: f32,
        wetness: f32,
        svf: f32,
        seed: u64,
        shaded: bool,
    }

    let mut plants: Vec<LivePlant> = Vec::with_capacity(cap);
    let dt_round = years as f32 / rounds as f32;

    for round in 0..rounds {
        // 1. Age existing plants & run canopy competition (larger crowns shade/suppress smaller ones)
        for p in &mut plants {
            p.age_years += dt_round;
            p.shaded = false;
        }
        let n_live = plants.len();
        let mut alive = vec![true; n_live];
        for i in 0..n_live {
            if !alive[i] || niches[plants[i].species_idx].is_rock {
                continue;
            }
            let h_i = niches[plants[i].species_idx].mature_height_m
                * (plants[i].age_years / 55.0).clamp(0.18, 1.0).powf(0.75);
            let r_i = (h_i * niches[plants[i].species_idx].crown_ratio).max(1.2);
            for j in (i + 1)..n_live {
                if !alive[j] || niches[plants[j].species_idx].is_rock {
                    continue;
                }
                let dx = (plants[i].x - plants[j].x) as f32;
                let dy = (plants[i].y - plants[j].y) as f32;
                let d2 = dx * dx + dy * dy;
                let h_j = niches[plants[j].species_idx].mature_height_m
                    * (plants[j].age_years / 55.0).clamp(0.18, 1.0).powf(0.75);
                let r_j = (h_j * niches[plants[j].species_idx].crown_ratio).max(1.2);
                let min_r = (r_i + r_j) * 0.58;
                if d2 < min_r * min_r {
                    // Taller tree dominates; shade-intolerant suppressed tree dies, shade-tolerant becomes `low` stratum
                    if h_i >= h_j {
                        if !niches[plants[j].species_idx].shade_tolerant && h_i > h_j * 1.25 {
                            alive[j] = false;
                        } else {
                            plants[j].shaded = true;
                        }
                    } else if !niches[plants[i].species_idx].shade_tolerant && h_j > h_i * 1.25 {
                        alive[i] = false;
                        break;
                    } else {
                        plants[i].shaded = true;
                    }
                }
            }
        }
        let mut kept = Vec::with_capacity(plants.len());
        for (idx, p) in plants.into_iter().enumerate() {
            if alive[idx] {
                kept.push(p);
            }
        }
        plants = kept;

        // 2. Seed dispersal & germination for this succession decade
        let margin = hf.cell_size_m * 1.2;
        for _ in 0..attempts_per_round {
            if plants.len() >= cap {
                break;
            }
            let wx = rng.range_f32(
                hf.origin_xy[0] + margin,
                hf.origin_xy[0] + world_w - margin,
            ) as f64;
            let wy = rng.range_f32(
                hf.origin_xy[1] + margin,
                hf.origin_xy[1] + world_h - margin,
            ) as f64;

            // Reject cliff anchor interiors so trees never intersect extracted cliff blocks
            let in_cliff = cliffs.iter().any(|c| {
                let dx = wx as f32 - c.position_m[0];
                let dy = wy as f32 - c.position_m[1];
                let r = c.size_m * 0.52;
                dx * dx + dy * dy < r * r
            });
            if in_cliff {
                continue;
            }

            let u = ((wx as f32 - hf.origin_xy[0]) / world_w).clamp(0.0, 1.0);
            let v = ((wy as f32 - hf.origin_xy[1]) / world_h).clamp(0.0, 1.0);
            let gx = ((u * (hf.width - 1) as f32).round() as usize).min(hf.width - 1);
            let gy = ((v * (hf.height - 1) as f32).round() as usize).min(hf.height - 1);
            let cell = hf.idx(gx, gy);

            let wz = hf.sample_unreal_triangles(wx, wy);
            let elev_norm = ((wz as f32 - stats.min_z_m) / relief).clamp(0.0, 1.0);
            let slope_deg = hf.slope_rad(gx, gy).to_degrees();
            let wetness = (geo.dinf.log_flow_area[cell] / 5.5).clamp(0.0, 1.0);
            let svf = geo.svf[cell];

            // Pick best-suited species weighted by environmental niche suitability
            let mut best_sp = None;
            let mut best_suit = 0.0f32;
            for (si, niche) in niches.iter().enumerate() {
                if slope_deg > niche.max_slope_deg {
                    continue;
                }
                if niche.is_rock && round > 0 {
                    continue; // geology/boulders establish once at t = 0
                }
                let e_mid = 0.5 * (niche.elev_range_norm.0 + niche.elev_range_norm.1);
                let e_half = (0.5 * (niche.elev_range_norm.1 - niche.elev_range_norm.0)).max(0.08);
                let e_fit = (1.0 - ((elev_norm - e_mid).abs() / (e_half * 1.35)).powi(2)).clamp(0.0, 1.0);
                let w_fit = (1.0 - (wetness - niche.wetness_pref).abs()).clamp(0.15, 1.0);
                let l_fit = if niche.shade_tolerant {
                    0.55 + 0.45 * svf
                } else {
                    svf.powf(1.4)
                };
                let suit = e_fit * w_fit * l_fit * rng.range_f32(0.75, 1.25);
                if suit > best_suit && suit > 0.20 {
                    best_suit = suit;
                    best_sp = Some(si);
                }
            }
            let Some(sp_idx) = best_sp else {
                continue;
            };

            // Quick minimum-spacing check against existing stems
            let min_stem_sep = if niches[sp_idx].is_rock { 4.5 } else { 3.2 };
            let too_close = plants.iter().any(|p| {
                let dx = (p.x - wx) as f32;
                let dy = (p.y - wy) as f32;
                dx * dx + dy * dy < min_stem_sep * min_stem_sep
            });
            if too_close {
                continue;
            }

            plants.push(LivePlant {
                species_idx: sp_idx,
                x: wx,
                y: wy,
                z: wz,
                uv: [u, v],
                age_years: rng.range_f32(2.0, 10.0),
                yaw_deg: rng.range_f32(0.0, 360.0),
                slope_deg,
                wetness,
                svf,
                seed: rng.next_u64(),
                shaded: false,
            });
        }
    }

    // 3. Finalize instances with exact ontogenetic age, forest stratum, and ground-snap verification
    let mut instances = Vec::with_capacity(plants.len());
    let mut species_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut stratum_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut max_snap_err = 0.0f64;
    let mut age_sum = 0.0f64;
    let mut canopy_area_sum = 0.0f64;

    for (idx, p) in plants.iter().enumerate() {
        let niche = &niches[p.species_idx];
        let age = if niche.is_rock {
            1.0
        } else {
            (p.age_years / 70.0).clamp(0.15, 1.0)
        };
        let stratum = if niche.is_rock {
            "ground"
        } else if p.shaded || age < 0.35 {
            "low"
        } else if age > 0.72 && !p.shaded {
            "tall"
        } else {
            "mid"
        };
        let height_m = niche.mature_height_m * (0.28 + 0.72 * age.powf(0.75));
        let scale = (height_m / niche.mature_height_m).clamp(0.30, 1.25);
        let crown_r = height_m * niche.crown_ratio;

        // Verify exact UE5 `unreal_triangles` snap error
        let z_exact = hf.sample_unreal_triangles(p.x, p.y);
        max_snap_err = max_snap_err.max((p.z - z_exact).abs());

        *species_counts.entry(niche.name.to_string()).or_insert(0) += 1;
        *stratum_counts.entry(stratum.to_string()).or_insert(0) += 1;
        age_sum += age as f64;
        if !niche.is_rock {
            canopy_area_sum += std::f64::consts::PI * (crown_r as f64) * (crown_r as f64);
        }

        instances.push(EcoInstance {
            id: idx as u32,
            species: niche.name.to_string(),
            stratum: stratum.to_string(),
            age,
            seed: p.seed,
            position_m: [p.x as f32, p.y as f32, z_exact as f32],
            terrain_uv: p.uv,
            yaw_deg: p.yaw_deg,
            scale,
            height_m,
            crown_radius_m: crown_r,
            slope_deg: p.slope_deg,
            soil_wetness: p.wetness,
            svf: p.svf,
        });
    }

    let summary = EcosystemSummary {
        biome: params.biome,
        years,
        instance_count: instances.len(),
        species_counts,
        stratum_counts,
        max_ground_snap_err_m: max_snap_err,
        mean_age: if instances.is_empty() {
            0.0
        } else {
            (age_sum / instances.len() as f64) as f32
        },
        canopy_cover_pct: ((canopy_area_sum / world_area as f64) * 100.0).min(100.0) as f32,
    };

    let preview_mesh = build_ecosystem_preview_mesh(name, hf, geo, &instances);
    let lint = lint_ecosystem(name, hf, &instances);

    GeneratedEcosystem {
        instances,
        summary,
        preview_mesh,
        lint,
    }
}

/// Deterministic ecology lint (0 tokens when clean).
pub fn lint_ecosystem(name: &str, hf: &HeightField, instances: &[EcoInstance]) -> Vec<LintIssue> {
    let mut issues = Vec::new();
    if instances.is_empty() {
        issues.push(LintIssue {
            code: "EMPTY_ECOSYSTEM".to_string(),
            severity: LintSeverity::Warning,
            asset: name.to_string(),
            message: format!("ecosystem `{name}` produced 0 surviving instances"),
        });
        return issues;
    }
    let mut floating = 0usize;
    for inst in instances {
        let z_ground = hf.sample_unreal_triangles(inst.position_m[0] as f64, inst.position_m[1] as f64) as f32;
        if (inst.position_m[2] - z_ground).abs() > 1e-3 {
            floating += 1;
        }
    }
    if floating > 0 {
        issues.push(LintIssue {
            code: "FLOATING_INSTANCE".to_string(),
            severity: LintSeverity::Error,
            asset: name.to_string(),
            message: format!("{floating} instances in `{name}` failed unreal_triangles ground snap"),
        });
    }
    issues
}

/// Serialize cross-engine scatter stream to JSON transformed into `target`'s exact coordinate frame.
pub fn export_instances_json(
    instances: &[EcoInstance],
    summary: &EcosystemSummary,
    target: EngineTarget,
) -> Vec<u8> {
    let transformed: Vec<serde_json::Value> = instances
        .iter()
        .map(|inst| {
            let p = target.convert_point(Vec3::from_array(inst.position_m));
            serde_json::json!({
                "id": inst.id,
                "species": inst.species,
                "stratum": inst.stratum,
                "age": inst.age,
                "seed": inst.seed,
                "position": p.to_array(),
                "terrain_uv": inst.terrain_uv,
                "yaw_deg": inst.yaw_deg,
                "scale": inst.scale,
                "height_m": inst.height_m
            })
        })
        .collect();
    serde_json::to_vec_pretty(&serde_json::json!({
        "schema_version": "1.0.0",
        "target": target,
        "summary": summary,
        "instances": transformed
    }))
    .unwrap_or_default()
}

/// Serialize UE5 PCG / Unity `TreeInstance` compatible CSV table in `target` coordinates.
pub fn export_instances_csv(instances: &[EcoInstance], target: EngineTarget) -> Vec<u8> {
    let mut out = String::from(
        "id,species,stratum,age,seed,x,y,z,yaw_deg,scale,terrain_x01,terrain_y01,soil_wetness,svf\n",
    );
    for inst in instances {
        let p = target.convert_point(Vec3::from_array(inst.position_m));
        out.push_str(&format!(
            "{},{},{},{:.4},{},{:.5},{:.5},{:.5},{:.2},{:.4},{:.5},{:.5},{:.3},{:.3}\n",
            inst.id,
            inst.species,
            inst.stratum,
            inst.age,
            inst.seed,
            p.x,
            p.y,
            p.z,
            inst.yaw_deg,
            inst.scale,
            inst.terrain_uv[0],
            inst.terrain_uv[1],
            inst.soil_wetness,
            inst.svf
        ));
    }
    out.into_bytes()
}

/// Build a lightweight 3D preview mesh combining terrain + low-poly octahedron tree crowns.
fn build_ecosystem_preview_mesh(
    name: &str,
    hf: &HeightField,
    geo: &GeomorphSuite,
    instances: &[EcoInstance],
) -> FloraMesh {
    let mut mesh = hf.to_flora_mesh(name, Some(&geo.dinf.log_flow_area), Some(&geo.svf), false);
    let mat_idx = mesh.materials.len();
    mesh.materials.push(MaterialSpec {
        name: format!("{name}_canopy_mat"),
        base_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.85,
        metallic: 0.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        texture_index: None,
    });
    let mut prim = MeshPrimitive::new(format!("{name}_crowns"), mat_idx, true);

    // 6-vertex octahedron template for crisp low-poly ecological canopy markers
    let oct_v = [
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(0.0, 0.0, -0.35),
    ];
    let oct_f: [[u32; 3]; 8] = [
        [0, 1, 2],
        [0, 2, 3],
        [0, 3, 4],
        [0, 4, 1],
        [5, 2, 1],
        [5, 3, 2],
        [5, 4, 3],
        [5, 1, 4],
    ];

    for inst in instances {
        let base_p = Vec3::from_array(inst.position_m);
        let col = match inst.species.as_str() {
            "scots_pine" => [0.16, 0.34, 0.16, 1.0],
            "european_beech" => [0.28, 0.48, 0.18, 1.0],
            "banana" => [0.36, 0.58, 0.16, 1.0],
            _ => [0.46, 0.45, 0.43, 1.0],
        };
        let r = inst.crown_radius_m.max(1.2);
        let h = inst.height_m.max(1.8);
        let center = base_p + Vec3::Z * (h * 0.55);
        let v_base = prim.vertices.len() as u32;
        for &ov in &oct_v {
            let pos = center + Vec3::new(ov.x * r, ov.y * r, ov.z * h * 0.48);
            let n = ov.normalize_or_zero();
            prim.vertices.push(Vertex {
                position: pos.to_array(),
                normal: n.to_array(),
                uv: [0.5, 0.5],
                uv2: [0.5, 0.5],
                color: col,
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
        for f in &oct_f {
            prim.indices
                .extend_from_slice(&[v_base + f[0], v_base + f[1], v_base + f[2]]);
        }
    }
    mesh.primitives.push(prim);
    mesh
}

/// Remove ecological instances intersecting a graded road/trail clearance mask (`road_mask > 0.20`)
/// and recompute summary counts & preview mesh cleanly. Returns the number of cleared instances.
pub fn clear_ecosystem_along_road(
    name: &str,
    eco: &mut GeneratedEcosystem,
    hf: &HeightField,
    geo: &GeomorphSuite,
    road_mask: &[f32],
) -> usize {
    if road_mask.len() != hf.width * hf.height {
        return 0;
    }
    let before = eco.instances.len();
    let cs = hf.cell_size_m.max(1e-3);
    eco.instances.retain(|inst| {
        let gx = ((inst.position_m[0] - hf.origin_xy[0]) / cs)
            .round()
            .clamp(0.0, (hf.width - 1) as f32) as usize;
        let gy = ((inst.position_m[1] - hf.origin_xy[1]) / cs)
            .round()
            .clamp(0.0, (hf.height - 1) as f32) as usize;
        let m = road_mask[gy * hf.width + gx];
        m <= 0.20
    });
    let removed = before.saturating_sub(eco.instances.len());
    if removed > 0 {
        eco.summary.instance_count = eco.instances.len();
        eco.summary.species_counts.clear();
        eco.summary.stratum_counts.clear();
        for inst in &eco.instances {
            *eco.summary.species_counts.entry(inst.species.clone()).or_insert(0) += 1;
            *eco.summary.stratum_counts.entry(inst.stratum.clone()).or_insert(0) += 1;
        }
        eco.preview_mesh = build_ecosystem_preview_mesh(name, hf, geo, &eco.instances);
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    use rootcause_terrain::{erode_analytical, generate_uplift_ridge, AnalyticalErosionParams, UpliftParams};

    #[test]
    fn ecosystem_succession_snaps_to_unreal_triangles_and_exports_all_targets() {
        let (mut hf, uplift) = generate_uplift_ridge(&UpliftParams {
            width: 48,
            height: 48,
            cell_size_m: 8.0,
            peak_height_m: 220.0,
            ridge_azimuth_deg: 25.0,
            seed: 42,
        });
        erode_analytical(&mut hf, Some(&uplift), &AnalyticalErosionParams::default());
        let geo = GeomorphSuite::compute(&hf);

        let eco = simulate_ecosystem("temperate_forest", &hf, &geo, &[], &EcosystemParams::default());
        assert!(eco.instances.len() >= 40, "too few instances: {}", eco.instances.len());
        assert!(eco.summary.max_ground_snap_err_m < 1e-12);
        assert!(eco.lint.is_empty(), "eco lint failed: {:?}", eco.lint);

        // Verify UE5 PCG CSV & Godot4 JSON export cleanly
        let csv = String::from_utf8(export_instances_csv(&eco.instances, EngineTarget::Unreal5)).unwrap();
        assert!(csv.lines().count() == eco.instances.len() + 1);
        let json_bytes = export_instances_json(&eco.instances, &eco.summary, EngineTarget::Godot4);
        let val: serde_json::Value = serde_json::from_slice(&json_bytes).unwrap();
        assert_eq!(val["instances"].as_array().unwrap().len(), eco.instances.len());
    }

    #[test]
    fn all_14_wwf_biomes_scatter_4_strata_with_zero_road_bleed() {
        let (hf, _) = generate_uplift_ridge(&UpliftParams {
            width: 48,
            height: 48,
            cell_size_m: 12.0,
            peak_height_m: 65.0,
            ridge_azimuth_deg: 20.0,
            seed: 77,
        });
        let geo = GeomorphSuite::compute(&hf);
        for biome in WwfBiome::ALL {
            let prof = biome_profile(biome, DesertSubBiome::Scrub);
            // Simulate a straight highway along x = 0 with half-width 6m + 2m shoulder = 8m
            let (insts, sum) = simulate_wwf_biome_scatter(&prof, &hf, &geo, 0.25, 2500, 42, |wx, _| {
                wx.abs() - 8.0
            });
            assert!(!insts.is_empty(), "{biome:?}: expected instances");
            assert!(sum.max_ground_snap_err_m < 1e-12, "{biome:?}: ground snap err");
            for inst in &insts {
                assert!(
                    inst.position_m[0].abs() >= 8.0,
                    "{biome:?}: instance bled onto highway at x={}",
                    inst.position_m[0]
                );
            }
        }
    }
}
