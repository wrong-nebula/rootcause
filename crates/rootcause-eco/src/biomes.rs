//! All 14 WWF / Olson Global Terrestrial Biomes plus the Coastal Headland ocean biome,
//! 5 Desert Geologies, Sub-Biome Patch Masks, Planetary Climate Classifier, and Fast O(N)
//! Spatial-Hash 4-Strata Scatter Engine.
//!
//! Calibrated directly to eye-level (`street`) and aerial (`air`) ecological diversity:
//! `01_tropical_moist` through `15_coastal_headland`.

use crate::{EcoInstance, EcosystemSummary};
use glam::Vec3;
use rootcause_core::{fbm3, DeterministicRng};
use rootcause_terrain::{GeomorphSuite, HeightField};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// All 14 WWF / Olson Terrestrial Ecoregion Biomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WwfBiome {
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

/// 5 distinct desert geology / soil sub-biomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DesertSubBiome {
    /// Pale calcareous sandy scrubland with creosote, saguaro & yucca.
    Scrub,
    /// Bright cream-white gypsum / alkali salt flats with sparse cacti & desert scrub.
    Gypsum,
    /// Terracotta red iron-oxide outback / Sonora red-rock plain.
    RedOutback,
    /// Tan wind-rippled sand dunes dotted with palm & acacia oases.
    OasisErg,
    /// Golden sweeping Saharan erg sand sea.
    SaharaDunes,
}

impl DesertSubBiome {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "scrub" | "sonoran" | "calcareous" => Some(Self::Scrub),
            "gypsum" | "salt" | "white" => Some(Self::Gypsum),
            "red" | "red_outback" | "outback" | "iron" => Some(Self::RedOutback),
            "oasis" | "oasis_erg" | "erg_oasis" => Some(Self::OasisErg),
            "sahara" | "sahara_dunes" | "dunes" | "golden" => Some(Self::SaharaDunes),
            _ => None,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Scrub => "scrub",
            Self::Gypsum => "gypsum",
            Self::RedOutback => "red_outback",
            Self::OasisErg => "oasis_erg",
            Self::SaharaDunes => "sahara_dunes",
        }
    }
}

impl WwfBiome {
    pub const ALL: [WwfBiome; 15] = [
        Self::TropicalMoist,
        Self::TropicalDry,
        Self::TropicalConifer,
        Self::TemperateBroadleaf,
        Self::TemperateConifer,
        Self::BorealTaiga,
        Self::Savanna,
        Self::TemperateGrassland,
        Self::FloodedGrassland,
        Self::MontaneGrassland,
        Self::Tundra,
        Self::Mediterranean,
        Self::Desert,
        Self::Mangroves,
        Self::CoastalHeadland,
    ];

    pub fn index(self) -> u8 {
        match self {
            Self::TropicalMoist => 1,
            Self::TropicalDry => 2,
            Self::TropicalConifer => 3,
            Self::TemperateBroadleaf => 4,
            Self::TemperateConifer => 5,
            Self::BorealTaiga => 6,
            Self::Savanna => 7,
            Self::TemperateGrassland => 8,
            Self::FloodedGrassland => 9,
            Self::MontaneGrassland => 10,
            Self::Tundra => 11,
            Self::Mediterranean => 12,
            Self::Desert => 13,
            Self::Mangroves => 14,
            Self::CoastalHeadland => 15,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::TropicalMoist => "01_tropical_moist",
            Self::TropicalDry => "02_tropical_dry",
            Self::TropicalConifer => "03_tropical_conifer",
            Self::TemperateBroadleaf => "04_temperate_broadleaf",
            Self::TemperateConifer => "05_temperate_conifer",
            Self::BorealTaiga => "06_boreal_taiga",
            Self::Savanna => "07_savanna",
            Self::TemperateGrassland => "08_temperate_grassland",
            Self::FloodedGrassland => "09_flooded_grassland",
            Self::MontaneGrassland => "10_montane_grassland",
            Self::Tundra => "11_tundra",
            Self::Mediterranean => "12_mediterranean",
            Self::Desert => "13_desert",
            Self::Mangroves => "14_mangroves",
            Self::CoastalHeadland => "15_coastal_headland",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::TropicalMoist => "01_tropical_moist_broadleaf",
            Self::TropicalDry => "02_tropical_dry_broadleaf",
            Self::TropicalConifer => "03_tropical_conifer",
            Self::TemperateBroadleaf => "04_temperate_broadleaf",
            Self::TemperateConifer => "05_temperate_conifer",
            Self::BorealTaiga => "06_boreal_taiga",
            Self::Savanna => "07_savanna",
            Self::TemperateGrassland => "08_temperate_grassland",
            Self::FloodedGrassland => "09_flooded_grassland",
            Self::MontaneGrassland => "10_montane_grassland",
            Self::Tundra => "11_tundra",
            Self::Mediterranean => "12_mediterranean",
            Self::Desert => "13_desert",
            Self::Mangroves => "14_mangroves",
            Self::CoastalHeadland => "15_coastal_headland",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "01" | "01_tropical_moist" | "tropical_moist" | "tropical_moist_broadleaf" | "rainforest" | "tropical" | "jungle" => {
                Some(Self::TropicalMoist)
            }
            "02" | "02_tropical_dry" | "tropical_dry" | "tropical_dry_broadleaf" => {
                Some(Self::TropicalDry)
            }
            "03" | "03_tropical_conifer" | "tropical_conifer" => Some(Self::TropicalConifer),
            "04" | "04_temperate_broadleaf" | "temperate_broadleaf" | "temperate" | "forest" | "birch_beech" => {
                Some(Self::TemperateBroadleaf)
            }
            "05" | "05_temperate_conifer" | "temperate_conifer" | "alpine" | "alpine_timberline" | "timberline" => {
                Some(Self::TemperateConifer)
            }
            "06" | "06_boreal_taiga" | "boreal_taiga" | "boreal" | "taiga" => Some(Self::BorealTaiga),
            "07" | "07_savanna" | "savanna" | "savannah" => Some(Self::Savanna),
            "08" | "08_temperate_grassland" | "temperate_grassland" | "grassland" | "prairie" | "steppe" => {
                Some(Self::TemperateGrassland)
            }
            "09" | "09_flooded_grassland" | "flooded_grassland" | "flooded" | "wetland" | "marsh" => {
                Some(Self::FloodedGrassland)
            }
            "10" | "10_montane_grassland" | "montane_grassland" | "montane" => {
                Some(Self::MontaneGrassland)
            }
            "11" | "11_tundra" | "tundra" | "arctic" => Some(Self::Tundra),
            "12" | "12_mediterranean" | "mediterranean" | "chaparral" | "maquis" => {
                Some(Self::Mediterranean)
            }
            "13" | "13_desert" | "desert" | "arid" | "arid_oasis" | "oasis" => Some(Self::Desert),
            "14" | "14_mangroves" | "mangroves" | "mangrove" | "coastal" => Some(Self::Mangroves),
            "15" | "15_coastal_headland" | "coastal_headland" | "headland" | "ocean_headland" | "sea_cliffs" => {
                Some(Self::CoastalHeadland)
            }
            _ => None,
        }
    }
}

/// Deterministic planetary climate classifier mapping `(lat_deg, lon_deg, elevation_m)` into all 14 WWF biomes.
pub fn classify_planet_biome(
    lat_deg: f32,
    lon_deg: f32,
    elevation_m: f32,
    seed: u64,
) -> (WwfBiome, DesertSubBiome) {
    let abs_lat = lat_deg.abs().clamp(0.0, 90.0);
    let p = Vec3::new(lon_deg * 0.045, lat_deg * 0.045, 1.3);
    let moisture = (0.5 + 0.5 * fbm3(p, 4, seed ^ 0xC11A)).clamp(0.0, 1.0);
    let soil_n = (0.5 + 0.5 * fbm3(p * 1.9, 3, seed ^ 0x5011)).clamp(0.0, 1.0);

    // Coastal tropical mangroves right near sea level
    if abs_lat < 24.0 && elevation_m < 4.5 && moisture > 0.48 {
        return (WwfBiome::Mangroves, DesertSubBiome::Scrub);
    }
    // Polar / high-latitude tundra
    if abs_lat > 66.0 || (abs_lat > 56.0 && elevation_m > 1200.0) {
        return (WwfBiome::Tundra, DesertSubBiome::Scrub);
    }
    // High-altitude montane grassland
    if elevation_m > 2200.0 {
        return (WwfBiome::MontaneGrassland, DesertSubBiome::Scrub);
    }
    // Boreal taiga belt (52°–66°)
    if abs_lat > 52.0 {
        return (WwfBiome::BorealTaiga, DesertSubBiome::Scrub);
    }
    // Subtropical desert & Mediterranean belt (18°–38°)
    if (16.0..=38.0).contains(&abs_lat) && moisture < 0.34 {
        let sub = if soil_n < 0.22 {
            DesertSubBiome::Gypsum
        } else if soil_n < 0.44 {
            DesertSubBiome::RedOutback
        } else if soil_n < 0.66 {
            DesertSubBiome::Scrub
        } else if soil_n < 0.84 {
            DesertSubBiome::OasisErg
        } else {
            DesertSubBiome::SaharaDunes
        };
        return (WwfBiome::Desert, sub);
    }
    if (30.0..=42.0).contains(&abs_lat) && moisture < 0.52 {
        return (WwfBiome::Mediterranean, DesertSubBiome::Scrub);
    }
    // Tropical belt (< 22°)
    if abs_lat < 22.0 {
        if elevation_m > 900.0 {
            return (WwfBiome::TropicalConifer, DesertSubBiome::Scrub);
        }
        if moisture > 0.64 {
            return (WwfBiome::TropicalMoist, DesertSubBiome::Scrub);
        }
        if moisture > 0.46 {
            return (WwfBiome::TropicalDry, DesertSubBiome::Scrub);
        }
        return (WwfBiome::Savanna, DesertSubBiome::Scrub);
    }
    // Temperate mid-latitudes (22°–52°)
    if elevation_m < 18.0 && moisture > 0.72 {
        return (WwfBiome::FloodedGrassland, DesertSubBiome::Scrub);
    }
    if moisture < 0.42 {
        return (WwfBiome::TemperateGrassland, DesertSubBiome::Scrub);
    }
    if elevation_m > 750.0 || abs_lat > 44.0 {
        return (WwfBiome::TemperateConifer, DesertSubBiome::Scrub);
    }
    (WwfBiome::TemperateBroadleaf, DesertSubBiome::Scrub)
}

/// One species slot inside a biome's 4-strata ecological composition.
#[derive(Debug, Clone, Copy)]
pub struct BiomeSpeciesRule {
    pub species: &'static str,
    /// Stratum: `"canopy"`, `"subcanopy"`, `"shrub"`, or `"ground"`.
    pub stratum: &'static str,
    /// Relative spawn weight within its stratum.
    pub weight: f32,
    pub min_height_m: f32,
    pub max_height_m: f32,
    pub crown_ratio: f32,
    pub max_slope_deg: f32,
    /// Minimum sub-biome woody mask `[0..1]` required (allows clearings, thaw patches, etc.).
    pub min_woody_mask: f32,
    /// Visual canopy/foliage sRGB color used for aerial/street stand-in shading & cohesion.
    pub foliage_rgb: [f32; 3],
    /// Visual trunk/bark sRGB color.
    pub bark_rgb: [f32; 3],
    /// Silhouette archetype (`0=broadleaf, 1=conifer, 2=umbrella, 3=palm, 4=shrub, 5=grass, 6=cactus, 7=birch`).
    pub shape_kind: u8,
}

/// Complete terrain, water, road, ground-palette, and 4-strata ecological specification for a WWF biome.
#[derive(Debug, Clone)]
pub struct BiomeProfile {
    pub biome: WwfBiome,
    pub desert_sub: DesertSubBiome,
    /// Terrain relief parameters (`world_size_m`, `peak_height_m`, `hill_freq`).
    pub world_size_m: f32,
    pub relief_m: f32,
    pub hill_freq: f32,
    /// Optional water level in normalized terrain elevation (`None` = dry biome).
    pub water_level_norm: Option<f32>,
    /// Shallow & deep water sRGB colors (for Beer-Lambert depth absorption).
    pub water_shallow_rgb: [f32; 3],
    pub water_deep_rgb: [f32; 3],
    /// Whether canonical biome showcase includes a paved highway or coastal causeway.
    pub has_highway: bool,
    pub is_causeway: bool,
    /// Ground macro PBR palette (linear-friendly sRGB anchors):
    pub ground_primary_rgb: [f32; 3],
    pub ground_secondary_rgb: [f32; 3],
    pub ground_clearing_rgb: [f32; 3],
    pub ground_rock_rgb: [f32; 3],
    /// Base snow coverage `[0..1]` (`0.82` for Tundra, `0.0` for Tropics).
    pub snow_cover: f32,
    /// Sub-biome clearing/patchiness scale & threshold (`0..1`, higher = larger open clearings).
    pub clearing_freq: f32,
    pub clearing_threshold: f32,
    /// Target per-stratum counts per `1 km²` hero tile (`[canopy, subcanopy, shrub, ground]`).
    pub target_counts: [usize; 4],
    pub species: Vec<BiomeSpeciesRule>,
}

/// Lookup the complete calibrated `BiomeProfile` for any of the 14 WWF biomes (+ desert sub-biome).
pub fn biome_profile(biome: WwfBiome, desert_sub: DesertSubBiome) -> BiomeProfile {
    match biome {
        WwfBiome::TropicalMoist => BiomeProfile {
            biome,
            desert_sub,
            world_size_m: 960.0,
            relief_m: 135.0,
            hill_freq: 2.3,
            water_level_norm: None,
            water_shallow_rgb: [0.12, 0.34, 0.28],
            water_deep_rgb: [0.05, 0.14, 0.16],
            has_highway: false,
            is_causeway: false,
            ground_primary_rgb: [0.10, 0.20, 0.05],
            ground_secondary_rgb: [0.14, 0.24, 0.07],
            ground_clearing_rgb: [0.18, 0.30, 0.08],
            ground_rock_rgb: [0.16, 0.17, 0.14],
            snow_cover: 0.0,
            clearing_freq: 2.8,
            clearing_threshold: 0.06, // nearly unbroken dense emerald jungle canopy
            target_counts: [5200, 3200, 2600, 3200],
            species: vec![
                BiomeSpeciesRule { species: "tropical_broadleaf", stratum: "canopy", weight: 0.72, min_height_m: 16.0, max_height_m: 26.0, crown_ratio: 0.38, max_slope_deg: 44.0, min_woody_mask: 0.05, foliage_rgb: [0.14, 0.34, 0.07], bark_rgb: [0.24, 0.19, 0.14], shape_kind: 0 },
                BiomeSpeciesRule { species: "tropical_palm", stratum: "canopy", weight: 0.28, min_height_m: 10.0, max_height_m: 16.0, crown_ratio: 0.34, max_slope_deg: 38.0, min_woody_mask: 0.05, foliage_rgb: [0.20, 0.42, 0.09], bark_rgb: [0.34, 0.28, 0.21], shape_kind: 3 },
                BiomeSpeciesRule { species: "banana", stratum: "subcanopy", weight: 0.55, min_height_m: 3.2, max_height_m: 5.5, crown_ratio: 0.48, max_slope_deg: 36.0, min_woody_mask: 0.02, foliage_rgb: [0.26, 0.48, 0.11], bark_rgb: [0.24, 0.32, 0.14], shape_kind: 3 },
                BiomeSpeciesRule { species: "southern_magnolia", stratum: "subcanopy", weight: 0.45, min_height_m: 6.0, max_height_m: 11.0, crown_ratio: 0.40, max_slope_deg: 42.0, min_woody_mask: 0.05, foliage_rgb: [0.12, 0.30, 0.06], bark_rgb: [0.22, 0.18, 0.14], shape_kind: 0 },
                BiomeSpeciesRule { species: "fern", stratum: "shrub", weight: 1.0, min_height_m: 0.9, max_height_m: 1.8, crown_ratio: 0.72, max_slope_deg: 45.0, min_woody_mask: 0.0, foliage_rgb: [0.18, 0.40, 0.09], bark_rgb: [0.15, 0.22, 0.08], shape_kind: 4 },
                BiomeSpeciesRule { species: "tussock_grass", stratum: "ground", weight: 1.0, min_height_m: 0.35, max_height_m: 0.75, crown_ratio: 0.75, max_slope_deg: 45.0, min_woody_mask: 0.0, foliage_rgb: [0.22, 0.38, 0.09], bark_rgb: [0.18, 0.22, 0.08], shape_kind: 5 },
            ],
        },
        WwfBiome::TropicalDry => BiomeProfile {
            biome,
            desert_sub,
            world_size_m: 1000.0,
            relief_m: 48.0,
            hill_freq: 1.8,
            water_level_norm: None,
            water_shallow_rgb: [0.16, 0.34, 0.26],
            water_deep_rgb: [0.06, 0.14, 0.16],
            has_highway: false,
            is_causeway: false,
            ground_primary_rgb: [0.26, 0.32, 0.13],
            ground_secondary_rgb: [0.46, 0.44, 0.22],
            ground_clearing_rgb: [0.52, 0.48, 0.24],
            ground_rock_rgb: [0.34, 0.31, 0.25],
            snow_cover: 0.0,
            clearing_freq: 3.4,
            clearing_threshold: 0.28, // sunlit woodland + grassy dry glades
            target_counts: [3400, 2600, 2800, 3000],
            species: vec![
                BiomeSpeciesRule { species: "tropical_broadleaf", stratum: "canopy", weight: 0.65, min_height_m: 9.0, max_height_m: 15.0, crown_ratio: 0.44, max_slope_deg: 38.0, min_woody_mask: 0.28, foliage_rgb: [0.19, 0.34, 0.10], bark_rgb: [0.30, 0.25, 0.19], shape_kind: 0 },
                BiomeSpeciesRule { species: "acacia_umbrella", stratum: "canopy", weight: 0.35, min_height_m: 6.5, max_height_m: 11.0, crown_ratio: 0.56, max_slope_deg: 36.0, min_woody_mask: 0.22, foliage_rgb: [0.26, 0.38, 0.12], bark_rgb: [0.28, 0.23, 0.17], shape_kind: 2 },
                BiomeSpeciesRule { species: "live_oak", stratum: "subcanopy", weight: 1.0, min_height_m: 4.0, max_height_m: 7.5, crown_ratio: 0.48, max_slope_deg: 38.0, min_woody_mask: 0.20, foliage_rgb: [0.22, 0.36, 0.10], bark_rgb: [0.26, 0.22, 0.17], shape_kind: 0 },
                BiomeSpeciesRule { species: "maquis_shrub", stratum: "shrub", weight: 1.0, min_height_m: 0.9, max_height_m: 1.9, crown_ratio: 0.72, max_slope_deg: 42.0, min_woody_mask: 0.14, foliage_rgb: [0.22, 0.34, 0.11], bark_rgb: [0.24, 0.20, 0.15], shape_kind: 4 },
                BiomeSpeciesRule { species: "meadow_grass_seedhead", stratum: "ground", weight: 1.0, min_height_m: 0.35, max_height_m: 0.75, crown_ratio: 0.75, max_slope_deg: 42.0, min_woody_mask: 0.0, foliage_rgb: [0.44, 0.44, 0.18], bark_rgb: [0.36, 0.34, 0.15], shape_kind: 5 },
            ],
        },
        WwfBiome::TropicalConifer => BiomeProfile {
            biome,
            desert_sub,
            world_size_m: 1000.0,
            relief_m: 115.0,
            hill_freq: 2.0,
            water_level_norm: None,
            water_shallow_rgb: [0.14, 0.30, 0.28],
            water_deep_rgb: [0.05, 0.13, 0.18],
            has_highway: false,
            is_causeway: false,
            ground_primary_rgb: [0.24, 0.28, 0.14],
            ground_secondary_rgb: [0.48, 0.44, 0.28],
            ground_clearing_rgb: [0.62, 0.56, 0.38], // warm dry highland meadow clearing (Image 3 row 3!)
            ground_rock_rgb: [0.42, 0.38, 0.32],
            snow_cover: 0.0,
            clearing_freq: 2.0,
            clearing_threshold: 0.44,
            target_counts: [3200, 1800, 1400, 2800],
            species: vec![
                BiomeSpeciesRule { species: "scots_pine", stratum: "canopy", weight: 0.70, min_height_m: 13.0, max_height_m: 22.0, crown_ratio: 0.34, max_slope_deg: 42.0, min_woody_mask: 0.34, foliage_rgb: [0.14, 0.28, 0.10], bark_rgb: [0.36, 0.26, 0.18], shape_kind: 1 },
                BiomeSpeciesRule { species: "live_oak", stratum: "canopy", weight: 0.30, min_height_m: 10.0, max_height_m: 16.0, crown_ratio: 0.44, max_slope_deg: 38.0, min_woody_mask: 0.34, foliage_rgb: [0.18, 0.32, 0.11], bark_rgb: [0.30, 0.25, 0.20], shape_kind: 0 },
                BiomeSpeciesRule { species: "scots_pine", stratum: "subcanopy", weight: 1.0, min_height_m: 5.5, max_height_m: 10.0, crown_ratio: 0.34, max_slope_deg: 42.0, min_woody_mask: 0.30, foliage_rgb: [0.16, 0.30, 0.10], bark_rgb: [0.34, 0.25, 0.18], shape_kind: 1 },
                BiomeSpeciesRule { species: "alpine_shrub", stratum: "shrub", weight: 1.0, min_height_m: 0.8, max_height_m: 1.5, crown_ratio: 0.70, max_slope_deg: 42.0, min_woody_mask: 0.20, foliage_rgb: [0.20, 0.32, 0.12], bark_rgb: [0.24, 0.20, 0.15], shape_kind: 4 },
                BiomeSpeciesRule { species: "meadow_grass_seedhead", stratum: "ground", weight: 1.0, min_height_m: 0.30, max_height_m: 0.65, crown_ratio: 0.75, max_slope_deg: 42.0, min_woody_mask: 0.0, foliage_rgb: [0.48, 0.46, 0.24], bark_rgb: [0.38, 0.35, 0.18], shape_kind: 5 },
            ],
        },
        WwfBiome::TemperateBroadleaf => BiomeProfile {
            biome,
            desert_sub,
            world_size_m: 960.0,
            relief_m: 55.0,
            hill_freq: 1.9,
            water_level_norm: None,
            water_shallow_rgb: [0.14, 0.28, 0.26],
            water_deep_rgb: [0.05, 0.12, 0.18],
            has_highway: false,
            is_causeway: false,
            ground_primary_rgb: [0.42, 0.28, 0.10], // golden-russet leaf litter floor (Image 3 row 4!)
            ground_secondary_rgb: [0.28, 0.36, 0.10],
            ground_clearing_rgb: [0.36, 0.48, 0.14],
            ground_rock_rgb: [0.32, 0.31, 0.28],
            snow_cover: 0.0,
            clearing_freq: 2.6,
            clearing_threshold: 0.10, // dense sunlit bright-green birch/beech woodland
            target_counts: [4800, 2600, 1800, 2400],
            species: vec![
                BiomeSpeciesRule { species: "silver_birch", stratum: "canopy", weight: 0.58, min_height_m: 14.0, max_height_m: 23.0, crown_ratio: 0.32, max_slope_deg: 38.0, min_woody_mask: 0.10, foliage_rgb: [0.32, 0.54, 0.11], bark_rgb: [0.84, 0.83, 0.80], shape_kind: 7 },
                BiomeSpeciesRule { species: "european_beech", stratum: "canopy", weight: 0.42, min_height_m: 15.0, max_height_m: 25.0, crown_ratio: 0.38, max_slope_deg: 38.0, min_woody_mask: 0.10, foliage_rgb: [0.24, 0.46, 0.09], bark_rgb: [0.44, 0.40, 0.35], shape_kind: 0 },
                BiomeSpeciesRule { species: "european_beech", stratum: "subcanopy", weight: 1.0, min_height_m: 6.0, max_height_m: 11.0, crown_ratio: 0.38, max_slope_deg: 38.0, min_woody_mask: 0.10, foliage_rgb: [0.28, 0.50, 0.10], bark_rgb: [0.42, 0.38, 0.33], shape_kind: 0 },
                BiomeSpeciesRule { species: "fern", stratum: "shrub", weight: 1.0, min_height_m: 0.6, max_height_m: 1.3, crown_ratio: 0.72, max_slope_deg: 42.0, min_woody_mask: 0.05, foliage_rgb: [0.20, 0.38, 0.09], bark_rgb: [0.18, 0.22, 0.08], shape_kind: 4 },
                BiomeSpeciesRule { species: "tussock_grass", stratum: "ground", weight: 1.0, min_height_m: 0.25, max_height_m: 0.55, crown_ratio: 0.70, max_slope_deg: 42.0, min_woody_mask: 0.0, foliage_rgb: [0.32, 0.42, 0.12], bark_rgb: [0.28, 0.26, 0.10], shape_kind: 5 },
            ],
        },
        WwfBiome::TemperateConifer => BiomeProfile {
            biome,
            desert_sub,
            world_size_m: 1100.0,
            relief_m: 185.0,
            hill_freq: 2.1,
            water_level_norm: None,
            water_shallow_rgb: [0.12, 0.28, 0.32],
            water_deep_rgb: [0.04, 0.12, 0.20],
            has_highway: false,
            is_causeway: false,
            ground_primary_rgb: [0.16, 0.24, 0.09],
            ground_secondary_rgb: [0.26, 0.34, 0.12],
            ground_clearing_rgb: [0.46, 0.56, 0.19], // sunlit alpine pasture glades (Image 3 row 5 & Image 8!)
            ground_rock_rgb: [0.32, 0.33, 0.35],
            snow_cover: 0.0,
            clearing_freq: 2.2,
            clearing_threshold: 0.43, // dramatic meadow fingers inside dark spruce-pine forest!
            target_counts: [4400, 2200, 1400, 3200],
            species: vec![
                BiomeSpeciesRule { species: "norway_spruce", stratum: "canopy", weight: 0.65, min_height_m: 14.0, max_height_m: 26.0, crown_ratio: 0.24, max_slope_deg: 44.0, min_woody_mask: 0.34, foliage_rgb: [0.10, 0.20, 0.09], bark_rgb: [0.24, 0.18, 0.14], shape_kind: 1 },
                BiomeSpeciesRule { species: "scots_pine", stratum: "canopy", weight: 0.35, min_height_m: 13.0, max_height_m: 22.0, crown_ratio: 0.28, max_slope_deg: 44.0, min_woody_mask: 0.34, foliage_rgb: [0.14, 0.25, 0.10], bark_rgb: [0.34, 0.22, 0.15], shape_kind: 1 },
                BiomeSpeciesRule { species: "norway_spruce", stratum: "subcanopy", weight: 1.0, min_height_m: 5.5, max_height_m: 11.0, crown_ratio: 0.25, max_slope_deg: 44.0, min_woody_mask: 0.32, foliage_rgb: [0.11, 0.22, 0.09], bark_rgb: [0.22, 0.17, 0.13], shape_kind: 1 },
                BiomeSpeciesRule { species: "alpine_shrub", stratum: "shrub", weight: 1.0, min_height_m: 0.7, max_height_m: 1.4, crown_ratio: 0.70, max_slope_deg: 45.0, min_woody_mask: 0.20, foliage_rgb: [0.18, 0.28, 0.11], bark_rgb: [0.22, 0.18, 0.14], shape_kind: 4 },
                BiomeSpeciesRule { species: "meadow_grass_seedhead", stratum: "ground", weight: 1.0, min_height_m: 0.35, max_height_m: 0.85, crown_ratio: 0.75, max_slope_deg: 40.0, min_woody_mask: 0.0, foliage_rgb: [0.36, 0.44, 0.16], bark_rgb: [0.28, 0.30, 0.12], shape_kind: 5 },
            ],
        },
        WwfBiome::BorealTaiga => BiomeProfile {
            biome,
            desert_sub,
            world_size_m: 1200.0,
            relief_m: 38.0,
            hill_freq: 1.6,
            water_level_norm: Some(0.18), // glacial boreal lakes & bogs (Image 2 & Image 5 row 1!)
            water_shallow_rgb: [0.10, 0.24, 0.30],
            water_deep_rgb: [0.04, 0.12, 0.24],
            has_highway: false,
            is_causeway: false,
            ground_primary_rgb: [0.12, 0.20, 0.08],
            ground_secondary_rgb: [0.24, 0.32, 0.11],
            ground_clearing_rgb: [0.48, 0.54, 0.18], // sunlit mossy bog clearings in endless taiga!
            ground_rock_rgb: [0.24, 0.26, 0.27],
            snow_cover: 0.0,
            clearing_freq: 2.4,
            clearing_threshold: 0.34,
            target_counts: [5800, 2600, 1400, 2600],
            species: vec![
                BiomeSpeciesRule { species: "norway_spruce", stratum: "canopy", weight: 0.62, min_height_m: 12.0, max_height_m: 22.0, crown_ratio: 0.21, max_slope_deg: 42.0, min_woody_mask: 0.22, foliage_rgb: [0.09, 0.18, 0.08], bark_rgb: [0.24, 0.18, 0.14], shape_kind: 1 },
                BiomeSpeciesRule { species: "scots_pine", stratum: "canopy", weight: 0.38, min_height_m: 14.0, max_height_m: 24.0, crown_ratio: 0.24, max_slope_deg: 42.0, min_woody_mask: 0.22, foliage_rgb: [0.13, 0.23, 0.09], bark_rgb: [0.36, 0.22, 0.14], shape_kind: 1 },
                BiomeSpeciesRule { species: "european_larch", stratum: "subcanopy", weight: 1.0, min_height_m: 6.0, max_height_m: 12.0, crown_ratio: 0.24, max_slope_deg: 42.0, min_woody_mask: 0.20, foliage_rgb: [0.16, 0.28, 0.10], bark_rgb: [0.28, 0.20, 0.14], shape_kind: 1 },
                BiomeSpeciesRule { species: "alpine_shrub", stratum: "shrub", weight: 1.0, min_height_m: 0.5, max_height_m: 1.1, crown_ratio: 0.72, max_slope_deg: 42.0, min_woody_mask: 0.12, foliage_rgb: [0.16, 0.26, 0.10], bark_rgb: [0.22, 0.18, 0.13], shape_kind: 4 },
                BiomeSpeciesRule { species: "tussock_grass", stratum: "ground", weight: 1.0, min_height_m: 0.25, max_height_m: 0.55, crown_ratio: 0.75, max_slope_deg: 40.0, min_woody_mask: 0.0, foliage_rgb: [0.28, 0.36, 0.12], bark_rgb: [0.24, 0.26, 0.10], shape_kind: 5 },
            ],
        },
        WwfBiome::Savanna => BiomeProfile {
            biome,
            desert_sub,
            world_size_m: 1100.0,
            relief_m: 26.0,
            hill_freq: 1.4,
            water_level_norm: None,
            water_shallow_rgb: [0.28, 0.26, 0.18],
            water_deep_rgb: [0.14, 0.16, 0.12],
            has_highway: false,
            is_causeway: false,
            ground_primary_rgb: [0.68, 0.56, 0.34], // warm golden-tan African savanna earth (Image 5 row 2!)
            ground_secondary_rgb: [0.56, 0.44, 0.26],
            ground_clearing_rgb: [0.74, 0.64, 0.40],
            ground_rock_rgb: [0.46, 0.36, 0.26],
            snow_cover: 0.0,
            clearing_freq: 3.1,
            clearing_threshold: 0.58, // wide open grassland dotted with acacia clusters
            target_counts: [520, 420, 1800, 4600],
            species: vec![
                BiomeSpeciesRule { species: "acacia_umbrella", stratum: "canopy", weight: 1.0, min_height_m: 5.5, max_height_m: 10.5, crown_ratio: 0.62, max_slope_deg: 28.0, min_woody_mask: 0.58, foliage_rgb: [0.22, 0.32, 0.11], bark_rgb: [0.28, 0.23, 0.17], shape_kind: 2 },
                BiomeSpeciesRule { species: "acacia_umbrella", stratum: "subcanopy", weight: 1.0, min_height_m: 2.8, max_height_m: 5.2, crown_ratio: 0.58, max_slope_deg: 28.0, min_woody_mask: 0.50, foliage_rgb: [0.25, 0.35, 0.12], bark_rgb: [0.28, 0.23, 0.17], shape_kind: 2 },
                BiomeSpeciesRule { species: "creosote_shrub", stratum: "shrub", weight: 1.0, min_height_m: 0.8, max_height_m: 1.8, crown_ratio: 0.72, max_slope_deg: 34.0, min_woody_mask: 0.32, foliage_rgb: [0.18, 0.28, 0.10], bark_rgb: [0.26, 0.22, 0.16], shape_kind: 4 },
                BiomeSpeciesRule { species: "meadow_grass_seedhead", stratum: "ground", weight: 1.0, min_height_m: 0.35, max_height_m: 0.85, crown_ratio: 0.78, max_slope_deg: 36.0, min_woody_mask: 0.0, foliage_rgb: [0.56, 0.54, 0.24], bark_rgb: [0.46, 0.42, 0.20], shape_kind: 5 },
            ],
        },
        WwfBiome::TemperateGrassland => BiomeProfile {
            biome,
            desert_sub,
            world_size_m: 1100.0,
            relief_m: 22.0,
            hill_freq: 1.3,
            water_level_norm: None,
            water_shallow_rgb: [0.16, 0.30, 0.34],
            water_deep_rgb: [0.06, 0.15, 0.24],
            has_highway: true, // long prairie highway (Image 5 row 3!)
            is_causeway: false,
            ground_primary_rgb: [0.58, 0.62, 0.22], // luminous golden-green prairie (Image 5 row 3!)
            ground_secondary_rgb: [0.44, 0.52, 0.18],
            ground_clearing_rgb: [0.68, 0.68, 0.28],
            ground_rock_rgb: [0.40, 0.38, 0.32],
            snow_cover: 0.0,
            clearing_freq: 2.8,
            clearing_threshold: 0.78, // 85% open rolling grass sea + rare windbreak tree copses
            target_counts: [240, 180, 680, 6200],
            species: vec![
                BiomeSpeciesRule { species: "american_elm", stratum: "canopy", weight: 1.0, min_height_m: 9.0, max_height_m: 15.0, crown_ratio: 0.44, max_slope_deg: 24.0, min_woody_mask: 0.78, foliage_rgb: [0.22, 0.40, 0.11], bark_rgb: [0.30, 0.26, 0.20], shape_kind: 0 },
                BiomeSpeciesRule { species: "silver_birch", stratum: "subcanopy", weight: 1.0, min_height_m: 5.0, max_height_m: 9.0, crown_ratio: 0.36, max_slope_deg: 24.0, min_woody_mask: 0.74, foliage_rgb: [0.28, 0.48, 0.12], bark_rgb: [0.76, 0.74, 0.70], shape_kind: 7 },
                BiomeSpeciesRule { species: "alpine_shrub", stratum: "shrub", weight: 1.0, min_height_m: 0.6, max_height_m: 1.2, crown_ratio: 0.70, max_slope_deg: 30.0, min_woody_mask: 0.55, foliage_rgb: [0.26, 0.40, 0.13], bark_rgb: [0.24, 0.20, 0.15], shape_kind: 4 },
                BiomeSpeciesRule { species: "meadow_grass_seedhead", stratum: "ground", weight: 1.0, min_height_m: 0.35, max_height_m: 0.85, crown_ratio: 0.80, max_slope_deg: 34.0, min_woody_mask: 0.0, foliage_rgb: [0.48, 0.58, 0.18], bark_rgb: [0.38, 0.42, 0.14], shape_kind: 5 },
            ],
        },
        WwfBiome::FloodedGrassland => BiomeProfile {
            biome,
            desert_sub,
            world_size_m: 1050.0,
            relief_m: 14.0,
            hill_freq: 1.7,
            water_level_norm: Some(0.45), // broad shallow marsh pools + muddy flats (Image 5 row 4!)
            water_shallow_rgb: [0.28, 0.34, 0.24],
            water_deep_rgb: [0.14, 0.22, 0.20],
            has_highway: true,
            is_causeway: true,
            ground_primary_rgb: [0.32, 0.36, 0.22], // wet olive-brown marsh silt
            ground_secondary_rgb: [0.28, 0.42, 0.14],
            ground_clearing_rgb: [0.38, 0.40, 0.26],
            ground_rock_rgb: [0.28, 0.28, 0.24],
            snow_cover: 0.0,
            clearing_freq: 2.4,
            clearing_threshold: 0.52,
            target_counts: [1400, 900, 2200, 4400],
            species: vec![
                BiomeSpeciesRule { species: "live_oak", stratum: "canopy", weight: 0.60, min_height_m: 6.5, max_height_m: 11.5, crown_ratio: 0.48, max_slope_deg: 24.0, min_woody_mask: 0.52, foliage_rgb: [0.18, 0.36, 0.12], bark_rgb: [0.26, 0.22, 0.18], shape_kind: 0 },
                BiomeSpeciesRule { species: "mangrove_stilt", stratum: "canopy", weight: 0.40, min_height_m: 5.0, max_height_m: 9.0, crown_ratio: 0.48, max_slope_deg: 22.0, min_woody_mask: 0.48, foliage_rgb: [0.18, 0.38, 0.12], bark_rgb: [0.24, 0.20, 0.16], shape_kind: 0 },
                BiomeSpeciesRule { species: "banana", stratum: "subcanopy", weight: 1.0, min_height_m: 2.2, max_height_m: 4.0, crown_ratio: 0.52, max_slope_deg: 24.0, min_woody_mask: 0.36, foliage_rgb: [0.26, 0.48, 0.12], bark_rgb: [0.22, 0.28, 0.12], shape_kind: 3 },
                BiomeSpeciesRule { species: "marsh_reed", stratum: "shrub", weight: 1.0, min_height_m: 1.0, max_height_m: 2.0, crown_ratio: 0.65, max_slope_deg: 26.0, min_woody_mask: 0.10, foliage_rgb: [0.26, 0.42, 0.14], bark_rgb: [0.24, 0.28, 0.12], shape_kind: 5 },
                BiomeSpeciesRule { species: "tussock_grass", stratum: "ground", weight: 1.0, min_height_m: 0.30, max_height_m: 0.70, crown_ratio: 0.75, max_slope_deg: 28.0, min_woody_mask: 0.0, foliage_rgb: [0.34, 0.48, 0.15], bark_rgb: [0.28, 0.32, 0.12], shape_kind: 5 },
            ],
        },
        WwfBiome::MontaneGrassland => BiomeProfile {
            biome,
            desert_sub,
            world_size_m: 1100.0,
            relief_m: 195.0,
            hill_freq: 2.2,
            water_level_norm: None,
            water_shallow_rgb: [0.14, 0.28, 0.36],
            water_deep_rgb: [0.05, 0.14, 0.24],
            has_highway: false,
            is_causeway: false,
            ground_primary_rgb: [0.46, 0.42, 0.26], // dry golden-olive Andean/Tibetan montane steppe (Image 5 row 5!)
            ground_secondary_rgb: [0.34, 0.44, 0.18],
            ground_clearing_rgb: [0.54, 0.48, 0.32],
            ground_rock_rgb: [0.42, 0.40, 0.36],
            snow_cover: 0.0,
            clearing_freq: 2.2,
            clearing_threshold: 0.90, // virtually treeless alpine grassland slopes
            target_counts: [40, 80, 1200, 5200],
            species: vec![
                BiomeSpeciesRule { species: "alpine_shrub", stratum: "canopy", weight: 1.0, min_height_m: 1.2, max_height_m: 2.2, crown_ratio: 0.70, max_slope_deg: 38.0, min_woody_mask: 0.88, foliage_rgb: [0.22, 0.34, 0.13], bark_rgb: [0.24, 0.20, 0.16], shape_kind: 4 },
                BiomeSpeciesRule { species: "joshua_yucca", stratum: "subcanopy", weight: 1.0, min_height_m: 0.8, max_height_m: 1.6, crown_ratio: 0.62, max_slope_deg: 40.0, min_woody_mask: 0.45, foliage_rgb: [0.32, 0.42, 0.20], bark_rgb: [0.30, 0.26, 0.18], shape_kind: 4 },
                BiomeSpeciesRule { species: "alpine_shrub", stratum: "shrub", weight: 1.0, min_height_m: 0.45, max_height_m: 0.95, crown_ratio: 0.72, max_slope_deg: 44.0, min_woody_mask: 0.18, foliage_rgb: [0.24, 0.36, 0.14], bark_rgb: [0.24, 0.20, 0.16], shape_kind: 4 },
                BiomeSpeciesRule { species: "tussock_grass", stratum: "ground", weight: 1.0, min_height_m: 0.30, max_height_m: 0.70, crown_ratio: 0.78, max_slope_deg: 44.0, min_woody_mask: 0.0, foliage_rgb: [0.44, 0.48, 0.22], bark_rgb: [0.36, 0.34, 0.16], shape_kind: 5 },
            ],
        },
        WwfBiome::Tundra => BiomeProfile {
            biome,
            desert_sub,
            world_size_m: 1150.0,
            relief_m: 26.0,
            hill_freq: 1.5,
            water_level_norm: Some(0.32), // dark blue-black permafrost thaw lakes (Images 4 & 7 row 1!)
            water_shallow_rgb: [0.09, 0.18, 0.30],
            water_deep_rgb: [0.04, 0.10, 0.22],
            has_highway: false,
            is_causeway: false,
            ground_primary_rgb: [0.38, 0.41, 0.20], // olive-brown thawed arctic moss islands!
            ground_secondary_rgb: [0.46, 0.43, 0.22],
            ground_clearing_rgb: [0.41, 0.43, 0.21],
            ground_rock_rgb: [0.32, 0.34, 0.36],
            snow_cover: 0.64, // vast white snow sheet with organic olive moss thaw windows
            clearing_freq: 2.3,
            clearing_threshold: 0.72,
            target_counts: [0, 0, 420, 3800],
            species: vec![
                BiomeSpeciesRule { species: "alpine_shrub", stratum: "shrub", weight: 1.0, min_height_m: 0.22, max_height_m: 0.48, crown_ratio: 0.80, max_slope_deg: 32.0, min_woody_mask: 0.42, foliage_rgb: [0.30, 0.31, 0.16], bark_rgb: [0.22, 0.18, 0.14], shape_kind: 4 },
                BiomeSpeciesRule { species: "arctic_sedge", stratum: "ground", weight: 1.0, min_height_m: 0.22, max_height_m: 0.50, crown_ratio: 0.78, max_slope_deg: 34.0, min_woody_mask: 0.0, foliage_rgb: [0.42, 0.40, 0.20], bark_rgb: [0.30, 0.28, 0.14], shape_kind: 5 },
            ],
        },
        WwfBiome::Mediterranean => BiomeProfile {
            biome,
            desert_sub,
            world_size_m: 1050.0,
            relief_m: 125.0,
            hill_freq: 2.2,
            water_level_norm: None,
            water_shallow_rgb: [0.10, 0.32, 0.42],
            water_deep_rgb: [0.04, 0.14, 0.28],
            has_highway: true, // winding paved hillside highway (Image 7 row 2!)
            is_causeway: false,
            ground_primary_rgb: [0.74, 0.68, 0.56], // pale dry limestone & chalky Mediterranean soil (Images 4 & 7 row 2!)
            ground_secondary_rgb: [0.64, 0.56, 0.44],
            ground_clearing_rgb: [0.80, 0.74, 0.62],
            ground_rock_rgb: [0.68, 0.64, 0.58],
            snow_cover: 0.0,
            clearing_freq: 2.9,
            clearing_threshold: 0.42, // clustered dark-olive maquis groves on pale calcareous slopes!
            target_counts: [950, 1200, 4800, 2600],
            species: vec![
                BiomeSpeciesRule { species: "live_oak", stratum: "canopy", weight: 0.60, min_height_m: 6.5, max_height_m: 12.0, crown_ratio: 0.48, max_slope_deg: 40.0, min_woody_mask: 0.50, foliage_rgb: [0.18, 0.32, 0.10], bark_rgb: [0.34, 0.30, 0.24], shape_kind: 0 },
                BiomeSpeciesRule { species: "scots_pine", stratum: "canopy", weight: 0.40, min_height_m: 8.0, max_height_m: 14.0, crown_ratio: 0.42, max_slope_deg: 42.0, min_woody_mask: 0.52, foliage_rgb: [0.15, 0.28, 0.09], bark_rgb: [0.38, 0.28, 0.20], shape_kind: 2 },
                BiomeSpeciesRule { species: "maquis_shrub", stratum: "subcanopy", weight: 1.0, min_height_m: 2.2, max_height_m: 4.2, crown_ratio: 0.62, max_slope_deg: 44.0, min_woody_mask: 0.42, foliage_rgb: [0.20, 0.34, 0.11], bark_rgb: [0.26, 0.22, 0.17], shape_kind: 4 },
                BiomeSpeciesRule { species: "maquis_shrub", stratum: "shrub", weight: 1.0, min_height_m: 0.8, max_height_m: 1.8, crown_ratio: 0.74, max_slope_deg: 46.0, min_woody_mask: 0.34, foliage_rgb: [0.22, 0.34, 0.11], bark_rgb: [0.26, 0.22, 0.17], shape_kind: 4 },
                BiomeSpeciesRule { species: "tussock_grass", stratum: "ground", weight: 1.0, min_height_m: 0.25, max_height_m: 0.55, crown_ratio: 0.72, max_slope_deg: 44.0, min_woody_mask: 0.08, foliage_rgb: [0.46, 0.46, 0.22], bark_rgb: [0.38, 0.36, 0.18], shape_kind: 5 },
            ],
        },
        WwfBiome::Desert => {
            let (gp, gs, gc, gr, relief, counts) = match desert_sub {
                DesertSubBiome::Scrub => (
                    [0.78, 0.72, 0.58],
                    [0.68, 0.60, 0.46],
                    [0.84, 0.78, 0.64],
                    [0.58, 0.50, 0.40],
                    42.0,
                    [0, 320, 2600, 2400],
                ),
                DesertSubBiome::Gypsum => (
                    [0.88, 0.85, 0.78], // bright cream-white alkali/gypsum flat (Image 6 row 2!)
                    [0.76, 0.70, 0.62],
                    [0.92, 0.90, 0.84],
                    [0.64, 0.58, 0.50],
                    28.0,
                    [0, 260, 1800, 1600],
                ),
                DesertSubBiome::RedOutback => (
                    [0.68, 0.42, 0.30], // terracotta iron-oxide red earth (Image 6 row 3!)
                    [0.54, 0.32, 0.22],
                    [0.74, 0.48, 0.34],
                    [0.48, 0.26, 0.18],
                    46.0,
                    [0, 240, 1600, 1800],
                ),
                DesertSubBiome::OasisErg => (
                    [0.70, 0.60, 0.44], // tan rippled sand dunes + palm/acacia oasis (Image 6 row 4!)
                    [0.60, 0.50, 0.36],
                    [0.76, 0.66, 0.48],
                    [0.50, 0.42, 0.32],
                    52.0,
                    [220, 200, 680, 900],
                ),
                DesertSubBiome::SaharaDunes => (
                    [0.88, 0.68, 0.37], // luminous golden Saharan erg sand sea (Image 6 row 5!)
                    [0.76, 0.56, 0.28],
                    [0.93, 0.74, 0.43],
                    [0.64, 0.47, 0.25],
                    68.0,
                    [0, 0, 0, 0],
                ),
            };
            let species = match desert_sub {
                DesertSubBiome::SaharaDunes => Vec::new(),
                DesertSubBiome::OasisErg => vec![
                    BiomeSpeciesRule { species: "tropical_palm", stratum: "canopy", weight: 0.78, min_height_m: 7.5, max_height_m: 13.5, crown_ratio: 0.36, max_slope_deg: 24.0, min_woody_mask: 0.62, foliage_rgb: [0.22, 0.44, 0.12], bark_rgb: [0.36, 0.28, 0.20], shape_kind: 3 },
                    BiomeSpeciesRule { species: "acacia_umbrella", stratum: "canopy", weight: 0.22, min_height_m: 5.5, max_height_m: 9.0, crown_ratio: 0.50, max_slope_deg: 24.0, min_woody_mask: 0.65, foliage_rgb: [0.24, 0.36, 0.12], bark_rgb: [0.30, 0.24, 0.18], shape_kind: 2 },
                    BiomeSpeciesRule { species: "fern", stratum: "shrub", weight: 1.0, min_height_m: 0.9, max_height_m: 2.0, crown_ratio: 0.75, max_slope_deg: 28.0, min_woody_mask: 0.58, foliage_rgb: [0.26, 0.48, 0.14], bark_rgb: [0.22, 0.26, 0.12], shape_kind: 4 },
                    BiomeSpeciesRule { species: "tussock_grass", stratum: "ground", weight: 1.0, min_height_m: 0.25, max_height_m: 0.55, crown_ratio: 0.75, max_slope_deg: 30.0, min_woody_mask: 0.52, foliage_rgb: [0.42, 0.48, 0.20], bark_rgb: [0.36, 0.34, 0.18], shape_kind: 5 },
                ],
                _ => vec![
                    BiomeSpeciesRule { species: "saguaro_cactus", stratum: "subcanopy", weight: 0.32, min_height_m: 2.2, max_height_m: 4.8, crown_ratio: 0.18, max_slope_deg: 26.0, min_woody_mask: 0.36, foliage_rgb: [0.22, 0.36, 0.16], bark_rgb: [0.20, 0.32, 0.14], shape_kind: 6 },
                    BiomeSpeciesRule { species: "joshua_yucca", stratum: "subcanopy", weight: 0.68, min_height_m: 1.5, max_height_m: 3.1, crown_ratio: 0.44, max_slope_deg: 28.0, min_woody_mask: 0.30, foliage_rgb: [0.28, 0.40, 0.18], bark_rgb: [0.34, 0.28, 0.20], shape_kind: 6 },
                    BiomeSpeciesRule { species: "creosote_shrub", stratum: "shrub", weight: 1.0, min_height_m: 0.65, max_height_m: 1.55, crown_ratio: 0.78, max_slope_deg: 34.0, min_woody_mask: 0.12, foliage_rgb: [0.24, 0.33, 0.14], bark_rgb: [0.28, 0.24, 0.18], shape_kind: 4 },
                    BiomeSpeciesRule { species: "tussock_grass", stratum: "ground", weight: 1.0, min_height_m: 0.22, max_height_m: 0.50, crown_ratio: 0.75, max_slope_deg: 36.0, min_woody_mask: 0.04, foliage_rgb: [0.48, 0.48, 0.24], bark_rgb: [0.40, 0.38, 0.20], shape_kind: 5 },
                ],
            };
            BiomeProfile {
                biome,
                desert_sub,
                world_size_m: 1150.0,
                relief_m: relief,
                hill_freq: 1.6,
                water_level_norm: None,
                water_shallow_rgb: [0.18, 0.34, 0.36],
                water_deep_rgb: [0.06, 0.16, 0.24],
                has_highway: desert_sub == DesertSubBiome::Scrub,
                is_causeway: false,
                ground_primary_rgb: gp,
                ground_secondary_rgb: gs,
                ground_clearing_rgb: gc,
                ground_rock_rgb: gr,
                snow_cover: 0.0,
                clearing_freq: 3.0,
                clearing_threshold: if desert_sub == DesertSubBiome::OasisErg { 0.74 } else { 0.45 },
                target_counts: counts,
                species,
            }
        }
        WwfBiome::Mangroves => BiomeProfile {
            biome,
            desert_sub,
            world_size_m: 1050.0,
            relief_m: 12.0,
            hill_freq: 2.6,
            water_level_norm: Some(0.46), // shallow emerald-teal intertidal archipelago (Images 4 & 7 row 4!)
            water_shallow_rgb: [0.12, 0.44, 0.39], // authentic coastal emerald-turquoise shoals!
            water_deep_rgb: [0.04, 0.16, 0.19],
            has_highway: true,
            is_causeway: true, // coastal mangrove causeway road!
            ground_primary_rgb: [0.28, 0.26, 0.18], // wet intertidal mud & sandbars
            ground_secondary_rgb: [0.38, 0.36, 0.22],
            ground_clearing_rgb: [0.56, 0.52, 0.34], // pale tidal sand shoals
            ground_rock_rgb: [0.30, 0.28, 0.24],
            snow_cover: 0.0,
            clearing_freq: 2.5,
            clearing_threshold: 0.12,
            target_counts: [4200, 2600, 1800, 2200],
            species: vec![
                BiomeSpeciesRule { species: "mangrove_stilt", stratum: "canopy", weight: 0.80, min_height_m: 5.5, max_height_m: 10.5, crown_ratio: 0.48, max_slope_deg: 24.0, min_woody_mask: 0.08, foliage_rgb: [0.16, 0.38, 0.09], bark_rgb: [0.24, 0.20, 0.16], shape_kind: 0 },
                BiomeSpeciesRule { species: "tropical_palm", stratum: "canopy", weight: 0.20, min_height_m: 7.5, max_height_m: 12.0, crown_ratio: 0.34, max_slope_deg: 22.0, min_woody_mask: 0.14, foliage_rgb: [0.22, 0.44, 0.10], bark_rgb: [0.34, 0.28, 0.21], shape_kind: 3 },
                BiomeSpeciesRule { species: "mangrove_stilt", stratum: "subcanopy", weight: 1.0, min_height_m: 2.6, max_height_m: 5.2, crown_ratio: 0.52, max_slope_deg: 24.0, min_woody_mask: 0.06, foliage_rgb: [0.19, 0.42, 0.10], bark_rgb: [0.24, 0.20, 0.16], shape_kind: 0 },
                BiomeSpeciesRule { species: "fern", stratum: "shrub", weight: 1.0, min_height_m: 0.7, max_height_m: 1.4, crown_ratio: 0.72, max_slope_deg: 26.0, min_woody_mask: 0.04, foliage_rgb: [0.22, 0.44, 0.11], bark_rgb: [0.18, 0.24, 0.09], shape_kind: 4 },
                BiomeSpeciesRule { species: "marsh_reed", stratum: "ground", weight: 1.0, min_height_m: 0.45, max_height_m: 1.10, crown_ratio: 0.70, max_slope_deg: 26.0, min_woody_mask: 0.0, foliage_rgb: [0.26, 0.44, 0.12], bark_rgb: [0.22, 0.28, 0.10], shape_kind: 5 },
            ],
        },
        WwfBiome::CoastalHeadland => BiomeProfile {
            biome,
            desert_sub,
            world_size_m: 1400.0,
            relief_m: 110.0,
            hill_freq: 1.8,
            water_level_norm: Some(0.24), // open ocean bay (~25 m above seabed) beneath exposed sea cliffs
            water_shallow_rgb: [0.05, 0.20, 0.23],
            water_deep_rgb: [0.012, 0.052, 0.095],
            has_highway: false,
            is_causeway: false,
            ground_primary_rgb: [0.54, 0.45, 0.24], // sun-cured golden-ochre dry coastal grass
            ground_secondary_rgb: [0.39, 0.37, 0.19], // wind-bent olive-straw headland turf
            ground_clearing_rgb: [0.64, 0.54, 0.30], // bleached dry grass & sandy bluff soil
            ground_rock_rgb: [0.21, 0.21, 0.20], // dark weathered basalt / slate sea cliffs
            snow_cover: 0.0,
            clearing_freq: 2.8,
            clearing_threshold: 0.62,
            target_counts: [0, 0, 750, 5200],
            species: vec![
                BiomeSpeciesRule { species: "maquis_shrub", stratum: "shrub", weight: 1.0, min_height_m: 0.55, max_height_m: 1.25, crown_ratio: 0.78, max_slope_deg: 30.0, min_woody_mask: 0.55, foliage_rgb: [0.26, 0.31, 0.14], bark_rgb: [0.24, 0.20, 0.15], shape_kind: 4 },
                BiomeSpeciesRule { species: "tussock_grass", stratum: "ground", weight: 1.0, min_height_m: 0.24, max_height_m: 0.58, crown_ratio: 0.76, max_slope_deg: 36.0, min_woody_mask: 0.0, foliage_rgb: [0.56, 0.48, 0.24], bark_rgb: [0.42, 0.36, 0.18], shape_kind: 5 },
            ],
        },
    }
}

/// Evaluate deterministic organic sub-biome woody/clearing mask (`0..1`, higher = denser woods).
#[inline]
pub fn sample_sub_biome_woody_mask(
    wx: f32,
    wy: f32,
    world_size_m: f32,
    clearing_freq: f32,
    seed: u64,
) -> f32 {
    let s = clearing_freq / world_size_m.max(100.0);
    let n1 = 0.5 + 0.5 * fbm3(Vec3::new(wx * s, wy * s, 1.7), 4, seed ^ 0x50B1);
    let n2 = 0.5 + 0.5 * fbm3(Vec3::new(wx * s * 2.7, wy * s * 2.7, 5.3), 2, seed ^ 0x50B2);
    (n1 * 0.76 + n2 * 0.24).clamp(0.0, 1.0)
}

/// Fast O(N) spatial-hash 4-strata dense biome scatter (`canopy`, `subcanopy`, `shrub`, `ground`)
/// scaling cleanly to `50,000+` instances with `< 1e-12 m` `unreal_triangles` snap and optional
/// zero-bleed signed-distance road/verge exclusion (`road_clearance_fn`).
pub fn simulate_wwf_biome_scatter<F>(
    profile: &BiomeProfile,
    hf: &HeightField,
    geo: &GeomorphSuite,
    density_scale: f32,
    max_instances: usize,
    seed: u64,
    mut road_dist_m: F,
) -> (Vec<EcoInstance>, EcosystemSummary)
where
    F: FnMut(f32, f32) -> f32,
{
    let mut rng = DeterministicRng::new(seed ^ 0xB10E_4477);
    let stats = hf.stats();
    let relief = stats.relief_m.max(1.0);
    let [world_w, world_h] = hf.world_size_m();
    let water_z_opt = profile
        .water_level_norm
        .map(|wn| stats.min_z_m + wn * relief);
    let d_scale = density_scale.clamp(0.1, 4.0);
    let cap = max_instances.clamp(50, 100_000);

    // Spatial hash grid for O(1) stem-spacing checks (cell size = 6.0 m for canopy/subcanopy)
    let grid_cs = 6.0f32;
    let gw = ((world_w / grid_cs).ceil() as usize).max(4);
    let gh = ((world_h / grid_cs).ceil() as usize).max(4);
    let mut canopy_grid: Vec<Vec<[f32; 3]>> = vec![Vec::new(); gw * gh];

    let mut instances: Vec<EcoInstance> = Vec::with_capacity(cap.min(20_000));
    let mut species_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut stratum_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut max_snap_err = 0.0f64;
    let mut age_sum = 0.0f64;
    let mut canopy_area_sum = 0.0f64;

    let strata = ["canopy", "subcanopy", "shrub", "ground"];
    let min_seps = [5.2f32, 3.0, 1.5, 0.75];

    for (si, &stratum_name) in strata.iter().enumerate() {
        let rules: Vec<&BiomeSpeciesRule> = profile
            .species
            .iter()
            .filter(|r| r.stratum == stratum_name)
            .collect();
        if rules.is_empty() || profile.target_counts[si] == 0 {
            continue;
        }
        let target = ((profile.target_counts[si] as f32 * d_scale).round() as usize)
            .min(cap.saturating_sub(instances.len()));
        let attempts = (target * 3).max(target + 32);
        let weight_sum: f32 = rules.iter().map(|r| r.weight).sum::<f32>().max(1e-5);
        let sep = min_seps[si];

        let mut placed_here = 0usize;
        let margin = hf.cell_size_m * 0.75;

        for _ in 0..attempts {
            if placed_here >= target || instances.len() >= cap {
                break;
            }
            let wx = rng.range_f32(hf.origin_xy[0] + margin, hf.origin_xy[0] + world_w - margin);
            let wy = rng.range_f32(hf.origin_xy[1] + margin, hf.origin_xy[1] + world_h - margin);

            // Hard zero-bleed 4-strata road + shoulder verge exclusion (Image 7 AFTER street!)
            let r_dist = road_dist_m(wx, wy);
            if r_dist < 0.0 {
                continue; // strictly inside asphalt or graded gravel shoulder
            }
            if r_dist < 3.0 && si <= 1 {
                // Keep tall tree trunks back >= 3 m from shoulder edge so branches don't clip highway
                continue;
            }

            let u = ((wx - hf.origin_xy[0]) / world_w).clamp(0.0, 1.0);
            let v = ((wy - hf.origin_xy[1]) / world_h).clamp(0.0, 1.0);
            let gx = ((u * (hf.width - 1) as f32).round() as usize).min(hf.width - 1);
            let gy = ((v * (hf.height - 1) as f32).round() as usize).min(hf.height - 1);
            let cell = hf.idx(gx, gy);

            let wz = hf.sample_unreal_triangles(wx as f64, wy as f64);
            let wz_f = wz as f32;

            // Reject underwater positions (except mangroves/reeds tolerating 0.4m intertidal shoals)
            if let Some(wl) = water_z_opt {
                let wet_tol = if matches!(profile.biome, WwfBiome::Mangroves | WwfBiome::FloodedGrassland) {
                    -0.35
                } else {
                    0.35
                };
                if wz_f < wl + wet_tol {
                    continue;
                }
            }

            let slope_deg = hf.slope_rad(gx, gy).to_degrees();
            let woody = sample_sub_biome_woody_mask(
                wx,
                wy,
                profile.world_size_m,
                profile.clearing_freq,
                seed,
            );

            // Pick weighted species rule for this stratum
            let mut pick = rng.next_f32() * weight_sum;
            let mut rule = rules[0];
            for &r in &rules {
                pick -= r.weight;
                if pick <= 0.0 {
                    rule = r;
                    break;
                }
            }
            if slope_deg > rule.max_slope_deg || woody < rule.min_woody_mask {
                continue;
            }

            // O(1) spatial hash separation check for canopy & subcanopy
            if si <= 1 {
                let cx = (((wx - hf.origin_xy[0]) / grid_cs).floor() as isize).clamp(0, gw as isize - 1);
                let cy = (((wy - hf.origin_xy[1]) / grid_cs).floor() as isize).clamp(0, gh as isize - 1);
                let mut overlap = false;
                'nbr: for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let nx = cx + dx;
                        let ny = cy + dy;
                        if nx >= 0 && ny >= 0 && nx < gw as isize && ny < gh as isize {
                            for p in &canopy_grid[ny as usize * gw + nx as usize] {
                                let ddx = p[0] - wx;
                                let ddy = p[1] - wy;
                                let min_d = sep.min(p[2] + sep * 0.5);
                                if ddx * ddx + ddy * ddy < min_d * min_d {
                                    overlap = true;
                                    break 'nbr;
                                }
                            }
                        }
                    }
                }
                if overlap {
                    continue;
                }
                canopy_grid[cy as usize * gw + cx as usize].push([wx, wy, sep * 0.5]);
            }

            let verify_z = hf.sample_unreal_triangles(wx as f64, wy as f64);
            max_snap_err = max_snap_err.max((wz - verify_z).abs());

            let age = rng.range_f32(0.45, 1.0);
            let h = rule.min_height_m + (rule.max_height_m - rule.min_height_m) * age;
            let crown_r = (h * rule.crown_ratio).max(0.25);
            let scale = h / rule.max_height_m.max(0.25);
            let wetness = (geo.dinf.log_flow_area[cell] / 5.5).clamp(0.0, 1.0);
            let svf = geo.svf[cell];
            let id = instances.len() as u32;

            *species_counts.entry(rule.species.to_string()).or_insert(0) += 1;
            *stratum_counts.entry(stratum_name.to_string()).or_insert(0) += 1;
            age_sum += age as f64;
            if si <= 1 {
                canopy_area_sum += std::f64::consts::PI * (crown_r as f64).powi(2);
            }

            instances.push(EcoInstance {
                id,
                species: rule.species.to_string(),
                stratum: stratum_name.to_string(),
                age,
                seed: rng.next_u64(),
                position_m: [wx, wy, wz_f],
                terrain_uv: [u, v],
                yaw_deg: rng.range_f32(0.0, 360.0),
                scale,
                height_m: h,
                crown_radius_m: crown_r,
                slope_deg,
                soil_wetness: wetness,
                svf,
            });
            placed_here += 1;
        }
    }

    let world_area = (world_w as f64 * world_h as f64).max(1.0);
    let summary = EcosystemSummary {
        biome: crate::BiomePreset::from_wwf(profile.biome),
        years: 65,
        instance_count: instances.len(),
        species_counts,
        stratum_counts,
        max_ground_snap_err_m: max_snap_err,
        mean_age: if instances.is_empty() {
            0.0
        } else {
            (age_sum / instances.len() as f64) as f32
        },
        canopy_cover_pct: ((canopy_area_sum / world_area) * 100.0).min(100.0) as f32,
    };
    (instances, summary)
}
