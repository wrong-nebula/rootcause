//! Built-in hero species generators and shared parameter / blueprint contracts.

pub mod banana;
pub mod biome_flora;
pub mod european_beech;
pub mod extended;
pub mod scots_pine;
pub(crate) mod reference;

use crate::blueprint::DualViewBlueprint;
use crate::{Season, SpeciesPreset};
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Foliage geometry representation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeafMode {
    /// Folded 4-triangle mean-calibrated procedural spray cards (real-time game default).
    SprayCard,
    /// Full 3D Superformula leaves with arch, cupping, edge curl & venation (hero / close-up / Nanite).
    Leaf3D,
}

impl LeafMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "spray_card" | "card" | "cards" => Some(Self::SprayCard),
            "leaf3d" | "3d" | "superformula" => Some(Self::Leaf3D),
            _ => None,
        }
    }
}

/// Forest canopy stratum controlling beech architecture (`akella/24-nest`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ForestStratum {
    /// Dominant canopy tree: long clear cylindrical bole + high vase crown.
    Tall,
    /// Mid-story tree: medium clear bole + balanced ascending crown.
    Mid,
    /// Understory shade-adapted tree: short trunk + strongly flattened horizontal twig plates.
    Low,
}

impl ForestStratum {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "tall" => Some(Self::Tall),
            "mid" => Some(Self::Mid),
            "low" => Some(Self::Low),
            _ => None,
        }
    }
}

/// Ellipsoidal canopy lobe volume (inline blueprint guidance contract).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanopyLobe {
    pub center: Vec3,
    pub radii: Vec3,
}

impl CanopyLobe {
    #[inline]
    pub fn contains(&self, p: Vec3) -> bool {
        let d = (p - self.center) / self.radii.max(Vec3::splat(1e-3));
        d.length_squared() <= 1.0
    }
}

/// Authored / blueprint-extracted primary branch polyline guide.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchGuide {
    pub points: Vec<Vec3>,
    pub radius_scale: f32,
}

/// Optional inline 3D structural blueprint guidance.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BlueprintGuide {
    pub primary_branches: Vec<BranchGuide>,
    pub canopy_lobes: Vec<CanopyLobe>,
}

/// Generation parameters shared across all species presets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeParams {
    pub species: SpeciesPreset,
    pub seed: u64,
    /// Continuous ontogenetic age in `0.0..=1.0` (`0.15` sapling -> `0.5` juvenile -> `1.0` mature).
    pub age: f32,
    pub season: Season,
    /// Canopy stratum (used primarily by `EuropeanBeech`).
    pub stratum: ForestStratum,
    /// Foliage mode (`SprayCard` vs `Leaf3D` Superformula geometry).
    pub leaf_mode: LeafMode,
    /// Optional explicit target height in meters (overrides default species age-height curve).
    pub height_m: Option<f32>,
    /// Optional inline 3D branch/lobe blueprint guidance.
    pub blueprint: Option<BlueprintGuide>,
    /// Optional dual-view orthographic front+top blueprint (runs envelope-pruned space colonization).
    pub dual_view: Option<DualViewBlueprint>,
    /// Weather-driven snow dusting load on upward-facing foliage pads (`0.0..=1.0`, default `0.0`).
    #[serde(default)]
    pub snow_load: f32,
    /// Measured stand-grown Scots pine habit (`tree("scots_pine", form="stand")` or any habit
    /// keyword). `None` keeps the hand-drawn hero silhouette.
    #[serde(default)]
    pub scots_pine_habit: Option<scots_pine::ScotsPineHabit>,
}

impl TreeParams {
    pub fn preset(species: SpeciesPreset, seed: u64) -> Self {
        Self {
            species,
            seed,
            age: 0.85,
            season: Season::Summer,
            stratum: ForestStratum::Tall,
            leaf_mode: LeafMode::SprayCard,
            height_m: None,
            blueprint: None,
            dual_view: None,
            snow_load: 0.0,
            scots_pine_habit: None,
        }
    }
}
