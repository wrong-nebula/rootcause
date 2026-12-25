//! Milestone 1 botanical synthesis: pipe-model & self-organizing branch skeletons,
//! dual-view blueprint guidance contracts, ontogenetic age (`0..=1`), watertight `NM=0` branch tubes,
//! procedural mean-calibrated spray cards, and 3 hero benchmark species.

pub mod blueprint;
pub mod canopy_color;
pub mod foliage;
pub mod growth;
pub mod leaf3d;
pub mod population;
pub mod species;
pub mod tube;

pub use blueprint::{
    audit_floating_leaves, colonize_dual_view_blueprint, compute_dual_view_silhouette_iou,
    ColonizedSkeleton, DualViewBlueprint, FloatingLeafReport, OrthoMask, SilhouetteIouReport,
};
pub use foliage::{
    beech_target_mean_rgb, calibrate_mean_rgb, generate_beech_spray_texture,
    generate_pine_needle_texture, measure_opaque_mean_rgb,
};
pub use leaf3d::{
    append_leaf3d_instance, generate_leaf3d, generate_leaf_venation,
    rasterize_superformula_leaf_texture, GeneratedLeaf3D, LeafMargin, LeafPreset, LeafVenation,
    SuperformulaParams, VeinSegment,
};
pub use species::scots_pine::ScotsPineHabit;
pub use species::{BlueprintGuide, BranchGuide, CanopyLobe, ForestStratum, LeafMode, TreeParams};

use glam::Vec3;
use rootcause_core::{FloraMesh, ManifoldReport};
use serde::{Deserialize, Serialize};

/// Built-in hero species & understory archetypes stress-testing distinct botanical & biomechanical regimes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum SpeciesPreset {
    /// Crooked phototropic trunk, tiered horizontal needle pads, dual-view guidance benchmark.
    ScotsPine,
    /// Pipe-model (`r^2.5`) multi-strata canopy, shell-only clumped spray cards, seasonal modes.
    EuropeanBeech,
    /// Herbaceous pseudostem, continuous ontogenetic age, torn broad fronds, torsional petioles.
    Banana,
    /// Towering fluted cinnamon trunk, conical spire of horizontal needle whorls (`Sequoia sempervirens`).
    CoastalRedwood,
    /// Slender chalk-white papery bark, dark basal collar, airy pendulous twigs (`Betula pendula`).
    SilverBirch,
    /// Sculptural crooked low-forking trunk, umbrella tiers, vibrant crimson/scarlet canopy (`Acer palmatum`).
    JapaneseMaple,
    /// Gnarled leaning trunk, overarching dome with cascading vertical willow curtains (`Salix babylonica`).
    WeepingWillow,
    /// Understory woodland fern rosette with 3D arching pinnate fronds (`Dryopteris`).
    Fern,
    /// Understory low wind-pruned krummholz alpine cushion shrub (`Pinus mugo`).
    AlpineShrub,
    /// Understory dense arching tussock grass clump (`Festuca`).
    TussockGrass,
    /// Understory short dense fine-bladed turf patch for lawns and sports pitches.
    LawnGrass,
    LiveOak,
    AmericanElm,
    NorwaySpruce,
    /// Deciduous conifer with a strong leader and hanging branchlets.
    EuropeanLarch,
    /// Broadleaf evergreen with an enclosing, low-branched crown.
    SouthernMagnolia,
    /// Savanna flat-topped umbrella thorn tree (`Vachellia tortilis`).
    AcaciaUmbrella,
    /// Tropical ringed coconut/date palm with arching 3D pinnate fronds.
    TropicalPalm,
    /// Coastal intertidal mangrove with aerial stilt/prop roots.
    MangroveStilt,
    /// Tall buttressed tropical rainforest emergent broadleaf tree.
    TropicalBroadleaf,
    /// Desert fluted columnar saguaro cactus with curved vertical arms.
    SaguaroCactus,
    /// Mojave desert Joshua tree / bayonet-leaf yucca.
    JoshuaYucca,
    /// Multi-stemmed arid desert creosote scrub shrub.
    CreosoteShrub,
    /// Dense dark-olive Mediterranean maquis / chaparral cushion shrub.
    MaquisShrub,
    /// Eye-level tall meadow grass clump with golden seedhead panicles.
    MeadowGrassSeedhead,
    /// Tall upright wetland marsh reed clump.
    MarshReed,
    /// Low frost-hardy arctic tundra sedge tuft.
    ArcticSedge,
    Catalog(growth::catalog::CatalogId),
}

impl SpeciesPreset {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "european_larch" => Some(Self::EuropeanLarch),
            "southern_magnolia" => Some(Self::SouthernMagnolia),
            "live_oak" => Some(Self::LiveOak),
            "american_elm" => Some(Self::AmericanElm),
            "norway_spruce" => Some(Self::NorwaySpruce),
            "scots_pine" | "pine" => Some(Self::ScotsPine),
            "european_beech" | "beech" => Some(Self::EuropeanBeech),
            "banana" => Some(Self::Banana),
            "coastal_redwood" | "redwood" | "sequoia" => Some(Self::CoastalRedwood),
            "silver_birch" | "birch" => Some(Self::SilverBirch),
            "japanese_maple" | "maple" => Some(Self::JapaneseMaple),
            "weeping_willow" | "willow" => Some(Self::WeepingWillow),
            "fern" | "woodland_fern" => Some(Self::Fern),
            "alpine_shrub" | "shrub" | "krummholz" => Some(Self::AlpineShrub),
            "tussock_grass" | "tussock" | "grass" => Some(Self::TussockGrass),
            "lawn_grass" | "lawn" | "turf" | "turf_grass" | "football_turf" | "short_grass" => Some(Self::LawnGrass),
            "acacia_umbrella" | "acacia" => Some(Self::AcaciaUmbrella),
            "tropical_palm" | "coconut_palm" | "palm" => Some(Self::TropicalPalm),
            "mangrove_stilt" | "mangrove" => Some(Self::MangroveStilt),
            "tropical_broadleaf" | "rainforest_tree" => Some(Self::TropicalBroadleaf),
            "saguaro_cactus" | "saguaro" | "cactus" => Some(Self::SaguaroCactus),
            "joshua_yucca" | "joshua_tree" | "yucca" => Some(Self::JoshuaYucca),
            "creosote_shrub" | "creosote" => Some(Self::CreosoteShrub),
            "maquis_shrub" | "maquis" | "chaparral" => Some(Self::MaquisShrub),
            "meadow_grass_seedhead" | "meadow_grass" => Some(Self::MeadowGrassSeedhead),
            "marsh_reed" | "reed" => Some(Self::MarshReed),
            "arctic_sedge" | "sedge" => Some(Self::ArcticSedge),
            _ => growth::catalog::CatalogId::find(s).map(Self::Catalog),
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Catalog(id) => &id.profile().slug,
            Self::EuropeanLarch => "european_larch",
            Self::SouthernMagnolia => "southern_magnolia",
            Self::LiveOak => "live_oak",
            Self::AmericanElm => "american_elm",
            Self::NorwaySpruce => "norway_spruce",
            Self::ScotsPine => "scots_pine",
            Self::EuropeanBeech => "european_beech",
            Self::Banana => "banana",
            Self::CoastalRedwood => "coastal_redwood",
            Self::SilverBirch => "silver_birch",
            Self::JapaneseMaple => "japanese_maple",
            Self::WeepingWillow => "weeping_willow",
            Self::Fern => "fern",
            Self::AlpineShrub => "alpine_shrub",
            Self::TussockGrass => "tussock_grass",
            Self::LawnGrass => "lawn_grass",
            Self::AcaciaUmbrella => "acacia_umbrella",
            Self::TropicalPalm => "tropical_palm",
            Self::MangroveStilt => "mangrove_stilt",
            Self::TropicalBroadleaf => "tropical_broadleaf",
            Self::SaguaroCactus => "saguaro_cactus",
            Self::JoshuaYucca => "joshua_yucca",
            Self::CreosoteShrub => "creosote_shrub",
            Self::MaquisShrub => "maquis_shrub",
            Self::MeadowGrassSeedhead => "meadow_grass_seedhead",
            Self::MarshReed => "marsh_reed",
            Self::ArcticSedge => "arctic_sedge",
        }
    }

    pub(crate) fn keeps_winter_foliage(self) -> bool {
        if let Self::Catalog(id) = self { return id.profile().evergreen; }
        matches!(
            self,
            Self::LiveOak
                | Self::NorwaySpruce
                | Self::SouthernMagnolia
                | Self::ScotsPine
                | Self::AlpineShrub
                | Self::CoastalRedwood
                | Self::TropicalPalm
                | Self::MangroveStilt
                | Self::TropicalBroadleaf
                | Self::SaguaroCactus
                | Self::JoshuaYucca
                | Self::CreosoteShrub
                | Self::MaquisShrub
                | Self::MeadowGrassSeedhead
                | Self::MarshReed
                | Self::ArcticSedge
        )
    }

    pub fn is_understory(self) -> bool {
        matches!(
            self,
            Self::Fern
                | Self::AlpineShrub
                | Self::TussockGrass
                | Self::LawnGrass
                | Self::SaguaroCactus
                | Self::JoshuaYucca
                | Self::CreosoteShrub
                | Self::MaquisShrub
                | Self::MeadowGrassSeedhead
                | Self::MarshReed
                | Self::ArcticSedge
        )
    }

    pub fn all() -> Vec<Self> {
        let mut all = vec![
            Self::ScotsPine,
            Self::EuropeanBeech,
            Self::Banana,
            Self::CoastalRedwood,
            Self::SilverBirch,
            Self::JapaneseMaple,
            Self::WeepingWillow,
            Self::Fern,
            Self::AlpineShrub,
            Self::TussockGrass,
            Self::LawnGrass,
            Self::LiveOak,
            Self::AmericanElm,
            Self::NorwaySpruce,
            Self::EuropeanLarch,
            Self::SouthernMagnolia,
            Self::AcaciaUmbrella,
            Self::TropicalPalm,
            Self::MangroveStilt,
            Self::TropicalBroadleaf,
            Self::SaguaroCactus,
            Self::JoshuaYucca,
            Self::CreosoteShrub,
            Self::MaquisShrub,
            Self::MeadowGrassSeedhead,
            Self::MarshReed,
            Self::ArcticSedge,
        ];
        all.extend(growth::catalog::CatalogId::all().map(Self::Catalog));
        all
    }
}

impl From<SpeciesPreset> for String {
    fn from(species: SpeciesPreset) -> Self { species.slug().to_owned() }
}

impl TryFrom<String> for SpeciesPreset {
    type Error = String;
    fn try_from(slug: String) -> Result<Self, Self::Error> {
        Self::parse(&slug).ok_or_else(|| format!("unknown species `{slug}`"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Season {
    Spring,
    Summer,
    Autumn,
    Winter,
}

impl Season {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "spring" => Some(Self::Spring),
            "summer" => Some(Self::Summer),
            "autumn" | "fall" => Some(Self::Autumn),
            "winter" => Some(Self::Winter),
            _ => None,
        }
    }
}

/// A single tapered branch or petiole segment in canonical Z-up meter space.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchSegment {
    pub id: u32,
    pub parent: Option<u32>,
    pub order: u8,
    pub start: Vec3,
    pub end: Vec3,
    pub r_base: f32,
    pub r_tip: f32,
    pub is_petiole: bool,
    /// Attached leaf/needle/blade payload mass (kg) carried by this segment for gravity preload.
    #[serde(default)]
    pub foliage_mass_kg: f32,
}

impl BranchSegment {
    #[inline]
    pub fn length(&self) -> f32 {
        self.start.distance(self.end)
    }

    /// Taper ratio `alpha = r_tip / r_base` (clamped safely for Euler–Bernoulli beam fits).
    #[inline]
    pub fn taper_ratio(&self) -> f32 {
        if self.r_base <= 1e-6 {
            1.0
        } else {
            (self.r_tip / self.r_base).clamp(0.05, 1.0)
        }
    }
}

/// Canonical tree/plant structural skeleton shared by meshing, auto-rigging, and LODs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BotanicalSkeleton {
    pub species: SpeciesPreset,
    pub age: f32,
    pub season: Season,
    pub segments: Vec<BranchSegment>,
}

impl BotanicalSkeleton {
    pub fn with_species(mut self, species: SpeciesPreset) -> Self {
        self.species = species;
        self
    }

    /// Compute each segment's effective subtree reach (max path length from segment start to any descendant tip).
    pub fn effective_reaches(&self) -> Vec<f32> {
        let n = self.segments.len();
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, seg) in self.segments.iter().enumerate() {
            if let Some(p) = seg.parent {
                if (p as usize) < n && (p as usize) != i {
                    children[p as usize].push(i);
                }
            }
        }
        let mut reach = vec![0.0f32; n];
        // Post-order DFS using explicit stack
        let mut order: Vec<usize> = Vec::with_capacity(n);
        let mut visited = vec![false; n];
        for root in 0..n {
            if self.segments[root].parent.is_some() || visited[root] {
                continue;
            }
            let mut stack = vec![root];
            while let Some(u) = stack.pop() {
                if visited[u] {
                    continue;
                }
                visited[u] = true;
                order.push(u);
                for &c in &children[u] {
                    stack.push(c);
                }
            }
        }
        // Handle any unvisited nodes deterministically
        for i in 0..n {
            if !visited[i] {
                order.push(i);
            }
        }
        for &u in order.iter().rev() {
            let max_child = children[u]
                .iter()
                .map(|&c| reach[c])
                .fold(0.0f32, f32::max);
            reach[u] = self.segments[u].length() + max_child;
        }
        reach
    }
}

/// Complete generated botanical asset (skeleton + multi-material mesh + manifold & M1.2 audits).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedFlora {
    pub skeleton: BotanicalSkeleton,
    pub mesh: FloraMesh,
    pub wood_manifold: ManifoldReport,
    pub floating_leaves: FloatingLeafReport,
    pub silhouette_iou: Option<SilhouetteIouReport>,
}

/// Generate a hero species skeleton and multi-material mesh from `TreeParams`.
pub fn generate_flora(params: &TreeParams) -> GeneratedFlora {
    let mut tree = match params.species {
        SpeciesPreset::ScotsPine => species::scots_pine::generate(params),
        SpeciesPreset::EuropeanBeech => species::european_beech::generate(params),
        SpeciesPreset::Banana => species::banana::generate(params),
        SpeciesPreset::LiveOak | SpeciesPreset::AmericanElm | SpeciesPreset::NorwaySpruce => species::reference::generate(params),
        SpeciesPreset::EuropeanLarch | SpeciesPreset::SouthernMagnolia | SpeciesPreset::Catalog(_) => growth::generate_preset(params),
        SpeciesPreset::AcaciaUmbrella
        | SpeciesPreset::TropicalPalm
        | SpeciesPreset::MangroveStilt
        | SpeciesPreset::TropicalBroadleaf
        | SpeciesPreset::SaguaroCactus
        | SpeciesPreset::JoshuaYucca
        | SpeciesPreset::CreosoteShrub
        | SpeciesPreset::MaquisShrub
        | SpeciesPreset::MeadowGrassSeedhead
        | SpeciesPreset::MarshReed
        | SpeciesPreset::ArcticSedge => species::biome_flora::generate_biome_flora(params),
        _ => species::extended::generate_extended(params),
    };
    canopy_color::apply(&mut tree, params.seed);
    if params.snow_load > 0.01 {
        canopy_color::apply_snow_dusting(&mut tree, params.snow_load);
    }
    tree
}

/// Pipe-model radius sum: `r_parent = (sum(r_child^p))^(1/p)` (default `p = 2.5`).
pub fn pipe_model_radius(child_radii: &[f32], exponent: f32) -> f32 {
    let sum: f32 = child_radii.iter().map(|r| r.max(0.0).powf(exponent)).sum();
    sum.powf(1.0 / exponent)
}

/// McMahon elastic-similarity radius for a given reach and required buckling margin.
fn buckling_radius(reach: f32, safety: f32, modulus_pa: f32, density: f32) -> f32 {
    let denominator = 0.792 * (modulus_pa / (density * 9.81));
    0.5 * ((safety * reach).powi(3) / denominator).sqrt()
}

/// Bottom-up pipe-model accumulation + McMahon elastic-similarity floor so all default presets
/// have physically grounded taper and pass McMahon buckling lint (`safety >= min_safety`).
pub(crate) fn enforce_allometry_and_pipe_model(
    segments: &mut [BranchSegment],
    pipe_exponent: f32,
    youngs_modulus_pa: f32,
    density_kg_m3: f32,
    min_safety: f32,
) {
    enforce_allometry_with_junction_margin(
        segments,
        pipe_exponent,
        youngs_modulus_pa,
        density_kg_m3,
        min_safety,
        1.03,
    );
}

/// As [`enforce_allometry_and_pipe_model`], with the factor a parent's base radius must exceed
/// its children's pipe sum by. The preset `1.03` compounds along an axis, so a skeleton with many
/// short trunk segments needs `1.0` to keep its taper.
pub(crate) fn enforce_allometry_with_junction_margin(
    segments: &mut [BranchSegment],
    pipe_exponent: f32,
    youngs_modulus_pa: f32,
    density_kg_m3: f32,
    min_safety: f32,
    junction_margin: f32,
) {
    let n = segments.len();
    if n == 0 {
        return;
    }

    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, seg) in segments.iter().enumerate() {
        if let Some(p) = seg.parent {
            if (p as usize) < n && (p as usize) != i {
                children[p as usize].push(i);
            }
        }
    }

    // Topological parent-before-child ordering
    let mut topo: Vec<usize> = Vec::with_capacity(n);
    let mut visited = vec![false; n];
    for root in 0..n {
        if segments[root].parent.is_some() || visited[root] {
            continue;
        }
        let mut stack = vec![root];
        while let Some(u) = stack.pop() {
            if visited[u] {
                continue;
            }
            visited[u] = true;
            topo.push(u);
            for &c in &children[u] {
                stack.push(c);
            }
        }
    }
    for i in 0..n {
        if !visited[i] {
            topo.push(i);
        }
    }

    // Bottom-up subtree reach + pipe-model + McMahon minimum base radius
    let mut reach = vec![0.0f32; n];

    for &u in topo.iter().rev() {
        let seg_len = segments[u].length().max(1e-4);
        let max_child_reach = children[u].iter().map(|&c| reach[c]).fold(0.0f32, f32::max);
        let l_eff = seg_len + max_child_reach;
        reach[u] = l_eff;

        // Pipe-model radius from non-root children (ignore downward root buttresses when summing crown pipes)
        let child_radii: Vec<f32> = children[u]
            .iter()
            .filter(|&&c| segments[c].end.z >= segments[c].start.z - 0.15 || segments[c].is_petiole)
            .map(|&c| segments[c].r_base)
            .collect();

        if !child_radii.is_empty() {
            let pipe_r = pipe_model_radius(&child_radii, pipe_exponent);
            let max_child_r = child_radii.iter().copied().fold(0.0f32, f32::max);
            segments[u].r_tip = segments[u].r_tip.max(max_child_r * 0.96);
            segments[u].r_base = segments[u].r_base.max(pipe_r * junction_margin).max(segments[u].r_tip * 1.04);
        }

        // McMahon elastic-similarity minimum base radius for effective subtree reach
        let r_mcmahon = buckling_radius(l_eff, min_safety, youngs_modulus_pa, density_kg_m3);
        segments[u].r_base = segments[u].r_base.max(r_mcmahon).max(0.005);
        segments[u].r_tip = segments[u]
            .r_tip
            .clamp(segments[u].r_base * 0.48, segments[u].r_base);
    }

    // Gentle root flare thickening on the ground-anchored trunk base segment
    if let Some(root_seg) = segments.first_mut() {
        if root_seg.parent.is_none() && root_seg.order == 0 {
            root_seg.r_base = (root_seg.r_base * 1.18).max(root_seg.r_tip * 1.15);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipe_model_preserves_cross_section_scaling() {
        let r = pipe_model_radius(&[0.1, 0.1], 2.5);
        assert!(r > 0.1 && r < 0.2);
    }

    #[test]
    fn beech_spray_mean_color_calibration_matches_target() {
        for season in [Season::Spring, Season::Summer, Season::Autumn] {
            let target = beech_target_mean_rgb(season);
            let tex = generate_beech_spray_texture(season, target, 42);
            let measured = measure_opaque_mean_rgb(&tex.rgba);
            for c in 0..3 {
                assert!(
                    (measured[c] - target[c] as f32).abs() <= 3.0,
                    "season={season:?} channel={c} measured={} target={}",
                    measured[c],
                    target[c]
                );
            }
            // Verify color-bleed eliminated pure black (0,0,0) in transparent border texels
            let black_transparent = tex
                .rgba
                .chunks_exact(4)
                .filter(|px| px[3] == 0 && px[0] == 0 && px[1] == 0 && px[2] == 0)
                .count();
            assert_eq!(black_transparent, 0, "transparent texels must be color-bled");
        }
    }

    #[test]
    fn all_species_and_understory_are_deterministic_and_nm0_watertight() {
        for species in SpeciesPreset::all() {
            let params = TreeParams::preset(species, 42);
            let a = generate_flora(&params);
            let b = generate_flora(&params);

            assert_eq!(
                a.mesh.geometry_hash(),
                b.mesh.geometry_hash(),
                "{species:?} must be bit-identical for the same seed"
            );
            assert!(
                a.wood_manifold.is_watertight(),
                "{species:?} wood/stem tubes must be NM=0 B=0 watertight: {:?}",
                a.wood_manifold
            );
            assert_eq!(
                a.floating_leaves.floating_vertices, 0,
                "{species:?} must have 0 floating leaves: {:?}",
                a.floating_leaves
            );
            assert!(
                a.mesh.total_triangles() > 120,
                "{species:?} too few tris: {}",
                a.mesh.total_triangles()
            );
        }
    }
}
