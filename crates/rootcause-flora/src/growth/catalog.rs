//! Species accounts and their mapping to the annual growth model.
//! The crown measurements describe representative mature trees. Steering and
//! material coefficients are shared modeling assumptions, not field measurements.
use super::{LayeredCrown, Traits};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Habit {
    Spire,
    Conical,
    Spreading,
    Rounded,
    Vase,
    Columnar,
    Weeping,
    Open,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Foliage {
    Needles,
    Scales,
    Broad,
    Lobed,
    Compound,
    Fan,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BranchHabit {
    Ascending,
    Level,
    Descending,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Profile {
    pub slug: String,
    pub common: String,
    pub latin: String,
    pub source: String,
    pub study: Option<String>,
    #[serde(default)]
    pub codominant_scaffolds: bool,
    pub evidence: String,
    pub habit: Habit,
    pub foliage: Foliage,
    pub evergreen: bool,
    pub height_m: f32,
    pub spread_m: Option<f32>,
    #[serde(default)]
    pub drooping_twigs: bool,
    pub low_branch_habit: Option<BranchHabit>,
    #[serde(default)]
    pub raised_crown: bool,
    #[serde(default)]
    pub flat_top: bool,
    #[serde(default)]
    pub juvenile_conical: bool,
    #[serde(default)]
    pub whorled: bool,
    #[serde(default)]
    pub level_mid_crown: bool,
}

pub fn profiles() -> &'static [Profile] {
    static PROFILES: OnceLock<Vec<Profile>> = OnceLock::new();
    PROFILES.get_or_init(|| {
        let mut profiles = Vec::new();
        for json in [
            include_str!("catalog_conifers.json"),
            include_str!("catalog_american.json"),
            include_str!("catalog_world.json"),
        ] {
            profiles
                .extend(serde_json::from_str::<Vec<Profile>>(json).expect("valid species catalog"));
        }
        profiles
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogId(usize);

impl CatalogId {
    pub(super) fn at(index: usize) -> Self {
        Self(index)
    }
    pub fn profile(self) -> &'static Profile {
        &profiles()[self.0]
    }
    pub(crate) fn find(slug: &str) -> Option<Self> {
        profiles().iter().position(|p| p.slug == slug).map(Self)
    }
    pub(crate) fn all() -> impl Iterator<Item = Self> {
        (0..profiles().len()).map(Self::at)
    }
}

impl Profile {
    pub fn is_conifer(&self) -> bool {
        matches!(self.foliage, Foliage::Scales | Foliage::Needles)
    }

    pub fn wood_defaults(&self) -> (f32, f32) {
        if self.is_conifer() {
            (9.5, 470.)
        } else {
            (10., 600.)
        }
    }

    /// Mature height the annual model reaches per unit of `height_m / 37`
    /// shoot length, by crown class. Leader vigor follows apical dominance and
    /// tiering, so one shared shoot length overshot conical and spire crowns
    /// by 14–31% and left spreading crowns 8% short. Measured as the median of
    /// `rootcause population --all` (seeds 1–100, age 1.0); this is model
    /// calibration, not a botanical claim, and that check guards it.
    pub(super) fn height_gain(&self) -> f32 {
        let conifer = self.is_conifer();
        match self.habit {
            Habit::Spire => 1.25,
            Habit::Conical if conifer => 1.14,
            Habit::Conical => 1.30,
            Habit::Columnar => 1.31,
            Habit::Open if self.juvenile_conical || !conifer => 1.19,
            Habit::Open => 1.17,
            Habit::Rounded => 0.96,
            Habit::Spreading => 0.92,
            Habit::Vase | Habit::Weeping => 1.0,
        }
    }

    /// Crown-width correction on lateral extension, measured like
    /// [`Self::height_gain`] once heights were corrected. Steep columnar
    /// insertion angles and shed lower scaffolds (`raised_crown`) left those
    /// crowns at 50–70% of the profile spread; vase and conical broadleaf
    /// crowns came out 15–20% narrow and spreading crowns 7% wide.
    pub(super) fn spread_gain(&self) -> f32 {
        let habit = match self.habit {
            Habit::Columnar => 2.0,
            Habit::Vase => 1.27,
            Habit::Conical if !self.is_conifer() => 1.18,
            Habit::Open => 1.14,
            Habit::Spreading => 0.93,
            _ => 1.0,
        };
        let raised = if self.raised_crown { 1.42 } else { 1.0 };
        habit * raised
    }

    pub(super) fn growth_traits(&self) -> Traits {
        // Elevations are measured above horizontal. Width/height changes
        // lateral extension independently of crown class and branch insertion.
        let (dominance, low, high, twig, fork, width_ratio) = match self.habit {
            Habit::Spire => (1.55, 0., 35., 5., 0.25, 0.32),
            Habit::Conical => (1.45, 5., 40., 14., 0.30, 0.55),
            Habit::Spreading => (1.09, 0., 35., 16., 0.39, 1.18),
            Habit::Rounded => (1.17, 12., 53., 23., 0.40, 0.85),
            Habit::Vase => (1.10, 42., 55., 20., 0.36, 0.95),
            Habit::Columnar => (1.46, 48., 72., 46., 0.29, 0.30),
            Habit::Weeping => (1.16, 8., 42., -52., 0.36, 0.90),
            Habit::Open => (1.23, 14., 47., 20., 0.24, 0.75),
        };
        let low = match self.low_branch_habit {
            Some(BranchHabit::Ascending) => 34.,
            Some(BranchHabit::Level) => 0.,
            Some(BranchHabit::Descending) => -18.,
            None => low,
        };
        let width_ratio = self.spread_m.map_or(width_ratio, |w| w / self.height_m);
        let conical = self.whorled
            || self.is_conifer() && matches!(self.habit, Habit::Conical | Habit::Spire);
        let (stiffness_gpa, density_kg_m3) = self.wood_defaults();
        Traits {
            dominance: if self.codominant_scaffolds {
                1.0
            } else {
                dominance
            },
            branch_angle_deg: if self.codominant_scaffolds {
                48.
            } else {
                80. - low * 0.55
            },
            stiffness_gpa,
            density_kg_m3,
            upward_pull: 0.06,
            shoot_m: self.height_m / 37. / self.height_gain(),
            fork_probability: fork,
            juvenile_trunk_leader_bonus: 0.14,
            lateral_habit: None,
            layered_crown: Some(LayeredCrown {
                tier_interval: if conical { 3 } else { 0 },
                buds_per_tier: if conical { 3 } else { 1 },
                lateral_extension: if self.codominant_scaffolds {
                    // Calibrated like `spread_gain`: 1.0 gave 122% of the spread.
                    0.85
                } else {
                    (width_ratio * 0.9 * self.spread_gain()).clamp(0.23, 1.65)
                },
                low_angle_deg: low,
                high_angle_deg: high,
                twig_angle_deg: if self.drooping_twigs { -32. } else { twig },
                level_run_m: None,
                outer_lift_deg: 0.,
                upright_crown_height_m: self.height_m,
                response: 0.43,
                leader_weight: if conical { 3.0 } else { dominance - 1. },
                clear_bole_fraction: if self.habit == Habit::Vase { 0.17 } else { 0. },
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SpeciesPreset;
    use std::collections::HashSet;

    #[test]
    fn catalog_species_have_unique_identities_sources_and_stable_wire_names() {
        let mut names = HashSet::new();
        let mut slugs = HashSet::new();
        assert_eq!(profiles().len(), 100);
        for p in profiles() {
            assert!(names.insert(&p.latin));
            assert!(p.source.starts_with("https://") && !p.evidence.is_empty());
            assert!(p.height_m.is_finite() && p.height_m > 0.);
            assert!(p.spread_m.is_some_and(|width| width.is_finite() && width > 0.));
        }
        for species in SpeciesPreset::all() {
            assert!(slugs.insert(species.slug()));
            assert_eq!(SpeciesPreset::parse(species.slug()), Some(species));
            let wire = serde_json::to_string(&species).unwrap();
            assert_eq!(wire, format!("\"{}\"", species.slug()));
            assert_eq!(serde_json::from_str::<SpeciesPreset>(&wire).unwrap(), species);
        }
    }
}
