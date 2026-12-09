//! Seed-population consistency check.
//!
//! A species description is only trustworthy if *most* individuals it produces
//! agree with it, not just the hand-inspected default seed. This module grows a
//! population of seeds, measures each individual, and compares the measurements
//! with what the species profile states. A trait fails when more than
//! `max_disagree_fraction` of the population falls outside its expected range.
//! The protocol (seeds `1..=100`, 5% budget, expected-vs-realized reports)
//! follows the population check of PlantWeaver (Xing et al., arXiv:2611.36896).
//!
//! Every expectation records its `basis`: which profile field it comes from, or
//! that it is a modeling threshold rather than a sourced measurement.

use crate::growth::catalog::{Habit, Profile};
use crate::{generate_flora, GeneratedFlora, SpeciesPreset, TreeParams};
use serde::Serialize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Population protocol and tolerances.
#[derive(Debug, Clone, Serialize)]
pub struct PopulationConfig {
    pub first_seed: u64,
    pub individuals: usize,
    /// Ontogenetic age the population is grown at (`1.0` = mature, which is what
    /// catalog heights and spreads describe).
    pub age: f32,
    /// A trait fails when more than this fraction of individuals disagree.
    pub max_disagree_fraction: f32,
    /// Relative band around the profile height, e.g. `0.25` = ±25%.
    pub height_tolerance: f32,
    /// Relative band around the profile crown spread.
    pub spread_tolerance: f32,
    /// Worker threads; `0` uses the available parallelism.
    pub threads: usize,
}

impl Default for PopulationConfig {
    fn default() -> Self {
        Self {
            first_seed: 1,
            individuals: 100,
            age: 1.0,
            max_disagree_fraction: 0.05,
            height_tolerance: 0.25,
            spread_tolerance: 0.30,
            threads: 0,
        }
    }
}

/// One measured value of one individual, with the range the description promises.
#[derive(Debug, Clone, Serialize)]
pub struct Observation {
    pub name: String,
    pub basis: String,
    pub expected_min: Option<f32>,
    pub expected_max: Option<f32>,
    pub realized: f32,
}

impl Observation {
    pub fn new(
        name: impl Into<String>,
        basis: impl Into<String>,
        expected_min: Option<f32>,
        expected_max: Option<f32>,
        realized: f32,
    ) -> Self {
        Self {
            name: name.into(),
            basis: basis.into(),
            expected_min,
            expected_max,
            realized,
        }
    }

    pub fn agrees(&self) -> bool {
        self.realized.is_finite()
            && self.expected_min.is_none_or(|lo| self.realized >= lo)
            && self.expected_max.is_none_or(|hi| self.realized <= hi)
    }
}

/// One disagreeing individual: expected vs. realized state.
#[derive(Debug, Clone, Serialize)]
pub struct Mismatch {
    pub seed: u64,
    pub realized: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TraitReport {
    pub name: String,
    pub basis: String,
    pub expected_min: Option<f64>,
    pub expected_max: Option<f64>,
    pub realized_min: f64,
    pub realized_median: f64,
    pub realized_max: f64,
    pub disagreeing: usize,
    pub disagree_fraction: f64,
    pub pass: bool,
    /// Up to five disagreeing individuals, lowest seeds first.
    pub mismatches: Vec<Mismatch>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PopulationReport {
    pub species: String,
    pub first_seed: u64,
    pub individuals: usize,
    pub age: f32,
    pub max_disagree_fraction: f32,
    pub pass: bool,
    pub traits: Vec<TraitReport>,
}

impl PopulationReport {
    pub fn failing(&self) -> impl Iterator<Item = &TraitReport> {
        self.traits.iter().filter(|t| !t.pass)
    }
}

/// Grow the population and check it against the species profile only.
pub fn check_population(species: SpeciesPreset, config: &PopulationConfig) -> PopulationReport {
    check_population_with(species, config, |_| Vec::new())
}

/// Grow the population and check it against the species profile, plus any
/// caller-supplied observations (e.g. structural lint from `rootcause-physics`).
pub fn check_population_with<F>(
    species: SpeciesPreset,
    config: &PopulationConfig,
    extra: F,
) -> PopulationReport
where
    F: Fn(&GeneratedFlora) -> Vec<Observation> + Sync,
{
    let n = config.individuals;
    let seeds: Vec<u64> = (0..n as u64).map(|i| config.first_seed + i).collect();
    let results: Vec<Mutex<Vec<Observation>>> = (0..n).map(|_| Mutex::new(Vec::new())).collect();
    let next = AtomicUsize::new(0);
    let threads = match config.threads {
        0 => std::thread::available_parallelism().map_or(1, |p| p.get()),
        t => t,
    }
    .min(n.max(1));

    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let mut params = TreeParams::preset(species, seeds[i]);
                params.age = config.age;
                let flora = generate_flora(&params);
                let mut obs = observe(species, &flora, config);
                obs.extend(extra(&flora));
                *results[i].lock().unwrap() = obs;
            });
        }
    });

    let per_seed: Vec<Vec<Observation>> =
        results.into_iter().map(|m| m.into_inner().unwrap()).collect();
    summarize(species, config, &seeds, &per_seed)
}

fn summarize(
    species: SpeciesPreset,
    config: &PopulationConfig,
    seeds: &[u64],
    per_seed: &[Vec<Observation>],
) -> PopulationReport {
    // Trait order follows the first individual; every individual reports the same set.
    let names: Vec<&str> = per_seed
        .first()
        .map(|o| o.iter().map(|x| x.name.as_str()).collect())
        .unwrap_or_default();
    let mut traits = Vec::new();
    for name in names {
        let mut values = Vec::new();
        let mut mismatches = Vec::new();
        let mut disagreeing = 0;
        let mut template = None;
        for (seed, obs) in seeds.iter().zip(per_seed) {
            let Some(o) = obs.iter().find(|o| o.name == name) else {
                continue;
            };
            template.get_or_insert(o);
            values.push(o.realized);
            if !o.agrees() {
                disagreeing += 1;
                if mismatches.len() < 5 {
                    mismatches.push(Mismatch {
                        seed: *seed,
                        realized: round3(o.realized),
                    });
                }
            }
        }
        let Some(t) = template else { continue };
        values.sort_by(f32::total_cmp);
        let count = values.len().max(1);
        let fraction = disagreeing as f32 / count as f32;
        traits.push(TraitReport {
            name: name.to_string(),
            basis: t.basis.clone(),
            expected_min: t.expected_min.map(round3),
            expected_max: t.expected_max.map(round3),
            realized_min: values.first().copied().map_or(f64::NAN, round3),
            realized_median: values.get(values.len() / 2).copied().map_or(f64::NAN, round3),
            realized_max: values.last().copied().map_or(f64::NAN, round3),
            disagreeing,
            disagree_fraction: round3(fraction),
            pass: fraction <= config.max_disagree_fraction,
            mismatches,
        });
    }
    PopulationReport {
        species: species.slug().to_string(),
        first_seed: config.first_seed,
        individuals: seeds.len(),
        age: config.age,
        max_disagree_fraction: config.max_disagree_fraction,
        pass: traits.iter().all(|t| t.pass),
        traits,
    }
}

/// Keeps agent-facing reports short; checks run on unrounded values. Reported
/// as `f64` so JSON shows `10.072`, not the widened `10.071999549865723`.
fn round3(v: f32) -> f64 {
    (f64::from(v) * 1000.).round() / 1000.
}

/// Measurements of one grown individual in the engine frame (metres, Z-up).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndividualShape {
    pub height_m: f32,
    /// Mean of the crown's X and Y extents, comparable to a catalog crown spread.
    pub spread_m: f32,
    /// Height of the widest crown band as a fraction of plant height.
    pub widest_at: f32,
    /// Fraction of outer twigs whose tips point more than 10° below horizontal.
    pub drooping_tips: f32,
}

pub fn measure(flora: &GeneratedFlora) -> IndividualShape {
    let segments = &flora.skeleton.segments;
    let mut height: f32 = 0.;
    let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for s in segments {
        for p in [s.start, s.end] {
            height = height.max(p.z);
            x0 = x0.min(p.x);
            x1 = x1.max(p.x);
            y0 = y0.min(p.y);
            y1 = y1.max(p.y);
        }
    }
    let spread = if segments.is_empty() {
        0.
    } else {
        0.5 * ((x1 - x0) + (y1 - y0))
    };

    const BANDS: usize = 12;
    let axis = segments
        .iter()
        .find(|s| s.parent.is_none())
        .map_or(glam::Vec2::ZERO, |s| s.start.truncate());
    let mut band_radius = [0f32; BANDS];
    if height > 0. {
        for s in segments {
            for p in [s.start, s.end, (s.start + s.end) * 0.5] {
                let band = ((p.z / height * BANDS as f32) as usize).min(BANDS - 1);
                band_radius[band] = band_radius[band].max(p.truncate().distance(axis));
            }
        }
    }
    let widest = band_radius
        .iter()
        .enumerate()
        .fold((0, f32::MIN), |best, (i, &r)| if r > best.1 { (i, r) } else { best })
        .0;
    let widest_at = (widest as f32 + 0.5) / BANDS as f32;

    let mut has_child = vec![false; segments.len()];
    for s in segments {
        if let Some(p) = s.parent {
            if let Some(slot) = has_child.get_mut(p as usize) {
                *slot = true;
            }
        }
    }
    let (mut tips, mut drooping) = (0usize, 0usize);
    for (s, &inner) in segments.iter().zip(&has_child) {
        if inner || s.is_petiole || s.order == 0 || s.length() <= 1e-6 {
            continue;
        }
        tips += 1;
        if (s.end - s.start).normalize().z < -0.174 {
            drooping += 1;
        }
    }
    IndividualShape {
        height_m: height,
        spread_m: spread,
        widest_at,
        drooping_tips: if tips == 0 { 0. } else { drooping as f32 / tips as f32 },
    }
}

fn observe(
    species: SpeciesPreset,
    flora: &GeneratedFlora,
    config: &PopulationConfig,
) -> Vec<Observation> {
    let shape = measure(flora);
    let mut obs = Vec::new();
    if let SpeciesPreset::Catalog(id) = species {
        profile_observations(id.profile(), &shape, config, &mut obs);
    }
    obs.push(Observation::new(
        "wood_open_edges",
        "invariant: watertight wood mesh",
        None,
        Some(0.),
        (flora.wood_manifold.boundary_edges + flora.wood_manifold.non_manifold_edges) as f32,
    ));
    obs.push(Observation::new(
        "floating_leaf_vertices",
        "invariant: every leaf attaches to wood",
        None,
        Some(0.),
        flora.floating_leaves.floating_vertices as f32,
    ));
    obs
}

fn profile_observations(
    p: &Profile,
    shape: &IndividualShape,
    config: &PopulationConfig,
    obs: &mut Vec<Observation>,
) {
    let band = |value: f32, tol: f32| (Some(value * (1. - tol)), Some(value * (1. + tol)));
    let (lo, hi) = band(p.height_m, config.height_tolerance);
    obs.push(Observation::new(
        "height_m",
        format!(
            "profile.height_m={} ±{:.0}% ({})",
            p.height_m,
            config.height_tolerance * 100.,
            p.source
        ),
        lo,
        hi,
        shape.height_m,
    ));
    if let Some(spread) = p.spread_m {
        let (lo, hi) = band(spread, config.spread_tolerance);
        obs.push(Observation::new(
            "spread_m",
            format!(
                "profile.spread_m={} ±{:.0}% ({})",
                spread,
                config.spread_tolerance * 100.,
                p.source
            ),
            lo,
            hi,
            shape.spread_m,
        ));
    }
    if matches!(p.habit, Habit::Conical | Habit::Spire) {
        obs.push(Observation::new(
            "widest_crown_at",
            format!(
                "profile.habit={:?}: a cone is widest in its lower half (geometric definition)",
                p.habit
            ),
            None,
            Some(0.5),
            shape.widest_at,
        ));
    }
    if p.habit == Habit::Weeping || p.drooping_twigs {
        obs.push(Observation::new(
            "drooping_tips",
            if p.habit == Habit::Weeping {
                "profile.habit=Weeping: ≥20% of outer twigs hang below horizontal (modeling threshold)"
            } else {
                "profile.drooping_twigs: ≥20% of outer twigs hang below horizontal (modeling threshold)"
            },
            Some(0.2),
            None,
            shape.drooping_tips,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(min: Option<f32>, max: Option<f32>, v: f32) -> Observation {
        Observation::new("t", "test", min, max, v)
    }

    #[test]
    fn observation_ranges_are_inclusive_and_reject_nan() {
        assert!(obs(Some(1.), Some(2.), 1.).agrees());
        assert!(obs(Some(1.), Some(2.), 2.).agrees());
        assert!(!obs(Some(1.), Some(2.), 2.01).agrees());
        assert!(obs(None, Some(0.), 0.).agrees());
        assert!(!obs(None, None, f32::NAN).agrees());
    }

    #[test]
    fn summary_fails_only_past_the_disagreement_budget() {
        let config = PopulationConfig {
            individuals: 20,
            max_disagree_fraction: 0.05,
            ..Default::default()
        };
        let seeds: Vec<u64> = (1..=20).collect();
        let one_bad: Vec<Vec<Observation>> = seeds
            .iter()
            .map(|&s| vec![obs(None, Some(1.), if s == 7 { 3. } else { 0.5 })])
            .collect();
        let report = summarize(SpeciesPreset::ScotsPine, &config, &seeds, &one_bad);
        assert!(report.pass, "1/20 = 5% is within budget");
        assert_eq!(report.traits[0].mismatches[0].seed, 7);

        let two_bad: Vec<Vec<Observation>> = seeds
            .iter()
            .map(|&s| vec![obs(None, Some(1.), if s <= 2 { 3. } else { 0.5 })])
            .collect();
        let report = summarize(SpeciesPreset::ScotsPine, &config, &seeds, &two_bad);
        assert!(!report.pass, "2/20 = 10% exceeds the 5% budget");
        assert_eq!(report.traits[0].disagreeing, 2);
        assert_eq!(report.traits[0].realized_max, 3.);
    }

    #[test]
    fn catalog_population_is_deterministic_and_reports_profile_traits() {
        let species = SpeciesPreset::parse("eastern_hemlock").unwrap();
        let config = PopulationConfig {
            individuals: 3,
            threads: 3,
            ..Default::default()
        };
        let a = check_population(species, &config);
        let b = check_population(species, &PopulationConfig { threads: 1, ..config });
        let names: Vec<&str> = a.traits.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            names,
            ["height_m", "spread_m", "widest_crown_at", "wood_open_edges", "floating_leaf_vertices"]
        );
        for (x, y) in a.traits.iter().zip(&b.traits) {
            assert_eq!(x.realized_median, y.realized_median, "{}", x.name);
            assert_eq!(x.disagreeing, y.disagreeing, "{}", x.name);
        }
        assert!(a.traits[0].basis.contains("https://"));
    }
}
