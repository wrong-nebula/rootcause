//! Annual self-organizing growth in the engine's metre, Z-up coordinate frame.
//! Configurations are illustrative species habits. Light and carbon use relative units.
mod beech_foliage;
mod crown_gaps;
pub mod catalog;
mod light;
pub(crate) mod mesh;

use crate::{BotanicalSkeleton, BranchSegment, GeneratedFlora, Season, SpeciesPreset};
use glam::{Quat, Vec3};
use light::ShadeGrid;
use rootcause_core::DeterministicRng;
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

#[derive(Deserialize)]
struct Traits {
    dominance: f32,
    branch_angle_deg: f32,
    stiffness_gpa: f32,
    density_kg_m3: f32,
    upward_pull: f32,
    shoot_m: f32,
    fork_probability: f32,
    #[serde(default)]
    juvenile_trunk_leader_bonus: f32,
    lateral_habit: Option<LateralHabit>,
    layered_crown: Option<LayeredCrown>,
}

/// Shoot angles above the horizon and the spacing of primary branches on the leader.
#[derive(Deserialize)]
struct LayeredCrown {
    tier_interval: u8,
    buds_per_tier: usize,
    lateral_extension: f32,
    low_angle_deg: f32,
    high_angle_deg: f32,
    twig_angle_deg: f32,
    level_run_m: Option<[f32; 2]>,
    outer_lift_deg: f32,
    upright_crown_height_m: f32,
    #[serde(default = "default_leader_weight")]
    leader_weight: f32,
    #[serde(default)]
    clear_bole_fraction: f32,
    response: f32,
}

/// Leader-slowing reference for `flat_top` crowns, relative to `height_m`.
const FLAT_TOP_STALL: f32 = 1.65;

fn default_leader_weight() -> f32 {
    3.
}

impl LayeredCrown {
    fn steer(&self, direction: Vec3, shoot: &Shoot) -> Vec3 {
        if shoot.order == 0 {
            return (Vec3::Z * self.leader_weight + direction).normalize();
        }
        // Keep shoots on an establishing low limb in the low-crown habit
        // even when the sapling itself is still shorter than the adult crown.
        let height_fraction = (shoot.end.z / self.upright_crown_height_m).clamp(0., 1.);
        let elevation = if shoot.order == 1 {
            // FEIS describes older larch boughs running level for 2.4–3 m
            // before rising. Blend that habit out towards the upper crown.
            let low_crown = (1. - 2. * height_fraction).clamp(0., 1.);
            let inner =
                self.low_angle_deg + (self.high_angle_deg - self.low_angle_deg) * height_fraction;
            match self.level_run_m {
                Some([start, end]) => {
                    let outer = ((shoot.axis_length - start) / (end - start)).clamp(0., 1.);
                    inner * (1. - low_crown) + self.outer_lift_deg * outer * low_crown
                }
                None => inner,
            }
        } else {
            self.twig_angle_deg + 12. * height_fraction
        };
        direction
            .lerp(
                at_elevation(direction, elevation.to_radians()),
                self.response,
            )
            .normalize()
    }
}

/// Preferred elevation above the horizon for lateral extensions in an open crown.
#[derive(Deserialize)]
struct LateralHabit {
    lower_angle_deg: f32,
    upper_angle_deg: f32,
    response: f32,
    short_shoot_fraction: f32,
    low_limb_insertion_m: f32,
    inner_fork_zone_m: f32,
}

impl LateralHabit {
    fn steer(&self, direction: Vec3, relative_height: f32, position: LimbPosition) -> Vec3 {
        let angle = (self.lower_angle_deg
            + (self.upper_angle_deg - self.lower_angle_deg) * relative_height.clamp(0., 1.))
        .to_radians();
        // Let a low scaffold flatten near its base. Its secondary shoots hold
        // their insertion pitch farther out before resuming ordinary light steering.
        let (target, response) = match position {
            LimbPosition::LowScaffold(run) => {
                let inner = (1. - run / self.inner_fork_zone_m).clamp(0., 1.);
                (
                    angle + (12_f32.to_radians() - angle) * inner,
                    self.response + 0.28 * inner,
                )
            }
            LimbPosition::SideShoot { run_m, pitch } => {
                // Outer daughters in the low crown keep some of their individual
                // inclination. Shoots reaching the upper crown recover the light response.
                let height = relative_height.clamp(0., 1.);
                // Some low daughters in Debot's plate 23b stay below horizontal.
                // Retain their own bud angle; the plagiotropic response fades
                // higher in the crown. The blend weights are modeling choices.
                let low_crown = (1. - height / 0.65).clamp(0., 1.);
                let downward = (-2. * pitch.sin()).clamp(0., 1.);
                let distal = 0.48 * (1. - height) + 0.18 * low_crown * downward;
                let inner = (1. - run_m / (2. * self.inner_fork_zone_m)).clamp(distal, 1.);
                (
                    angle + (pitch - angle) * inner,
                    self.response + 0.55 * inner,
                )
            }
            LimbPosition::Crown => (angle, self.response),
        };
        direction
            .lerp(at_elevation(direction, target), response)
            .normalize()
    }
}

impl Traits {
    /// The former 1:0.85 extension ratio becomes shares of a single length budget.
    /// A whorl shares one lateral allocation among all of its buds.
    fn shoot_lengths(&self, budget: f32, order: u8, year: u8, laterals: usize) -> (f32, f32) {
        if laterals == 0 {
            return (budget, 0.);
        }
        const ESTABLISHMENT_YEARS: f32 = 15.;
        let juvenile = (1. - f32::from(year) / ESTABLISHMENT_YEARS).max(0.);
        let mut leader_share = 1. / 1.85;
        if order == 0 {
            leader_share += self.juvenile_trunk_leader_bonus * juvenile;
        }
        let leader = budget * leader_share;
        (leader, (budget - leader) / laterals as f32)
    }

    fn foliage_bearing(&self, shoot: &Shoot, terminal: bool, year: u8) -> bool {
        terminal || (self.layered_crown.is_some() && shoot.order > 0 && year - shoot.born < 3)
    }

    // Display annually renewed short shoots on fine beech laterals. Keep the
    // structural pass on its original load budget for a foliage-only comparison.
    fn visible_foliage(
        &self,
        species: SpeciesPreset,
        shoot: &Shoot,
        terminal: bool,
        year: u8,
    ) -> bool {
        self.foliage_bearing(shoot, terminal, year)
            || (species == SpeciesPreset::EuropeanBeech && shoot.order > 0 && shoot.radius <= 0.042)
    }

    fn preset(species: SpeciesPreset) -> Result<Self, String> {
        let json = match species {
            SpeciesPreset::Catalog(id) => return Ok(id.profile().growth_traits()),
            SpeciesPreset::EuropeanLarch => include_str!("european_larch.json"),
            SpeciesPreset::SouthernMagnolia => include_str!("southern_magnolia.json"),
            SpeciesPreset::LiveOak => include_str!("live_oak.json"),
            SpeciesPreset::AmericanElm => include_str!("american_elm.json"),
            SpeciesPreset::NorwaySpruce => include_str!("norway_spruce.json"),
            SpeciesPreset::EuropeanBeech => include_str!("european_beech.json"),
            SpeciesPreset::SilverBirch => include_str!("silver_birch.json"),
            SpeciesPreset::JapaneseMaple => include_str!("japanese_maple.json"),
            _ => {
                return Err(
                    "grow_tree supports european_beech, silver_birch, japanese_maple, live_oak, american_elm, norway_spruce, european_larch, southern_magnolia, and all research catalog species".into(),
                )
            }
        };
        serde_json::from_str(json).map_err(|e| e.to_string())
    }
}

/// The active constraint, or the existing wood when every requirement is smaller.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum RadiusDriver {
    #[default]
    Initial,
    Torque,
    ChildSupport,
    Buckling,
    Retained,
}

#[derive(Clone, Copy, Default, Serialize)]
struct JointLoad {
    driver: RadiusDriver,
    set_by: RadiusDriver,
    set_year: u8,
    torque_radius_m: f32,
    support_radius_m: f32,
    buckling_radius_m: f32,
    gravity_moment_nm: f32,
    wind_moment_nm: f32,
}

impl JointLoad {
    fn size(&mut self, existing: f32, year: u8) -> f32 {
        let mut winner = RadiusDriver::Torque;
        let mut required = self.torque_radius_m;
        for (driver, radius) in [
            (RadiusDriver::ChildSupport, self.support_radius_m),
            (RadiusDriver::Buckling, self.buckling_radius_m),
        ] {
            if radius > required {
                required = radius;
                winner = driver;
            }
        }
        if required < existing {
            self.driver = RadiusDriver::Retained;
            return existing;
        }
        self.driver = winner;
        if required > existing {
            self.set_by = winner;
            self.set_year = year;
        }
        required
    }
}

/// Distance along a low scaffold or one of its newly formed secondary axes.
#[derive(Clone, Copy, Default)]
enum LimbPosition {
    #[default]
    Crown,
    LowScaffold(f32),
    SideShoot {
        run_m: f32,
        pitch: f32,
    },
}

impl LimbPosition {
    fn extended(self, length: f32) -> Self {
        match self {
            Self::LowScaffold(run) => Self::LowScaffold(run + length),
            Self::SideShoot { run_m, pitch } => Self::SideShoot {
                run_m: run_m + length,
                pitch,
            },
            Self::Crown => Self::Crown,
        }
    }
}

fn at_elevation(direction: Vec3, pitch: f32) -> Vec3 {
    let horizontal = direction.truncate().normalize_or_zero();
    if horizontal == glam::Vec2::ZERO {
        return direction;
    }
    (horizontal * pitch.cos()).extend(pitch.sin())
}

#[derive(Clone)]
struct Shoot {
    parent: Option<usize>,
    order: u8,
    start: Vec3,
    end: Vec3,
    radius: f32,
    born: u8,
    weak_years: u8,
    tips: usize,
    light: f32,
    energy: f32,
    torque: f32,
    sky: Vec3,
    last_bud_side: Vec3,
    limb_position: LimbPosition,
    axis_length: f32,
    load: JointLoad,
}

impl Shoot {
    fn new(parent: Option<usize>, order: u8, start: Vec3, delta: Vec3, born: u8) -> Self {
        Self {
            parent,
            order,
            start,
            end: start + delta,
            born,
            radius: 0.004,
            weak_years: 0,
            tips: 1,
            light: 0.,
            energy: 0.,
            torque: 0.,
            sky: Vec3::Z,
            last_bud_side: Vec3::ZERO,
            limb_position: LimbPosition::Crown,
            axis_length: 0.,
            load: JointLoad {
                set_year: born,
                ..JointLoad::default()
            },
        }
    }
}

#[derive(Clone, Serialize)]
pub struct Probe {
    origin: Vec3,
    direction: Vec3,
    /// Sample centres and optical depth for the 26 neighbouring cells.
    cells: Vec<[f32; 4]>,
}

#[derive(Clone, Serialize)]
pub struct GrowthFrame {
    // Row: parent (-1 at base), end xyz, radius, birth year, subtree light, incoming energy, torque, terminal flag.
    branches: Vec<[f32; 10]>,
    // Aligned with branches after pruning and remapping.
    loads: Vec<JointLoad>,
    probes: Vec<Probe>,
    pruned: Vec<[Vec3; 2]>,
    foliage_tones: Vec<u8>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    beech_fans: Vec<Option<beech_foliage::SprayFan>>,
    #[serde(skip_serializing_if = "Vec::is_empty", serialize_with = "crown_gaps::serialize_cards")]
    beech_extensions: Vec<crown_gaps::Extension>,
}

fn frame(
    nodes: &[Shoot],
    probes: Vec<Probe>,
    pruned: Vec<[Vec3; 2]>,
    seed: u64,
    traits: &Traits,
    year: u8,
    leaf_species: Option<SpeciesPreset>,
) -> GrowthFrame {
    let mut tips = vec![true; nodes.len()];
    for p in nodes.iter().filter_map(|n| n.parent) {
        tips[p] = false;
    }
    let mut foliage_tones =
        crate::canopy_color::tones(seed, nodes.iter().map(|n| (n.parent, n.order)));
    for ((n, &terminal), tone) in nodes.iter().zip(&tips).zip(&mut foliage_tones) {
        if year == 0
            || !leaf_species
                .is_some_and(|species| traits.visible_foliage(species, n, terminal, year))
        {
            *tone = 0;
        }
    }
    let beech_fans = if leaf_species == Some(SpeciesPreset::EuropeanBeech) && year > 0 {
        let height = nodes.iter().map(|n| n.end.z).fold(0., f32::max);
        nodes
            .iter()
            .enumerate()
            .map(|(i, n)| {
                (foliage_tones[i] != 0)
                    .then(|| beech_foliage::SprayFan::new(i, seed, n.start, n.end, height))
            })
            .collect()
    } else {
        Vec::new()
    };
    let beech_extensions = if beech_fans.is_empty() {
        Vec::new()
    } else {
        crown_gaps::extensions(nodes.iter().enumerate().filter(|(i, _)| foliage_tones[*i] > 0).map(|(i,n)| (i,n.end)),seed)
    };
    let branches = nodes
        .iter()
        .zip(tips)
        .map(|(n, tip)| {
            [
                n.parent.map_or(-1., |p| p as f32),
                n.end.x,
                n.end.y,
                n.end.z,
                n.radius,
                n.born.into(),
                n.light,
                n.energy,
                n.torque,
                u8::from(tip).into(),
            ]
        })
        .collect();
    GrowthFrame {
        branches,
        foliage_tones,
        beech_fans,
        beech_extensions,
        loads: nodes.iter().map(|n| n.load).collect(),
        probes,
        pruned,
    }
}

/// Simulate a sapling from year zero. Recording additionally retains scrub-able annual frames.
pub fn grow_tree(
    species: SpeciesPreset,
    seed: u64,
    years: u8,
    sag: bool,
    record: bool,
    season: Season,
) -> Result<(GeneratedFlora, Vec<GrowthFrame>), String> {
    if years > 60 {
        return Err("years must be in 0..=60".into());
    }
    let traits = Traits::preset(species)?;
    let (skeleton, frames) = simulate(species, seed, years, sag, record, season, &traits);
    let mut tree = mesh::build(skeleton, seed);
    crate::canopy_color::apply(&mut tree, seed);
    Ok((tree, frames))
}

/// New species share their annual architecture with their height-controlled presets.
pub(crate) fn generate_preset(params: &crate::TreeParams) -> GeneratedFlora {
    let age = params.age.clamp(0., 1.);
    let traits =
        Traits::preset(params.species).expect("new tree preset requires valid growth traits");
    let (mut skeleton, _) = simulate(
        params.species,
        params.seed,
        (age * 60.).round() as u8,
        true,
        false,
        params.season,
        &traits,
    );
    skeleton.age = age;
    if let Some(height) = params.height_m {
        let grown_height = skeleton.segments.iter().map(|s| s.end.z).fold(0., f32::max);
        let scale = height / grown_height;
        // Buckling radius scales with unsupported length to the power of 3/2.
        let radius_scale = scale.max(scale.powf(1.5));
        for segment in &mut skeleton.segments {
            segment.start *= scale;
            segment.end *= scale;
            segment.r_base *= radius_scale;
            segment.r_tip *= radius_scale;
            segment.foliage_mass_kg *= scale * scale;
        }
    }
    mesh::build(skeleton, params.seed)
}

fn simulate(
    species: SpeciesPreset,
    seed: u64,
    years: u8,
    sag: bool,
    record: bool,
    season: Season,
    traits: &Traits,
) -> (BotanicalSkeleton, Vec<GrowthFrame>) {
    let profile = match species {
        SpeciesPreset::Catalog(id) => Some(id.profile()),
        _ => None,
    };
    // Species-specific bud variation uses a stable name; reordering the catalog
    // never changes a specimen or couples its random stream to another species.
    let leaf_on = season != Season::Winter || species.keeps_winter_foliage();
    let growth_seed = profile.map_or(seed, |p| {
        p.latin
            .bytes()
            .fold(seed, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3))
    });
    let mut rng = DeterministicRng::new(growth_seed);
    let mut nodes = vec![Shoot::new(
        None,
        0,
        Vec3::ZERO,
        Vec3::new(0.012 * rng.signed_f32(), 0., 0.18),
        0,
    )];
    let mut frames = Vec::new();
    if record {
        frames.push(frame(
            &nodes,
            vec![],
            vec![],
            seed,
            traits,
            0,
            leaf_on.then_some(species),
        ));
    }
    for year in 1..=years {
        let children = children_of(&nodes);
        let grid = ShadeGrid::build(&nodes, &children);
        let mut probes = Vec::new();
        let terminals: Vec<_> = (0..nodes.len())
            .filter(|&i| children[i].is_empty())
            .collect();
        for (rank, &i) in terminals.iter().enumerate() {
            let n = &mut nodes[i];
            let capture = record
                && (terminals.len() <= 5
                    || rank * 5 / terminals.len() != (rank + 1) * 5 / terminals.len());
            let (light, sky, probe) = grid.sample(n, capture);
            n.light = light;
            n.sky = sky;
            if let Some(p) = probe {
                probes.push(p);
            }
        }
        route(&mut nodes, &children, traits.dominance, year);
        let crown_height = nodes.iter().map(|n| n.end.z).fold(0.18, f32::max);
        let mut remove = vec![false; nodes.len()];
        for i in 1..nodes.len() {
            let p = nodes[i].parent.expect("non-root shoot");
            let primary_base = nodes[p].order == 0 && nodes[i].order == 1;
            let shedding = primary_base
                && profile.is_some_and(|p| p.raised_crown)
                && year - nodes[i].born > 12
                && nodes[i].start.z
                    < crown_height
                        * if profile.is_some_and(|p| p.codominant_scaffolds) {
                            0.44
                        } else {
                            0.30
                        };
            let n = &mut nodes[i];
            let yield_per_tip = n.energy / n.tips.max(1) as f32;
            // Small, lit beech shoots can persist at low maintenance cost.
            let live_short_shoot = traits.lateral_habit.is_some()
                && n.order >= 2
                && n.tips <= 3
                && n.light / n.tips as f32 >= 0.5;
            let survival = if live_short_shoot { 0.14 } else { 0.30 };
            n.weak_years = if yield_per_tip < survival {
                n.weak_years + 1
            } else {
                0
            };
            // A whorled pine builds each year's whorl from its terminal bud, so
            // its leader is not pruned as a weak shoot. Without this, 17% of
            // eastern white pine seeds lost the leader and topped out near 45%
            // of the profile height (population check).
            let monopodial_leader = n.order == 0 && profile.is_some_and(|p| p.whorled);
            remove[i] = shedding
                || remove[p]
                || (!monopodial_leader && children[p].len() > 1 && n.weak_years >= 2);
        }
        // A fork that shed every daughter becomes a dormant terminal for the next year.
        for i in terminals {
            if remove[i] {
                continue;
            }
            let n = &nodes[i];
            if n.energy < 0.24 {
                continue;
            }
            let vigor = n.energy.clamp(0.25, 1.6);
            let axial = (n.end - n.start).normalize();
            let dir = (axial
                + n.sky * 0.26
                + Vec3::Z * traits.upward_pull
                + Vec3::new(rng.signed_f32(), rng.signed_f32(), rng.signed_f32()) * 0.12)
                .normalize();
            // Spruce keeps a central leader. Its primary side branches grow in tiers.
            let spruce_leader = species == SpeciesPreset::NorwaySpruce && n.order == 0;
            let dir = if spruce_leader {
                (Vec3::Z * 6. + dir).normalize()
            } else if let Some(crown) = &traits.layered_crown {
                let mut heading = crown.steer(dir, n);
                if n.order == 1 && profile.is_some_and(|p| p.codominant_scaffolds) {
                    // Mutke et al. (2005): vigorous lateral axes share the crown
                    // surface with the leader. Let them ascend before spreading.
                    let outer =
                        (n.axis_length / (0.38 * crown.upright_crown_height_m)).clamp(0., 1.);
                    let elevation = (55. - 46. * outer).to_radians();
                    heading = dir.lerp(at_elevation(dir, elevation), 0.52).normalize();
                } else if n.order == 1 && profile.is_some_and(|p| p.level_mid_crown) {
                    let height = (n.end.z / crown.upright_crown_height_m).clamp(0., 1.);
                    let pitch = if height < 0.5 {
                        crown.low_angle_deg * (1. - 2. * height)
                    } else {
                        crown.high_angle_deg * (2. * height - 1.)
                    };
                    heading = dir
                        .lerp(at_elevation(dir, pitch.to_radians()), 0.65)
                        .normalize();
                }
                heading
            } else if let Some(habit) = traits.lateral_habit.as_ref().filter(|_| n.order > 0) {
                // Shaded beech laterals favor lateral extension. Treat the field
                // observation in juvenile beech as a modest plastic response.
                let shade = 1. - n.light.clamp(0., 1.);
                let dir = dir.lerp(at_elevation(dir, 0.), 0.12 * shade).normalize();
                habit.steer(dir, n.end.z / crown_height, n.limb_position)
            } else {
                dir
            };
            let length = traits.shoot_m * vigor.sqrt() * rng.range_f32(0.82, 1.13)
                / ((1. + 0.012 * year as f32) * (1. + 0.12 * n.order as f32));
            let length = if let Some(crown) = traits.layered_crown.as_ref().filter(|_| n.order > 0)
            {
                length * crown.lateral_extension
            } else {
                length
            };
            // Source accounts distinguish young pyramids from mature open crowns.
            // The transition timing and degree of apical slowing are model parameters.
            let length = match profile {
                Some(p) if n.order > 0 && p.juvenile_conical => {
                    length * (0.55 + 0.45 * (f32::from(year) / 30.).min(1.))
                }
                Some(p) if n.order == 0 && p.flat_top => {
                    // The leader slows against a reference above the profile
                    // height: slowing against `height_m` itself stalled
                    // flat-topped crowns at ~78% of it (population check).
                    let upper = (n.end.z / (p.height_m * FLAT_TOP_STALL)).clamp(0., 1.);
                    length * (1. - 0.85 * upper * upper)
                }
                _ => length,
            };
            // A weak outer twig can retain a terminal bud with little extension.
            // More energy allows the shoot to resume elongation.
            let length = match &traits.lateral_habit {
                Some(habit) if n.order >= 3 && n.energy < 0.65 => {
                    let vigor = ((n.energy - 0.5) / 0.15).clamp(0., 1.);
                    length
                        * (habit.short_shoot_fraction + (1. - habit.short_shoot_fraction) * vigor)
                }
                _ => length,
            };
            let start = n.end;
            let order = n.order;
            let position = n.limb_position;
            let inner_scaffold = matches!((position, &traits.lateral_habit),
                (LimbPosition::LowScaffold(run), Some(h)) if run <= h.inner_fork_zone_m);
            let clear_bole = order == 0
                && traits
                    .layered_crown
                    .as_ref()
                    .is_some_and(|c| start.z < c.clear_bole_fraction * c.upright_crown_height_m);
            let laterals = if year < 3 || n.energy <= 0.5 || clear_bole {
                0
            } else if let Some(crown) = traits
                .layered_crown
                .as_ref()
                .filter(|c| order == 0 && c.tier_interval > 0)
            {
                if year % crown.tier_interval == 0 {
                    crown.buds_per_tier
                } else {
                    0
                }
            } else if spruce_leader {
                if year % 3 == 0 {
                    4
                } else {
                    0
                }
            } else {
                let first_inner_bud = inner_scaffold
                    && n.last_bud_side == Vec3::ZERO
                    && matches!(position, LimbPosition::LowScaffold(run) if run >= traits.shoot_m);
                let roll = rng.next_f32();
                usize::from(first_inner_bud || roll < traits.fork_probability)
            };
            let previous_side = n.last_bud_side;
            let leader_index = nodes.len();
            let mut next_side = previous_side;
            let parent_run = n.axis_length;
            let mut add = |direction: Vec3, len: f32, ord: u8, axis: LimbPosition| {
                let mut delta = direction * len;
                // Turn a shoot away from the soil surface.
                delta.z = delta.z.max((0.08 - start.z).min(0.));
                let mut shoot = Shoot::new(Some(i), ord, start, delta, year);
                shoot.limb_position = axis.extended(delta.length());
                shoot.axis_length = if ord == order { parent_run } else { 0. } + delta.length();
                nodes.push(shoot);
                remove.push(false);
            };
            let (leader_length, bud_length) = traits.shoot_lengths(length, order, year, laterals);
            add(dir, leader_length, order, position);
            if laterals > 0 {
                let tangent = dir.any_orthonormal_vector();
                let phase = rng.range_f32(0., TAU);
                for bud in 0..laterals {
                    let azimuth = phase + TAU * bud as f32 / laterals as f32;
                    let lateral = tangent * azimuth.cos() + dir.cross(tangent) * azimuth.sin();
                    let lateral = if traits.lateral_habit.is_some() {
                        // Successive long-shoot buds alternate about a local plane. Project
                        // the last side into the new shoot frame so bends carry that plane.
                        let opposite = dir * previous_side.dot(dir) - previous_side;
                        let side = if opposite.length_squared() > 1e-5 {
                            opposite.normalize()
                        } else if order > 0 && dir.cross(Vec3::Z).length_squared() > 1e-5 {
                            dir.cross(Vec3::Z).normalize() * if phase < PI { 1. } else { -1. }
                        } else {
                            lateral
                        };
                        next_side = Quat::from_axis_angle(dir, (phase - PI) * 0.22) * side;
                        next_side
                    } else {
                        lateral
                    };
                    let angle = (traits.branch_angle_deg * rng.range_f32(0.82, 1.18)).to_radians();
                    let direction = dir * angle.cos() + lateral * angle.sin();
                    let (direction, axis) = if inner_scaffold {
                        let pitch = (-17. + 18. * phase.sin()).to_radians();
                        (
                            at_elevation(direction, pitch),
                            LimbPosition::SideShoot { run_m: 0., pitch },
                        )
                    } else if order == 0
                        && traits
                            .lateral_habit
                            .as_ref()
                            .is_some_and(|h| start.z <= h.low_limb_insertion_m)
                    {
                        (direction, LimbPosition::LowScaffold(0.))
                    } else {
                        let daughter = match position {
                            LimbPosition::SideShoot { .. } => position,
                            _ => LimbPosition::Crown,
                        };
                        (direction, daughter)
                    };
                    add(direction, bud_length, order + 1, axis);
                }
            }
            nodes[leader_index].last_bud_side = next_side;
        }
        let mut pruned = Vec::new();
        let mut remap = vec![0; nodes.len()];
        let mut next = Vec::with_capacity(nodes.len());
        for (i, mut n) in nodes.drain(..).enumerate() {
            if remove[i] {
                if record {
                    pruned.push([n.start, n.end]);
                }
            } else {
                remap[i] = next.len();
                n.parent = n.parent.map(|p| remap[p]);
                next.push(n);
            }
        }
        nodes = next;
        load(&mut nodes, traits, sag, year);
        if record {
            frames.push(frame(
                &nodes,
                probes,
                pruned,
                seed,
                traits,
                year,
                leaf_on.then_some(species),
            ));
        }
    }
    let children = children_of(&nodes);
    let segments = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| BranchSegment {
            id: i as u32,
            parent: n.parent.map(|p| p as u32),
            order: n.order,
            start: n.start,
            end: n.end,
            r_base: n.radius,
            r_tip: n.radius * 0.84,
            is_petiole: false,
            foliage_mass_kg: if years > 0
                && traits.visible_foliage(species, n, children[i].is_empty(), years)
                && (season != Season::Winter || species.keeps_winter_foliage())
            {
                0.025
            } else {
                0.
            },
        })
        .collect();
    let skeleton = BotanicalSkeleton {
        species,
        age: years as f32 / 60.,
        season,
        segments,
    };
    (skeleton, frames)
}

fn children_of(nodes: &[Shoot]) -> Vec<Vec<usize>> {
    let mut children = vec![Vec::new(); nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        if let Some(p) = n.parent {
            children[p].push(i);
        }
    }
    children
}

fn route(nodes: &mut [Shoot], children: &[Vec<usize>], dominance: f32, year: u8) {
    for i in (0..nodes.len()).rev() {
        if children[i].is_empty() {
            nodes[i].tips = 1;
        } else {
            nodes[i].light = children[i].iter().map(|&j| nodes[j].light).sum();
            nodes[i].tips = children[i].iter().map(|&j| nodes[j].tips).sum();
        }
    }
    // Finite annual root supply keeps shaded shoots competing as the canopy expands.
    nodes[0].energy = (nodes[0].light * 1.5).min(4. + year as f32 * 2.);
    for (i, kids) in children.iter().enumerate() {
        let weight = |j: usize| {
            let apical = if nodes[j].order == nodes[i].order {
                dominance
            } else {
                1.
            };
            nodes[j].light.powf(0.91) * apical
        };
        let weights: Vec<_> = kids.iter().map(|&j| weight(j)).collect();
        let sum = weights.iter().sum::<f32>().max(1e-9);
        for (&j, w) in kids.iter().zip(weights) {
            nodes[j].energy = nodes[i].energy * w / sum;
        }
    }
}

fn load(nodes: &mut [Shoot], traits: &Traits, sag: bool, year: u8) {
    let children = children_of(nodes);
    let mut forces = vec![Vec3::ZERO; nodes.len()];
    let mut moments = vec![Vec3::ZERO; nodes.len()];
    let mut gravity_moment = vec![Vec3::ZERO; nodes.len()];
    let mut reach = vec![0.; nodes.len()];
    let mut masses = vec![0.; nodes.len()];
    // Cantilever resultant force and moment about each segment base, SI units.
    for i in (0..nodes.len()).rev() {
        let n = &nodes[i];
        let d = n.end - n.start;
        let len = d.length();
        let leaf = if traits.foliage_bearing(n, children[i].is_empty(), year) {
            1.
        } else {
            0.
        };
        let wood_mass = traits.density_kg_m3 * PI * n.radius.powi(2) * len;
        let drag_pressure = 0.5 * 1.225 * 30_f32.powi(2);
        let area = 2. * n.radius * d.cross(Vec3::X).length();
        let wood_force = Vec3::X * drag_pressure * area - Vec3::Z * (9.81 * wood_mass);
        let leaf_force = leaf * (Vec3::X * drag_pressure * 0.014 - Vec3::Z * 9.81 * 0.025);
        let mut f = wood_force + leaf_force;
        let mut moment = (0.5 * d).cross(wood_force) + d.cross(leaf_force);
        let mut grav = (0.5 * d).cross(-Vec3::Z * (9.81 * wood_mass))
            + d.cross(-Vec3::Z * (9.81 * leaf * 0.025));
        let mut mass = wood_mass + leaf * 0.025;
        for &j in &children[i] {
            f += forces[j];
            moment += moments[j] + d.cross(forces[j]);
            grav += gravity_moment[j] + d.cross(-Vec3::Z * 9.81 * masses[j]);
            mass += masses[j];
        }
        forces[i] = f;
        moments[i] = moment;
        gravity_moment[i] = grav;
        masses[i] = mass;
        let torque = moment.cross(d.normalize()).length();
        nodes[i].torque = torque;
        let target_radius = (4. * torque / (PI * 11e6)).cbrt();
        let support = children[i]
            .iter()
            .map(|&j| nodes[j].radius.powi(2))
            .sum::<f32>()
            .sqrt();
        reach[i] = len + children[i].iter().map(|&j| reach[j]).fold(0., f32::max);
        let buckling = crate::buckling_radius(
            reach[i],
            4.05,
            traits.stiffness_gpa * 1e9,
            traits.density_kg_m3,
        );
        let n = &mut nodes[i];
        n.load.torque_radius_m = target_radius;
        n.load.support_radius_m = support;
        n.load.buckling_radius_m = buckling;
        let axis = d.normalize();
        n.load.gravity_moment_nm = grav.cross(axis).length();
        n.load.wind_moment_nm = (moment - grav).cross(axis).length();
        n.radius = n.load.size(n.radius, year);
    }
    if !sag {
        return;
    }
    let mut rotations = vec![Quat::IDENTITY; nodes.len()];
    for i in 0..nodes.len() {
        let Some(p) = nodes[i].parent else { continue };
        let start = nodes[p].end;
        let n = &mut nodes[i];
        let delta = n.end - n.start;
        let axis = gravity_moment[i];
        let rigidity = traits.stiffness_gpa * 1e9 * PI * n.radius.powi(4) / 4.;
        let angle = (0.10 * axis.length() * delta.length() / rigidity).min(0.004);
        let local = if axis.length_squared() > 1e-12 {
            Quat::from_axis_angle(axis.normalize(), angle)
        } else {
            Quat::IDENTITY
        };
        rotations[i] = rotations[p] * local;
        let mut bent = rotations[i] * delta;
        if start.z + bent.z < 0.04 {
            // Ground contact preserves branch length and stops further downward rotation.
            bent.z = (0.04 - start.z).clamp(-delta.length(), delta.length());
            let xy = bent.truncate().normalize_or_zero()
                * (delta.length_squared() - bent.z * bent.z).max(0.).sqrt();
            bent = xy.extend(bent.z);
        }
        n.start = start;
        n.end = start + bent;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beech_short_shoots_attach_to_interior_twigs_and_leave_wood_intact() {
        let species = SpeciesPreset::EuropeanBeech;
        let (summer, frames) = grow_tree(species, 42, 20, true, true, Season::Summer).unwrap();
        let (winter, _) = grow_tree(species, 42, 20, true, false, Season::Winter).unwrap();
        let frame = frames.last().unwrap();
        assert!(frame
            .beech_fans
            .iter()
            .zip(&frame.branches)
            .any(|(fan, row)| fan.is_some() && row[9] == 0.));
        let wood = &summer.mesh.primitives[0];
        let bare = &winter.mesh.primitives[0];
        assert_eq!(wood.indices, bare.indices);
        assert!(wood
            .vertices
            .iter()
            .map(|v| v.position)
            .eq(bare.vertices.iter().map(|v| v.position)));
        assert!(!winter.mesh.primitives.iter().any(|p| p.is_foliage));
        assert_eq!(summer.floating_leaves.floating_vertices, 0);
        let leaves = summer
            .mesh
            .primitives
            .iter()
            .find(|p| p.is_foliage)
            .unwrap();
        let mut cards = leaves.vertices.chunks_exact(5);
        for (i, fan) in frame.beech_fans.iter().enumerate() {
            let Some(fan) = fan else { continue };
            let segment = &summer.skeleton.segments[i];
            for (t, _, _) in fan.sprays() {
                let card = cards.next().unwrap();
                assert!(card.iter().all(|v| usize::from(v.joints[0]) == i));
                let base = (Vec3::from(card[1].position) + Vec3::from(card[2].position)) * 0.5;
                assert!(base.distance(segment.start.lerp(segment.end, t)) < 1e-5);
            }
        }
        // Each extension is rooted on the woody joint and every subsequent
        // card starts at a socket along that connected, textured branchlet.
        for route in &frame.beech_extensions {
            let mut first = true;
            route.cards(|host, socket, shoot| {
                let segment = &summer.skeleton.segments[host];
                if first {
                    assert!(socket.distance(segment.end) < 1e-5);
                    first = false;
                }
                let card = cards.next().unwrap();
                assert!(card.iter().all(|v| usize::from(v.joints[0]) == host));
                assert!(shoot.is_finite() && shoot.length() > 0.);
                let base = (Vec3::from(card[1].position) + Vec3::from(card[2].position)) * 0.5;
                assert!(base.distance(socket) < 1e-5);
            });
        }
        assert!(cards.next().is_none() && cards.remainder().is_empty());
    }

    #[test]
    fn recorded_leaf_tones_match_the_exported_card_colors() {
        let species = SpeciesPreset::parse("sugar_maple").unwrap();
        let palette = crate::canopy_color::palette(species, Season::Summer);
        let (tree, frames) = grow_tree(species, 42, 12, true, true, Season::Summer).unwrap();
        let tones = &frames.last().unwrap().foliage_tones;
        let leaves = tree.mesh.primitives.iter().find(|p| p.is_foliage).unwrap();
        let mut used = std::collections::HashSet::new();
        for vertex in &leaves.vertices {
            let tone = tones[usize::from(vertex.joints[0])];
            assert!(tone > 0);
            assert_eq!(vertex.color[..3], palette[usize::from(tone) - 1]);
            used.insert(tone);
        }
        assert!(used.len() > 2);
        let (_, dormant) = grow_tree(species, 42, 12, true, true, Season::Winter).unwrap();
        assert!(dormant
            .iter()
            .all(|f| f.foliage_tones.iter().all(|t| *t == 0)));
    }

    #[test]
    fn layered_presets_respect_height_and_winter_foliage() {
        for (species, evergreen) in [
            (SpeciesPreset::EuropeanLarch, false),
            (SpeciesPreset::SouthernMagnolia, true),
        ] {
            let mut params = crate::TreeParams::preset(species, 42);
            params.age = 0.2;
            params.height_m = Some(5.);
            params.season = Season::Winter;
            let tree = generate_preset(&params);
            let segments = &tree.skeleton.segments;
            let height = segments.iter().map(|s| s.end.z).fold(0., f32::max);
            assert!((height - 5.).abs() < 1e-4);
            assert_eq!(segments.iter().any(|s| s.foliage_mass_kg > 0.), evergreen);
            assert_eq!(tree.mesh.primitives.len(), if evergreen { 2 } else { 1 });
        }
    }

    #[test]
    fn forks_spend_one_extension_and_juvenile_beech_favors_its_trunk() {
        let beech = Traits::preset(SpeciesPreset::EuropeanBeech).unwrap();
        let budget = 0.7;
        assert_eq!(beech.shoot_lengths(budget, 0, 3, 0), (budget, 0.));
        for buds in [1, 4] {
            let (leader, lateral) = beech.shoot_lengths(budget, 0, 3, buds);
            assert!(lateral > 0.);
            assert!((leader + lateral * buds as f32 - budget).abs() < 1e-6);
            let mature = beech.shoot_lengths(budget, 0, 60, buds);
            assert!(leader > mature.0);
            assert_eq!(beech.shoot_lengths(budget, 1, 3, buds), mature);
        }
    }

    #[test]
    fn radius_records_binding_constraint_and_remembers_retained_wood() {
        let mut load = JointLoad::default();
        let mut radius = 0.004;
        for (year, driver, expected) in [
            (1, RadiusDriver::Torque, 0.01),
            (2, RadiusDriver::ChildSupport, 0.02),
            (3, RadiusDriver::Buckling, 0.03),
        ] {
            match driver {
                RadiusDriver::Torque => load.torque_radius_m = expected,
                RadiusDriver::ChildSupport => load.support_radius_m = expected,
                _ => load.buckling_radius_m = expected,
            }
            radius = load.size(radius, year);
            assert_eq!(
                (radius, load.driver, load.set_by, load.set_year),
                (expected, driver, driver, year)
            );
        }
        load.buckling_radius_m = 0.;
        assert_eq!(load.size(radius, 4), radius);
        assert_eq!(
            (load.driver, load.set_by, load.set_year),
            (RadiusDriver::Retained, RadiusDriver::Buckling, 3)
        );
    }

    #[test]
    fn light_aggregates_and_energy_is_conserved_at_a_fork() {
        let mut nodes = vec![
            Shoot::new(None, 0, Vec3::ZERO, Vec3::Z, 0),
            Shoot::new(Some(0), 0, Vec3::Z, Vec3::Z, 1),
            Shoot::new(Some(0), 1, Vec3::Z, Vec3::X, 1),
        ];
        nodes[1].light = 0.25;
        nodes[2].light = 1.;
        let children = children_of(&nodes);
        route(&mut nodes, &children, 1.1, 2);
        assert_eq!(nodes[0].light, 1.25);
        assert!((nodes[0].energy - nodes[1].energy - nodes[2].energy).abs() < 1e-6);
        assert!(nodes[2].energy > nodes[1].energy);
    }

    #[test]
    fn recorded_growth_matches_independent_simulation_and_rooted_mesh() {
        let species = SpeciesPreset::EuropeanBeech;
        let (_, history) = grow_tree(species, 42, 18, true, true, Season::Summer).unwrap();
        let (tree, frames) = grow_tree(species, 42, 12, true, true, Season::Summer).unwrap();
        assert_eq!(frames.len(), 13);
        assert_eq!(frames[0].branches.len(), 1);
        assert_eq!(frames[12].branches, history[12].branches);
        assert_eq!(frames[12].probes.len(), 5);
        assert!(frames[12].probes.iter().all(|p| p.cells.len() == 26));
        assert!(frames[12].branches[0][4] > frames[0].branches[0][4]);
        assert!(tree.wood_manifold.is_watertight());
        let segments = &tree.skeleton.segments;
        for (i, s) in segments.iter().enumerate() {
            assert!(s.end.is_finite() && s.end.z > 0.);
            if let Some(p) = s.parent {
                assert!((p as usize) < i);
                assert_eq!(s.start, segments[p as usize].end);
            } else {
                assert_eq!(s.start, Vec3::ZERO);
            }
        }
        let (rigid, empty) = grow_tree(species, 42, 12, false, false, Season::Summer).unwrap();
        assert!(empty.is_empty());
        assert_ne!(tree.mesh.geometry_hash(), rigid.mesh.geometry_hash());
    }
}
