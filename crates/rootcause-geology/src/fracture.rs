//! Finite elliptical joint-set fracture networks (`loverocks/engine/src/field.rs`):
//! - 1..=3 chronological joint families (primary tectonic, conjugate cross, stress-relief)
//! - Chronological T-junction termination: younger joints terminate strictly against older
//!   joint planes rather than forming unrealistic X-crossings
//! - Open frost-widened carving grooves (with iron-tinged rinds & dark seep) vs. closed
//!   healed quartz veins (hairline mineral traces)

use crate::strata::{RockPreset, StrataConfig};
use glam::Vec3;
use rootcause_core::DeterministicRng;
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JointKind {
    /// Frost-widened open fracture that physically carves into the SDF mesh.
    Open,
    /// Healed mineral / quartz vein that leaves a hairline trace without carving deep gaps.
    ClosedVein,
}

/// One finite elliptical fracture plane clipped against older joint planes (T-terminations).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EllipticalJoint {
    pub family: usize,
    pub age_rank: usize,
    pub kind: JointKind,
    pub center: [f32; 3],
    pub normal: [f32; 3],
    pub axis_u: [f32; 3],
    pub axis_v: [f32; 3],
    pub semi_a: f32,
    pub semi_b: f32,
    pub aperture_m: f32,
    pub depth_m: f32,
    /// Older joint half-spaces `(origin, inward_normal)` against which this younger joint terminates.
    pub t_clip_planes: Vec<([f32; 3], [f32; 3])>,
}

/// Collection of chronologically ordered elliptical joints with T-termination telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JointNetwork {
    pub joints: Vec<EllipticalJoint>,
    pub family_count: usize,
    pub open_count: usize,
    pub closed_vein_count: usize,
    pub t_termination_count: usize,
}

/// Evaluation of the fracture network at a canonical 3D point `p`.
#[derive(Debug, Clone, Copy, Default)]
pub struct FractureSample {
    /// Positive carve depth in meters to add to the rock SDF (`sdf + carve_m`).
    pub carve_m: f32,
    /// Proximity `[0..1]` to an open fracture mouth (drives iron-tinged rind & dark seep).
    pub open_rind: f32,
    /// Proximity `[0..1]` to a healed closed quartz vein (drives bright mineral hairline).
    pub quartz_vein: f32,
    /// True if `p` lies inside a freshly fractured face (suppresses moss colonization).
    pub is_fresh_face: bool,
}

impl JointNetwork {
    /// Generate a chronological multi-family elliptical joint network scaled to `radius_m`.
    pub fn generate(
        radius_m: f32,
        family_count: usize,
        strata: &StrataConfig,
        preset: RockPreset,
        seed: u64,
    ) -> Self {
        let fam_count = family_count.clamp(0, 3);
        let mut rng = DeterministicRng::new(seed ^ 0xF4AC_704E);

        let bed_n = strata.bedding_normal();
        let strike = strata.strike_dir();
        let dip_dir = bed_n.cross(strike).normalize_or_zero();

        // 3 orthogonal/conjugate geological joint family normals
        let family_normals = [
            // Family 0 (oldest): steep tectonic joint perpendicular to strike
            (dip_dir * 0.92 + Vec3::Z * 0.35).normalize_or_zero(),
            // Family 1 (intermediate): conjugate cross-joint roughly along strike
            (strike * 0.90 + bed_n * 0.42).normalize_or_zero(),
            // Family 2 (youngest): stress-relief sheeting / exfoliation sub-parallel to bedding
            (bed_n * 0.88 - dip_dir * 0.46).normalize_or_zero(),
        ];

        let mut joints: Vec<EllipticalJoint> = Vec::new();
        let mut open_count = 0usize;
        let mut closed_vein_count = 0usize;
        let mut t_termination_count = 0usize;

        for fam in 0..fam_count {
            let base_n = family_normals[fam];
            let joints_in_fam = match preset {
                RockPreset::Basalt => 2, // columnar joints already carved by Voronoi prism field
                RockPreset::Granite => 3 + usize::from(fam == 0),
                _ => 3 + usize::from(fam < 2),
            };

            for j_idx in 0..joints_in_fam {
                // Slight geological orientation scatter within each joint family (±9°)
                let jitter = Vec3::new(
                    rng.range_f32(-0.15, 0.15),
                    rng.range_f32(-0.15, 0.15),
                    rng.range_f32(-0.15, 0.15),
                );
                let n = (base_n + jitter).normalize_or_zero();
                let up_ref = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
                let u = n.cross(up_ref).normalize_or_zero();
                let v = n.cross(u).normalize_or_zero();
                let rot = rng.range_f32(0.0, TAU);
                let axis_u = (u * rot.cos() + v * rot.sin()).normalize_or_zero();
                let axis_v = n.cross(axis_u).normalize_or_zero();

                // Center inside the rock volume
                let center = Vec3::new(
                    rng.range_f32(-0.62, 0.62) * radius_m,
                    rng.range_f32(-0.62, 0.62) * radius_m,
                    rng.range_f32(-0.45, 0.55) * radius_m,
                );

                // Older joints are larger & more persistent; younger cross-joints are shorter
                let age_scale = match fam {
                    0 => rng.range_f32(0.75, 1.15),
                    1 => rng.range_f32(0.55, 0.92),
                    _ => rng.range_f32(0.42, 0.78),
                };
                let semi_a = radius_m * age_scale;
                let semi_b = semi_a * rng.range_f32(0.48, 0.82);

                // Mix of open frost-widened fractures and healed closed quartz veins
                let kind = if (fam == 2 && j_idx % 2 == 1) || (fam == 1 && j_idx == joints_in_fam - 1)
                {
                    closed_vein_count += 1;
                    JointKind::ClosedVein
                } else {
                    open_count += 1;
                    JointKind::Open
                };

                let aperture_m = match kind {
                    JointKind::Open => radius_m * rng.range_f32(0.022, 0.042),
                    JointKind::ClosedVein => radius_m * 0.012,
                };
                let depth_m = match kind {
                    JointKind::Open => radius_m * rng.range_f32(0.055, 0.115),
                    JointKind::ClosedVein => 0.0,
                };

                // Chronological T-junction termination: clip this younger joint against all
                // older-family open joints so it stops strictly on the side containing `center`.
                let mut t_clip_planes = Vec::new();
                for older in &joints {
                    if older.family < fam && older.kind == JointKind::Open {
                        let oc = Vec3::from_array(older.center);
                        let on = Vec3::from_array(older.normal);
                        let signed = (center - oc).dot(on);
                        // Only terminate if the older plane actually cuts near this joint's footprint
                        if signed.abs() < semi_a * 0.95 {
                            let inward = if signed >= 0.0 { on } else { -on };
                            t_clip_planes.push((older.center, inward.to_array()));
                            t_termination_count += 1;
                        }
                    }
                }

                joints.push(EllipticalJoint {
                    family: fam,
                    age_rank: joints.len(),
                    kind,
                    center: center.to_array(),
                    normal: n.to_array(),
                    axis_u: axis_u.to_array(),
                    axis_v: axis_v.to_array(),
                    semi_a,
                    semi_b,
                    aperture_m,
                    depth_m,
                    t_clip_planes,
                });
            }
        }

        Self {
            joints,
            family_count: fam_count,
            open_count,
            closed_vein_count,
            t_termination_count,
        }
    }

    /// Evaluate the combined fracture carving & mineral rind/vein fields at point `p`.
    pub fn eval(&self, p: Vec3) -> FractureSample {
        let mut out = FractureSample::default();
        for j in &self.joints {
            let c = Vec3::from_array(j.center);
            let n = Vec3::from_array(j.normal);
            let rel = p - c;
            let d_plane = rel.dot(n).abs();

            // Quick slab reject
            let rind_band = j.aperture_m * 3.8;
            if d_plane > rind_band {
                continue;
            }

            // Elliptical disk footprint check
            let u = rel.dot(Vec3::from_array(j.axis_u)) / j.semi_a.max(1e-3);
            let v = rel.dot(Vec3::from_array(j.axis_v)) / j.semi_b.max(1e-3);
            let r2 = u * u + v * v;
            if r2 >= 1.0 {
                continue;
            }
            let mut mask = (1.0 - r2).powf(0.65);

            // Chronological T-junction clipping against older fracture planes
            let mut clipped = false;
            for &(orig, inward) in &j.t_clip_planes {
                let sd = (p - Vec3::from_array(orig)).dot(Vec3::from_array(inward));
                if sd <= 0.0 {
                    clipped = true;
                    break;
                }
                // Crisp smooth taper right at the T-intersection seam
                let fade = (sd / (j.aperture_m * 1.5).max(1e-3)).clamp(0.0, 1.0);
                mask *= fade;
            }
            if clipped || mask <= 1e-4 {
                continue;
            }

            match j.kind {
                JointKind::Open => {
                    // Frost-widened V-groove carved into the rock SDF
                    if d_plane < j.aperture_m {
                        let t = 1.0 - d_plane / j.aperture_m;
                        let groove = t * t * (3.0 - 2.0 * t) * j.depth_m * mask;
                        out.carve_m = out.carve_m.max(groove);
                        if t > 0.35 && mask > 0.25 {
                            out.is_fresh_face = true;
                        }
                    }
                    let rind = (1.0 - d_plane / rind_band).clamp(0.0, 1.0) * mask;
                    out.open_rind = out.open_rind.max(rind);
                }
                JointKind::ClosedVein => {
                    let vein = (1.0 - d_plane / (j.aperture_m * 1.35)).clamp(0.0, 1.0) * mask;
                    out.quartz_vein = out.quartz_vein.max(vein);
                }
            }
        }
        out
    }
}
