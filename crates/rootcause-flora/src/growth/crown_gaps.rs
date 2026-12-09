//! Reconstruct lateral, leaf-bearing branchlet systems in the open-grown beech.
//! Target sites are bounded by this tree's spread and by reach from living wood.
use glam::{Vec2, Vec3};
use rootcause_core::DeterministicRng;
use serde::{ser::SerializeSeq, Serializer};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub(super) struct Extension {
    host: usize,
    root: Vec3,
    target: Vec3,
    curl: f32,
    stem_bend: f32,
}

const MAX_PATH: f32 = 5.6;
const SOCKET: f32 = 0.72;
pub(super) const WIDTH: f32 = 0.85;

impl Extension {
    /// The next base sits on the visible, curved stem in the planar texture.
    pub(super) fn cards(self, mut emit: impl FnMut(usize, Vec3, Vec3)) {
        let span = self.target - self.root;
        let normal = Vec3::new(-span.y, span.x, 0.).normalize_or_zero();
        let steps = (span.length() / 0.76).ceil().max(1.) as usize;
        let mut base = self.root;
        for step in 1..=steps {
            let t = step as f32 / steps as f32;
            let bow = 4. * t * (1. - t);
            let waypoint = self.root + span * t + bow * (normal * self.curl + Vec3::Z * 0.15);
            let shoot = (waypoint - base) / SOCKET;
            let right = shoot.cross(Vec3::Z).normalize_or_zero();
            let socket = |t: f32| {
                base + shoot * t
                    + right
                        * (WIDTH
                            * shoot.length()
                            * self.stem_bend
                            * (t * std::f32::consts::PI).sin())
            };
            emit(self.host, base, shoot);
            // Alternate side shoots and fan out at the end of the extension.
            let sign = if step % 2 == 0 { 1. } else { -1. };
            let side =
                (shoot.normalize_or_zero() * 0.34 + sign * right + Vec3::Z * (0.12 + self.curl))
                    .normalize_or_zero();
            emit(self.host, socket(0.48), side * shoot.length() * 0.83);
            if step == steps {
                let other = (shoot.normalize_or_zero() * 0.43 - sign * right + Vec3::Z * 0.23)
                    .normalize_or_zero();
                emit(self.host, socket(0.67), other * shoot.length() * 0.78);
            }
            base = socket(SOCKET);
        }
    }
}

/// Keep only the routes in timeline memory. Expand the selected year for the viewer.
pub(super) fn serialize_cards<S: Serializer>(
    routes: &[Extension],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let mut seq = serializer.serialize_seq(None)?;
    for route in routes {
        let mut result = Ok(());
        route.cards(|host, p, d| {
            if result.is_ok() {
                result = seq.serialize_element(&(host, p, d));
            }
        });
        result?;
    }
    seq.end()
}

/// Leaf-bearing volumes in coordinates normalized to the living crown.
struct Lobe {
    centre: Vec3,
    axis: Vec2,
    radii: Vec3,
}

impl Lobe {
    fn contains(&self, point: Vec3) -> bool {
        let d = point - self.centre;
        let xy = d.truncate();
        let local = Vec3::new(xy.dot(self.axis), xy.perp_dot(self.axis), d.z);
        (local / self.radii).length_squared() <= 1.
    }
}

fn crown_lobes(hosts: &[Vec3], phase: f32, rng: &mut DeterministicRng) -> Vec<Lobe> {
    // An off-centre crest and four uneven shoulders. Move each volume toward
    // a living axis so its position also follows the individual scaffold.
    let mut lobes = Vec::with_capacity(5);
    for (bearing, reach, height, radii) in [
        (0.35, 0.23, 0.68, Vec3::new(0.45, 0.40, 0.32)),
        (0.00, 0.57, 0.40, Vec3::new(0.47, 0.49, 0.31)),
        (1.60, 0.55, 0.53, Vec3::new(0.43, 0.51, 0.34)),
        (3.38, 0.52, 0.43, Vec3::new(0.51, 0.49, 0.38)),
        (4.88, 0.61, 0.31, Vec3::new(0.45, 0.45, 0.30)),
    ] {
        let angle = phase + bearing + rng.range_f32(-0.12, 0.12);
        let axis = Vec2::from_angle(angle);
        let aim = (axis * reach).extend(height);
        let host = hosts
            .iter()
            .min_by(|a, b| a.distance_squared(aim).total_cmp(&b.distance_squared(aim)))
            .expect("occupied crown");
        lobes.push(Lobe {
            centre: aim.lerp(*host, 0.30),
            axis,
            radii,
        });
    }
    lobes
}

pub(super) fn extensions(hosts: impl Iterator<Item = (usize, Vec3)>, seed: u64) -> Vec<Extension> {
    // Pool neighboring woody axes, choosing the one nearest each cell centre.
    // Ordered traversal makes equidistant hosts reproducible across runtimes.
    let mut cells = BTreeMap::<[i32; 3], (usize, Vec3, f32)>::new();
    let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for (id, point) in hosts {
        lo = lo.min(point);
        hi = hi.max(point);
        let cell = (point / 0.75).floor();
        let d = point.distance_squared((cell + Vec3::splat(0.5)) * 0.75);
        let entry = cells
            .entry(cell.as_ivec3().to_array())
            .or_insert((id, point, d));
        if d < entry.2 {
            *entry = (id, point, d);
        }
    }
    if cells.len() < 12 {
        return Vec::new();
    }
    let span = hi - lo;
    let radius = 0.25 * (span.x + span.y);
    if radius < 1.75 || span.z < 2. {
        return Vec::new();
    }
    let hosts: Vec<_> = cells.into_values().collect();
    let centre = (hi + lo) * 0.5;
    let radii = (span.truncate() * 0.49).max(Vec2::splat(0.375));
    let normalized =
        |point: Vec3| ((point - centre).truncate() / radii).extend((point.z - lo.z) / span.z);
    let max_path = (radius * 0.56).min(MAX_PATH);
    let mut rng = DeterministicRng::new(seed ^ 0xc812_3d57);
    let phase = rng.range_f32(0., std::f32::consts::TAU);
    let anchors: Vec<_> = hosts
        .iter()
        .map(|&(_, point, _)| normalized(point))
        .collect();
    let lobes = crown_lobes(&anchors, phase, &mut DeterministicRng::new(seed ^ 0x9386));
    let stem_bend = super::beech_foliage::texture_stem_bend(seed);
    let mut out = Vec::new();
    const GRID: Vec3 = Vec3::new(0.72, 0.72, 1.20);
    let grid_lo = (lo / GRID).floor().as_ivec3();
    let grid_hi = (hi / GRID).ceil().as_ivec3();
    for z in grid_lo.z..=grid_hi.z {
        for y in grid_lo.y..=grid_hi.y {
            for x in grid_lo.x..=grid_hi.x {
                let jitter = Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32());
                let target = (Vec3::new(x as f32, y as f32, z as f32) + jitter) * GRID;
                let point = normalized(target);
                if !lobes.iter().any(|lobe| lobe.contains(point)) {
                    continue;
                }
                let mut best = None;
                let mut cost = max_path * max_path;
                for &(id, p, _) in &hosts {
                    let d = target - p;
                    // Favour lateral extension to available light at a similar height.
                    let d2 = d.length_squared() + 1.8 * d.z * d.z;
                    if d2 < cost {
                        best = Some((id, p));
                        cost = d2;
                    }
                }
                let Some((host, root)) = best else { continue };
                if root.distance_squared(target) < 0.9 * 0.9
                    || (root - target).truncate().length_squared() < 0.12
                {
                    continue;
                }
                out.push(Extension {
                    host,
                    root,
                    target,
                    curl: rng.range_f32(-0.30, 0.30),
                    stem_bend,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lateral_sprays_reach_between_existing_scaffolds() {
        let mut hosts = Vec::new();
        for z in [2., 3., 4.] {
            for d in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y] {
                for i in 1..=12 {
                    hosts.push(d * (0.45 * i as f32) + Vec3::Z * z);
                }
            }
        }
        let plan = extensions(hosts.iter().copied().enumerate(), 42);
        let mut quadrants = [false; 4];
        for route in plan {
            assert_eq!(route.root, hosts[route.host]);
            assert!(route.root.distance(route.target) <= MAX_PATH);
            let p = route.target;
            if p.x.abs().min(p.y.abs()) > 1.45 {
                quadrants[usize::from(p.x > 0.) + 2 * usize::from(p.y > 0.)] = true;
            }
        }
        assert!(quadrants.into_iter().all(|filled| filled));
    }
}
