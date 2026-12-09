use super::{Probe, Shoot};
use glam::{IVec3, Vec3};
use std::collections::HashMap;

const VOXEL: f32 = 0.125;

pub(super) struct ShadeGrid(HashMap<IVec3, f32>);

impl ShadeGrid {
    pub fn build(nodes: &[Shoot], children: &[Vec<usize>]) -> Self {
        let mut grid = Self(HashMap::new());
        for (i, n) in nodes.iter().enumerate() {
            let steps = (n.end.distance(n.start) / VOXEL).ceil().max(1.) as usize;
            let mut previous = None;
            for s in 0..=steps {
                let cell = Self::cell(n.start.lerp(n.end, s as f32 / steps as f32));
                if previous != Some(cell) {
                    grid.cast(cell, 4, (n.radius / VOXEL).clamp(0.09, 1.));
                    previous = Some(cell);
                }
            }
            if children[i].is_empty() {
                grid.cast(Self::cell(n.end), 12, 1.4);
            }
        }
        grid
    }

    fn cell(point: Vec3) -> IVec3 {
        (point / VOXEL).floor().as_ivec3()
    }

    fn cast(&mut self, origin: IVec3, depth: i32, density: f32) {
        for dz in 1..=depth {
            let radius = (dz + 1) / 5;
            for x in -radius..=radius {
                for y in -radius..=radius {
                    if x * x + y * y > radius * radius {
                        continue;
                    }
                    let cell = origin + IVec3::new(x, y, -dz);
                    if cell.z >= 0 {
                        *self.0.entry(cell).or_default() +=
                            density / (1. + 0.18 * dz as f32 + (x * x + y * y) as f32);
                    }
                }
            }
        }
    }

    pub fn sample(&self, n: &Shoot, capture: bool) -> (f32, Vec3, Option<Probe>) {
        let origin = Self::cell(n.end);
        let axial = (n.end - n.start).normalize();
        let mut sky = Vec3::Z;
        let mut best = f32::NEG_INFINITY;
        let mut cells = Vec::new();
        for z in -1..=1 {
            for y in -1..=1 {
                for x in -1..=1 {
                    let offset = IVec3::new(x, y, z);
                    if offset == IVec3::ZERO {
                        continue;
                    }
                    let cell = origin + offset;
                    let dir = offset.as_vec3().normalize();
                    let shade = self.0.get(&cell).copied().unwrap_or_default();
                    let far = self.0.get(&(cell + offset)).copied().unwrap_or_default();
                    // Upward sky exposure and shoot persistence resolve similarly lit paths.
                    let score =
                        1. / (1. + 0.7 * shade + 0.3 * far) + 0.035 * dir.z + 0.06 * dir.dot(axial);
                    if cell.z >= 0 && score > best {
                        best = score;
                        sky = dir;
                    }
                    if capture {
                        let c = (cell.as_vec3() + Vec3::splat(0.5)) * VOXEL;
                        cells.push([c.x, c.y, c.z, shade]);
                    }
                }
            }
        }
        let light = 1. / (1. + self.0.get(&origin).copied().unwrap_or_default());
        (
            light,
            sky,
            capture.then_some(Probe {
                origin: n.end,
                direction: sky,
                cells,
            }),
        )
    }
}
