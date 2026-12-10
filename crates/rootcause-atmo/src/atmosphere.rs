//! Physically based sky and aerial perspective after Hillaire 2020, "A Scalable and Production
//! Ready Sky and Atmosphere Rendering Technique".
//!
//! Units are kilometres; positions are planet-centred with Z up. The sun has unit illuminance
//! (`E_sun = 1`), so every radiance returned here is relative to it, and `WorldWeather` applies
//! exposure and tonemapping only at its output.
//!
//! Lookup tables, all built on the CPU in milliseconds and identical on native and WASM:
//! - transmittance `256×64` (Bruneton `(r, μ)` parameterisation),
//! - multiple scattering `32×32` (second order, infinite-series closed form),
//! - sky view `192×108` per sun direction, at a fixed viewer altitude.
//!
//! Aerial perspective is integrated per ray (`SkyState::aerial_perspective`) instead of the
//! froxel volume a GPU would use; on the CPU a short march over the LUTs is cheaper than a 3D grid.

use glam::Vec3;
use std::f32::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

pub const EARTH_RADIUS_KM: f32 = 6360.0;
pub const ATMOSPHERE_TOP_KM: f32 = 6460.0;
/// Viewer altitude used for the sky-view LUT and the default camera.
pub const VIEW_ALTITUDE_KM: f32 = 0.2;
/// Angular radius of the solar disk (0.2678°).
pub const SUN_ANGULAR_RADIUS: f32 = 0.004_675;

const TRANS_W: usize = 256;
const TRANS_H: usize = 64;
const MS_RES: usize = 32;
const SKY_W: usize = 192;
const SKY_H: usize = 108;
const FOG_RING: usize = 64;
/// Depth of near-ground air whose colour stands in for distance fog. Short enough that at dusk
/// it sits in the Earth's shadow, unlike the horizon glow from air hundreds of km away.
pub const FOG_REFERENCE_KM: f32 = 20.0;

/// Physical description of the atmosphere (Earth by default). Coefficients are per kilometre.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtmosphereParams {
    pub bottom_km: f32,
    pub top_km: f32,
    pub rayleigh_scattering: Vec3,
    pub rayleigh_scale_height_km: f32,
    pub mie_scattering: f32,
    pub mie_absorption: f32,
    pub mie_scale_height_km: f32,
    pub mie_g: f32,
    pub ozone_absorption: Vec3,
    pub ozone_center_km: f32,
    pub ozone_half_width_km: f32,
    pub ground_albedo: f32,
}

impl AtmosphereParams {
    /// Earth atmosphere with Mie (aerosol) density scaled by `haze` (`1.0` = standard clear day).
    pub fn earth(haze: f32) -> Self {
        let haze = haze.clamp(0.1, 12.0);
        Self {
            bottom_km: EARTH_RADIUS_KM,
            top_km: ATMOSPHERE_TOP_KM,
            rayleigh_scattering: Vec3::new(5.802e-3, 13.558e-3, 33.1e-3),
            rayleigh_scale_height_km: 8.0,
            mie_scattering: 3.996e-3 * haze,
            mie_absorption: 0.444e-3 * haze,
            mie_scale_height_km: 1.2,
            mie_g: 0.8,
            // Ozone (Chappuis band) averaged over the display primaries rather than sampled at
            // 680/550/440 nm: the band peaks near 600 nm, inside the red primary, so red
            // absorbs more than green. This is what turns the twilight zenith blue instead of
            // the magenta a 680 nm red sample gives.
            ozone_absorption: Vec3::new(2.6e-3, 1.881e-3, 0.12e-3),
            ozone_center_km: 25.0,
            ozone_half_width_km: 15.0,
            ground_albedo: 0.3,
        }
    }
}

struct Medium {
    scat_r: Vec3,
    scat_m: f32,
    ext: Vec3,
}

impl AtmosphereParams {
    #[inline]
    fn medium(&self, h_km: f32) -> Medium {
        let h = h_km.max(0.0);
        let rd = (-h / self.rayleigh_scale_height_km).exp();
        let md = (-h / self.mie_scale_height_km).exp();
        let od = (1.0 - (h - self.ozone_center_km).abs() / self.ozone_half_width_km).max(0.0);
        let scat_r = self.rayleigh_scattering * rd;
        let scat_m = self.mie_scattering * md;
        let ext = scat_r
            + Vec3::splat((self.mie_scattering + self.mie_absorption) * md)
            + self.ozone_absorption * od;
        Medium { scat_r, scat_m, ext }
    }
}

#[inline]
pub(crate) fn rayleigh_phase(cos_t: f32) -> f32 {
    3.0 / (16.0 * PI) * (1.0 + cos_t * cos_t)
}

/// Cornette–Shanks Mie phase function.
#[inline]
pub(crate) fn mie_phase(cos_t: f32, g: f32) -> f32 {
    let g2 = g * g;
    let k = 3.0 / (8.0 * PI) * (1.0 - g2) / (2.0 + g2);
    k * (1.0 + cos_t * cos_t) / (1.0 + g2 - 2.0 * g * cos_t).max(1e-6).powf(1.5)
}

/// Henyey–Greenstein phase function, normalised over the sphere.
#[inline]
pub fn henyey_greenstein(cos_t: f32, g: f32) -> f32 {
    let g2 = g * g;
    (1.0 - g2) / (4.0 * PI * (1.0 + g2 - 2.0 * g * cos_t).max(1e-6).powf(1.5))
}

/// Ray / origin-centred sphere intersection in `f64` (planet-scale radii lose too much in `f32`).
/// Returns the two signed distances `(near, far)`.
#[inline]
pub(crate) fn ray_sphere(ro: Vec3, rd: Vec3, radius: f32) -> Option<(f32, f32)> {
    let (ox, oy, oz) = (ro.x as f64, ro.y as f64, ro.z as f64);
    let (dx, dy, dz) = (rd.x as f64, rd.y as f64, rd.z as f64);
    let r = radius as f64;
    let b = ox * dx + oy * dy + oz * dz;
    let len = (ox * ox + oy * oy + oz * oz).sqrt();
    let c = (len - r) * (len + r);
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let s = disc.sqrt();
    Some(((-b - s) as f32, (-b + s) as f32))
}

/// Bilinear sample of a row-major `w × h` grid at texel-centre coordinates `(u, v) ∈ [0,1]²`.
#[inline]
fn sample_grid(data: &[Vec3], w: usize, h: usize, u: f32, v: f32, wrap_u: bool) -> Vec3 {
    let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let (x0, x1, tx) = if wrap_u {
        let fx = u * w as f32 - 0.5;
        let fl = fx.floor();
        let x0 = (fl as i64).rem_euclid(w as i64) as usize;
        (x0, (x0 + 1) % w, fx - fl)
    } else {
        let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
        let x0 = (fx.floor() as usize).min(w - 1);
        (x0, (x0 + 1).min(w - 1), fx - fx.floor())
    };
    let y0 = (fy.floor() as usize).min(h - 1);
    let y1 = (y0 + 1).min(h - 1);
    let ty = fy - fy.floor();
    let a = data[y0 * w + x0].lerp(data[y0 * w + x1], tx);
    let b = data[y1 * w + x0].lerp(data[y1 * w + x1], tx);
    a.lerp(b, ty)
}

/// Sky-independent LUTs (transmittance + multiple scattering) for one set of `AtmosphereParams`.
pub struct BaseLuts {
    pub params: AtmosphereParams,
    transmittance: Vec<Vec3>,
    multiscatter: Vec<Vec3>,
}

impl BaseLuts {
    pub fn build(params: AtmosphereParams) -> Self {
        let mut luts = Self {
            params,
            transmittance: vec![Vec3::ONE; TRANS_W * TRANS_H],
            multiscatter: vec![Vec3::ZERO; MS_RES * MS_RES],
        };
        luts.build_transmittance();
        luts.build_multiscatter();
        luts
    }

    fn trans_uv_to_rmu(&self, u: f32, v: f32) -> (f32, f32) {
        let (bot, top) = (self.params.bottom_km as f64, self.params.top_km as f64);
        let hh = (top * top - bot * bot).sqrt();
        let rho = hh * v as f64;
        let r = (rho * rho + bot * bot).sqrt();
        let d_min = top - r;
        let d_max = rho + hh;
        let d = d_min + u as f64 * (d_max - d_min);
        let mu = if d <= 0.0 {
            1.0
        } else {
            ((hh * hh - rho * rho - d * d) / (2.0 * r * d)).clamp(-1.0, 1.0)
        };
        (r as f32, mu as f32)
    }

    fn trans_rmu_to_uv(&self, r: f32, mu: f32) -> (f32, f32) {
        let (bot, top) = (self.params.bottom_km as f64, self.params.top_km as f64);
        let (r, mu) = (r as f64, mu as f64);
        let hh = (top * top - bot * bot).sqrt();
        let rho = ((r - bot) * (r + bot)).max(0.0).sqrt();
        let disc = r * r * (mu * mu - 1.0) + top * top;
        let d = (-r * mu + disc.max(0.0).sqrt()).max(0.0);
        let d_min = top - r;
        let d_max = rho + hh;
        let u = ((d - d_min) / (d_max - d_min).max(1e-9)) as f32;
        let v = (rho / hh) as f32;
        (u.clamp(0.0, 1.0), v.clamp(0.0, 1.0))
    }

    fn build_transmittance(&mut self) {
        const STEPS: usize = 40;
        for j in 0..TRANS_H {
            for i in 0..TRANS_W {
                let u = (i as f32 + 0.5) / TRANS_W as f32;
                let v = (j as f32 + 0.5) / TRANS_H as f32;
                let (r, mu) = self.trans_uv_to_rmu(u, v);
                let ro = Vec3::new(0.0, 0.0, r);
                let rd = Vec3::new((1.0 - mu * mu).max(0.0).sqrt(), 0.0, mu);
                let t_max = ray_sphere(ro, rd, self.params.top_km).map(|(_, f)| f).unwrap_or(0.0).max(0.0);
                let dt = t_max / STEPS as f32;
                let mut tau = Vec3::ZERO;
                for s in 0..STEPS {
                    let t = (s as f32 + 0.5) * dt;
                    let h = (ro + rd * t).length() - self.params.bottom_km;
                    tau += self.params.medium(h).ext * dt;
                }
                self.transmittance[j * TRANS_W + i] = (-tau).exp();
            }
        }
    }

    /// Transmittance from radius `r` along a ray with zenith cosine `mu` to the top of the
    /// atmosphere, ignoring the planet. Use `sun_transmittance` for light that the planet can block.
    #[inline]
    pub fn transmittance(&self, r: f32, mu: f32) -> Vec3 {
        let (u, v) = self.trans_rmu_to_uv(r, mu);
        sample_grid(&self.transmittance, TRANS_W, TRANS_H, u, v, false)
    }

    /// Sunlight transmittance at radius `r` for a sun with zenith cosine `mu_s`, including the
    /// planet's shadow, softened across the solar disk.
    #[inline]
    pub fn sun_transmittance(&self, r: f32, mu_s: f32) -> Vec3 {
        let sin_h = (self.params.bottom_km / r.max(self.params.bottom_km)).min(1.0);
        let mu_horizon = -(1.0 - sin_h * sin_h).max(0.0).sqrt();
        let elev = mu_s.clamp(-1.0, 1.0).asin();
        let horizon_elev = mu_horizon.asin();
        let vis = ((elev - horizon_elev) / (2.0 * SUN_ANGULAR_RADIUS) + 0.5).clamp(0.0, 1.0);
        if vis <= 0.0 {
            return Vec3::ZERO;
        }
        self.transmittance(r, mu_s.max(mu_horizon + 1e-4)) * vis
    }

    #[inline]
    pub(crate) fn ms_lookup(&self, r: f32, mu_s: f32) -> Vec3 {
        let u = (mu_s * 0.5 + 0.5).clamp(0.0, 1.0);
        let v = ((r - self.params.bottom_km) / (self.params.top_km - self.params.bottom_km)).clamp(0.0, 1.0);
        sample_grid(&self.multiscatter, MS_RES, MS_RES, u, v, false)
    }

    fn build_multiscatter(&mut self) {
        const DIRS: usize = 8;
        const STEPS: usize = 20;
        let p = self.params;
        for j in 0..MS_RES {
            for i in 0..MS_RES {
                let mu_s = ((i as f32 + 0.5) / MS_RES as f32) * 2.0 - 1.0;
                let h = ((j as f32 + 0.5) / MS_RES as f32) * (p.top_km - p.bottom_km);
                let r = p.bottom_km + h.max(0.01);
                let ro = Vec3::new(0.0, 0.0, r);
                let sun = Vec3::new((1.0 - mu_s * mu_s).max(0.0).sqrt(), 0.0, mu_s);
                let mut l2 = Vec3::ZERO;
                let mut fms = Vec3::ZERO;
                for a in 0..DIRS {
                    let cos_t = 1.0 - 2.0 * (a as f32 + 0.5) / DIRS as f32;
                    let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
                    for b in 0..DIRS {
                        let phi = 2.0 * PI * (b as f32 + 0.5) / DIRS as f32;
                        let rd = Vec3::new(sin_t * phi.cos(), sin_t * phi.sin(), cos_t);
                        let ground = ray_sphere(ro, rd, p.bottom_km).filter(|(n, _)| *n > 0.0);
                        let t_max = match ground {
                            Some((n, _)) => n,
                            None => ray_sphere(ro, rd, p.top_km).map(|(_, f)| f.max(0.0)).unwrap_or(0.0),
                        };
                        let dt = t_max / STEPS as f32;
                        let mut trans = Vec3::ONE;
                        let mut lum = Vec3::ZERO;
                        let mut f = Vec3::ZERO;
                        for s in 0..STEPS {
                            let pos = ro + rd * ((s as f32 + 0.5) * dt);
                            let pr = pos.length();
                            let m = p.medium(pr - p.bottom_km);
                            let scat = m.scat_r + Vec3::splat(m.scat_m);
                            let step_t = (-m.ext * dt).exp();
                            let inv_ext = Vec3::ONE / m.ext.max(Vec3::splat(1e-9));
                            let mu_l = pos.dot(sun) / pr;
                            let t_sun = self.sun_transmittance(pr, mu_l);
                            let s_lum = scat * t_sun / (4.0 * PI);
                            lum += trans * (s_lum - s_lum * step_t) * inv_ext;
                            f += trans * (scat - scat * step_t) * inv_ext;
                            trans *= step_t;
                        }
                        if ground.is_some() {
                            let gp = ro + rd * t_max;
                            let up = gp.normalize();
                            let mu_g = up.dot(sun);
                            let t_sun = self.sun_transmittance(p.bottom_km, mu_g);
                            lum += trans * t_sun * mu_g.max(0.0) * p.ground_albedo / PI;
                        }
                        l2 += lum;
                        fms += f;
                    }
                }
                let n = (DIRS * DIRS) as f32;
                l2 /= n;
                fms /= n;
                let psi = l2 / (Vec3::ONE - fms).max(Vec3::splat(1e-3));
                self.multiscatter[j * MS_RES + i] = psi;
            }
        }
    }

    /// Integrate in-scattered radiance and transmittance from `ro` along `rd` for at most
    /// `t_limit` km (or to the ground/space). Returns `(radiance, transmittance, hit_ground)`.
    pub fn integrate(&self, ro: Vec3, rd: Vec3, sun: Vec3, t_limit: f32, steps: usize) -> (Vec3, Vec3, bool) {
        let p = &self.params;
        let ground = ray_sphere(ro, rd, p.bottom_km).filter(|(n, _)| *n > 0.0);
        let top = ray_sphere(ro, rd, p.top_km);
        let (t_start, mut t_end) = match top {
            None => return (Vec3::ZERO, Vec3::ONE, false),
            Some((n, f)) => (n.max(0.0), f),
        };
        let mut hit_ground = false;
        if let Some((n, _)) = ground {
            t_end = n;
            hit_ground = true;
        }
        if t_end > t_limit {
            t_end = t_limit;
            hit_ground = false;
        }
        if t_end <= t_start {
            return (Vec3::ZERO, Vec3::ONE, false);
        }
        let cos_t = rd.dot(sun);
        let ph_r = rayleigh_phase(cos_t);
        let ph_m = mie_phase(cos_t, p.mie_g);
        let span = t_end - t_start;
        let n = steps.max(1);
        let mut trans = Vec3::ONE;
        let mut lum = Vec3::ZERO;
        let mut t_prev = t_start;
        for s in 0..n {
            // Quadratic distribution: dense near the viewer, sparse far away.
            let f1 = (s as f32 + 1.0) / n as f32;
            let t_next = t_start + span * f1 * f1;
            let dt = t_next - t_prev;
            let t = 0.5 * (t_prev + t_next);
            t_prev = t_next;
            let pos = ro + rd * t;
            let pr = pos.length();
            let m = p.medium(pr - p.bottom_km);
            let mu_l = pos.dot(sun) / pr;
            let t_sun = self.sun_transmittance(pr, mu_l);
            let ms = self.ms_lookup(pr, mu_l);
            let s_lum = (m.scat_r * ph_r + Vec3::splat(m.scat_m * ph_m)) * t_sun
                + (m.scat_r + Vec3::splat(m.scat_m)) * ms;
            let step_t = (-m.ext * dt).exp();
            let inv_ext = Vec3::ONE / m.ext.max(Vec3::splat(1e-9));
            lum += trans * (s_lum - s_lum * step_t) * inv_ext;
            trans *= step_t;
        }
        if hit_ground {
            let gp = ro + rd * t_end;
            let mu_g = gp.normalize().dot(sun);
            let t_sun = self.sun_transmittance(p.bottom_km, mu_g);
            lum += trans * t_sun * mu_g.max(0.0) * p.ground_albedo / PI;
        }
        (lum, trans, hit_ground)
    }
}

/// Everything that depends on the sun direction: sky-view LUT plus hemisphere integrals.
pub struct SkyState {
    pub luts: Arc<BaseLuts>,
    pub sun_dir: Vec3,
    sky_view: Vec<Vec3>,
    /// Sunlight transmittance at the viewer (zero once the sun has set).
    pub sun_transmittance_view: Vec3,
    /// Multiple-scattering LUT value at the viewer altitude for the current sun zenith.
    pub ms_view: Vec3,
    /// Clear-sky irradiance on a horizontal surface at the viewer (sun excluded).
    pub sky_irradiance_view: Vec3,
    /// Mean clear-sky radiance over the upper hemisphere at the viewer.
    pub mean_sky_radiance_up: Vec3,
    /// Mean clear-sky radiance of the solar-side horizon band (`±45°` azimuth, `2°..16°` elevation):
    /// drives warm twilight afterglow (`Purpurlicht`) and horizon bounce on cloud flanks/bases.
    pub horizon_sun_radiance: Vec3,
    /// Colour of `FOG_REFERENCE_KM` of near-horizontal air, `L_in / (1 − T)`, by azimuth.
    fog_ring: Vec<Vec3>,
}

impl SkyState {
    #[inline]
    pub fn view_origin() -> Vec3 {
        Vec3::new(0.0, 0.0, EARTH_RADIUS_KM + VIEW_ALTITUDE_KM)
    }

    #[inline]
    fn horizon_elev(&self) -> f32 {
        let r = EARTH_RADIUS_KM + VIEW_ALTITUDE_KM;
        -(self.luts.params.bottom_km / r).clamp(-1.0, 1.0).acos()
    }

    fn uv_to_dir(&self, u: f32, v: f32) -> Vec3 {
        let he = self.horizon_elev();
        let elev = if v >= 0.5 {
            let l = ((v - 0.5) * 2.0).powi(2);
            he + l * (0.5 * PI - he)
        } else {
            let l = ((0.5 - v) * 2.0).powi(2);
            he - l * (0.5 * PI + he)
        };
        let az = u * 2.0 * PI;
        Vec3::new(elev.cos() * az.cos(), elev.cos() * az.sin(), elev.sin())
    }

    fn dir_to_uv(&self, d: Vec3) -> (f32, f32) {
        let he = self.horizon_elev();
        let elev = d.z.clamp(-1.0, 1.0).asin();
        let mut az = d.y.atan2(d.x) / (2.0 * PI);
        if az < 0.0 {
            az += 1.0;
        }
        let v = if elev >= he {
            0.5 + 0.5 * ((elev - he) / (0.5 * PI - he)).clamp(0.0, 1.0).sqrt()
        } else {
            0.5 - 0.5 * ((he - elev) / (0.5 * PI + he)).clamp(0.0, 1.0).sqrt()
        };
        (az, v)
    }

    pub fn build(luts: Arc<BaseLuts>, sun_dir: Vec3) -> Self {
        let sun = sun_dir.normalize_or_zero();
        let ro = Self::view_origin();
        let r_view = ro.length();
        let mut st = Self {
            sun_transmittance_view: luts.sun_transmittance(r_view, sun.z),
            ms_view: luts.ms_lookup(r_view, sun.z),
            luts,
            sun_dir: sun,
            sky_view: vec![Vec3::ZERO; SKY_W * SKY_H],
            sky_irradiance_view: Vec3::ZERO,
            mean_sky_radiance_up: Vec3::ZERO,
            horizon_sun_radiance: Vec3::ZERO,
            fog_ring: vec![Vec3::ZERO; FOG_RING],
        };
        let fog_el = 0.5f32.to_radians();
        for k in 0..FOG_RING {
            let az = 2.0 * PI * k as f32 / FOG_RING as f32;
            let d = Vec3::new(fog_el.cos() * az.cos(), fog_el.cos() * az.sin(), fog_el.sin());
            let (l, t, _) = st.luts.integrate(ro, d, sun, FOG_REFERENCE_KM, 12);
            st.fog_ring[k] = l / (Vec3::ONE - t).max(Vec3::splat(1e-4));
        }
        for j in 0..SKY_H {
            for i in 0..SKY_W {
                let d = st.uv_to_dir((i as f32 + 0.5) / SKY_W as f32, (j as f32 + 0.5) / SKY_H as f32);
                let (l, _, _) = st.luts.integrate(ro, d, sun, f32::MAX, 32);
                st.sky_view[j * SKY_W + i] = l;
            }
        }
        // Upper-hemisphere integrals, uniform in μ and φ.
        let (n_mu, n_phi) = (16usize, 32usize);
        let mut irr = Vec3::ZERO;
        let mut mean = Vec3::ZERO;
        for a in 0..n_mu {
            let mu = (a as f32 + 0.5) / n_mu as f32;
            let s = (1.0 - mu * mu).sqrt();
            for b in 0..n_phi {
                let phi = 2.0 * PI * (b as f32 + 0.5) / n_phi as f32;
                let l = st.sky_view_radiance(Vec3::new(s * phi.cos(), s * phi.sin(), mu));
                irr += l * mu;
                mean += l;
            }
        }
        let w = 2.0 * PI / (n_mu * n_phi) as f32;
        st.sky_irradiance_view = irr * w;
        st.mean_sky_radiance_up = mean / (n_mu * n_phi) as f32;
        // Mean sky radiance of the glowing horizon arc toward the sun (for lateral twilight cloud fill).
        let sun_az = sun.y.atan2(sun.x);
        let mut hor_acc = Vec3::ZERO;
        let mut hor_n = 0usize;
        for el_deg in [1.0f32, 2.5, 4.5, 7.5] {
            let el = el_deg.to_radians();
            for da_deg in [-35.0f32, -18.0, 0.0, 18.0, 35.0] {
                let az = sun_az + da_deg.to_radians();
                let d = Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
                hor_acc += st.sky_view_radiance(d);
                hor_n += 1;
            }
        }
        st.horizon_sun_radiance = hor_acc / hor_n as f32;
        st
    }

    /// Clear-sky radiance (no sun disk, no clouds) seen from the viewer along `dir`.
    #[inline]
    pub fn sky_view_radiance(&self, dir: Vec3) -> Vec3 {
        let (u, v) = self.dir_to_uv(dir.normalize_or_zero());
        sample_grid(&self.sky_view, SKY_W, SKY_H, u, v, true)
    }

    /// Radiance of a deep layer of near-ground air seen along the azimuth of `dir`: the colour
    /// distance fog tends to.
    #[inline]
    pub fn fog_radiance(&self, dir: Vec3) -> Vec3 {
        let mut a = dir.y.atan2(dir.x) / (2.0 * PI);
        if a < 0.0 {
            a += 1.0;
        }
        let f = a * FOG_RING as f32;
        let i0 = (f.floor() as usize) % FOG_RING;
        let i1 = (i0 + 1) % FOG_RING;
        self.fog_ring[i0].lerp(self.fog_ring[i1], f - f.floor())
    }

    /// Solar disk radiance along `dir` with limb darkening (zero outside the disk).
    #[inline]
    pub fn sun_disk_radiance(&self, dir: Vec3) -> Vec3 {
        let cos_a = dir.normalize_or_zero().dot(self.sun_dir);
        let cos_r = SUN_ANGULAR_RADIUS.cos();
        if cos_a < cos_r {
            return Vec3::ZERO;
        }
        let ang = cos_a.clamp(-1.0, 1.0).acos() / SUN_ANGULAR_RADIUS;
        let limb = 1.0 - 0.6 * (1.0 - (1.0 - ang * ang).max(0.0).sqrt());
        let disk = 1.0 / (PI * SUN_ANGULAR_RADIUS * SUN_ANGULAR_RADIUS);
        self.sun_transmittance_view * (disk * limb)
    }

    /// In-scattered radiance and transmittance between the viewer and a point `dist_km` along `dir`.
    #[inline]
    pub fn aerial_perspective(&self, dir: Vec3, dist_km: f32) -> (Vec3, Vec3) {
        let (l, t, _) = self.luts.integrate(Self::view_origin(), dir.normalize_or_zero(), self.sun_dir, dist_km.max(0.0), 12);
        (l, t)
    }

    /// Sunlight (illuminance-normalised radiance source) reaching a point at `pos` (planet coords).
    #[inline]
    pub fn sun_at(&self, pos: Vec3) -> Vec3 {
        let r = pos.length();
        self.luts.sun_transmittance(r, pos.dot(self.sun_dir) / r)
    }
}

type SkyKey = (i32, i32, i32);

fn base_cache() -> &'static Mutex<Vec<(i32, Arc<BaseLuts>)>> {
    static C: OnceLock<Mutex<Vec<(i32, Arc<BaseLuts>)>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(Vec::new()))
}

fn sky_cache() -> &'static Mutex<Vec<(SkyKey, Arc<SkyState>)>> {
    static C: OnceLock<Mutex<Vec<(SkyKey, Arc<SkyState>)>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(Vec::new()))
}

/// Cached base LUTs for an Earth atmosphere with the given `haze`.
pub fn base_luts(haze: f32) -> Arc<BaseLuts> {
    let key = (haze.clamp(0.1, 12.0) * 1000.0).round() as i32;
    let mut cache = base_cache().lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, l)) = cache.iter().find(|(k, _)| *k == key) {
        return l.clone();
    }
    let luts = Arc::new(BaseLuts::build(AtmosphereParams::earth(key as f32 / 1000.0)));
    if cache.len() >= 4 {
        cache.remove(0);
    }
    cache.push((key, luts.clone()));
    luts
}

/// Cached sky state for `haze` and a sun at `elev_deg` / `az_deg` (Z up, azimuth from +X toward +Y).
pub fn sky_state(haze: f32, elev_deg: f32, az_deg: f32) -> Arc<SkyState> {
    let key = (
        (haze.clamp(0.1, 12.0) * 1000.0).round() as i32,
        (elev_deg * 100.0).round() as i32,
        (az_deg.rem_euclid(360.0) * 100.0).round() as i32,
    );
    {
        let cache = sky_cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, s)) = cache.iter().find(|(k, _)| *k == key) {
            return s.clone();
        }
    }
    let luts = base_luts(key.0 as f32 / 1000.0);
    let el = (key.1 as f32 / 100.0).to_radians();
    let az = (key.2 as f32 / 100.0).to_radians();
    let sun = Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
    let state = Arc::new(SkyState::build(luts, sun));
    let mut cache = sky_cache().lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = cache.iter().find(|(k, _)| *k == key) {
        return s.clone();
    }
    if cache.len() >= 8 {
        cache.remove(0);
    }
    cache.push((key, state.clone()));
    state
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zenith_transmittance_matches_analytic_optical_depth() {
        let luts = base_luts(1.0);
        let t = luts.transmittance(EARTH_RADIUS_KM, 1.0);
        // τ = β·H for Rayleigh and Mie plus the ozone tent area (15 km).
        let p = AtmosphereParams::earth(1.0);
        let tau = p.rayleigh_scattering * 8.0
            + Vec3::splat((p.mie_scattering + p.mie_absorption) * 1.2)
            + p.ozone_absorption * 15.0;
        let expect = (-tau).exp();
        for c in 0..3 {
            assert!((t[c] - expect[c]).abs() < 0.01, "channel {c}: {} vs {}", t[c], expect[c]);
        }
    }

    #[test]
    fn low_sun_is_red_and_set_sun_is_dark() {
        let luts = base_luts(1.0);
        let r = EARTH_RADIUS_KM + VIEW_ALTITUDE_KM;
        let low = luts.sun_transmittance(r, 1.0f32.to_radians().sin());
        assert!(low.x > 3.0 * low.z, "1° sun must be strongly reddened: {low:?}");
        let set = luts.sun_transmittance(r, (-3.0f32).to_radians().sin());
        assert_eq!(set, Vec3::ZERO);
    }

    #[test]
    fn day_sky_is_blue_and_twilight_sky_still_glows() {
        let day = sky_state(1.0, 40.0, 0.0);
        let zen = day.sky_view_radiance(Vec3::Z);
        assert!(zen.z > zen.x * 1.5, "zenith must be blue: {zen:?}");
        let e = day.sky_irradiance_view;
        assert!(e.y > 0.03 && e.y < 0.4, "sky irradiance out of range: {e:?}");

        let dusk = sky_state(1.0, -3.0, 0.0);
        let toward = dusk.sky_view_radiance(Vec3::new(1.0, 0.0, 0.05).normalize());
        let away = dusk.sky_view_radiance(Vec3::new(-1.0, 0.0, 0.05).normalize());
        assert!(toward.x > 0.0 && toward.x > away.x, "dusk horizon toward the sun must glow");
        assert!(dusk.sun_transmittance_view == Vec3::ZERO);
        assert!(dusk.sky_irradiance_view.y < e.y * 0.1);
    }

    #[test]
    fn sky_view_lut_matches_direct_integration() {
        let st = sky_state(1.0, 25.0, 60.0);
        for d in [Vec3::new(0.3, 0.2, 0.9), Vec3::new(-0.8, 0.4, 0.2), Vec3::new(0.5, 0.85, 0.1)] {
            let d = d.normalize();
            let lut = st.sky_view_radiance(d);
            let (direct, _, _) = st.luts.integrate(SkyState::view_origin(), d, st.sun_dir, f32::MAX, 64);
            for c in 0..3 {
                let rel = (lut[c] - direct[c]).abs() / direct[c].max(1e-4);
                assert!(rel < 0.08, "dir {d:?} ch {c}: lut {} direct {}", lut[c], direct[c]);
            }
        }
    }

    #[test]
    fn dual_lobe_phase_is_normalised() {
        let mut acc = 0.0f32;
        let n = 2000;
        for i in 0..n {
            let mu = -1.0 + 2.0 * (i as f32 + 0.5) / n as f32;
            acc += henyey_greenstein(mu, 0.8) * 2.0 * PI * (2.0 / n as f32);
        }
        assert!((acc - 1.0).abs() < 0.02, "HG integrates to {acc}");
    }
}
