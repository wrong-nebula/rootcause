//! Quigley et al. (2017) stiff articulated rigid-body gust dynamics +
//! Habel et al. (2009) spectral turbulent wind (`P_w(f) ~ v_m / (1 + f / v_m)^(5/3)`) +
//! Ennos (2000) / Tadrist (2016) anisotropic torsional petiole reconfiguration & flutter.

use crate::rig::{material_for_species, topological_order, BiomechRig, SkinRig};
use glam::{Mat4, Quat, Vec3};
use rootcause_core::{DeterministicRng, FloraMesh, TextureImage};
use rootcause_flora::BotanicalSkeleton;
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

const GRAVITY: Vec3 = Vec3::new(0.0, 0.0, -9.81);
const AIR_DENSITY: f32 = 1.225;

/// Turbulent gust wind simulation parameters.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WindParams {
    /// Sustained background wind speed (m/s).
    pub mean_speed_mps: f32,
    /// Peak gust front speed above mean (m/s).
    pub gust_speed_mps: f32,
    /// Horizontal wind propagation direction in canonical Z-up space.
    pub direction: Vec3,
    /// Turbulence intensity in `0.0..=1.0`.
    pub turbulence: f32,
    /// Total clip duration in seconds.
    pub duration_s: f32,
    /// Sample rate for exported keyframe animation (Hz).
    pub fps: f32,
    pub seed: u64,
}

impl Default for WindParams {
    fn default() -> Self {
        Self {
            mean_speed_mps: 6.5,
            gust_speed_mps: 12.0,
            direction: Vec3::new(1.0, 0.25, 0.0).normalize(),
            turbulence: 0.65,
            duration_s: 4.0,
            fps: 12.0,
            seed: 42,
        }
    }
}

/// Single simulated wind keyframe storing world poses and local delta joint rotations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindFrame {
    pub time_s: f32,
    pub gust_speed_mps: f32,
    /// Per-segment local delta rotation quaternion (canonical Z-up) relative to bind pose.
    pub local_rotations: Vec<Quat>,
    /// Per-segment world transform matrices (bind -> deformed canonical Z-up) for CPU skinning.
    #[serde(skip)]
    pub world_skin_mats: Vec<Mat4>,
    /// Maximum segment tip displacement from bind pose at this frame (m).
    pub max_tip_disp_m: f32,
}

/// Complete headless wind simulation output ready for glTF clips and 8-frame studio contact sheets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindSimulation {
    pub params: WindParams,
    pub frames: Vec<WindFrame>,
    pub max_tip_sway_m: f32,
    pub max_petiole_twist_deg: f32,
}

struct SpectralMode {
    freq_hz: f32,
    amp: f32,
    phase: f32,
    k_vec: Vec3,
}

fn build_habel_spectrum(params: &WindParams) -> Vec<SpectralMode> {
    let mut rng = DeterministicRng::new(params.seed ^ 0x4ABE_1009);
    let vm = params.mean_speed_mps.max(1.0);
    let dir = Vec3::new(params.direction.x, params.direction.y, 0.0).normalize_or_zero();
    let dir = if dir.length_squared() > 0.25 { dir } else { Vec3::X };
    let side = Vec3::new(-dir.y, dir.x, 0.0);

    // 10 spectral modes following Habel (2009) von Karman / Kolmogorov spectrum: P_w(f) ~ vm / (1 + f/vm)^(5/3)
    let freqs = [0.22f32, 0.37, 0.58, 0.89, 1.32, 1.85, 2.55, 3.40, 4.65, 6.20];
    let mut modes = Vec::with_capacity(freqs.len());
    let mut power_sum = 0.0f32;
    for &f in &freqs {
        let p = vm / (1.0 + f / (vm * 0.25)).powf(5.0 / 3.0);
        power_sum += p;
    }
    let norm = if power_sum > 1e-6 { power_sum.sqrt() } else { 1.0 };

    for &f in &freqs {
        let p = vm / (1.0 + f / (vm * 0.25)).powf(5.0 / 3.0);
        let amp = (p.sqrt() / norm) * params.turbulence.clamp(0.0, 1.5);
        let wave_k = TAU * f / (vm * 1.4).max(2.0);
        let k_vec = dir * wave_k + side * (wave_k * rng.signed_f32() * 0.55)
            + Vec3::new(0.0, 0.0, wave_k * rng.signed_f32() * 0.25);
        modes.push(SpectralMode {
            freq_hz: f,
            amp,
            phase: rng.range_f32(0.0, TAU),
            k_vec,
        });
    }
    modes
}

/// Evaluate Habel (2009) spectral turbulent gust front velocity at `(pos, t)` in canonical Z-up meters.
pub fn sample_wind_velocity(pos: Vec3, t: f32, params: &WindParams) -> Vec3 {
    let modes = build_habel_spectrum(params);
    sample_wind_with_modes(pos, t, params, &modes)
}

fn sample_wind_with_modes(pos: Vec3, t: f32, params: &WindParams, modes: &[SpectralMode]) -> Vec3 {
    let dir = Vec3::new(params.direction.x, params.direction.y, 0.0).normalize_or_zero();
    let dir = if dir.length_squared() > 0.25 { dir } else { Vec3::X };
    let side = Vec3::new(-dir.y, dir.x, 0.0);

    // Height boundary-layer wind shear (logarithmic profile: slower near z=0, stronger in upper crown)
    let height_factor = (0.35 + 0.75 * (pos.z.max(0.0) / 10.0 + 0.12).powf(0.28)).clamp(0.25, 1.25);

    // Traveling gust wave envelope across the clip duration (builds to peak gust then subsides/cycles)
    let dur = params.duration_s.max(0.5);
    let wave_phase = (t / dur) * TAU - pos.dot(dir) * 0.06;
    let gust_env = (0.5 - 0.5 * wave_phase.cos()).powf(1.35);

    let mut along_turb = 0.0f32;
    let mut cross_turb = 0.0f32;
    let mut vert_turb = 0.0f32;
    for (idx, m) in modes.iter().enumerate() {
        let arg = m.k_vec.dot(pos) - TAU * m.freq_hz * t + m.phase;
        let s = arg.sin();
        let c = arg.cos();
        along_turb += m.amp * s;
        if idx % 2 == 0 {
            cross_turb += m.amp * 0.52 * c;
        } else {
            vert_turb += m.amp * 0.28 * s;
        }
    }

    let base_v = params.mean_speed_mps + params.gust_speed_mps * gust_env;
    let v_along = (base_v * (1.0 + 0.42 * along_turb)).max(0.0);
    let v_cross = base_v * 0.32 * cross_turb;
    let v_vert = base_v * 0.16 * vert_turb;

    (dir * v_along + side * v_cross + Vec3::new(0.0, 0.0, v_vert)) * height_factor
}

/// Generate a Habel (2009) aperiodic 2D spectral turbulent wind motion texture (RGBA8: RG=XY velocity, B=Z swirl).
pub fn generate_habel_wind_texture(size: u32, params: &WindParams) -> TextureImage {
    let w = size.clamp(32, 256);
    let h = w;
    let modes = build_habel_spectrum(params);
    let max_v = (params.mean_speed_mps + params.gust_speed_mps).max(1.0) * 1.4;
    let mut rgba = vec![0u8; (w * h * 4) as usize];

    for y in 0..h {
        let t = (y as f32 / h as f32) * params.duration_s.max(1.0);
        for x in 0..w {
            let pos = Vec3::new((x as f32 / w as f32) * 18.0, 0.0, 8.0);
            let v = sample_wind_with_modes(pos, t, params, &modes);
            let idx = ((y * w + x) * 4) as usize;
            rgba[idx] = (((v.x / max_v) * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            rgba[idx + 1] = (((v.y / max_v) * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            rgba[idx + 2] = (((v.z / max_v) * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            rgba[idx + 3] = 255;
        }
    }

    TextureImage {
        name: "habel_spectral_wind".to_string(),
        width: w,
        height: h,
        rgba,
    }
}

/// Run Quigley et al. (2017) stiff implicit rotational-spring articulated-body wind simulation
/// starting from Hsu's sag-free preloaded equilibrium pose.
pub fn simulate_quigley_wind(
    skeleton: &BotanicalSkeleton,
    rig: &BiomechRig,
    params: &WindParams,
) -> WindSimulation {
    let n = skeleton.segments.len();
    if n == 0 || rig.bones.len() != n {
        return WindSimulation {
            params: *params,
            frames: Vec::new(),
            max_tip_sway_m: 0.0,
            max_petiole_twist_deg: 0.0,
        };
    }

    let (children, topo) = topological_order(&skeleton.segments);
    let modes = build_habel_spectrum(params);

    // Precompute segment wood+foliage mass, CoM fraction, drag area, and rotational inertia.
    let mut seg_mass = vec![0.0f32; n];
    let mut seg_com_frac = vec![0.5f32; n];
    let mut seg_drag_area = vec![0.0f32; n];
    let mut seg_inertia = vec![0.0f32; n];
    let mut bind_vec = vec![Vec3::ZERO; n];

    for (i, seg) in skeleton.segments.iter().enumerate() {
        let mat = material_for_species(skeleton.species, seg.is_petiole);
        let l = seg.length().max(1e-4);
        let r1 = seg.r_base.max(1e-4);
        let r2 = seg.r_tip.max(1e-4);
        let vol = (PI * l / 3.0) * (r1 * r1 + r1 * r2 + r2 * r2);
        let m_wood = vol * mat.density_kg_m3;
        let com_f = (r1 * r1 + 2.0 * r1 * r2 + 3.0 * r2 * r2)
            / (4.0 * (r1 * r1 + r1 * r2 + r2 * r2)).max(1e-8);
        let m_fol = seg.foliage_mass_kg.max(0.0);
        let m_tot = (m_wood + m_fol).max(1e-4);
        seg_mass[i] = m_tot;
        seg_com_frac[i] = ((com_f * m_wood + 1.0 * m_fol) / m_tot).clamp(0.0, 1.0);

        // Projected aerodynamic drag area accounting for Mayhead (1973) crown porosity & mutual sheltering
        let foliage_sail = if seg.is_petiole {
            m_fol * 0.95 // broad banana blade catches gust & twists via Ennos petiole compliance
        } else {
            m_fol * 0.28 // sheltered porous conifer/broadleaf canopy clusters
        };
        seg_drag_area[i] = (r1 + r2) * l * 0.65 + foliage_sail;
        bind_vec[i] = seg.end - seg.start;
    }

    // Bottom-up subtree rotational inertia estimate `I_i ~ sum(m_j * d_ij^2)` for critically damped natural frequencies
    for &u in topo.iter().rev() {
        let l = skeleton.segments[u].length().max(0.05);
        let mut inertia = seg_mass[u] * (l * l * 0.33);
        for &c in &children[u] {
            let d = skeleton.segments[c].end.distance(skeleton.segments[u].start).max(l);
            inertia += seg_inertia[c] + rig.bones[c].subtree_mass_kg * (d * d * 0.25);
        }
        seg_inertia[u] = inertia.max(1e-3);
    }

    // Dynamic state: delta rotation vector `theta[i]` relative to bind pose (0 = exact authored silhouette!),
    // angular velocity `omega[i]`. Zero-gravity rest angle is `preload[i]`, so at `wind = 0`:
    // restoring torque `k*(preload - theta)` exactly cancels gravity torque -> zero-sag equilibrium!
    let mut theta = vec![Vec3::ZERO; n];
    let mut omega = vec![Vec3::ZERO; n];

    let dt = 1.0f32 / 60.0;
    let total_steps = ((params.duration_s.max(0.1) / dt).round() as usize).max(1);
    let frame_interval = ((60.0 / params.fps.clamp(1.0, 60.0)).round() as usize).max(1);

    let mut frames: Vec<WindFrame> = Vec::new();
    let mut max_tip_sway_m = 0.0f32;
    let mut max_petiole_twist_deg = 0.0f32;

    let mut starts = vec![Vec3::ZERO; n];
    let mut ends = vec![Vec3::ZERO; n];
    let mut world_rot = vec![Quat::IDENTITY; n];
    let mut prev_ends: Vec<Vec3> = skeleton.segments.iter().map(|s| s.end).collect();

    for step in 0..=total_steps {
        let t = step as f32 * dt;

        // 1. Forward kinematics from current joint rotations
        for &u in &topo {
            let seg = &skeleton.segments[u];
            let (p_start, p_rot) = if let Some(pid) = seg.parent {
                let pi = pid as usize;
                let base_offset = seg.start - skeleton.segments[pi].end;
                (ends[pi] + world_rot[pi] * base_offset, world_rot[pi])
            } else {
                (seg.start, Quat::IDENTITY)
            };
            let q_local = rot_vec_to_quat(theta[u]);
            let q_world = (p_rot * q_local).normalize();
            starts[u] = p_start;
            ends[u] = p_start + q_world * bind_vec[u];
            world_rot[u] = q_world;
        }

        // Capture output keyframe
        if step % frame_interval == 0 || step == total_steps {
            let mut local_rotations = Vec::with_capacity(n);
            let mut world_skin_mats = Vec::with_capacity(n);
            let mut frame_max_disp = 0.0f32;
            for i in 0..n {
                local_rotations.push(rot_vec_to_quat(theta[i]));
                let seg = &skeleton.segments[i];
                // Bind-to-deformed rigid joint transform: T(deformed_start) * R(world_rot) * T(-bind_start)
                let skin_mat = Mat4::from_translation(starts[i])
                    * Mat4::from_quat(world_rot[i])
                    * Mat4::from_translation(-seg.start);
                world_skin_mats.push(skin_mat);
                frame_max_disp = frame_max_disp.max(ends[i].distance(seg.end));
            }
            max_tip_sway_m = max_tip_sway_m.max(frame_max_disp);
            let sample_v = sample_wind_with_modes(Vec3::new(0.0, 0.0, 8.0), t, params, &modes);
            frames.push(WindFrame {
                time_s: t,
                gust_speed_mps: sample_v.length(),
                local_rotations,
                world_skin_mats,
                max_tip_disp_m: frame_max_disp,
            });
        }

        if step == total_steps {
            break;
        }

        // 2. Bottom-up external forces & torques (gravity + Habel aerodynamic gust + Ennos petiole twist)
        let mut sub_force = vec![Vec3::ZERO; n];
        let mut sub_torque_at_origin = vec![Vec3::ZERO; n];
        let mut petiole_twist_torque = vec![Vec3::ZERO; n];

        for &u in topo.iter().rev() {
            let seg = &skeleton.segments[u];
            let com = starts[u].lerp(ends[u], seg_com_frac[u]);
            let f_grav = GRAVITY * seg_mass[u];

            // Aerodynamic drag force from relative wind velocity
            let v_wind = sample_wind_with_modes(com, t, params, &modes);
            let v_seg = (ends[u] - prev_ends[u]) / dt;
            let v_rel = v_wind - v_seg * 0.35;
            let speed = v_rel.length();

            let axis = (ends[u] - starts[u]).normalize_or_zero();
            // Vogel (1989) reconfiguration: streamlining reduces drag exponent at high wind speeds
            let twist_rad = theta[u].dot(axis);
            let vogel_streamline = (1.0 / (1.0 + speed / 12.0)).powf(0.45);
            let reconfig = if seg.is_petiole {
                ((1.0 - 0.35 * twist_rad.abs().sin()) * vogel_streamline).clamp(0.35, 1.0)
            } else {
                vogel_streamline.clamp(0.45, 1.0)
            };
            // Mayhead (1973) forestry drag coefficients: ~0.30 porous tree crowns, ~0.85 broad herbaceous blades
            let cd = if seg.is_petiole { 0.85 } else { 0.32 };
            let f_drag = v_rel * (0.5 * AIR_DENSITY * cd * seg_drag_area[u] * speed * reconfig);

            let f_self = f_grav + f_drag;
            let mut f_tot = f_self;
            let mut t_tot = com.cross(f_self);
            for &c in &children[u] {
                f_tot += sub_force[c];
                t_tot += sub_torque_at_origin[c];
            }
            sub_force[u] = f_tot;
            sub_torque_at_origin[u] = t_tot;

            // Ennos (2000) / Tadrist (2016): eccentric lift/drag across broad frond blade creates axial twist torque
            if seg.is_petiole && speed > 0.1 {
                let cross_v = v_rel.cross(axis);
                let flutter = ((t * 11.5 + u as f32 * 1.7).sin() * 0.45 + 0.55) * params.turbulence;
                let ecc_arm = (seg.length() * 0.48).max(0.14);
                let twist_mag = cross_v.length() * (0.5 * AIR_DENSITY * seg_drag_area[u] * speed * ecc_arm * 0.85)
                    * (1.0 + flutter);
                let sign = if cross_v.z >= 0.0 { 1.0 } else { -1.0 };
                petiole_twist_torque[u] = axis * (sign * twist_mag);
            }
        }

        // 3. Quigley (2017) unconditionally-stable implicit rotational spring step per joint
        for &u in &topo {
            let seg = &skeleton.segments[u];
            // Keep ground-anchored root buttresses stationary
            if seg.order == 1 && seg.end.z <= 0.05 && !seg.is_petiole {
                continue;
            }
            let p_rot = seg
                .parent
                .map(|pid| world_rot[pid as usize])
                .unwrap_or(Quat::IDENTITY);
            let tau_world =
                sub_torque_at_origin[u] - starts[u].cross(sub_force[u]) + petiole_twist_torque[u];
            // Express torque & axis in parent-local frame matching `theta[u]`!
            let tau_ext = p_rot.conjugate() * tau_world;
            let axis = bind_vec[u].normalize_or_zero();

            let st = rig.bones[u].stiffness;
            let k_bend = st.k_bend.max(1e-2);
            let k_twist = st.k_twist.max(1e-2);
            let rest = Vec3::from_array(rig.bones[u].preload_rot_vec);

            // Split into axial twist (parallel to local branch axis) and bending (perpendicular)
            let tau_par = axis * tau_ext.dot(axis);
            let tau_perp = tau_ext - tau_par;

            let th_par = axis * theta[u].dot(axis);
            let th_perp = theta[u] - th_par;
            let rest_par = axis * rest.dot(axis);
            let rest_perp = rest - rest_par;
            let om_par = axis * omega[u].dot(axis);
            let om_perp = omega[u] - om_par;

            let i_bend = seg_inertia[u];
            let i_twist = (seg_inertia[u] * 0.35).max(1e-3);
            let zeta = 0.24f32;
            let c_bend = 2.0 * zeta * (k_bend * i_bend).sqrt();
            let c_twist = 2.0 * zeta * (k_twist * i_twist).sqrt();

            // Implicit Euler: (I + dt*c + dt^2*k) * om_new = I*om + dt*(tau_ext + k*(rest - th))
            let denom_b = i_bend + dt * c_bend + dt * dt * k_bend;
            let om_perp_new = (om_perp * i_bend + (tau_perp + (rest_perp - th_perp) * k_bend) * dt) / denom_b;

            let denom_t = i_twist + dt * c_twist + dt * dt * k_twist;
            let om_par_new = (om_par * i_twist + (tau_par + (rest_par - th_par) * k_twist) * dt) / denom_t;

            let om_new = om_perp_new + om_par_new;
            let mut th_new = theta[u] + om_new * dt;
            // Wood elastic strain limit per segment order (prevents unphysical trunk folding)
            let max_rad = if seg.is_petiole {
                0.55
            } else if seg.order == 0 {
                0.08
            } else if seg.order == 1 {
                0.20
            } else {
                0.32
            };
            let mag = th_new.length();
            if mag > max_rad {
                th_new *= max_rad / mag;
            }
            theta[u] = th_new;
            omega[u] = om_new;

            if seg.is_petiole {
                max_petiole_twist_deg = max_petiole_twist_deg.max(th_new.dot(axis).abs().to_degrees());
            }
        }

        prev_ends.copy_from_slice(&ends);
    }

    WindSimulation {
        params: *params,
        frames,
        max_tip_sway_m,
        max_petiole_twist_deg,
    }
}

/// Apply CPU linear-blend skinning for a simulated `WindFrame` to produce a deformed `FloraMesh`
/// (used by the zero-GPU 8-frame wind contact sheet renderer).
pub fn deform_mesh_for_frame(
    mesh: &FloraMesh,
    skin: &SkinRig,
    frame: &WindFrame,
) -> FloraMesh {
    let mut out = mesh.clone();
    if frame.world_skin_mats.is_empty() {
        return out;
    }

    // Check whether vertex joints are raw segment IDs or already mapped to `skin.joints`
    let n_segs = frame.world_skin_mats.len();
    for prim in &mut out.primitives {
        for v in &mut prim.vertices {
            let p_bind = Vec3::from_array(v.position);
            let n_bind = Vec3::from_array(v.normal);
            let mut p_def = Vec3::ZERO;
            let mut n_def = Vec3::ZERO;
            let mut w_tot = 0.0f32;

            for k in 0..4 {
                let w = v.weights[k];
                if w <= 1e-6 {
                    continue;
                }
                let j_idx = v.joints[k] as usize;
                let seg_idx = if j_idx < n_segs {
                    j_idx
                } else if let Some(sj) = skin.joints.get(j_idx) {
                    (sj.segment_id as usize).min(n_segs - 1)
                } else {
                    0
                };
                let m = frame.world_skin_mats[seg_idx];
                p_def += m.transform_point3(p_bind) * w;
                n_def += m.transform_vector3(n_bind) * w;
                w_tot += w;
            }

            if w_tot > 1e-6 {
                v.position = (p_def / w_tot).to_array();
                v.normal = n_def.normalize_or_zero().to_array();
            }
        }
    }
    out
}

/// Extract `count` evenly spaced frame indices (default 8 for the M1.3 wind contact sheet).
pub fn sample_contact_sheet_indices(frame_count: usize, count: usize) -> Vec<usize> {
    if frame_count == 0 || count == 0 {
        return Vec::new();
    }
    if frame_count == 1 {
        return vec![0; count];
    }
    (0..count)
        .map(|i| ((i * (frame_count - 1)) as f32 / (count.saturating_sub(1).max(1)) as f32).round() as usize)
        .collect()
}

#[inline]
fn rot_vec_to_quat(v: Vec3) -> Quat {
    let ang = v.length();
    if ang < 1e-6 {
        Quat::IDENTITY
    } else {
        Quat::from_axis_angle(v / ang, ang)
    }
}
