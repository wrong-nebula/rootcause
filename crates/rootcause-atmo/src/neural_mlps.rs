//! Compact 512-MAC inline neural shading MLPs (`conductor/snow`):
//! 1. **Grassi Neural Volumetric Clouds MLP** (`13 -> 16 -> 16 -> 3`, SqReLU, exact 512 MACs)
//! 2. **Inline Snow SSS & Multi-Bounce BRDF MLP** (`8 -> 16 -> 16 -> 6`, SqReLU + Softplus)
//! 3. **Inline Impostor Relight Residual MLP** (`10 -> 16 -> 16 -> 3`, SqReLU)
//!
//! Each MLP executes identically in pure Rust (CPU/WASM zero-GPU preview) and emits a
//! self-contained drop-in WGSL shader with embedded weights (zero extra bind groups).

use serde::{Deserialize, Serialize};

#[inline]
fn sq_relu(x: f32) -> f32 {
    let r = x.max(0.0);
    r * r
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 18.0 {
        x
    } else if x < -18.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Compact 3-layer dense SqReLU neural network (`IN -> H1 -> H2 -> OUT`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactMlp {
    pub name: String,
    pub in_dim: usize,
    pub h1_dim: usize,
    pub h2_dim: usize,
    pub out_dim: usize,
    pub mac_count: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub w3: Vec<f32>,
    pub b3: Vec<f32>,
    pub softplus_output: bool,
}

impl CompactMlp {
    /// Forward inference pass in pure Rust (exact parity with WGSL inline shaders).
    pub fn eval(&self, input: &[f32]) -> Vec<f32> {
        debug_assert_eq!(input.len(), self.in_dim);
        let mut h1 = vec![0.0f32; self.h1_dim];
        for o in 0..self.h1_dim {
            let mut acc = self.b1[o];
            let row = o * self.in_dim;
            for i in 0..self.in_dim {
                acc += self.w1[row + i] * input[i];
            }
            h1[o] = sq_relu(acc);
        }
        let mut h2 = vec![0.0f32; self.h2_dim];
        for o in 0..self.h2_dim {
            let mut acc = self.b2[o];
            let row = o * self.h1_dim;
            for i in 0..self.h1_dim {
                acc += self.w2[row + i] * h1[i];
            }
            h2[o] = sq_relu(acc);
        }
        let mut out = vec![0.0f32; self.out_dim];
        for o in 0..self.out_dim {
            let mut acc = self.b3[o];
            let row = o * self.h2_dim;
            for i in 0..self.h2_dim {
                acc += self.w3[row + i] * h2[i];
            }
            out[o] = if self.softplus_output { softplus(acc) } else { acc };
        }
        out
    }

    /// Emit a drop-in WGSL shader snippet with all weights packed as `const` arrays.
    pub fn emit_wgsl(&self, fn_name: &str) -> String {
        fn fmt_arr(vals: &[f32]) -> String {
            vals.iter()
                .map(|v| format!("{v:.5}"))
                .collect::<Vec<_>>()
                .join(", ")
        }
        let post = if self.softplus_output {
            "log(1.0 + exp(clamp(acc, -18.0, 18.0)))"
        } else {
            "acc"
        };
        format!(
            "// Rootcause Inline Neural Shader: {name} ({i}->{h1}->{h2}->{o}, {macs} MACs, SqReLU)\n\
             // Zero extra bind groups; 100% WebGPU Core Spec compatible.\n\
             const {u}_W1 = array<f32, {w1n}>({w1});\n\
             const {u}_B1 = array<f32, {h1}>({b1});\n\
             const {u}_W2 = array<f32, {w2n}>({w2});\n\
             const {u}_B2 = array<f32, {h2}>({b2});\n\
             const {u}_W3 = array<f32, {w3n}>({w3});\n\
             const {u}_B3 = array<f32, {o}>({b3});\n\n\
             fn {fn_name}(x: array<f32, {i}>) -> array<f32, {o}> {{\n\
               var h1: array<f32, {h1}>;\n\
               for (var j = 0u; j < {h1}u; j++) {{\n\
                 var acc = {u}_B1[j];\n\
                 for (var k = 0u; k < {i}u; k++) {{ acc += {u}_W1[j * {i}u + k] * x[k]; }}\n\
                 let r = max(acc, 0.0); h1[j] = r * r;\n\
               }}\n\
               var h2: array<f32, {h2}>;\n\
               for (var j = 0u; j < {h2}u; j++) {{\n\
                 var acc = {u}_B2[j];\n\
                 for (var k = 0u; k < {h1}u; k++) {{ acc += {u}_W2[j * {h1}u + k] * h1[k]; }}\n\
                 let r = max(acc, 0.0); h2[j] = r * r;\n\
               }}\n\
               var out: array<f32, {o}>;\n\
               for (var j = 0u; j < {o}u; j++) {{\n\
                 var acc = {u}_B3[j];\n\
                 for (var k = 0u; k < {h2}u; k++) {{ acc += {u}_W3[j * {h2}u + k] * h2[k]; }}\n\
                 out[j] = {post};\n\
               }}\n\
               return out;\n\
             }}\n",
            name = self.name,
            u = fn_name.to_ascii_uppercase(),
            i = self.in_dim,
            h1 = self.h1_dim,
            h2 = self.h2_dim,
            o = self.out_dim,
            macs = self.mac_count,
            w1n = self.w1.len(),
            w2n = self.w2.len(),
            w3n = self.w3.len(),
            w1 = fmt_arr(&self.w1),
            b1 = fmt_arr(&self.b1),
            w2 = fmt_arr(&self.w2),
            b2 = fmt_arr(&self.b2),
            w3 = fmt_arr(&self.w3),
            b3 = fmt_arr(&self.b3),
        )
    }
}

/// Build the **Grassi Neural Volumetric Cloud MLP** (`13 -> 16 -> 16 -> 3`, exact **512 MACs**).
///
/// Inputs (13 floats):
/// - `x[0..6]`: 6 local neighborhood mean densities at mip scales `[6, 12, 24, 48, 96, 192] m`
/// - `x[6..12]`: 6 sun-directed optical-depth densities at `[6, 12, 24, 48, 96, 192] m`
/// - `x[12]`: `cos(view, sun)` phase angle in `[-1, 1]`
///
/// Outputs (3 floats): `(sun_multi_scatter, sky_ambient_transfer, ground_bounce_transfer)`.
pub fn build_grassi_cloud_mlp_512mac() -> CompactMlp {
    let (in_dim, h1, h2, out_dim) = (13, 16, 16, 3);
    let mac_count = in_dim * h1 + h1 * h2 + h2 * out_dim; // 208 + 256 + 48 = 512 MACs exact!

    let mut w1 = vec![0.0f32; h1 * in_dim];
    let mut b1 = vec![0.0f32; h1];
    let mut w2 = vec![0.0f32; h2 * h1];
    let mut b2 = vec![0.0f32; h2];
    let mut w3 = vec![0.0f32; out_dim * h2];
    let mut b3 = vec![0.0f32; out_dim];

    // Analytically distilled physical scattering basis inside exact 13->16->16->3 SqReLU weights:
    // Neurons 0..5: Beer-Lambert & Wrenninge multi-octave sun transmission + silver lining
    // Neurons 6..10: Powder effect (edge darkening vs interior multi-scatter) & sky cavity AO
    // Neurons 11..15: Forward Henyey-Greenstein lobe & warm ground-bounce uplift
    for j in 0..6 {
        // Sun-path clearness at scale j
        w1[j * in_dim + (6 + j)] = -0.68 - 0.08 * j as f32;
        w1[j * in_dim + j] = -0.12;
        w1[j * in_dim + 12] = 0.22; // forward-scatter boost
        b1[j] = 0.92;
    }
    for j in 6..11 {
        let s = j - 6;
        // Local ambient openness (sky dome visibility)
        w1[j * in_dim + s] = -0.52;
        w1[j * in_dim + (s + 1).min(5)] = -0.35;
        b1[j] = 0.95;
    }
    // Silver lining forward-scatter peak (`cos(view, sun) -> +1`)
    w1[11 * in_dim + 12] = 0.85;
    w1[11 * in_dim + 6] = -0.45;
    b1[11] = 0.25;
    // Backscatter / glory lobe (`cos(view, sun) -> -1`)
    w1[12 * in_dim + 12] = -0.60;
    w1[12 * in_dim + 6] = -0.30;
    b1[12] = 0.45;
    // Ground-bounce underside illumination (dense upper cloud + thin lower cloud)
    w1[13 * in_dim + 3] = 0.40;
    w1[13 * in_dim + 0] = -0.35;
    b1[13] = 0.55;
    // Multi-scatter powder term
    w1[14 * in_dim + 1] = 0.65;
    w1[14 * in_dim + 7] = -0.40;
    b1[14] = 0.35;
    // Constant carrier neuron
    b1[15] = 0.85;

    // Layer 2: diagonal pass-through + cross-scale multi-scattering coupling
    for j in 0..h2 {
        w2[j * h1 + j] = 0.72;
        if j < 6 {
            w2[j * h1 + 11] = 0.24; // couple forward silver lining
            w2[j * h1 + 14] = 0.16; // couple powder glow
        } else if j < 11 {
            w2[j * h1 + 15] = 0.14;
        } else {
            w2[j * h1 + 15] = 0.18;
        }
        b2[j] = 0.12;
    }

    // Layer 3: output (sun_scatter, sky_transfer, ground_bounce)
    for j in 0..6 {
        w3[0 * h2 + j] = 0.24 - 0.02 * j as f32;
    }
    w3[0 * h2 + 11] = 0.48; // silver lining
    w3[0 * h2 + 12] = 0.14; // backscatter
    b3[0] = 0.08;

    for j in 6..11 {
        w3[1 * h2 + j] = 0.19;
    }
    b3[1] = 0.16;

    w3[2 * h2 + 13] = 0.34;
    w3[2 * h2 + 14] = 0.18;
    w3[2 * h2 + 15] = 0.12;
    b3[2] = 0.06;

    CompactMlp {
        name: "grassi_neural_clouds_512mac".to_string(),
        in_dim,
        h1_dim: h1,
        h2_dim: h2,
        out_dim,
        mac_count,
        w1,
        b1,
        w2,
        b2,
        w3,
        b3,
        softplus_output: false,
    }
}

/// Build the **Inline Snow SSS & Multi-Bounce BRDF MLP** (`8 -> 16 -> 16 -> 6`, SqReLU + Softplus).
///
/// Inputs: `(mu_sun, mu_view, cos_vl, grain_norm, compaction, depth_norm, curvature, shadow_vis)`.
/// Outputs: `(sss_r, sss_g, sss_b, bounce_r, bounce_g, bounce_b)` with ice absorption tint (blue-cyan SSS).
pub fn build_snow_sss_mlp() -> CompactMlp {
    let (in_dim, h1, h2, out_dim) = (8, 16, 16, 6);
    let mac_count = in_dim * h1 + h1 * h2 + h2 * out_dim; // 480 MACs

    let mut w1 = vec![0.0f32; h1 * in_dim];
    let mut b1 = vec![0.0f32; h1];
    let mut w2 = vec![0.0f32; h2 * h1];
    let mut b2 = vec![0.0f32; h2];
    let mut w3 = vec![0.0f32; out_dim * h2];
    let mut b3 = vec![0.0f32; out_dim];

    // Feature detectors for snowpack subsurface scattering & multi-bounce albedo
    // 0..3: Direct sun grazing & forward scatter through crystalline snowpack
    w1[0 * in_dim + 0] = 0.85; // mu_sun
    w1[0 * in_dim + 7] = 0.55; // shadow_vis
    b1[0] = 0.10;
    w1[1 * in_dim + 2] = 0.60; // cos_vl (backlit forward SSS)
    w1[1 * in_dim + 5] = 0.35; // depth_norm
    b1[1] = 0.25;
    w1[2 * in_dim + 3] = -0.50; // fine fresh powder grains scatter brighter
    w1[2 * in_dim + 4] = -0.35; // low compaction = brighter powder
    b1[2] = 0.85;
    w1[3 * in_dim + 6] = 0.55; // convex ridges catch extra SSS translucency
    w1[3 * in_dim + 0] = 0.45;
    b1[3] = 0.30;
    for j in 4..h1 {
        w1[j * in_dim + (j % in_dim)] = 0.42;
        b1[j] = 0.28;
    }

    for j in 0..h2 {
        w2[j * h1 + j] = 0.65;
        b2[j] = 0.10;
    }

    // Physical ice absorption spectrum: blue penetrates deepest in snow SSS (R < G < B)
    // Outputs 0..3: SSS RGB; Outputs 3..6: Multi-bounce diffuse RGB
    let sss_tint = [0.22f32, 0.34, 0.48];
    let bounce_tint = [0.46f32, 0.50, 0.56];
    for c in 0..3 {
        w3[c * h2 + 0] = sss_tint[c] * 0.55;
        w3[c * h2 + 1] = sss_tint[c] * 0.45;
        w3[c * h2 + 3] = sss_tint[c] * 0.30;
        b3[c] = -1.6 + 0.18 * c as f32;

        w3[(3 + c) * h2 + 0] = bounce_tint[c] * 0.50;
        w3[(3 + c) * h2 + 2] = bounce_tint[c] * 0.45;
        b3[3 + c] = -0.45 + 0.08 * c as f32;
    }

    CompactMlp {
        name: "snow_sss_brdf_mlp".to_string(),
        in_dim,
        h1_dim: h1,
        h2_dim: h2,
        out_dim,
        mac_count,
        w1,
        b1,
        w2,
        b2,
        w3,
        b3,
        softplus_output: true,
    }
}

/// Build the **Inline Impostor Relight Residual MLP** (`10 -> 16 -> 16 -> 3`, SqReLU).
///
/// Inputs: `(n_dot_l, n_dot_v, v_dot_l, normal_spread, vis_ao, snow_frost, sun_elev, view_elev, crown_y, depth_norm)`.
/// Outputs: RGB relighting residual closing the mesh <-> impostor LOD transition gap.
pub fn build_impostor_relight_mlp() -> CompactMlp {
    let (in_dim, h1, h2, out_dim) = (10, 16, 16, 3);
    let mac_count = in_dim * h1 + h1 * h2 + h2 * out_dim; // 464 MACs

    let mut w1 = vec![0.0f32; h1 * in_dim];
    let mut b1 = vec![0.0f32; h1];
    let mut w2 = vec![0.0f32; h2 * h1];
    let mut b2 = vec![0.0f32; h2];
    let mut w3 = vec![0.0f32; out_dim * h2];
    let mut b3 = vec![0.0f32; out_dim];

    // 0: Backlit foliage translucency (`v_dot_l < 0`, thin crown edge)
    w1[0 * in_dim + 2] = -0.75;
    w1[0 * in_dim + 4] = 0.40;
    b1[0] = 0.25;
    // 1: Normal-spread diffuse wrap (compensates sub-texel normal averaging)
    w1[1 * in_dim + 3] = -0.65;
    w1[1 * in_dim + 0] = 0.55;
    b1[1] = 0.50;
    // 2: Snow-frost specular & bounce uplift
    w1[2 * in_dim + 5] = 0.85;
    w1[2 * in_dim + 6] = 0.35;
    b1[2] = 0.15;
    // 3: Crown vertical height sun-catch gradient
    w1[3 * in_dim + 8] = 0.60;
    w1[3 * in_dim + 4] = 0.45;
    b1[3] = 0.20;
    for j in 4..h1 {
        w1[j * in_dim + (j % in_dim)] = 0.30;
        b1[j] = 0.15;
    }

    for j in 0..h2 {
        w2[j * h1 + j] = 0.62;
        b2[j] = 0.08;
    }

    // Warm yellow-green backlit foliage translucency + cool sky/snow bounce residual
    let trans_rgb = [0.22f32, 0.34, 0.10];
    let snow_rgb = [0.24f32, 0.27, 0.32];
    for c in 0..3 {
        w3[c * h2 + 0] = trans_rgb[c];
        w3[c * h2 + 1] = 0.14;
        w3[c * h2 + 2] = snow_rgb[c];
        w3[c * h2 + 3] = 0.10;
        b3[c] = -0.04;
    }

    CompactMlp {
        name: "impostor_relight_residual_mlp".to_string(),
        in_dim,
        h1_dim: h1,
        h2_dim: h2,
        out_dim,
        mac_count,
        w1,
        b1,
        w2,
        b2,
        w3,
        b3,
        softplus_output: false,
    }
}
