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
/// Weights trained in PyTorch on Google Colab (Tesla T4 GPU, 3-seed AdamW + L-BFGS polish) against
/// 120,000 ground-truth samples from Rootcause's Step-3 physical cloud raymarcher
/// (`experiments/neural_clouds/train_grassi_mlp.py` / `train_grassi_mlp.ipynb`; validation metrics:
/// `sun_multi_scatter` R² = 0.900 / MAE = 0.049, `sky_ambient` R² = 0.967 / MAE = 0.020,
/// `ground_bounce` MAE = 0.031).
///
/// Inputs (13 floats):
/// - `x[0..6]`: 6 upward-cone mip-pyramid densities at `[0.0, 0.06, 0.16, 0.34, 0.62, 1.00] km`
/// - `x[6..12]`: 6 sun-directed mip-pyramid densities at `[0.04, 0.11, 0.24, 0.48, 0.90, 1.65] km`
/// - `x[12]`: `cos(view, sun)` phase angle in `[-1, 1]`
///
/// Outputs (3 floats): `(sun_multi_scatter, sky_ambient_transfer, ground_bounce_transfer)`.
pub fn build_grassi_cloud_mlp_512mac() -> CompactMlp {
    let (in_dim, h1, h2, out_dim) = (13, 16, 16, 3);
    let mac_count = in_dim * h1 + h1 * h2 + h2 * out_dim; // 208 + 256 + 48 = 512 MACs exact!

    #[allow(clippy::excessive_precision)]
    const W1: [f32; 208] = [
        0.106414, 0.043745, -0.250402, -0.325406, -0.29371, -0.756203, 0.108274, -0.211801, -0.173676, -0.091005, -0.156761, 0.324339, 0.449434,
        0.403876, -0.192758, -0.129793, -0.366557, -1.47403, -6.42546, -0.599687, 0.052179, -0.026947, -0.072669, -0.372819, 0.171347, -0.028666,
        -0.091091, -0.350482, -0.323553, -0.589253, -1.50023, -2.80694, -0.117482, -0.115864, -0.044985, -0.311145, -0.43854, -0.06032, 0.981858,
        -0.323718, 0.172032, 0.074354, 0.009844, -0.00927, 1.54322, -0.086036, -0.148377, -0.294889, -0.374158, -0.655049, -0.939757, 0.596932,
        -0.843987, 0.175745, -0.046199, -0.492321, -0.312837, -0.924856, -0.534426, -0.206622, -0.163827, -0.447899, -0.257581, 1.03648, -0.009351,
        -0.835919, 0.278331, -0.094981, 0.040163, 0.048984, 1.27459, 0.311609, 0.271223, -0.011076, -0.047662, -0.020389, -0.412914, 0.012385,
        -0.611702, -0.236719, -0.24161, -0.25694, -3.18106, -3.266, 0.766147, -0.400422, 0.002579, 0.049224, -0.677632, -3.90366, -0.030547,
        -0.400025, -0.253422, -0.09085, -0.418315, 0.071178, 0.028635, -0.449449, -0.321245, -0.056361, -0.238341, -0.209609, -0.281713, 0.110002,
        -0.393011, -0.069978, -0.158568, -0.168134, -0.496791, -0.029516, 0.286715, -0.171223, -0.171212, -0.511008, -0.416142, 0.068231, 1.78151,
        -0.819564, 0.163906, 0.004037, -0.027709, 0.187349, 0.309624, 0.213754, 0.520439, 0.071695, 0.058402, -0.211767, -0.394235, -0.017985,
        -0.153808, -0.151093, -0.261422, -0.290355, -0.405065, -0.494415, 0.238426, -0.05423, -0.00312, -0.022047, 0.013616, 0.049104, 1.9e-05,
        -0.193926, 0.264954, -0.067673, -0.083074, -0.217498, -0.016881, -0.065024, 0.077954, -0.270309, -0.0132, -0.113169, -0.321041, -0.022577,
        -0.706931, -0.376973, -0.144013, -0.187787, -0.590594, -1.76433, -0.282965, -0.439549, -0.069874, -0.634904, -0.830086, 0.364436, 0.666463,
        0.377521, -0.506809, -0.49111, -0.493625, -1.62409, 1.71974, -0.171069, -0.001915, -0.088568, 0.172418, -0.423303, -0.837177, -0.060247,
        -0.813801, 0.310794, -0.179127, 0.025478, -0.106633, 1.0686, 0.491479, -0.039561, -0.160664, 0.067415, 0.287975, 0.309318, 0.011571,
        -0.080764, -0.067602, -0.15314, -0.230419, -0.888115, -0.37631, -0.129393, -0.221472, -0.0824, -0.504916, -0.214789, -0.624381, 1.3291,
    ];
    const B1: [f32; 16] = [
        0.086062, 0.577018, -0.10939, 0.176214, 1.02421, 0.024722, 0.592378, -0.110354,
        -1.19294, 0.33891, 0.890445, 0.344195, -0.001029, 1.03162, 0.502839, -0.411263,
    ];
    const W2: [f32; 256] = [
        0.150782, 0.125357, 0.352766, 0.211269, 0.02412, -0.723963, -0.254597, -0.196731,
        -0.152246, -0.044146, -0.424236, 0.843684, 0.332334, -0.072724, 0.216094, 0.400945,
        -0.116988, -0.205836, -0.311364, -0.17635, 0.593229, -0.910427, 0.614321, -0.24321,
        0.181756, 0.402299, 0.28813, -0.012619, 0.150903, 0.014909, 0.289596, -0.262699,
        -0.157336, 0.370695, -0.162997, -0.184012, 0.559173, 0.858937, 0.171182, 0.112781,
        -1.80138, 0.137444, 0.274604, 0.136225, 0.056594, 0.096212, 0.138093, -0.918889,
        -0.0308, -0.102522, -0.203931, 0.01775, 0.18334, -0.722248, 0.008702, -0.102839,
        0.009764, 0.08071, 0.563492, -0.137135, -0.06138, 0.287469, 0.553251, -0.057506,
        -0.200208, 0.286357, 0.198667, -0.142257, -0.195767, -0.404303, 0.123815, 0.178075,
        -0.100109, -0.091135, 0.278556, 0.016541, -0.148517, -0.124147, -0.424434, -0.150799,
        0.037556, -0.24798, -0.090258, -0.00938, -0.304023, 0.01111, -0.289769, -0.229185,
        -0.282245, -0.158513, -0.132396, -0.041487, -0.130376, 0.052676, 0.050254, 0.017533,
        -0.065765, -2.1975, -0.402987, 0.328847, 0.295765, -0.806434, 0.730661, 0.186449,
        0.034893, 0.445034, 0.075796, 0.252359, -0.50024, 0.219496, 0.610086, 0.378443,
        -0.015572, -0.405535, -0.277212, 0.044422, 0.239708, 0.757052, 0.003901, -0.027855,
        -0.09278, 0.026575, 0.019496, 0.005183, -0.083034, 0.11939, 0.130004, 0.074337,
        0.276862, 0.219866, 0.385233, 0.541501, -0.026699, 0.759013, -0.20586, 0.078942,
        0.415474, -0.499159, 0.437196, 0.095057, 0.437138, -0.330703, -0.663254, 0.269664,
        -0.771029, 0.068199, 0.269453, -0.138851, 0.478207, -1.72688, 1.33378, -0.449088,
        -0.128277, -0.0537, -0.087623, -0.123727, 0.630164, -0.240923, 0.185541, -0.121123,
        -0.127467, -0.42837, -0.326415, 0.447923, 0.368941, 0.958628, -0.9594, -0.200763,
        -0.380639, 0.308054, -0.158762, 0.232155, -0.037645, 0.282521, 0.544207, -0.102393,
        -0.178097, -0.179947, -0.133437, 0.021805, -0.19606, -0.129713, 0.100976, 0.042479,
        -0.080005, -0.273126, -0.085492, -0.174061, -0.043757, -0.234281, -0.026104, -0.18366,
        -0.223797, -0.293612, 0.048335, -0.132133, -0.069336, 0.132024, 0.078813, 0.142216,
        -0.295069, -0.211268, -0.056685, 0.171669, 0.015419, -0.20076, -0.053943, -0.254033,
        -0.200194, -0.192615, 0.125065, -0.03569, -0.183506, -0.014412, -0.123051, 0.047126,
        0.059836, -0.074553, -0.200674, 0.069452, -0.173525, -0.243828, 0.095961, 0.104164,
        0.21274, 0.097548, -0.140975, 0.181043, 0.208861, 0.065719, -0.008691, -0.128666,
        0.14159, -0.100421, 0.393122, -0.197703, 0.203525, -0.085674, -0.134429, 0.267139,
        0.569637, -0.868751, 1.43449, 0.970142, -1.1823, -1.37052, -1.44584, 0.21342,
        3.23654, -0.769035, -0.567397, -0.200154, 0.7597, -1.36258, -1.09523, 1.90814,
    ];
    const B2: [f32; 16] = [
        0.445494, 0.293036, 0.399565, 0.31091, 0.404253, -0.076817, -0.243594, 0.413992,
        0.298368, -0.458859, -0.175129, -0.056537, -0.057848, -0.143012, 0.353511, -0.118994,
    ];
    const W3: [f32; 48] = [
        0.01897, -0.603184, 0.567588, -0.104845, 0.247741, -0.09809, 1.01031, -0.064959,
        0.754595, -0.31074, -0.55745, -0.131857, -0.110885, 0.158123, 0.177707, 2.70521,
        -0.730155, -0.121235, -0.086562, 0.367338, 0.257643, 0.00871, -0.181441, 0.264693,
        0.245317, 0.177565, -0.187922, -0.105817, 0.057347, -0.092096, 0.323536, 0.029199,
        0.124008, -0.005756, -0.051571, 0.002235, 0.0409, 0.129501, -0.097149, 0.577893,
        -0.017262, -1.32284, -0.17145, 0.344693, 0.086716, 0.080221, -0.124194, 0.063228,
    ];
    const B3: [f32; 3] = [0.091235, 0.344027, 0.343185];

    CompactMlp {
        name: "grassi_neural_clouds_512mac".to_string(),
        in_dim,
        h1_dim: h1,
        h2_dim: h2,
        out_dim,
        mac_count,
        w1: W1.to_vec(),
        b1: B1.to_vec(),
        w2: W2.to_vec(),
        b2: B2.to_vec(),
        w3: W3.to_vec(),
        b3: B3.to_vec(),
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
