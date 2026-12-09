// Rootcause Hemi-Octahedral Depth-Parallax Impostor Shader — Godot 4 (MultiMeshInstance3D / Spatial)
// Contract: rootcause_manifest.json + *.impostor.json (albedo_coverage, normal_spread, depth_skyvis)
shader_type spatial;
render_mode cull_disabled, depth_prepass_alpha;

uniform sampler2D albedo_atlas    : source_color, filter_linear_mipmap, repeat_disable;
uniform sampler2D normal_atlas    : hint_normal, filter_linear_mipmap, repeat_disable;
uniform sampler2D depth_vis_atlas : filter_linear_mipmap, repeat_disable;
uniform usampler2D tangram_lut    : filter_nearest, repeat_disable; // 6x896 RGBA8UI (24 B/row)
uniform bool  use_tangram6 = true;
uniform bool  use_far1 = false;
uniform float sample_guard = 0.0;
uniform float grid_side = 8.0;
uniform float alpha_cutoff = 0.45;
uniform float parallax_scale = 0.35;
uniform vec2  crop_aspect = vec2(0.85, 1.0);
uniform float bounds_radius = 7.0;

varying vec3 v_view_zup;

vec2 dir_to_hemi_oct(vec3 d) {
    d.z = max(d.z, 0.0);
    d = normalize(d + vec3(0.0, 0.0, 1e-5));
    vec2 oct = d.xy / (abs(d.x) + abs(d.y) + abs(d.z));
    return clamp(vec2(oct.x + oct.y, oct.x - oct.y) * 0.5 + 0.5, 0.0, 1.0);
}

vec3 hemi_oct_to_dir(vec2 uv) {
    vec2 p = uv * 2.0 - 1.0;
    vec2 o = vec2(0.5 * (p.x + p.y), 0.5 * (p.x - p.y));
    return normalize(vec3(o, max(0.0, 1.0 - abs(o.x) - abs(o.y))));
}

int select_tangram_row(vec3 d, float dist_r) {
    if (dist_r < 2.35 || d.z < -0.205) return -1;
    bool near_tier = dist_r < 6.0;
    vec2 uv = dir_to_hemi_oct(d);
    if (d.z < 0.0) {
        float dB = uv.y, dR = 1.0 - uv.x, dT = 1.0 - uv.y, dL = uv.x;
        int edge = 3; float t = 1.0 - uv.y;
        if (dB <= dR && dB <= dT && dB <= dL) { edge = 0; t = uv.x; }
        else if (dR <= dT && dR <= dL)        { edge = 1; t = uv.y; }
        else if (dT <= dL)                    { edge = 2; t = 1.0 - uv.x; }
        return 784 + (near_tier ? 56 : 0) + edge * 14 + min(int(floor(t * 14.0)), 13);
    }
    vec2 f = uv * 14.0;
    ivec2 s = min(ivec2(floor(f)), ivec2(13));
    vec2 l = clamp(f - vec2(s), 0.0, 1.0);
    int tri = ((uv.x >= 0.9999 && uv.y >= 0.9999) || (l.x + l.y <= 1.0)) ? 0 : 1;
    return s.y * 28 + s.x * 2 + tri + (near_tier ? 392 : 0);
}

vec2 decode_tangram6(int row, int band, int c, float guard) {
    if (row < 0) return (band > 0) ? vec2(0.0) : vec2((c == 1 || c == 2) ? 1.0 : 0.0, (c >= 2) ? 1.0 : 0.0);
    vec4 y = vec4(texelFetch(tangram_lut, ivec2(0, row), 0)) * (1.0 / 255.0);
    if (y.w <= 0.0) return (band > 0) ? vec2(0.0) : vec2((c == 1 || c == 2) ? 1.0 : 0.0, (c >= 2) ? 1.0 : 0.0);
    y = y * 1.5 - 0.25;
    vec4 e = vec4(texelFetch(tangram_lut, ivec2(band + 1, row), 0)) * (1.5 / 255.0) - 0.25;
    float h = y[band + 1] - y[band];
    if (h <= 0.0 || (e.x == e.y && e.z == e.w)) return vec2(0.0);
    bool top = c >= 2;
    vec2 edge = top ? e.zw : e.xy;
    vec2 opp  = top ? e.xy : e.zw;
    float pad = max(1.0 / 1024.0, guard);
    vec2 slope = (edge - opp) / h;
    edge += slope * pad + vec2(-1.0, 1.0) * guard * sqrt(1.0 + slope * slope);
    float mid = 0.5 * (edge.x + edge.y);
    float x = (c == 1 || c == 2) ? max(edge.y, mid) : min(edge.x, mid);
    return vec2(x, y[band + int(top)] + (top ? pad : -pad));
}

void vertex() {
    vec3 world_center = (MODEL_MATRIX * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
    vec3 to_cam_vec = CAMERA_POSITION_WORLD - world_center;
    float dist_r = length(to_cam_vec) / max(bounds_radius, 1e-4);
    vec3 to_cam = normalize(to_cam_vec);
    vec3 right = normalize(cross(vec3(0.0, 1.0, 0.0), to_cam));
    vec3 up    = normalize(cross(to_cam, right));
    // Godot Y-up RH -> Rootcause Z-up RH
    v_view_zup = normalize(vec3(to_cam.x, -to_cam.z, to_cam.y));

    vec2 uv_yup = vec2(UV.x, 1.0 - UV.y);
    if (use_tangram6) {
        int row = select_tangram_row(v_view_zup, dist_r);
        int band = int(round(UV2.x));
        int corner = int(round(UV2.y));
        if (use_far1 && row >= 0) {
            vec4 ab = vec4(texelFetch(tangram_lut, ivec2(4, row), 0)) * (3.5 / 255.0) - 1.25;
            vec4 cv = vec4(texelFetch(tangram_lut, ivec2(5, row), 0)) * (1.0 / 255.0);
            if (cv.z > 0.0) {
                vec2 C = cv.xy * 3.5 - 1.25;
                uv_yup = (corner == 0) ? ab.xy : ((corner == 1) ? ab.zw : C);
            }
        } else {
            uv_yup = decode_tangram6(row, band, corner, sample_guard);
        }
        UV = vec2(uv_yup.x, 1.0 - uv_yup.y);
    }
    vec2 quad = (uv_yup * 2.0 - 1.0) * crop_aspect * bounds_radius;
    vec3 world_pos = world_center + right * quad.x + up * quad.y;
    VERTEX = (inverse(MODEL_MATRIX) * vec4(world_pos, 1.0)).xyz;
}

void sample_view(vec2 cell, vec2 uv, vec2 ddx, vec2 ddy, out vec4 a, out vec4 n, out vec2 dv) {
    float inv_g = 1.0 / grid_side;
    vec2 base_uv = (cell + clamp(uv, 0.002, 0.998)) * inv_g;
    float depth = textureGrad(depth_vis_atlas, base_uv, ddx, ddy).r;
    vec3 cell_dir = hemi_oct_to_dir(cell / max(grid_side - 1.0, 1.0));
    vec2 para_uv = clamp(uv + (v_view_zup - cell_dir).xy * (0.5 - depth) * parallax_scale, 0.002, 0.998);
    vec2 final_uv = (cell + para_uv) * inv_g;
    a  = textureGrad(albedo_atlas, final_uv, ddx, ddy);
    n  = textureGrad(normal_atlas, final_uv, ddx, ddy);
    dv = textureGrad(depth_vis_atlas, final_uv, ddx, ddy).rg;
}

void fragment() {
    vec2 oct = dir_to_hemi_oct(v_view_zup) * (grid_side - 1.0);
    vec2 c0 = floor(oct);
    vec2 f = fract(oct);
    vec2 c1 = min(c0 + (f.x > f.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0)), vec2(grid_side - 1.0));
    vec2 c2 = min(c0 + vec2(1.0, 1.0), vec2(grid_side - 1.0));
    float w2 = min(f.x, f.y);
    float w1 = abs(f.x - f.y);
    float w0 = 1.0 - w1 - w2;

    float inv_g = 1.0 / grid_side;
    vec2 ddx = dFdx(UV) * inv_g;
    vec2 ddy = dFdy(UV) * inv_g;

    vec4 a0, a1, a2, n0, n1, n2;
    vec2 d0, d1, d2;
    sample_view(c0, UV, ddx, ddy, a0, n0, d0);
    sample_view(c1, UV, ddx, ddy, a1, n1, d1);
    sample_view(c2, UV, ddx, ddy, a2, n2, d2);

    vec4 alb = a0 * w0 + a1 * w1 + a2 * w2;
    ALPHA = alb.a;
    ALPHA_SCISSOR_THRESHOLD = alpha_cutoff;
    ALBEDO = alb.rgb;

    vec4 nrm = n0 * w0 + n1 * w1 + n2 * w2;
    vec2 dv  = d0 * w0 + d1 * w1 + d2 * w2;
    vec3 n_zup = normalize(nrm.rgb * 2.0 - 1.0);
    // Rootcause Z-up -> Godot Y-up world normal -> view space
    vec3 n_world = normalize(vec3(n_zup.x, n_zup.z, -n_zup.y));
    NORMAL = normalize((VIEW_MATRIX * vec4(n_world, 0.0)).xyz);
    ROUGHNESS = mix(0.88, 0.58, nrm.a); // normal spread softens distant highlight
    AO = clamp(0.30 + 0.70 * dv.g, 0.0, 1.0);
}
