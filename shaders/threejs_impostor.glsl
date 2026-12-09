// Rootcause Hemi-Octahedral Depth-Parallax Impostor Shader — Three.js (WebGL2 / GLSL 300 es)
// Contract: rootcause_manifest.json + *.impostor.json (albedo_coverage, normal_spread, depth_skyvis, tangram_lut_bin)
// Features: Tangram 6+1 (3 stacked trapezoids + 1-tri Far1 LOD, 896-row 6x896 RGBA8UI LUT),
//           3-view barycentric hemi-octahedral blend, dilated depth parallax with unshifted-UV mip gradients,
//           SmartImposter normal-spread shading parity, sky visibility AO, and GTA6 8-strip vertex unpack.

// === VERTEX SHADER (WebGL2 / GLSL 300 es) ===
/*
uniform usampler2D uCutoutLut;    // 6x896 RGBA8UI (24 B/row = 21,504 B): Tangram 6 + Far1 LUT
uniform float      uGridSide;
uniform vec2       uCropAspect;
uniform float      uBoundsRadius;
uniform float      uSampleGuard;  // 0.0 when MSAA off; 0.405 / min(w*Pxx, h*Pyy) for 4x MSAA
uniform bool       uUseFar1;      // true when screen height < 18 px
in vec2            aPatchCorner;  // Tangram6: (band 0..2, corner 0..3); Far1: (0, corner 0..3)
out vec2           vLocalUv;
out vec3           vViewDirLocal;

// Unpack one band [0..7] from GTA6 8-strip packed uvec2 -> vec2(left01, right01)
vec2 unpackStripBand(uvec2 packed, int band) {
    uint word = (band < 4) ? packed.x : packed.y;
    uint shift = uint(band & 3) * 8u;
    uint b = (word >> shift) & 0xFFu;
    return vec2(float(b & 0x0Fu), float((b >> 4u) & 0x0Fu)) / 15.0;
}

vec4 tangramLut(int col, int row) {
    return vec4(texelFetch(uCutoutLut, ivec2(col, row), 0)) * (1.0 / 255.0);
}

vec2 fallbackCardUV(int band, int c) {
    if (band > 0) return vec2(0.0); // hardware-collapsed
    return vec2((c == 1 || c == 2) ? 1.0 : 0.0, (c >= 2) ? 1.0 : 0.0);
}

int selectTangramRow(vec3 dZup, float distOverR) {
    if (distOverR < 2.35 || dZup.z < -0.205) return -1;
    bool isNear = distOverR < 6.0;
    vec3 u = normalize(vec3(dZup.xy, max(dZup.z, 0.0)) + vec3(0.0, 0.0, 1e-5));
    vec2 oct = u.xy / (abs(u.x) + abs(u.y) + abs(u.z));
    vec2 uv = clamp(vec2(oct.x + oct.y, oct.x - oct.y) * 0.5 + 0.5, 0.0, 1.0);
    if (dZup.z < 0.0) {
        float dB = uv.y, dR = 1.0 - uv.x, dT = 1.0 - uv.y, dL = uv.x;
        int edge = 3; float t = 1.0 - uv.y;
        if (dB <= dR && dB <= dT && dB <= dL) { edge = 0; t = uv.x; }
        else if (dR <= dT && dR <= dL)        { edge = 1; t = uv.y; }
        else if (dT <= dL)                    { edge = 2; t = 1.0 - uv.x; }
        int seg = min(int(floor(t * 14.0)), 13);
        return 784 + (isNear ? 56 : 0) + edge * 14 + seg;
    }
    vec2 f = uv * 14.0;
    ivec2 s = min(ivec2(floor(f)), ivec2(13));
    vec2 l = clamp(f - vec2(s), 0.0, 1.0);
    int tri = ((uv.x >= 0.9999 && uv.y >= 0.9999) || (l.x + l.y <= 1.0)) ? 0 : 1;
    return s.y * 28 + s.x * 2 + tri + (isNear ? 392 : 0);
}

// Tangram 6: 3 stacked trapezoids (12 verts, 2..6 active tris) with 1/1024 seam pad & MSAA slope guard
vec2 decodeTangram6(int row, int band, int c, float guard, out bool ok) {
    if (row < 0) { ok = false; return fallbackCardUV(band, c); }
    vec4 y = tangramLut(0, row);
    ok = y.w > 0.0;
    if (!ok) return fallbackCardUV(band, c);
    y = y * 1.5 - 0.25;
    vec4 e = tangramLut(band + 1, row) * 1.5 - 0.25;
    float h = y[band + 1] - y[band];
    if (h <= 0.0 || (e.x == e.y && e.z == e.w)) return vec2(0.0); // hardware-collapsed quad
    bool top = c >= 2;
    vec2 edge = top ? e.zw : e.xy;
    vec2 opp  = top ? e.xy : e.zw;
    float pad = max(1.0 / 1024.0, guard);
    vec2 slope = (edge - opp) / h;
    edge += slope * pad;
    edge += vec2(-1.0, 1.0) * guard * sqrt(1.0 + slope * slope);
    float mid = 0.5 * (edge.x + edge.y);
    float x = (c == 1 || c == 2) ? max(edge.y, mid) : min(edge.x, mid);
    return vec2(x, y[band + int(top)] + (top ? pad : -pad));
}

// Far1: 1-triangle conservative enclosing cutout for screen height < 18 px (corners [A,B,C,C])
vec2 decodeFar1(int row, int c, out bool ok) {
    if (row < 0) { ok = false; return fallbackCardUV(0, c); }
    vec4 ab = tangramLut(4, row) * 3.5 - 1.25;
    vec4 cv = tangramLut(5, row);
    ok = cv.z > 0.0;
    if (!ok) return fallbackCardUV(0, c);
    vec2 C = cv.xy * 3.5 - 1.25;
    return (c == 0) ? ab.xy : ((c == 1) ? ab.zw : C);
}

void main() {
    vec3 worldCenter = (modelMatrix * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
    vec3 toCamVec = cameraPosition - worldCenter;
    float distOverR = length(toCamVec) / max(uBoundsRadius, 1e-4);
    vec3 toCam = normalize(toCamVec);
    vec3 right = normalize(cross(vec3(0.0, 1.0, 0.0), toCam));
    vec3 up    = normalize(cross(toCam, right));
    vViewDirLocal = normalize(vec3(toCam.x, -toCam.z, toCam.y)); // Y-up -> Rootcause Z-up

    int row = selectTangramRow(vViewDirLocal, distOverR);
    bool ok;
    vec2 uvYup = uUseFar1
        ? decodeFar1(row, int(aPatchCorner.y), ok)
        : decodeTangram6(row, int(aPatchCorner.x), int(aPatchCorner.y), uSampleGuard, ok);
    vLocalUv = vec2(uvYup.x, 1.0 - uvYup.y); // convert Y-up Tangram UV -> top-down atlas cell UV
    vec2 quad = (uvYup * 2.0 - 1.0) * uCropAspect * uBoundsRadius;
    vec3 worldPos = worldCenter + right * quad.x + up * quad.y;
    gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);
}
*/

// === FRAGMENT SHADER ===
precision highp float;

uniform sampler2D uAlbedoAtlas;   // RGB = color-bled albedo, A = coverage-preserving alpha
uniform sampler2D uNormalAtlas;   // RGB = world normal (0..1), A = normal spread |avg_n|
uniform sampler2D uDepthVisAtlas; // R = dilated depth, G = sky visibility, B = normal spread
uniform float     uGridSide;
uniform float     uAlphaCutoff;
uniform float     uParallaxScale;
uniform vec3      uSunDir;        // Normalized sun direction (canonical Z-up)
uniform vec3      uSunColor;
uniform vec3      uSkyColor;

varying vec2 vLocalUv;
varying vec3 vViewDirLocal;

vec2 dirToHemiOct(vec3 d) {
    d.z = max(d.z, 0.0);
    d = normalize(d + vec3(0.0, 0.0, 1e-5));
    vec2 oct = d.xy / (abs(d.x) + abs(d.y) + abs(d.z));
    vec2 uv = vec2(oct.x + oct.y, oct.x - oct.y);
    return clamp(uv * 0.5 + 0.5, 0.0, 1.0);
}

vec3 hemiOctToDir(vec2 uv) {
    vec2 p = uv * 2.0 - 1.0;
    vec2 o = vec2(0.5 * (p.x + p.y), 0.5 * (p.x - p.y));
    float z = max(0.0, 1.0 - abs(o.x) - abs(o.y));
    return normalize(vec3(o, z));
}

void sampleImpostorView(
    vec2 cellIdx, vec2 localUv, vec2 ddx, vec2 ddy, vec3 viewDir,
    out vec4 albedoCov, out vec4 normalSpread, out vec2 depthVis
) {
    float invGrid = 1.0 / uGridSide;
    vec2 baseUv = (cellIdx + clamp(localUv, 0.002, 0.998)) * invGrid;
    vec3 dv = textureGrad(uDepthVisAtlas, baseUv, ddx, ddy).rgb;
    float depth = dv.r;

    // Per-fragment dilated depth parallax (Krutenyuk 2026: keep unshifted-UV gradients ddx/ddy!)
    vec3 cellDir = hemiOctToDir(cellIdx / max(uGridSide - 1.0, 1.0));
    vec3 delta = viewDir - cellDir;
    vec2 paraUv = clamp(localUv + delta.xy * (0.5 - depth) * uParallaxScale, 0.002, 0.998);
    vec2 finalUv = (cellIdx + paraUv) * invGrid;

    albedoCov    = textureGrad(uAlbedoAtlas, finalUv, ddx, ddy);
    normalSpread = textureGrad(uNormalAtlas, finalUv, ddx, ddy);
    depthVis     = textureGrad(uDepthVisAtlas, finalUv, ddx, ddy).rg;
}

void main() {
    vec2 oct = dirToHemiOct(vViewDirLocal) * (uGridSide - 1.0);
    vec2 cell0 = floor(oct);
    vec2 f = fract(oct);
    vec2 cell1 = min(cell0 + (f.x > f.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0)), vec2(uGridSide - 1.0));
    vec2 cell2 = min(cell0 + vec2(1.0, 1.0), vec2(uGridSide - 1.0));

    float w2 = min(f.x, f.y);
    float w1 = abs(f.x - f.y);
    float w0 = 1.0 - w1 - w2;

    float invGrid = 1.0 / uGridSide;
    vec2 ddx = dFdx(vLocalUv) * invGrid;
    vec2 ddy = dFdy(vLocalUv) * invGrid;

    vec4 a0, a1, a2, n0, n1, n2;
    vec2 d0, d1, d2;
    sampleImpostorView(cell0, vLocalUv, ddx, ddy, vViewDirLocal, a0, n0, d0);
    sampleImpostorView(cell1, vLocalUv, ddx, ddy, vViewDirLocal, a1, n1, d1);
    sampleImpostorView(cell2, vLocalUv, ddx, ddy, vViewDirLocal, a2, n2, d2);

    vec4 alb = a0 * w0 + a1 * w1 + a2 * w2;
    if (alb.a < uAlphaCutoff) discard;

    vec4 nrmPacked = n0 * w0 + n1 * w1 + n2 * w2;
    vec2 dv = d0 * w0 + d1 * w1 + d2 * w2;
    vec3 N = normalize(nrmPacked.rgb * 2.0 - 1.0);
    float normalSpread = clamp(nrmPacked.a, 0.15, 1.0);
    float skyVis = dv.g;

    // SmartImposter lighting parity: shorten diffuse normal by normalSpread + backlit translucency
    float ndl = dot(N, normalize(uSunDir)) * normalSpread;
    float diff = clamp(ndl * 0.65 + 0.35, 0.0, 1.0);
    float trans = max(-ndl, 0.0) * 0.30;
    vec3 lit = alb.rgb * (uSkyColor * (0.35 + 0.65 * skyVis) + uSunColor * (diff + trans));
    gl_FragColor = vec4(lit, 1.0);
}
