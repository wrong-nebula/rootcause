// Rootcause — Three.js / WebGL2 Animated PBR Flowmap Water Shader
// Drives dual-phase UV advection directly from Tarboton D-infinity `TEXCOORD_1` (`uv1`)
// flow velocity vectors exported by `water_network(...)`, with Beer-Lambert depth color,
// Schlick Fresnel sky reflection, sun specular sparkle, and animated rapids/waterfall foam.
//
// Uniforms:
//   float uTime;       // elapsed seconds
//   vec3  uSunDir;     // normalized sun direction (Y-up)
//   vec3  uSkyZenith;  // upper sky linear RGB
//   vec3  uSkyHorizon; // horizon linear RGB
//   sampler2D uBaseColorMap; // Beer-Lambert depth + foam albedo texture baked into GLB

#ifdef VERTEX_SHADER
out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUv;
out vec2 vFlowVel;

void main() {
  vUv = uv;
  #ifdef USE_UV1
    vFlowVel = uv1;
  #else
    vFlowVel = vec2(0.0);
  #endif
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vNormal = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * wp;
}
#endif

#ifdef FRAGMENT_SHADER
uniform float uTime;
uniform vec3 uSunDir;
uniform vec3 uSkyZenith;
uniform vec3 uSkyHorizon;
uniform sampler2D uBaseColorMap;
uniform int uHasBaseMap;

in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUv;
in vec2 vFlowVel;
out vec4 fragColor;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

vec2 waterWaveGrad(vec2 p, float t) {
  float e = 0.08;
  float h0 = vnoise(p * 0.42 + vec2(t * 0.28, -t * 0.19)) * 0.65
           + vnoise(p * 1.15 + vec2(-t * 0.45, t * 0.34)) * 0.35;
  float hx = vnoise((p + vec2(e, 0.0)) * 0.42 + vec2(t * 0.28, -t * 0.19)) * 0.65
           + vnoise((p + vec2(e, 0.0)) * 1.15 + vec2(-t * 0.45, t * 0.34)) * 0.35;
  float hz = vnoise((p + vec2(0.0, e)) * 0.42 + vec2(t * 0.28, -t * 0.19)) * 0.65
           + vnoise((p + vec2(0.0, e)) * 1.15 + vec2(-t * 0.45, t * 0.34)) * 0.35;
  return vec2(hx - h0, hz - h0) / e;
}

void main() {
  vec3 V = normalize(cameraPosition - vWorldPos);
  vec3 N0 = normalize(vNormal);
  vec3 L = normalize(uSunDir);

  // Dual-phase flowmap advection along Tarboton D-infinity velocity (converted Z-up -> Y-up: vx, -vy)
  vec2 flow = vec2(vFlowVel.x, -vFlowVel.y);
  float speed = length(flow);
  float cycle = 0.42;
  float p0 = fract(uTime * cycle);
  float p1 = fract(uTime * cycle + 0.5);
  float blend = abs(2.0 * p0 - 1.0);

  vec2 wp = vWorldPos.xz;
  vec2 g0 = waterWaveGrad(wp - flow * p0 * 1.4, uTime);
  vec2 g1 = waterWaveGrad(wp - flow * p1 * 1.4 + vec2(17.3, 9.1), uTime);
  vec2 grad = mix(g0, g1, blend);

  float rippleAmp = 0.20 + clamp(speed * 0.08, 0.0, 0.35);
  vec3 N = normalize(N0 + vec3(-grad.x * rippleAmp, 0.0, -grad.y * rippleAmp));

  vec3 baseAlb = uHasBaseMap == 1 ? texture(uBaseColorMap, vUv).rgb : vec3(0.08, 0.26, 0.34);

  // Detect Beer-Lambert whitewater foam (high luminance / low chroma in baked water map) + slope rapids
  float luma = dot(baseAlb, vec3(0.299, 0.587, 0.114));
  float chroma = max(baseAlb.r, max(baseAlb.g, baseAlb.b)) - min(baseAlb.r, min(baseAlb.g, baseAlb.b));
  float bakedFoam = smoothstep(0.46, 0.78, luma - chroma * 0.6);
  float flowNoise = mix(
    vnoise((wp - flow * p0 * 2.2) * 0.55),
    vnoise((wp - flow * p1 * 2.2) * 0.55 + vec2(11.7, 4.3)),
    blend
  );
  float rapidFoam = smoothstep(0.55, 0.92, flowNoise + clamp(speed * 0.12, 0.0, 0.42) + (1.0 - N0.y) * 1.6);
  float foam = clamp(max(bakedFoam, rapidFoam * 0.75), 0.0, 1.0);

  // Schlick Fresnel reflection (F0 = 0.02 for water)
  float ndv = clamp(dot(N, V), 0.0, 1.0);
  float fresnel = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
  vec3 R = reflect(-V, N);
  vec3 skyRefl = mix(uSkyHorizon, uSkyZenith, clamp(R.y * 1.3 + 0.15, 0.0, 1.0));

  // Sun GGX-like tight specular sparkle + broad sheen
  vec3 H = normalize(L + V);
  float ndh = clamp(dot(N, H), 0.0, 1.0);
  float specTight = pow(ndh, 220.0) * 1.85;
  float specBroad = pow(ndh, 32.0) * 0.24;
  vec3 sunCol = vec3(1.15, 1.06, 0.94);

  float diff = clamp(dot(N, L) * 0.55 + 0.45, 0.0, 1.0);
  vec3 waterBody = baseAlb * (vec3(0.42, 0.52, 0.62) * 0.48 + sunCol * diff * 0.78);
  vec3 col = mix(waterBody, skyRefl, fresnel * (1.0 - foam * 0.85));
  col += sunCol * (specTight + specBroad) * (1.0 - foam * 0.75);

  // Aerated whitewater foam on cascades & shorelines
  vec3 foamCol = vec3(0.92, 0.96, 0.99) * (0.48 + 0.55 * diff);
  col = mix(col, foamCol, foam * 0.88);

  fragColor = vec4(col, 1.0);
}
#endif
