// Rootcause — Three.js Physical Sky & Multi-Layer Volumetric Cloud Shader (Hillaire 2020, GLSL3)
// Driven 1:1 by `*_sky.json` exported from `rootcause-atmo`.
//
// Features:
//   - Curved-Earth Rayleigh + Cornette-Shanks Mie + Chappuis Ozone tent absorption (km units)
//   - Multiple-scattering approximation + Earth shadow for twilight blue zenith & afterglow
//   - 3 volumetric cloud layers (low cumulus/stratocumulus, mid altocumulus, high cirrus)
//     with dual-lobe Henyey-Greenstein phase, Wrenninge multi-octave scattering & wind drift
//   - Solar disk + lens aureole glare scaled by cloud visibility

precision highp float;

uniform vec3 uSunDir;                 // Y-up unit vector toward sun
uniform float uSunAngularRadius;      // radians (0.004675)
uniform float uSunVisibility;         // 0..1
uniform float uExposure;              // metered HDR exposure
uniform float uTime;                  // seconds (time_s + elapsed)

// Hillaire 2020 Atmosphere (km)
uniform float uBottomRadiusKm;        // 6360.0
uniform float uAtmosphereHeightKm;    // 100.0
uniform float uViewAltitudeKm;        // 0.2
uniform vec3 uGroundAlbedo;           // (0.3, 0.3, 0.3)
uniform vec3 uRayleighScattering;     // (0.005802, 0.013558, 0.0331)
uniform float uRayleighScaleHeightKm; // 8.0
uniform float uMieScattering;         // 0.003996 * haze
uniform float uMieAbsorption;         // 0.000444 * haze
uniform float uMieScaleHeightKm;      // 1.2
uniform float uMieAnisotropy;         // 0.8
uniform vec3 uOzoneAbsorption;        // (0.0026, 0.001881, 0.00012)
uniform float uOzoneCenterKm;         // 25.0
uniform float uOzoneWidthKm;          // 30.0
uniform float uMultiScatteringFactor; // 1.0

// Multi-layer Volumetric Clouds
uniform float uLowCloudCover;
uniform float uLowCloudBaseKm;
uniform float uLowCloudThickKm;
uniform float uLowCloudSigmaT;
uniform float uLowCloudWindMps;
uniform float uLowCloudIsCumulus;

uniform float uMidCloudCover;
uniform float uMidCloudBaseKm;
uniform float uMidCloudThickKm;
uniform float uMidCloudWindMps;

uniform float uHighCloudCover;
uniform float uHighCloudBaseKm;
uniform float uHighCloudWindMps;

uniform vec2 uWindDirXZ;
uniform float uCloudGForward;
uniform float uCloudGBack;
uniform float uCloudLobeBlend;

varying vec3 vWorldDir;

const float PI_VAL = 3.14159265359;

vec2 raySphere(vec3 ro, vec3 rd, float radius) {
  float b = dot(ro, rd);
  float c = dot(ro, ro) - radius * radius;
  float disc = b * b - c;
  if (disc < 0.0) return vec2(-1.0);
  float s = sqrt(disc);
  return vec2(-b - s, -b + s);
}

float phaseRayleigh(float cosT) {
  return (3.0 / (16.0 * PI_VAL)) * (1.0 + cosT * cosT);
}

float phaseMie(float cosT, float g) {
  float g2 = g * g;
  float k = (3.0 / (8.0 * PI_VAL)) * (1.0 - g2) / (2.0 + g2);
  return k * (1.0 + cosT * cosT) / pow(max(1.0 + g2 - 2.0 * g * cosT, 1e-5), 1.5);
}

float phaseHG(float cosT, float g) {
  float g2 = g * g;
  return (1.0 - g2) / (4.0 * PI_VAL * pow(max(1.0 + g2 - 2.0 * g * cosT, 1e-5), 1.5));
}

void sampleMedium(float hKm, out vec3 scatR, out float scatM, out vec3 ext) {
  float h = max(hKm, 0.0);
  float rd = exp(-h / max(uRayleighScaleHeightKm, 0.1));
  float md = exp(-h / max(uMieScaleHeightKm, 0.1));
  float halfW = max(uOzoneWidthKm * 0.5, 0.5);
  float od = max(0.0, 1.0 - abs(h - uOzoneCenterKm) / halfW);
  scatR = uRayleighScattering * rd;
  scatM = uMieScattering * md;
  ext = scatR + vec3((uMieScattering + uMieAbsorption) * md) + uOzoneAbsorption * od;
}

vec3 opticalTransmittance(vec3 ro, vec3 rd) {
  float topR = uBottomRadiusKm + uAtmosphereHeightKm;
  vec2 hitGround = raySphere(ro, rd, uBottomRadiusKm);
  if (hitGround.x > 0.0) return vec3(0.0);
  vec2 hitTop = raySphere(ro, rd, topR);
  float tMax = max(hitTop.y, 0.0);
  const int STEPS = 8;
  float dt = tMax / float(STEPS);
  vec3 tau = vec3(0.0);
  for (int i = 0; i < STEPS; i++) {
    vec3 p = ro + rd * ((float(i) + 0.5) * dt);
    float h = length(p) - uBottomRadiusKm;
    vec3 sr; float sm; vec3 ex;
    sampleMedium(h, sr, sm, ex);
    tau += ex * dt;
  }
  return exp(-tau);
}

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float vnoise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

float fbm2(vec2 p) {
  float s = 0.0;
  float a = 0.5;
  for (int i = 0; i < 4; i++) {
    s += a * vnoise2(p);
    p = p * 2.04 + vec2(7.3, -4.1);
    a *= 0.5;
  }
  return s;
}

vec2 windCoords(vec2 xzKm, float windMps, float tS) {
  vec2 w = normalize(uWindDirXZ + vec2(1e-5, 0.0));
  vec2 perp = vec2(-w.y, w.x);
  return vec2(dot(xzKm, w) - windMps * tS * 1e-3, dot(xzKm, perp));
}

vec4 evalCloudLayer(
  vec3 rd, vec3 sunDir, vec3 sunCol, vec3 skyAmb, float cosT,
  float baseKm, float thickKm, float sigmaT, float cover, float windMps,
  float freq, float streak, float tS
) {
  if (cover <= 0.02 || rd.y <= 0.01) return vec4(0.0, 0.0, 0.0, 1.0);
  float tMid = (baseKm + 0.5 * thickKm - uViewAltitudeKm) / max(rd.y, 0.02);
  if (tMid <= 0.0 || tMid > 140.0) return vec4(0.0, 0.0, 0.0, 1.0);

  vec2 hitXZ = rd.xz * tMid;
  vec2 uv = windCoords(hitXZ, windMps, tS);
  vec2 q = vec2(uv.x * freq / streak, uv.y * freq);
  float warp = fbm2(q * 0.65) * 0.55;
  float shape = fbm2(q + vec2(warp, -warp));
  float detail = fbm2(q * 2.8 + vec2(tS * 0.002, 0.0));
  float thresh = mix(0.76, 0.24, clamp(cover, 0.0, 1.0));
  float dens = smoothstep(thresh, thresh + 0.24, shape * 0.78 + detail * 0.22);
  if (dens <= 0.001) return vec4(0.0, 0.0, 0.0, 1.0);
  dens *= 1.0 - smoothstep(45.0, 130.0, tMid);

  vec2 sUv = windCoords(hitXZ + sunDir.xz * (thickKm / max(sunDir.y, 0.25)) * 0.45, windMps, tS);
  vec2 sq = vec2(sUv.x * freq / streak, sUv.y * freq);
  float sShape = fbm2(sq + vec2(warp * 0.5, -warp * 0.5));
  float sDens = smoothstep(thresh, thresh + 0.24, sShape);

  float tauView = dens * sigmaT * (thickKm / max(rd.y, 0.15)) * 0.14;
  float tauSun = (dens * 0.4 + sDens * 0.9) * sigmaT * thickKm * 0.12;
  float trans = exp(-tauView);

  vec3 direct = vec3(0.0);
  float aE = 1.0, bS = 1.0, cP = 1.0;
  for (int oct = 0; oct < 3; oct++) {
    float ph = mix(phaseHG(cosT, uCloudGBack * cP), phaseHG(cosT, uCloudGForward * cP), uCloudLobeBlend);
    direct += sunCol * (bS * ph * exp(-tauSun * aE));
    aE *= 0.4;
    bS *= 0.7;
    cP *= 0.5;
  }
  float baseShade = mix(0.48, 1.0, smoothstep(0.0, 0.65, shape));
  vec3 lit = direct * 3.2 + skyAmb * (0.9 * baseShade);
  return vec4(lit * (1.0 - trans), trans);
}

void main() {
  vec3 rd = normalize(vWorldDir);
  vec3 sunDir = normalize(uSunDir);

  vec3 ro = vec3(0.0, uBottomRadiusKm + uViewAltitudeKm, 0.0);
  float topR = uBottomRadiusKm + uAtmosphereHeightKm;
  vec2 hitTop = raySphere(ro, rd, topR);
  vec2 hitGround = raySphere(ro, rd, uBottomRadiusKm);

  bool hitsGround = hitGround.x > 0.0;
  float tMax = hitsGround ? hitGround.x : max(hitTop.y, 0.0);

  float cosT = dot(rd, sunDir);
  float phR = phaseRayleigh(cosT);
  float phM = phaseMie(cosT, uMieAnisotropy);

  const int STEPS = 16;
  float dt = tMax / float(STEPS);
  vec3 trans = vec3(1.0);
  vec3 inscatter = vec3(0.0);
  for (int i = 0; i < STEPS; i++) {
    float t = (float(i) + 0.5) * dt;
    vec3 p = ro + rd * t;
    float h = length(p) - uBottomRadiusKm;
    vec3 sr; float sm; vec3 ex;
    sampleMedium(h, sr, sm, ex);
    vec3 tSun = opticalTransmittance(p, sunDir);
    vec3 ms = (sr + vec3(sm)) * (0.085 * uMultiScatteringFactor) * (0.35 + 0.65 * max(sunDir.y + 0.15, 0.0));
    vec3 sTot = (sr * phR + vec3(sm * phM)) * tSun + ms;
    vec3 stepT = exp(-ex * dt);
    vec3 integ = (sTot - sTot * stepT) / max(ex, vec3(1e-6));
    inscatter += trans * integ;
    trans *= stepT;
  }

  if (hitsGround) {
    vec3 pG = ro + rd * hitGround.x;
    vec3 nG = normalize(pG);
    vec3 tSunG = opticalTransmittance(pG, sunDir);
    float ndl = max(dot(nG, sunDir), 0.0);
    vec3 groundRad = (uGroundAlbedo / PI_VAL) * (tSunG * ndl + vec3(0.06, 0.09, 0.14) * max(sunDir.y + 0.1, 0.02));
    inscatter += trans * groundRad;
  }

  vec3 sunTrans = opticalTransmittance(ro, sunDir);
  vec3 skyAmb = mix(vec3(0.015, 0.025, 0.055), vec3(0.14, 0.21, 0.34), clamp(sunDir.y * 2.5 + 0.25, 0.0, 1.0));

  if (!hitsGround && rd.y > 0.005) {
    float cloudTrans = 1.0;
    vec3 cloudRad = vec3(0.0);

    vec4 ci = evalCloudLayer(rd, sunDir, sunTrans, skyAmb, cosT, uHighCloudBaseKm, 0.6, 1.6, uHighCloudCover, uHighCloudWindMps, 0.11, 3.8, uTime);
    cloudRad = cloudRad * ci.a + ci.rgb;
    cloudTrans *= ci.a;

    vec4 ac = evalCloudLayer(rd, sunDir, sunTrans, skyAmb, cosT, uMidCloudBaseKm, uMidCloudThickKm, 14.0, uMidCloudCover, uMidCloudWindMps, 0.42, 1.4, uTime);
    cloudRad = cloudRad * ac.a + ac.rgb;
    cloudTrans *= ac.a;

    float lowFreq = mix(0.24, 0.36, uLowCloudIsCumulus);
    float lowStreak = mix(1.8, 1.0, uLowCloudIsCumulus);
    vec4 lo = evalCloudLayer(rd, sunDir, sunTrans, skyAmb, cosT, uLowCloudBaseKm, uLowCloudThickKm, uLowCloudSigmaT, uLowCloudCover, uLowCloudWindMps, lowFreq, lowStreak, uTime);
    cloudRad = cloudRad * lo.a + lo.rgb;
    cloudTrans *= lo.a;

    float horFade = smoothstep(0.0, 0.14, rd.y);
    inscatter = inscatter * mix(1.0, cloudTrans, horFade) + cloudRad * horFade;

    float ang = acos(clamp(cosT, -1.0, 1.0));
    float disk = smoothstep(uSunAngularRadius * 1.15, uSunAngularRadius * 0.85, ang);
    float glare = 2.0 * exp(-ang / 0.045) + 0.05 / (1.0 + (ang / 0.12) * (ang / 0.12));
    inscatter += sunTrans * (disk * 45.0 * cloudTrans + glare * 0.08 * uSunVisibility);
  }

  vec3 linearCol = max(inscatter * uExposure, vec3(0.0));
  gl_FragColor = vec4(linearCol, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
