/**
 * Rootcause — Three.js Physical Sky & Multi-Layer Volumetric Cloud Rig (Hillaire 2020).
 *
 * Consumes `*_sky.json` exported from `rootcause` (`--out sky,world_bundle,manifest --target three_js`
 * or WASM `rc.exportBytes(name, "sky_json")`) and configures:
 *   1. Physical Hillaire 2020 Rayleigh/Mie/Ozone + 3-layer volumetric cloud sky dome (`threejs_sky.glsl`)
 *   2. Matching `DirectionalLight` (sun azimuth/elevation, transmitted colour, cloud-attenuated energy)
 *   3. Matching `HemisphereLight` (zenith/ground irradiance from sky SH)
 *   4. Optional `FogExp2` aerial/mist haze + ACES Filmic tonemapping
 */

export const SKY_VERT_GLSL = `
varying vec3 vWorldDir;
void main() {
  vWorldDir = position;
  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
  vec4 clip = projectionMatrix * mvPos;
  gl_Position = clip.xyww;
}
`;

/** Convert a Rootcause sky vector into Three.js Y-up RH coordinates. */
function toThreeDir(THREE, skyData, targetKey, canonKey, fallback) {
  const target = skyData?.target;
  if ((target === "three_js" || target === "godot4") && Array.isArray(skyData?.[targetKey])) {
    const a = skyData[targetKey];
    return new THREE.Vector3(a[0], a[1], a[2]).normalize();
  }
  const c = skyData?.[canonKey];
  if (Array.isArray(c) && c.length >= 3) {
    return new THREE.Vector3(c[0], c[2], -c[1]).normalize();
  }
  return new THREE.Vector3(fallback[0], fallback[1], fallback[2]).normalize();
}

/** Build the uniform dictionary for `shaders/threejs_sky.glsl` from a `*_sky.json` payload. */
export function buildPhysicalSkyUniforms(THREE, skyParams) {
  const sun = skyParams?.sun || {};
  const atmo = skyParams?.atmosphere || {};
  const clouds = skyParams?.clouds || {};
  const layers = Array.isArray(clouds.layers) ? clouds.layers : [];

  const sunDir = toThreeDir(THREE, { ...sun, target: skyParams?.target }, "direction_target", "direction_canonical", [0.42, 0.55, -0.72]);
  const windDir = toThreeDir(THREE, { ...clouds, target: skyParams?.target }, "wind_direction_target", "wind_direction_canonical", [0.342, 0.0, -0.94]);

  let lowBase = 2.1, lowThick = 1.4, lowSigma = 32.0, lowWind = 9.0, lowIsCumulus = 1.0;
  let midBase = 4.2, midThick = 0.45, midWind = 16.0;
  let highBase = 8.5, highWind = 32.0;

  for (const l of layers) {
    if (l.kind === "cumulus" || l.kind === "stratocumulus") {
      lowBase = l.base_altitude_km ?? lowBase;
      lowThick = l.thickness_km ?? lowThick;
      lowSigma = l.extinction_per_km ?? lowSigma;
      lowWind = l.wind_mps ?? lowWind;
      lowIsCumulus = l.kind === "cumulus" ? 1.0 : 0.0;
    } else if (l.kind === "altocumulus") {
      midBase = l.base_altitude_km ?? midBase;
      midThick = l.thickness_km ?? midThick;
      midWind = l.wind_mps ?? midWind;
    } else if (l.kind === "cirrus") {
      highBase = l.base_altitude_km ?? highBase;
      highWind = l.wind_mps ?? highWind;
    }
  }

  const ga = atmo.ground_albedo_rgb || [0.3, 0.3, 0.3];
  const rayleigh = atmo.rayleigh_scattering_per_km || [0.005802, 0.013558, 0.0331];
  const ozone = atmo.ozone_absorption_per_km || [0.0026, 0.001881, 0.00012];

  return {
    uSunDir: { value: sunDir },
    uSunAngularRadius: { value: sun.angular_radius_rad ?? 0.004675 },
    uSunVisibility: { value: sun.sun_visibility ?? 1.0 },
    uExposure: { value: sun.exposure ?? 4.6 },
    uTime: { value: skyParams?.time_s ?? 0.0 },

    uBottomRadiusKm: { value: atmo.bottom_radius_km ?? 6360.0 },
    uAtmosphereHeightKm: { value: atmo.atmosphere_height_km ?? 100.0 },
    uViewAltitudeKm: { value: atmo.view_altitude_km ?? 0.2 },
    uGroundAlbedo: { value: new THREE.Vector3(ga[0], ga[1], ga[2]) },
    uRayleighScattering: { value: new THREE.Vector3(rayleigh[0], rayleigh[1], rayleigh[2]) },
    uRayleighScaleHeightKm: { value: atmo.rayleigh_scale_height_km ?? 8.0 },
    uMieScattering: { value: atmo.mie_scattering_per_km ?? 0.003996 },
    uMieAbsorption: { value: atmo.mie_absorption_per_km ?? 0.000444 },
    uMieScaleHeightKm: { value: atmo.mie_scale_height_km ?? 1.2 },
    uMieAnisotropy: { value: atmo.mie_anisotropy ?? 0.8 },
    uOzoneAbsorption: { value: new THREE.Vector3(ozone[0], ozone[1], ozone[2]) },
    uOzoneCenterKm: { value: atmo.ozone_center_km ?? 25.0 },
    uOzoneWidthKm: { value: atmo.ozone_width_km ?? 30.0 },
    uMultiScatteringFactor: { value: atmo.multi_scattering_factor ?? 1.0 },

    uLowCloudCover: { value: clouds.low_cover ?? 0.0 },
    uLowCloudBaseKm: { value: lowBase },
    uLowCloudThickKm: { value: lowThick },
    uLowCloudSigmaT: { value: lowSigma },
    uLowCloudWindMps: { value: lowWind },
    uLowCloudIsCumulus: { value: lowIsCumulus },

    uMidCloudCover: { value: clouds.mid_cover ?? 0.0 },
    uMidCloudBaseKm: { value: midBase },
    uMidCloudThickKm: { value: midThick },
    uMidCloudWindMps: { value: midWind },

    uHighCloudCover: { value: clouds.high_cover ?? 0.0 },
    uHighCloudBaseKm: { value: highBase },
    uHighCloudWindMps: { value: highWind },

    uWindDirXZ: { value: new THREE.Vector2(windDir.x, windDir.z).normalize() },
    uCloudGForward: { value: clouds.phase_g_forward ?? 0.8 },
    uCloudGBack: { value: clouds.phase_g_back ?? -0.3 },
    uCloudLobeBlend: { value: clouds.phase_lobe_blend ?? 0.7 },
  };
}

/**
 * Create a live physical sky dome + sync existing (or newly created) lights and fog in a Three.js scene.
 *
 * @param {object} THREE - The `three` namespace.
 * @param {object} skyParams - Parsed JSON from `*_sky.json`.
 * @param {string} fragmentShader - GLSL source from `shaders/threejs_sky.glsl`.
 * @param {object} [opts] - Optional `{ scene, renderer, sunLight, hemiLight, radius }`.
 */
export function createRootcausePhysicalSky(THREE, skyParams, fragmentShader, opts = {}) {
  const uniforms = buildPhysicalSkyUniforms(THREE, skyParams);
  const material = new THREE.ShaderMaterial({
    vertexShader: SKY_VERT_GLSL,
    fragmentShader,
    uniforms,
    side: THREE.BackSide,
    depthWrite: false,
    depthTest: true,
    fog: false,
  });

  const radius = opts.radius ?? 2400;
  const skyMesh = new THREE.Mesh(new THREE.SphereGeometry(radius, 32, 20), material);
  skyMesh.name = "RootcausePhysicalSky";
  skyMesh.frustumCulled = false;
  skyMesh.renderOrder = -1000;

  const scene = opts.scene || null;
  if (scene) scene.add(skyMesh);

  let sunLight = opts.sunLight || null;
  let hemiLight = opts.hemiLight || null;
  if (scene && !sunLight) {
    sunLight = new THREE.DirectionalLight(0xffffff, 2.2);
    sunLight.castShadow = true;
    scene.add(sunLight);
  }
  if (scene && !hemiLight) {
    hemiLight = new THREE.HemisphereLight(0xcbe2ff, 0x3b352c, 0.95);
    scene.add(hemiLight);
  }

  function applyParams(nextParams) {
    const nextU = buildPhysicalSkyUniforms(THREE, nextParams);
    for (const [k, v] of Object.entries(nextU)) {
      if (uniforms[k]) uniforms[k].value = v.value;
    }

    const sun = nextParams?.sun || {};
    const fog = nextParams?.fog || {};
    const sunDir = uniforms.uSunDir.value;

    if (sunLight) {
      const dist = 160;
      sunLight.position.copy(sunDir).multiplyScalar(dist);
      const col = sun.color_linear || [1.0, 0.96, 0.9];
      sunLight.color.setRGB(col[0], col[1], col[2], THREE.LinearSRGBColorSpace);
      const elev = sun.elevation_deg ?? 30.0;
      const vis = sun.sun_visibility ?? 1.0;
      const strength = sun.sun_strength ?? 1.0;
      sunLight.intensity = elev < -0.5 ? 0.0 : Math.max(0.08, strength * (0.25 + 0.75 * vis) * 2.6);
    }

    if (hemiLight) {
      const amb = sun.ambient_srgb || sun.sky_zenith_srgb || [0.45, 0.63, 0.86];
      const ga = nextParams?.atmosphere?.ground_albedo_rgb || [0.3, 0.3, 0.3];
      hemiLight.color.setRGB(amb[0], amb[1], amb[2], THREE.SRGBColorSpace);
      hemiLight.groundColor.setRGB(ga[0] * 0.55, ga[1] * 0.52, ga[2] * 0.48, THREE.LinearSRGBColorSpace);
      hemiLight.intensity = Math.max(0.35, (sun.ambient_strength ?? 0.55) * 1.9);
    }

    if (scene) {
      const extraMist = fog.extra_mist_density_per_m ?? 0.0;
      const fogCol = fog.fog_inscattering_srgb || sun.sky_horizon_srgb || [0.7, 0.78, 0.88];
      if (extraMist > 1e-5) {
        const c = new THREE.Color().setRGB(fogCol[0], fogCol[1], fogCol[2], THREE.SRGBColorSpace);
        scene.fog = new THREE.FogExp2(c, Math.min(0.03, extraMist * 1.4));
      } else {
        scene.fog = null;
      }
    }

    if (opts.renderer) {
      opts.renderer.toneMapping = THREE.ACESFilmicToneMapping;
      opts.renderer.toneMappingExposure = 1.05;
    }
  }

  applyParams(skyParams);

  return {
    skyMesh,
    uniforms,
    sunLight,
    hemiLight,
    applyParams,
    /** Advance cloud wind advection by `dtSeconds` and keep dome centred on `camera`. */
    update(dtSeconds, camera) {
      uniforms.uTime.value += dtSeconds;
      if (camera) skyMesh.position.copy(camera.position);
    },
    dispose() {
      if (skyMesh.parent) skyMesh.parent.remove(skyMesh);
      skyMesh.geometry.dispose();
      material.dispose();
    },
  };
}
