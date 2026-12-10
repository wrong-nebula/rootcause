import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RootcauseWorkerClient } from "../pkg/rootcause-worker.mjs";
import { createRootcausePhysicalSky } from "../integrations/threejs/rootcause_sky.mjs";

const PRESETS = [
  {
    id: "pine_full",
    label: "1. Scots Pine — Blueprint + Quigley Wind + Tangram 6+1",
    script: `units("m"); seed(42); target("three_js");
pine = tree(species="scots_pine", age=0.88, height=15.0, season="summer", seed=42)
  | guide_blueprint(demo=true)
  | auto_rig(beam="habel", preload="sag_free", buckling_margin=4.0)
  | wind(mode="skinned", mean_mps=6.5, gust_mps=12.0, duration_s=4.0)
  | impostor(views=64, cell_px=64, proxy="tangram6", parallax=true, coverage_mips=true)`,
  },
  {
    id: "beech_autumn",
    label: "2. European Beech — Autumn Canopy + Gust Wind",
    script: `units("m"); seed(7); target("three_js");
beech = tree(species="european_beech", age=0.82, height=14.0, season="autumn", seed=7)
  | auto_rig(beam="habel", preload="sag_free")
  | wind(mode="skinned", mean_mps=5.5, gust_mps=11.0, duration_s=4.0)`,
  },
  {
    id: "banana_wind",
    label: "3. Mature Banana — Torn Fronds + Ennos Torsion",
    script: `units("m"); seed(11); target("three_js");
banana = tree(species="banana", age=0.90, height=5.8, season="summer", seed=11)
  | auto_rig(beam="habel", preload="sag_free")
  | wind(mode="skinned", mean_mps=6.0, gust_mps=12.5, duration_s=4.0)`,
  },
  {
    id: "fjord_rock",
    label: "4. Fjord Overhang — Watertight Geology + 3D Moss",
    script: `units("m"); seed(7); target("three_js");
fjord = rock(preset="fjord_overhang", size_m=4.2, joints=3, moss=0.62, burial=0.22, res=32, seed=7)`,
  },
  {
    id: "sandstone_hypbr",
    label: "5. Red Sandstone — Strata + hypbr Material Card",
    script: `units("m"); seed(19); target("three_js");
outcrop = rock(preset="sandstone", size_m=4.6, joints=3, moss=0.14, burial=0.24, res=32, seed=19)
  | strata(strike=65.0, dip=28.0, bed_m=0.55, undercut=0.45)
  | material("red_sandstone")`,
  },
  {
    id: "alpine_pad",
    label: "6. Alpine Massif — Analytical Erosion + Forma Pad",
    script: `units("m"); seed(101); target("three_js");
alpine = uplift_ridge(size=64, cell_m=4.0, peak_m=120.0, azimuth=28.0, seed=101)
  | erode_analytical(time_myr=0.8, stages=16)
  | soil_creep(years=300.0)
  | detail_zero_drift(amp_m=1.4)
  | stamp_pad(x=0.0, y=0.0, width_m=28.0, length_m=20.0, yaw_deg=18.0, age_years=100.0)`,
  },
  {
    id: "barchan_dunes",
    label: "7. Barchan Dunes — KSH Aeolian + Swift-Hohenberg Ripples",
    script: `units("m"); seed(31); target("three_js");
dunes = desert_dunes(preset="barchan", size=64, cell_m=3.5, steps=36, wind_deg=20.0, seed=31)
  | ripples_pde(steps=50, amp_m=0.08, wind_deg=20.0)`,
  },
  {
    id: "coupled_world",
    label: "8. Coupled Alpine World — Terrain + Cliffs + Eco + Snow + Clouds",
    script: `units("m"); seed(42); target("three_js");
alpine = uplift_ridge(size=48, cell_m=5.0, peak_m=140.0, azimuth=24.0, seed=42)
  | erode_analytical(time_myr=0.7, stages=14)
  | soil_creep(years=250.0)
cliffs = extract_cliffs(terrain="alpine", lithology="limestone", min_slope=34.0, max_cliffs=4, size_m=14.0, moss=0.35)
forest = ecosystem(terrain="alpine", biome="alpine_timberline", years=60, density=1.0, cliffs="cliffs")
snow = snow_field(terrain="alpine", depth_m=1.4, wind_deg=35.0, whiteout=0.65)
sky = neural_clouds(coverage=0.55, sun_elev=26.0, sun_az=130.0)`,
  },
  {
    id: "alpine_valley_50k",
    label: "9. Alpine Valley World Composer — Rivers, Lake, Cliffs & 50k Tangram Forest",
    autoWorld: true,
    script: `units("m"); seed(42); target("three_js");
alpine = uplift_ridge(size=64, cell_m=5.0, peak_m=150.0, azimuth=28.0, seed=42)
  | erode_analytical(time_myr=0.85, stages=16)
  | soil_creep(years=280.0)
  | detail_zero_drift(amp_m=1.2)
water = water_network(terrain="alpine", river_thresh=0.032, lake_height_m=7.5, waterfall_deg=22.0)
cliffs = extract_cliffs(terrain="alpine", lithology="limestone", min_slope=35.0, max_cliffs=4, size_m=14.0, moss=0.45)
forest = ecosystem(terrain="alpine", biome="temperate", years=65, density=1.2, cliffs="cliffs")
pine = tree(species="scots_pine", age=0.85, height=13.5, season="summer", seed=42)
  | impostor(views=64, cell_px=64, proxy="tangram6", parallax=true, coverage_mips=true)`,
  },
  {
    id: "arboretum",
    label: "10. Botanical Arboretum — Redwood, Birch, Maple, Willow & Understory",
    script: `units("m"); seed(19); target("three_js");
redwood = tree(species="coastal_redwood", age=0.92, height=26.0, season="summer", seed=19)
birch = tree(species="silver_birch", age=0.85, height=12.5, season="autumn", seed=23)
maple = tree(species="japanese_maple", age=0.90, height=5.2, season="autumn", seed=29)
willow = tree(species="weeping_willow", age=0.88, height=11.5, season="summer", seed=31)
fern = understory(species="fern", age=0.90, height=0.95, seed=37)
shrub = understory(species="alpine_shrub", age=0.85, height=1.1, seed=41)
grass = understory(species="tussock_grass", age=0.90, height=0.72, season="autumn", seed=43)`,
  },
  {
    id: "streaming_2x2",
    label: "11. 2x2 Seamless Streaming Alpine Basin (0m Edge Seam + Flow Water)",
    autoWorld: true,
    script: `units("m"); seed(42); target("three_js");
t00 = world_tile(tx=0, ty=0, size=49, cell_m=5.0, peak_m=165.0, erode_stages=8)
t10 = world_tile(tx=1, ty=0, size=49, cell_m=5.0, peak_m=165.0, erode_stages=8)
t01 = world_tile(tx=0, ty=1, size=49, cell_m=5.0, peak_m=165.0, erode_stages=8)
t11 = world_tile(tx=1, ty=1, size=49, cell_m=5.0, peak_m=165.0, erode_stages=8)
water = water_network(terrain="t00", river_thresh=0.032, lake_height_m=12.0, waterfall_deg=22.0)
forest = ecosystem(terrain="t00", biome="temperate", years=55, density=1.1)
pine = tree(species="scots_pine", age=0.85, height=13.5, season="summer", seed=42)
  | impostor(views=64, cell_px=64, proxy="tangram6", parallax=true, coverage_mips=true)`,
  },
  {
    id: "annual_growth",
    label: "12. Annual tree growth — Light, energy and structural load",
    script: `units("m"); seed(42); target("three_js");
beech = tree("european_beech", growth="annual", years=60)`,
  },
  {
    id: "oak_elm_spruce",
    label: "13. Live Oak, American Elm and Norway Spruce",
    script: `units("m"); seed(42); target("three_js");
live_oak = tree("live_oak", age=1, height=25)
american_elm = tree("american_elm", age=1, height=23)
norway_spruce = tree("norway_spruce", age=1, height=15)`,
  },
  {
    id: "larch_magnolia",
    label: "14. European Larch and Southern Magnolia",
    script: `units("m"); seed(42); target("three_js");
larch = grow_tree("european_larch", years=60)
magnolia = grow_tree("southern_magnolia", years=60)`,
  },
  {
    id: "smart_imposter_pine",
    label: "15. SmartImposter 1-Box RT Stand-In — 12-Tri Dual-Depth Raymarch",
    autoSmart: true,
    script: `units("m"); seed(42); target("three_js");
pine_rt = tree(species="scots_pine", age=0.88, height=15.0, season="summer", seed=42)
  | smart_impostor(grid_side=8, cell_px=64)`,
  },
  {
    id: "biome_mangroves",
    label: "16. WWF Biome 14 — Coastal Mangroves + Turquoise Lagoon & Causeway",
    script: `units("m"); seed(42); target("three_js");
mangroves = biome_world(biome="14_mangroves", weather="fair", grid_size=65, tex_res=256)`,
  },
  {
    id: "directed_desert_sahara",
    label: "17. directed-desert — Sahara KSH Slip-Face Erg + Journey Optics",
    script: `units("m"); seed(42); target("three_js");
sahara = biome_world(biome="13_desert", desert_sub="sahara_dunes", weather="fair", grid_size=65, tex_res=256)`,
  },
  {
    id: "biome_winter_conifer",
    label: "18. Hero Winter Conifer — Alpine Snowpack + Feathery Spruces",
    script: `units("m"); seed(42); target("three_js");
winter_alps = biome_world(biome="05_temperate_conifer", weather="winter_snow", snow_load=0.72, grid_size=65, tex_res=256)`,
  },
  {
    id: "planet_taiga_64n",
    label: "19. Planetary Globe Tile — 64°N, 26°E Auto-Classified Boreal Taiga",
    script: `units("m"); seed(42); target("three_js");
taiga_64n = planet_tile(lat=64.0, lon=26.0, elev_m=240.0, weather="cloudy", grid_size=65, tex_res=256)`,
  },
  {
    id: "biome_coastal_headland",
    label: "20. Coastal Headland — Physical Hillaire Sky + Basalt Sea Cliffs & Ocean",
    script: `units("m"); seed(42); target("three_js");
headland = biome_world(biome="15_coastal_headland", weather="fair", sun_elev=14.0, sun_az=200.0, size=65, tex_res=256)`,
  },
];

// DOM refs
const els = {
  wasmStatus: document.getElementById("wasm-status"),
  evalTime: document.getElementById("eval-time"),
  btnUndo: document.getElementById("btn-undo"),
  btnRedo: document.getElementById("btn-redo"),
  presetSelect: document.getElementById("preset-select"),
  pipeEditor: document.getElementById("pipe-editor"),
  errorBanner: document.getElementById("error-banner"),
  btnEval: document.getElementById("btn-eval"),
  btnSpec: document.getElementById("btn-spec"),
  assetCount: document.getElementById("asset-count"),
  assetPills: document.getElementById("asset-pills"),
  lintPill: document.getElementById("lint-pill"),
  telemetryGrid: document.getElementById("telemetry-grid"),
  btnExportExtra: document.getElementById("btn-export-extra"),
  canvas: document.getElementById("three-canvas"),
  meshModeGroup: document.getElementById("mesh-mode-group"),
  btnModeTangram: document.getElementById("btn-mode-tangram"),
  btnModeFar1: document.getElementById("btn-mode-far1"),
  btnModeSmart: document.getElementById("btn-mode-smart"),
  btnModeWorld: document.getElementById("btn-mode-world"),
  biomeSelect: document.getElementById("biome-select"),
  desertSubSelect: document.getElementById("desert-sub-select"),
  weatherSelect: document.getElementById("weather-select"),
  snowLoadSlider: document.getElementById("snow-load-slider"),
  snowLoadVal: document.getElementById("snow-load-val"),
  btnGenBiome: document.getElementById("btn-gen-biome"),
  planetLat: document.getElementById("planet-lat"),
  planetLon: document.getElementById("planet-lon"),
  planetElev: document.getElementById("planet-elev"),
  btnGenPlanet: document.getElementById("btn-gen-planet"),
  btnWireframe: document.getElementById("btn-wireframe"),
  btnOrbit: document.getElementById("btn-orbit"),
  btnResetCam: document.getElementById("btn-reset-cam"),
  envGroup: document.getElementById("env-group"),
  windBar: document.getElementById("wind-bar"),
  forestBar: document.getElementById("forest-bar"),
  forestCountGroup: document.getElementById("forest-count-group"),
  forestCutoutGroup: document.getElementById("forest-cutout-group"),
  forestPerf: document.getElementById("forest-perf"),
  btnWindPlay: document.getElementById("btn-wind-play"),
  windSpeed: document.getElementById("wind-speed"),
  windSpeedVal: document.getElementById("wind-speed-val"),
  windMeta: document.getElementById("wind-meta"),
  viewportInfo: document.getElementById("viewport-info"),
  diagButtons: document.getElementById("diag-buttons"),
  diagGallery: document.getElementById("diag-gallery"),
  wgslGroup: document.getElementById("wgsl-group"),
  wgslCode: document.getElementById("wgsl-code"),
  btnCopyWgsl: document.getElementById("btn-copy-wgsl"),
  jsonViewer: document.getElementById("json-viewer"),
  specModal: document.getElementById("spec-modal"),
  specContent: document.getElementById("spec-content"),
  btnCloseSpec: document.getElementById("btn-close-spec"),
};

// App state
let rc = null;
let currentAssets = [];
let activeAsset = null;
let activeInspect = null;
let activeMeshMode = "lod0";
let wireframe = false;
let autoOrbit = false;
let windPlaying = true;
let windSpeed = 1.0;
let currentExtraExport = null;
let diagUrls = [];
let forestCountSetting = "eco"; // "eco" | "5000" | "20000" | "50000"
let forestCutoutMode = "tangram_far1"; // "tangram_far1" | "tangram6" | "quad"
let worldForestMaterials = [];
let worldWaterMaterials = [];
let smartImposterMaterials = [];
let physicalSkyRig = null;
let cachedSkyFragGlsl = null;
let waterElapsedS = 0;
let fpsFrames = 0;
let fpsAccum = 0;
let fpsLastTime = performance.now();

// Three.js scene setup
const renderer = new THREE.WebGLRenderer({
  canvas: els.canvas,
  antialias: true,
  powerPreference: "high-performance",
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x131922);

const camera = new THREE.PerspectiveCamera(40, 1, 0.05, 5000);
camera.position.set(16, 12, 18);

const controls = new OrbitControls(camera, els.canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.07;

// Studio lighting rig
const hemiLight = new THREE.HemisphereLight(0xcbe2ff, 0x3b352c, 0.95);
scene.add(hemiLight);

const sunLight = new THREE.DirectionalLight(0xfff4e2, 2.2);
sunLight.position.set(28, 42, 24);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(1024, 1024);
sunLight.shadow.bias = -0.0005;
scene.add(sunLight);

const rimLight = new THREE.DirectionalLight(0x7ca6d8, 0.55);
rimLight.position.set(-24, 16, -26);
scene.add(rimLight);

// Ground grid & subtle disc
const gridHelper = new THREE.GridHelper(60, 30, 0x2c384a, 0x1a222e);
gridHelper.position.y = -0.01;
scene.add(gridHelper);

const assetRoot = new THREE.Group();
scene.add(assetRoot);

const gltfLoader = new GLTFLoader();
let mixer = null;
const clock = new THREE.Clock();

function clearPhysicalSky() {
  if (physicalSkyRig) {
    physicalSkyRig.dispose();
    physicalSkyRig = null;
  }
  scene.fog = null;
}

async function syncPhysicalSkyForAsset(name) {
  if (!rc || !name) {
    clearPhysicalSky();
    return;
  }
  try {
    const skyBytes = await rc.exportBytes(name, "sky_json");
    const skyParams = JSON.parse(new TextDecoder().decode(skyBytes));
    if (!cachedSkyFragGlsl) {
      const shBytes = await rc.exportBytes(name, "threejs_sky_glsl");
      cachedSkyFragGlsl = new TextDecoder().decode(shBytes);
    }
    if (physicalSkyRig) {
      physicalSkyRig.applyParams(skyParams);
    } else {
      physicalSkyRig = createRootcausePhysicalSky(THREE, skyParams, cachedSkyFragGlsl, {
        scene,
        renderer,
        sunLight,
        hemiLight,
      });
    }
  } catch {
    clearPhysicalSky();
  }
}

function applyEnvPreset(env) {
  clearPhysicalSky();
  if (env === "clear_day") {
    scene.background = new THREE.Color(0x131b26);
    hemiLight.color.setHex(0xcbe2ff);
    hemiLight.groundColor.setHex(0x3b352c);
    hemiLight.intensity = 0.95;
    sunLight.color.setHex(0xfff4e2);
    sunLight.intensity = 2.25;
    sunLight.position.set(28, 42, 24);
    rimLight.intensity = 0.55;
  } else if (env === "golden_hour") {
    scene.background = new THREE.Color(0x1c1715);
    hemiLight.color.setHex(0xffd2a6);
    hemiLight.groundColor.setHex(0x2e231c);
    hemiLight.intensity = 0.78;
    sunLight.color.setHex(0xffb46b);
    sunLight.intensity = 2.6;
    sunLight.position.set(40, 16, 22);
    rimLight.color.setHex(0x7590c9);
    rimLight.intensity = 0.45;
  } else {
    scene.background = new THREE.Color(0x181d22);
    hemiLight.color.setHex(0xdce6f2);
    hemiLight.groundColor.setHex(0x4a4f54);
    hemiLight.intensity = 1.45;
    sunLight.color.setHex(0xeef4fa);
    sunLight.intensity = 0.95;
    sunLight.position.set(16, 48, 12);
    rimLight.intensity = 0.65;
  }
}

function resizeViewport() {
  const rect = els.canvas.parentElement.getBoundingClientRect();
  const w = Math.max(1, Math.floor(rect.width));
  const h = Math.max(1, Math.floor(rect.height));
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
}
new ResizeObserver(resizeViewport).observe(els.canvas.parentElement);

function animate() {
  requestAnimationFrame(animate);
  const now = performance.now();
  const dt = Math.min(clock.getDelta(), 0.1);
  waterElapsedS += dt;
  if (mixer && windPlaying) {
    mixer.update(dt * windSpeed);
  }
  if (worldWaterMaterials.length > 0) {
    for (const m of worldWaterMaterials) {
      if (m.uniforms.uTime) m.uniforms.uTime.value = waterElapsedS;
    }
  }
  if (worldForestMaterials.length > 0) {
    const vpH = els.canvas.clientHeight || 600;
    const projY = camera.projectionMatrix.elements[5];
    for (const m of worldForestMaterials) {
      if (m.uniforms.uViewportHeight) m.uniforms.uViewportHeight.value = vpH;
      if (m.uniforms.uProjY) m.uniforms.uProjY.value = projY;
    }
  }
  if (smartImposterMaterials.length > 0) {
    const sd = sunLight.position.clone().normalize();
    // Three.js Y-up -> Rootcause canonical Z-up: (x, -z, y)
    const sunZ = new THREE.Vector3(sd.x, -sd.z, sd.y).normalize();
    for (const m of smartImposterMaterials) {
      if (m.uniforms.uSunDir) m.uniforms.uSunDir.value.copy(sunZ);
    }
  }
  controls.autoRotate = autoOrbit;
  controls.autoRotateSpeed = 1.3;
  controls.update();
  if (physicalSkyRig) {
    physicalSkyRig.update(dt, camera);
  }
  renderer.render(scene, camera);

  fpsFrames += 1;
  fpsAccum += now - fpsLastTime;
  fpsLastTime = now;
  if (fpsAccum >= 450) {
    const avgMs = fpsAccum / fpsFrames;
    const fps = Math.round(1000 / Math.max(avgMs, 0.1));
    if (activeMeshMode === "world") {
      els.forestPerf.textContent = `${fps} FPS (${avgMs.toFixed(1)} ms)`;
    }
    fpsFrames = 0;
    fpsAccum = 0;
  }
}
animate();

function frameObject(obj) {
  const box = new THREE.Box3().setFromObject(obj);
  if (box.isEmpty()) return;
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z, 0.5);
  const dist = (maxDim / (2 * Math.tan((camera.fov * Math.PI) / 360))) * 1.45;

  camera.near = Math.max(0.02, dist * 0.005);
  camera.far = Math.max(500, dist * 12);
  camera.updateProjectionMatrix();

  camera.position.set(center.x + dist * 0.68, center.y + dist * 0.46, center.z + dist * 0.72);
  controls.target.copy(center);
  controls.update();

  // Scale reference grid cleanly to asset footprint
  const gridScale = Math.max(0.25, Math.min(12, maxDim / 20));
  gridHelper.scale.setScalar(gridScale);
  gridHelper.position.y = box.min.y - 0.01;

  // Adjust shadow frustum
  const s = maxDim * 0.9;
  sunLight.shadow.camera.left = -s;
  sunLight.shadow.camera.right = s;
  sunLight.shadow.camera.top = s;
  sunLight.shadow.camera.bottom = -s;
  sunLight.shadow.camera.near = 0.5;
  sunLight.shadow.camera.far = maxDim * 6;
  sunLight.shadow.camera.updateProjectionMatrix();
}

function clearAssetRoot() {
  if (mixer) {
    mixer.stopAllAction();
    mixer = null;
  }
  while (assetRoot.children.length > 0) {
    const child = assetRoot.children[0];
    assetRoot.remove(child);
    child.traverse((n) => {
      if (n.geometry) n.geometry.dispose();
      if (n.material) {
        const mats = Array.isArray(n.material) ? n.material : [n.material];
        for (const m of mats) {
          if (m.map) m.map.dispose();
          m.dispose();
        }
      }
    });
  }
}

function applyWireframeFlag() {
  assetRoot.traverse((n) => {
    if (n.isMesh && n.material && !n.userData.isCutoutOverlay) {
      const mats = Array.isArray(n.material) ? n.material : [n.material];
      for (const m of mats) m.wireframe = wireframe;
    }
  });
}

async function pngBytesToTexture(pngBytes, isSrgb = false) {
  const blob = new Blob([pngBytes], { type: "image/png" });
  const bmp = await createImageBitmap(blob);
  const tex = new THREE.Texture(bmp);
  tex.flipY = false; // PNG row 0 is top of atlas cell, matching Rootcause baker & Tangram UV
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.colorSpace = isSrgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

const TANGRAM_VERT_GLSL3 = `
uniform sampler2D uCutoutLut;    // 6x896 RGBA8 normalized (24 B/row = 21,504 B)
uniform vec2      uCropAspect;
uniform float     uBoundsRadius;
uniform vec3      uWorldCenter;
uniform bool      uUseFar1;
in vec2 aPatchCorner;
out vec2 vLocalUv;
out vec3 vViewDirLocal;

vec4 tangramLut(int col, int row) {
  return texelFetch(uCutoutLut, ivec2(col, row), 0);
}

vec2 fallbackCardUV(int band, int c) {
  if (band > 0) return vec2(0.0);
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
    return 784 + (isNear ? 56 : 0) + edge * 14 + min(int(floor(t * 14.0)), 13);
  }
  vec2 f = uv * 14.0;
  ivec2 s = min(ivec2(floor(f)), ivec2(13));
  vec2 l = clamp(f - vec2(s), 0.0, 1.0);
  int tri = ((uv.x >= 0.9999 && uv.y >= 0.9999) || (l.x + l.y <= 1.0)) ? 0 : 1;
  return s.y * 28 + s.x * 2 + tri + (isNear ? 392 : 0);
}

vec2 decodeTangram6(int row, int band, int c) {
  if (row < 0) return fallbackCardUV(band, c);
  vec4 y = tangramLut(0, row);
  if (y.w <= 0.0) return fallbackCardUV(band, c);
  y = y * 1.5 - 0.25;
  vec4 e = tangramLut(band + 1, row) * 1.5 - 0.25;
  float h = y[band + 1] - y[band];
  if (h <= 0.0 || (e.x == e.y && e.z == e.w)) return vec2(0.0);
  bool top = c >= 2;
  vec2 edge = top ? e.zw : e.xy;
  vec2 opp  = top ? e.xy : e.zw;
  float pad = 1.0 / 1024.0;
  vec2 slope = (edge - opp) / h;
  edge += slope * pad;
  float mid = 0.5 * (edge.x + edge.y);
  float x = (c == 1 || c == 2) ? max(edge.y, mid) : min(edge.x, mid);
  return vec2(x, y[band + int(top)] + (top ? pad : -pad));
}

vec2 decodeFar1(int row, int c) {
  if (row < 0) return fallbackCardUV(0, c);
  vec4 ab = tangramLut(4, row) * 3.5 - 1.25;
  vec4 cv = tangramLut(5, row);
  if (cv.z <= 0.0) return fallbackCardUV(0, c);
  vec2 C = cv.xy * 3.5 - 1.25;
  return (c == 0) ? ab.xy : ((c == 1) ? ab.zw : C);
}

void main() {
  vec3 toCamVec = cameraPosition - uWorldCenter;
  float distOverR = length(toCamVec) / max(uBoundsRadius, 1e-4);
  vec3 toCam = normalize(toCamVec);
  vec3 worldUp = abs(toCam.y) > 0.995 ? vec3(0.0, 0.0, -1.0) : vec3(0.0, 1.0, 0.0);
  vec3 right = normalize(cross(worldUp, toCam));
  vec3 up    = normalize(cross(toCam, right));
  vViewDirLocal = normalize(vec3(toCam.x, -toCam.z, toCam.y)); // Three Y-up -> Rootcause Z-up

  int row = selectTangramRow(vViewDirLocal, distOverR);
  vec2 uvYup = uUseFar1
    ? decodeFar1(row, int(aPatchCorner.y))
    : decodeTangram6(row, int(aPatchCorner.x), int(aPatchCorner.y));
  vLocalUv = vec2(uvYup.x, 1.0 - uvYup.y);
  vec2 quad = (uvYup * 2.0 - 1.0) * uCropAspect * uBoundsRadius;
  vec3 worldPos = uWorldCenter + right * quad.x + up * quad.y;
  gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);
}
`;

const TANGRAM_FRAG_GLSL3 = `
precision highp float;
uniform sampler2D uAlbedoAtlas;
uniform sampler2D uNormalAtlas;
uniform sampler2D uDepthVisAtlas;
uniform float uGridSide;
uniform float uParallaxScale;
uniform vec3  uSunDir;
in vec2 vLocalUv;
in vec3 vViewDirLocal;
out vec4 fragColor;

vec2 dirToHemiOct(vec3 d) {
  d.z = max(d.z, 0.0);
  d = normalize(d + vec3(0.0, 0.0, 1e-5));
  vec2 oct = d.xy / (abs(d.x) + abs(d.y) + abs(d.z));
  return clamp(vec2(oct.x + oct.y, oct.x - oct.y) * 0.5 + 0.5, 0.0, 1.0);
}

vec3 hemiOctToDir(vec2 uv) {
  vec2 p = uv * 2.0 - 1.0;
  vec2 o = vec2(0.5 * (p.x + p.y), 0.5 * (p.x - p.y));
  return normalize(vec3(o, max(0.0, 1.0 - abs(o.x) - abs(o.y))));
}

void sampleView(vec2 cellIdx, vec2 localUv, vec3 viewDir, out vec4 alb, out vec4 nrm, out vec2 dv) {
  float invG = 1.0 / uGridSide;
  vec2 baseUv = (cellIdx + clamp(localUv, 0.002, 0.998)) * invG;
  float depth = texture(uDepthVisAtlas, baseUv).r;
  vec3 cellDir = hemiOctToDir(cellIdx / max(uGridSide - 1.0, 1.0));
  vec2 paraUv = clamp(localUv + (viewDir - cellDir).xy * (0.5 - depth) * uParallaxScale, 0.002, 0.998);
  vec2 finalUv = (cellIdx + paraUv) * invG;
  alb = texture(uAlbedoAtlas, finalUv);
  nrm = texture(uNormalAtlas, finalUv);
  dv  = texture(uDepthVisAtlas, finalUv).rg;
}

void main() {
  vec2 oct = dirToHemiOct(vViewDirLocal) * (uGridSide - 1.0);
  vec2 c0 = floor(oct);
  vec2 f = fract(oct);
  vec2 c1 = min(c0 + (f.x > f.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0)), vec2(uGridSide - 1.0));
  vec2 c2 = min(c0 + vec2(1.0, 1.0), vec2(uGridSide - 1.0));
  float w2 = min(f.x, f.y);
  float w1 = abs(f.x - f.y);
  float w0 = 1.0 - w1 - w2;

  vec4 a0, a1, a2, n0, n1, n2;
  vec2 d0, d1, d2;
  sampleView(c0, vLocalUv, vViewDirLocal, a0, n0, d0);
  sampleView(c1, vLocalUv, vViewDirLocal, a1, n1, d1);
  sampleView(c2, vLocalUv, vViewDirLocal, a2, n2, d2);

  vec4 alb = a0 * w0 + a1 * w1 + a2 * w2;
  if (alb.a < 0.42) discard;

  vec4 nrm = n0 * w0 + n1 * w1 + n2 * w2;
  vec2 dv  = d0 * w0 + d1 * w1 + d2 * w2;
  vec3 N = normalize(nrm.rgb * 2.0 - 1.0);
  float spread = clamp(nrm.a, 0.2, 1.0);
  float ndl = dot(N, normalize(uSunDir)) * spread;
  float diff = clamp(ndl * 0.65 + 0.35, 0.0, 1.0);
  float trans = max(-ndl, 0.0) * 0.28;
  vec3 lit = alb.rgb * (vec3(0.42, 0.48, 0.56) * (0.38 + 0.62 * dv.g) + vec3(1.15, 1.08, 0.96) * (diff + trans));
  fragColor = vec4(lit, 1.0);
}
`;

const TANGRAM_WIRE_FRAG_GLSL3 = `
precision highp float;
uniform vec3 uWireColor;
out vec4 fragColor;
void main() {
  fragColor = vec4(uWireColor, 0.82);
}
`;

/**
 * Live WebGL2 1-Box SmartImposter Raymarcher (12-triangle tight off-center AABB stand-in).
 * Mirrors `crates/rootcause-impostor/src/smart_aabb.rs` & WGSL/MSL/HLSL RT shaders directly in Three.js!
 */
async function loadLiveSmartImposter(name, refitCamera = false) {
  const [manifestBytes, albedoBytes, normalBytes, depthBytes] = await Promise.all([
    rc.exportBytes(name, "smart_impostor_json"),
    rc.exportBytes(name, "smart_impostor_albedo_png"),
    rc.exportBytes(name, "smart_impostor_normal_png"),
    rc.exportBytes(name, "smart_impostor_depth_png"),
  ]);
  const manifest = JSON.parse(new TextDecoder().decode(manifestBytes));
  const [albedoTex, normalTex, depthTex] = await Promise.all([
    pngBytesToTexture(albedoBytes, false),
    pngBytesToTexture(normalBytes, false),
    pngBytesToTexture(depthBytes, false),
  ]);
  for (const t of [albedoTex, normalTex, depthTex]) {
    t.minFilter = THREE.NearestFilter;
    t.magFilter = THREE.NearestFilter;
    t.generateMipmaps = false;
    t.flipY = false;
    t.needsUpdate = true;
  }

  const mn = manifest.aabb_min || [-4, -4, 0];
  const mx = manifest.aabb_max || [4, 4, 12];
  const bc = manifest.pivot_offset || [0.5 * (mn[0] + mx[0]), 0.5 * (mn[1] + mx[1]), 0.5 * (mn[2] + mx[2])];
  const R = manifest.bounds_radius_m || 7.5;
  const gridSide = manifest.grid_side || 8;

  // Canonical Z-up (x, y, z) -> Three.js Y-up (x, z, -y)
  const sx = Math.max(0.2, mx[0] - mn[0]);
  const sy = Math.max(0.2, mx[2] - mn[2]);
  const sz = Math.max(0.2, mx[1] - mn[1]);
  const geom = new THREE.BoxGeometry(sx, sy, sz);
  geom.translate(bc[0], bc[2], -bc[1]);

  const sd = sunLight.position.clone().normalize();
  const sunZ = new THREE.Vector3(sd.x, -sd.z, sd.y).normalize();
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    transparent: false,
    depthWrite: true,
    uniforms: {
      uAlbedoCov: { value: albedoTex },
      uNormalTrans: { value: normalTex },
      uDepthThick: { value: depthTex },
      uAabbMin: { value: new THREE.Vector3(mn[0], mn[1], mn[2]) },
      uAabbMax: { value: new THREE.Vector3(mx[0], mx[1], mx[2]) },
      uBoundsCenter: { value: new THREE.Vector3(bc[0], bc[1], bc[2]) },
      uBoundsRadius: { value: R },
      uGridSide: { value: gridSide },
      uSunDir: { value: sunZ },
      uSnowLoad: { value: Number(els.snowLoadSlider?.value || 0) },
    },
    vertexShader: `
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      precision highp float;
      uniform sampler2D uAlbedoCov;
      uniform sampler2D uNormalTrans;
      uniform sampler2D uDepthThick;
      uniform vec3 uAabbMin;
      uniform vec3 uAabbMax;
      uniform vec3 uBoundsCenter;
      uniform float uBoundsRadius;
      uniform float uGridSide;
      uniform vec3 uSunDir;
      uniform float uSnowLoad;
      varying vec3 vWorldPos;

      vec2 intersectAABB(vec3 ro, vec3 rd, vec3 bmin, vec3 bmax) {
        vec3 invD = 1.0 / (rd + vec3(1e-7));
        vec3 t0 = (bmin - ro) * invD;
        vec3 t1 = (bmax - ro) * invD;
        vec3 tmin = min(t0, t1);
        vec3 tmax = max(t0, t1);
        float tEnter = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
        float tExit = min(min(tmax.x, tmax.y), tmax.z);
        return vec2(tEnter, tExit);
      }

      vec2 dirToHemiOct(vec3 d) {
        vec3 n = normalize(vec3(d.x, d.y, max(d.z, 0.0)));
        float denom = abs(n.x) + abs(n.y) + n.z;
        vec2 p = denom > 1e-6 ? n.xy / denom : vec2(0.0);
        return vec2(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
      }

      vec3 hemiOctToDir(vec2 uv) {
        vec2 e = uv * 2.0 - 1.0;
        vec2 p = vec2(0.5 * (e.x + e.y), 0.5 * (e.x - e.y));
        float z = max(0.0, 1.0 - abs(p.x) - abs(p.y));
        return normalize(vec3(p.x, p.y, z));
      }

      void main() {
        // Three.js Y-up -> Rootcause Z-up: (x, -z, y)
        vec3 ro = vec3(cameraPosition.x, -cameraPosition.z, cameraPosition.y);
        vec3 wpZ = vec3(vWorldPos.x, -vWorldPos.z, vWorldPos.y);
        vec3 rd = normalize(wpZ - ro);

        vec2 tt = intersectAABB(ro, rd, uAabbMin, uAabbMax);
        if (tt.y <= tt.x + 1e-4) discard;

        vec3 viewQuery = normalize(vec3(-rd.x, -rd.y, max(-rd.z, 0.02)));
        vec2 oct = dirToHemiOct(viewQuery);
        float gMax = max(1.0, uGridSide - 1.0);
        vec2 gCell = clamp(floor(oct * gMax + 0.5), vec2(0.0), vec2(gMax));
        vec3 vDir = hemiOctToDir(gCell / gMax);
        vec3 upRef = abs(vDir.z) > 0.985 ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0);
        vec3 right = normalize(cross(upRef, vDir));
        vec3 up = normalize(cross(vDir, right));

        const int STEPS = 20;
        float invGrid = 1.0 / uGridSide;
        float tol = 0.042;
        bool hit = false;
        vec3 col = vec3(0.0);

        for (int s = 0; s <= STEPS; s++) {
          float frac = float(s) / float(STEPS);
          float t = mix(tt.x, tt.y, frac);
          vec3 p = ro + rd * t;
          vec3 rel = p - uBoundsCenter;
          float u = (dot(rel, right) / uBoundsRadius) * 0.5 + 0.5;
          float v = 0.5 - (dot(rel, up) / uBoundsRadius) * 0.5;
          if (u < 0.0 || u >= 1.0 || v < 0.0 || v >= 1.0) continue;

          vec2 atlasUv = (gCell + clamp(vec2(u, v), 0.01, 0.99)) * invGrid;
          vec4 albCov = texture2D(uAlbedoCov, atlasUv);
          if (albCov.a < 0.43) continue;

          vec4 dts = texture2D(uDepthThick, atlasUv);
          float zSample = clamp((uBoundsRadius - dot(rel, vDir)) / (2.0 * uBoundsRadius), 0.0, 1.0);
          if (zSample + tol >= dts.r && zSample - tol <= dts.g) {
            vec4 nTrans = texture2D(uNormalTrans, atlasUv);
            vec3 wn = normalize(nTrans.rgb * 2.0 - 1.0);
            float trans = nTrans.a;
            vec3 view = -rd;
            if (trans > 0.15 && dot(wn, view) < 0.0) wn = -wn;
            float ndl = trans > 0.15
              ? clamp((dot(wn, uSunDir) + 0.42) / 1.42, 0.0, 1.0)
              : max(dot(wn, uSunDir), 0.0);
            float back = max(-dot(wn, uSunDir), 0.0) * 0.45 * trans;
            float skyVis = 0.46 + 0.54 * dts.b;
            vec3 albLin = pow(albCov.rgb, vec3(2.2));
            vec3 direct = vec3(1.05, 1.00, 0.92) * (vec3(ndl) + back * vec3(0.85, 1.0, 0.25)) * 1.45;
            vec3 hemi = mix(vec3(0.24, 0.26, 0.22), vec3(0.55, 0.72, 0.95), wn.z * 0.5 + 0.5) * 0.55 * skyVis;
            col = albLin * (direct + hemi);
            if (uSnowLoad > 0.05 && dts.a > 0.25) {
              float sn = smoothstep(0.25, 0.78, dts.a) * uSnowLoad * 0.85;
              col = mix(col, vec3(0.92, 0.96, 1.0) * (0.45 + 0.85 * ndl), sn);
            }
            hit = true;
            break;
          }
        }
        if (!hit) discard;
        gl_FragColor = vec4(col, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
  });

  clearAssetRoot();
  worldForestMaterials = [];
  smartImposterMaterials = [mat];
  const mesh = new THREE.Mesh(geom, mat);
  mesh.name = `${name}_smart_imposter_box`;
  assetRoot.add(mesh);

  // Subtle wireframe AABB bounds helper so the user can see it is literally ONE 12-triangle box!
  const wire = new THREE.LineSegments(
    new THREE.EdgesGeometry(geom),
    new THREE.LineBasicMaterial({ color: 0x4ec98c, transparent: true, opacity: 0.35 })
  );
  assetRoot.add(wire);

  if (refitCamera) frameObject(assetRoot);
  els.windBar.classList.add("hidden");
  els.forestBar.classList.add("hidden");
  els.viewportInfo.textContent = `12 tris (1-Box SmartImposter)  |  ${gridSide}×${gridSide} Dual-Depth Atlas  |  IoU ${(Number(manifest.verified_silhouette_iou || 0) * 100).toFixed(1)}%`;
}

async function loadLiveTangramImpostor(name, impManifest, useFar1, refitCamera = false) {
  const [lutBytes, albedoBytes, normalBytes, depthBytes] = await Promise.all([
    rc.exportBytes(name, "impostor_tangram_lut"),
    rc.exportBytes(name, "impostor_albedo_png"),
    rc.exportBytes(name, "impostor_normal_png"),
    rc.exportBytes(name, "impostor_depth_png"),
  ]);

  const [albedoTex, normalTex, depthTex] = await Promise.all([
    pngBytesToTexture(albedoBytes, true),
    pngBytesToTexture(normalBytes, false),
    pngBytesToTexture(depthBytes, false),
  ]);

  const lutTex = new THREE.DataTexture(lutBytes, 6, 896, THREE.RGBAFormat, THREE.UnsignedByteType);
  lutTex.minFilter = THREE.NearestFilter;
  lutTex.magFilter = THREE.NearestFilter;
  lutTex.generateMipmaps = false;
  lutTex.flipY = false;
  lutTex.needsUpdate = true;

  // Rootcause Z-up [cx, cy, cz] -> Three.js Y-up (cx, cz, -cy)
  const bc = impManifest.bounds_center || [0, 0, 7];
  const worldCenter = new THREE.Vector3(bc[0], bc[2], -bc[1]);
  const R = impManifest.bounds_radius || 7.5;
  const crop = impManifest.crop_aspect || [0.85, 1.0];

  const geom = new THREE.BufferGeometry();
  const bands = useFar1 ? 1 : 3;
  const positions = new Float32Array(bands * 4 * 3);
  const corners = new Float32Array(bands * 4 * 2);
  const indices = [];
  for (let b = 0; b < bands; b++) {
    for (let c = 0; c < 4; c++) {
      const vi = b * 4 + c;
      const sx = c === 1 || c === 2 ? R : -R;
      const sy = c >= 2 ? R : -R;
      positions[vi * 3] = worldCenter.x + sx;
      positions[vi * 3 + 1] = worldCenter.y + sy;
      positions[vi * 3 + 2] = worldCenter.z;
      corners[vi * 2] = b;
      corners[vi * 2 + 1] = c;
    }
    const base = b * 4;
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geom.setAttribute("aPatchCorner", new THREE.BufferAttribute(corners, 2));
  geom.setIndex(indices);
  geom.computeBoundingSphere();

  const commonUniforms = {
    uCutoutLut: { value: lutTex },
    uCropAspect: { value: new THREE.Vector2(crop[0], crop[1]) },
    uBoundsRadius: { value: R },
    uWorldCenter: { value: worldCenter },
    uUseFar1: { value: useFar1 },
  };

  const mat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: TANGRAM_VERT_GLSL3,
    fragmentShader: TANGRAM_FRAG_GLSL3,
    side: THREE.DoubleSide,
    wireframe,
    uniforms: {
      ...commonUniforms,
      uAlbedoAtlas: { value: albedoTex },
      uNormalAtlas: { value: normalTex },
      uDepthVisAtlas: { value: depthTex },
      uGridSide: { value: impManifest.grid_side || 8 },
      uParallaxScale: { value: 0.16 },
      uSunDir: { value: new THREE.Vector3(0.55, -0.45, 0.70).normalize() },
    },
  });

  const wireMat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: TANGRAM_VERT_GLSL3,
    fragmentShader: TANGRAM_WIRE_FRAG_GLSL3,
    side: THREE.DoubleSide,
    wireframe: true,
    transparent: true,
    depthWrite: false,
    uniforms: {
      ...commonUniforms,
      uWireColor: { value: new THREE.Color(useFar1 ? 0xe6a95b : 0x4ec98c) },
    },
  });

  clearAssetRoot();
  worldForestMaterials = [];
  els.windBar.classList.add("hidden");
  els.forestBar.classList.add("hidden");

  const mesh = new THREE.Mesh(geom, mat);
  mesh.frustumCulled = false;
  const overlay = new THREE.Mesh(geom, wireMat);
  overlay.frustumCulled = false;
  overlay.renderOrder = 2;
  overlay.userData.isCutoutOverlay = true;

  const group = new THREE.Group();
  group.add(mesh, overlay);
  assetRoot.add(group);
  if (refitCamera) frameObject(group);

  const tg = impManifest.tangram_report || {};
  const audit = impManifest.overdraw_audit || {};
  if (useFar1) {
    const areaPct = ((tg.avg_far_far1_area ?? 0.5) * 100).toFixed(1);
    els.viewportInfo.textContent = `1 tri (Far1 LOD)  |  ${areaPct}% card area  |  21.5 KB LUT (${tg.far1_clipped_pixels ?? 0} clips)`;
  } else {
    const tris = Number(tg.avg_active_triangles ?? audit.tangram6?.triangles ?? 6).toFixed(1);
    const areaPct = ((tg.avg_far_tangram_area ?? 0.4) * 100).toFixed(1);
    const saved = Number(audit.tangram6?.savings_vs_quad_pct ?? 0).toFixed(1);
    els.viewportInfo.textContent = `${tris} avg tris (Tangram 6+1)  |  ${areaPct}% area (${saved}% saved)  |  21.5 KB LUT (${tg.clipped_pixels ?? 0} clips)`;
  }
}

const TANGRAM_INSTANCED_VERT_GLSL3 = `
uniform sampler2D uCutoutLut;
uniform vec2      uCropAspect;
uniform float     uBoundsRadius;
uniform float     uViewportHeight;
uniform float     uProjY;
uniform int       uPassKind;   // 0 = Tangram6/Quad pass, 1 = Far1 pass
uniform int       uCutoutMode; // 0 = Tangram 6+1 + Far1 (<18px), 1 = Tangram 6 only, 2 = Quad 2-tri
in vec2 aPatchCorner;
in vec4 aInstPosScale;         // xyz = world base center (Y-up), w = scale
in vec4 aInstTint;             // rgb = per-tree seasonal variation, a = yaw seed
out vec2 vLocalUv;
out vec3 vViewDirLocal;
out vec3 vTint;

vec4 tangramLut(int col, int row) {
  return texelFetch(uCutoutLut, ivec2(col, row), 0);
}

vec2 fallbackCardUV(int band, int c) {
  if (band > 0) return vec2(0.0);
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
    return 784 + (isNear ? 56 : 0) + edge * 14 + min(int(floor(t * 14.0)), 13);
  }
  vec2 f = uv * 14.0;
  ivec2 s = min(ivec2(floor(f)), ivec2(13));
  vec2 l = clamp(f - vec2(s), 0.0, 1.0);
  int tri = ((uv.x >= 0.9999 && uv.y >= 0.9999) || (l.x + l.y <= 1.0)) ? 0 : 1;
  return s.y * 28 + s.x * 2 + tri + (isNear ? 392 : 0);
}

vec2 decodeTangram6(int row, int band, int c) {
  if (row < 0) return fallbackCardUV(band, c);
  vec4 y = tangramLut(0, row);
  if (y.w <= 0.0) return fallbackCardUV(band, c);
  y = y * 1.5 - 0.25;
  vec4 e = tangramLut(band + 1, row) * 1.5 - 0.25;
  float h = y[band + 1] - y[band];
  if (h <= 0.0 || (e.x == e.y && e.z == e.w)) return vec2(0.0);
  bool top = c >= 2;
  vec2 edge = top ? e.zw : e.xy;
  vec2 opp  = top ? e.xy : e.zw;
  float pad = 1.0 / 1024.0;
  vec2 slope = (edge - opp) / h;
  edge += slope * pad;
  float mid = 0.5 * (edge.x + edge.y);
  float x = (c == 1 || c == 2) ? max(edge.y, mid) : min(edge.x, mid);
  return vec2(x, y[band + int(top)] + (top ? pad : -pad));
}

vec2 decodeFar1(int row, int c) {
  if (row < 0) return fallbackCardUV(0, c);
  vec4 ab = tangramLut(4, row) * 3.5 - 1.25;
  vec4 cv = tangramLut(5, row);
  if (cv.z <= 0.0) return fallbackCardUV(0, c);
  vec2 C = cv.xy * 3.5 - 1.25;
  return (c == 0) ? ab.xy : ((c == 1) ? ab.zw : C);
}

void main() {
  float sc = aInstPosScale.w;
  float R = uBoundsRadius * sc;
  vec3 worldCenter = aInstPosScale.xyz + vec3(0.0, R * uCropAspect.y * 0.88, 0.0);
  vec4 centerClip = projectionMatrix * viewMatrix * vec4(worldCenter, 1.0);
  float screenPx = (2.0 * R * uProjY * uViewportHeight * 0.5) / max(centerClip.w, 0.1);
  bool wantFar1 = (uCutoutMode == 0) && (screenPx < 18.0);
  if ((uPassKind == 0 && wantFar1) || (uPassKind == 1 && !wantFar1)) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec3 toCamVec = cameraPosition - worldCenter;
  float distOverR = length(toCamVec) / max(R, 1e-4);
  vec3 toCam = normalize(toCamVec);
  vec3 worldUp = abs(toCam.y) > 0.995 ? vec3(0.0, 0.0, -1.0) : vec3(0.0, 1.0, 0.0);
  vec3 right = normalize(cross(worldUp, toCam));
  vec3 up    = normalize(cross(toCam, right));

  float yaw = aInstTint.a;
  float cy = cos(yaw), sy = sin(yaw);
  vec3 zupRaw = normalize(vec3(toCam.x, -toCam.z, toCam.y));
  vViewDirLocal = normalize(vec3(zupRaw.x * cy - zupRaw.y * sy, zupRaw.x * sy + zupRaw.y * cy, zupRaw.z));
  vTint = aInstTint.rgb;

  int row = selectTangramRow(vViewDirLocal, distOverR);
  vec2 uvYup;
  if (uPassKind == 1) {
    uvYup = decodeFar1(row, int(aPatchCorner.y));
  } else if (uCutoutMode == 2) {
    uvYup = fallbackCardUV(int(aPatchCorner.x), int(aPatchCorner.y));
  } else {
    uvYup = decodeTangram6(row, int(aPatchCorner.x), int(aPatchCorner.y));
  }
  vLocalUv = vec2(uvYup.x, 1.0 - uvYup.y);
  vec2 quad = (uvYup * 2.0 - 1.0) * uCropAspect * R;
  vec3 worldPos = worldCenter + right * quad.x + up * quad.y;
  gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);
}
`;

const TANGRAM_INSTANCED_FRAG_GLSL3 = `
precision highp float;
uniform sampler2D uAlbedoAtlas;
uniform sampler2D uNormalAtlas;
uniform float uGridSide;
uniform vec3  uSunDir;
in vec2 vLocalUv;
in vec3 vViewDirLocal;
in vec3 vTint;
out vec4 fragColor;

vec2 dirToHemiOct(vec3 d) {
  d.z = max(d.z, 0.0);
  d = normalize(d + vec3(0.0, 0.0, 1e-5));
  vec2 oct = d.xy / (abs(d.x) + abs(d.y) + abs(d.z));
  return clamp(vec2(oct.x + oct.y, oct.x - oct.y) * 0.5 + 0.5, 0.0, 1.0);
}

void main() {
  vec2 oct = dirToHemiOct(vViewDirLocal) * (uGridSide - 1.0);
  vec2 c0 = floor(oct);
  vec2 f = fract(oct);
  vec2 c1 = min(c0 + (f.x > f.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0)), vec2(uGridSide - 1.0));
  vec2 c2 = min(c0 + vec2(1.0, 1.0), vec2(uGridSide - 1.0));
  float w2 = min(f.x, f.y);
  float w1 = abs(f.x - f.y);
  float w0 = 1.0 - w1 - w2;
  float invG = 1.0 / uGridSide;
  vec2 luv = clamp(vLocalUv, 0.002, 0.998);
  vec4 alb = texture(uAlbedoAtlas, (c0 + luv) * invG) * w0
           + texture(uAlbedoAtlas, (c1 + luv) * invG) * w1
           + texture(uAlbedoAtlas, (c2 + luv) * invG) * w2;
  if (alb.a < 0.42) discard;
  vec4 nrm = texture(uNormalAtlas, (c0 + luv) * invG) * w0
           + texture(uNormalAtlas, (c1 + luv) * invG) * w1
           + texture(uNormalAtlas, (c2 + luv) * invG) * w2;
  vec3 N = normalize(nrm.rgb * 2.0 - 1.0);
  float ndl = dot(N, normalize(uSunDir)) * clamp(nrm.a, 0.25, 1.0);
  float diff = clamp(ndl * 0.65 + 0.35, 0.0, 1.0);
  vec3 lit = alb.rgb * vTint * (vec3(0.42, 0.48, 0.56) * 0.62 + vec3(1.12, 1.05, 0.94) * diff);
  fragColor = vec4(lit, 1.0);
}
`;

const WATER_VERT_GLSL3 = `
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
`;

const WATER_FRAG_GLSL3 = `
precision highp float;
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

  vec2 flow = vec2(vFlowVel.x, -vFlowVel.y);
  float speed = length(flow);
  float p0 = fract(uTime * 0.42);
  float p1 = fract(uTime * 0.42 + 0.5);
  float blend = abs(2.0 * p0 - 1.0);

  vec2 wp = vWorldPos.xz;
  vec2 g0 = waterWaveGrad(wp - flow * p0 * 1.4, uTime);
  vec2 g1 = waterWaveGrad(wp - flow * p1 * 1.4 + vec2(17.3, 9.1), uTime);
  vec2 grad = mix(g0, g1, blend);

  float rippleAmp = 0.20 + clamp(speed * 0.08, 0.0, 0.35);
  vec3 N = normalize(N0 + vec3(-grad.x * rippleAmp, 0.0, -grad.y * rippleAmp));

  vec3 baseAlb = uHasBaseMap == 1 ? texture(uBaseColorMap, vUv).rgb : vec3(0.08, 0.26, 0.34);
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

  float ndv = clamp(dot(N, V), 0.0, 1.0);
  float fresnel = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
  vec3 R = reflect(-V, N);
  vec3 skyRefl = mix(uSkyHorizon, uSkyZenith, clamp(R.y * 1.3 + 0.15, 0.0, 1.0));

  vec3 H = normalize(L + V);
  float ndh = clamp(dot(N, H), 0.0, 1.0);
  float specTight = pow(ndh, 220.0) * 1.85;
  float specBroad = pow(ndh, 32.0) * 0.24;
  vec3 sunCol = vec3(1.15, 1.06, 0.94);

  float diff = clamp(dot(N, L) * 0.55 + 0.45, 0.0, 1.0);
  vec3 waterBody = baseAlb * (vec3(0.42, 0.52, 0.62) * 0.48 + sunCol * diff * 0.78);
  vec3 col = mix(waterBody, skyRefl, fresnel * (1.0 - foam * 0.85));
  col += sunCol * (specTight + specBroad) * (1.0 - foam * 0.75);
  vec3 foamCol = vec3(0.92, 0.96, 0.99) * (0.48 + 0.55 * diff);
  col = mix(col, foamCol, foam * 0.88);
  fragColor = vec4(col, 1.0);
}
`;

function upgradeWaterMeshMaterial(mesh) {
  const origMat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
  const baseMap = origMat?.map || null;
  const hasUv1 = Boolean(mesh.geometry?.attributes?.uv1);
  const wMat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    defines: hasUv1 ? { USE_UV1: 1 } : {},
    vertexShader: WATER_VERT_GLSL3,
    fragmentShader: WATER_FRAG_GLSL3,
    wireframe,
    uniforms: {
      uTime: { value: waterElapsedS },
      uSunDir: { value: new THREE.Vector3(0.55, 0.72, 0.42).normalize() },
      uSkyZenith: { value: new THREE.Color(0x2d5fa1) },
      uSkyHorizon: { value: new THREE.Color(0x9ec6e8) },
      uBaseColorMap: { value: baseMap },
      uHasBaseMap: { value: baseMap ? 1 : 0 },
    },
  });
  mesh.material = wMat;
  worldWaterMaterials.push(wMat);
}

function parseGlbAsync(glbBytes) {
  return new Promise((resolve, reject) => {
    const copy = glbBytes.buffer.slice(glbBytes.byteOffset, glbBytes.byteOffset + glbBytes.byteLength);
    gltfLoader.parse(copy, "", resolve, reject);
  });
}

async function loadWorldComposer(refitCamera = true) {
  if (!rc || currentAssets.length === 0) return;
  clearAssetRoot();
  worldForestMaterials = [];
  worldWaterMaterials = [];
  els.windBar.classList.add("hidden");
  els.forestBar.classList.remove("hidden");

  const list = (await rc.inspect(null, "list")).assets || [];
  const terrainNames = [];
  const waterNames = [];
  const cliffsNames = [];
  const snowNames = [];
  let ecoName = null;
  let impostorName = null;

  for (const a of list) {
    if (a.terrain_relief_m != null) terrainNames.push(a.name);
    else if (a.water_coverage_pct != null) waterNames.push(a.name);
    else if (a.rock_boundary_edges != null) cliffsNames.push(a.name);
    else if (a.snow_covered_pct != null) snowNames.push(a.name);
    else if (a.eco_instances != null && !ecoName) ecoName = a.name;
    else if (a.impostor_savings_pct != null && !impostorName) impostorName = a.name;
  }
  const terrainSet = new Set(terrainNames);
  const waterSet = new Set(waterNames);

  const worldGroup = new THREE.Group();
  let terrainVerts = [];
  let terrainMinX = Infinity, terrainMaxX = -Infinity, terrainMinZ = Infinity, terrainMaxZ = -Infinity;
  let baseTris = 0;

  for (const layerName of [...terrainNames, ...cliffsNames, ...waterNames, ...snowNames]) {
    const glb = await rc.exportBytes(layerName, "glb");
    const gltf = await parseGlbAsync(glb);
    gltf.scene.traverse((n) => {
      if (n.isMesh && n.geometry) {
        const isWater = waterSet.has(layerName);
        n.castShadow = !isWater;
        n.receiveShadow = true;
        const idx = n.geometry.index;
        baseTris += idx ? idx.count / 3 : n.geometry.attributes.position.count / 3;
        if (isWater) {
          upgradeWaterMeshMaterial(n);
        } else {
          const mats = Array.isArray(n.material) ? n.material : [n.material];
          for (const m of mats) m.wireframe = wireframe;
        }
        if (terrainSet.has(layerName)) {
          const pos = n.geometry.attributes.position;
          for (let i = 0; i < pos.count; i++) {
            const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
            terrainVerts.push([x, y, z]);
            if (x < terrainMinX) terrainMinX = x;
            if (x > terrainMaxX) terrainMaxX = x;
            if (z < terrainMinZ) terrainMinZ = z;
            if (z > terrainMaxZ) terrainMaxZ = z;
          }
        }
      }
    });
    worldGroup.add(gltf.scene);
  }
  if (!Number.isFinite(terrainMinX)) {
    terrainMinX = -100; terrainMaxX = 100; terrainMinZ = -100; terrainMaxZ = 100;
  }

  let instanceCount = 0;
  let impAsset = impostorName;
  if (!impAsset && ecoName) {
    await rc.eval(`_rc_forest_imp = tree(species="scots_pine", age=0.85, height=13.0, seed=42) | impostor(views=64, cell_px=64, proxy="tangram6")`);
    impAsset = "_rc_forest_imp";
  }

  if (impAsset) {
    const impManifest = await rc.inspect(impAsset, "impostor");
    const [lutBytes, albBytes, nrmBytes] = await Promise.all([
      rc.exportBytes(impAsset, "impostor_tangram_lut"),
      rc.exportBytes(impAsset, "impostor_albedo_png"),
      rc.exportBytes(impAsset, "impostor_normal_png"),
    ]);
    const [albedoTex, normalTex] = await Promise.all([
      pngBytesToTexture(albBytes, true),
      pngBytesToTexture(nrmBytes, false),
    ]);
    const lutTex = new THREE.DataTexture(lutBytes, 6, 896, THREE.RGBAFormat, THREE.UnsignedByteType);
    lutTex.minFilter = THREE.NearestFilter;
    lutTex.magFilter = THREE.NearestFilter;
    lutTex.generateMipmaps = false;
    lutTex.flipY = false;
    lutTex.needsUpdate = true;

    let baseInstances = [];
    if (ecoName) {
      const jsonBytes = await rc.exportBytes(ecoName, "instances_json");
      const ecoDoc = JSON.parse(new TextDecoder().decode(jsonBytes));
      baseInstances = ecoDoc.instances || [];
    }

    const desiredCount = forestCountSetting === "eco"
      ? Math.max(baseInstances.length, 400)
      : Number(forestCountSetting);
    instanceCount = desiredCount;

    const posScale = new Float32Array(desiredCount * 4);
    const tints = new Float32Array(desiredCount * 4);
    const R = impManifest.bounds_radius || 7.2;
    const crop = impManifest.crop_aspect || [0.72, 1.0];

    const gridN = 64;
    const hGrid = new Float32Array(gridN * gridN);
    const hCnt = new Uint16Array(gridN * gridN);
    const spanX = Math.max(terrainMaxX - terrainMinX, 1);
    const spanZ = Math.max(terrainMaxZ - terrainMinZ, 1);
    if (terrainVerts.length > 0) {
      for (const [vx, vy, vz] of terrainVerts) {
        const gx = Math.min(gridN - 1, Math.max(0, Math.floor(((vx - terrainMinX) / spanX) * (gridN - 1))));
        const gz = Math.min(gridN - 1, Math.max(0, Math.floor(((vz - terrainMinZ) / spanZ) * (gridN - 1))));
        const gi = gz * gridN + gx;
        hGrid[gi] += vy;
        hCnt[gi] += 1;
      }
      for (let i = 0; i < gridN * gridN; i++) {
        if (hCnt[i] > 0) hGrid[i] /= hCnt[i];
      }
    }
    const sampleTerrainY = (wx, wz) => {
      if (terrainVerts.length === 0) return 0;
      const fx = Math.min(gridN - 1.001, Math.max(0, ((wx - terrainMinX) / spanX) * (gridN - 1)));
      const fz = Math.min(gridN - 1.001, Math.max(0, ((wz - terrainMinZ) / spanZ) * (gridN - 1)));
      const x0 = Math.floor(fx), z0 = Math.floor(fz);
      const tx = fx - x0, tz = fz - z0;
      const h00 = hGrid[z0 * gridN + x0];
      const h10 = hGrid[z0 * gridN + x0 + 1];
      const h01 = hGrid[(z0 + 1) * gridN + x0];
      const h11 = hGrid[(z0 + 1) * gridN + x0 + 1];
      return (h00 * (1 - tx) + h10 * tx) * (1 - tz) + (h01 * (1 - tx) + h11 * tx) * tz;
    };

    let rngState = 0x9E3779B9;
    const rand = () => {
      rngState ^= rngState << 13;
      rngState ^= rngState >>> 17;
      rngState ^= rngState << 5;
      return ((rngState >>> 0) % 100000) / 100000;
    };

    const waterZ = waterNames.length > 0 ? ((await tryInspect(waterNames[0], "water"))?.water?.lake_surface_z_m ?? -9999) : -9999;

    for (let i = 0; i < desiredCount; i++) {
      let tx, ty, tz, sc, yaw;
      if (i < baseInstances.length) {
        const inst = baseInstances[i];
        const p = inst.position_m || inst.position || [0, 0, 0];
        tx = p[0];
        ty = p[1];
        tz = p[2];
        sc = (inst.scale ?? 1.0) * 0.72;
        yaw = ((inst.yaw_deg ?? 0) * Math.PI) / 180;
      } else if (baseInstances.length > 0) {
        const anchor = baseInstances[i % baseInstances.length];
        const p = anchor.position_m || anchor.position || [0, 0, 0];
        const jitterR = 4.0 + rand() * 34.0;
        const jitterA = rand() * Math.PI * 2;
        tx = Math.min(terrainMaxX - 3, Math.max(terrainMinX + 3, p[0] + Math.cos(jitterA) * jitterR));
        tz = Math.min(terrainMaxZ - 3, Math.max(terrainMinZ + 3, p[2] + Math.sin(jitterA) * jitterR));
        ty = sampleTerrainY(tx, tz);
        if (ty < waterZ + 0.4) ty = sampleTerrainY(p[0], p[2]);
        sc = (0.45 + rand() * 0.55) * 0.72;
        yaw = rand() * Math.PI * 2;
      } else {
        tx = terrainMinX + rand() * spanX;
        tz = terrainMinZ + rand() * spanZ;
        ty = sampleTerrainY(tx, tz);
        sc = 0.5 + rand() * 0.5;
        yaw = rand() * Math.PI * 2;
      }
      posScale[i * 4] = tx;
      posScale[i * 4 + 1] = ty;
      posScale[i * 4 + 2] = tz;
      posScale[i * 4 + 3] = sc;

      const v = 0.84 + rand() * 0.30;
      const warm = rand() * 0.14;
      tints[i * 4] = Math.min(1.2, v + warm);
      tints[i * 4 + 1] = Math.min(1.2, v);
      tints[i * 4 + 2] = Math.max(0.7, v - warm * 0.6);
      tints[i * 4 + 3] = yaw;
    }

    const posAttr = new THREE.InstancedBufferAttribute(posScale, 4);
    const tintAttr = new THREE.InstancedBufferAttribute(tints, 4);

    const buildInstancedPass = (passKind) => {
      const bands = passKind === 1 ? 1 : 3;
      const geom = new THREE.InstancedBufferGeometry();
      const pos = new Float32Array(bands * 4 * 3);
      const corners = new Float32Array(bands * 4 * 2);
      const indices = [];
      for (let b = 0; b < bands; b++) {
        for (let c = 0; c < 4; c++) {
          const vi = b * 4 + c;
          corners[vi * 2] = b;
          corners[vi * 2 + 1] = c;
        }
        const base = b * 4;
        indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
      }
      geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      geom.setAttribute("aPatchCorner", new THREE.BufferAttribute(corners, 2));
      geom.setAttribute("aInstPosScale", posAttr);
      geom.setAttribute("aInstTint", tintAttr);
      geom.setIndex(indices);
      geom.instanceCount = desiredCount;

      const cutoutInt = forestCutoutMode === "tangram_far1" ? 0 : forestCutoutMode === "tangram6" ? 1 : 2;
      const mat = new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3,
        vertexShader: TANGRAM_INSTANCED_VERT_GLSL3,
        fragmentShader: TANGRAM_INSTANCED_FRAG_GLSL3,
        side: THREE.DoubleSide,
        wireframe,
        uniforms: {
          uCutoutLut: { value: lutTex },
          uAlbedoAtlas: { value: albedoTex },
          uNormalAtlas: { value: normalTex },
          uGridSide: { value: impManifest.grid_side || 8 },
          uCropAspect: { value: new THREE.Vector2(crop[0], crop[1]) },
          uBoundsRadius: { value: R },
          uViewportHeight: { value: els.canvas.clientHeight || 600 },
          uProjY: { value: camera.projectionMatrix.elements[5] },
          uPassKind: { value: passKind },
          uCutoutMode: { value: cutoutInt },
          uSunDir: { value: new THREE.Vector3(0.55, -0.45, 0.70).normalize() },
        },
      });
      worldForestMaterials.push(mat);
      const m = new THREE.Mesh(geom, mat);
      m.frustumCulled = false;
      return m;
    };

    worldGroup.add(buildInstancedPass(0), buildInstancedPass(1));
  }

  assetRoot.add(worldGroup);
  if (refitCamera) frameObject(worldGroup);

  const cutoutLabel =
    forestCutoutMode === "tangram_far1"
      ? "Tangram 6+1 + Far1 (<18px)"
      : forestCutoutMode === "tangram6"
        ? "Tangram 6 (<=6 tris)"
        : "Quad 2-Tri Baseline";
  els.viewportInfo.textContent = `WORLD COMPOSER  |  ${instanceCount.toLocaleString()} instanced trees (${cutoutLabel})  |  ${Math.round(baseTris).toLocaleString()} terrain+water tris`;
}

function loadGlbBytesIntoViewport(glbBytes, refitCamera = true) {
  return new Promise((resolve, reject) => {
    const copy = glbBytes.buffer.slice(glbBytes.byteOffset, glbBytes.byteOffset + glbBytes.byteLength);
    gltfLoader.parse(
      copy,
      "",
      (gltf) => {
        clearAssetRoot();
        worldForestMaterials = [];
        worldWaterMaterials = [];
        els.forestBar.classList.add("hidden");
        const isStandaloneWater = activeInspect?.species === "hydro_water_network";
        let triCount = 0;
        gltf.scene.traverse((node) => {
          if (node.isMesh) {
            node.castShadow = !isStandaloneWater;
            node.receiveShadow = true;
            if (node.geometry) {
              const idx = node.geometry.index;
              triCount += idx ? idx.count / 3 : node.geometry.attributes.position.count / 3;
            }
            if (isStandaloneWater) {
              upgradeWaterMeshMaterial(node);
            } else {
              const mats = Array.isArray(node.material) ? node.material : [node.material];
              for (const m of mats) {
                m.wireframe = wireframe;
                if (m.alphaTest > 0) {
                  m.side = THREE.DoubleSide;
                }
              }
            }
          }
        });
        assetRoot.add(gltf.scene);
        if (refitCamera) frameObject(gltf.scene);

        if (gltf.animations && gltf.animations.length > 0) {
          mixer = new THREE.AnimationMixer(gltf.scene);
          const action = mixer.clipAction(gltf.animations[0]);
          action.play();
          els.windBar.classList.remove("hidden");
        } else {
          els.windBar.classList.add("hidden");
        }

        const hash = activeInspect?.geometry_hash || "";
        els.viewportInfo.textContent = `${Math.round(triCount).toLocaleString()} tris  |  ${(glbBytes.byteLength / 1024).toFixed(1)} KB GLB  ${hash ? "|  " + hash.slice(0, 12) : ""}`;
        resolve();
      },
      (err) => reject(err)
    );
  });
}

function clearDiagGallery() {
  for (const u of diagUrls) URL.revokeObjectURL(u);
  diagUrls = [];
  els.diagGallery.innerHTML = "";
}

async function addDiagImage(label, fmt) {
  if (!rc || !activeAsset) return;
  try {
    const bytes = await rc.exportBytes(activeAsset, fmt);
    const blob = new Blob([bytes], { type: "image/png" });
    const url = URL.createObjectURL(blob);
    diagUrls.push(url);
    const card = document.createElement("div");
    card.className = "diag-card";
    const img = document.createElement("img");
    img.src = url;
    img.alt = label;
    const cap = document.createElement("span");
    cap.textContent = `${label} (${(bytes.byteLength / 1024).toFixed(1)} KB)`;
    card.append(img, cap);
    els.diagGallery.append(card);
  } catch (e) {
    console.warn("Diagnostic render skipped:", fmt, e);
  }
}

async function tryInspect(name, detail) {
  try {
    return await rc.inspect(name, detail);
  } catch {
    return null;
  }
}

async function buildUnifiedInspect(name) {
  const base = await rc.inspect(name, "summary");
  const s = base.summary || {};
  return {
    name: s.name || name,
    species: s.species || "",
    seed: s.seed,
    geometry_hash: s.geometry_hash || "",
    vertices: s.vertices ?? 0,
    triangles: s.triangles ?? 0,
    skin_joints: s.skin_joints ?? 0,
    summary: s,
    aabb_min: base.aabb_min,
    aabb_max: base.aabb_max,
    wood_manifold: base.wood_manifold,
    floating_leaves: base.floating_leaves,
    silhouette_iou: base.silhouette_iou,
    lint_issues: base.lint || s.lint || [],
    biomech: s.min_buckling_safety != null || s.wind_max_sway_m != null ? await tryInspect(name, "biomech") : null,
    impostor: s.impostor_savings_pct != null ? await tryInspect(name, "impostor") : null,
    has_smart_impostor: Boolean(
      await rc.exportBytes(name, "smart_impostor_json").then(() => true).catch(() => false)
    ),
    is_biome_world: Boolean((s.species || "").startsWith("world_")),
    terrain: s.terrain_relief_m != null ? await tryInspect(name, "terrain") : null,
    geology: s.rock_boundary_edges != null ? await tryInspect(name, "geology") : null,
    ecology: s.eco_instances != null ? await tryInspect(name, "ecology") : null,
    atmosphere:
      s.snow_covered_pct != null || s.cloud_mlp_macs != null || s.water_coverage_pct != null
        ? await tryInspect(name, "atmosphere")
        : null,
  };
}

function updateDiagnosticsBar(info) {
  clearDiagGallery();
  els.diagButtons.innerHTML = "";
  const hasWind = Boolean(info.summary?.wind_max_sway_m != null);
  const buttons = [
    { label: "4-View Quad", fmt: "quad_png" },
    { label: "6-Frame Lookdev", fmt: "lookdev6_png" },
  ];
  if (info.is_biome_world) {
    buttons.unshift(
      { label: "Street | Air (2× SSAA)", fmt: "street_air_png" },
      { label: "4-Weather Fjord", fmt: "weather_fjord_png" }
    );
  }
  if (info.has_smart_impostor) {
    buttons.unshift(
      { label: "SmartImposter Compare", fmt: "smart_impostor_compare_png" },
      { label: "Smart Albedo Atlas", fmt: "smart_impostor_albedo_png" },
      { label: "Smart Depth/Snow Atlas", fmt: "smart_impostor_depth_png" }
    );
  }
  if (info.impostor) {
    buttons.push(
      { label: "Impostor Albedo", fmt: "impostor_albedo_png" },
      { label: "Impostor Normal", fmt: "impostor_normal_png" },
      { label: "Impostor Depth", fmt: "impostor_depth_png" }
    );
  }
  if (info.terrain) {
    buttons.push({ label: "Terrain Diag (SVF/RRIM)", fmt: "terrain_diag_png" });
  }
  if (info.ecology) {
    buttons.push({ label: "Ecosystem Map", fmt: "eco_map_png" });
  }
  if (info.atmosphere?.snow) {
    buttons.push({ label: "Snow Diagnostic", fmt: "snow_diag_png" });
  }
  if (info.atmosphere?.clouds) {
    buttons.push({ label: "Neural Clouds Preview", fmt: "clouds_png" });
  }
  if (info.atmosphere?.water) {
    buttons.push({ label: "Hydrology Water Diag", fmt: "water_diag_png" });
  }
  if (hasWind) {
    buttons.push({ label: "8-Frame Wind Sheet", fmt: "wind_sheet_png" });
  }

  for (const b of buttons) {
    const btn = document.createElement("button");
    btn.className = "btn btn-secondary btn-sm";
    btn.textContent = `+ ${b.label}`;
    btn.addEventListener("click", () => addDiagImage(b.label, b.fmt));
    els.diagButtons.append(btn);
  }

  // Auto-render the most informative primary diagnostic card immediately
  if (info.is_biome_world) {
    addDiagImage("Street | Air (2× SSAA + SSAO + GI)", "street_air_png");
  } else if (info.has_smart_impostor) {
    addDiagImage("SmartImposter Compare", "smart_impostor_compare_png");
  } else if (info.terrain) {
    addDiagImage("Terrain Diag", "terrain_diag_png");
  } else if (info.ecology) {
    addDiagImage("Ecosystem Map", "eco_map_png");
  } else if (info.atmosphere?.snow) {
    addDiagImage("Snow Diag", "snow_diag_png");
  } else if (info.atmosphere?.clouds) {
    addDiagImage("Neural Clouds", "clouds_png");
  } else if (info.atmosphere?.water) {
    addDiagImage("Water Hydrology", "water_diag_png");
  } else if (info.impostor) {
    addDiagImage("Impostor Albedo", "impostor_albedo_png");
    addDiagImage("Impostor Normal", "impostor_normal_png");
  } else {
    addDiagImage("4-View Quad", "quad_png");
  }
}

function renderTelemetry(info) {
  const s = info.summary || {};
  const lintCount = (info.lint_issues || []).length;
  els.lintPill.textContent = lintCount === 0 ? "LINT CLEAN" : `${lintCount} LINT`;
  els.lintPill.className = `pill ${lintCount === 0 ? "pill-ok" : "pill-err"}`;

  const cards = [
    ["Species", info.species || "—"],
    ["Triangles", (info.triangles ?? 0).toLocaleString()],
    ["Vertices", (info.vertices ?? 0).toLocaleString()],
    [
      "Manifold",
      info.wood_manifold
        ? `NM=${info.wood_manifold.non_manifold_edges} B=${info.wood_manifold.boundary_edges}`
        : "—",
    ],
  ];

  if (s.wind_max_sway_m != null) {
    const twist = info.biomech?.wind_max_petiole_twist_deg ?? 0;
    cards.push(["Wind Sway", `${Number(s.wind_max_sway_m).toFixed(2)} m`]);
    cards.push(["Petiole Twist", `${Number(twist).toFixed(1)}°`]);
    els.windMeta.textContent = `sway ${Number(s.wind_max_sway_m).toFixed(2)}m · twist ${Number(twist).toFixed(1)}°`;
  }
  if (info.is_biome_world) {
    cards.push(["World Mode", "14-Biome + 2× SSAA"]);
  }
  if (info.has_smart_impostor) {
    cards.push(["SmartImposter", "12-Tri 1-Box RT"]);
  }
  if (info.impostor) {
    const audit = info.impostor.overdraw_audit || {};
    const tg = info.impostor.tangram_report || {};
    const tgTris = Number(tg.avg_active_triangles ?? audit.tangram6?.triangles ?? 6).toFixed(1);
    const tgSaved = Number(audit.tangram6?.savings_vs_quad_pct ?? s.impostor_savings_pct ?? 0).toFixed(1);
    const s8Saved = Number(audit.strips8?.savings_vs_quad_pct ?? 0).toFixed(1);
    cards.push(["Tangram 6+1", `${tgTris} tris · ${tgSaved}% saved`]);
    cards.push(["LUT Holdout", `896 rows · ${tg.clipped_pixels ?? 0} clips`]);
    if (s8Saved > 0) {
      cards.push(["vs Strips8 (16t)", `${s8Saved}% saved`]);
    }
  }
  if (info.geology) {
    cards.push(["Fractures", `${info.geology.t_terminations ?? 0} T-junc`]);
    if (info.geology.moss) {
      cards.push(["3D Moss", `${Number(info.geology.moss.coverage_pct).toFixed(1)}%`]);
    }
  }
  if (info.terrain) {
    cards.push(["Relief", `${Number(s.terrain_relief_m ?? 0).toFixed(1)} m`]);
    if (info.terrain.earthwork) {
      cards.push(["Pad Cut/Fill", `${Math.round(info.terrain.earthwork.cut_volume_m3)}/${Math.round(info.terrain.earthwork.fill_volume_m3)} m³`]);
    } else if (s.terrain_mean_svf != null) {
      cards.push(["Mean SVF", `${Number(s.terrain_mean_svf).toFixed(3)}`]);
    }
  }
  if (info.ecology?.summary || s.eco_instances != null) {
    const totalInst = info.ecology?.summary?.total_instances ?? s.eco_instances ?? 0;
    cards.push(["Instances", Number(totalInst).toLocaleString()]);
    if (info.ecology?.summary?.canopy_cover_pct != null) {
      cards.push(["Canopy Cover", `${Number(info.ecology.summary.canopy_cover_pct).toFixed(1)}%`]);
    }
  }
  if (info.atmosphere?.snow) {
    cards.push(["Mean Snow", `${Number(info.atmosphere.snow.mean_depth_m ?? 0).toFixed(2)} m`]);
    cards.push(["Max Drift", `${Number(info.atmosphere.snow.max_drift_depth_m ?? 0).toFixed(2)} m`]);
  }
  if (info.atmosphere?.clouds) {
    cards.push(["Cloud MLP", `${s.cloud_mlp_macs ?? 512} MACs`]);
    cards.push(["Coverage", `${Number(info.atmosphere.clouds.coverage_pct ?? 0).toFixed(1)}%`]);
  }
  if (info.atmosphere?.water) {
    const w = info.atmosphere.water;
    cards.push(["Rivers / Lakes", `${w.river_cells} / ${w.lake_cells} cells`]);
    cards.push(["Waterfalls", `${w.waterfall_cells} (${Number(w.water_coverage_pct).toFixed(1)}%)`]);
  }

  els.telemetryGrid.innerHTML = "";
  for (const [label, val] of cards) {
    const div = document.createElement("div");
    div.className = "stat-card";
    div.innerHTML = `<div class="stat-label">${label}</div><div class="stat-val" title="${val}">${val}</div>`;
    els.telemetryGrid.append(div);
  }

  // Context-sensitive extra export button
  if (info.is_biome_world) {
    currentExtraExport = { fmt: "sky_json", ext: "_sky.json", label: "Physical Sky JSON", mime: "application/json" };
  } else if (info.has_smart_impostor) {
    currentExtraExport = { fmt: "smart_impostor_json", ext: "_smart_impostor.json", label: "SmartImposter JSON", mime: "application/json" };
  } else if (info.ecology) {
    currentExtraExport = { fmt: "instances_csv", ext: "_instances.csv", label: "Instances CSV", mime: "text/csv" };
  } else if (info.terrain) {
    currentExtraExport = { fmt: "height_exr", ext: "_height.exr", label: "Height EXR", mime: "application/octet-stream" };
  } else if (info.impostor) {
    currentExtraExport = { fmt: "impostor_tangram_lut", ext: "_tangram_lut.bin", label: "Tangram LUT .bin", mime: "application/octet-stream" };
  } else if (info.atmosphere?.clouds) {
    currentExtraExport = { fmt: "cloud_wgsl", ext: "_clouds.wgsl", label: "Clouds WGSL", mime: "text/plain" };
  } else {
    currentExtraExport = null;
  }

  if (currentExtraExport) {
    els.btnExportExtra.disabled = false;
    els.btnExportExtra.textContent = currentExtraExport.label;
  } else {
    els.btnExportExtra.disabled = true;
    els.btnExportExtra.textContent = "Extra Bundle";
  }
}

async function selectAsset(name, refit = true) {
  if (!rc || !name) return;
  activeAsset = name;
  for (const btn of els.assetPills.querySelectorAll(".asset-pill")) {
    btn.classList.toggle("active", btn.dataset.asset === name);
  }

  const info = await buildUnifiedInspect(name);
  activeInspect = info;
  els.jsonViewer.textContent = JSON.stringify(info, null, 2);
  renderTelemetry(info);

  const hasImpostor = Boolean(info.impostor);
  const hasSmart = Boolean(info.has_smart_impostor);
  const hasWind = Boolean(info.summary?.wind_max_sway_m != null);
  const listAssets = (await rc.inspect(null, "list")).assets || [];
  const hasWorldLayers =
    listAssets.some((a) => a.terrain_relief_m != null) &&
    listAssets.length >= 2;
  els.btnModeTangram.disabled = !hasImpostor;
  els.btnModeFar1.disabled = !hasImpostor;
  if (els.btnModeSmart) els.btnModeSmart.disabled = !hasSmart;
  els.btnModeWorld.disabled = !hasWorldLayers;
  if (!hasImpostor && (activeMeshMode === "tangram6" || activeMeshMode === "far1")) {
    activeMeshMode = "lod0";
    for (const s of els.meshModeGroup.querySelectorAll(".seg")) {
      s.classList.toggle("active", s.dataset.mode === "lod0");
    }
  }
  if (!hasSmart && activeMeshMode === "smart_aabb") {
    activeMeshMode = "lod0";
    for (const s of els.meshModeGroup.querySelectorAll(".seg")) {
      s.classList.toggle("active", s.dataset.mode === "lod0");
    }
  }
  if (!hasWorldLayers && activeMeshMode === "world") {
    activeMeshMode = "lod0";
    for (const s of els.meshModeGroup.querySelectorAll(".seg")) {
      s.classList.toggle("active", s.dataset.mode === "lod0");
    }
  }

  smartImposterMaterials = [];
  if (activeMeshMode === "smart_aabb" && hasSmart) {
    await loadLiveSmartImposter(name, refit);
  } else if (activeMeshMode === "world" && hasWorldLayers) {
    await loadWorldComposer(refit);
  } else if (hasImpostor && (activeMeshMode === "tangram6" || activeMeshMode === "far1")) {
    await loadLiveTangramImpostor(name, info.impostor, activeMeshMode === "far1", refit);
  } else {
    const fmt = hasWind ? "wind_glb" : "glb";
    const glbBytes = await rc.exportBytes(name, fmt);
    await loadGlbBytesIntoViewport(glbBytes, refit);
  }
  await syncPhysicalSkyForAsset(name);
  updateDiagnosticsBar(info);
}

async function syncTxButtons() {
  if (!rc) return;
  const st = await rc.tx("status");
  els.btnUndo.disabled = !st.undo_depth;
  els.btnRedo.disabled = !st.redo_depth;
}

async function evaluateScript(script, resetFirst = false) {
  if (!rc) return;
  els.errorBanner.classList.add("hidden");
  const t0 = performance.now();
  try {
    if (resetFirst) await rc.reset();
    const rep = await rc.eval(script);
    const dt = performance.now() - t0;
    els.evalTime.textContent = `${dt.toFixed(0)} ms`;

    const list = await rc.inspect(null, "list");
    currentAssets = (list.assets || []).map((a) => a.name);
    els.assetCount.textContent = String(currentAssets.length);
    els.assetPills.innerHTML = "";
    for (const name of currentAssets) {
      const btn = document.createElement("button");
      btn.className = "asset-pill";
      btn.dataset.asset = name;
      btn.textContent = name;
      btn.addEventListener("click", () => selectAsset(name, true));
      els.assetPills.append(btn);
    }

    await syncTxButtons();
    const firstChanged = rep.changed?.[0]?.name || currentAssets[0];
    if (firstChanged) {
      await selectAsset(firstChanged, true);
    }
  } catch (err) {
    els.errorBanner.textContent = String(err.message || err);
    els.errorBanner.classList.remove("hidden");
  }
}

async function loadWgslShader(fmt) {
  if (!rc || !activeAsset) return;
  try {
    const bytes = await rc.exportBytes(activeAsset, fmt);
    els.wgslCode.textContent = new TextDecoder().decode(bytes);
  } catch (e) {
    els.wgslCode.textContent = `// ${e.message || e}`;
  }
}

function triggerDownload(bytes, filename, mime) {
  const blob = new Blob([bytes], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// Populate presets
for (const p of PRESETS) {
  const opt = document.createElement("option");
  opt.value = p.id;
  opt.textContent = p.label;
  els.presetSelect.append(opt);
}

// Event wiring
els.presetSelect.addEventListener("change", () => {
  const preset = PRESETS.find((p) => p.id === els.presetSelect.value);
  if (preset) {
    els.pipeEditor.value = preset.script;
    activeMeshMode = preset.autoSmart ? "smart_aabb" : preset.autoWorld ? "world" : "lod0";
    for (const s of els.meshModeGroup.querySelectorAll(".seg")) {
      s.classList.toggle("active", s.dataset.mode === activeMeshMode);
    }
    evaluateScript(preset.script, true);
  }
});

// Biome, Desert & Planet Studio event wiring
if (els.snowLoadSlider) {
  els.snowLoadSlider.addEventListener("input", () => {
    const v = Number(els.snowLoadSlider.value);
    els.snowLoadVal.textContent = v.toFixed(2);
    for (const m of smartImposterMaterials) {
      if (m.uniforms.uSnowLoad) m.uniforms.uSnowLoad.value = v;
    }
  });
}

if (els.btnGenBiome) {
  els.btnGenBiome.addEventListener("click", () => {
    const biome = els.biomeSelect.value;
    const desertSub = els.desertSubSelect.value;
    const weather = els.weatherSelect.value;
    const snow = Number(els.snowLoadSlider.value);
    const extraDesert = biome === "13_desert" ? `, desert_sub="${desertSub}"` : "";
    const extraSnow = snow > 0.01 ? `, snow_load=${snow.toFixed(2)}` : "";
    const script = `units("m"); seed(42); target("three_js");\nworld = biome_world(biome="${biome}"${extraDesert}, weather="${weather}"${extraSnow}, grid_size=65, tex_res=256)`;
    els.pipeEditor.value = script;
    activeMeshMode = "lod0";
    for (const s of els.meshModeGroup.querySelectorAll(".seg")) {
      s.classList.toggle("active", s.dataset.mode === "lod0");
    }
    evaluateScript(script, true);
  });
}

if (els.btnGenPlanet) {
  els.btnGenPlanet.addEventListener("click", () => {
    const lat = Number(els.planetLat.value) || 0;
    const lon = Number(els.planetLon.value) || 0;
    const elev = Number(els.planetElev.value) || 0;
    const weather = els.weatherSelect.value;
    const script = `units("m"); seed(42); target("three_js");\nplanet = planet_tile(lat=${lat.toFixed(1)}, lon=${lon.toFixed(1)}, elev_m=${elev.toFixed(1)}, weather="${weather}", grid_size=65, tex_res=256)`;
    els.pipeEditor.value = script;
    activeMeshMode = "lod0";
    for (const s of els.meshModeGroup.querySelectorAll(".seg")) {
      s.classList.toggle("active", s.dataset.mode === "lod0");
    }
    evaluateScript(script, true);
  });
}

els.btnEval.addEventListener("click", () => evaluateScript(els.pipeEditor.value, false));
els.pipeEditor.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    e.preventDefault();
    evaluateScript(els.pipeEditor.value, false);
  }
});

els.btnUndo.addEventListener("click", async () => {
  if (!rc) return;
  await rc.tx("undo");
  await syncTxButtons();
  const list = await rc.inspect(null, "list");
  currentAssets = (list.assets || []).map((a) => a.name);
  if (activeAsset && currentAssets.includes(activeAsset)) {
    await selectAsset(activeAsset, false);
  }
});

els.btnRedo.addEventListener("click", async () => {
  if (!rc) return;
  await rc.tx("redo");
  await syncTxButtons();
  const list = await rc.inspect(null, "list");
  currentAssets = (list.assets || []).map((a) => a.name);
  if (activeAsset && currentAssets.includes(activeAsset)) {
    await selectAsset(activeAsset, false);
  }
});

els.meshModeGroup.addEventListener("click", async (e) => {
  const btn = e.target.closest(".seg");
  if (!btn || btn.disabled) return;
  activeMeshMode = btn.dataset.mode;
  for (const s of els.meshModeGroup.querySelectorAll(".seg")) {
    s.classList.toggle("active", s === btn);
  }
  await selectAsset(activeAsset, activeMeshMode === "world");
});

els.forestCountGroup.addEventListener("click", async (e) => {
  const btn = e.target.closest(".seg");
  if (!btn) return;
  forestCountSetting = btn.dataset.count;
  for (const s of els.forestCountGroup.querySelectorAll(".seg")) {
    s.classList.toggle("active", s === btn);
  }
  if (activeMeshMode === "world") {
    await loadWorldComposer(false);
  }
});

els.forestCutoutGroup.addEventListener("click", async (e) => {
  const btn = e.target.closest(".seg");
  if (!btn) return;
  forestCutoutMode = btn.dataset.cutout;
  for (const s of els.forestCutoutGroup.querySelectorAll(".seg")) {
    s.classList.toggle("active", s === btn);
  }
  const cutoutInt = forestCutoutMode === "tangram_far1" ? 0 : forestCutoutMode === "tangram6" ? 1 : 2;
  for (const m of worldForestMaterials) {
    if (m.uniforms.uCutoutMode) m.uniforms.uCutoutMode.value = cutoutInt;
  }
  if (activeMeshMode === "world") {
    const label =
      forestCutoutMode === "tangram_far1"
        ? "Tangram 6+1 + Far1 (<18px)"
        : forestCutoutMode === "tangram6"
          ? "Tangram 6 (<=6 tris)"
          : "Quad 2-Tri Baseline";
    els.viewportInfo.textContent = els.viewportInfo.textContent.replace(/\([^)]*\)/, `(${label})`);
  }
});

els.btnWireframe.addEventListener("click", () => {
  wireframe = !wireframe;
  els.btnWireframe.classList.toggle("active", wireframe);
  applyWireframeFlag();
});

els.btnOrbit.addEventListener("click", () => {
  autoOrbit = !autoOrbit;
  els.btnOrbit.classList.toggle("active", autoOrbit);
});

els.btnResetCam.addEventListener("click", () => frameObject(assetRoot));

els.envGroup.addEventListener("click", (e) => {
  const btn = e.target.closest(".seg");
  if (!btn) return;
  for (const s of els.envGroup.querySelectorAll(".seg")) {
    s.classList.toggle("active", s === btn);
  }
  applyEnvPreset(btn.dataset.env);
});

els.btnWindPlay.addEventListener("click", () => {
  windPlaying = !windPlaying;
  els.btnWindPlay.textContent = windPlaying ? "Pause Wind" : "Play Wind";
});

els.windSpeed.addEventListener("input", () => {
  windSpeed = Number(els.windSpeed.value);
  els.windSpeedVal.textContent = `${windSpeed.toFixed(1)}×`;
});

document.querySelectorAll(".inspector-tabs .tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    const id = tab.dataset.tab;
    document.querySelectorAll(".inspector-tabs .tab").forEach((t) => t.classList.toggle("active", t === tab));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `tab-${id}`));
    if (id === "wgsl") {
      const activeWgsl = els.wgslGroup.querySelector(".seg.active")?.dataset.wgsl || "cloud_wgsl";
      loadWgslShader(activeWgsl);
    }
  });
});

els.wgslGroup.addEventListener("click", (e) => {
  const btn = e.target.closest(".seg");
  if (!btn) return;
  for (const s of els.wgslGroup.querySelectorAll(".seg")) s.classList.toggle("active", s === btn);
  loadWgslShader(btn.dataset.wgsl);
});

els.btnCopyWgsl.addEventListener("click", async () => {
  if (!els.wgslCode.textContent) return;
  try {
    await navigator.clipboard.writeText(els.wgslCode.textContent);
    els.btnCopyWgsl.textContent = "Copied!";
    setTimeout(() => (els.btnCopyWgsl.textContent = "Copy WGSL"), 1200);
  } catch {
    els.btnCopyWgsl.textContent = "Select & Copy";
  }
});

document.getElementById("export-buttons").addEventListener("click", async (e) => {
  const btn = e.target.closest("button");
  if (!btn || btn.disabled || !rc || !activeAsset) return;
  const kind = btn.dataset.export;
  if (kind === "glb") {
    const fmt = activeInspect?.summary?.wind_max_sway_m != null ? "wind_glb" : "glb";
    triggerDownload(await rc.exportBytes(activeAsset, fmt), `${activeAsset}.glb`, "model/gltf-binary");
  } else if (kind === "quad_png") {
    triggerDownload(await rc.exportBytes(activeAsset, "quad_png"), `${activeAsset}_quad.png`, "image/png");
  } else if (kind === "lookdev6_png") {
    triggerDownload(await rc.exportBytes(activeAsset, "lookdev6_png"), `${activeAsset}_lookdev6.png`, "image/png");
  } else if (kind === "extra" && currentExtraExport) {
    triggerDownload(
      await rc.exportBytes(activeAsset, currentExtraExport.fmt),
      `${activeAsset}${currentExtraExport.ext}`,
      currentExtraExport.mime
    );
  }
});

els.btnSpec.addEventListener("click", async () => {
  if (!rc) return;
  const spec = await rc.inspect(null, "spec");
  els.specContent.textContent = spec.spec || JSON.stringify(spec, null, 2);
  els.specModal.showModal();
});
els.btnCloseSpec.addEventListener("click", () => els.specModal.close());

// Boot non-blocking WASM WebWorker
(async function boot() {
  try {
    resizeViewport();
    const t0 = performance.now();
    rc = await RootcauseWorkerClient.create(new URL("../pkg/rootcause_wasm.wasm", import.meta.url));
    const bootMs = performance.now() - t0;
    els.wasmStatus.textContent = `WASM Worker ready (${bootMs.toFixed(0)} ms)`;
    els.wasmStatus.className = "pill pill-ok";

    els.pipeEditor.value = PRESETS[0].script;
    await evaluateScript(PRESETS[0].script, true);
    loadWgslShader("cloud_wgsl");
  } catch (err) {
    els.wasmStatus.textContent = "WASM error";
    els.wasmStatus.className = "pill pill-err";
    els.errorBanner.textContent = `Failed to initialize Rootcause WASM: ${err.message || err}`;
    els.errorBanner.classList.remove("hidden");
  }
})();
