# Sky & atmosphere quality target

Reference: two UE5 viewport captures (CineCameraActor, "Lit", fixed camera, cloud time-lapse) of a
coastal headland — `x-video-2130377618625269824-1` (82 s, sun ~30°, midday) and `-3` (45 s, civil
twilight, sun below horizon). The author's stated method:

> physically based, Beer–Lambert extinction with raymarched sun shadows, a dual-lobe Henyey–Greenstein
> phase, multi-octave multiple scattering, and sky ambient and aerial perspective from precomputed
> atmosphere LUTs.

## What makes the reference read as real

| Observation | Cause |
|---|---|
| Strong white aureole around the sun; clouds near the sun glow silver, clouds away from it go blue-grey | Forward HG lobe (g≈0.8) on clouds + Mie phase in the atmosphere; HDR with exposure, no clamp |
| Sky is several distinct layers: altocumulus floccus patches, cirrus streaks, one low cumulus, a stratocumulus band at the horizon | Multiple cloud layers at different altitudes and noise scales |
| Thin altocumulus is bright, not grey | Multi-octave multiple scattering (thin media stay luminous) |
| Distant hills go blue and low contrast; horizon is a bright haze band | Aerial perspective from a froxel/LUT inscatter, not a scalar fog to one colour |
| Twilight: clouds toward the sun lit orange/pink, clouds opposite grey-blue; a dark horizon cloud band backlit | Sunlight per sample = transmittance LUT at that point (reddened through long air paths); sun below horizon still lights cloud bases at altitude |
| Twilight: far hills catch orange alpenglow while the foreground is in shadow | Same transmittance-coloured sun on terrain; sky ambient from LUT only |
| Clouds drift and evolve smoothly over time | Time-parameterised advection + coverage evolution |

## Where Rootcause is today (`crates/rootcause-atmo`)

- **Sky** (`weather.rs::evaluate_sky_rgb`): zenith→horizon colour lerp plus `pow` sun glow. No
  Rayleigh/Mie/ozone, no transmittance, everything clamped to `[0,1]` (LDR). Every `WeatherPreset` has
  sun elevation between 24° and 36°, so sunset/twilight cannot be expressed.
- **Clouds** (`weather.rs`): one slab in normalised units (`r_e = 18`), 14 steps, 2 sun-shadow taps.
  Shading is a lerp between hand-picked `c_dark`/`c_lit` colours, not radiance. The comment says
  dual-lobe HG, but the code uses a single lobe (`g = 0.54`) and then clamps it to `0.74..1.48`, which
  removes the silver lining. No multiple scattering, no sky-driven ambient, horizon handled by a fade.
- **Neural clouds** (`clouds.rs`): `32×32×16` density grid, 28-step preview, MLP weights set by hand
  ("analytically distilled"), not trained. The preview renders as a uniform haze (seed 42, coverage
  0.52). The "Grassi neural" label overstates what it is.
- **Aerial perspective**: `aerial_fog_factor` is a scalar exponential; colour comes from the horizon
  constant.
- **Engine export**: `integrations/unreal5/RootcauseWorldImport.py` sets up no SkyAtmosphere,
  VolumetricCloud, height fog or sun. The look is lost at the engine boundary.

## Roadmap to the target (in order of payoff)

1. **Physical atmosphere, Hillaire 2020 LUTs, in metres.** Transmittance (256×64), multiple-scattering
   (32×32), sky-view (192×108), aerial-perspective froxels (32×32×32). Earth defaults: Rayleigh
   β = (5.802, 13.558, 33.1)·10⁻⁶ m⁻¹, H = 8 km; Mie β_s = 3.996·10⁻⁶, β_a = 4.4·10⁻⁶, H = 1.2 km,
   g = 0.8; ozone absorption (0.650, 1.881, 0.085)·10⁻⁶, tent centred at 25 km, 30 km wide. All of
   this is milliseconds on CPU and works in WASM. Allow sun elevation down to −10°.
2. **HDR end to end.** Return radiance, remove the `[0,1]` clamps, apply exposure + one tonemapper at
   output only.
3. **Cloud lighting rewrite.** Physical extinction (σ_t per metre), Beer–Lambert with a 6-tap cone
   shadow march, dual HG (g₁ = 0.8, g₂ = −0.3, blend 0.7), Wrenninge multi-octave scattering (N = 3,
   a = b = c = 0.5), ambient from the sky-view LUT (top/bottom), sun colour from the transmittance LUT
   at the sample's altitude, aerial perspective applied to the cloud's front depth.
4. **Cloud layers.** Low cumulus/stratocumulus (1–3 km), mid altocumulus (3–5 km, 200–500 m thick,
   high-frequency floccus erosion), cirrus (7–10 km, 2D flow-advected texture). Presets choose a mix.
5. **Time.** Add `time_s`: wind advection per layer plus slow coverage/erosion evolution.
6. **Terrain/vegetation lighting.** Sun = transmittance-coloured; ambient = sky irradiance SH from the
   LUT; distance haze = froxel inscatter + transmittance.
7. **Engine export of the same parameters.** UE5 SkyAtmosphere implements the same Hillaire model, so
   Rayleigh/Mie/ozone/sun parameters transfer 1:1; also VolumetricCloud layer heights/coverage and
   DirectionalLight. Equivalent setups for Godot 4 and Three.js.
8. **Neural clouds.** Train the MLP against the step-3 raymarcher as ground truth, or rename it to
   reflect that its weights are hand-set.

Previews for this work should stay ≤ 512 px, and builds should run with `cargo build -j 4`, to keep
the dev machine responsive.

## Status (2026-12-10): steps 1–8 landed

- **Atmosphere** — `crates/rootcause-atmo/src/atmosphere.rs`. Transmittance 256×64, multiple
  scattering 32×32, sky view 192×108, all in km with the Earth values above (Mie absorption is
  0.444·10⁻⁶ m⁻¹, as in UE's defaults). Aerial perspective is a 12-step march per ray over the LUTs
  rather than a froxel volume, which is cheaper on the CPU. A 64-entry azimuth ring holds the colour of
  20 km of near-ground air, which the legacy renderer uses as its fog colour. Base LUTs are cached per
  haze, sky states per sun direction; a full build is well under 0.2 s.
- **HDR** — `WorldWeather::evaluate_sky_radiance` returns unclamped radiance relative to unit sun
  illuminance. `evaluate_sky_rgb` applies a metered exposure (partial adaptation, exponent 0.4) and
  encodes for the display-referred biome renderer, whose resolve feeds the same linear value to the
  shared tonemapper `aces_filmic` (Hill's RRT+ODT fit, RGB rather than per channel, so bright
  saturated colour desaturates as in Unreal).
  `refresh_physical_sky` re-derives `sun_rgb`, `ambient_rgb` (metered sky irradiance) and the fog
  colour, so terrain lighting follows the sky from noon to twilight.
- **Clouds** — low layer in physical units, Beer–Lambert with an 8-tap sun shadow march (dense
  within tens of metres of the point, so billows shade each other), dual HG (0.8 / −0.3, blend 0.7),
  4 Wrenninge octaves (a 0.4, b 0.7, c 0.5), sky/ground ambient from the LUTs and aerial perspective
  at the cloud's mean depth. Deep multiple scattering is a two-stream diffuse field along the beam:
  with k = ¾(1 − g), g = 0.85, it falls linearly from about E/π at the sunlit face to T_d·E/π at the
  far one, `(0.5 + k·τ_far) / (1 + k·(τ_sun + τ_far))`, weighted by 1 − e^(−2(1−g)τ), so sunlit faces
  reflect like a thick cloud's albedo and bases pass on only the diffuse transmission. A 3-tap march
  away from the sun gives τ_far. Measured on large fair cumulus at 45° sun, bases come out at about
  0.45 of the sunlit faces before tonemapping (it was 0.72; test
  `cumulus_bases_are_grey_under_bright_sunlit_faces`).
- **Cloud sampling** — the march is two-speed: coarse steps find cloud, then it backs up a step and
  continues at a quarter of it (up to 1.5× that in thin parts) until a run of clear samples, never
  backing into air it has already sampled finely. That resolves the visible surface to a fraction of
  an optical depth instead of wherever one jittered step lands, which removed the edge grain. Shadow
  samples past 0.6 km, and the far-side and skylight samples, use the bubble shapes without billow
  noise. The finest detail is dropped beyond 25–35 km, dithered, where it is sub-pixel. Both
  renderers supersample sky pixels that differ sharply from a neighbour (`sky_edge_pixels`, four
  rotated-grid samples averaged in linear light, about 10% of pixels on a cumulus sky), which
  smooths cloud silhouettes. Together the sky costs about 1.5–2× what it did before these changes. For stratiform decks `cloud_cover` maps onto measured quantiles of the shape field, so it
  is an area fraction.
- **Cumulus** — fair-weather cumulus (the Fair and WinterSnow presets) are individual clouds: one
  per jittered cell of a 1.8 km grid, present where a broad (about 14 km) coverage field allows,
  with sizes skewed toward small clouds. Each is an asymmetric, gently downwind-sheared cluster of
  two to five anisotropic rising turrets (0.4–0.9 as tall as wide), sculpted by ~550 m convective
  lobes, ~250 m billows, 3-octave 3D turbulence, and ~90 m fine detail, with an undulating LCL
  condensation base (no flat circular cutout) and a 4-tap fanned upper-hemisphere `tau_up` cone.
  Each cloud grows and dissolves over 20 minutes, after which its cell hosts a new one. Cover is calibrated as area fraction (within 0.06 up to
  0.5) and saturates near 0.65, where real skies turn to stratocumulus. Tall clouds show their
  sides, so from the ground a 0.5 cover hides about 80% of the sky; the Fair preset uses 0.3.
- **Upper layers (step 4)** — `mid_cloud_cover` adds altocumulus floccus at 4.2 km (0.45 km thick,
  σ 14/km): patches and streets of small domed cells built from two cell scales. `high_cloud_cover`
  adds cirrus at 8.5 km (σ 1.6/km, so never opaque): patchy fibres along `wind_az_deg` with a bend
  and fray warp. Layers composite far to near with their own aerial perspective, and the sun-cone
  metering multiplies their transmittances. Sky light in clouds counts its multiple scattering
  (0.9 L instead of the single-scatter L/2), so clouds in the Earth's shadow at dusk match the sky
  around them instead of reading as silhouettes.
- **Twilight colour** — ozone absorption is averaged over the display primaries (red 2.6·10⁻⁶ m⁻¹
  instead of the 680 nm sample 0.65·10⁻⁶): the Chappuis band peaks near 600 nm, inside the red
  primary. With the 680 nm value the twilight zenith came out magenta; it is now blue, as in the
  reference.
- **Camera** — `sun_glare` adds lens/sensor glare around the sun (exponential core plus a `1/θ²`
  tail, scaled by `sun_visibility`, the cloud transmittance toward the disk). It is a camera effect,
  applied by `evaluate_sky_linear_with` / `evaluate_sky_rgb` but not by `evaluate_sky_radiance`.
  Both the biome renderer (`blit_ssaa_filmic`) and `sky_lookdev` now carry unclamped linear HDR all
  the way to resolve, running a 6-level energy-conserving Jimenez pyramid bloom (`bloom.rs`,
  `strength = 0.03`, C¹ shoulder `knee = 8.0`, `max_luma = 64.0`), a lens vignette (corners at
  0.55× linear light), ACES filmic tonemapping, gamma 2.2, and subtle deterministic TPDF film grain
  (`0.006` sRGB) to eliminate 8-bit sky gradient banding.
- **Surface lighting & terrain optics (step 6)** — `WorldWeather::surface_lighting()` (cached per weather state)
  returns a `SurfaceLighting` in exposed linear radiance: the transmitted sun, second-order SH of the
  clouded sky (Ramamoorthi–Hanrahan irradiance) plus an exact ground term `(1 − n_z)/2` for a ground
  albedo the caller supplies, and a 129² grid (±8 km, 125 m cells) of cloud transmittance toward the
  sun from the same cloud layers the sky draws. The grid uses delta scaling, `τ (1 − g²)`, because
  light scattered forward by a few degrees still lands like direct sun: thick cumulus casts dark
  shadows, cirrus almost none. Terrain uses energy-conserving Lambert + height-correlated Smith GGX
  rough specular (`F0 = 0.04`) and grazing Fresnel sky sheen driven by per-pixel material roughness,
  world-space horizon-based AO (4 IGN-rotated azimuths × 3 radii above the macro tangent plane), and
  physical soft sun shadows from `SUN_ANGULAR_RADIUS` with full umbra behind ridges. Foliage keeps
  wrapped N·L, back-lit translucency and a cuticle glint, scaled by the physical sun.
- **Aerial perspective & light shafts** — `WorldWeather::aerial_perspective(&sky, &lighting)`
  replaces scalar height fog across terrain, water, flora, and imposters with per-channel RGB
  Rayleigh/Mie transmittance and inscatter from the Hillaire LUTs (`SkyState::ms_view`), tracing
  3D slanted volumetric light shafts through `SurfaceLighting::cloud_shadow` (8 jittered steps when
  sunlit cloud shadows are active), layering boundary-layer mist only above the clear-air baseline
  (`Cloudy`/`Overcast`/`RainStorm`/`FogWhiteout`), and continuing past 8 km through curved-Earth
  `BaseLuts::integrate`.
- **Water** — Schlick Fresnel (F0 0.02) over a cached `384×96` upper-hemisphere `ReflectionSky`
  dome (populated via single-speed `march_clouds_fast`, ~2.55× less fjord benchmark CPU time), an
  unclamped HDR GGX sun-glitter lobe with Cox–Munk slopes (σ² = 0.003 + 0.00512·U for wind U m/s),
  and upwelling body colour lit by the refracted sun and sky. Fjord-style mirror reflections of the
  shore remain.
- **Below the horizon** — rays that leave the world downward see the planet's surface through the
  air (`below_horizon_radiance`); in the biome renderer the extended ground plane continues with
  local cloud shadows, biome surface albedo, and physical aerial perspective so the world edge
  dissolves seamlessly into the sky.
- **Time (step 5)** — `WorldWeather::time_s` moves each layer with its own wind along
  `wind_az_deg`: low clouds at 2 + 1.4 U m/s, altocumulus at 10 + 1.2 U, cirrus at 22 + 2 U (U the
  surface `wind_mps`). Low clouds also change shape, drifting through the noise domain by about one
  cloud size per 15 minutes with faster small-scale churn; altocumulus cells form and fade over
  about 10 minutes; cirrus is carried unchanged. Cloud shadows and lighting follow, since they are
  keyed on time. `biome_world(..., time_s=)` and the lookdev's `t=` set it; exposure re-meters per
  frame, so it adapts gently (about ±0.15 EV in a fair-weather timelapse) as clouds pass the sun.
- **Sun position** — `biome_world(..., sun_elev=, sun_az=)` (−12°..89°). `jolteon.rs` still clamps
  the exported sun to 8°..75° for the path tracer.
- **Scene overrides** — `biome_world(..., cloud_cover=, mid_cover=, high_cover=, haze=, time_s=)`,
  also on the `weather` stage.
- **Lookdev** — `cargo run --release -p rootcause-atmo --example sky_lookdev -- preset=fair elev=14
  az=200 pitch=3.2 yaw=-13 fov=80 w=620 h=349 out=sky.ppm` (keys: `low` `mid` `high` `haze` `ev`
  `vig` `wind` `t` `seed`). The arguments above reproduce the day reference framing (sun about 15° up, 13° left
  of centre, 80° horizontal field of view); `elev=-2.3 yaw=-50 ev=0.5` the dusk one.

Measured against the reference frames with the matched camera (mean sRGB of sky bands, clouds
included), the dusk sky is within about 10 levels per channel from zenith to horizon; the day sky
is within about 15, still slightly less saturated at the top and warmer at the horizon near the sun.

- **Dusk clouds & grazing cumulus** — `cloud_twilight_light` blends altitude-local
  multiple-scattered twilight skylight (`ms_lookup(r_p, mu_p)`) and broadband grazing twilight
  fill when the direct beam is heavily attenuated, muting dusk altocumulus from oversaturated red
  into dusty rose-pink without altering daytime clouds. `SkyState::horizon_sun_radiance`
  (solar-side horizon band `1°..7.5°`) adds lateral twilight afterglow (`Purpurlicht`) illumination
  onto low cumulus flanks and undersides so clouds inside Earth's shadow tint dusty rose-mauve
  (`R > B > G`) instead of flat neutral charcoal grey. `march_clouds` uses continuous
  perspective-adaptive coarse steps (`base_dt * (1 + d_path / dist_scale)`) with optical fine steps
  capped at `0.08 km`, removing integer step-count seams and grazing horizon banding.

- **Coastal dry-grass headland & open ocean biome (`15_coastal_headland`)** — added
  `WwfBiome::CoastalHeadland` (`crates/rootcause-eco/src/biomes.rs`) and full terrain/ocean
  rendering (`crates/rootcause-export/src/biome_world.rs`). Smooth-unioned rolling dry-grass
  headland ridges drop over craggy dark basalt sea cliffs (with darkened low-roughness wet splash
  zones `0..4 m` above sea level) into an open ocean bay extending 80 km to the curved-Earth
  horizon, framed by a distant ridged cape catching aerial perspective. `eval_ocean_surface`
  evaluates a 6-band directional trochoidal wave spectrum (`λ = 3.1..61 m`, deep-water dispersion
  animated over `time_s`, spatial group modulation, and distance anti-aliasing), capillary ripples,
  backlit turquoise crest subsurface scatter, wind-driven whitecaps, and rolling shoreline surf
  foam shaded physically under sun and sky.

- **Engine export (step 7)** — `WorldWeather::to_sky_export(target)` (`crates/rootcause-atmo/src/sky_export.rs`)
  serializes the full Hillaire 2020 atmosphere (planet/atmosphere radii, Rayleigh/Mie/ozone per-km
  coefficients + UE5 `(normalized_rgb, scale)` pairs, scale heights, ozone tent, Mie `g`, ground
  albedo), sun ephemeris (down to `-12°` twilight, solar disk angle, transmittance, sky SH9
  irradiance, metered exposure), active cloud strata (base altitude, thickness, `σ_t`, cover,
  per-layer wind speed, dual-lobe HG + Wrenninge octaves), and boundary-layer mist above clear-air
  baseline into `*_sky.json` (exported via `--out sky` / `sky_json` / `world_bundle` and
  `inspect(..., "sky")`).
  - **Unreal Engine 5** (`integrations/unreal5/RootcauseWorldImport.py`): reads `*_sky.json` and
    spawns/configures `SkyAtmosphere` (1:1 Hillaire parameters), `DirectionalLight`
    (`bAtmosphereSunLight`, exact pitch/yaw rotator, solar disk angle, cloud shadows), `SkyLight`
    (real-time capture), `VolumetricCloud` (combined layer bottom/height, trace distance, ground
    albedo, per-layer plan), and `ExponentialHeightFog` (mist above clear-air baseline only).
  - **Godot 4** (`integrations/godot4/addons/rootcause/rootcause_world_importer.gd` +
    `shaders/godot4_sky.gdshader`): spawns `DirectionalLight3D` and `WorldEnvironment` backed by a
    drop-in Hillaire 2020 + 3-layer volumetric cloud `shader_type sky` shader (with
    `PhysicalSkyMaterial` fallback), ACES tonemapping, and aerial perspective/height fog.
  - **Three.js** (`integrations/threejs/rootcause_sky.mjs` + `shaders/threejs_sky.glsl`, scaffolded
    via `rootcause init-kit threejs` and wired into `playground/app.mjs`): builds the matching
    Hillaire 2020 + 3-layer wind-advected cloud dome, syncs `DirectionalLight`, `HemisphereLight`,
    `FogExp2`, and ACES Filmic exposure.

- **Neural clouds (step 8)** — replaced the hand-set ("analytically distilled") MLP weights in
  `crates/rootcause-atmo/src/neural_mlps.rs::build_grassi_cloud_mlp_512mac()` with weights trained
  in PyTorch on a Google Colab Tesla T4 GPU (`experiments/neural_clouds/train_grassi_mlp.py` and
  `train_grassi_mlp.ipynb`, saved in `grassi_512mac_weights.json`) against 120,000 exact Step-3
  physical raymarcher ground-truth samples (`crates/rootcause-atmo/examples/export_cloud_dataset.rs`).
  Upgraded `GeneratedNeuralClouds` (`crates/rootcause-atmo/src/clouds.rs`) to a `48×48×24`
  domain-warped Worley/fBm cumulus volume with 4-level mip pyramid, fixed physical-km Grassi
  13-float descriptors (`[0..1.0] km` upward cone + `[0.04..1.65] km` sun march + `cos(view, sun)`),
  `eval_step3_ground_truth`, and a Hillaire 2020 physical sky + ACES filmic preview renderer.
  Validation parity on 12,000 held-out samples: `sun_multi_scatter` R² = 0.900 / MAE = 0.049,
  `sky_ambient` R² = 0.967 / MAE = 0.020, `ground_bounce` MAE = 0.031 (exact 512 MACs, zero-dep
  CPU/WASM/WGSL parity).

- **Textured CC0 photogrammetry PBR materials** — added a pure-Rust, zero-dependency PNG decoder
  (`crates/rootcause-export/src/png.rs::decode_png`, full RFC 1950/1951 zlib+DEFLATE + PNG filters
  0..4 for Gray/GrayA/RGB/RGBA/Indexed 8- and 16-bit PNGs) and mipmapped PBR material library
  (`crates/rootcause-export/src/pbr_materials.rs::PbrMaterialLibrary`) supporting 8 canonical
  terrain slots (`coastal_dry_grass`, `basalt_cliff`, `meadow_grass`, `forest_floor`,
  `alpine_granite`, `desert_sand`, `snow_pack`, `asphalt_road`).
  - Real CC0 Poly Haven photogrammetry packs live in `assets/pbr/<slot>/` (`albedo.png`,
    `nor_gl.png`, `arm.png`, `disp.png`, fetched via `scripts/fetch_cc0_pbr.py` — 2.89 MB total at
    `256²`, with optional `--res 1024` local upgrade or `pbr_dir="..."` DSL override) and load
    automatically on native targets; `wasm32` and missing slots fall back seamlessly to
    deterministic `256²` built-in PBR sets so WASM binaries stay `< 1 MB`.
  - Sampling combines linear-light mip pyramids with Toksvig normal-variance roughness widening,
    logarithmic `4×` multi-octave Deliot–Heitz (2019) stochastic hex-tiling (keeping crisp detail
    from 1 m close-ups to 1 km aerial views without mip-blur mush or grid repetition), 3-axis
    Whiteout triplanar projection on steep sea cliffs (zero UV stretching), contrast-preserving
    chromatic transfer (`tint_pbr_albedo`), and height-lerp multi-layer blending (`height_lerp_pbr`)
    for rock ledges poking through turf and snow collecting in crevices.
  - Integrated across the infinite terrain raymarcher (`biome_world.rs`), the multi-threaded
    `.glb` biome PBR baker (`bake_biome_terrain_pbr`), the alpine massif PBR baker
    (`terrain_pbr.rs`), and `inspect(..., "terrain")` telemetry (`pbr_materials`).
