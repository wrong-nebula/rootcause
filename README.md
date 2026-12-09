# Rootcause

**A pure-Rust (`2.13 MiB` Native CLI / `1.77 MiB` zero-dep WASM) headless procedural nature & world engine built for AI agents and game engines — Three.js, Godot 4, Unity, Unreal Engine 5, and Blender Cycles.**

Inspired by [Forma](https://github.com/wrong-nebula/forma), Rootcause delivers a compact declarative pipe DSL (`Rootcause-Pipe`), GBNF grammar for constrained decoding, O(1) Copy-on-Write transactional state, a 4-tool stdio MCP server (`eval`, `inspect`, `tx`, `export`; `~359`-token tool schema), zero-GPU studio & 6-frame blind-critic lookdev previews, and **0-token-when-clean deterministic lint** across an entire physically grounded natural world stack:

- **Milestone 1 (`flora`, complete):** Dual-view blueprint-guided botanical growth across **15 original species & understory archetypes** (`scots_pine`, `european_beech`, `banana`, `coastal_redwood`, `silver_birch`, `japanese_maple`, `weeping_willow`, `live_oak`, `american_elm`, `norway_spruce`, `european_larch`, `southern_magnolia`, `fern`, `alpine_shrub`, `tussock_grass`), Superformula 3D leaves + 2D space-colonization venation, mean-calibrated spray cards, biomechanical auto-rigging & wind (**McMahon 1973**, **Habel 2009**, **Hsu 2022/23**, **Quigley 2017**, **Ennos 2000 / Tadrist 2016**), Pivot Painter 2.0 (2×EXR + `TEXCOORD_1`), glTF 2.0 skeletal wind clips, and cropped hemi-octahedral depth-parallax impostors (`quad`, `strips8`, `radial_star`, `convex_hull`, and **Tangram 6+1** `2–6` tri stacked trapezoids + `1`-tri `Far1` LOD backed by a `21.5 KB` `6×896` zero-clip LUT) with coverage-preserving mips (`< 0.4%` drift) and drop-in Three.js / Godot 4 / Unity / UE5 shaders.
- **Milestone 2 (`terra`, complete):** Tectonic uplift & **Braun–Willett / Tzathas (2024)** analytical stream-power erosion, **Barnes (2014)** Priority-Flood (`0` sinks), **procedural hydrological water networks** (`water_network(...)` — dendritic rivers, Priority-Flood alpine lakes, Beer-Lambert depth absorption, whitewater waterfalls/rapids, and `uv2` flowmaps), **GEM-15** zero-drift detail synthesis, **PALIMPSEST** geomorphometry (**Tarboton $D_\infty$**, **Zakšek SVF**, **Yokoyama Openness**, **Chiba RRIM**, **Hesse LRM**, **Roering 1999** nonlinear soil creep), **Kroy–Sauermann–Herrmann** FFT continuum dunes + **Swift–Hohenberg** forking ripples, **3D strike/dip structural geology** + `loverocks` finite elliptical joint-set fractures (chronological T-terminations) + watertight Freudenthal Marching Tetrahedra SDF rocks/cliffs (`NM=0, B=0`) + habitat 3D volumetric moss, coupled **ecological succession** with exact UE5 `unreal_triangles` ground snap (`< 1e-12 m`), wind-sculpted **snow/sastrugi/lee-drifts** + Whiteout overcast SH lighting, and **512-MAC Grassi Neural Volumetric Clouds**, **Snow SSS**, and **Impostor Relight** inline WGSL MLPs.
- **Milestone 3 (`world stack`, complete):** **PALIMPSEST Cloth Simulation Filtering (CSF)** for bare-earth DTM + Canopy Height Model (CHM), physically calibrated **`hypbr` PBR material cards** (`llms.txt` catalog + `| material("...")`), **`forma` architectural pad grading** (`| stamp_pad(...)`) with Roering earthwork aging, and the **6-frame blind-critic lookdev sheet & automated visual audit** (`lookdev6_png`, `inspect(..., "lookdev")`).

---

## Cross-engine goal planner

Generate an environment as its own goal, or pass its exported assets to compatible downstream operations. A local RootCause binary can join the planner alongside the four core engines. The goal planner works backward from the requested outputs, selects producers and reuses shared prerequisites. Rigid assembly is one available recipe. [Goal planner guide](https://github.com/wrong-nebula/forma/blob/main/examples/goal-planner/README.md)

Available engines include [Forma](https://github.com/wrong-nebula/forma) for geometry and CAD export, [Hullyeah](https://github.com/wrong-nebula/hullyeah) for mesh conditioning and collision hulls, [BoneDry](https://github.com/wrong-nebula/bonedry) for rigging and animation, [Jolteon](https://github.com/wrong-nebula/jolteon) for lighting and rendering, and RootCause for optional world generation.

## Workspace Crates (`11` Crates, `89/89` Tests, `0` Warnings)

| Crate | Responsibility |
|---|---|
| `rootcause-core` | Canonical frame (meters, RH Z-up), deterministic RNG, 3D noise, `Rootcause-Pipe` DSL + GBNF, `hypbr` PBR material cards, QEM + foliage-aware multi-LOD decimator (`lod.rs`), welded manifold audit, `rootcause_manifest.json` |
| `rootcause-flora` | `scots_pine`, `european_beech`, `banana` ontogenetic generators, dual-view SVG blueprint space colonization, Superformula 3D leaves + venation, calibrated spray cards |
| `rootcause-physics` | McMahon buckling lint, Habel tapered beams & spectral wind, Ennos/Tadrist petiole torsion, Hsu sag-free inverse-statics preload, Quigley articulated gust solver |
| `rootcause-impostor` | Zero-GPU cropped hemi-octahedral depth-parallax baker, coverage-preserving alpha mips, depth dilation, normal spread, `quad`/`strips8`/`radial_star`/`convex_hull`/`tangram6` (Tangram 6+1 896-row LUT + Far1 1-tri LOD) proxies |
| `rootcause-terrain` | `HeightField`, UE5 `unreal_triangles` snap, Priority-Flood, analytical stream-power erosion, coupled particle **hydraulic droplet erosion + thermal talus weathering**, hero **`alpine_massif`** (`512²`–`1024²` `jagged_peaks`/`volcanic_ridge`/`emerald_crags`), hydrological `water_network`, seamless `world_tile` chunks, switchback `road_network`, `.r16`/ESRI `.asc` DEM ingestion (`import_heightmap`), Roering creep, GEM-15 zero-drift, Tarboton $D_\infty$/SVF/RRIM, **`directed-desert` two-scale Kroy–Sauermann–Herrmann FFT continuum erg** + Swift–Hohenberg ripples, PALIMPSEST LiDAR CSF, `forma` earthwork pads |
| `rootcause-geology` | 3D strike/dip strata, 6 lithologies (`granite`, `sandstone`, `limestone`, `basalt`, `slate`, `fjord_overhang`), chronological T-terminated elliptical joints, watertight Freudenthal Marching Tetrahedra (`NM=0, B=0`), habitat 3D moss, terrain cliff extraction |
| `rootcause-eco` | **All 14 WWF global terrestrial biomes + 5 desert soil geologies**, planetary `(lat, lon, elev_m)` climate classifier, fast O(N) 4-strata scatter with zero-bleed highway/shoulder exclusion, exact `unreal_triangles` snap (`< 1e-12 m`), cross-engine JSON/CSV/32-byte `.rcsi` export |
| `rootcause-atmo` | Coupled global `WorldWeather` (`fair`, `cloudy`, `overcast`, `fog_whiteout`, `rain_storm`, `winter_snow`) + 14-step jittered 3D volumetric cumulus/stratocumulus clouds (Beer-Lambert + Henyey-Greenstein) & height fog, wind-sculpted snowpack/sastrugi/lee-drifts, 512-MAC Grassi Neural Clouds + Snow SSS + Impostor Relight WGSL MLPs |
| `rootcause-export` | O(1) CoW `RootcauseSession`, pure-Rust `.glb` (with procedural PBR + **`2048²` terrain & biome PBR baker** + `TANGENT` + QEM/foliage LOD budgets), `biome_world(...)` / `planet_tile(...)` composed worlds, SmartImposter 1-box AABB baker & WGSL/MSL/HLSL/GLSL RT shaders, **linear `2×2` SSAA + 32-direction Contact SSAO + 1-Bounce SSGI + waxy leaf cuticle specular + water reflections + Mie crepuscular sun shafts + roadside curbs + hybrid real 3D `FloraMesh` (`768×768` bilinear `3×3` PCF shadows) + `10,000–25,000+` 1-box `SmartImposter` raymarched mid/far & aerial forests + CSR spatial-grid directional tree shadows** dual `street | air` & 4-weather reflective fjord renderer + `directed-desert` Journey sand optics, `.rcsi`/`.exr`/`.png`/`.r16`, external `jolteon` Metal 3 pipe & inside-world `jolteon eval` (`street`/`air`) adapter, Blender 4+ Cycles kit |
| `rootcause-cli` | Native CLI (`2.13 MiB`) + 4-tool stdio MCP server (`spec`, `gbnf`, `eval`, `jolteon`, `init-kit`, `batch`, `generate`, `lint`, `mcp`) |
| `rootcause-wasm` | Zero-dependency `wasm32-unknown-unknown` binary (`1.77 MiB`) + ESM & WebWorker wrappers in [`pkg/`](pkg/) |

---

## Quickstart

### 1. Build, Test (`89/89`), and Verify Cross-ISA Parity

```bash
cargo test --workspace
cargo build --release -p rootcause-cli
./scripts/build_wasm.sh   # builds pkg/rootcause_wasm.wasm with build-machine paths stripped
node scripts/verify_parity.mjs
```

#### Seed-population consistency check

A species must hold up across seeds, not only for the default one. `rootcause population` grows `--seeds` individuals (default `100`, seeds `1..=100`) at maturity. It measures each one and fails any trait where more than `5%` of them disagree with the species profile. The checks are profile height (`±25%`), crown spread (`±30%`), cone shape for `conical`/`spire` habits, hanging twigs for `weeping`/`drooping_twigs`, watertight wood, attached leaves and `lint_skeleton`. Each trait states its basis (the profile field and its source URL, or that it is a modeling threshold), and each failure lists expected vs. realized values for the first failing seeds. Like `lint`, it prints nothing when the population is consistent; `--report` prints the full JSON. The protocol follows PlantWeaver's population check ([arXiv:2611.36896](https://arxiv.org/abs/2611.36896)).

```bash
./target/release/rootcause population tulip_tree eastern_hemlock --seeds 32
./target/release/rootcause population --all --report > population.json
```

### 2. Evaluate a Unified `Rootcause-Pipe` World Script

```bash
./target/release/rootcause eval -e '
units("m"); seed(42); target("unreal5");

pine = tree("scots_pine", height=13.5, age=0.85)
     | guide_blueprint(demo=true)
     | auto_rig(buckling_margin=4.0)
     | wind(mode="pivot_painter_2", gust_mps=12.0)
     | impostor(views=64, proxy="strips8", parallax=true)

alpine = uplift_ridge(size=80, cell_m=8.0, peak_m=260.0)
       | erode_analytical(time_myr=0.9, stages=16)
       | detail_zero_drift(amp_m=2.0)
       | stamp_pad(x=12.0, y=-8.0, width_m=20.0, length_m=14.0, age_years=120.0)
       | geomorph()

cliffs = extract_cliffs(terrain="alpine", lithology="limestone", min_slope=35.0)
forest = ecosystem(terrain="alpine", biome="temperate", years=70, cliffs="cliffs")
snow   = snow_field(terrain="alpine", depth_m=1.5, wind_deg=35.0, whiteout=0.65)
sky    = neural_clouds(coverage=0.52, sun_elev=24.0)
' --out glb,lookdev6_png,terrain_bundle,world_bundle,manifest --out-dir ./out
```

### 3. Run the 4-Tool Stdio MCP Server

```bash
./target/release/rootcause mcp
# Exposes: eval, inspect, tx (begin/commit/rollback/undo/redo/status/reset), export
```

### 4. Use the Zero-Dependency WASM Package (Direct or Non-Blocking WebWorker)

```js
import { RootcauseWasm } from "./pkg/rootcause.mjs";
import { RootcauseWorkerClient } from "./pkg/rootcause-worker.mjs";

// Direct synchronous API (Node.js or browser)
const rc = await RootcauseWasm.init();
const report = rc.eval(`
  units("m"); seed(42); target("threejs");
  fjord = rock("fjord_overhang", size_m=4.2, joints=3, moss=0.65) | material("alpine_granite")
`);
const glbBytes = rc.exportBytes("fjord", "glb");

// Off-main-thread WebWorker API (zero-copy ArrayBuffer transfer; auto-falls back in Node.js)
const worker = await RootcauseWorkerClient.create();
await worker.eval(`units("m"); seed(42); pine = tree("scots_pine", height=13.5)`);
const pineGlb = await worker.exportBytes("pine", "glb");
worker.terminate();
```

### 5. Path-Trace with External `conductor/jolteon` (Zero-Vendoring Interop)

Rootcause discovers the external `jolteon` binary automatically (`JOLTEON_BIN`, `PATH`, or sibling `../jolteon/target/release/jolteon`) and pipes in-memory `.glb` bytes over stdin — automatically benefiting from every future `jolteon` release without recompiling Rootcause:

```bash
# Verify discovered jolteon binary
./target/release/rootcause jolteon --which

# Path-trace any Rootcause-Pipe expression on Metal 3 HW-BVH + OpenPBR + AgX + --strict oracle
./target/release/rootcause jolteon \
  -e 'pine = tree(species="scots_pine", age=0.88, height=15.0) | guide_blueprint(demo=true)' \
  --mode pt --spp 48 --res 640x640 --out-dir ./out

# Path-trace inside a composed biome world at eye-level (`street`) or aerial (`air`) via `jolteon eval`
./target/release/rootcause jolteon \
  -e 'w = biome_world(biome="05_temperate_conifer", weather="winter_snow", snow_load=0.78)' \
  --view street --spp 32 --res 768x480 --out-dir ./out

# Forward any future jolteon flags verbatim after `--`
./target/release/rootcause jolteon world.rcp --mode fast --sheet 4view -- --tone agx_punchy

# Also available in `eval --out` and MCP `export`:
# jolteon_pt | jolteon_fast | jolteon_rt | jolteon_sheet | jolteon_turn6 | jolteon_street | jolteon_air
```

### 6. Launch the Interactive Three.js + WASM Playground & 50k-Tree World Composer

Zero build step, zero npm install — runs off the main thread via `RootcauseWorkerClient` (`pkg/rootcause-worker.mjs` + `1.77 MiB` `pkg/rootcause_wasm.wasm`):

```bash
node playground/serve.mjs
# Open http://127.0.0.1:4173/playground/
```

Features **19 world, biome & arboretum presets** (including a **2×2 Seamless Streaming Alpine Basin** using `world_tile(tx, ty)` with `0.0 m` edge seam, plus Phase E **SmartImposter 1-Box**, **Winter Conifer**, **Sahara `directed-desert`**, **Coastal Mangroves**, and **Planet Tile** presets), a **Biome, Desert & Planet Studio** (all 14 WWF biomes, 5 `directed-desert` soil geologies, 6 coupled weather presets, live Snow Load slider, and `(lat, lon, elev)` planet tile generator), live `Rootcause-Pipe` editing (`Cmd/Ctrl+Enter`), O(1) CoW Undo/Redo, 60 FPS Three.js `OrbitControls`, Quigley skeletal wind playback, animated **`uv2` flowmap PBR water shader** ([`shaders/threejs_water.glsl`](shaders/threejs_water.glsl)), live WebGL2 **SmartImposter 1-Box (12-Tri Dual-Depth Raymarch)**, **Tangram 6+1**, and **Far1 (1-Tri)** impostor shaders, 32-byte `.rcsi` forest downloads, and a **World Composer** rendering multi-tile terrain + hydrological rivers/lakes + cliffs + up to **50,000 GPU-instanced Tangram 6+1 / Far1 trees**.

#### Annual tree growth

Choose **Annual tree growth** in the preset menu to generate and export a mesh. Open **Annual growth viewer** beside the menu to scrub years 0–60, rotate the tree, or replay light competition, energy routing, and structural load. The light view reruns the same seed with gravitational bending paused. The energy view plays three annual cycles. Forks share a single annual extension budget. European beech gives the trunk leader a larger share during its first 15 years. Its annual preset models an open-grown crown. Lateral extensions spread more in the lower crown, successive lateral buds favor alternating sides, and weak outer twigs make short extensions. In **Structural load**, click a branch to inspect its base radius, the three competing radius requirements, and the bending moments from wind and gravity. Retained wood shows the rule and year that last increased its radius. Recorded frames expose these measurements in `frame.loads`, indexed like `frame.branches`.

```text
beech = tree("european_beech", growth="annual", years=60, seed=42)
birch = grow_tree("silver_birch", years=25, seed=7, record=true)
```

Annual growth starts with an 18 cm stem. Each year, tips sample 26 directions in a 12.5 cm shadow grid. Light accumulates toward the root, the available growth budget splits at forks, and under-supplied limbs are shed. The structural pass sizes wood from subtree weight, 30 m/s wind loading and buckling resistance, then applies incremental gravity sag. These are illustrative growth models for European beech, silver birch, Japanese maple, live oak, American elm, Norway spruce, European larch and southern magnolia. [Self-organizing tree models for image synthesis](https://algorithmicbotany.org/papers/selforg.sig2009.html)

The default `tree(...)` uses the existing species generator. In annual mode, `years` controls age and height emerges from growth. The species configuration files under `crates/rootcause-flora/src/growth/` control shoot extension, apical dominance, branching, stiffness and upward pull. Set `record=true` to inspect a year with `inspect("birch", "growth/12")`. The viewer records annual states automatically. Mesh-only runs skip the history.

#### Branch form in beech, European larch and southern magnolia

European beech gives shaded lateral tips a modest preference for horizontal extension. This extrapolates the direction of the light response observed in saplings to the open-grown adult model. Its strength is an illustrative parameter. Debot’s plate 23b serves as a visual reference for the low forks. [Rozenbergar and Diaci, 2014](https://doi.org/10.1016/j.foreco.2014.01.037)

European larch has spreading primary branches and pendent secondary shoots. The model uses the reported 2.4–3.0 m horizontal run of large low branches in older trees as the transition to an upturned outer bough. Southern magnolia has a separate crown profile with drooping lower branches and steeper upper limbs. Its leaves persist through winter, while the larch loses its needles. The numerical pitch targets and steering weights are modeling choices. [US Forest Service larch account](https://research.fs.usda.gov/feis/species-reviews/lardec) · [Virginia Tech larch description](https://www.pubs.ext.vt.edu/content/dam/pubs_ext_vt_edu/3010/3010-1481/3010-1481.pdf) · [UF/IFAS southern magnolia account](https://ask.ifas.ufl.edu/publication/st371)

#### Research catalog

The annual growth viewer includes 100 additional tree species, each with a scientific name, a direct botanical reference, an observation about its form, and representative mature dimensions. Search by common or scientific name. Select a season or hide foliage to compare the branching. Each entry also works in the CLI and in both tree constructors.

```text
oak = grow_tree("pin_oak", years=60, seed=42)
tamarack = tree("tamarack", age=1, seed=42, season="winter")
```

Run `rootcause species` or use `inspect(null, "species")` through the JavaScript API to read the catalog. After growing a tree, `inspect("oak", "branches")` returns its final skeleton without storing annual frames. Source descriptions drive crown habit, relative width, foliage form, and, where documented, low-limb direction, hanging twigs, crown lifting, and changes in shape with age. The simulation uses shared growth coefficients and wood properties. Catalog dimensions represent mature examples. An individual seed's size and branching at age 60 emerge from the model.

The growth viewer uses the exported foliage masks and the same branch-by-branch color variations as the mesh. The masks distinguish bundled needles, scale sprays, lobed blades and several compound leaf arrangements. Seeded pigment differences run along each branch and vary more gently between shoots. The overall green hue has a small species-specific adjustment for 42 presets with reviewed leaf-photo samples. Other presets use their seasonal family or species palette. Photographs were located through Exa and used as visual references. The diffuse material does not bake photographic shadows into the leaves. [Catalog image references](docs/catalog-foliage-references.md) · [Original preset image references](docs/original-foliage-references.md)

#### Live oak, American elm and Norway spruce

The playground preset **Live Oak, American Elm and Norway Spruce** loads three separate species. With `seed=42` and `age=1`, their mature elevations follow the supplied reference at 25, 23 and 15 metres respectively. Each preset has a rooted, tapered 3D skeleton. The branch guides encode the visible projection, with inferred depth and connections where limbs cross. Other seeds vary the lean and twist. The annual simulator uses separate trait files to grow free-form individuals of these species.

### 7. Drop-In Game Engine Integration Kits (`rootcause init-kit`)

Scaffold directly from the standalone CLI binary (or copy from [`integrations/`](integrations/)):

```bash
./target/release/rootcause init-kit godot4  --out-dir ./my-godot-project
./target/release/rootcause init-kit unity   --out-dir ./Assets/Rootcause
./target/release/rootcause init-kit unreal5 --out-dir ./Scripts/Rootcause
./target/release/rootcause init-kit blender --out-dir ./blender-kit
```

- **Godot 4:** [`integrations/godot4/addons/rootcause/`](integrations/godot4/addons/rootcause/) (`RootcauseWorldLoader` for `.glb` terrain/water/cliffs + `MultiMeshInstance3D` + 32-byte `.rcsi` streaming forest reader + `6×896` Tangram 6+1 LUT + `SmartImposter` GLSL RT shader)
- **Unity URP / HDRP:** [`integrations/unity/Runtime/RootcauseTangramForest.cs`](integrations/unity/Runtime/RootcauseTangramForest.cs) (`Graphics.DrawMeshInstanced` automatic `< 18 px` Tangram 6+1 / Far1 batching + `LoadRcsiBinary` 32-byte `.rcsi` Z-up→Y-up LH loader + Pivot Painter 2.0 + `SmartImposter` HLSL RT shader)
- **Unreal Engine 5:** [`integrations/unreal5/RootcauseWorldImport.py`](integrations/unreal5/RootcauseWorldImport.py) (automated `.glb`, Pivot Painter 2.0 2×EXR `TC_HDR`/`TF_NEAREST`, `.r16` Landscape `ZScale`, PCG CSV DataTable, 32-byte `.rcsi` Z-up LH cm reader, Tangram 6+1 LUT & `SmartImposter` HLSL RT shader importer reading the unified merged `rootcause_manifest.json`)
- **Blender 4+ Cycles:** [`integrations/blender/rootcause_cycles_import.py`](integrations/blender/rootcause_cycles_import.py) (automated `.glb` + `.rcsi` native Z-up forest instancer + Nishita sky + AgX lookdev + `SmartImposter` WGSL/MSL shaders)

### 8. Parallel Open-World Batch Baking, Antigravity Plugin & Release CI

```bash
# Bake a 4x4 seamless streaming alpine basin across CPU cores with global 0.0m seam audit
./target/release/rootcause batch --tiles 4x4 --size 65 --cell-m 5.0 --jobs 8 --target unreal5 --out-dir ./world_4x4
```

- **Antigravity Plugin Bundle ([`plugin/`](plugin/)):** Includes `plugin.json`, `mcp_config.json` (`rootcause mcp`), `assets/logo.svg`, and `skills/rootcause/SKILL.md`. See [`plugin/README.md`](plugin/README.md) for 1-line local symlink installation.
- **Automated CI & Releases ([`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`.github/workflows/release.yml`](.github/workflows/release.yml)) & Parity Verifier ([`scripts/verify_parity.mjs`](scripts/verify_parity.mjs)):** Enforces `cargo test --workspace` across Linux/macOS/Windows (`-D warnings`), `< 10 MB` CLI / `< 2 MB` WASM size budgets, live 4-tool stdio MCP protocol compliance, cross-ISA Native == WASM parity (including bit-exact `21,504 B` Tangram 6+1 LUTs, Multi-LODs, `road_network`, `import_heightmap`, and `rootcause batch`), `RootcauseWorkerClient` parity, merged `rootcause_manifest.json`, `init-kit`, and tag-triggered GitHub Release builds (`v*`).

---

## Documentation

- **Deep Research Report:** [`docs/research/procedural_nature_deep_research.md`](docs/research/procedural_nature_deep_research.md)
- **Architecture & Contracts:** [`docs/architecture.md`](docs/architecture.md)
- **GBNF Grammar:** [`grammar/rootcause_pipe.gbnf`](grammar/rootcause_pipe.gbnf)

## License

MIT. See [`LICENSE`](LICENSE).
