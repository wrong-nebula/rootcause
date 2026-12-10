# Rootcause

**A headless procedural nature and world engine for AI agents: trees, terrain, water, rock, physical Hillaire sky, volumetric clouds, CC0 photogrammetry PBR materials, and 15 biomes from one pure-Rust binary (2.2 MB CLI, 1.9 MB zero-import WASM), driven by CLI, MCP or a declarative pipe language.**

<p align="center">
  <img src="assets/01_hero.png" alt="Rootcause — procedural nature, physical sky, volumetric clouds, and CC0 PBR worlds for AI agents" width="100%" />
</p>

Rootcause gives an agent a small language (`Rootcause-Pipe`) for growing species-accurate trees, eroding mountains, routing rivers, fracturing rock and composing whole biome worlds, then exports engine-ready `.glb`, heightfields, impostors and instance files for Three.js, Godot 4, Unity, Unreal Engine 5 and Blender. Every result is deterministic per seed, identical between native and WASM, and checked by a lint that costs **0 tokens when clean**. Built to run solo or compose with [Forma](https://github.com/wrong-nebula/forma), [Hullyeah](https://github.com/wrong-nebula/hullyeah), [BoneDry](https://github.com/wrong-nebula/bonedry) and [Jolteon](https://github.com/wrong-nebula/jolteon).

| Metric (`Apple M1`, `macOS arm64`) | **Rootcause** | Context |
|---|---|---|
| **Footprint** | **2.2 MB** CLI · **1.9 MB** WASM (0 imports) | Blender 5.3 install: 953 MB |
| **Hero tree, process start → `.glb`** | **90 ms** (`16 MB` RSS) | Blender 5.3 headless start + empty `.glb`: 1,221 ms (`245 MB`) |
| **Composed winter biome world** | **1.1 s** · 272K tris · 10,000 instances | terrain + snowpack + scatter + PBR bake |
| **Species catalog** | **126** species and archetypes, **100** with sourced profiles | every profile field cites a botanical reference |
| **Seed-population consistency** | **126 / 126** species × 100 seeds | was 88 / 126 before calibration |
| **Agent surface** | 4 MCP tools, **~376-token** schema | `eval`, `inspect`, `tx`, `export` |
| **Native == WASM** | bit-exact | `scripts/verify_parity.mjs` |

---

## Cross-engine goal planner

Generate an environment as its own goal, or pass its exported assets to compatible downstream operations. A local RootCause binary can join the planner alongside the four core engines. The goal planner works backward from the requested outputs, selects producers and reuses shared prerequisites. Rigid assembly is one available recipe. [Goal planner guide](https://github.com/wrong-nebula/forma/blob/main/examples/goal-planner/README.md)

Available engines include [Forma](https://github.com/wrong-nebula/forma) for geometry and CAD export, [Hullyeah](https://github.com/wrong-nebula/hullyeah) for mesh conditioning and collision hulls, [BoneDry](https://github.com/wrong-nebula/bonedry) for rigging and animation, [Jolteon](https://github.com/wrong-nebula/jolteon) for lighting and rendering, and RootCause for optional world generation.

---

## Quickstart

```bash
cargo build --release -p rootcause-cli          # target/release/rootcause, 2.2 MB
./scripts/build_wasm.sh                         # pkg/rootcause_wasm.wasm, build-machine paths stripped
cargo test --workspace                          # 89/89
node scripts/verify_parity.mjs                  # native == WASM, MCP protocol, size budgets
```

Grow a tree, erode a mountain and compose a world in one script:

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

Path-trace the result with [Jolteon](https://github.com/wrong-nebula/jolteon). Rootcause finds the binary through `JOLTEON_BIN`, `PATH` or a sibling `../jolteon` checkout and pipes `.glb` bytes to it, so Jolteon upgrades need no Rootcause rebuild:

```bash
./target/release/rootcause jolteon --which
./target/release/rootcause jolteon -e 'pine = tree(species="scots_pine", age=0.88, height=15.0)' \
  --mode pt --spp 48 --res 640x640 --out-dir ./out
./target/release/rootcause jolteon \
  -e 'w = biome_world(biome="05_temperate_conifer", weather="winter_snow", snow_load=0.78)' \
  --view street --spp 32 --res 960x720 --out-dir ./out
```

---

## Physical Sky, Volumetric Clouds & CC0 PBR Worlds

Rootcause includes a pure-Rust, zero-GPU physical sky and terrain renderer built on Hillaire (2020) atmosphere LUTs, 3-layer wind-advected volumetric clouds (cumulus, altocumulus, cirrus), curved-Earth aerial perspective with volumetric light shafts, directional trochoidal ocean waves, and 8 real CC0 Poly Haven photogrammetry PBR packs (`assets/pbr/`) sampled with logarithmic multi-octave Deliot–Heitz hex-tiling, Whiteout triplanar projection, and height-lerp blending. Export matched `*_sky.json` + drop-in sky shaders directly to Unreal Engine 5, Godot 4, and Three.js (`--out sky` / `world_bundle`). Regenerate with `python3 scripts/generate_readme_assets.py --render-worlds`.

<p align="center">
  <img src="assets/05_worlds.png" alt="Six Rootcause biome worlds rendered with Hillaire physical sky, volumetric clouds, and CC0 photogrammetry PBR materials" width="100%" />
</p>

---

## Live Render Gallery

Each tile is a Rootcause `.glb` (seed 42, mature age) path-traced by Jolteon on Metal at 32 spp under a golden-hour sky. All pass Jolteon's `--strict` render oracle. Regenerate with `python3 scripts/generate_readme_assets.py --render`.

<p align="center">
  <img src="assets/02_gallery.png" alt="Eight Rootcause species path-traced by Jolteon" width="100%" />
</p>

---

## Features

- **Flora.** 15 original species and understory archetypes, 11 biome plants and a **100-species research catalog**, each with a scientific name, a botanical source, a form observation and mature dimensions. Two growth modes:
  - `tree(...)`: dual-view, blueprint-guided space colonization with Superformula 3D leaves, 2D venation and mean-calibrated spray cards.
  - `grow_tree(...)`: an annual simulation. Each year tips sample light in a 12.5 cm shadow grid, the growth budget splits at forks, under-supplied limbs are shed, and wood is sized for subtree weight, 30 m/s wind and buckling, then sagged under gravity ([Palubicki et al. 2009](https://algorithmicbotany.org/papers/selforg.sig2009.html)).
- **Wind, rigs and impostors.** Biomechanical auto-rigging (McMahon 1973, Habel 2009, Hsu 2022/23, Quigley 2017, Ennos 2000 / Tadrist 2016), Pivot Painter 2.0, glTF skeletal wind clips, and cropped hemi-octahedral depth-parallax impostors (`quad`, `strips8`, `radial_star`, `convex_hull`, Tangram 6+1 with a 1-tri `Far1` LOD) with coverage-preserving mips (`< 0.4%` drift).
- **Terrain and water.** Tectonic uplift, Braun–Willett analytical stream-power erosion, hydraulic droplet and thermal talus erosion, Barnes Priority-Flood (`0` sinks), dendritic rivers, alpine lakes, waterfalls and `uv2` flowmaps, Roering soil creep, GEM-15 zero-drift detail, Tarboton D∞ / SVF / openness / RRIM geomorphometry, hero `alpine_massif`, seamless `world_tile` streaming, switchback roads, and `.r16` / ESRI `.asc` DEM import.
- **Deserts.** Two-scale Kroy–Sauermann–Herrmann FFT continuum dunes with Swift–Hohenberg ripples across five soil geologies.
- **Geology.** 3D strike/dip strata, six lithologies, chronologically T-terminated elliptical joint sets, watertight Marching-Tetrahedra rocks and cliffs (`NM=0, B=0`) and volumetric moss.
- **Ecology, atmosphere & CC0 PBR.** All 15 terrestrial and coastal biomes (including `coastal_headland` with 6-band directional trochoidal ocean waves, crest subsurface scatter, whitecaps, and shoreline surf foam), a `(lat, lon, elev)` climate classifier, 4-strata scatter with road exclusion, exact UE5 ground snap (`< 1e-12 m`), six coupled weather states, Hillaire (2020) physical sky & twilight LUTs, 3-layer volumetric clouds, wind-sculpted snow and sastrugi, a Colab-trained 512-MAC Grassi neural cloud MLP, and 8 CC0 Poly Haven photogrammetry PBR slots (`assets/pbr/`, deterministic `256²` fallback on WASM).
- **Export.** Pure-Rust `.glb` with a `2048²` terrain and biome PBR baker, tangents and QEM/foliage-aware LODs; `*_sky.json` physical sky/cloud exports + drop-in shaders for Unreal Engine 5, Godot 4, and Three.js; `.rcsi` 32-byte instance streams, `.exr`, `.png` (pure-Rust encoder & decoder), `.r16`; `hypbr` PBR material cards; a 6-frame blind-critic lookdev sheet; and engine kits (`rootcause init-kit godot4|unity|unreal5|threejs|blender`).

---

## For AI Agents

Rootcause is built for low-token, closed-loop agent work through **MCP**, **CLI**, **WASM** or **GBNF constrained decoding**:

```json
{
  "mcpServers": {
    "rootcause": {
      "command": "/absolute/path/to/target/release/rootcause",
      "args": ["mcp"]
    }
  }
}
```

- **4-tool MCP schema (~376 tokens):** `eval`, `inspect`, `tx` (O(1) copy-on-write `begin` / `commit` / `rollback` / `undo` / `redo`) and `export`.
- **Agent skill and plugin:** [`plugin/skills/rootcause/SKILL.md`](plugin/skills/rootcause/SKILL.md), with an installable bundle in [`plugin/`](plugin/). Machine-readable index: [`llms.txt`](llms.txt).
- **Constrained decoding:** `rootcause spec` prints the language reference; `rootcause gbnf` prints [`grammar/rootcause_pipe.gbnf`](grammar/rootcause_pipe.gbnf).
- **Silent when clean:** `rootcause lint` and `rootcause population` print nothing when everything passes, so a successful check costs no context.
- **Zero-import WASM** with a direct API and an off-main-thread worker:

  ```js
  import { RootcauseWasm } from "./pkg/rootcause.mjs";
  import { RootcauseWorkerClient } from "./pkg/rootcause-worker.mjs";

  const rc = await RootcauseWasm.init();
  rc.eval(`units("m"); seed(42); fjord = rock("fjord_overhang", size_m=4.2, joints=3, moss=0.65) | material("alpine_granite")`);
  const glbBytes = rc.exportBytes("fjord", "glb");

  const worker = await RootcauseWorkerClient.create();   // zero-copy transfer; falls back in Node.js
  await worker.eval(`units("m"); seed(42); pine = tree("scots_pine", height=13.5)`);
  const pineGlb = await worker.exportBytes("pine", "glb");
  worker.terminate();
  ```

---

## Seed-Population Consistency

A species has to hold up across seeds, not only for the one in the screenshot. `rootcause population` grows `--seeds` individuals (default `100`, seeds `1..=100`) at maturity, measures each one and fails any trait where more than `5%` disagree with the species profile. It checks profile height (`±25%`), crown spread (`±30%`), cone shape for `conical`/`spire` habits, hanging twigs for `weeping`/`drooping_twigs`, watertight wood, attached leaves and `lint_skeleton`. Each trait names its basis (the profile field and its source URL, or a stated modeling threshold), and each failure lists expected vs. realized values for the first failing seeds. The protocol follows PlantWeaver's population check ([arXiv:2611.36896](https://arxiv.org/abs/2611.36896)).

<p align="center">
  <img src="assets/03_population.png" alt="Seed-population consistency before and after calibration: 88/126 to 126/126 species" width="100%" />
</p>

The first full run passed 88 of 126 species. Fixing what it found brought that to 126 / 126: per-habit shoot-length and lateral-reach calibration, Japanese-maple tiers that detached from the trunk, broadleaf leaf cards placed off their twigs, a white-pine leader lost to weak-branch pruning, and sweet cherry's whorled habit, confirmed by a second source ([EUFORGEN](https://www.euforgen.org/fileadmin/templates/euforgen.org/upload/Publications/Technical_guidelines/Technical_guidelines_Prunus_avium.pdf)).

```bash
./target/release/rootcause population tulip_tree eastern_hemlock --seeds 32
./target/release/rootcause population --all --report > population.json   # ~43 min on an M1
```

---

## Benchmarks

Cold CLI invocations on an Apple M1 (macOS 15.6.1): process start to asset on disk, median of 7 runs, peak RSS from `/usr/bin/time -l`. Unrelated builds kept the machine busy (1-minute load average 18.5 on 8 cores, recorded in the JSON), so treat these times as upper bounds; the Blender baseline ran under the same load. Raw results: [`bench/results/readme_bench.json`](bench/results/readme_bench.json). Harness: [`bench/bench_readme.py`](bench/bench_readme.py).

<p align="center">
  <img src="assets/04_bench.png" alt="Rootcause cold-start timings on Apple M1" width="100%" />
</p>

| Task | Script | Median | Peak RSS | Output |
|---|---|---:|---:|---|
| Scots pine hero tree | `tree("scots_pine", height=13.5, age=0.85)` | **90 ms** | 16 MB | 15,728 tris |
| Catalog tree | `tree("tulip_tree", age=1, seed=42)` | **288 ms** | 46 MB | 58,818 tris |
| 60-year annual growth | `grow_tree("european_beech", years=60, seed=42)` | **641 ms** | 169 MB | 259,506 tris |
| Eroded alpine terrain | `uplift_ridge(size=80) \| erode_analytical(stages=16) \| geomorph()` | **95 ms** | 9 MB | 12,482 tris |
| Winter conifer biome world | `biome_world(biome="05_temperate_conifer", weather="winter_snow")` | **1,055 ms** | 262 MB | 271,683 tris |
| 4×4 seamless tile bake | `rootcause batch --tiles 4x4 --size 65` | **340 ms** | 31 MB | 16 tiles + seam audit |
| Population check | `rootcause population tulip_tree --seeds 100` | **6,914 ms** | 141 MB | 100 grown trees |
| *Baseline:* Blender 5.3 | headless start, empty scene → `.glb` | 1,221 ms | 245 MB | no geometry |

The Blender row is a floor, not a head-to-head: it is the cost of starting `bpy` and writing an empty file, before any procedural work. Any Blender-based pipeline pays it on every cold call.

Reproduce:

```bash
cargo build --release -p rootcause-cli && ./scripts/build_wasm.sh
python3 bench/bench_readme.py                    # refuses to run when load > cores unless --force
python3 bench/bench_readme.py --population-all   # adds the 126-species × 100-seed run
python3 scripts/generate_readme_assets.py        # redraws assets/ from bench/results/
```

---

## Playground and Engine Kits

- **Three.js + WASM playground** (no build step, no `npm install`): `node playground/serve.mjs`, then open `http://127.0.0.1:4173/playground/`. It has 19 world, biome and arboretum presets, a biome/desert/planet studio, live pipe editing with undo/redo, skeletal wind playback, a flowmap water shader, impostor shaders, and a world composer with up to 50,000 GPU-instanced trees.
- **Annual growth viewer:** scrub years 0–60, replay light competition, energy routing and structural load, and click a branch to see its radius drivers and bending moments. Search the 100-species catalog by common or scientific name, switch seasons or hide foliage. Branch-form notes and sources: [beech](https://doi.org/10.1016/j.foreco.2014.01.037), [larch](https://research.fs.usda.gov/feis/species-reviews/lardec), [southern magnolia](https://ask.ifas.ufl.edu/publication/st371); foliage references in [`docs/catalog-foliage-references.md`](docs/catalog-foliage-references.md) and [`docs/original-foliage-references.md`](docs/original-foliage-references.md).
- **Engine kits:** `rootcause init-kit godot4|unity|unreal5|threejs|blender --out-dir <dir>` scaffolds the loaders in [`integrations/`](integrations/) (`.glb` worlds, `*_sky.json` + Hillaire/cloud shaders, `.rcsi` forest streams, Tangram 6+1 LUTs, Pivot Painter 2.0 and impostor shaders).
- **Parallel world baking:** `rootcause batch --tiles 4x4 --size 65 --cell-m 5.0 --jobs 8 --target unreal5 --out-dir ./world_4x4` bakes seamless tiles across cores and audits every seam.

---

## Workspace Architecture

```text
rootcause/
├── crates/
│   ├── rootcause-core/      # Z-up metric frame, seeded RNG, noise, Pipe DSL + GBNF, PBR cards, QEM LODs, manifold audit
│   ├── rootcause-flora/     # species generators, annual growth, 100-species catalog, population check
│   ├── rootcause-physics/   # buckling lint, tapered beams, spectral wind, inverse statics, gust solver
│   ├── rootcause-impostor/  # zero-GPU octahedral impostor baker, proxies, Tangram 6+1 LUT
│   ├── rootcause-terrain/   # uplift, erosion, Priority-Flood, water networks, dunes, tiles, roads, DEM import
│   ├── rootcause-geology/   # strata, joint sets, watertight SDF rocks and cliffs, moss
│   ├── rootcause-eco/       # 15 biomes, climate classifier, scatter, ground snap, .rcsi
│   ├── rootcause-atmo/      # Hillaire sky LUTs, 3-layer volumetric clouds, sky_export, snowpack, Colab-trained 512-MAC MLP
│   ├── rootcause-export/    # CoW session, .glb + CC0 PBR bake, pure-Rust PNG codec, biome worlds, renderers, Jolteon adapter
│   ├── rootcause-cli/       # native CLI + 4-tool stdio MCP server
│   └── rootcause-wasm/      # zero-import wasm32 build (ESM + worker wrappers in pkg/)
├── assets/pbr/              # 8 CC0 Poly Haven photogrammetry PBR slots (256², optional 1024² via scripts/fetch_cc0_pbr.py)
├── bench/                   # README benchmark harness + committed results
├── integrations/            # Godot 4, Unity, UE5, Three.js, Blender kits
├── playground/              # Three.js + WASM playground, Hillaire sky dome, and growth viewer
├── plugin/                  # agent plugin bundle and skill
├── shaders/                 # drop-in Godot 4 and Three.js Hillaire + volumetric cloud shaders
└── scripts/                 # WASM build, parity verifier, CC0 PBR fetcher, README asset generator
```

CI ([`ci.yml`](.github/workflows/ci.yml)) runs `cargo test --workspace` with `-D warnings` on Linux, macOS and Windows, enforces `< 10 MB` CLI and `< 2 MB` WASM budgets, checks MCP protocol compliance and native == WASM parity. Tagged `v*` pushes build releases ([`release.yml`](.github/workflows/release.yml)).

---

## Documentation

- **Architecture and contracts:** [`docs/architecture.md`](docs/architecture.md)
- **Physical sky, clouds & PBR roadmap:** [`docs/research/sky_quality_target.md`](docs/research/sky_quality_target.md)
- **Research report:** [`docs/research/procedural_nature_deep_research.md`](docs/research/procedural_nature_deep_research.md)
- **Grammar:** [`grammar/rootcause_pipe.gbnf`](grammar/rootcause_pipe.gbnf)
- **Agent plugin:** [`plugin/README.md`](plugin/README.md)

## License

MIT. See [`LICENSE`](LICENSE). Scanned photogrammetry PBR textures in [`assets/pbr/`](assets/pbr/) are CC0 1.0 (public domain) from [Poly Haven](https://polyhaven.com/textures); see [`assets/pbr/LICENSE.txt`](assets/pbr/LICENSE.txt). README visuals in [`assets/`](assets/) are set in [OpenMono](https://github.com/anomalyco/openmono) (SIL OFL 1.1); the font is fetched at generation time and not redistributed here.
