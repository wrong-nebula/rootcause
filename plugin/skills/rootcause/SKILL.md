---
name: rootcause
description: Generate, inspect, wind-simulate, bake Tangram 6+1 impostors, and export deterministic pure-Rust 3D nature & world assets (115 flora and understory presets, analytical terrain erosion, hydrological rivers/lakes/waterfalls, watertight fractured geology + 3D moss, ecological scatter, snowpack, and 512-MAC neural clouds) for Three.js, Godot 4, Unity, and Unreal Engine 5.
---

# Rootcause — Procedural Nature & World Engine Skill

Rootcause is a pure-Rust (`~1.0 MB` native / `~758 KB` WASM) headless procedural nature & world engine built for AI agents and game engines. It evaluates `Rootcause-Pipe` scripts in canonical **meters, right-handed Z-up** (`+X` East, `+Y` North, `+Z` Up) with deterministic `u64` seeding, O(1) Copy-on-Write transactions, and **0-token-when-clean lint**.

## Cross-engine goal planner

For cross-engine work, declare RootCause native calls and exported files as a named producer in `achieve`. Use the world alone or reference it from another product. [Goal planner guide](https://github.com/wrong-nebula/forma/blob/main/examples/goal-planner/README.md)

## 1. Choose Your Interface

### Option A — 4-Tool Stdio MCP Server (`rootcause mcp`, `~354` tokens)
- `eval` — Evaluate a `Rootcause-Pipe` script and return a compact delta summary (`geometry_hash`, `vertices`, `triangles`, `wood_nm`, biomech/terrain/water/impostor stats; `lint` omitted when clean).
- `inspect` — Read scene state or reference specs without mutating state (`detail`: `summary`, `list`, `biomech`, `impostor`, `lods`, `terrain`, `geology`, `ecology`, `atmosphere`, `water`, `road`, `lookdev`, `materials`, `jolteon`, `spec`, `gbnf`).
- `tx` — O(1) Copy-on-Write state control: `begin`, `commit`, `rollback`, `undo`, `redo`, `status`, `reset`.
- `export` — Export assets to `.glb`, `wind_glb`, `lods` (`lod1_glb`/`lod2_glb`/`lods_json`), `quad_png`, `lookdev6_png`, `pp2`, `impostor` (atlases + `6×896` `21.5 KB` Tangram 6+1 LUT + proxy `.glb` + target shader), `terrain_bundle`, `world_bundle`, `water_diag_png`, `jolteon_pt`/`jolteon_fast`/`jolteon_sheet`, and unified `manifest`.

### Option B — Native CLI (`rootcause`)
```bash
rootcause spec                                         # Compact Rootcause-Pipe DSL spec
rootcause gbnf                                         # GBNF grammar for constrained decoding
rootcause eval -e '<script>' --out glb,impostor,manifest --out-dir ./out
rootcause jolteon -e '<script>' --mode pt --spp 32 --out-dir ./out  # External Metal 3 path tracer
rootcause init-kit <godot4|unity|unreal5> --out-dir ./kit           # Scaffold engine kit
rootcause batch --tiles 4x4 --jobs 8 --out-dir ./world_4x4          # Parallel multi-tile baker
```

## 2. Standard Agent Workflow

1. **Check the spec if unsure:** Call `inspect(detail="spec")` (or `detail="materials"` for `hypbr` PBR cards).
2. **Wrap exploratory edits in a transaction:** Call `tx("begin")`, run `eval(...)`, inspect delta metrics & `lint`, and either `tx("commit")` or `tx("rollback")`.
3. **Compose coupled worlds in one script:**
   ```text
   units("m"); seed(42); target("unreal5");
   alpine = uplift_ridge(size=64, cell_m=5.0, peak_m=150.0, azimuth=28.0)
     | erode_analytical(time_myr=0.85, stages=16)
     | soil_creep(years=280.0)
     | detail_zero_drift(amp_m=1.2)
     | stamp_pad(x=0.0, y=0.0, width_m=24.0, length_m=18.0, age_years=90.0)
   water  = water_network(terrain="alpine", river_thresh=0.032, lake_height_m=7.5, waterfall_deg=22.0)
   cliffs = extract_cliffs(terrain="alpine", lithology="limestone", min_slope=35.0, moss=0.45)
   forest = ecosystem(terrain="alpine", biome="temperate", years=65, cliffs="cliffs")
   pine   = tree(species="scots_pine", age=0.85, height=13.5)
     | auto_rig(beam="habel", preload="sag_free", buckling_margin=4.0)
     | wind(mode="pivot_painter_2", gust_mps=12.0)
     | impostor(views=64, cell_px=96, proxy="tangram6", parallax=true, coverage_mips=true)
   ```
4. **Verify visually before finishing:** Export `lookdev6_png` (6-frame blind-critic contact sheet, `inspect(name, "lookdev")`) or `jolteon_pt` (external `conductor/jolteon --strict` path tracer if `inspect(detail="jolteon").available == true`).
5. **Available Species & Understory:**
   - Trees (`tree(...)`): `scots_pine`, `european_beech`, `banana`, `coastal_redwood`, `silver_birch`, `japanese_maple`, `weeping_willow`, `live_oak`, `american_elm`, `norway_spruce`, `european_larch`, `southern_magnolia`
   - Understory (`understory(...)`): `fern`, `alpine_shrub`, `tussock_grass`
   - Rocks (`rock(...)`): `granite`, `sandstone`, `limestone`, `basalt`, `slate`, `fjord_overhang`
   - Dunes (`desert_dunes(...)`): `barchan`, `transverse`, `linear`, `star`

Run `rootcause species` or inspect the global `species` detail for the 100 research-backed tree profiles, growth forms and botanical sources. Catalog slugs work with `tree` and `grow_tree`.
