# Rootcause Architecture & Milestone 1 (`flora`) Technical Specification

## 1. Design Principles (Inherited from `forma`)

1. **Unified World Architecture, Flora-First Delivery:** All crates share one canonical coordinate frame (**meters**, **right-handed Z-up**, deterministic `u64` seed), one O(1) copy-on-write scene store, one versioned `rootcause_manifest.json`, and one Pipe DSL so `terrain`, `geology`, `desert`, `ecology`, and `atmosphere` drop cleanly alongside `flora` in Milestone 2.
2. **Pure Rust, Zero-GPU Core, Native = WASM Parity:** No mandatory Blender, Houdini, Python, or Vulkan/CUDA dependency to generate, rig, lint, preview, or export assets.
3. **Minimal-Token Agent Interface:** ~500-token `Rootcause-Pipe` spec + GBNF grammar + 4-tool MCP (`eval`, `inspect`, `tx`, `export`) with fused 1-turn `eval(out=[...])`, delta-first `observe()`, and **0-token-when-clean deterministic lint**.
4. **Cross-Engine First-Class Export:** Every export bundle carries explicit axis/unit/convention transforms for **Three.js (WebGL2/WebGPU)**, **Godot 4**, **Unity (URP/HDRP)**, and **Unreal Engine 5 (Nanite / PCG / Landscape)**.

---

## 2. Canonical Contracts

### 2.1 Coordinate Frame & Units
- Internal canonical frame: **meters**, **right-handed Z-up** (`+X` East, `+Y` North, `+Z` Up).
- Exporters convert automatically per target:
  - **glTF 2.0 / Three.js / Godot 4:** meters, right-handed Y-up (`+X` East, `+Y` Up, `+Z` South).
  - **Unity:** meters, left-handed Y-up (`+X` East, `+Y` Up, `+Z` North).
  - **Unreal Engine 5:** centimeters, left-handed Z-up (`+X` East, `+Y` South, `+Z` Up).

### 2.2 `rootcause_manifest.json` (Schema v1)
Every build emits a self-describing JSON manifest binding meshes, LODs, rigs, Pivot Painter textures, impostor kits, `hypbr` material references, and (in Milestone 2) terrain heightmaps/splats/PCG scatter streams.

---

## 3. Milestone 1 (`flora`) Detailed Module Contracts

### 3.1 `rootcause-flora` — Botanical Growth & Leaves
1. **Species Archetypes & Ontogenetic Age (`age: f32` in `0.0..=1.0`):**
   - **Hero Benchmark Suite (3 Stress-Test Species):**
     1. **`scots_pine`** — crooked phototropic trunk, tiered horizontal needle pads, dual-view blueprint guidance test, irregular crown impostor.
     2. **`european_beech`** — pipe-model (`r^2.5`) multi-strata forest forms (`tall` clear bole / `mid` / `low` shade-flattened plates), shell-only leaf clumping with sky holes (`akella/24-nest`), folded 4-tri spray cards, seasonal palettes (`summer`, `autumn`, `winter`).
     3. **`banana`** — herbaceous pseudostem, continuous ontogenetic age (`0.1` sapling → `0.5` juvenile → `1.0` mature with wind-split lamina tears, drooping senescent lower fronds, hanging inflorescence/fruit), anisotropic Ennos/Tadrist torsional petiole mechanics, palm-like 80%-air overdraw impostor stress test.
2. **Dual-View Blueprint Guidance (Zero Generic Slop):**
   - Accepts either inline skeleton splines + canopy lobe volumes or front + top orthographic blueprint masks (`guide_blueprint(front=..., top=...)`).
   - Lifts 2D primary branch paths into 3D and runs **envelope-pruned space colonization** strictly inside the green canopy lobes around the skeleton.
3. **Zero-Asset Leaves & Cards:**
   - **3D Leaves:** Superformula (Gielis 2003) outline → margin teeth/lobes (`entire`, `serrate`, `dentate`, `crenate`, `lobed`) → 2D space-colonization veins → midrib arch + cross-cupping + edge curl.
   - **Folded Spray Cards:** Procedural RGBA card rasterizer with color-bled transparent margins (no dark mip fringe) and channel-mean albedo calibration (`mean_rgb`).

### 3.2 `rootcause-physics` — Biomechanical Auto-Rigging & Wind ("Breakdown Flora")
1. **McMahon (1973) Buckling Margin & Allometry:**
   - Enforces / audits elastic similarity ($H_{\text{crit}} \propto d^{2/3}$, default safety factor $\ge 4.0$).
   - Emits deterministic lint warnings when authored/guided branches violate buckling margin or drop disconnected twigs.
2. **Habel et al. (2009) Tapered Euler–Bernoulli Beam Stiffness:**
   - Treats each branch bone segment as a linearly tapered circular beam ($I(x) = \frac{\pi r_1^4}{4}((\alpha-1)x+1)^4$) to compute exact joint bending stiffness $k_{\text{bend}}$ and analytic deflection fit $u(x) = c_2 x^2 + c_4 x^4$, plus optional aperiodic 2D spectral turbulent wind textures ($P_w(f) \propto v_m / (1 + f/v_m)^{5/3}$).
3. **Ennos et al. (2000) & Tadrist / Darbois Texier (2016) Leaf/Petiole Mechanics:**
   - Anisotropic petiole joint stiffness ($k_{\text{bend}} \gg k_{\text{twist}}$) so large fronds/leaves resist gravitational sag while twisting smoothly away from gusts to shed drag and exhibit realistic torsional flutter.
4. **Hsu et al. (2022/2023) Inverse-Statics Sag-Free Preload:**
   - Solves zero-gravity rest angles from the authored/grown geometry so activating gravity settles the skeleton into the exact target silhouette without drooping.
5. **Quigley et al. (2017) Articulated Rigid-Body Gust Dynamics:**
   - Stiff rotational-spring articulated-body integrator driven by turbulent gust fronts — runs headless on CPU to preview wind frames, export baked glTF skeletal clips / VATs, and validate no extreme self-clipping.
   - *(Optional hero-VFX tier: Codimensional IPC thin-shell leaf contact pass for intersection-free close-up bakes.)*
6. **Universal Wind Export Formats:**
   - **glTF 2.0 Skinned Mesh + Biomechanical Rig JSON** (feeds UE5 Nanite Skinning, Godot `Skeleton3D`, Unity `SkinnedMeshRenderer`, Three.js `SkinnedMesh`).
   - **Pivot Painter 2.0** (two floating-point EXR hierarchy/pivot textures + UV2 index channel — drop-in compatible with Unreal's `PivotPainter2FoliageShader` and our portable Three.js/Godot/Unity shaders).

### 3.3 `rootcause-impostor` — Next-Gen Far-Field Baker
1. **Pure-Rust Zero-GPU Orthographic Ray/Raster Baker:**
   - Renders cropped hemi-octahedral atlases (default `8×8` = 64 views or `12×12` = 144 views) directly from the LOD0 tree mesh with sub-pixel coverage supersampling.
   - Outputs 4 logical channels: `albedo + coverage`, `octahedral_normal`, `dilated_depth`, and `sky_visibility + normal_spread` (length of averaged sub-texel normals for real-mesh lighting parity).
2. **Coverage-Preserving Alpha Mipmaps:**
   - Builds every mip level with coverage-weighted RGB averaging, color dilation into empty texels, and per-level alpha rescaling so the fraction passing the cutoff matches mip 0.
3. **Selectable Overdraw-Trimming Proxy Geometry:**
   - `quad`: 2 tris (baseline).
   - `strips8` *(GTA 6 / Krutenyuk 2026)*: 8 horizontal silhouette bands, 4-bit L/R bounds packed into `2 × u32` per view, union-merged across 3 active views in VS (~65% overdraw cut on ground-level cameras).
   - `star` *(radial polygon)*: 8–16 radial rays storing center-to-edge distance per view (optimal for overhead/helicopter/RTS cameras).
   - `hull`: 4–6 vertex tight convex hull (per-species union hull + optional UV-space hull atlas packing).
4. **Optional Inline Relighting MLP Export:**
   - Supports attaching compact 10→16→16→3 SqReLU residual MLP weights (proven in `conductor/snow` to jump LOD impostor relighting from PSNR 14.3 → 50.2 dB) directly inside the exported shader bundle.

### 3.4 Deterministic Flora Lint (0 Tokens When Clean)
- `BUCKLING_MARGIN`: Branch segment fails McMahon safety factor against self-weight.
- `DISCONNECTED_SUBTREE`: Floating twig, leaf, or unattached bone chain.
- `ROOT_FLOAT`: Trunk base or root flare floats above `z = 0` plane.
- `MIP_THINNING`: Alpha coverage at mip 4 deviates >10% from mip 0.
- `UNDILATED_DEPTH`: Silhouette edge leaks background depth (causes parallax tearing).
- `BUDGET_EXCEEDED`: Triangle, bone, or draw-call count exceeds target engine profile (`mobile`, `web`, `desktop`, `nanite`).

---

## 4. `Rootcause-Pipe` DSL Sketch (Unified Across Milestones)

```text
units("m"); seed(42)

// Milestone 1: Flora
pine = tree("scots_pine", age=0.85, height=14.0)
  | guide_blueprint(front="pine_front.svg", top="pine_top.svg")
  | leaves(mode="spray_card", mean_rgb=(86, 104, 58), season="summer")
  | auto_rig(beam="habel", preload="sag_free", buckling_margin=4.0)
  | wind(mode="pivot_painter_2", gust_mps=12.0)
  | lods(ratios=[1.0, 0.4, 0.15])
  | impostor(views=64, proxy="strips8", parallax=true, normal_spread=true, coverage_mips=true)

// Milestone 2+: Terrain, Desert, Geology, Ecology, Atmosphere (plugs right in)
// land   = uplift_ridge(...) | erode_analytical(time_myr=0.8) | rivers()
// dunes  = desert_dunes(preset="barchan", cell_m=4.0) | ripples_pde(steps=60)
// cliffs = land | extract_cliffs(min_slope=42) | geology("sandstone", joints=3, burial=0.45)
// forest = ecosystem(land) | biome("temperate", canopy=pine, cliffs=cliffs, years=60)
```

---

## 5. Phased Implementation Plan

| Phase | Deliverable | Verification Gate |
|---|---|---|
| **M1.1 Core + Pipe + Skeletons** | `rootcause-core` + `rootcause-flora` (beech, pine, banana skeletons + pipe-model + ontogeny + zero-GPU quad PNG preview) | Deterministic seed hashes, McMahon lint tests, visual 4-view PNGs |
| **M1.2 Leaves, Cards & Dual-View Blueprint** | Superformula 3D leaves, folded mean-calibrated spray cards, front+top envelope-pruned space colonization | Silhouette IoU against blueprint masks, zero floating leaves |
| **M1.3 Biomechanical Rig & Wind** | `rootcause-physics`: Habel tapered beams, Hsu sag-free inverse statics, Ennos/Tadrist petiole torsion, Quigley gust integrator, glTF skinned + Pivot Painter 2.0 export | Zero-sag static equilibrium test (`|pos_settled - pos_target| < 1e-3`), 8-frame wind contact sheet |
| **M1.4 Impostors + Cross-Engine Shaders** | `rootcause-impostor` + `rootcause-export` + drop-in Three.js / Godot 4 / Unity / UE5 shaders & `rootcause_manifest.json` | Coverage-preserving mip invariant (<5% drift), overdraw audit (quad vs strips8 vs star vs hull), clean import across engines |
| **M1.5 MCP + WASM Package** | 4-tool stdio MCP (`eval`/`inspect`/`tx`/`export`), GBNF grammar, npm WASM build (`< 2 MB`) | Native == WASM deterministic parity, <1,000 token MCP schema |
| **M2 Terrain, Geology, Desert & Snow/Atmo** | Port & unify `conductor/snow` (`gem15_detail`, `geology`, `neural_clouds`, `snow_field`), `conductor/palimpset` (CSF/$D_\infty$/SVF/Roering), `loverocks` (SDF fractures + moss), `directed-desert` (continuum dunes + Swift–Hohenberg ripples) | Analytical oracles (<0.7% error), watertight cliff topology (`NM=0 B=0`), UE5 `unreal_triangles` snap |
