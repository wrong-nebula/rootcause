# Deep Research: Procedural Nature — Terrain, Foliage, Geology, Snow & Atmosphere

*Architecture, algorithms, papers, game pipelines, open-source repos, local R&D synthesis (`conductor/snow` & `loverocks`), and commercial landscape for a Forma-inspired headless pure-Rust/WASM/MCP nature engine targeting Three.js, Unity, Godot 4, and Unreal Engine 5.*

---

## 1. Strategic Context: Your Existing Arsenal & The Open White Space

You already possess an extraordinary, unusually coherent set of pure-Rust / WGSL / WASM building blocks across your repos:

| Existing Project | Domain Solved | Key Reusable Technology Already Built |
|---|---|---|
| **`forma`** | Hard-surface / architectural / mechanical 3D | ~1.7 MB native / ~0.8 MB WASM kernel, ~500-tok pipe DSL + GBNF, 4-tool MCP (`eval`/`inspect`/`tx`/`export`), zero-GPU studio preview, 0-tok clean lint |
| **`hypbr`** | Physically calibrated tileable PBR materials | Hybrid neural + exact periodic synthesis (glTF ORM, 16-bit height, tangent normals, HBAO, curvature, anisotropy) + `llms.txt` material cards |
| **`loverocks`** (*Fjord Stone*) | Individual geological rocks & living moss (13 types) | Rust/WASM SDFs, **finite elliptical joint-set fracture networks** (younger stops at older), **habitat-driven volumetric moss**, fracture-protected QEM LODs + Playwright Quality-vs-Budget harness |
| **`conductor/snow`** | Real-world alpine terrain, structural geology, snow, neural clouds & neural impostor relighting | **Google GEM-15** 15 m satellite DTM+DSM ingestion + **zero-drift detail synthesis** (Keys cubic, FD8+LIC rills, sastrugi, Pareto talus), **3D strike/dip structural geology**, **2-cascade toroidal snow deformation**, **Grassi Neural Volumetric Clouds (512 MACs)**, **Inline Snow SSS MLP**, **Impostor Relight Residual MLP (PSNR 14.3 → 50.2 dB)** |
| **`conductor/palimpset`** (*PALIMPSEST*) | Real-world LiDAR bare-earth reconstruction, geomorphometry & ancient earthwork weathering | Chunked halo-streaming **Cloth Simulation Filter (CSF)** (LAS/LAZ → bare-earth DTM + CHM canopy height), **Tarboton $D_\infty$** flow (`0.004°` oracle error), **Yokoyama Openness**, **Chiba RRIM**, **Zakšek SVF**, **Hesse LRM**, **Kokalj VAT**, and **Roering (1999) nonlinear soil-creep weathering PDE** |

### The Unclaimed White Space
Commercial tools are trapped in heavy GUI silos (**Gaea / World Machine / World Creator** for terrain; **SpeedTree / The Grove** for trees with restrictive licenses & no Godot/Three.js bridge; **Houdini** at \$299–\$4,495/yr; **Blender Geometry Nodes** with brittle instancing exports and a 953 MB headless runtime).

By combining your existing `forma` MCP/DSL architecture with the best kernels from **`loverocks`**, **`hypbr`**, and **`conductor/snow`**—plus the botanical, biomechanical, and impostor breakthroughs researched below—you can build a **~2–4 MB pure-Rust (Native + WASM) headless nature engine** that works cleanly across **Three.js, Unity, Godot 4, and Unreal Engine 5**.

---

## 2. Deep Dive: Requested Repos, Projects & Local R&D

### 2.1 `JiltedValkyrie/cutout` (MIT, Python)
- **What it is:** Minimalist bake-only card/atlas generator (`numpy` + `Pillow`) turning any textured `.obj` into an RGBA `.png` atlas, a `.kit.json` display contract, a `.report.json` memory/fill budget audit, and an optional crossed-quad `.obj`.
- **Patterns to adopt:**
  - **Decoupled View-Ring Contract:** `"rings": [[90,1],[65,8],[35,12],[0,16],[-35,12],[-65,8],[-90,1]]` (58 views) separates *baking* from engine display policy.
  - **1-Bit Alpha Color Bleed & Mean-Color Calibration:** Bleeds RGB into transparent texels so bilinear filtering never darkens silhouettes, and rescales atlas luminance to match source mesh mean color.
  - **Budget Telemetry & Swap Heuristic:** Emits `atlas_fill`, `opaque_share`, `texel_units`, and `colour_gain`, defining swap distance where **1 texel ≈ 1 screen pixel**.

### 2.2 `SamG-Coder/SmartImposter` (MIT, Rust + Vulkan)
- **What it is:** End-to-end hardware ray-traced forest & 1:1 Earth renderer (`VK_KHR_ray_tracing_pipeline`, zero rasterizer). Renders **~6.2M plants** (expanded Megaplants up to 519M tris/tree) in an 8 km radius at **~10 ms @ 1440p** (RTX 5080, DLSS-RR Quality).
- **Breakthrough techniques to adopt:**
  - **Cropped Hemi-Octahedral Atlases (BC3/BC5, 3.25 B/texel):** Crops tall narrow trees to exact vertex-measured extents (e.g., 448² → 192×448) aligned to coarsest-mip BC blocks; excludes zero-coverage texels from BC endpoint fits.
  - **Shading Parity via Baked Normal Spread + Traced Layered Self-Shadowing:** Stores *length of the averaged normal* per texel/mip (shortening diffuse normal on trees, scaling sunlight on upward-bent grass) + Beer-Lambert layered shadow march every `0.12 R`. Impostor brightness stays within a few percent of real meshes **front-lit, back-lit, and overhead**.
  - **Stochastic View Choice + Front-Crossing Thin Shell (`0.12 R`):** Picks 1 of 3 views stochastically (avoids 3-view blur/ghosting under TAA/DLSS-RR) and tests coverage once per empty→solid crossing so crowns don't over-darken.
  - **"Lawn" Shear-View Ground-Cover Impostor (Zero Geometry Short Grass!):** Bakes a wrapping 0.42 m tile (~5,300 blades) across **16 azimuths × 12 elevations spaced geometrically in $\cot(\text{elevation})$ from $79^\circ$ down to $2.4^\circ$** (192 views). Marched directly inside the terrain shader—solves the grazing-angle grass problem with zero extra geometry beyond a few meters!
  - **Coupled World & Succession:** Tectonic uplift + river erosion + 8-biome seed-dispersal/succession growth + hex-tile stochastic ground texturing driven by real canopy masks.

### 2.3 `akella/codevember-2026/24-nest` ("Under the Beeches" — Three.js WebGPU)
- **Headline feat:** A full procedural beech forest in **362 KB total download size** rendering **5 million triangles on screen** with **summer, autumn, and winter** seasonal modes—shipping **zero external textures or meshes**.
- **Techniques to adopt (`src/beechgen.ts` & `src/foliage.ts`):**
  - **Pipe-Model & Canopy-Strata Forms:** Computes branch radii via the **pipe model** ($\sum r^{2.5}$), and differentiates forest strata (`tall` long clear bole, `mid`, `low` shade-flattened horizontal twig plates `flat: 0.8`).
  - **Shell-Only Clumped Canopy with Sky Holes:** Places leaf sprays only inside the outer `shell` meters of a vase crown envelope (leaving shaded interior limbs bare) and carves realistic sky-gaps via 3D clump noise (`clump`, `holes`).
  - **Code-Drawn Folded Leaf-Spray Cards + Mean-Color Lock:** Generates a 4-leaf beech spray onto a 4-triangle folded fan card (`S, R, T, L` around hub `H`), pre-fills clear pixels with leaf green to kill mip fringes, and scales channels via `meanTo()` to lock exact measured leaf `(86,104,58)` and bark `(88,87,71)` reflectance.
  - **Cycles-Calibrated Lighting Pipeline:** Deep opacity sun map for leaves, 0.25 mm depth maps for bark/twigs, 9-term SH panorama ambient + GTAO, and SDF-woven nest/organic strand placement.

### 2.4 `Whiteout Polar Station` (`skillbay.dev/skills/whiteout-polar-station`)
- **What it is:** A physics-first Three.js/WebGL2 polar blizzard scene + agent lookdev methodology built entirely in code.
- **Snow, Atmosphere & Agent-Loop Lessons:**
  - **Overcast Daylight Without a Sun:** Lights the entire world in calibrated **lux** with zero directional shadows; form comes solely from **top-down scene-baked sky visibility**, while daytime work lamps are calibrated in **candela**.
  - **Whiteout Scattering & Knee-High Ground Blizzard:** Snow-laden air scatters daylight back at snow brightness so far objects **fade to white, not grey**, layered with rolling **gust banks** and a low **below-the-knee ground blizzard** that veils structure/tree bases.
  - **Wind-Sculpted Snow Accumulation:** Ground features **sastrugi**, tracks, boot prints, and **lee drifts** behind obstacles; every prop/rock/tree receives directional snow lying on upward faces, packed into crevices, and **crusted onto windward faces**.
  - **Automated Blind-Critic Lookdev Loop:** Render 6 fixed camera frames each round → blind critic names the 5 worst visual giveaways → apply 1–2 *physical* fixes per round → bake everything static. (A natural fit for our MCP `eval` + `inspect` loop!)

### 2.5 Your Own `conductor/snow` Codebase (Massive Head Start!)
Inspecting the sibling `snow` project reveals **six production-grade Rust/WGSL modules** that directly power a next-gen Procedural Nature engine:

1. **Google GEM-15 Satellite Terrain + Zero-Drift Detail Synthesis (`src/world/gem15.rs`, `gem15_detail.rs`):**
   - Loads **Google GEM-15 v1** (CC-BY 4.0, 15 m satellite stereo DTM + DSM canopy height model + roughness std + water mask).
   - Amplifies 15 m satellite elevation into meter/decimeter alpine detail using **Keys ($a=-0.5$) cubic odd-reflection upsampling**, excess-roughness envelope gating, wind-perpendicular **snow sastrugi**, **FD8 flow accumulation + LIC downslope rills**, **Pareto talus boulder scatter**, cavity AO, and **30-iteration zero-drift residual conservation** (added micro-relief never shifts macro elevation!).
2. **Coupled 3D Structural Geology (`src/world/geology.rs`, `shaders/terrain.wgsl`):**
   - Models real regional **strike/dip bedding & foliation planes** (e.g. Helvetic Malm/Quinten limestone dipping 34° SSE with snow-holding marl ledges vs. Aar Massif crystalline gneiss dipping 68° SE).
   - Uses **sweeping anisotropic ridged rock strata (`alpineSheetHeight`)** instead of "cellular bubble-wrap" Voronoi crumpling, plus cliff-coupled talus provenance and **zero-hover footprint grounding**.
   - Terrain shader combines **CDLOD geomorphing**, Mikkelsen rotated **hex-tile** snow/ice/rock, distance-LOD adaptive POM + jittered self-shadow, and crystalline snow micro-glint.
3. **2-Cascade Toroidal Dynamic Snow Field (`src/world/snow_field.rs`):**
   - `512×512 @ 0.10 m` near + `256×256 @ 0.50 m` mid toroidal clipmaps packed into `Rgba16Float`, tracking mass-conserving carve grooves, compaction, lateral berms, angle-of-repose slumping, groomer corduroy, powder deposition, and wind refill.
4. **Neural Volumetric Clouds (`shaders/neural_clouds.wgsl`, `src/render/neural_clouds.rs`):**
   - Implements **Charles Grassi's "Neural Shaders, Explained With Clouds"** in WGSL: 13-float local neighborhood descriptor (6 mean densities at `[6, 12, 24, 48, 96, 192] m` + 6 sun-directed densities + `cos(view, sun)`) fetched in **12 O(1) mip-pyramid lookups** → tiny **13→16→16→3 SqReLU MLP (512 MACs)** outputting `(sun, sky, ground_bounce)` multi-scattering transfer factors, with seamless fallback to Henyey-Greenstein + 3 Wrenninge octaves!
5. **Inline Neural Impostor Relighting MLP (`shaders/impostor_relight_mlp.wgsl`):**
   - Tiny **10→16→16→3 SqReLU residual MLP** taking `(n_dot_l, n_dot_v, v_dot_l, normal_spread, vis_ao, snow_frost, sun_elev, view_elev, crown_y, depth_norm)`—pure SIMD `vec4` FMA (100% WebGPU Core Spec, zero extra bind groups) that **closes the LOD-transition brightness/translucency/snow-bounce gap from PSNR 14.3 → 50.2 dB!**
6. **Inline Neural Snow SSS & Multi-Bounce BRDF MLP (`shaders/snow_sss_mlp.wgsl`):**
   - **8→16→16→6 SqReLU + Softplus MLP** distilled from Monte Carlo snowpack transport (`mu_sun, mu_view, cos_vl, grain_norm, compaction, depth_norm, curvature, shadow_vis`).

### 2.6 Your Own `wrong-nebula/loverocks` (*Fjord Stone*, MIT, Rust + WASM)
- **13 Geologically Distinct Types:** Fjord (overhang, split boulder, upright slab, path stone), Volcanic (columnar basalt, vesicular scoria, obsidian), Specimens (cross-bedded sandstone, coarse granite, white marble, slate, conglomerate, mica schist).
- **Finite Elliptical Joint-Set Fracture Networks (`engine/src/field.rs`):** 2–3 fracture families where **younger fractures terminate against older ones**. Open joints carve into the SDF mesh with frost-widened lips, iron-tinged rinds, and dark seep streaks; closed joints & healed quartz veins emit signed trace distance for razor-sharp shader hairlines at any LOD.
- **Habitat-Driven Volumetric Moss (`src/moss.js`):** Resolution-independent spore grid spreading by habitat score (water-catching ledges, damp base, shade, crevices; fresh fractures & overhangs stay bare) generating **real 3D cushion geometry** exported inside `.glb`.
- **Fracture-Protected QEM LODs & Visual Quality Regression:** `Rim landmarks`, `Keep fracture faces`, and `Fracture skeleton` preservation modes paired with an automated 8-angle Playwright suite plotting **Quality vs. Triangle Budget** (wall depth error, silhouette overlap, failed regions).

### 2.7 Your Own `conductor/palimpset` (*PALIMPSEST* — LiDAR, Geomorphometry & Soil-Creep Tech)
Inspecting the sibling `palimpset` project (`THEORY.md` + `palimpsest/`) reveals a scientific-grade geospatial & geomorphometric toolkit that fills three huge gaps in game/procedural terrain engines:
1. **Real-World LiDAR → Bare-Earth DTM + Canopy Height Model (CHM) Streaming:**
   - Processes 195M+ raw LAS/LAZ returns in **500 m × 500 m core + 50 m overlap halo chunks** (strictly <2 GB peak RSS, zero boundary seams) using **Zhang et al. (2016) Cloth Simulation Filtering (CSF)** with broad-trend removal + ground-density provenance gating.
   - **Nature Engine Superpower:** Ingest any real public LiDAR tile (swisstopo, VIRTUAL SHIZUOKA, USGS), strip real trees into an exact bare-earth DTM + a real **CHM tree-height map**, and repopulate the terrain with procedural biomechanical trees that match real-world forest canopy height!
2. **Bias-Free Geomorphometric Masks & Agent Diagnostic Views (`derivatives.py`):**
   - **Tarboton (1997) Continuous $D_\infty$ Flow & Upslope Area** (verified to **`0.00421°`** against analytical planes — dramatically smoother than D8 for river networks, soil wetness, and gully masks).
   - **Yokoyama et al. (2002) Multi-Scale Openness** ($\Phi_L, \Psi_L, I_L$ at $L \in \{10, 25, 50\}\text{ m}$), **Zakšek et al. (2011) Sky-View Factor (SVF)** (16-azimuth horizon integration — directly powers overcast sky visibility, snow retention, and moss shade habitat!), **Hesse (2010) Local Relief Model (LRM)**, **Chiba et al. (2008) Red Relief Image Map (RRIM)**, and **Kokalj & Somrak (2019) VAT** (ideal zero-bias visual debug renders for VLM inspection!).
3. **Roering et al. (1999) Nonlinear Slope-Dependent Soil Creep PDE:**
   $$\frac{\partial z}{\partial t} = -\nabla \cdot \mathbf{q}_s, \qquad \mathbf{q}_s = \frac{-K \nabla z}{1 - (|\nabla z| / S_c)^2}, \qquad S_c \approx 1.25$$
   - Simulates 100–800+ years of realistic nonlinear hillslope creep (accelerating near critical angle $S_c$)—a killer procedural operator for naturally **aging & blending human earthworks, trails, terraces, craters, or `forma` ruins** into surrounding mountains!
4. **Analytical Oracle Verification Standard:** Unit-testing terrain kernels against closed-form analytical surfaces (paraboloid, V-trench, cylindrical pit, tilted planes, `< 0.7%` max relative error).

### 2.8 `directed-games/directed-desert` (MIT, WebGPU/Three.js) & Aeolian Desert Physics
- **What it is:** Zero-asset procedural desert engine (`three/webgpu` + TSL; standalone WebGPU dune baker with zero dependencies): every dune, rock, shrub, dead tree, and twin-trunked tamarisk is synthesized from a seed.
- **Physics & Algorithms to Adopt:**
  - **Continuum Dune Model (Kroy, Sauermann & Herrmann family):** FFT spectral seed → **wind shear in Fourier space over the flow-separation envelope** → saturated sand flux + mass-conserving transport + **34° slip-face avalanching**. Produces physically authentic **`transverse`, `barchan`, `linear`, and `star`** dunes (`mode: 'physics'` or `mode: 'fast'` at ~55 ms for 1024²).
  - **Biome Masks, Bedrock & Localized Storm Evolution:** Supports `supplyMask`, `stabilityMask`, `flatMask`, `bedrock`, and `sandDepth` (revealing cracked clay pans where sand thins out, and bounding desert patches cleanly against roads or other biomes), plus `evolveDunes` / `rebakeRegion` to evolve a feathered storm patch (e.g., sand burying a road).
  - **Kilometre-Scale Dune Shadows & Wind Brink Plumes:** Single lookup in a precomputed **horizon map** for macro dunes + short march for detail dunes (applied consistently to scattered rocks/plants via `applyDuneShadow`), glowing wind plumes blowing off every brink, stationary shadow-gated sand glints, and wind-refilling footprints.
  - **Complementary Pattern-Formation Ripples (`threenames.dev/posts/desert-dunes`, 2026):** Instead of wobbled sine waves, relaxes a 128² periodic field with paired ±1 topological dislocations via the **Swift–Hohenberg PDE** (60 spectral semi-implicit FFT steps, ~200 ms) so wind ripples genuinely **fork and merge**, gated off steep slip faces and shadowed troughs; pairs with Oren–Nayar + wrapped diffuse, warm sand-bounce shadows, and backlit-Fresnel knife-edge brink glow.
  - *(Note: the same org also ships `directed-games/directed-ocean` — zero-dependency 3-cascade FFT ocean with GPU buoyancy & coastal shoaling, a natural reference if we ever add water/coastal biomes!)*

### 2.9 `LibreTerrain` (MIT / Apache-2.0, Rust + Godot 4) & Blender Geometry Nodes
- **`LibreTerrain`:** Clean 5-crate Rust separation (`terrain-field`, `terrain-sim`, `terrain-core`, `terrain-nodes`, `terrain-godot`), 60 frozen meter-scale nodes, rock-hardness strata erosion, rivers/lakes/sea/snow, annual vegetation succession + disturbances (fire/flood/slides/grazing), tiled builds up to **65,537²**, and a unified `build.json` manifest with Unreal/Godot/Blender import helpers.
- **Blender Geometry Nodes:** Great for interactive slope/Poisson-disk scatter prototyping, *poor* as a headless game pipeline because `Realize Instances` bloats `.glb` size ~5×, experimental glTF instancing is inconsistent, curves/procedural textures drop on export, and headless Blender incurs a 953 MB / ~1.3 s cold-start tax.

---

## 3. Terrain & Geological Assets: Papers, Games & Open-Source Ecosystem

### 3.1 Seminal & State-of-the-Art Terrain Papers
| Paper | Key Innovation | Role in Our Engine |
|---|---|---|
| **Cordonnier et al. (CGF 2016)** — *Tectonic Uplift & Fluvial Erosion* | Introduces geomorphology's **Stream Power Law** ($\frac{\partial h}{\partial t} = u - s^n a^m + \Delta h$) to CG for coherent dendritic ridges and watersheds. | Eliminates blobby Perlin hills; hydrologically valid macro relief by construction. |
| **Cordonnier et al. (TVCG 2017)** — *Sculpting Mountains* | Subsurface **folded stratigraphy** coupled with uplift and erosion. | Automatic exposed sedimentary strata along eroded cliff faces. |
| **Schott et al. (SIGGRAPH 2023)** — *Interactive Erosion via Uplift Tree* | Models in the **uplift domain** ($u = u_0 + \tilde{u}$) with sparse elevation/ridge/river constraints + fast parallel drainage. | Ideal for an **agent pipe DSL**: declare peaks, passes, and rivers as constraints; erosion solves the rest. |
| **Tzathas, Gailleton, Steer & Cordonnier (EG 2024)** — *Physically-Based Analytical Erosion* | **Analytical solution** of the stream-power law with multigrid: geological time $t$ becomes a fast parameter slider instead of 10,000 iterations. | Sub-second WASM/headless generation of 1.6 Myr mountain ranges! |
| **Schott et al. (SIGGRAPH 2024)** — *Terrain Amplification using Multi-Scale Erosion* | Multi-scale thermal + stream-power + deposition amplification from coarse blockout to high-res terrain. | Pairs with your **`gem15_detail.rs`** zero-drift synthesis for both real-world DEMs and synthetic worlds. |
| **Barnes et al. (2014)** — *Priority-Flood* | Optimal $O(N \log N)$ depression filling + D8/FD8 flow routing. | Exact lake spill planes, zero artificial sinks, continuous river carving. |
| **Beyer (2015) / Mei et al. (2007)** | Droplet hydraulic erosion vs. GPU shallow-water pipe grid. | Secondary micro-gullies, alluvial fans, and sediment aprons. |

### 3.2 Cliffs, Overhangs & Watertight Geological Masses
- **Far Cry 5 Stratified Cliff Skins (Ubisoft GDC):** Extract terrain faces above navigation slope threshold → uniform remesh → split into 2 noise groups to break parallel uniformity → slice tilted variable-thickness strata → extrude/displace → chunk to 64×64 m sectors → **raycast cliff/strata masks back to underlying terrain** for seamless far-LOD tinting + flow-simulated talus.
- **Watertight Terrain-Bound SDF Masses (`loverocks`, `maxliebscher/threejs-procedural-rocks-cliffs`, Paris et al. 2020 *Implicit Blocks*):** Fuse multi-rock cliff masses in one continuous SDF (Granite lobes, Sandstone undercut beds, Limestone dissolution blocks, Basalt columns + elliptical joint-set fractures) → extract via shared-edge Marching Tetrahedra / Dual Contouring → guarded QEM + topology lint (`boundaryEdges == 0`, `windingConflicts == 0`) → **14–69% terrain burial** with blended transition normals.

### 3.3 Key Open-Source Terrain & Geology Repos
- **Terrain:** [`LibreTerrain`](https://gitlab.com/libreterrain/libreterrain) (Rust/Godot, MIT/Apache-2.0), [`TopoTopo`](https://topotopo.dev) (Rust/WASM + TS headless node engine with exact `unreal_triangles` height matching to $2\times 10^{-14}\text{ m}$ + UE5 PCG importer, Apache-2.0), [`ottolink-dev/Hesiod`](https://github.com/ottolink-dev/Hesiod) (C++/OpenCL, GPL-3.0), [`fabio-t/terrain-generator`](https://github.com/fabio-t/terrain-generator) (Rust droplet erosion + Barnes hydrology + C ABI, Apache-2.0), [`alexmaietta/terraingen`](https://github.com/alexmaietta/terraingen) (C++/Python planetary craters, strata, dunes, ventifacts).
- **Rocks & Cliffs:** [`wrong-nebula/loverocks`](https://github.com/wrong-nebula/loverocks) (Rust/WASM, MIT), [`maxliebscher/threejs-procedural-rocks-cliffs`](https://github.com/maxliebscher/threejs-procedural-rocks-cliffs), [`aparis69/Rock-fracturing`](https://github.com/aparis69/Rock-fracturing) (C++ Implicit Blocks, MIT), [`@voxolith/gen-rock`](https://voxolith.github.io/docs/generators/rock/).

---

## 4. Botanical Foliage: Growth, Skeleton Guidance, Biomechanics & Rendering

### 4.1 Botanical Synthesis & Dual-View Blueprint Guidance

````carousel
![Dual-view orthographic skeleton and canopy envelope extraction for a Scots pine](assets/pine_blueprint_dualview.jpg)
<!-- slide -->
![Single-view branch skeleton + green canopy envelope driving procedural tree generation without generic slop](assets/tree_blueprint_single.jpg)
<!-- slide -->
![Ontogenetic age progression (sapling, juvenile, mature banana plant with torn blades and hanging fruit)](assets/banana_ontogeny.jpg)
````

- **Core Growth Algorithms:** **Space Colonization** (Runions et al. 2007), **Self-Organizing Trees** (Palubicki et al. SIGGRAPH 2009 — bud light/space competition + apical dominance), **Plastic Trees** (Pirk et al. 2012 — obstacle/neighbor adaptation), **Synthetic Silviculture** (Makowski et al. 2019 — 500k-plant ecosystems via branch self-similarity), **Rhizomorph** (Li et al. 2023 — coordinated shoots + roots in soil), and **Superformula + Space-Colonization 3D Leaves** (`GoodPie/modular_tree`).
- **Dual-View / Blueprint-Constrained Trees (Screenshots #3 & #5):** Following **Liu et al. (2011)**, **Li et al. (SIGGRAPH Asia 2021, Radial Bounding Volumes)**, and **DeepTreeSketch (Liu et al. CHI 2024)**, an agent or VLM supplies front + top structural skeletons & green canopy lobe envelopes, and our Rust solver runs **envelope-pruned space colonization** strictly inside those lobes around the primary skeleton—eliminating generic procedural sphere-trees completely.
- **Continuous Ontogenetic Age (`age = 0..1`, Screenshot #4):** Every species recipe drives morphological life stages (sapling → juvenile → mature with wind-split lamina tears, senescent drooping fronds, flowering/fruiting stalks, dead snags).

### 4.2 Biomechanics, Auto-Rigging & Wind Physics ("Breakdown Flora" Stack)

| Paper / Law | Mechanism | Concrete Module in Our Engine |
|---|---|---|
| **McMahon (1973)** — *Elastic Similarity & Buckling Margin* | Trees keep ~4× safety factor against self-weight Euler buckling: $H_{\text{crit}} \propto d^{2/3}$ ($d \propto l^{3/2}$). | Physically grounded automatic branch taper + **structural buckling lint** (flags top-heavy/noodle branches automatically). |
| **Habel et al. (EG 2009)** — *Physically Guided Animation of Trees* | **Linearly tapered Euler-Bernoulli beams** ($I(x) = \frac{\pi r_1^4}{4}((\alpha-1)x+1)^4$ — quartic sensitivity to taper $\alpha=r_2/r_1$), analytic fit $u(x)=c_2 x^2 + c_4 x^4$, spectral turbulent wind $P_w(f)\propto v_m/(1+f/v_m)^{5/3}$ in 2D motion textures. | Computes exact joint rotational stiffness $k(\alpha, r_1, L, E)$ from geometry + exports aperiodic 2D GPU wind motion textures. |
| **Hsu et al. (SIGGRAPH 2022/2023)** — *Sag-Free Initialization* + **Hsu et al. (SIGGRAPH 2025)** — *Stable Cosserat Rods* | **Inverse-statics gravity preload** computes zero-gravity rest angles so gravity settles the plant into its exact authored silhouette; **Stable Cosserat Rods** adds fast, stiff split position/rotation Gauss-Seidel updates. | Auto-rigging gravity preload so silhouettes never sag/collapse when physics activates. |
| **Quigley et al. (TVCG 2017)** — *Real-Time Interactive Tree Animation* | **Articulated rigid-body dynamics** with arbitrarily stiff rotational springs (no "underwater seaweed" flex); simulates **10,000+ branches real-time on 1 CPU core**. | Headless gust-front wind simulator & interactive articulated rig solver. |
| **Ennos et al. (2000)** & **Tadrist & Darbois Texier (2016, 2018)** — *Leaf & Petiole Mechanics* | Hollow U-shaped petioles resist vertical sagging while remaining **torsionally compliant** ($k_{\text{bend}} \gg k_{\text{twist}}$), letting fronds twist to shed drag; separates leaf torsional galloping flutter from branch buffeting. | Anisotropic petiole joint stiffness for authentic palm/banana/broadleaf wind reconfiguration. |
| **Li, Kaufman & Jiang (SIGGRAPH 2021)** — *Codimensional IPC (C-IPC)* | Thin-shell/rod elastodynamics with thickness offsets, $C^2$ constitutive strain-limiting barriers, and Additive CCD (ACCD) for **intersection-free leaf-leaf contact**. | Optional hero-tier offline wind baker (exporting Alembic / VAT / glTF morph loops with zero leaf clipping). |

> [!TIP]
> **One Biomechanical Rig → All Four Real-Time Engine Wind Pipelines:**
> Exporting the bone hierarchy + Habel stiffness + Hsu preload from geometry feeds: (1) **UE 5.7–5.9 Nanite Skinning** (100k bones in 0.1 ms, zero WPO culling bloat), (2) **Pivot Painter 2.0** (2×EXR + UV2 static-mesh GPU wind across UE/Unity/Godot/Three.js), (3) **glTF 2.0 Skinned Mesh + Baked Gust Clips**, and (4) **VAT** baked from Quigley/C-IPC gusts.

### 4.3 Impostors, Overdraw Optimization & Neural Relighting (Screenshots #1 & #2)

````carousel
![Impostor overdraw comparison: 8 horizontal silhouette strips vs radial star polygon](assets/impostor_strips_vs_star.jpg)
<!-- slide -->
![Radial star polygon and 2-4 triangle convex hull tightness with UV-space hull packing opportunity](assets/impostor_hull_star.jpg)
````

| Proxy Strategy | Air Waste (Palm / Spruce) | Cost | Best Use Case |
|---|---|---|---|
| **Single Quad** | ~80% / ~72% air | 2 tris | Cheap depth-prepass forward renderers; dense round crowns |
| **8 Horizontal Silhouette Strips** *(GTA 6 / Krutenyuk 2026)* | **1.78×** spruce (beats hull!), **3.76×** palm | 16 tris + **2× `uint32`/view** (4-bit L/R merged across 3 views in VS) | **Ground-level / FPS / racing**; cuts ~65% overdraw while keeping clean rectangular UVs & mips |
| **Radial Star Polygon** *(Screenshots #1 & #2)* | Tight on irregular / lobed canopies from overhead | 8–16 radial tris + radial distances per view | **Top-down / RTS / helicopter / flight sim** |
| **Tight Convex Hull (4–6 verts)** | **3.54×** palm (beats 8 strips!), ~30% fewer pixels on union hull | 2–4 tris; **enables UV-space hull atlas packing!** | General sweet spot + tighter VRAM atlas footprints |
| **Opaque Cutout Mesh** *(Simplygon)* | ~0% alpha-test waste | 100–600 tris | Mobile / VR tile-deferred GPUs where `discard` breaks early-Z |

**The Five Non-Negotiable Quality Rules for Far-Field Foliage (2026 State of the Art):**
1. **Per-Fragment Depth Parallax + Dilated Depth + Unshifted-UV Mips** (Krutenyuk 2026) — kills 3-view ghosting without triggering blocky mip halos along silhouette edges.
2. **Coverage-Preserving Alpha Mipmaps** (Horizon Zero Dawn, `SeedThree`) — rescale alpha per mip so distant crowns keep density instead of thinning or turning into dark blobs.
3. **Normal Spread + Optional Inline Relight Residual MLP** (`SmartImposter` + your `conductor/snow/shaders/impostor_relight_mlp.wgsl`, **PSNR 14.3 → 50.2 dB**) — eliminates the notorious brightness/translucency pop at the mesh↔impostor LOD boundary!
4. **Hashed Alpha Testing / Stochastic LOD Dissolve** (Wyman & McGuire 2017, `SmartImposter`) — keeps foliage in the depth-prepass/early-Z path with zero popping.
5. **Ground Grass & Short Cover:** Combine **Ghost of Tsushima** Voronoi-clumped per-blade grass + **Horizon** root-to-ground color blending near the camera with **SmartImposter's** `cot(elev)` shear-view **Lawn** impostor at mid-range.

### 4.4 Open-Source Foliage & Impostor Repos
[`SkyeShark/SeedThree`](https://github.com/skyeshark/seedthree) (38 species, 144-view depth-parallax impostors in Web Worker ~0.5 s, coverage-preserving mips, Barré-Brisebois SSS), [`GoodPie/modular_tree`](https://github.com/Goodpie/modular_tree) (Superformula + space-colonization 3D leaves + Pivot Painter 2.0), [`dgreenheck/ez-tree`](https://github.com/dgreenheck/ez-tree) (MIT, Three.js LODs), [`VictorZakharov/threejs-nanites`](https://github.com/VictorZakharov/threejs-nanites) (WebGPU 1M trees / 1.5M bushes cluster DAG + software vis-buffer), [`akella/codevember-2026/24-nest`](https://github.com/akella/codevember-2026/tree/main/24-nest) (362 KB, 5M tris), [`JiltedValkyrie/cutout`](https://github.com/JiltedValkyrie/cutout), [`SamG-Coder/SmartImposter`](https://github.com/SamG-Coder/SmartImposter).

---

## 5. Commercial / Paid Tools Landscape

| Tool | Category | Pricing (2026) | Strengths | Gaps for Headless AI Agents |
|---|---|---|---|---|
| **SpeedTree** (Unity) | Foliage | \$19/mo Indie, \$899/yr Pro, +\$999/yr Library | Industry standard `.st9`, LODs, wind, photogrammetry stitch, Nanite | Closed GUI, online license check, **no Godot importer**, no WASM/MCP/headless CLI |
| **Gaea 2** (QuadSpinner) | Terrain | Free (1K); from \$99 perpetual | Best node-based erosion & geological masks | Windows GUI-centric; CLI gated to high tiers; terrain-only |
| **World Machine** | Terrain | Free (1K); \$119 Indie; \$299 Pro; \$1,999 Studio | 20+ yr mature tiled terrain pipeline | Slow CPU rebuilds; automation requires Pro; terrain-only |
| **World Creator** | Terrain | ~\$99/yr subscription | Real-time GPU sculpting + Unity/UE live bridges | GUI-first, less granular node control, not scriptable/headless |
| **Houdini** (SideFX) | Everything | Apprentice Free; \$299/yr Indie; \$1,995 Core; \$4,495 FX | Unrivaled procedural HeightFields, cliffs, scattering, HDAs | Heavy footprint, steep curve, slow cold-start, no WASM |
| **The Grove** | Foliage | €99 lifetime (Blender / Houdini) | Beautiful light/gravity tree growth | Host-dependent; **license forbids selling generated trees**; no game LOD/impostor pipeline |
| **GrowFX / PlantFactory / Amplify Impostors** | Niche | Paid / Discontinued | Deep host-specific controls | Locked to 3ds Max / Unity / legacy desktop; poor cross-engine glTF/WebGPU workflows |

---

## 6. Cross-Engine Interop Contract (Three.js, Unity, Godot 4, Unreal Engine 5)

Adopt a **single canonical internal frame** (meters, right-handed Z-up, deterministic seed) and emit a versioned **`nature_manifest.json`** plus target-specific bundles (combining the best conventions from **LibreTerrain**, **TopoTopo**, **VirdraBiome**, and **`cutout`**):

| Layer | Canonical Artifact | Three.js (WebGL/WebGPU) | Godot 4 (`Terrain3D` / `MultiMesh`) | Unity (URP / HDRP) | Unreal Engine 5 (Landscape + PCG + Nanite) |
|---|---|---|---|---|---|
| **Heightfield** | 32-bit `.exr` + 16-bit `.png` / `.r16` | Float/16-bit texture + CDLOD / chunked `.glb` | 32-bit `.exr` (m) or 16-bit PNG | `.r16` ($2^n+1$: 513, 1025, 2049) | 16-bit PNG/`.r16` at exact Landscape sizes (**505, 1009, 2017, 4033, 8129**) + World Partition tiles + exact `ZScale` |
| **Masks / Snow / Geology** | 8/16-bit `.png` (flow, slope, strata, wetness, snow, sastrugi, cavity AO) | RGBA packed `.ktx2` / `.png` | RGBA `ControlMap` + splatmaps | 4-channel `Splat0..N.png` (PoT) | 1 separate 8-bit grayscale weightmap per Landscape paint layer |
| **Cliffs, Rocks & Foliage** | `.glb` (Y-up, `hypbr` PBR + `loverocks` moss/fractures) + `.usda` | `.glb` + `InstancedMesh` / `BatchedMesh` | `.glb` + `MultiMeshInstance3D` | `.glb` / `.fbx` + LODGroup | `.glb` / `.usd` (Nanite static/skeletal meshes + Assemblies) |
| **Scatter / Ecology** | `instances.json`/`.csv` + `EXT_mesh_gpu_instancing` | `EXT_mesh_gpu_instancing` `.glb` / `Float32Array` | `.json` → `MultiMeshInstance3D` (Y-up RH, m) | `.csv` with `terrain_x01, z01` for `TreeInstance` (Y-up LH, m) | PCG `.json`/`.csv` + `SpeciesTable.csv` (cm, Z-up LH, **`unreal_triangles`** ground snap to $2\times 10^{-14}\text{ m}$!) |
| **Wind & Rigging** | Bone hierarchy + Habel/Hsu JSON + **Pivot Painter 2.0** (2×EXR + UV2) | TSL/GLSL PP2 or Habel motion-texture shader | `ShaderMaterial` PP2 / vertex wind | ShaderGraph PP2 / skinned wind | Native **`PivotPainter2FoliageShader`** OR **Nanite Skinning** |
| **Impostors & Relight** | Hemi-octahedral atlas (`.ktx2`/`.png`) + `.impostor.json` (strips/star/hull) + optional 512-MAC Relight MLP weights | Drop-in TSL/GLSL depth-parallax + strips/hull + MLP | Drop-in `ShaderMaterial` + proxy `.glb` | URP/HDRP shader + proxy mesh | UE Material Function + proxy LOD (`WPO Disable Distance = 0`) |
| **Atmosphere / Clouds / Snow** | 3D cloud density `.raw`/`.ktx2` + 512-MAC Grassi Cloud MLP weights + Snow SSS MLP + overcast sky lux/SH | Direct WGSL/TSL drop-in (`neural_clouds.wgsl`, `snow_sss_mlp.wgsl`) | Godot 4 `CompositorEffect` / `FogVolume` | Custom Render Pass / HLSL port | HLSL Custom Node / Volumetric Cloud Material |

---

## 7. Unified Architecture Blueprint: A Forma-Grade Headless Nature Engine

```mermaid
flowchart TD
    DSL["Nature-Pipe DSL (~500 tok + GBNF)<br/>4-Tool MCP: eval / inspect / tx / export"] --> CORE["nature-core<br/>O(1) CoW State + Dirty DAG + Tile Cache"]
    CORE --> TER["nature-terrain<br/>Analytical Stream-Power (Tzathas 24) + Uplift Tree (Schott 23)<br/>GEM-15 Zero-Drift (snow) + LiDAR CSF/D-inf/SVF/Roering (palimpset)<br/>Aeolian Continuum Dunes + Swift-Hohenberg Ripples (directed-desert)"]
    CORE --> GEO["nature-geology (from loverocks + snow/geology.rs)<br/>3D Strike/Dip Strata + Elliptical Joint Fractures<br/>Terrain-Fused SDF Cliffs + Habitat Moss + Burial Band"]
    CORE --> BOT["nature-flora<br/>Self-Organizing + Dual-View Blueprint Growth<br/>Beechgen Pipe-Model + Superformula Leaves + Ontogenetic Age"]
    CORE --> ECO["nature-eco<br/>Climate/Light/Soil Fields + Succession<br/>Voronoi Grass Clumps + Wind-Sculpted Snow/Sastrugi/Drifts"]
    BOT --> PHYS["nature-physics (Breakdown Flora Stack)<br/>McMahon Taper + Habel Beams + Hsu Sag-Free/Cosserat<br/>Quigley Articulated Wind + Petiole Torsion + Optional C-IPC"]
    BOT --> IMP["nature-impostor (SmartImposter + GTA6 + snow MLP)<br/>Hemi-Octahedral + Shear Lawn Baker + Coverage Mips<br/>8-Strip / Star / Convex-Hull + Relight Residual MLP"]
    CORE --> ATMO["nature-atmo (from conductor/snow + Whiteout)<br/>Grassi Neural Clouds (512 MACs) + Overcast Lux Sky Vis<br/>Snow SSS MLP + Ground Blizzard / Gust Banks"]
    HYPBR["hypbr Material Cards"] --> EXP["nature-export & Zero-GPU Preview<br/>6-Frame Blind-Critic Lookdev + GLB/USD/EXR/PP2/PCG/Godot/Unity"]
    TER & GEO & BOT & ECO & PHYS & IMP & ATMO --> EXP
    TER & GEO & BOT & ECO & PHYS & IMP & ATMO --> LINT["Deterministic Nature Lint (0-tok when clean)<br/>Buckling, Floating, Overdraw, Seam, Hydrology, Mip-Thinning"]
```

### Recommended Build Order (Fastest Path to Unfair Advantage)
1. **Milestone 1 — `flora` (Pure-Rust/WASM/MCP Foliage + Biomechanics + Impostor Baker):**
   - Solves the biggest open gap (replaces SpeedTree + `cutout` + Amplify Impostors for all 4 engines).
   - Ships: Self-organizing + dual-view skeleton/envelope growth, `beechgen`-grade ultra-compact recipes, Superformula 3D leaves, ontogenetic `age`, **McMahon/Habel/Hsu/Quigley auto-rig + Pivot Painter 2.0 + glTF skinned wind**, and a **universal hemi-octahedral impostor baker** (8-strip, star, and convex-hull proxies, depth dilation, coverage-preserving mips, normal spread, plus your optional `impostor_relight_mlp`!).
2. **Milestone 2 — `terra` (Terrain + `loverocks` Cliffs + Desert + `snow` & `palimpset` Geospatial/Atmosphere):**
   - Extract and unify your existing Rust/scientific kernels from `conductor/snow` (`gem15_detail.rs`, `geology.rs`, `snow_field.rs`, `neural_clouds.rs`), `conductor/palimpset` (halo-streamed LiDAR CSF → DTM+CHM, Tarboton $D_\infty$, Zakšek SVF, Yokoyama Openness, Chiba RRIM, Roering nonlinear soil-creep weathering, analytical oracles), and `loverocks` (`field.rs` SDF joint-set fractures + habitat moss + fracture-protected QEM LODs) with **Tzathas 2024 analytical erosion** + **Kroy-Sauermann-Herrmann continuum dunes & Swift–Hohenberg ripples (`directed-desert`)** + **Whiteout overcast/drift/sastrugi passes** + `nature_manifest.json` exporters for Three.js, Godot 4, Unity, and UE5.
3. **Milestone 3 — Full `wrong-nebula` World Stack (`forma` + `hypbr` + `loverocks` + `flora` + `terra`):**
   - Connect `hypbr` material cards and `forma` architectural structures with the 6-frame blind-critic lookdev loop so any coding agent can construct, verify, and ship an entire physically coherent outdoor world—zero GPU required to author, ready for any engine at runtime.
