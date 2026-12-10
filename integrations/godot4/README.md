# Rootcause — Godot 4 Drop-In Integration Kit

1. Copy `addons/rootcause/` into your Godot 4 project (`res://addons/rootcause/`), or run `rootcause init-kit godot4 --out-dir /path/to/godot_project`.
2. Export a world or forest bundle targeting Godot 4 (Y-up RH meters):
   ```bash
   rootcause eval world.rcp --target godot4 \
     --out glb,impostor,world_bundle,manifest \
     --out-dir /path/to/godot_project/rootcause_out
   ```
3. Add a `RootcauseWorldLoader` node to your scene, set `bundle_dir = "res://rootcause_out"`, and toggle `reload_now` in the Inspector.
4. Terrain, cliffs, and hydrological water `.glb`s load directly, while ecological instances automatically populate a single `MultiMeshInstance3D` driven by `godot4_impostor.gdshader` + the `6×896` `21.5 KB` Tangram 6+1 LUT (`*_tangram_lut.bin`).
5. When `*_sky.json` is present, `RootcauseWorldLoader` automatically creates a `DirectionalLight3D` (`RootcauseSunLight`) and `WorldEnvironment` (`RootcauseWorldEnvironment`) backed by `godot4_sky.gdshader` (Hillaire 2020 Rayleigh/Mie/ozone + 3 wind-advected cloud strata, ACES tonemapping, and aerial perspective/height fog, with automatic `PhysicalSkyMaterial` fallback).
