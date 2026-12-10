# Rootcause — Unreal Engine 5 Drop-In Integration Kit

1. Export a world bundle targeting Unreal Engine 5 (Z-up LH centimeters, exact `unreal_triangles` ground snap `< 1e-12 m`):
   ```bash
   rootcause eval world.rcp --target unreal5 \
     --out glb,pp2,impostor,terrain_bundle,world_bundle,manifest \
     --out-dir ./ue5_out
   ```
2. Run the automated Editor Python importer inside UE5 (`Tools -> Execute Python Script`):
   ```python
   py "integrations/unreal5/RootcauseWorldImport.py" --bundle "/abs/path/to/ue5_out"
   ```
   - Imports `.glb` assets and enforces **Pivot Painter 2.0** `TC_HDR` + `TF_NEAREST` + `TMGS_NO_MIPMAPS` on `*_pp2_pos_idx.exr` & `*_pp2_dir_ext.exr`.
   - Lists `.r16` heightmaps (use the exact `ue5_z_scale_pct` reported by `rootcause inspect --detail terrain` when creating the UE5 Landscape).
   - Prepares `*_instances.csv` for **UE5 PCG Graph** (`Load DataTable` → `Static Mesh Spawner`) and `shaders/unreal5_impostor.hlsl` (`RC_DecodeTangram6` / `RC_DecodeFar1`) for foliage impostor LODs.
   - Reads `*_sky.json` and automatically spawns/configures:
     - **`SkyAtmosphere`** with 1:1 Hillaire 2020 Rayleigh, Mie, Chappuis ozone tent, ground albedo, and planet/atmosphere radii in km.
     - **`DirectionalLight`** (`bAtmosphereSunLight = True`, exact sun pitch/yaw rotator from noon to twilight, `light_source_angle`, and cloud shadows).
     - **`SkyLight`** with `real_time_capture = True`.
     - **`VolumetricCloud`** with combined layer bottom altitude, height, trace distance, and per-layer coverage/phase/wind metadata.
     - **`ExponentialHeightFog`** driven solely by boundary-layer mist above the clear-air baseline (no double-counting Rayleigh/Mie aerial perspective).
