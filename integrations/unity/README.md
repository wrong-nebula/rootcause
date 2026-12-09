# Rootcause — Unity URP / HDRP Drop-In Integration Kit

1. Copy `Runtime/RootcauseTangramForest.cs` and `shaders/unity_impostor.hlsl` into your Unity `Assets/Rootcause/` folder.
2. Export a world bundle targeting Unity (Y-up LH meters):
   ```bash
   rootcause eval world.rcp --target unity \
     --out glb,pp2,impostor,world_bundle,manifest \
     --out-dir Assets/StreamingAssets/rootcause_out
   ```
3. For Pivot Painter 2.0 wind on hero `.glb` meshes, bind `*_pp2_pos_idx.exr` and `*_pp2_dir_ext.exr` (linear, point filtering, no compression) with `TEXCOORD_1`.
4. Attach `RootcauseTangramForest` to a scene GameObject and point it to `forest_instances.json` + `pine_tangram_lut.bin` (`21.5 KB` `6×896` LUT) for GPU-instanced Tangram 6+1 + Far1 (`< 18 px`) rendering.
