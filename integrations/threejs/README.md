# Rootcause — Three.js Drop-In Physical Sky & Impostor Kit

1. Export a world bundle targeting Three.js (Y-up RH meters):
   ```bash
   rootcause eval world.rcp --target three_js \
     --out glb,impostor,sky,world_bundle,manifest \
     --out-dir ./threejs_out
   ```
   Or scaffold the integration kit directly:
   ```bash
   rootcause init-kit threejs --out-dir ./src/rootcause_kit
   ```
2. Load `*_sky.json` and `threejs_sky.glsl` with `createRootcausePhysicalSky`:
   ```js
   import * as THREE from "three";
   import { createRootcausePhysicalSky } from "./rootcause_sky.mjs";

   const [skyParams, skyFrag] = await Promise.all([
     fetch("./threejs_out/world_sky.json").then((r) => r.json()),
     fetch("./threejs_out/threejs_sky.glsl").then((r) => r.text()),
   ]);

   const sky = createRootcausePhysicalSky(THREE, skyParams, skyFrag, {
     scene,
     renderer,
     sunLight,
     hemiLight,
   });

   // Inside your render loop:
   sky.update(dt, camera);
   ```
3. The sky dome renders Hillaire 2020 Rayleigh + Cornette–Shanks Mie + Chappuis ozone scattering with three wind-advected volumetric cloud layers (low cumulus/stratocumulus, mid altocumulus, high cirrus) and syncs `DirectionalLight`, `HemisphereLight`, `FogExp2`, and ACES Filmic exposure.
