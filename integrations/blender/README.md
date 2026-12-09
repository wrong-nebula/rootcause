# Rootcause → Blender 4+ Cycles Integration Kit

One-command photorealistic Cycles + AgX + physical Nishita Sky import for Rootcause `alpine_massif(...)` terrain bundles and ecosystems.

## Quickstart

1. Export a hero terrain bundle with 2K synchronized PBR & splat maps:
   ```bash
   rootcause eval 'alps = alpine_massif(preset="jagged_peaks", detail="hero", seed=42)' \
     --out ./out_alps --format terrain_bundle
   ```

2. Import into Blender 4.0+ (GUI or headless render):
   ```bash
   blender --python integrations/blender/rootcause_cycles_import.py -- ./out_alps
   ```

## What the Importer Configures Automatically

- **Cycles GPU/CPU + AgX** view transform with `Medium High Contrast` look.
- **Physical Nishita Sky** (`sun_elevation = 22°`, `sun_rotation = 38°`, realistic Rayleigh air/dust/ozone scattering) for crisp mountain shadows and cool blue atmospheric fill.
- **Principled BSDF Terrain Shader** wiring `*_albedo.png` (sRGB), `*_normal.png` (Non-Color Tangent Space), `*_mr.png` (`R` = Ambient Occlusion multiplied onto base color, `G` = Roughness), and `*_splat.png` (RGBA masks ready for procedural/Megascans micro-detail overrides).
- **28mm Wide-Angle Monumental Camera** framed on the massif bounding box.
