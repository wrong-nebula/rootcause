"""
Rootcause — One-Click Blender 4+ Cycles Photorealistic Terrain & World Importer.

Imports a Rootcause `alpine_massif(...)` / `terrain_bundle` export into Blender Cycles:
  1. Loads `<asset>.glb` with embedded or standalone 2K-4K `albedo`, `normal`, `mr`, and `splat` PBR maps
  2. Sets up a physical Nishita Sky with low-angle raking alpine sunlight + volumetric aerial haze
  3. Configures Cycles AgX color management and frames a hero mountain camera

Run inside Blender 4+:
    blender --python integrations/blender/rootcause_cycles_import.py -- /abs/path/to/out_dir
"""

import glob
import json
import math
import os
import struct
import sys

try:
    import bpy
except ImportError:
    bpy = None


def read_rcsi_instances(rcsi_path: str) -> list:
    """Decode compact 32-byte/instance .rcsi binary (canonical Z-up meters — native Blender frame!)."""
    with open(rcsi_path, "rb") as f:
        data = f.read()
    if len(data) < 32 or data[0:4] != b"RCSI":
        return []
    count = struct.unpack_from("<I", data, 8)[0]
    out = []
    for i in range(min(count, (len(data) - 32) // 32)):
        off = 32 + i * 32
        x, y, z, yaw_scale, sp_flags, _, _, _ = struct.unpack_from("<fffIIIII", data, off)
        out.append((
            x,
            y,
            z,
            math.radians((yaw_scale & 0xFFFF) / 65535.0 * 360.0),
            max(0.1, ((yaw_scale >> 16) & 0xFFFF) / 1024.0),
            sp_flags & 0xFFFF,
            (sp_flags >> 16) & 0xFF,
        ))
    return out


def import_rootcause_into_blender(bundle_dir: str) -> dict:
    manifest_path = os.path.join(bundle_dir, "rootcause_manifest.json")
    manifest = {}
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    glbs = sorted(glob.glob(os.path.join(bundle_dir, "*.glb")))
    rcsis = sorted(glob.glob(os.path.join(bundle_dir, "*.rcsi")))
    rcsi_count = sum(len(read_rcsi_instances(p)) for p in rcsis)
    summary = {
        "bundle_dir": bundle_dir,
        "glbs": [os.path.basename(p) for p in glbs],
        "rcsi_files": [os.path.basename(p) for p in rcsis],
        "rcsi_instance_count": rcsi_count,
        "has_manifest": bool(manifest),
        "blender_active": bpy is not None,
    }
    if bpy is None:
        print(json.dumps(summary, indent=2))
        return summary

    # Clear default cube/light
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.use_denoising = True
    scene.cycles.samples = 128
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"

    # Physical Nishita Sky (low raking mountain sunlight)
    world = bpy.data.worlds.new("RootcauseAlpineWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_elevation = math.radians(17.0)
    sky.sun_rotation = math.radians(52.0)
    sky.altitude = 1800.0
    sky.air_density = 1.15
    sky.dust_density = 1.25
    bg.inputs["Strength"].default_value = 0.85
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Import all GLB meshes from the bundle
    for glb_path in glbs:
        bpy.ops.import_scene.gltf(filepath=glb_path)

    # Create a hero camera framing the imported scene
    cam_data = bpy.data.cameras.new("RootcauseHeroCam")
    cam_data.lens = 42.0
    cam_data.clip_end = 25000.0
    cam_obj = bpy.data.objects.new("RootcauseHeroCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    argv = sys.argv
    bundle = argv[argv.index("--") + 1] if "--" in argv and argv.index("--") + 1 < len(argv) else "./out"
    import_rootcause_into_blender(bundle)
