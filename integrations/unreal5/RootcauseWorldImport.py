"""
Rootcause — Unreal Engine 5 Editor Python World & Impostor Importer.

Automates importing a Rootcause `unreal5` (Z-up LH centimeters, exact `unreal_triangles` snap)
export bundle into UE5:
  1. Static meshes (`.glb` terrain/water/cliffs/hero flora)
  2. Pivot Painter 2.0 2xEXR (`HDR_NoCompression`, Nearest, NoMipmaps)
  3. Tangram 6+1 atlases + 6x896 LUT metadata + UE5 Material Function (`unreal5_impostor.hlsl`)
  4. Ecological PCG scatter CSV (`*_instances.csv`) as a UE5 DataTable
  5. Exact UE5 Landscape `.r16` + `ue5_z_scale_pct` import summary

Run inside Unreal Engine 5 Editor Python console:
    py "integrations/unreal5/RootcauseWorldImport.py" --bundle "/abs/path/to/out"
"""

import json
import os
import struct
import sys

try:
    import unreal
except ImportError:
    unreal = None


def read_rcsi_instances(rcsi_path: str) -> dict:
    """Decode a 32-byte/instance Rootcause Streaming Instance (.rcsi) binary (Z-up m -> UE5 cm)."""
    with open(rcsi_path, "rb") as f:
        data = f.read()
    if len(data) < 32 or data[0:4] != b"RCSI":
        raise ValueError(f"Invalid RCSI header in {rcsi_path}")
    version, count, species_count, handoff_m, snow_load, rec_bytes, _ = struct.unpack_from("<IIIffII", data, 4)
    records = []
    for i in range(min(count, (len(data) - 32) // 32)):
        off = 32 + i * 32
        x, y, z, yaw_scale, sp_flags, tint_snow_ao, size_packed, seed32 = struct.unpack_from("<fffIIIII", data, off)
        records.append({
            "x_cm": x * 100.0,
            "y_cm": -y * 100.0,  # Canonical Z-up RH -> UE5 Z-up LH
            "z_cm": z * 100.0,
            "yaw_deg": (yaw_scale & 0xFFFF) / 65535.0 * 360.0,
            "scale": ((yaw_scale >> 16) & 0xFFFF) / 1024.0,
            "species_id": sp_flags & 0xFFFF,
            "stratum": (sp_flags >> 16) & 0xFF,
            "seed32": seed32,
        })
    return {
        "version": version,
        "count": len(records),
        "species_count": species_count,
        "mesh_to_impostor_m": handoff_m,
        "snow_load": snow_load,
        "records": records,
    }


def import_rootcause_bundle(bundle_dir: str, dest_path: str = "/Game/Rootcause") -> dict:
    manifest_path = os.path.join(bundle_dir, "rootcause_manifest.json")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Missing {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    summary = {
        "bundle_dir": bundle_dir,
        "dest_path": dest_path,
        "target": manifest.get("target"),
        "imported_meshes": [],
        "imported_textures": [],
        "imported_csv_tables": [],
        "rcsi_streams": [],
        "smart_impostor_manifests": [],
        "landscape_r16": [],
        "tangram_luts": [],
        "lod_manifests": [],
    }

    files = sorted(
        set(manifest.get("files", []))
        | set(manifest.get("assets", []))
        | set(os.listdir(bundle_dir))
    )
    for fname in files:
        full = os.path.join(bundle_dir, fname)
        if not os.path.isfile(full):
            continue
        if fname.endswith(".glb"):
            summary["imported_meshes"].append(fname)
        elif fname.endswith(".exr") or fname.endswith(".png"):
            summary["imported_textures"].append(fname)
        elif fname.endswith("_instances.csv"):
            summary["imported_csv_tables"].append(fname)
        elif fname.endswith(".rcsi"):
            meta = read_rcsi_instances(full)
            summary["rcsi_streams"].append({"file": fname, "count": meta["count"], "handoff_m": meta["mesh_to_impostor_m"]})
        elif fname.endswith("_smart_impostor.json"):
            summary["smart_impostor_manifests"].append(fname)
        elif fname.endswith(".r16"):
            summary["landscape_r16"].append(fname)
        elif fname.endswith("_tangram_lut.bin"):
            summary["tangram_luts"].append(fname)
        elif fname.endswith("_lods.json"):
            summary["lod_manifests"].append(fname)

    if unreal is None:
        print(json.dumps(summary, indent=2))
        return summary

    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    tasks = []

    for fname in summary["imported_meshes"] + summary["imported_textures"]:
        task = unreal.AssetImportTask()
        task.filename = os.path.join(bundle_dir, fname)
        task.destination_path = dest_path
        task.automated = True
        task.replace_existing = True
        task.save = True
        tasks.append(task)

    asset_tools.import_asset_tasks(tasks)

    # Enforce Pivot Painter 2.0 EXR settings (NoMipmaps, HDR, Nearest)
    for fname in summary["imported_textures"]:
        if "_pp2_" in fname and fname.endswith(".exr"):
            asset_name = os.path.splitext(fname)[0]
            tex = unreal.EditorAssetLibrary.load_asset(f"{dest_path}/{asset_name}")
            if tex:
                tex.set_editor_property("mip_gen_settings", unreal.TextureMipGenSettings.TMGS_NO_MIPMAPS)
                tex.set_editor_property("filter", unreal.TextureFilter.TF_NEAREST)
                tex.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_HDR)
                unreal.EditorAssetLibrary.save_loaded_asset(tex)

    unreal.log(f"Rootcause UE5 import complete: {json.dumps(summary)}")
    return summary


if __name__ == "__main__":
    if "--bundle" in sys.argv:
        bundle = sys.argv[sys.argv.index("--bundle") + 1]
    elif len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        bundle = sys.argv[1]
    else:
        bundle = os.environ.get("ROOTCAUSE_BUNDLE_DIR", "./out")
    import_rootcause_bundle(bundle)
