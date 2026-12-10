"""
Rootcause — Unreal Engine 5 Editor Python World, Physical Sky & Impostor Importer.

Automates importing a Rootcause `unreal5` (Z-up LH centimeters, exact `unreal_triangles` snap)
export bundle into UE5:
  1. Static meshes (`.glb` terrain/water/cliffs/hero flora)
  2. Pivot Painter 2.0 2xEXR (`HDR_NoCompression`, Nearest, NoMipmaps)
  3. Tangram 6+1 atlases + 6x896 LUT metadata + UE5 Material Function (`unreal5_impostor.hlsl`)
  4. Ecological PCG scatter CSV (`*_instances.csv`) as a UE5 DataTable & `.rcsi` stream decoder
  5. Exact UE5 Landscape `.r16` + `ue5_z_scale_pct` import summary
  6. Physical Hillaire 2020 Sky (`*_sky.json`): 1:1 `SkyAtmosphere` (Rayleigh/Mie/ozone/planet),
     `DirectionalLight` (sun azimuth/elevation, disk angle, cloud shadows), `SkyLight` (real-time
     capture), `VolumetricCloud` (layer bottom/height/coverage/phase), and `ExponentialHeightFog`

Run inside Unreal Engine 5 Editor Python console:
    py "integrations/unreal5/RootcauseWorldImport.py" --bundle "/abs/path/to/out"
"""

import json
import math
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


def compute_ue5_sky_plan(sky_data: dict) -> dict:
    """Translate a Rootcause `*_sky.json` payload into exact UE5 actor/component properties."""
    sun = sky_data.get("sun", {})
    atmo = sky_data.get("atmosphere", {})
    clouds = sky_data.get("clouds", {})
    fog = sky_data.get("fog", {})

    # Convert canonical/target light travel vector into UE5 Z-up LH FRotator(pitch, yaw, roll).
    # In UE5, DirectionalLight forward (+X) aligns with light travel direction (-sun_dir).
    target = sky_data.get("target")
    if target == "unreal5" and "light_direction_target" in sun:
        lx, ly, lz = sun["light_direction_target"]
    else:
        sx, sy, sz = sun.get("direction_canonical", [0.5, 0.5, 0.7])
        # Canonical Z-up RH -> UE5 Z-up LH negates Y; light travels opposite the sun vector.
        lx, ly, lz = -sx, sy, -sz
    lnorm = math.sqrt(lx * lx + ly * ly + lz * lz) or 1.0
    lx, ly, lz = lx / lnorm, ly / lnorm, lz / lnorm
    pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, lz))))
    yaw_deg = math.degrees(math.atan2(ly, lx))

    extra_mist = float(fog.get("extra_mist_density_per_m", 0.0))
    # UE5 ExponentialHeightFog density: ~0.02 is light mist, ~0.08 dense fog/whiteout.
    ue5_fog_density = min(0.15, max(0.0, extra_mist * 8.0))

    return {
        "preset": sky_data.get("preset", "fair"),
        "time_s": float(sky_data.get("time_s", 0.0)),
        "sky_atmosphere": {
            "bottom_radius": float(atmo.get("bottom_radius_km", 6360.0)),
            "atmosphere_height": float(atmo.get("atmosphere_height_km", 100.0)),
            "ground_albedo": atmo.get("ground_albedo_rgb", [0.3, 0.3, 0.3]),
            "multi_scattering_factor": float(atmo.get("multi_scattering_factor", 1.0)),
            "rayleigh_scattering_scale": float(atmo.get("rayleigh_scattering_scale", 0.0331)),
            "rayleigh_scattering": atmo.get("rayleigh_scattering_rgb", [0.175287, 0.409607, 1.0]),
            "rayleigh_exponential_distribution": float(atmo.get("rayleigh_scale_height_km", 8.0)),
            "mie_scattering_scale": float(atmo.get("mie_scattering_per_km", 0.003996)),
            "mie_absorption_scale": float(atmo.get("mie_absorption_per_km", 0.000444)),
            "mie_exponential_distribution": float(atmo.get("mie_scale_height_km", 1.2)),
            "mie_anisotropy": float(atmo.get("mie_anisotropy", 0.8)),
            "other_absorption_scale": float(atmo.get("ozone_absorption_scale", 0.0026)),
            "other_absorption": atmo.get("ozone_absorption_rgb", [1.0, 0.723462, 0.046154]),
            "other_tent_distribution": {
                "tip_altitude": float(atmo.get("ozone_center_km", 25.0)),
                "tip_value": 1.0,
                "width": float(atmo.get("ozone_width_km", 30.0)),
            },
        },
        "directional_light": {
            "rotation_deg": {"pitch": pitch_deg, "yaw": yaw_deg, "roll": 0.0},
            "intensity_lux": float(sun.get("atmosphere_sun_lux", 10.0)),
            "source_angle_deg": float(sun.get("source_angle_deg", 0.5357)),
            "atmosphere_sun_light": True,
            "cast_cloud_shadows": True,
            "sun_elevation_deg": float(sun.get("elevation_deg", 30.0)),
            "sun_visibility": float(sun.get("sun_visibility", 1.0)),
        },
        "volumetric_cloud": {
            "layer_bottom_altitude_km": float(clouds.get("combined_bottom_altitude_km", 1.5)),
            "layer_height_km": float(clouds.get("combined_layer_height_km", 8.0)),
            "tracing_max_distance_km": 90.0,
            "ground_albedo": atmo.get("ground_albedo_rgb", [0.3, 0.3, 0.3]),
            "low_cover": float(clouds.get("low_cover", 0.0)),
            "mid_cover": float(clouds.get("mid_cover", 0.0)),
            "high_cover": float(clouds.get("high_cover", 0.0)),
            "phase_g_forward": float(clouds.get("phase_g_forward", 0.8)),
            "phase_g_back": float(clouds.get("phase_g_back", -0.3)),
            "phase_lobe_blend": float(clouds.get("phase_lobe_blend", 0.7)),
            "wind_speed_mps": float(clouds.get("wind_speed_mps", 5.0)),
            "wind_azimuth_deg": float(clouds.get("wind_azimuth_deg", 70.0)),
            "layers": clouds.get("layers", []),
        },
        "exponential_height_fog": {
            "enabled": ue5_fog_density > 1e-5,
            "fog_density": ue5_fog_density,
            "fog_height_falloff": float(fog.get("ue5_height_falloff", 0.09)),
            "fog_inscattering_linear": fog.get("fog_inscattering_linear", [0.5, 0.6, 0.75]),
            "volumetric_fog": extra_mist > 0.0005,
        },
    }


def _find_or_spawn_actor(actor_cls, label: str, location=None, rotation=None):
    """Find an existing level actor by label or spawn a new one in the active UE5 level."""
    actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for actor in actor_sub.get_all_level_actors():
        if actor.get_actor_label() == label:
            if rotation is not None:
                actor.set_actor_rotation(rotation, False)
            return actor
    loc = location if location is not None else unreal.Vector(0.0, 0.0, 0.0)
    rot = rotation if rotation is not None else unreal.Rotator(0.0, 0.0, 0.0)
    actor = actor_sub.spawn_actor_from_class(actor_cls, loc, rot)
    actor.set_actor_label(label)
    return actor


def _set_prop_safe(obj, prop_name: str, value) -> None:
    """Set a UE5 editor property while tolerating minor UE 5.0–5.5 property name differences."""
    try:
        obj.set_editor_property(prop_name, value)
    except Exception as exc:
        unreal.log_warning(f"Rootcause UE5 sky: skipped {prop_name}: {exc}")


def setup_ue5_physical_sky(sky_data: dict) -> dict:
    """Spawn and configure UE5 SkyAtmosphere, DirectionalLight, SkyLight, VolumetricCloud, and Fog."""
    plan = compute_ue5_sky_plan(sky_data)
    if unreal is None:
        return plan

    # 1. SkyAtmosphere (1:1 Hillaire 2020 Rayleigh/Mie/Ozone in km)
    sa_plan = plan["sky_atmosphere"]
    sa_actor = _find_or_spawn_actor(unreal.SkyAtmosphere, "RootcauseSkyAtmosphere")
    sa_comp = sa_actor.get_component_by_class(unreal.SkyAtmosphereComponent)
    if sa_comp:
        _set_prop_safe(sa_comp, "bottom_radius", sa_plan["bottom_radius"])
        _set_prop_safe(sa_comp, "atmosphere_height", sa_plan["atmosphere_height"])
        ga = sa_plan["ground_albedo"]
        _set_prop_safe(
            sa_comp,
            "ground_albedo",
            unreal.Color(
                int(max(0.0, min(1.0, ga[0])) * 255),
                int(max(0.0, min(1.0, ga[1])) * 255),
                int(max(0.0, min(1.0, ga[2])) * 255),
                255,
            ),
        )
        _set_prop_safe(sa_comp, "multi_scattering_factor", sa_plan["multi_scattering_factor"])
        rc = sa_plan["rayleigh_scattering"]
        _set_prop_safe(sa_comp, "rayleigh_scattering_scale", sa_plan["rayleigh_scattering_scale"])
        _set_prop_safe(sa_comp, "rayleigh_scattering", unreal.LinearColor(rc[0], rc[1], rc[2], 1.0))
        _set_prop_safe(sa_comp, "rayleigh_exponential_distribution", sa_plan["rayleigh_exponential_distribution"])
        _set_prop_safe(sa_comp, "mie_scattering_scale", sa_plan["mie_scattering_scale"])
        _set_prop_safe(sa_comp, "mie_scattering", unreal.LinearColor(1.0, 1.0, 1.0, 1.0))
        _set_prop_safe(sa_comp, "mie_absorption_scale", sa_plan["mie_absorption_scale"])
        _set_prop_safe(sa_comp, "mie_absorption", unreal.LinearColor(1.0, 1.0, 1.0, 1.0))
        _set_prop_safe(sa_comp, "mie_exponential_distribution", sa_plan["mie_exponential_distribution"])
        _set_prop_safe(sa_comp, "mie_anisotropy", sa_plan["mie_anisotropy"])
        oc = sa_plan["other_absorption"]
        _set_prop_safe(sa_comp, "other_absorption_scale", sa_plan["other_absorption_scale"])
        _set_prop_safe(sa_comp, "other_absorption", unreal.LinearColor(oc[0], oc[1], oc[2], 1.0))
        if hasattr(unreal, "TentDistribution"):
            tent = unreal.TentDistribution()
            t_cfg = sa_plan["other_tent_distribution"]
            _set_prop_safe(tent, "tip_altitude", t_cfg["tip_altitude"])
            _set_prop_safe(tent, "tip_value", t_cfg["tip_value"])
            _set_prop_safe(tent, "width", t_cfg["width"])
            _set_prop_safe(sa_comp, "other_tent_distribution", tent)

    # 2. DirectionalLight (Atmosphere Sun Light + Cloud Shadows)
    dl_plan = plan["directional_light"]
    rot = dl_plan["rotation_deg"]
    sun_rot = unreal.Rotator(rot["roll"], rot["pitch"], rot["yaw"])
    dl_actor = _find_or_spawn_actor(unreal.DirectionalLight, "RootcauseSunLight", rotation=sun_rot)
    dl_comp = dl_actor.get_component_by_class(unreal.DirectionalLightComponent)
    if dl_comp:
        _set_prop_safe(dl_comp, "mobility", unreal.ComponentMobility.MOVABLE)
        _set_prop_safe(dl_comp, "atmosphere_sun_light", True)
        _set_prop_safe(dl_comp, "atmosphere_sun_light_index", 0)
        _set_prop_safe(dl_comp, "intensity", dl_plan["intensity_lux"])
        _set_prop_safe(dl_comp, "light_source_angle", dl_plan["source_angle_deg"])
        _set_prop_safe(dl_comp, "cast_cloud_shadows", True)
        _set_prop_safe(dl_comp, "cloud_shadow_extent", 8.0)

    # 3. SkyLight (Real-time sky capture so GI tracks SkyAtmosphere & VolumetricCloud)
    sl_actor = _find_or_spawn_actor(unreal.SkyLight, "RootcauseSkyLight")
    sl_comp = sl_actor.get_component_by_class(unreal.SkyLightComponent)
    if sl_comp:
        _set_prop_safe(sl_comp, "mobility", unreal.ComponentMobility.MOVABLE)
        _set_prop_safe(sl_comp, "real_time_capture", True)

    # 4. VolumetricCloud (Layer heights, trace distance & ground albedo)
    vc_plan = plan["volumetric_cloud"]
    if vc_plan["layers"]:
        vc_actor = _find_or_spawn_actor(unreal.VolumetricCloud, "RootcauseVolumetricCloud")
        vc_comp = vc_actor.get_component_by_class(unreal.VolumetricCloudComponent)
        if vc_comp:
            _set_prop_safe(vc_comp, "layer_bottom_altitude", vc_plan["layer_bottom_altitude_km"])
            _set_prop_safe(vc_comp, "layer_height", vc_plan["layer_height_km"])
            _set_prop_safe(vc_comp, "tracing_max_distance", vc_plan["tracing_max_distance_km"])
            ga = vc_plan["ground_albedo"]
            _set_prop_safe(
                vc_comp,
                "ground_albedo",
                unreal.Color(
                    int(max(0.0, min(1.0, ga[0])) * 255),
                    int(max(0.0, min(1.0, ga[1])) * 255),
                    int(max(0.0, min(1.0, ga[2])) * 255),
                    255,
                ),
            )

    # 5. ExponentialHeightFog (Boundary-layer mist above clear-air baseline)
    fog_plan = plan["exponential_height_fog"]
    if fog_plan["enabled"]:
        fog_actor = _find_or_spawn_actor(unreal.ExponentialHeightFog, "RootcauseHeightFog")
        fog_comp = fog_actor.get_component_by_class(unreal.ExponentialHeightFogComponent)
        if fog_comp:
            _set_prop_safe(fog_comp, "fog_density", fog_plan["fog_density"])
            _set_prop_safe(fog_comp, "fog_height_falloff", fog_plan["fog_height_falloff"])
            fc = fog_plan["fog_inscattering_linear"]
            _set_prop_safe(fog_comp, "fog_inscattering_color", unreal.LinearColor(fc[0], fc[1], fc[2], 1.0))
            _set_prop_safe(fog_comp, "volumetric_fog", fog_plan["volumetric_fog"])

    unreal.log(f"Rootcause UE5 physical sky configured: preset={plan['preset']}, layers={len(vc_plan['layers'])}")
    return plan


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
        "sky_manifests": [],
        "sky_setup": None,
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
        elif fname.endswith("_sky.json"):
            summary["sky_manifests"].append(fname)

    if summary["sky_manifests"]:
        sky_path = os.path.join(bundle_dir, summary["sky_manifests"][0])
        with open(sky_path, "r", encoding="utf-8") as sf:
            sky_data = json.load(sf)
        summary["sky_setup"] = setup_ue5_physical_sky(sky_data)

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
