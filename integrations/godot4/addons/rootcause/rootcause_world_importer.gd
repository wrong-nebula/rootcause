@tool
class_name RootcauseWorldLoader
extends Node3D
## Drop-in Godot 4 Loader for Rootcause World & Tangram 6+1 Impostor Bundles.
##
## Attach to any Node3D, point `bundle_dir` to a folder exported by:
##   rootcause eval world.rcp --out glb,impostor,world_bundle,manifest --target godot4 --out-dir res://rootcause_out
## and toggle `reload_now` in the Inspector.

@export_dir var bundle_dir: String = "res://rootcause_out"
@export var impostor_shader: Shader = null
@export var use_tangram6: bool = true
@export var reload_now: bool = false:
	set(v):
		if v:
			load_bundle()

func load_bundle() -> void:
	for child in get_children():
		child.queue_free()

	var manifest_path := bundle_dir.path_join("rootcause_manifest.json")
	if not FileAccess.file_exists(manifest_path):
		push_error("RootcauseWorldLoader: missing %s" % manifest_path)
		return

	var manifest: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(manifest_path))
	var assets: Array = manifest.get("assets", [])

	# 1. Load terrain, water, and cliff GLB scenes directly
	for file_name in assets:
		var f := str(file_name)
		if f.ends_with(".glb") and not f.ends_with("_imp_proxy.glb"):
			var scene_res := ResourceLoader.load(bundle_dir.path_join(f))
			if scene_res is PackedScene:
				var inst := scene_res.instantiate()
				inst.name = f.get_basename()
				add_child(inst)
				if get_tree() and get_tree().edited_scene_root:
					inst.owner = get_tree().edited_scene_root

	# 2. Load ecological scatter + Tangram 6+1 / SmartImposter MultiMeshInstance3D (prefers compact 32B .rcsi!)
	var imp_json_path := _find_first(assets, ".impostor.json")
	var rcsi_path := _find_first(assets, ".rcsi")
	var inst_json_path := _find_first(assets, "_instances.json")
	if imp_json_path != "" and (rcsi_path != "" or inst_json_path != ""):
		_build_tangram_multimesh(imp_json_path, rcsi_path, inst_json_path)

func _find_first(assets: Array, suffix: String) -> String:
	for a in assets:
		var s := str(a)
		if s.ends_with(suffix):
			return bundle_dir.path_join(s)
	return ""

## Parse compact 32-byte/instance Rootcause Streaming Instance (`.rcsi`) binary into Godot Y-up transforms.
func parse_rcsi_instances(rcsi_path: String) -> Array:
	var out: Array = []
	var bytes := FileAccess.get_file_as_bytes(rcsi_path)
	if bytes.size() < 32 or bytes.slice(0, 4).get_string_from_ascii() != "RCSI":
		return out
	var spb := StreamPeerBuffer.new()
	spb.data_array = bytes
	spb.big_endian = false
	spb.seek(8)
	var count := spb.get_u32()
	spb.seek(32)
	for _i in range(count):
		if spb.get_position() + 32 > bytes.size():
			break
		var x := spb.get_float()
		var y := spb.get_float()
		var z := spb.get_float()
		var yaw_scale := spb.get_u32()
		var sp_flags := spb.get_u32()
		var _tint_snow_ao := spb.get_u32()
		var _size_packed := spb.get_u32()
		var _seed32 := spb.get_u32()
		var yaw_deg := float(yaw_scale & 0xFFFF) / 65535.0 * 360.0
		var sc := float((yaw_scale >> 16) & 0xFFFF) / 1024.0
		var stratum := (sp_flags >> 16) & 0xFF
		# Convert canonical Z-up meters -> Godot 4 Y-up RH: (x, z, -y)
		out.append({"position_m": [x, z, -y], "yaw_deg": yaw_deg, "scale": max(0.1, sc), "stratum": stratum})
	return out

func _build_tangram_multimesh(imp_json_path: String, rcsi_path: String, inst_json_path: String) -> void:
	var kit: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(imp_json_path))
	var instances: Array = []
	if rcsi_path != "" and FileAccess.file_exists(rcsi_path):
		instances = parse_rcsi_instances(rcsi_path)
	elif inst_json_path != "" and FileAccess.file_exists(inst_json_path):
		var eco: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(inst_json_path))
		instances = eco.get("instances", [])
	if instances.is_empty():
		return

	# Build 12-vertex / 6-triangle Tangram 6 mesh carrying UV2 = (band, corner)
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for band in range(3):
		var corners := [Vector2(0, 0), Vector2(1, 0), Vector2(1, 1), Vector2(0, 1)]
		var idxs := [0, 1, 2, 0, 2, 3]
		for ci in idxs:
			st.set_uv(corners[ci])
			st.set_uv2(Vector2(float(band), float(ci)))
			st.set_normal(Vector3(0, 0, 1))
			st.add_vertex(Vector3(corners[ci].x - 0.5, corners[ci].y - 0.5, 0.0))
	var mesh := st.commit()

	# Load 6x896 RGBA8 Tangram LUT binary (21,504 bytes)
	var lut_bytes := FileAccess.get_file_as_bytes(bundle_dir.path_join(str(kit.get("tangram_lut_bin", ""))))
	var lut_img := Image.create_from_data(6, 896, false, Image.FORMAT_RGBA8, lut_bytes)
	var lut_tex := ImageTexture.create_from_image(lut_img)

	var mat := ShaderMaterial.new()
	mat.shader = impostor_shader if impostor_shader else ResourceLoader.load(bundle_dir.path_join(str(kit.get("shader_file", "godot4_impostor.gdshader"))))
	var tex_info: Dictionary = kit.get("textures", {})
	mat.set_shader_parameter("albedo_atlas", ResourceLoader.load(bundle_dir.path_join(str(tex_info.get("albedo_coverage", "")))))
	mat.set_shader_parameter("normal_atlas", ResourceLoader.load(bundle_dir.path_join(str(tex_info.get("normal_spread", "")))))
	mat.set_shader_parameter("depth_vis_atlas", ResourceLoader.load(bundle_dir.path_join(str(tex_info.get("depth_skyvis", "")))))
	mat.set_shader_parameter("tangram_lut", lut_tex)
	mat.set_shader_parameter("use_tangram6", use_tangram6)
	mat.set_shader_parameter("grid_side", float(kit.get("grid_side", 8)))
	mat.set_shader_parameter("bounds_radius", float(kit.get("bounds_radius", 7.0)))
	var crop: Array = kit.get("crop_aspect", [0.8, 1.0])
	mat.set_shader_parameter("crop_aspect", Vector2(float(crop[0]), float(crop[1])))
	mesh.surface_set_material(0, mat)

	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = mesh
	mm.instance_count = instances.size()

	var radius := float(kit.get("bounds_radius", 7.0))
	for i in range(instances.size()):
		var item: Dictionary = instances[i]
		var p: Array = item.get("position_m", [0.0, 0.0, 0.0])
		var sc := float(item.get("scale", 1.0))
		var yaw := deg_to_rad(float(item.get("yaw_deg", 0.0)))
		var basis := Basis(Vector3.UP, yaw).scaled(Vector3.ONE * sc)
		var origin := Vector3(float(p[0]), float(p[1]) + radius * sc * 0.72, float(p[2]))
		mm.set_instance_transform(i, Transform3D(basis, origin))

	var mmi := MultiMeshInstance3D.new()
	mmi.name = "RootcauseTangramForest"
	mmi.multimesh = mm
	add_child(mmi)
	if get_tree() and get_tree().edited_scene_root:
		mmi.owner = get_tree().edited_scene_root
