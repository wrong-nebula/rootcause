@tool
class_name RootcauseWorldLoader
extends Node3D
## Drop-in Godot 4 Loader for Rootcause World, Physical Sky (Hillaire 2020) & Tangram 6+1 Impostor Bundles.
##
## Attach to any Node3D, point `bundle_dir` to a folder exported by:
##   rootcause eval world.rcp --out glb,impostor,world_bundle,manifest --target godot4 --out-dir res://rootcause_out
## and toggle `reload_now` in the Inspector.

@export_dir var bundle_dir: String = "res://rootcause_out"
@export var impostor_shader: Shader = null
@export var sky_shader: Shader = null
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

	# 3. Configure physical Hillaire 2020 Sky, Multi-Layer Clouds, Sun Light & Fog from `*_sky.json`
	var sky_json_path := _find_first(assets, "_sky.json")
	if sky_json_path != "" and FileAccess.file_exists(sky_json_path):
		_build_physical_sky(sky_json_path)

func _find_first(assets: Array, suffix: String) -> String:
	for a in assets:
		var s := str(a)
		if s.ends_with(suffix):
			return bundle_dir.path_join(s)
	return ""

func _vec3_from_arr(arr: Array, fallback: Vector3) -> Vector3:
	if arr.size() >= 3:
		return Vector3(float(arr[0]), float(arr[1]), float(arr[2]))
	return fallback

func _color_from_arr(arr: Array, fallback: Color) -> Color:
	if arr.size() >= 3:
		return Color(float(arr[0]), float(arr[1]), float(arr[2]), 1.0)
	return fallback

func _build_physical_sky(sky_json_path: String) -> void:
	var sky_data: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(sky_json_path))
	var sun_d: Dictionary = sky_data.get("sun", {})
	var atmo_d: Dictionary = sky_data.get("atmosphere", {})
	var clouds_d: Dictionary = sky_data.get("clouds", {})
	var fog_d: Dictionary = sky_data.get("fog", {})

	# Sun direction in Godot 4 Y-up RH: `direction_target` points toward the sun.
	var sun_dir := _vec3_from_arr(sun_d.get("direction_target", []), Vector3(0.42, 0.55, -0.72)).normalized()
	if str(sky_data.get("target", "")) != "godot4" and str(sky_data.get("target", "")) != "three_js":
		var sc := _vec3_from_arr(sun_d.get("direction_canonical", []), Vector3(0.42, 0.72, 0.55))
		sun_dir = Vector3(sc.x, sc.z, -sc.y).normalized()
	var light_dir := (-sun_dir).normalized()

	# 1. DirectionalLight3D (Sun)
	var sun_light := DirectionalLight3D.new()
	sun_light.name = "RootcauseSunLight"
	sun_light.shadow_enabled = true
	sun_light.light_angular_distance = float(sun_d.get("source_angle_deg", 0.5357))
	var sun_col_lin: Array = sun_d.get("color_linear", [1.0, 0.96, 0.90])
	var sun_elev := float(sun_d.get("elevation_deg", 30.0))
	sun_light.light_color = _color_from_arr(sun_col_lin, Color(1.0, 0.96, 0.90))
	var vis := float(sun_d.get("sun_visibility", 1.0))
	var strength := float(sun_d.get("sun_strength", 1.0))
	sun_light.light_energy = 0.0 if sun_elev < -0.5 else max(0.05, strength * (0.25 + 0.75 * vis) * 2.2)
	add_child(sun_light)
	var up_ref := Vector3.UP if abs(light_dir.y) < 0.99 else Vector3.FORWARD
	sun_light.look_at_from_position(Vector3.ZERO, light_dir, up_ref)
	if get_tree() and get_tree().edited_scene_root:
		sun_light.owner = get_tree().edited_scene_root

	# 2. WorldEnvironment + Hillaire 2020 Physical Sky Shader (with PhysicalSkyMaterial fallback)
	var sky := Sky.new()
	var sh: Shader = sky_shader
	if sh == null:
		var bundle_sh := bundle_dir.path_join("godot4_sky.gdshader")
		if ResourceLoader.exists(bundle_sh):
			sh = ResourceLoader.load(bundle_sh)
		elif ResourceLoader.exists("res://addons/rootcause/godot4_sky.gdshader"):
			sh = ResourceLoader.load("res://addons/rootcause/godot4_sky.gdshader")

	if sh != null:
		var mat := ShaderMaterial.new()
		mat.shader = sh
		mat.set_shader_parameter("sun_direction", sun_dir)
		mat.set_shader_parameter("sun_angular_radius", float(sun_d.get("angular_radius_rad", 0.004675)))
		mat.set_shader_parameter("sun_visibility", vis)
		mat.set_shader_parameter("exposure", float(sun_d.get("exposure", 4.6)))
		mat.set_shader_parameter("time_offset_s", float(sky_data.get("time_s", 0.0)))

		mat.set_shader_parameter("bottom_radius_km", float(atmo_d.get("bottom_radius_km", 6360.0)))
		mat.set_shader_parameter("atmosphere_height_km", float(atmo_d.get("atmosphere_height_km", 100.0)))
		mat.set_shader_parameter("view_altitude_km", float(atmo_d.get("view_altitude_km", 0.2)))
		mat.set_shader_parameter("ground_albedo", _vec3_from_arr(atmo_d.get("ground_albedo_rgb", []), Vector3(0.3, 0.3, 0.3)))
		mat.set_shader_parameter("rayleigh_scattering", _vec3_from_arr(atmo_d.get("rayleigh_scattering_per_km", []), Vector3(0.005802, 0.013558, 0.0331)))
		mat.set_shader_parameter("rayleigh_scale_height_km", float(atmo_d.get("rayleigh_scale_height_km", 8.0)))
		mat.set_shader_parameter("mie_scattering", float(atmo_d.get("mie_scattering_per_km", 0.003996)))
		mat.set_shader_parameter("mie_absorption", float(atmo_d.get("mie_absorption_per_km", 0.000444)))
		mat.set_shader_parameter("mie_scale_height_km", float(atmo_d.get("mie_scale_height_km", 1.2)))
		mat.set_shader_parameter("mie_anisotropy", float(atmo_d.get("mie_anisotropy", 0.8)))
		mat.set_shader_parameter("ozone_absorption", _vec3_from_arr(atmo_d.get("ozone_absorption_per_km", []), Vector3(0.0026, 0.001881, 0.00012)))
		mat.set_shader_parameter("ozone_center_km", float(atmo_d.get("ozone_center_km", 25.0)))
		mat.set_shader_parameter("ozone_width_km", float(atmo_d.get("ozone_width_km", 30.0)))
		mat.set_shader_parameter("multi_scattering_factor", float(atmo_d.get("multi_scattering_factor", 1.0)))

		var wind_dir := _vec3_from_arr(clouds_d.get("wind_direction_target", []), Vector3(0.342, 0.0, -0.940))
		mat.set_shader_parameter("wind_dir_xz", Vector2(wind_dir.x, wind_dir.z).normalized())
		mat.set_shader_parameter("cloud_g_forward", float(clouds_d.get("phase_g_forward", 0.8)))
		mat.set_shader_parameter("cloud_g_back", float(clouds_d.get("phase_g_back", -0.3)))
		mat.set_shader_parameter("cloud_lobe_blend", float(clouds_d.get("phase_lobe_blend", 0.7)))

		mat.set_shader_parameter("low_cloud_cover", float(clouds_d.get("low_cover", 0.0)))
		mat.set_shader_parameter("mid_cloud_cover", float(clouds_d.get("mid_cover", 0.0)))
		mat.set_shader_parameter("high_cloud_cover", float(clouds_d.get("high_cover", 0.0)))
		for layer in clouds_d.get("layers", []):
			var kind := str(layer.get("kind", ""))
			if kind == "cumulus" or kind == "stratocumulus":
				mat.set_shader_parameter("low_cloud_base_km", float(layer.get("base_altitude_km", 2.1)))
				mat.set_shader_parameter("low_cloud_thick_km", float(layer.get("thickness_km", 1.4)))
				mat.set_shader_parameter("low_cloud_sigma_t", float(layer.get("extinction_per_km", 32.0)))
				mat.set_shader_parameter("low_cloud_wind_mps", float(layer.get("wind_mps", 9.0)))
				mat.set_shader_parameter("low_cloud_is_cumulus", 1.0 if kind == "cumulus" else 0.0)
			elif kind == "altocumulus":
				mat.set_shader_parameter("mid_cloud_base_km", float(layer.get("base_altitude_km", 4.2)))
				mat.set_shader_parameter("mid_cloud_thick_km", float(layer.get("thickness_km", 0.45)))
				mat.set_shader_parameter("mid_cloud_wind_mps", float(layer.get("wind_mps", 16.0)))
			elif kind == "cirrus":
				mat.set_shader_parameter("high_cloud_base_km", float(layer.get("base_altitude_km", 8.5)))
				mat.set_shader_parameter("high_cloud_wind_mps", float(layer.get("wind_mps", 32.0)))
		sky.sky_material = mat
	else:
		var psm := PhysicalSkyMaterial.new()
		psm.rayleigh_coefficient = 2.0
		psm.mie_coefficient = 0.005 * float(atmo_d.get("haze", 1.0))
		psm.mie_eccentricity = float(atmo_d.get("mie_anisotropy", 0.8))
		psm.turbidity = clamp(10.0 * float(atmo_d.get("haze", 1.0)), 1.0, 100.0)
		psm.ground_color = _color_from_arr(atmo_d.get("ground_albedo_rgb", []), Color(0.3, 0.3, 0.3))
		sky.sky_material = psm

	var env := Environment.new()
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.tonemap_exposure = 1.0

	var extra_mist := float(fog_d.get("extra_mist_density_per_m", 0.0))
	var fog_density := float(fog_d.get("fog_density_per_m", 0.00042))
	env.fog_enabled = true
	env.fog_aerial_perspective = 1.0
	env.fog_density = clamp(fog_density, 0.0001, 0.05)
	env.fog_light_color = _color_from_arr(fog_d.get("fog_inscattering_srgb", []), Color(0.7, 0.78, 0.88))
	env.fog_height_density = 1.0 / max(float(fog_d.get("fog_height_m", 180.0)), 1.0)
	env.fog_sky_affect = clamp(extra_mist * 80.0, 0.0, 1.0)

	var world_env := WorldEnvironment.new()
	world_env.name = "RootcauseWorldEnvironment"
	world_env.environment = env
	add_child(world_env)
	if get_tree() and get_tree().edited_scene_root:
		world_env.owner = get_tree().edited_scene_root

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
