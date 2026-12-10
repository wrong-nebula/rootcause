// Rootcause — Godot 4 Physical Sky & Multi-Layer Volumetric Cloud Shader (Hillaire 2020)
// Drop-in `shader_type sky` driven 1:1 by `*_sky.json` exported from `rootcause-atmo`.
//
// Features:
//   - Curved-Earth Rayleigh + Cornette-Shanks Mie + Chappuis Ozone tent absorption (km units)
//   - Multi-scattering approximation + Earth shadow for accurate blue zenith & twilight glow
//   - 3 volumetric cloud layers (low cumulus/stratocumulus, mid altocumulus, high cirrus)
//     with dual-lobe Henyey-Greenstein phase, Wrenninge multi-octave scattering & wind drift
//   - Solar disk + camera aureole glare scaled by cloud visibility

shader_type sky;
render_mode use_half_res_pass;

// Sun & Camera
uniform vec3 sun_direction = vec3(0.42, 0.55, -0.72); // Y-up unit vector toward sun
uniform float sun_angular_radius = 0.004675;
uniform float sun_visibility = 1.0;
uniform float exposure = 4.6;
uniform float time_offset_s = 0.0;

// Hillaire 2020 Atmosphere (kilometres)
uniform float bottom_radius_km = 6360.0;
uniform float atmosphere_height_km = 100.0;
uniform float view_altitude_km = 0.2;
uniform vec3 ground_albedo = vec3(0.3, 0.3, 0.3);
uniform vec3 rayleigh_scattering = vec3(0.005802, 0.013558, 0.0331);
uniform float rayleigh_scale_height_km = 8.0;
uniform float mie_scattering = 0.003996;
uniform float mie_absorption = 0.000444;
uniform float mie_scale_height_km = 1.2;
uniform float mie_anisotropy = 0.8;
uniform vec3 ozone_absorption = vec3(0.0026, 0.001881, 0.00012);
uniform float ozone_center_km = 25.0;
uniform float ozone_width_km = 30.0;
uniform float multi_scattering_factor = 1.0;

// Multi-layer Volumetric Clouds
uniform float low_cloud_cover = 0.30;
uniform float low_cloud_base_km = 2.1;
uniform float low_cloud_thick_km = 1.4;
uniform float low_cloud_sigma_t = 32.0;
uniform float low_cloud_wind_mps = 9.0;
uniform float low_cloud_is_cumulus = 1.0;

uniform float mid_cloud_cover = 0.20;
uniform float mid_cloud_base_km = 4.2;
uniform float mid_cloud_thick_km = 0.45;
uniform float mid_cloud_wind_mps = 16.0;

uniform float high_cloud_cover = 0.35;
uniform float high_cloud_base_km = 8.5;
uniform float high_cloud_wind_mps = 32.0;

uniform vec2 wind_dir_xz = vec2(0.342, -0.940); // Y-up horizontal wind direction
uniform float cloud_g_forward = 0.8;
uniform float cloud_g_back = -0.3;
uniform float cloud_lobe_blend = 0.7;

const float PI_VAL = 3.14159265359;

vec2 ray_sphere(vec3 ro, vec3 rd, float radius) {
	float b = dot(ro, rd);
	float c = dot(ro, ro) - radius * radius;
	float disc = b * b - c;
	if (disc < 0.0) {
		return vec2(-1.0, -1.0);
	}
	float s = sqrt(disc);
	return vec2(-b - s, -b + s);
}

float phase_rayleigh(float cos_t) {
	return (3.0 / (16.0 * PI_VAL)) * (1.0 + cos_t * cos_t);
}

float phase_mie(float cos_t, float g) {
	float g2 = g * g;
	float k = (3.0 / (8.0 * PI_VAL)) * (1.0 - g2) / (2.0 + g2);
	return k * (1.0 + cos_t * cos_t) / pow(max(1.0 + g2 - 2.0 * g * cos_t, 1e-5), 1.5);
}

float phase_hg(float cos_t, float g) {
	float g2 = g * g;
	return (1.0 - g2) / (4.0 * PI_VAL * pow(max(1.0 + g2 - 2.0 * g * cos_t, 1e-5), 1.5));
}

void sample_medium(float h_km, out vec3 scat_r, out float scat_m, out vec3 ext) {
	float h = max(h_km, 0.0);
	float rd = exp(-h / max(rayleigh_scale_height_km, 0.1));
	float md = exp(-h / max(mie_scale_height_km, 0.1));
	float half_w = max(ozone_width_km * 0.5, 0.5);
	float od = max(0.0, 1.0 - abs(h - ozone_center_km) / half_w);
	scat_r = rayleigh_scattering * rd;
	scat_m = mie_scattering * md;
	ext = scat_r + vec3((mie_scattering + mie_absorption) * md) + ozone_absorption * od;
}

vec3 optical_transmittance(vec3 ro, vec3 rd) {
	float top_r = bottom_radius_km + atmosphere_height_km;
	vec2 hit_ground = ray_sphere(ro, rd, bottom_radius_km);
	if (hit_ground.x > 0.0) {
		return vec3(0.0);
	}
	vec2 hit_top = ray_sphere(ro, rd, top_r);
	float t_max = max(hit_top.y, 0.0);
	const int STEPS = 8;
	float dt = t_max / float(STEPS);
	vec3 tau = vec3(0.0);
	for (int i = 0; i < STEPS; i++) {
		vec3 p = ro + rd * ((float(i) + 0.5) * dt);
		float h = length(p) - bottom_radius_km;
		vec3 sr; float sm; vec3 ex;
		sample_medium(h, sr, sm, ex);
		tau += ex * dt;
	}
	return exp(-tau);
}

float hash21(vec2 p) {
	p = fract(p * vec2(123.34, 456.21));
	p += dot(p, p + 45.32);
	return fract(p.x * p.y);
}

float vnoise2(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	vec2 u = f * f * (3.0 - 2.0 * f);
	return mix(
		mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
		mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
		u.y
	);
}

float fbm2(vec2 p) {
	float s = 0.0;
	float a = 0.5;
	for (int i = 0; i < 4; i++) {
		s += a * vnoise2(p);
		p = p * 2.04 + vec2(7.3, -4.1);
		a *= 0.5;
	}
	return s;
}

vec2 wind_coords(vec2 xz_km, float wind_mps, float t_s) {
	vec2 w = normalize(wind_dir_xz + vec2(1e-5, 0.0));
	vec2 perp = vec2(-w.y, w.x);
	float along = dot(xz_km, w) - wind_mps * t_s * 1e-3;
	float across = dot(xz_km, perp);
	return vec2(along, across);
}

vec4 eval_cloud_layer(
	vec3 rd, vec3 sun_dir, vec3 sun_col, vec3 sky_amb, float cos_t,
	float base_km, float thick_km, float sigma_t, float cover, float wind_mps,
	float freq, float streak, float t_s
) {
	if (cover <= 0.02 || rd.y <= 0.01) {
		return vec4(0.0, 0.0, 0.0, 1.0);
	}
	float t_mid = (base_km + 0.5 * thick_km - view_altitude_km) / max(rd.y, 0.02);
	if (t_mid <= 0.0 || t_mid > 140.0) {
		return vec4(0.0, 0.0, 0.0, 1.0);
	}
	vec2 hit_xz = rd.xz * t_mid;
	vec2 uv = wind_coords(hit_xz, wind_mps, t_s);
	vec2 q = vec2(uv.x * freq / streak, uv.y * freq);
	float warp = fbm2(q * 0.65) * 0.55;
	float shape = fbm2(q + vec2(warp, -warp));
	float detail = fbm2(q * 2.8 + vec2(t_s * 0.002, 0.0));
	float thresh = mix(0.76, 0.24, clamp(cover, 0.0, 1.0));
	float dens = smoothstep(thresh, thresh + 0.24, shape * 0.78 + detail * 0.22);
	if (dens <= 0.001) {
		return vec4(0.0, 0.0, 0.0, 1.0);
	}
	float dist_fade = 1.0 - smoothstep(45.0, 130.0, t_mid);
	dens *= dist_fade;

	// Sun-side shadow sample along sun direction
	vec2 s_uv = wind_coords(hit_xz + sun_dir.xz * (thick_km / max(sun_dir.y, 0.25)) * 0.45, wind_mps, t_s);
	vec2 sq = vec2(s_uv.x * freq / streak, s_uv.y * freq);
	float s_shape = fbm2(sq + vec2(warp * 0.5, -warp * 0.5));
	float s_dens = smoothstep(thresh, thresh + 0.24, s_shape);

	float tau_view = dens * sigma_t * (thick_km / max(rd.y, 0.15)) * 0.14;
	float tau_sun = (dens * 0.4 + s_dens * 0.9) * sigma_t * thick_km * 0.12;
	float trans = exp(-tau_view);

	// Dual-lobe HG + 3-octave Wrenninge multiple scattering
	vec3 direct = vec3(0.0);
	float a_e = 1.0;
	float b_s = 1.0;
	float c_p = 1.0;
	for (int oct = 0; oct < 3; oct++) {
		float ph = mix(phase_hg(cos_t, cloud_g_back * c_p), phase_hg(cos_t, cloud_g_forward * c_p), cloud_lobe_blend);
		direct += sun_col * (b_s * ph * exp(-tau_sun * a_e));
		a_e *= 0.4;
		b_s *= 0.7;
		c_p *= 0.5;
	}
	// Powder / height-darkened underside + sky ambient fill
	float base_shade = mix(0.48, 1.0, smoothstep(0.0, 0.65, shape));
	vec3 lit = direct * 3.2 + sky_amb * (0.9 * base_shade);
	vec3 scattered = lit * (1.0 - trans);
	return vec4(scattered, trans);
}

void sky() {
	vec3 rd = normalize(EYEDIR);
	vec3 sun_dir = normalize(sun_direction);
	float t_s = TIME + time_offset_s;

	vec3 ro = vec3(0.0, bottom_radius_km + view_altitude_km, 0.0);
	float top_r = bottom_radius_km + atmosphere_height_km;
	vec2 hit_top = ray_sphere(ro, rd, top_r);
	vec2 hit_ground = ray_sphere(ro, rd, bottom_radius_km);

	bool hits_ground = hit_ground.x > 0.0;
	float t_max = hits_ground ? hit_ground.x : max(hit_top.y, 0.0);

	float cos_t = dot(rd, sun_dir);
	float ph_r = phase_rayleigh(cos_t);
	float ph_m = phase_mie(cos_t, mie_anisotropy);

	const int STEPS = 16;
	float dt = t_max / float(STEPS);
	vec3 trans = vec3(1.0);
	vec3 inscatter = vec3(0.0);
	for (int i = 0; i < STEPS; i++) {
		float t = (float(i) + 0.5) * dt;
		vec3 p = ro + rd * t;
		float h = length(p) - bottom_radius_km;
		vec3 sr; float sm; vec3 ex;
		sample_medium(h, sr, sm, ex);
		vec3 t_sun = optical_transmittance(p, sun_dir);
		vec3 ms = (sr + vec3(sm)) * (0.085 * multi_scattering_factor) * (0.35 + 0.65 * max(sun_dir.y + 0.15, 0.0));
		vec3 s_tot = (sr * ph_r + vec3(sm * ph_m)) * t_sun + ms;
		vec3 step_t = exp(-ex * dt);
		vec3 integ = (s_tot - s_tot * step_t) / max(ex, vec3(1e-6));
		inscatter += trans * integ;
		trans *= step_t;
	}

	if (hits_ground) {
		vec3 p_g = ro + rd * hit_ground.x;
		vec3 n_g = normalize(p_g);
		vec3 t_sun_g = optical_transmittance(p_g, sun_dir);
		float ndl = max(dot(n_g, sun_dir), 0.0);
		vec3 ground_rad = (ground_albedo / PI_VAL) * (t_sun_g * ndl + vec3(0.06, 0.09, 0.14) * max(sun_dir.y + 0.1, 0.02));
		inscatter += trans * ground_rad;
	}

	vec3 sun_trans = optical_transmittance(ro, sun_dir);
	vec3 sky_amb = mix(vec3(0.015, 0.025, 0.055), vec3(0.14, 0.21, 0.34), clamp(sun_dir.y * 2.5 + 0.25, 0.0, 1.0));

	// Composite clouds far-to-near: cirrus -> altocumulus -> low cumulus/stratocumulus
	if (!hits_ground && rd.y > 0.005) {
		float cloud_trans = 1.0;
		vec3 cloud_rad = vec3(0.0);

		vec4 ci = eval_cloud_layer(rd, sun_dir, sun_trans, sky_amb, cos_t, high_cloud_base_km, 0.6, 1.6, high_cloud_cover, high_cloud_wind_mps, 0.11, 3.8, t_s);
		cloud_rad = cloud_rad * ci.a + ci.rgb;
		cloud_trans *= ci.a;

		vec4 ac = eval_cloud_layer(rd, sun_dir, sun_trans, sky_amb, cos_t, mid_cloud_base_km, mid_cloud_thick_km, 14.0, mid_cloud_cover, mid_cloud_wind_mps, 0.42, 1.4, t_s);
		cloud_rad = cloud_rad * ac.a + ac.rgb;
		cloud_trans *= ac.a;

		float low_freq = mix(0.24, 0.36, low_cloud_is_cumulus);
		float low_streak = mix(1.8, 1.0, low_cloud_is_cumulus);
		vec4 lo = eval_cloud_layer(rd, sun_dir, sun_trans, sky_amb, cos_t, low_cloud_base_km, low_cloud_thick_km, low_cloud_sigma_t, low_cloud_cover, low_cloud_wind_mps, low_freq, low_streak, t_s);
		cloud_rad = cloud_rad * lo.a + lo.rgb;
		cloud_trans *= lo.a;

		// Aerial perspective blend toward horizon
		float hor_fade = smoothstep(0.0, 0.14, rd.y);
		inscatter = inscatter * mix(1.0, cloud_trans, hor_fade) + cloud_rad * hor_fade;

		// Solar disk & aureole glare
		float ang = acos(clamp(cos_t, -1.0, 1.0));
		float disk = smoothstep(sun_angular_radius * 1.15, sun_angular_radius * 0.85, ang);
		float glare = 2.0 * exp(-ang / 0.045) + 0.05 / (1.0 + (ang / 0.12) * (ang / 0.12));
		inscatter += sun_trans * (disk * 45.0 * cloud_trans + glare * 0.08 * sun_visibility);
	}

	COLOR = max(inscatter * exposure, vec3(0.0));
}
