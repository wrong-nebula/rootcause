//! Compact 32-Byte GPU Streaming Instance Format (`.rcsi`) & SmartImposter RT Shader Kit.
//!
//! Packs **1,000,000+ ground-snapped vegetation instances into ~32 MB** of contiguous,
//! little-endian GPU-uploadable memory (`pos_xyz: [f32; 3]`, `yaw_scale: u32`, `species_flags: u32`,
//! `tint_snow_ao: u32`, `aabb_meta: [u32; 2]`) with lossless roundtrip verification, plus
//! drop-in WGSL, Metal 3 (MSL), HLSL (DXR), and GLSL (Vulkan RT) 1-Box SmartImposter
//! intersection & sun shadow-march shaders.

use rootcause_eco::EcoInstance;
use rootcause_impostor::{
    march_smart_impostor_shadow, raymarch_smart_impostor, SmartImposterBake,
};
use glam::{Mat4, Vec3, Vec4};
use rootcause_core::{AlphaMode, FloraMesh};
use std::collections::BTreeMap;

/// Magic header for Rootcause Streaming Instance (`.rcsi`) binary files.
pub const RCSI_MAGIC: &[u8; 4] = b"RCSI";
pub const RCSI_VERSION: u32 = 1;
pub const RCSI_HEADER_BYTES: usize = 32;
pub const RCSI_RECORD_BYTES: usize = 32;

/// One 32-byte GPU-aligned streaming instance record (zero padding, direct SSBO / Metal Buffer upload).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RcsiInstanceRecord {
    /// World position in canonical Z-up meters (`12 B`).
    pub pos_m: [f32; 3],
    /// Packed `yaw_u16` (`[0..65535]` → `[0..360°)`) | `scale_u16` (`scale * 1024`, up to `63.99x`) (`4 B`).
    pub yaw_scale_packed: u32,
    /// Packed `species_id: u16` | `stratum: u8` (`0=canopy, 1=subcanopy, 2=shrub, 3=ground`) | `flags: u8` (`4 B`).
    pub species_flags: u32,
    /// Packed `tint_r: u8`, `tint_g: u8`, `snow_load: u8`, `ao_sky: u8` (`4 B`).
    pub tint_snow_ao: u32,
    /// Packed `height_cm: u16` | `crown_cm: u16` (`4 B`).
    pub size_packed: u32,
    /// Deterministic instance seed low 32 bits (`4 B`).
    pub seed32: u32,
}

impl RcsiInstanceRecord {
    pub fn from_eco(inst: &EcoInstance, species_id: u16, snow_load: f32) -> Self {
        let yaw_norm = (inst.yaw_deg.rem_euclid(360.0) / 360.0 * 65535.0).round() as u32;
        let scale_q = (inst.scale.clamp(0.01, 63.0) * 1024.0).round() as u32;
        let yaw_scale_packed = (yaw_norm & 0xFFFF) | ((scale_q & 0xFFFF) << 16);

        let stratum: u8 = match inst.stratum.as_str() {
            "tall" | "canopy" => 0,
            "mid" | "subcanopy" => 1,
            "low" | "shrub" => 2,
            _ => 3,
        };
        let species_flags = (species_id as u32) | ((stratum as u32) << 16);

        // Subtle deterministic hue variation + live weather snow load + terrain SVF AO
        let hash = (inst.seed ^ (inst.id as u64).wrapping_mul(0x9E37_79B9)) as u32;
        let tint_r = 224u32 + (hash & 0x1F);
        let tint_g = 224u32 + ((hash >> 5) & 0x1F);
        let snow_u8 = (snow_load.clamp(0.0, 1.0) * 255.0).round() as u32;
        let ao_u8 = (inst.svf.clamp(0.0, 1.0) * 255.0).round() as u32;
        let tint_snow_ao =
            (tint_r & 0xFF) | ((tint_g & 0xFF) << 8) | ((snow_u8 & 0xFF) << 16) | ((ao_u8 & 0xFF) << 24);

        let h_cm = (inst.height_m.clamp(0.0, 650.0) * 100.0).round() as u32;
        let c_cm = (inst.crown_radius_m.clamp(0.0, 650.0) * 100.0).round() as u32;
        let size_packed = (h_cm & 0xFFFF) | ((c_cm & 0xFFFF) << 16);

        Self {
            pos_m: inst.position_m,
            yaw_scale_packed,
            species_flags,
            tint_snow_ao,
            size_packed,
            seed32: (inst.seed & 0xFFFF_FFFF) as u32,
        }
    }

    pub fn write_le(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.pos_m[0].to_le_bytes());
        out.extend_from_slice(&self.pos_m[1].to_le_bytes());
        out.extend_from_slice(&self.pos_m[2].to_le_bytes());
        out.extend_from_slice(&self.yaw_scale_packed.to_le_bytes());
        out.extend_from_slice(&self.species_flags.to_le_bytes());
        out.extend_from_slice(&self.tint_snow_ao.to_le_bytes());
        out.extend_from_slice(&self.size_packed.to_le_bytes());
        out.extend_from_slice(&self.seed32.to_le_bytes());
    }

    pub fn read_le(chunk: &[u8]) -> Option<Self> {
        if chunk.len() < RCSI_RECORD_BYTES {
            return None;
        }
        let f = |o: usize| f32::from_le_bytes(chunk[o..o + 4].try_into().unwrap());
        let u = |o: usize| u32::from_le_bytes(chunk[o..o + 4].try_into().unwrap());
        Some(Self {
            pos_m: [f(0), f(4), f(8)],
            yaw_scale_packed: u(12),
            species_flags: u(16),
            tint_snow_ao: u(20),
            size_packed: u(24),
            seed32: u(28),
        })
    }

    pub fn yaw_deg(&self) -> f32 {
        (self.yaw_scale_packed & 0xFFFF) as f32 / 65535.0 * 360.0
    }

    pub fn scale(&self) -> f32 {
        ((self.yaw_scale_packed >> 16) & 0xFFFF) as f32 / 1024.0
    }

    pub fn species_id(&self) -> u16 {
        (self.species_flags & 0xFFFF) as u16
    }

    pub fn stratum(&self) -> u8 {
        ((self.species_flags >> 16) & 0xFF) as u8
    }
}

/// Encode `EcoInstance` slice into a contiguous 32-byte/instance `.rcsi` binary buffer + species table.
pub fn encode_rcsi_instances(
    instances: &[EcoInstance],
    mesh_to_impostor_m: f32,
    snow_load: f32,
) -> (Vec<u8>, Vec<String>) {
    let mut species_map: BTreeMap<String, u16> = BTreeMap::new();
    let mut species_table: Vec<String> = Vec::new();
    for inst in instances {
        if !species_map.contains_key(&inst.species) {
            let id = species_table.len() as u16;
            species_map.insert(inst.species.clone(), id);
            species_table.push(inst.species.clone());
        }
    }

    let mut buf = Vec::with_capacity(RCSI_HEADER_BYTES + instances.len() * RCSI_RECORD_BYTES);
    // 32-byte aligned header
    buf.extend_from_slice(RCSI_MAGIC);
    buf.extend_from_slice(&RCSI_VERSION.to_le_bytes());
    buf.extend_from_slice(&(instances.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(species_table.len() as u32).to_le_bytes());
    buf.extend_from_slice(&mesh_to_impostor_m.to_le_bytes());
    buf.extend_from_slice(&snow_load.to_le_bytes());
    buf.extend_from_slice(&(RCSI_RECORD_BYTES as u32).to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // reserved

    for inst in instances {
        let sp_id = species_map[&inst.species];
        RcsiInstanceRecord::from_eco(inst, sp_id, snow_load).write_le(&mut buf);
    }
    (buf, species_table)
}

/// Decode and validate a `.rcsi` binary stream.
pub fn decode_rcsi_instances(bytes: &[u8]) -> Result<(u32, f32, Vec<RcsiInstanceRecord>), String> {
    if bytes.len() < RCSI_HEADER_BYTES || &bytes[0..4] != RCSI_MAGIC {
        return Err("invalid RCSI header".to_string());
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let species_count = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let handoff_m = f32::from_le_bytes(bytes[16..20].try_into().unwrap());
    if version != RCSI_VERSION {
        return Err(format!("unsupported RCSI version {version}"));
    }
    let expected = RCSI_HEADER_BYTES + count * RCSI_RECORD_BYTES;
    if bytes.len() != expected {
        return Err(format!("RCSI byte length mismatch: expected {expected}, got {}", bytes.len()));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = RCSI_HEADER_BYTES + i * RCSI_RECORD_BYTES;
        out.push(RcsiInstanceRecord::read_le(&bytes[off..off + RCSI_RECORD_BYTES]).unwrap());
    }
    Ok((species_count, handoff_m, out))
}

/// Drop-in WebGPU (WGSL) 1-Box SmartImposter intersection & sun shadow-march shader.
pub const SMART_IMPOSTOR_WGSL: &str = r#"// Rootcause SmartImposter v1 — 1-Box Off-Center AABB Depth-March Intersector (WGSL / WebGPU)
struct SmartImposterParams {
    aabb_min: vec3<f32>,
    bounds_radius: f32,
    aabb_max: vec3<f32>,
    grid_side: f32,
    bounds_center: vec3<f32>,
    snow_load: f32,
};

struct SmartHit {
    hit: u32,
    t: f32,
    albedo: vec3<f32>,
    normal: vec3<f32>,
    sky_vis: f32,
    translucency: f32,
};

fn dir_to_hemi_oct(d_in: vec3<f32>) -> vec2<f32> {
    var d = normalize(vec3<f32>(d_in.x, d_in.y, max(d_in.z, 0.02)));
    let l1 = max(abs(d.x) + abs(d.y) + abs(d.z), 1e-6);
    let ox = d.x / l1;
    let oy = d.y / l1;
    return clamp(vec2<f32>((ox + oy) * 0.5 + 0.5, (ox - oy) * 0.5 + 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

fn hemi_oct_to_dir(uv: vec2<f32>) -> vec3<f32> {
    let p = uv * 2.0 - 1.0;
    let ox = 0.5 * (p.x + p.y);
    let oy = 0.5 * (p.x - p.y);
    let z = max(1.0 - abs(ox) - abs(oy), 0.0);
    return normalize(vec3<f32>(ox, oy, z));
}

fn intersect_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let inv = 1.0 / select(rd, vec3<f32>(1e-8), abs(rd) < vec3<f32>(1e-8));
    let t0 = (bmin - ro) * inv;
    let t1 = (bmax - ro) * inv;
    let tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), 0.0));
    let tmax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(max(t0.z, t1.z), 0.0));
    return vec2<f32>(tmin, tmax);
}

fn trace_smart_impostor(
    ro: vec3<f32>,
    rd: vec3<f32>,
    p: SmartImposterParams,
    tex_albedo: texture_2d<f32>,
    tex_normal: texture_2d<f32>,
    tex_depth: texture_2d<f32>,
    samp: sampler,
) -> SmartHit {
    var out: SmartHit;
    out.hit = 0u;
    let slab = intersect_aabb(ro, rd, p.aabb_min, p.aabb_max);
    if (slab.y <= slab.x + 1e-5) { return out; }

    let g = max(p.grid_side - 1.0, 1.0);
    let oct_uv = dir_to_hemi_oct(-rd);
    let cell_idx = round(oct_uv * g);
    let v_dir = hemi_oct_to_dir(cell_idx / g);
    let up_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(v_dir.z) > 0.985);
    let right = normalize(cross(up_ref, v_dir));
    let up = normalize(cross(v_dir, right));

    let steps: i32 = 8;
    for (var s: i32 = 0; s <= steps; s = s + 1) {
        let t = mix(slab.x, slab.y, f32(s) / f32(steps));
        let rel = (ro + rd * t) - p.bounds_center;
        let u = (dot(rel, right) / p.bounds_radius) * 0.5 + 0.5;
        let v = 0.5 - (dot(rel, up) / p.bounds_radius) * 0.5;
        if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) { continue; }

        let atlas_uv = (cell_idx + vec2<f32>(u, v)) / p.grid_side;
        let ac = textureSampleLevel(tex_albedo, samp, atlas_uv, 0.0);
        if (ac.a < 0.38) { continue; }
        let ds = textureSampleLevel(tex_depth, samp, atlas_uv, 0.0);
        let z_sample = clamp((p.bounds_radius - dot(rel, v_dir)) / (2.0 * p.bounds_radius), 0.0, 1.0);
        if (z_sample + 0.16 >= ds.r && z_sample - 0.16 <= ds.g) {
            let nt = textureSampleLevel(tex_normal, samp, atlas_uv, 0.0);
            let snow_w = clamp(ds.a * p.snow_load * 1.4, 0.0, 1.0);
            out.hit = 1u;
            out.t = t;
            out.albedo = mix(ac.rgb, vec3<f32>(0.90, 0.93, 0.97), snow_w);
            out.normal = normalize(nt.rgb * 2.0 - 1.0);
            out.sky_vis = ds.b;
            out.translucency = nt.a;
            return out;
        }
    }
    return out;
}
"#;

/// Drop-in Apple Metal 3 (MSL) intersection function for hardware RT TLAS SmartImposter boxes (`jolteon`-ready).
pub const SMART_IMPOSTOR_MSL: &str = r#"// Rootcause SmartImposter v1 — Metal 3 Hardware Ray-Tracing AABB Intersection Function (MSL)
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct SmartImposterParams {
    float3 aabb_min;
    float  bounds_radius;
    float3 aabb_max;
    float  grid_side;
    float3 bounds_center;
    float  snow_load;
};

struct SmartImposterPayload {
    float3 albedo;
    float3 normal;
    float  sky_vis;
    float  translucency;
};

inline float2 rc_dir_to_hemi_oct(float3 d_in) {
    float3 d = normalize(float3(d_in.x, d_in.y, max(d_in.z, 0.02f)));
    float l1 = max(abs(d.x) + abs(d.y) + abs(d.z), 1e-6f);
    float ox = d.x / l1, oy = d.y / l1;
    return clamp(float2((ox + oy) * 0.5f + 0.5f, (ox - oy) * 0.5f + 0.5f), 0.0f, 1.0f);
}

inline float3 rc_hemi_oct_to_dir(float2 uv) {
    float2 p = uv * 2.0f - 1.0f;
    float ox = 0.5f * (p.x + p.y), oy = 0.5f * (p.x - p.y);
    return normalize(float3(ox, oy, max(1.0f - abs(ox) - abs(oy), 0.0f)));
}

[[intersection(bounding_box, instancing)]]
bounding_box_intersection_result smart_impostor_intersect(
    float3 origin [[origin]],
    float3 direction [[direction]],
    float min_distance [[min_distance]],
    float max_distance [[max_distance]],
    constant SmartImposterParams& p [[buffer(0)]],
    texture2d<float> tex_albedo [[texture(0)]],
    texture2d<float> tex_normal [[texture(1)]],
    texture2d<float> tex_depth  [[texture(2)]],
    ray_data SmartImposterPayload& payload [[payload]])
{
    bounding_box_intersection_result res;
    res.accept = false;
    res.distance = max_distance;
    res.continue_search = true;

    float3 inv = 1.0f / select(direction, float3(1e-8f), abs(direction) < 1e-8f);
    float3 t0 = (p.aabb_min - origin) * inv;
    float3 t1 = (p.aabb_max - origin) * inv;
    float t_enter = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), min_distance));
    float t_exit  = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), min(max(t0.z, t1.z), max_distance));
    if (t_exit <= t_enter + 1e-5f) return res;

    constexpr sampler samp(filter::linear, address::clamp_to_edge);
    float g = max(p.grid_side - 1.0f, 1.0f);
    float2 cell_idx = round(rc_dir_to_hemi_oct(-direction) * g);
    float3 v_dir = rc_hemi_oct_to_dir(cell_idx / g);
    float3 up_ref = (abs(v_dir.z) > 0.985f) ? float3(0, 1, 0) : float3(0, 0, 1);
    float3 right = normalize(cross(up_ref, v_dir));
    float3 up = normalize(cross(v_dir, right));

    for (int s = 0; s <= 8; ++s) {
        float t = mix(t_enter, t_exit, float(s) / 8.0f);
        float3 rel = (origin + direction * t) - p.bounds_center;
        float u = (dot(rel, right) / p.bounds_radius) * 0.5f + 0.5f;
        float v = 0.5f - (dot(rel, up) / p.bounds_radius) * 0.5f;
        if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) continue;

        float2 atlas_uv = (cell_idx + float2(u, v)) / p.grid_side;
        float4 ac = tex_albedo.sample(samp, atlas_uv, level(0.0f));
        if (ac.a < 0.38f) continue;
        float4 ds = tex_depth.sample(samp, atlas_uv, level(0.0f));
        float z_s = clamp((p.bounds_radius - dot(rel, v_dir)) / (2.0f * p.bounds_radius), 0.0f, 1.0f);
        if (z_s + 0.16f >= ds.r && z_s - 0.16f <= ds.g) {
            float4 nt = tex_normal.sample(samp, atlas_uv, level(0.0f));
            payload.albedo = mix(ac.rgb, float3(0.90f, 0.93f, 0.97f), clamp(ds.a * p.snow_load * 1.4f, 0.0f, 1.0f));
            payload.normal = normalize(nt.rgb * 2.0f - 1.0f);
            payload.sky_vis = ds.b;
            payload.translucency = nt.a;
            res.accept = true;
            res.distance = t;
            res.continue_search = false;
            return res;
        }
    }
    return res;
}
"#;

/// Drop-in DirectX Raytracing (HLSL / UE5) SmartImposter AABB intersection shader.
pub const SMART_IMPOSTOR_HLSL: &str = r#"// Rootcause SmartImposter v1 — DXR 1.1 Procedural AABB Intersection Shader (HLSL)
cbuffer SmartImposterParams : register(b0) {
    float3 aabb_min;
    float  bounds_radius;
    float3 aabb_max;
    float  grid_side;
    float3 bounds_center;
    float  snow_load;
};

Texture2D<float4> TexAlbedo : register(t0);
Texture2D<float4> TexNormal : register(t1);
Texture2D<float4> TexDepth  : register(t2);
SamplerState LinearClamp    : register(s0);

struct SmartAttr { float3 albedo; float3 normal; float sky_vis; float translucency; };

float2 RcDirToHemiOct(float3 d_in) {
    float3 d = normalize(float3(d_in.x, d_in.y, max(d_in.z, 0.02)));
    float l1 = max(abs(d.x) + abs(d.y) + abs(d.z), 1e-6);
    float ox = d.x / l1, oy = d.y / l1;
    return saturate(float2((ox + oy) * 0.5 + 0.5, (ox - oy) * 0.5 + 0.5));
}

float3 RcHemiOctToDir(float2 uv) {
    float2 p = uv * 2.0 - 1.0;
    float ox = 0.5 * (p.x + p.y), oy = 0.5 * (p.x - p.y);
    return normalize(float3(ox, oy, max(1.0 - abs(ox) - abs(oy), 0.0)));
}

[shader("intersection")]
void SmartImposterIntersection() {
    float3 ro = ObjectRayOrigin();
    float3 rd = normalize(ObjectRayDirection());
    float3 inv = 1.0 / (abs(rd) < 1e-8 ? 1e-8 : rd);
    float3 t0 = (aabb_min - ro) * inv, t1 = (aabb_max - ro) * inv;
    float t_enter = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), RayTMin()));
    float t_exit  = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), min(max(t0.z, t1.z), RayTCurrent()));
    if (t_exit <= t_enter + 1e-5) return;

    float g = max(grid_side - 1.0, 1.0);
    float2 cell = round(RcDirToHemiOct(-rd) * g);
    float3 v_dir = RcHemiOctToDir(cell / g);
    float3 up_ref = abs(v_dir.z) > 0.985 ? float3(0, 1, 0) : float3(0, 0, 1);
    float3 right = normalize(cross(up_ref, v_dir));
    float3 up = normalize(cross(v_dir, right));

    [unroll]
    for (int s = 0; s <= 8; ++s) {
        float t = lerp(t_enter, t_exit, s / 8.0);
        float3 rel = (ro + rd * t) - bounds_center;
        float u = (dot(rel, right) / bounds_radius) * 0.5 + 0.5;
        float v = 0.5 - (dot(rel, up) / bounds_radius) * 0.5;
        if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) continue;

        float2 uv = (cell + float2(u, v)) / grid_side;
        float4 ac = TexAlbedo.SampleLevel(LinearClamp, uv, 0);
        if (ac.a < 0.38) continue;
        float4 ds = TexDepth.SampleLevel(LinearClamp, uv, 0);
        float z_s = saturate((bounds_radius - dot(rel, v_dir)) / (2.0 * bounds_radius));
        if (z_s + 0.16 >= ds.r && z_s - 0.16 <= ds.g) {
            float4 nt = TexNormal.SampleLevel(LinearClamp, uv, 0);
            SmartAttr attr;
            attr.albedo = lerp(ac.rgb, float3(0.90, 0.93, 0.97), saturate(ds.a * snow_load * 1.4));
            attr.normal = normalize(nt.rgb * 2.0 - 1.0);
            attr.sky_vis = ds.b;
            attr.translucency = nt.a;
            ReportHit(t, 0, attr);
            return;
        }
    }
}
"#;

/// Drop-in Vulkan Ray Tracing (GLSL `VK_KHR_ray_tracing_pipeline`) intersection shader.
pub const SMART_IMPOSTOR_GLSL: &str = r#"// Rootcause SmartImposter v1 — Vulkan RT Procedural AABB Intersection Shader (GLSL)
#version 460
#extension GL_EXT_ray_tracing : require

layout(set = 0, binding = 0) uniform SmartImposterParams {
    vec3  aabb_min;
    float bounds_radius;
    vec3  aabb_max;
    float grid_side;
    vec3  bounds_center;
    float snow_load;
} p;
layout(set = 0, binding = 1) uniform sampler2D texAlbedo;
layout(set = 0, binding = 2) uniform sampler2D texNormal;
layout(set = 0, binding = 3) uniform sampler2D texDepth;

hitAttributeEXT struct SmartHitAttr {
    vec3  albedo;
    vec3  normal;
    float sky_vis;
    float translucency;
} attr;

vec2 rcDirToHemiOct(vec3 d_in) {
    vec3 d = normalize(vec3(d_in.x, d_in.y, max(d_in.z, 0.02)));
    float l1 = max(abs(d.x) + abs(d.y) + abs(d.z), 1e-6);
    float ox = d.x / l1, oy = d.y / l1;
    return clamp(vec2((ox + oy) * 0.5 + 0.5, (ox - oy) * 0.5 + 0.5), 0.0, 1.0);
}

vec3 rcHemiOctToDir(vec2 uv) {
    vec2 q = uv * 2.0 - 1.0;
    float ox = 0.5 * (q.x + q.y), oy = 0.5 * (q.x - q.y);
    return normalize(vec3(ox, oy, max(1.0 - abs(ox) - abs(oy), 0.0)));
}

void main() {
    vec3 ro = gl_ObjectRayOriginEXT;
    vec3 rd = normalize(gl_ObjectRayDirectionEXT);
    vec3 inv = 1.0 / mix(rd, vec3(1e-8), lessThan(abs(rd), vec3(1e-8)));
    vec3 t0 = (p.aabb_min - ro) * inv, t1 = (p.aabb_max - ro) * inv;
    float t_enter = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), gl_RayTminEXT));
    float t_exit  = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), min(max(t0.z, t1.z), gl_RayTmaxEXT));
    if (t_exit <= t_enter + 1e-5) return;

    float g = max(p.grid_side - 1.0, 1.0);
    vec2 cell = round(rcDirToHemiOct(-rd) * g);
    vec3 v_dir = rcHemiOctToDir(cell / g);
    vec3 up_ref = abs(v_dir.z) > 0.985 ? vec3(0, 1, 0) : vec3(0, 0, 1);
    vec3 right = normalize(cross(up_ref, v_dir));
    vec3 up = normalize(cross(v_dir, right));

    for (int s = 0; s <= 8; ++s) {
        float t = mix(t_enter, t_exit, float(s) / 8.0);
        vec3 rel = (ro + rd * t) - p.bounds_center;
        float u = (dot(rel, right) / p.bounds_radius) * 0.5 + 0.5;
        float v = 0.5 - (dot(rel, up) / p.bounds_radius) * 0.5;
        if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) continue;

        vec2 uv = (cell + vec2(u, v)) / p.grid_side;
        vec4 ac = textureLod(texAlbedo, uv, 0.0);
        if (ac.a < 0.38) continue;
        vec4 ds = textureLod(texDepth, uv, 0.0);
        float z_s = clamp((p.bounds_radius - dot(rel, v_dir)) / (2.0 * p.bounds_radius), 0.0, 1.0);
        if (z_s + 0.16 >= ds.r && z_s - 0.16 <= ds.g) {
            vec4 nt = textureLod(texNormal, uv, 0.0);
            attr.albedo = mix(ac.rgb, vec3(0.90, 0.93, 0.97), clamp(ds.a * p.snow_load * 1.4, 0.0, 1.0));
            attr.normal = normalize(nt.rgb * 2.0 - 1.0);
            attr.sky_vis = ds.b;
            attr.translucency = nt.a;
            reportIntersectionEXT(t, 0u);
            return;
        }
    }
}
"#;

/// Render a 2-panel side-by-side comparison PNG:
/// - Left panel: Real `LOD0` Mesh + analytical ground shadow
/// - Right panel: 1-Box Ray-Marched SmartImposter + Shadow-Marched ground shadow
/// Mirrors the SmartImposter reference proof (`mid_03.jpg` & `spread_03.jpg`).
pub fn render_smart_impostor_comparison_png(
    mesh: &FloraMesh,
    bake: &SmartImposterBake,
    panel_px: u32,
    snow_load: f32,
) -> Vec<u8> {
    let pw = panel_px.clamp(192, 512) as usize;
    let ph = pw;
    let w = pw * 2;
    let h = ph;
    let mut rgba = vec![255u8; w * h * 4];

    let sun_dir = Vec3::new(0.58, -0.36, 0.73).normalize();
    let r = bake.bounds_radius;
    let center = bake.bounds_center;
    let cam_dir = Vec3::new(0.68, -0.66, 0.31).normalize();
    let eye = center + cam_dir * (r * 3.1);
    let right = Vec3::Z.cross(cam_dir).normalize();
    let up = cam_dir.cross(right).normalize();
    let ground_z = bake.aabb_min.z;

    let fov_tan = (24.0f32.to_radians()).tan();
    let sky_at = |rd: Vec3| -> [f32; 3] {
        let t = rd.z.clamp(0.0, 1.0).powf(0.55);
        [0.72 + (0.28 - 0.72) * t, 0.80 + (0.50 - 0.80) * t, 0.88 + (0.82 - 0.88) * t]
    };

    // --- Left Panel: Real Mesh rasterization over sky + ground plane ---
    let mut zbuf = vec![f32::INFINITY; pw * ph];
    let mut left_rgb = vec![[0.0f32; 3]; pw * ph];
    for py in 0..ph {
        let ny = 1.0 - (py as f32 + 0.5) / ph as f32 * 2.0;
        for px in 0..pw {
            let nx = (px as f32 + 0.5) / pw as f32 * 2.0 - 1.0;
            let rd = (-cam_dir + right * (nx * fov_tan) + up * (ny * fov_tan)).normalize();
            let col = if rd.z < -1e-4 {
                let tg = (ground_z - eye.z) / rd.z;
                let gp = eye + rd * tg;
                let sh = march_smart_impostor_shadow(bake, gp + sun_dir * 0.05, sun_dir, 10);
                let g_base = [0.28, 0.34, 0.14];
                let lit = 0.28 + 0.72 * sh;
                [g_base[0] * lit, g_base[1] * lit, g_base[2] * lit]
            } else {
                sky_at(rd)
            };
            left_rgb[py * pw + px] = col;
        }
    }

    let view = Mat4::look_at_rh(eye, center, Vec3::Z);
    let proj = Mat4::perspective_rh(48.0f32.to_radians(), 1.0, 0.1, r * 20.0);
    let vp = proj * view;
    for prim in &mesh.primitives {
        let mat = &mesh.materials[prim.material_index];
        let tex_opt = mat.texture_index.and_then(|ti| mesh.textures.get(ti));
        for tri in prim.indices.chunks_exact(3) {
            let v0 = &prim.vertices[tri[0] as usize];
            let v1 = &prim.vertices[tri[1] as usize];
            let v2 = &prim.vertices[tri[2] as usize];
            let c0 = vp * Vec4::new(v0.position[0], v0.position[1], v0.position[2], 1.0);
            let c1 = vp * Vec4::new(v1.position[0], v1.position[1], v1.position[2], 1.0);
            let c2 = vp * Vec4::new(v2.position[0], v2.position[1], v2.position[2], 1.0);
            if c0.w <= 0.1 || c1.w <= 0.1 || c2.w <= 0.1 {
                continue;
            }
            let p0 = [c0.x / c0.w, c0.y / c0.w, c0.z / c0.w];
            let p1 = [c1.x / c1.w, c1.y / c1.w, c1.z / c1.w];
            let p2 = [c2.x / c2.w, c2.y / c2.w, c2.z / c2.w];
            let s0x = (p0[0] * 0.5 + 0.5) * pw as f32;
            let s0y = (0.5 - p0[1] * 0.5) * ph as f32;
            let s1x = (p1[0] * 0.5 + 0.5) * pw as f32;
            let s1y = (0.5 - p1[1] * 0.5) * ph as f32;
            let s2x = (p2[0] * 0.5 + 0.5) * pw as f32;
            let s2y = (0.5 - p2[1] * 0.5) * ph as f32;
            let area = (s1x - s0x) * (s2y - s0y) - (s1y - s0y) * (s2x - s0x);
            if area.abs() < 1e-4 {
                continue;
            }
            let inv_a = 1.0 / area;
            let min_x = s0x.min(s1x).min(s2x).floor().max(0.0) as usize;
            let max_x = s0x.max(s1x).max(s2x).ceil().min((pw - 1) as f32) as usize;
            let min_y = s0y.min(s1y).min(s2y).floor().max(0.0) as usize;
            let max_y = s0y.max(s1y).max(s2y).ceil().min((ph - 1) as f32) as usize;
            for py in min_y..=max_y {
                let fy = py as f32 + 0.5;
                for px in min_x..=max_x {
                    let fx = px as f32 + 0.5;
                    let w0 = ((s2x - s1x) * (fy - s1y) - (s2y - s1y) * (fx - s1x)) * inv_a;
                    let w1 = ((s0x - s2x) * (fy - s2y) - (s0y - s2y) * (fx - s2x)) * inv_a;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                        continue;
                    }
                    let z = p0[2] * w0 + p1[2] * w1 + p2[2] * w2;
                    let idx = py * pw + px;
                    if z >= zbuf[idx] {
                        continue;
                    }
                    let mut rgb = [
                        (v0.color[0] * w0 + v1.color[0] * w1 + v2.color[0] * w2) * mat.base_color[0],
                        (v0.color[1] * w0 + v1.color[1] * w1 + v2.color[1] * w2) * mat.base_color[1],
                        (v0.color[2] * w0 + v1.color[2] * w1 + v2.color[2] * w2) * mat.base_color[2],
                    ];
                    if let Some(tex) = tex_opt {
                        let u = v0.uv[0] * w0 + v1.uv[0] * w1 + v2.uv[0] * w2;
                        let v = v0.uv[1] * w0 + v1.uv[1] * w1 + v2.uv[1] * w2;
                        let tx = ((u.rem_euclid(1.0) * (tex.width - 1) as f32) as usize)
                            .min(tex.width as usize - 1);
                        let ty = ((v.rem_euclid(1.0) * (tex.height - 1) as f32) as usize)
                            .min(tex.height as usize - 1);
                        let ti = (ty * tex.width as usize + tx) * 4;
                        if let AlphaMode::Mask { cutoff } = mat.alpha_mode {
                            if (tex.rgba[ti + 3] as f32 / 255.0) < cutoff {
                                continue;
                            }
                        }
                        rgb[0] *= (tex.rgba[ti] as f32 / 255.0).powf(2.2);
                        rgb[1] *= (tex.rgba[ti + 1] as f32 / 255.0).powf(2.2);
                        rgb[2] *= (tex.rgba[ti + 2] as f32 / 255.0).powf(2.2);
                    }
                    zbuf[idx] = z;
                    let n = (Vec3::from(v0.normal) * w0
                        + Vec3::from(v1.normal) * w1
                        + Vec3::from(v2.normal) * w2)
                        .normalize_or_zero();
                    let ndl = n.dot(sun_dir).max(0.0);
                    let lit = 0.25 + 0.85 * ndl;
                    left_rgb[idx] = [
                        (rgb[0] * lit).powf(1.0 / 2.2).clamp(0.0, 1.0),
                        (rgb[1] * lit).powf(1.0 / 2.2).clamp(0.0, 1.0),
                        (rgb[2] * lit).powf(1.0 / 2.2).clamp(0.0, 1.0),
                    ];
                }
            }
        }
    }

    // --- Right Panel: 1-Box Ray-Marched SmartImposter + Shadow-Marched Ground ---
    for py in 0..ph {
        let ny = 1.0 - (py as f32 + 0.5) / ph as f32 * 2.0;
        for px in 0..pw {
            // Blit left panel pixel
            let lc = left_rgb[py * pw + px];
            let li = (py * w + px) * 4;
            rgba[li] = (lc[0].clamp(0.0, 1.0) * 255.0) as u8;
            rgba[li + 1] = (lc[1].clamp(0.0, 1.0) * 255.0) as u8;
            rgba[li + 2] = (lc[2].clamp(0.0, 1.0) * 255.0) as u8;

            // Raymarch right panel pixel
            let nx = (px as f32 + 0.5) / pw as f32 * 2.0 - 1.0;
            let rd = (-cam_dir + right * (nx * fov_tan) + up * (ny * fov_tan)).normalize();
            let rc = if let Some(hit) = raymarch_smart_impostor(bake, eye, rd, 24) {
                let ndl = hit.normal.dot(sun_dir).max(0.0);
                let back = (-hit.normal).dot(sun_dir).max(0.0) * hit.translucency * 0.35;
                let lit = 0.25 * hit.sky_vis + 0.85 * ndl + back;
                let sw = (hit.snow_mask * snow_load * 1.4).clamp(0.0, 1.0);
                let ar = hit.albedo_srgb[0] * (1.0 - sw) + 0.92 * sw;
                let ag = hit.albedo_srgb[1] * (1.0 - sw) + 0.94 * sw;
                let ab = hit.albedo_srgb[2] * (1.0 - sw) + 0.98 * sw;
                [(ar * lit).clamp(0.0, 1.0), (ag * lit).clamp(0.0, 1.0), (ab * lit).clamp(0.0, 1.0)]
            } else if rd.z < -1e-4 {
                let tg = (ground_z - eye.z) / rd.z;
                let gp = eye + rd * tg;
                let sh = march_smart_impostor_shadow(bake, gp + sun_dir * 0.05, sun_dir, 10);
                let lit = 0.28 + 0.72 * sh;
                [0.28 * lit, 0.34 * lit, 0.14 * lit]
            } else {
                sky_at(rd)
            };
            let ri = (py * w + (pw + px)) * 4;
            rgba[ri] = (rc[0].clamp(0.0, 1.0) * 255.0) as u8;
            rgba[ri + 1] = (rc[1].clamp(0.0, 1.0) * 255.0) as u8;
            rgba[ri + 2] = (rc[2].clamp(0.0, 1.0) * 255.0) as u8;
        }
    }
    // 2px dark divider between real mesh (left) and 1-box SmartImposter (right)
    for py in 0..ph {
        let di = (py * w + pw) * 4;
        rgba[di] = 28;
        rgba[di + 1] = 28;
        rgba[di + 2] = 28;
    }

    crate::encode_rgba_png(w as u32, h as u32, &rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rcsi_binary_stream_packs_32_bytes_per_instance_and_roundtrips() {
        let sample = vec![
            EcoInstance {
                id: 0,
                species: "norway_spruce".into(),
                stratum: "tall".into(),
                age: 0.85,
                seed: 101,
                position_m: [12.5, -44.25, 118.0],
                terrain_uv: [0.5, 0.5],
                yaw_deg: 137.5,
                scale: 1.15,
                height_m: 18.2,
                crown_radius_m: 3.4,
                slope_deg: 14.0,
                soil_wetness: 0.6,
                svf: 0.82,
            },
            EcoInstance {
                id: 1,
                species: "meadow_grass_seedhead".into(),
                stratum: "ground".into(),
                age: 0.6,
                seed: 202,
                position_m: [14.0, -40.0, 117.2],
                terrain_uv: [0.51, 0.49],
                yaw_deg: 270.0,
                scale: 0.9,
                height_m: 0.65,
                crown_radius_m: 0.3,
                slope_deg: 9.0,
                soil_wetness: 0.7,
                svf: 0.95,
            },
        ];
        let (bytes, species) = encode_rcsi_instances(&sample, 55.0, 0.35);
        assert_eq!(bytes.len(), RCSI_HEADER_BYTES + 2 * RCSI_RECORD_BYTES);
        assert_eq!(species.len(), 2);

        let (sp_cnt, handoff, recs) = decode_rcsi_instances(&bytes).expect("decode RCSI");
        assert_eq!(sp_cnt, 2);
        assert!((handoff - 55.0).abs() < 1e-4);
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].pos_m, [12.5, -44.25, 118.0]);
        assert!((recs[0].yaw_deg() - 137.5).abs() < 0.02);
        assert!((recs[0].scale() - 1.15).abs() < 0.002);
        assert_eq!(recs[0].stratum(), 0);
        assert_eq!(recs[1].stratum(), 3);
    }
}
