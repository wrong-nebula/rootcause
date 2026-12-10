//! Bundled drop-in cross-engine impostor and physical sky shaders for Three.js, Godot 4, Unity,
//! and Unreal Engine 5.

use rootcause_core::EngineTarget;

pub const THREEJS_IMPOSTOR_GLSL: &str = include_str!("../../../shaders/threejs_impostor.glsl");
pub const GODOT4_IMPOSTOR_GDSHADER: &str = include_str!("../../../shaders/godot4_impostor.gdshader");
pub const UNITY_IMPOSTOR_HLSL: &str = include_str!("../../../shaders/unity_impostor.hlsl");
pub const UNREAL5_IMPOSTOR_HLSL: &str = include_str!("../../../shaders/unreal5_impostor.hlsl");

pub const THREEJS_SKY_GLSL: &str = include_str!("../../../shaders/threejs_sky.glsl");
pub const GODOT4_SKY_GDSHADER: &str = include_str!("../../../shaders/godot4_sky.gdshader");

/// Return `(filename, source)` for the drop-in impostor shader matching `target`.
pub fn impostor_shader_for_target(target: EngineTarget) -> (&'static str, &'static str) {
    match target {
        EngineTarget::Canonical | EngineTarget::ThreeJs => {
            ("threejs_impostor.glsl", THREEJS_IMPOSTOR_GLSL)
        }
        EngineTarget::Godot4 => ("godot4_impostor.gdshader", GODOT4_IMPOSTOR_GDSHADER),
        EngineTarget::Unity => ("unity_impostor.hlsl", UNITY_IMPOSTOR_HLSL),
        EngineTarget::Unreal5 => ("unreal5_impostor.hlsl", UNREAL5_IMPOSTOR_HLSL),
    }
}

/// Return `(filename, source)` for the drop-in physical Hillaire 2020 sky shader matching `target`,
/// when the target engine uses a custom sky shader (`ThreeJs` / `Godot4`). Unreal Engine 5 drives
/// its native `SkyAtmosphere` and `VolumetricCloud` components directly from `*_sky.json`.
pub fn sky_shader_for_target(target: EngineTarget) -> Option<(&'static str, &'static str)> {
    match target {
        EngineTarget::Canonical | EngineTarget::ThreeJs => {
            Some(("threejs_sky.glsl", THREEJS_SKY_GLSL))
        }
        EngineTarget::Godot4 => Some(("godot4_sky.gdshader", GODOT4_SKY_GDSHADER)),
        EngineTarget::Unity | EngineTarget::Unreal5 => None,
    }
}
