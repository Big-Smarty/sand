#![allow(unexpected_cfgs)]
#![cfg_attr(target_arch = "spirv", no_std)]

//! Rust-GPU entry points. The first executable probe is added in Phase 1.

use sand_shared::SimPushConstants;

#[cfg(target_arch = "spirv")]
use spirv_std::glam::{UVec3, Vec4, vec4};
#[cfg(target_arch = "spirv")]
use spirv_std::spirv;

/// Minimal host-side probe signature used by workspace checks.
#[cfg(not(target_arch = "spirv"))]
pub fn probe_increment(value: &mut [u32], constants: &SimPushConstants) {
    value[0] = constants.tick.wrapping_add(1);
}

/// Minimal compute probe used to verify the shader toolchain and TaskGraph.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(64)))]
pub fn probe_increment(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] value: &mut [u32],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    if (id.x as usize) < value.len() {
        value[id.x as usize] = id.x.wrapping_add(constants.tick);
    }
}

/// Generates a screen-covering triangle from the vertex index.
///
/// The oversized triangle avoids a diagonal seam and removes the need for a
/// vertex buffer. Later presentation shaders can reuse this entry point while
/// sampling the authoritative GPU render image.
#[cfg(target_arch = "spirv")]
#[spirv(vertex)]
pub fn fullscreen_vertex(
    #[spirv(vertex_index)] vertex_index: u32,
    #[spirv(position)] position: &mut Vec4,
) {
    let positions = [
        vec4(-1.0, -1.0, 0.0, 1.0),
        vec4(3.0, -1.0, 0.0, 1.0),
        vec4(-1.0, 3.0, 0.0, 1.0),
    ];
    *position = positions[(vertex_index % 3) as usize];
}

/// Emits the Phase 2 presentation-test color.
///
/// This constant output proves the graphics and swapchain lifecycle. Phase 4
/// replaces it with direct visualization of the GPU-owned simulation state.
#[cfg(target_arch = "spirv")]
#[spirv(fragment)]
pub fn presentation_test_fragment(output: &mut Vec4) {
    *output = vec4(0.035, 0.20, 0.11, 1.0);
}
