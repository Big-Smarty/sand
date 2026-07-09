#![allow(unexpected_cfgs)]
#![cfg_attr(target_arch = "spirv", no_std)]

//! Rust-GPU entry points. The first executable probe is added in Phase 1.

use sand_shared::SimPushConstants;

#[cfg(target_arch = "spirv")]
use spirv_std::glam::UVec3;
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
