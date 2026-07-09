#![allow(unexpected_cfgs)]
#![cfg_attr(target_arch = "spirv", no_std)]

//! Rust-GPU entry points. The first executable probe is added in Phase 1.

use sand_shared::SimPushConstants;

#[cfg(target_arch = "spirv")]
use sand_shared::{Cell, EditCell, MaterialId, counter_random, update_sand_block};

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

/// Applies a host-coalesced edit batch to the authoritative cell grid.
///
/// The host guarantees that edit indices are unique within the batch, so every
/// invocation owns its destination and no atomics are required.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(64)))]
pub fn apply_edits(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &mut [Cell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edits: &[EditCell],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let edit_index = id.x as usize;
    if edit_index >= constants.edit_count as usize || edit_index >= edits.len() {
        return;
    }
    let edit = edits[edit_index];
    let cell_index = edit.index as usize;
    if cell_index >= cells.len() || MaterialId::from_u32(edit.material_id).is_none() {
        return;
    }
    cells[cell_index] = Cell {
        material_id: edit.material_id,
        aux: edit.parameter,
        ..Cell::default()
    };
}

/// Updates one disjoint 2×2 block of the selected Margolus partition.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(8, 8)))]
pub fn matter_partition(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &mut [Cell],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let origin_x = id.x * 2 + (constants.partition & 1);
    let origin_y = id.y * 2 + ((constants.partition >> 1) & 1);
    if origin_x + 1 >= constants.width || origin_y + 1 >= constants.height {
        return;
    }

    let top_left = origin_y * constants.width + origin_x;
    let indices = [
        top_left,
        top_left + 1,
        top_left + constants.width,
        top_left + constants.width + 1,
    ];
    if indices[3] as usize >= cells.len() {
        return;
    }
    let block = [
        cells[indices[0] as usize],
        cells[indices[1] as usize],
        cells[indices[2] as usize],
        cells[indices[3] as usize],
    ];
    let random = counter_random(
        top_left,
        constants.tick,
        constants.partition,
        constants.seed,
    );
    let updated = update_sand_block(block, random);
    cells[indices[0] as usize] = updated[0];
    cells[indices[1] as usize] = updated[1];
    cells[indices[2] as usize] = updated[2];
    cells[indices[3] as usize] = updated[3];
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
