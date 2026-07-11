#![allow(unexpected_cfgs)]
#![cfg_attr(target_arch = "spirv", no_std)]

//! Rust-GPU entry points. The first executable probe is added in Phase 1.

use sand_shared::SimPushConstants;

#[cfg(target_arch = "spirv")]
use sand_shared::{
    Cell, EditCell, MATERIAL_ID_COUNT, MaterialId, OverlayPushConstants, OverlayVertex,
    PRESENTATION_BACKGROUND_RGBA8, PRESENTATION_OUTSIDE_GRID, PresentationPushConstants,
    counter_random, material_metadata_or_inert, presentation_cell_index, update_matter_block,
};

#[cfg(target_arch = "spirv")]
use spirv_std::spirv;
#[cfg(target_arch = "spirv")]
use spirv_std::{
    arch::atomic_i_add,
    glam::{UVec3, Vec2, Vec4, vec2, vec4},
    memory::{Scope, Semantics},
};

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
    let updated = update_matter_block(block, random);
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
    #[spirv(location = 0)] uv: &mut Vec2,
) {
    let positions = [
        vec4(-1.0, -1.0, 0.0, 1.0),
        vec4(3.0, -1.0, 0.0, 1.0),
        vec4(-1.0, 3.0, 0.0, 1.0),
    ];
    let uvs = [vec2(0.0, 0.0), vec2(2.0, 0.0), vec2(0.0, 2.0)];
    *position = positions[(vertex_index % 3) as usize];
    *uv = uvs[(vertex_index % 3) as usize];
}

/// Directly renders the authoritative cell grid with the shared material palette.
#[cfg(target_arch = "spirv")]
#[spirv(fragment)]
pub fn present_cells_fragment(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &[Cell],
    #[spirv(push_constant)] constants: &PresentationPushConstants,
    #[spirv(frag_coord)] fragment_coordinate: Vec4,
    output: &mut Vec4,
) {
    let index = presentation_cell_index(constants, [fragment_coordinate.x, fragment_coordinate.y]);
    let color = if index != PRESENTATION_OUTSIDE_GRID && (index as usize) < cells.len() {
        material_metadata_or_inert(cells[index as usize].material_id).color_rgba8
    } else {
        PRESENTATION_BACKGROUND_RGBA8
    };
    *output = packed_rgba_to_vec4(color);
}

/// Expands one app-prepared overlay vertex from storage into clip space.
#[cfg(target_arch = "spirv")]
#[spirv(vertex)]
pub fn overlay_vertex(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] vertices: &[OverlayVertex],
    #[spirv(push_constant)] constants: &OverlayPushConstants,
    #[spirv(vertex_index)] vertex_index: u32,
    #[spirv(position)] position: &mut Vec4,
    #[spirv(location = 0)] atlas_uv: &mut Vec2,
    #[spirv(location = 1)] color: &mut Vec4,
) {
    if vertex_index as usize >= vertices.len()
        || constants.framebuffer_width == 0
        || constants.framebuffer_height == 0
    {
        *position = vec4(2.0, 2.0, 0.0, 1.0);
        *atlas_uv = vec2(0.0, 0.0);
        *color = vec4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    let vertex = vertices[vertex_index as usize];
    let physical_x = vertex.position_points[0] * constants.pixels_per_point;
    let physical_y = vertex.position_points[1] * constants.pixels_per_point;
    *position = vec4(
        physical_x * 2.0 / constants.framebuffer_width as f32 - 1.0,
        physical_y * 2.0 / constants.framebuffer_height as f32 - 1.0,
        0.0,
        1.0,
    );
    *atlas_uv = Vec2::from_array(vertex.atlas_uv);
    *color = packed_rgba_to_vec4(vertex.color_rgba8);
}

/// Samples the packed RGBA8 storage atlas and modulates premultiplied color.
#[cfg(target_arch = "spirv")]
#[spirv(fragment)]
pub fn overlay_fragment(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] atlas: &[u32],
    #[spirv(push_constant)] constants: &OverlayPushConstants,
    #[spirv(location = 0)] atlas_uv: Vec2,
    #[spirv(location = 1)] color: Vec4,
    output: &mut Vec4,
) {
    *output = sample_overlay_atlas(atlas, constants, atlas_uv) * color;
}

#[cfg(target_arch = "spirv")]
fn sample_overlay_atlas(atlas: &[u32], constants: &OverlayPushConstants, uv: Vec2) -> Vec4 {
    if constants.atlas_width == 0 || constants.atlas_height == 0 || atlas.is_empty() {
        return vec4(0.0, 0.0, 0.0, 0.0);
    }
    let max_x = constants.atlas_width - 1;
    let max_y = constants.atlas_height - 1;
    if constants.linear_filter == 0 {
        let x = ((uv.x * constants.atlas_width as f32) as u32).min(max_x);
        let y = ((uv.y * constants.atlas_height as f32) as u32).min(max_y);
        let index = y * constants.atlas_width + x;
        return if (index as usize) < atlas.len() {
            packed_rgba_to_vec4(atlas[index as usize])
        } else {
            vec4(0.0, 0.0, 0.0, 0.0)
        };
    }
    let sample_x = (uv.x * constants.atlas_width as f32 - 0.5)
        .max(0.0)
        .min(max_x as f32);
    let sample_y = (uv.y * constants.atlas_height as f32 - 0.5)
        .max(0.0)
        .min(max_y as f32);
    let x0 = sample_x as u32;
    let y0 = sample_y as u32;
    let x1 = (x0 + 1).min(max_x);
    let y1 = (y0 + 1).min(max_y);
    let tx = sample_x - x0 as f32;
    let ty = sample_y - y0 as f32;
    let top = read_overlay_atlas(atlas, constants.atlas_width, x0, y0) * (1.0 - tx)
        + read_overlay_atlas(atlas, constants.atlas_width, x1, y0) * tx;
    let bottom = read_overlay_atlas(atlas, constants.atlas_width, x0, y1) * (1.0 - tx)
        + read_overlay_atlas(atlas, constants.atlas_width, x1, y1) * tx;
    top * (1.0 - ty) + bottom * ty
}

#[cfg(target_arch = "spirv")]
fn read_overlay_atlas(atlas: &[u32], width: u32, x: u32, y: u32) -> Vec4 {
    let index = y * width + x;
    if (index as usize) < atlas.len() {
        packed_rgba_to_vec4(atlas[index as usize])
    } else {
        vec4(0.0, 0.0, 0.0, 0.0)
    }
}

/// Counts stable material IDs and invalid cells after the matter passes.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(64)))]
pub fn count_materials(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &[Cell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] counters: &mut [u32],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let index = id.x as usize;
    if index >= cells.len() || index >= (constants.width * constants.height) as usize {
        return;
    }
    let material = cells[index].material_id as usize;
    let slot = if material < MATERIAL_ID_COUNT {
        material
    } else {
        MATERIAL_ID_COUNT
    };
    if slot >= counters.len() {
        return;
    }
    // SAFETY: each slot is in the declared storage buffer, QueueFamily scope
    // covers every invocation submitted on the simulation's sole queue, and
    // acquire-release uniform-memory semantics satisfy the Vulkan memory model;
    // only the commutative final count is observed after graph completion.
    unsafe {
        atomic_i_add::<
            u32,
            { Scope::QueueFamily as u32 },
            {
                Semantics::ACQUIRE_RELEASE
                    .union(Semantics::UNIFORM_MEMORY)
                    .bits()
            },
        >(&mut counters[slot], 1)
    };
}

#[cfg(target_arch = "spirv")]
fn packed_rgba_to_vec4(color: u32) -> Vec4 {
    vec4(
        (color & 0xff) as f32 / 255.0,
        ((color >> 8) & 0xff) as f32 / 255.0,
        ((color >> 16) & 0xff) as f32 / 255.0,
        ((color >> 24) & 0xff) as f32 / 255.0,
    )
}
