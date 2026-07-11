#![allow(unexpected_cfgs)]
#![cfg_attr(target_arch = "spirv", no_std)]

//! Rust-GPU entry points. The first executable probe is added in Phase 1.

use sand_shared::SimPushConstants;

#[cfg(target_arch = "spirv")]
use sand_shared::{
    ACTIVITY_INVALID_COORDINATE, AIR_NEIGHBOR_EAST, AIR_NEIGHBOR_NORTH, AIR_NEIGHBOR_SOUTH,
    AIR_NEIGHBOR_WEST, AIR_OBSTRUCTION_BLOCKED, AIR_SCALE, ActivityDimensions, ActivityMask,
    ActivitySeed, AirCell, AirSourceAccumulator, Cell, CompactTile, EditCell, IndirectDispatch,
    MATERIAL_ID_COUNT, MaterialId, OverlayPushConstants, OverlayVertex,
    PRESENTATION_BACKGROUND_RGBA8, PRESENTATION_OUTSIDE_GRID, PresentationPushConstants,
    THERMAL_EVENT_BURNOUT, THERMAL_EVENT_EXTINGUISHMENT, THERMAL_EVENT_IGNITION,
    THERMAL_EVENT_PHASE_TRANSITION, THERMAL_EVENT_REPAIRED_OR_CLAMPED, THERMAL_NEIGHBOR_EAST,
    THERMAL_NEIGHBOR_NORTH, THERMAL_NEIGHBOR_SOUTH, THERMAL_NEIGHBOR_WEST, accumulate_air_source,
    activity_extent, activity_halo_mask, activity_heat_pair, activity_matter_origin,
    activity_tile_seed, air_extent, counter_random, couple_cell_to_ambient,
    default_cell_for_material_id, evaluate_thermal_cell_at_pressure, presentation_cell_color,
    presentation_cell_index, thermal_cell_is_burning, thermal_cell_is_cold, thermal_cell_is_hot,
    update_air_after_coupling, update_air_pressure, update_air_sources, update_air_transport,
    update_air_velocity, update_matter_block_with_air, update_thermal_pair,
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
    let mut cell = default_cell_for_material_id(edit.material_id);
    cell.aux = edit.parameter;
    cells[cell_index] = cell;
}

/// Classifies one 16x16 tile against every dense matter and heat primitive.
///
/// One global invocation owns one row-major tile and fully overwrites its base
/// activity flag. The shared classifier compares complete Cell bits and uses
/// canonical global origins, current-tick random domains, and canonical air A.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(64)))]
pub fn activity_probe(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &[Cell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] air: &[AirCell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] seeds: &mut [ActivitySeed],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let dimensions = shader_activity_dimensions(constants);
    let tile_index = id.x;
    if tile_index >= dimensions.count || tile_index as usize >= seeds.len() {
        return;
    }
    let tile_x = tile_index % dimensions.width;
    let tile_y = tile_index / dimensions.width;
    seeds[tile_index as usize] = activity_tile_seed(
        cells,
        air,
        constants.width,
        constants.height,
        tile_x,
        tile_y,
        constants.tick,
        constants.seed,
    );
}

/// Dilates exact base activity by one in-bounds Chebyshev tile.
///
/// One global invocation owns one row-major destination and fully overwrites
/// the scheduled mask consumed by compaction and all eight sparse fine passes.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(64)))]
pub fn activity_halo(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] seeds: &[ActivitySeed],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] scheduled: &mut [ActivityMask],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let dimensions = shader_activity_dimensions(constants);
    let tile_index = id.x;
    if tile_index >= dimensions.count || tile_index as usize >= scheduled.len() {
        return;
    }
    let tile_x = tile_index % dimensions.width;
    let tile_y = tile_index / dimensions.width;
    scheduled[tile_index as usize] = activity_halo_mask(seeds, dimensions, tile_x, tile_y);
}

/// Atomically compacts the scheduled mask into the indirect tile prefix.
///
/// The engine resets the complete command to `{0, 1, 1}` before this pass. Each
/// scheduled invocation atomically increments only x, reserves one unique
/// prefix slot, writes its canonical tile index, and leaves y/z intact.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(64)))]
pub fn activity_compact(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] scheduled: &[ActivityMask],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] compact: &mut [CompactTile],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] command: &mut [IndirectDispatch],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let dimensions = shader_activity_dimensions(constants);
    let tile_index = id.x;
    if tile_index >= dimensions.count
        || tile_index as usize >= scheduled.len()
        || compact.len() < dimensions.count as usize
        || command.is_empty()
        || !scheduled[tile_index as usize].is_active()
    {
        return;
    }
    // SAFETY: `command[0].group_count_x` is the aligned first word of the
    // declared storage/indirect command. The engine resets it to zero before
    // this pass, one unique invocation increments at most once, and there are
    // at most `dimensions.count` invocations, so the returned slot is unique,
    // in range, and cannot overflow. QueueFamily scope covers the sole compute
    // queue; acquire-release uniform-memory semantics publish the atomic count
    // before the graph barrier to indirect consumers.
    let slot = unsafe {
        atomic_i_add::<
            u32,
            { Scope::QueueFamily as u32 },
            {
                Semantics::ACQUIRE_RELEASE
                    .union(Semantics::UNIFORM_MEMORY)
                    .bits()
            },
        >(&mut command[0].group_count_x, 1)
    };
    if slot < dimensions.count {
        compact[slot as usize] = CompactTile { tile_index };
    }
}

/// Updates one selected tile's canonical 2x2 matter primitive.
///
/// The indirect x workgroup identifies a compact-list slot; the 8x8 local ID
/// selects a primitive origin. Writes are never clipped to the owning tile, so
/// odd partitions may cross its right or bottom boundary exactly as dense work.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(8, 8)))]
pub fn matter_partition_sparse(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &mut [Cell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] air: &[AirCell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] compact: &[CompactTile],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
) {
    let dimensions = shader_activity_dimensions(constants);
    let compact_index = workgroup_id.x as usize;
    if compact_index >= compact.len() || dimensions.count == 0 {
        return;
    }
    let tile_index = compact[compact_index].tile_index;
    if tile_index >= dimensions.count {
        return;
    }
    let tile_x = tile_index % dimensions.width;
    let tile_y = tile_index / dimensions.width;
    let origin =
        activity_matter_origin(tile_x, tile_y, local_id.x, local_id.y, constants.partition);
    update_sparse_matter_origin(cells, air, constants, origin[0], origin[1]);
}

/// Exchanges heat for both disjoint halves of one selected activity tile.
///
/// Each 8x8 lane owns two same-color pairs. Canonical origins define ownership,
/// and pairs may write across tile boundaries without clipping.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(8, 8)))]
pub fn thermal_pair_sparse(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &mut [Cell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] compact: &[CompactTile],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
) {
    let dimensions = shader_activity_dimensions(constants);
    let compact_index = workgroup_id.x as usize;
    if compact_index >= compact.len() || dimensions.count == 0 {
        return;
    }
    let tile_index = compact[compact_index].tile_index;
    if tile_index >= dimensions.count {
        return;
    }
    let tile_x = tile_index % dimensions.width;
    let tile_y = tile_index / dimensions.width;
    let mut half = 0_u32;
    while half < 2 {
        let pair = activity_heat_pair(
            tile_x,
            tile_y,
            local_id.x,
            local_id.y,
            constants.partition,
            half,
        );
        update_sparse_thermal_pair(cells, constants, pair);
        half += 1;
    }
}

#[cfg(target_arch = "spirv")]
fn shader_activity_dimensions(constants: &SimPushConstants) -> ActivityDimensions {
    let width = activity_extent(constants.width);
    let height = activity_extent(constants.height);
    let count = if width == 0 || height == 0 || width > u32::MAX / height {
        0
    } else {
        width * height
    };
    ActivityDimensions {
        width,
        height,
        count,
    }
}

#[cfg(target_arch = "spirv")]
fn update_sparse_matter_origin(
    cells: &mut [Cell],
    air: &[AirCell],
    constants: &SimPushConstants,
    origin_x: u32,
    origin_y: u32,
) {
    if origin_x == ACTIVITY_INVALID_COORDINATE || origin_y == ACTIVITY_INVALID_COORDINATE {
        return;
    }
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
    let air_width = air_extent(constants.width);
    let air_x = (origin_x + 1) / AIR_SCALE;
    let air_y = (origin_y + 1) / AIR_SCALE;
    let air_index = air_y * air_width + air_x;
    let local_air = if (air_index as usize) < air.len() {
        air[air_index as usize]
    } else {
        AirCell::default()
    };
    let updated = update_matter_block_with_air(block, random, local_air);
    cells[indices[0] as usize] = updated[0];
    cells[indices[1] as usize] = updated[1];
    cells[indices[2] as usize] = updated[2];
    cells[indices[3] as usize] = updated[3];
}

#[cfg(target_arch = "spirv")]
fn update_sparse_thermal_pair(cells: &mut [Cell], constants: &SimPushConstants, pair: [u32; 4]) {
    if pair[0] == ACTIVITY_INVALID_COORDINATE
        || pair[1] == ACTIVITY_INVALID_COORDINATE
        || pair[2] == ACTIVITY_INVALID_COORDINATE
        || pair[3] == ACTIVITY_INVALID_COORDINATE
        || pair[0] >= constants.width
        || pair[2] >= constants.width
        || pair[1] >= constants.height
        || pair[3] >= constants.height
    {
        return;
    }
    let first_index = pair[1] * constants.width + pair[0];
    let second_index = pair[3] * constants.width + pair[2];
    if first_index as usize >= cells.len() || second_index as usize >= cells.len() {
        return;
    }
    let result = update_thermal_pair(cells[first_index as usize], cells[second_index as usize]);
    cells[first_index as usize] = result.first;
    cells[second_index as usize] = result.second;
}

/// Updates one disjoint 2×2 block of the selected Margolus partition.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(8, 8)))]
pub fn matter_partition(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &mut [Cell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] air: &[AirCell],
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
    let air_width = air_extent(constants.width);
    let air_x = (origin_x + 1) / AIR_SCALE;
    let air_y = (origin_y + 1) / AIR_SCALE;
    let air_index = air_y * air_width + air_x;
    let local_air = if (air_index as usize) < air.len() {
        air[air_index as usize]
    } else {
        AirCell::default()
    };
    let updated = update_matter_block_with_air(block, random, local_air);
    cells[indices[0] as usize] = updated[0];
    cells[indices[1] as usize] = updated[1];
    cells[indices[2] as usize] = updated[2];
    cells[indices[3] as usize] = updated[3];
}

/// Exchanges heat across one disjoint horizontal or vertical edge color.
///
/// Partitions zero and one select even/odd horizontal edges; partitions two
/// and three select even/odd vertical edges. Each invocation therefore owns
/// both written cells without atomics.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(8, 8)))]
pub fn thermal_pair(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &mut [Cell],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let (first_x, first_y, second_x, second_y) = match constants.partition {
        0 => (id.x * 2, id.y, id.x * 2 + 1, id.y),
        1 => (id.x * 2 + 1, id.y, id.x * 2 + 2, id.y),
        2 => (id.x, id.y * 2, id.x, id.y * 2 + 1),
        3 => (id.x, id.y * 2 + 1, id.x, id.y * 2 + 2),
        _ => return,
    };
    if first_x >= constants.width
        || second_x >= constants.width
        || first_y >= constants.height
        || second_y >= constants.height
    {
        return;
    }
    let first_index = first_y * constants.width + first_x;
    let second_index = second_y * constants.width + second_x;
    if first_index as usize >= cells.len() || second_index as usize >= cells.len() {
        return;
    }
    let result = update_thermal_pair(cells[first_index as usize], cells[second_index as usize]);
    cells[first_index as usize] = result.first;
    cells[second_index as usize] = result.second;
}

/// Exchanges heat between one coarse ambient cell and its clipped 4×4 fine block.
///
/// One invocation owns the complete fine block and the corresponding canonical
/// air destination. The original ambient value is reused for every fine Cell,
/// so the aggregate energy exchange needs no atomics.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(8, 8)))]
pub fn air_cell_couple(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &mut [Cell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] air: &mut [AirCell],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let air_width = air_extent(constants.width);
    let air_height = air_extent(constants.height);
    if id.x >= air_width || id.y >= air_height {
        return;
    }
    let air_index = id.y * air_width + id.x;
    if air_index as usize >= air.len() {
        return;
    }
    let original_air = air[air_index as usize];
    let ambient_temperature = original_air.ambient_temperature;
    let origin_x = id.x * AIR_SCALE;
    let origin_y = id.y * AIR_SCALE;
    let mut energy_to_cells = 0.0_f32;
    let mut local_y = 0_u32;
    while local_y < AIR_SCALE {
        let y = origin_y + local_y;
        if y < constants.height {
            let mut local_x = 0_u32;
            while local_x < AIR_SCALE {
                let x = origin_x + local_x;
                if x < constants.width {
                    let cell_index = y * constants.width + x;
                    if (cell_index as usize) < cells.len() {
                        let result =
                            couple_cell_to_ambient(cells[cell_index as usize], ambient_temperature);
                        cells[cell_index as usize] = result.cell;
                        energy_to_cells += result.energy_to_cell;
                    }
                }
                local_x += 1;
            }
        }
        local_y += 1;
    }
    air[air_index as usize] = update_air_after_coupling(original_air, energy_to_cells);
}

/// Produces one synchronous lifecycle/reaction proposal per authoritative cell.
///
/// All invocations read the stable post-conduction grid and write only their
/// own proposal. Event counters use atomics because many cells may report the
/// same event category.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(64)))]
pub fn thermal_evaluate(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &[Cell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] proposals: &mut [Cell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] diagnostics: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] air: &[AirCell],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let index = id.x;
    let cell_count = constants.width * constants.height;
    if index >= cell_count || index as usize >= cells.len() || index as usize >= proposals.len() {
        return;
    }
    let x = index % constants.width;
    let y = index / constants.width;
    let mut neighbors = [Cell::default(); 4];
    let mut neighbor_mask = 0_u32;
    if y != 0 {
        neighbors[0] = cells[(index - constants.width) as usize];
        neighbor_mask |= THERMAL_NEIGHBOR_NORTH;
    }
    if x + 1 < constants.width {
        neighbors[1] = cells[(index + 1) as usize];
        neighbor_mask |= THERMAL_NEIGHBOR_EAST;
    }
    if y + 1 < constants.height {
        neighbors[2] = cells[(index + constants.width) as usize];
        neighbor_mask |= THERMAL_NEIGHBOR_SOUTH;
    }
    if x != 0 {
        neighbors[3] = cells[(index - 1) as usize];
        neighbor_mask |= THERMAL_NEIGHBOR_WEST;
    }
    let air_width = air_extent(constants.width);
    let air_index = (y / AIR_SCALE) * air_width + x / AIR_SCALE;
    let local_pressure = if (air_index as usize) < air.len() {
        air[air_index as usize].pressure
    } else {
        0.0
    };
    let result = evaluate_thermal_cell_at_pressure(
        cells[index as usize],
        neighbors,
        neighbor_mask,
        local_pressure,
    );
    proposals[index as usize] = result.cell;

    if result.events & THERMAL_EVENT_REPAIRED_OR_CLAMPED != 0 {
        increment_diagnostic(diagnostics, 0);
    }
    if result.events & THERMAL_EVENT_PHASE_TRANSITION != 0 {
        increment_diagnostic(diagnostics, 1);
    }
    if result.events & THERMAL_EVENT_IGNITION != 0 {
        increment_diagnostic(diagnostics, 2);
    }
    if result.events & THERMAL_EVENT_EXTINGUISHMENT != 0 {
        increment_diagnostic(diagnostics, 3);
    }
    if result.events & THERMAL_EVENT_BURNOUT != 0 {
        increment_diagnostic(diagnostics, 4);
    }
}

/// Builds obstruction and source state while copying canonical air A into B.
///
/// Stable Cells provide walls and the old side of Oil ignition, while the
/// completely evaluated packed proposal snapshot provides ordinary sources
/// and the new side of that transition. Every invocation fully overwrites one
/// packed AirCell and one mask word.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(8, 8)))]
pub fn air_sources(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &[Cell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] proposals: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] air_a: &[AirCell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] air_b: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] obstruction: &mut [u32],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let air_width = air_extent(constants.width);
    let air_height = air_extent(constants.height);
    if id.x >= air_width || id.y >= air_height {
        return;
    }
    let air_index = id.y * air_width + id.x;
    let output_word = air_index as usize * 4;
    if output_word + 3 >= air_b.len() || air_index as usize >= obstruction.len() {
        return;
    }

    let origin_x = id.x * AIR_SCALE;
    let origin_y = id.y * AIR_SCALE;
    let mut sources = AirSourceAccumulator::default();
    let mut local_y = 0_u32;
    while local_y < AIR_SCALE {
        let y = origin_y + local_y;
        if y < constants.height {
            let mut local_x = 0_u32;
            while local_x < AIR_SCALE {
                let x = origin_x + local_x;
                if x < constants.width {
                    let cell_index = y * constants.width + x;
                    if (cell_index as usize) < cells.len() {
                        sources = accumulate_air_source(
                            sources,
                            cells[cell_index as usize],
                            read_packed_cell(proposals, cell_index),
                        );
                    }
                }
                local_x += 1;
            }
        }
        local_y += 1;
    }

    let open_boundary = is_open_air_boundary(id.x, id.y, air_width, air_height);
    let input = read_air_cell(air_a, air_index);
    let output = update_air_sources(input, sources, open_boundary);
    write_packed_air_cell(air_b, air_index, output);
    obstruction[air_index as usize] = if sources.ordinary_walls != 0 {
        AIR_OBSTRUCTION_BLOCKED
    } else {
        0
    };
}

/// Commits the complete proposal snapshot to the authoritative cell grid.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(64)))]
pub fn thermal_commit(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &mut [Cell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] proposals: &[u32],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let index = id.x as usize;
    let proposal_word = index * 4;
    if index >= (constants.width * constants.height) as usize
        || index >= cells.len()
        || proposal_word + 3 >= proposals.len()
    {
        return;
    }
    cells[index].material_id = proposals[proposal_word];
    cells[index].flags_lifetime = proposals[proposal_word + 1];
    cells[index].temperature = f32::from_bits(proposals[proposal_word + 2]);
    cells[index].aux = proposals[proposal_word + 3];
}

/// Updates pressure from the stable B velocity divergence into packed A.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(8, 8)))]
pub fn air_pressure(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] air_b: &[AirCell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] air_a: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] obstruction: &[u32],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let air_width = air_extent(constants.width);
    let air_height = air_extent(constants.height);
    if !air_output_is_owned(id.x, id.y, air_width, air_height, air_a) {
        return;
    }
    let air_index = id.y * air_width + id.x;
    let mut neighbors = [AirCell::default(); 4];
    let mut neighbor_mask = 0_u32;
    let mut blocked_neighbor_mask = 0_u32;
    read_cardinal_air_stencil(
        air_b,
        obstruction,
        id.x,
        id.y,
        air_width,
        air_height,
        &mut neighbors,
        &mut neighbor_mask,
        &mut blocked_neighbor_mask,
    );
    let output = update_air_pressure(
        read_air_cell(air_b, air_index),
        neighbors,
        neighbor_mask,
        blocked_neighbor_mask,
        air_cell_is_blocked(obstruction, air_index),
        is_open_air_boundary(id.x, id.y, air_width, air_height),
    );
    write_packed_air_cell(air_a, air_index, output);
}

/// Updates pressure-gradient velocity and buoyancy from stable A into packed B.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(8, 8)))]
pub fn air_velocity(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] air_a: &[AirCell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] air_b: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] obstruction: &[u32],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let air_width = air_extent(constants.width);
    let air_height = air_extent(constants.height);
    if !air_output_is_owned(id.x, id.y, air_width, air_height, air_b) {
        return;
    }
    let air_index = id.y * air_width + id.x;
    let mut neighbors = [AirCell::default(); 4];
    let mut neighbor_mask = 0_u32;
    let mut blocked_neighbor_mask = 0_u32;
    read_cardinal_air_stencil(
        air_a,
        obstruction,
        id.x,
        id.y,
        air_width,
        air_height,
        &mut neighbors,
        &mut neighbor_mask,
        &mut blocked_neighbor_mask,
    );
    let output = update_air_velocity(
        read_air_cell(air_a, air_index),
        neighbors,
        neighbor_mask,
        blocked_neighbor_mask,
        air_cell_is_blocked(obstruction, air_index),
        is_open_air_boundary(id.x, id.y, air_width, air_height),
    );
    write_packed_air_cell(air_b, air_index, output);
}

/// Diffuses and backward-advects stable B into canonical packed A.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(8, 8)))]
pub fn air_transport(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] air_b: &[AirCell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] air_a: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] obstruction: &[u32],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let air_width = air_extent(constants.width);
    let air_height = air_extent(constants.height);
    if !air_output_is_owned(id.x, id.y, air_width, air_height, air_a) {
        return;
    }
    let air_index = id.y * air_width + id.x;
    let mut stencil = [AirCell::default(); 9];
    let mut valid_mask = 0_u32;
    let mut blocked_mask = 0_u32;
    read_transport_air_stencil(
        air_b,
        obstruction,
        id.x,
        id.y,
        air_width,
        air_height,
        &mut stencil,
        &mut valid_mask,
        &mut blocked_mask,
    );
    let output = update_air_transport(
        stencil,
        valid_mask,
        blocked_mask,
        air_cell_is_blocked(obstruction, air_index),
        is_open_air_boundary(id.x, id.y, air_width, air_height),
    );
    write_packed_air_cell(air_a, air_index, output);
}

/// Counts committed burning, hot, and cold cells for host diagnostics.
#[cfg(target_arch = "spirv")]
#[spirv(compute(threads(64)))]
pub fn thermal_diagnostics(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &[Cell],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] diagnostics: &mut [u32],
    #[spirv(push_constant)] constants: &SimPushConstants,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let index = id.x as usize;
    if index >= (constants.width * constants.height) as usize || index >= cells.len() {
        return;
    }
    let cell = cells[index];
    if thermal_cell_is_burning(cell) {
        increment_diagnostic(diagnostics, 5);
    }
    if thermal_cell_is_hot(cell) {
        increment_diagnostic(diagnostics, 6);
    }
    if thermal_cell_is_cold(cell) {
        increment_diagnostic(diagnostics, 7);
    }
}

#[cfg(target_arch = "spirv")]
fn increment_diagnostic(diagnostics: &mut [u32], slot: usize) {
    if slot >= diagnostics.len() {
        return;
    }
    // SAFETY: `slot` is bounds-checked in the declared storage buffer,
    // QueueFamily scope covers all invocations on the simulation's sole queue,
    // and acquire-release uniform-memory semantics make the commutative final
    // count visible after graph completion.
    unsafe {
        atomic_i_add::<
            u32,
            { Scope::QueueFamily as u32 },
            {
                Semantics::ACQUIRE_RELEASE
                    .union(Semantics::UNIFORM_MEMORY)
                    .bits()
            },
        >(&mut diagnostics[slot], 1)
    };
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] air: &[AirCell],
    #[spirv(push_constant)] constants: &PresentationPushConstants,
    #[spirv(frag_coord)] fragment_coordinate: Vec4,
    output: &mut Vec4,
) {
    let index = presentation_cell_index(constants, [fragment_coordinate.x, fragment_coordinate.y]);
    if index != PRESENTATION_OUTSIDE_GRID && (index as usize) < cells.len() {
        let x = index % constants.grid_width;
        let y = index / constants.grid_width;
        let air_width = air_extent(constants.grid_width);
        let air_index = (y / AIR_SCALE) * air_width + x / AIR_SCALE;
        let local_air = read_air_cell(air, air_index);
        *output = Vec4::from_array(presentation_cell_color(
            cells[index as usize],
            local_air,
            constants.field_mode,
        ));
    } else {
        *output = packed_rgba_to_vec4(PRESENTATION_BACKGROUND_RGBA8);
    }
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
fn read_air_cell(air: &[AirCell], index: u32) -> AirCell {
    if (index as usize) < air.len() {
        air[index as usize]
    } else {
        AirCell::default()
    }
}

// Air sources pair a typed stable Cell buffer with the physically identical
// proposal buffer viewed as u32 words, preserving the frozen alpha-toolchain
// interface workaround without changing either buffer's ABI.
#[cfg(target_arch = "spirv")]
fn read_packed_cell(cells: &[u32], index: u32) -> Cell {
    let word = index as usize * 4;
    if word + 3 >= cells.len() {
        return Cell::default();
    }
    Cell {
        material_id: cells[word],
        flags_lifetime: cells[word + 1],
        temperature: f32::from_bits(cells[word + 2]),
        aux: cells[word + 3],
    }
}

// The pinned rust-gpu alpha can drop entry points that expose separate typed
// input and output runtime arrays of the same aggregate. Destination AirCell
// buffers therefore remain physically 16-byte records but are written through
// four packed u32 words, matching the established thermal-commit workaround.
#[cfg(target_arch = "spirv")]
fn write_packed_air_cell(air: &mut [u32], index: u32, cell: AirCell) {
    let word = index as usize * 4;
    if word + 3 >= air.len() {
        return;
    }
    air[word] = cell.pressure.to_bits();
    air[word + 1] = cell.velocity_x.to_bits();
    air[word + 2] = cell.velocity_y.to_bits();
    air[word + 3] = cell.ambient_temperature.to_bits();
}

#[cfg(target_arch = "spirv")]
fn is_open_air_boundary(x: u32, y: u32, width: u32, height: u32) -> bool {
    width == 0 || height == 0 || x == 0 || y == 0 || x == width - 1 || y == height - 1
}

#[cfg(target_arch = "spirv")]
fn air_output_is_owned(x: u32, y: u32, width: u32, height: u32, output: &[u32]) -> bool {
    if x >= width || y >= height {
        return false;
    }
    let word = (y * width + x) as usize * 4;
    word + 3 < output.len()
}

#[cfg(target_arch = "spirv")]
fn air_cell_is_blocked(obstruction: &[u32], index: u32) -> bool {
    (index as usize) < obstruction.len()
        && obstruction[index as usize] & AIR_OBSTRUCTION_BLOCKED != 0
}

#[cfg(target_arch = "spirv")]
#[allow(clippy::too_many_arguments)]
fn read_cardinal_air_stencil(
    air: &[AirCell],
    obstruction: &[u32],
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    neighbors: &mut [AirCell; 4],
    neighbor_mask: &mut u32,
    blocked_neighbor_mask: &mut u32,
) {
    if y != 0 {
        load_cardinal_air_tap(
            air,
            obstruction,
            (y - 1) * width + x,
            0,
            AIR_NEIGHBOR_NORTH,
            neighbors,
            neighbor_mask,
            blocked_neighbor_mask,
        );
    }
    if x + 1 < width {
        load_cardinal_air_tap(
            air,
            obstruction,
            y * width + x + 1,
            1,
            AIR_NEIGHBOR_EAST,
            neighbors,
            neighbor_mask,
            blocked_neighbor_mask,
        );
    }
    if y + 1 < height {
        load_cardinal_air_tap(
            air,
            obstruction,
            (y + 1) * width + x,
            2,
            AIR_NEIGHBOR_SOUTH,
            neighbors,
            neighbor_mask,
            blocked_neighbor_mask,
        );
    }
    if x != 0 {
        load_cardinal_air_tap(
            air,
            obstruction,
            y * width + x - 1,
            3,
            AIR_NEIGHBOR_WEST,
            neighbors,
            neighbor_mask,
            blocked_neighbor_mask,
        );
    }
}

#[cfg(target_arch = "spirv")]
#[allow(clippy::too_many_arguments)]
fn load_cardinal_air_tap(
    air: &[AirCell],
    obstruction: &[u32],
    index: u32,
    slot: usize,
    bit: u32,
    neighbors: &mut [AirCell; 4],
    neighbor_mask: &mut u32,
    blocked_neighbor_mask: &mut u32,
) {
    if (index as usize) >= air.len() {
        return;
    }
    neighbors[slot] = air[index as usize];
    *neighbor_mask |= bit;
    if air_cell_is_blocked(obstruction, index) {
        *blocked_neighbor_mask |= bit;
    }
}

#[cfg(target_arch = "spirv")]
#[allow(clippy::too_many_arguments)]
fn read_transport_air_stencil(
    air: &[AirCell],
    obstruction: &[u32],
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    stencil: &mut [AirCell; 9],
    valid_mask: &mut u32,
    blocked_mask: &mut u32,
) {
    if y != 0 {
        if x != 0 {
            load_transport_air_tap(
                air,
                obstruction,
                (y - 1) * width + x - 1,
                0,
                stencil,
                valid_mask,
                blocked_mask,
            );
        }
        load_transport_air_tap(
            air,
            obstruction,
            (y - 1) * width + x,
            1,
            stencil,
            valid_mask,
            blocked_mask,
        );
        if x + 1 < width {
            load_transport_air_tap(
                air,
                obstruction,
                (y - 1) * width + x + 1,
                2,
                stencil,
                valid_mask,
                blocked_mask,
            );
        }
    }
    if x != 0 {
        load_transport_air_tap(
            air,
            obstruction,
            y * width + x - 1,
            3,
            stencil,
            valid_mask,
            blocked_mask,
        );
    }
    load_transport_air_tap(
        air,
        obstruction,
        y * width + x,
        4,
        stencil,
        valid_mask,
        blocked_mask,
    );
    if x + 1 < width {
        load_transport_air_tap(
            air,
            obstruction,
            y * width + x + 1,
            5,
            stencil,
            valid_mask,
            blocked_mask,
        );
    }
    if y + 1 < height {
        if x != 0 {
            load_transport_air_tap(
                air,
                obstruction,
                (y + 1) * width + x - 1,
                6,
                stencil,
                valid_mask,
                blocked_mask,
            );
        }
        load_transport_air_tap(
            air,
            obstruction,
            (y + 1) * width + x,
            7,
            stencil,
            valid_mask,
            blocked_mask,
        );
        if x + 1 < width {
            load_transport_air_tap(
                air,
                obstruction,
                (y + 1) * width + x + 1,
                8,
                stencil,
                valid_mask,
                blocked_mask,
            );
        }
    }
}

#[cfg(target_arch = "spirv")]
#[allow(clippy::too_many_arguments)]
fn load_transport_air_tap(
    air: &[AirCell],
    obstruction: &[u32],
    index: u32,
    slot: usize,
    stencil: &mut [AirCell; 9],
    valid_mask: &mut u32,
    blocked_mask: &mut u32,
) {
    if (index as usize) >= air.len() {
        return;
    }
    stencil[slot] = air[index as usize];
    *valid_mask |= 1_u32 << slot;
    if air_cell_is_blocked(obstruction, index) {
        *blocked_mask |= 1_u32 << slot;
    }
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
