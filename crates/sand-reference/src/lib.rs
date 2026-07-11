//! Test-only scalar reference rules. This crate is never used by the runtime.

use sand_shared::{AirCell, Cell, MaterialId};

mod activity;

pub use activity::{ACTIVITY_TILE_SIZE, ActivityOrderError, ActivityPlan};

const EMPTY: u32 = 0;
const SOLID: u32 = 1;
const POWDER: u32 = 2;
const LIQUID: u32 = 3;
const GAS: u32 = 4;

const LIFETIME_MASK: u32 = 0x0000_ffff;
const REPAIRED_OR_CLAMPED: u32 = 1 << 29;
const BURNING: u32 = 1 << 30;
const THERMAL_INITIALIZED: u32 = 1 << 31;
const GENERIC_FLAGS: u32 = 0x1fff_0000;
const MIN_TEMPERATURE: f32 = -200.0;
const MAX_TEMPERATURE: f32 = 2_000.0;
const ROOM_RELAXATION: f32 = 1023.0 / 1024.0;

/// Independently duplicated Phase 7 fine-to-coarse air scale.
pub const AIR_SCALE: u32 = 4;
/// Independently duplicated minimum pressure.
pub const AIR_PRESSURE_MIN: f32 = -32.0;
/// Independently duplicated maximum pressure.
pub const AIR_PRESSURE_MAX: f32 = 32.0;
/// Independently duplicated minimum velocity component.
pub const AIR_VELOCITY_MIN: f32 = -4.0;
/// Independently duplicated maximum velocity component.
pub const AIR_VELOCITY_MAX: f32 = 4.0;

const PRESSURE_LOSS: f32 = 255.0 / 256.0;
const VELOCITY_LOSS: f32 = 63.0 / 64.0;
const DIVERGENCE_TO_PRESSURE: f32 = 1.0 / 4.0;
const PRESSURE_TO_VELOCITY: f32 = 1.0 / 4.0;
const AIR_DIFFUSION: f32 = 1.0 / 32.0;
const AMBIENT_DIFFUSION: f32 = 1.0 / 64.0;
const BACKTRACE_SCALE: f32 = 1.0 / 8.0;
const ADVECTION_MIX: f32 = 1.0 / 4.0;
const AMBIENT_CAPACITY: f32 = 16.0;
const OBSTRUCTED: u32 = 1;
const FAN_TAG: u32 = 0x464e_0000;
const FAN_TAG_MASK: u32 = 0xffff_0000;

const AIR_AXIS_ORDER_DOMAIN: u32 = 0x243f_6a88;
const AIR_X_TOP_DOMAIN: u32 = 0x85a3_08d3;
const AIR_X_BOTTOM_DOMAIN: u32 = 0x1319_8a2e;
const AIR_Y_LEFT_DOMAIN: u32 = 0x0370_7344;
const AIR_Y_RIGHT_DOMAIN: u32 = 0xa409_3822;

/// Independent scalar implementation of the production counter stream.
///
/// This deliberately duplicates the specified arithmetic instead of calling
/// `sand_shared`, so differential tests can detect production RNG drift.
pub const fn reference_counter_random(index: u32, tick: u32, partition: u32, seed: u32) -> u32 {
    let mut word = index ^ tick.wrapping_mul(0x9e37_79b9) ^ partition.wrapping_mul(0x85eb_ca6b);
    let mut key = seed ^ tick.rotate_left(13) ^ partition.rotate_right(7);
    let mut round = 0;
    while round < 6 {
        let product = word.wrapping_mul(0xd256_d193);
        word = product ^ product.rotate_right(15) ^ key;
        key = key.wrapping_add(0x9e37_79b9);
        round += 1;
    }
    word
}

/// Independently applies the Phase 4 rule to a row-major 2×2 block.
pub fn update_matter_block(mut cells: [Cell; 4], random: u32) -> [Cell; 4] {
    let mut moved = 0_u8;
    reference_matter_after_advection(&mut cells, &mut moved, random);
    cells
}

/// Applies the independent Phase 7 air-advection pre-pass and Phase 6 matter rule.
pub fn update_matter_block_with_air(mut cells: [Cell; 4], random: u32, air: AirCell) -> [Cell; 4] {
    let mut moved = 0_u8;
    reference_air_advection(&mut cells, &mut moved, random, repaired_air(air));
    reference_matter_after_advection(&mut cells, &mut moved, random);
    cells
}

fn reference_matter_after_advection(cells: &mut [Cell; 4], moved: &mut u8, random: u32) {
    let first_column = (random & 1) as usize;

    if !reference_surface_circulation(cells, moved, first_column) {
        reference_surface_circulation(cells, moved, 1 - first_column);
    }

    reference_vertical(cells, moved, first_column);
    reference_vertical(cells, moved, 1 - first_column);

    let first_diagonal = ((random >> 1) & 1) as usize;
    reference_free_fall_diagonal(cells, moved, first_diagonal);
    reference_free_fall_diagonal(cells, moved, 1 - first_diagonal);
    reference_rise_diagonal(cells, moved, first_diagonal);
    reference_rise_diagonal(cells, moved, 1 - first_diagonal);

    if reference_packed_liquid_block(*cells)
        && !reference_density_exchange(cells, moved, first_diagonal)
    {
        reference_density_exchange(cells, moved, 1 - first_diagonal);
    }

    let lateral_random = reference_hash(random ^ 0xA511_E9B3);
    let rows = if random & 4 == 0 {
        [(2, 3), (0, 1)]
    } else {
        [(0, 1), (2, 3)]
    };
    reference_lateral(cells, moved, rows[0].0, rows[0].1, lateral_random);
    reference_lateral(
        cells,
        moved,
        rows[1].0,
        rows[1].1,
        lateral_random.rotate_left(11),
    );
}

fn reference_air_advection(cells: &mut [Cell; 4], moved: &mut u8, random: u32, air: AirCell) {
    let order = reference_hash(random ^ AIR_AXIS_ORDER_DOMAIN);
    let horizontal_first = if air.velocity_x.abs() > air.velocity_y.abs() {
        true
    } else if air.velocity_y.abs() > air.velocity_x.abs() {
        false
    } else {
        order & 1 == 0
    };
    if horizontal_first {
        reference_air_horizontal(cells, moved, air.velocity_x, random, order);
        reference_air_vertical(cells, moved, air.velocity_y, random, order);
    } else {
        reference_air_vertical(cells, moved, air.velocity_y, random, order);
        reference_air_horizontal(cells, moved, air.velocity_x, random, order);
    }
}

fn reference_air_horizontal(
    cells: &mut [Cell; 4],
    moved: &mut u8,
    velocity: f32,
    random: u32,
    order: u32,
) {
    if velocity == 0.0 {
        return;
    }
    let rows = if order & 2 == 0 { [0, 1] } else { [1, 0] };
    let words = [
        reference_hash(random ^ AIR_X_TOP_DOMAIN),
        reference_hash(random ^ AIR_X_BOTTOM_DOMAIN),
    ];
    for row in rows {
        let left = row * 2;
        let right = left + 1;
        let (source, destination) = if velocity > 0.0 {
            (left, right)
        } else {
            (right, left)
        };
        reference_air_swap(cells, moved, source, destination, velocity, words[row]);
    }
}

fn reference_air_vertical(
    cells: &mut [Cell; 4],
    moved: &mut u8,
    velocity: f32,
    random: u32,
    order: u32,
) {
    if velocity == 0.0 {
        return;
    }
    let columns = if order & 4 == 0 { [0, 1] } else { [1, 0] };
    let words = [
        reference_hash(random ^ AIR_Y_LEFT_DOMAIN),
        reference_hash(random ^ AIR_Y_RIGHT_DOMAIN),
    ];
    for column in columns {
        let top = column;
        let bottom = column + 2;
        let (source, destination) = if velocity > 0.0 {
            (top, bottom)
        } else {
            (bottom, top)
        };
        reference_air_swap(cells, moved, source, destination, velocity, words[column]);
    }
}

fn reference_air_swap(
    cells: &mut [Cell; 4],
    moved: &mut u8,
    source: usize,
    destination: usize,
    velocity: f32,
    random: u32,
) {
    if !reference_air_destination(cells[source], cells[destination]) {
        return;
    }
    let threshold = reference_air_threshold(cells[source], velocity);
    if random & 255 < threshold {
        reference_swap(cells, moved, source, destination);
    }
}

fn reference_air_threshold(cell: Cell, velocity: f32) -> u32 {
    let coefficient = match cell.material_id {
        2 => 0.4,
        5 | 6 => 0.6,
        7 | 9 => 0.9,
        8 => 1.0,
        12 => 0.3,
        _ => 0.0,
    };
    (32.0 * velocity.abs() * coefficient).floor().min(256.0) as u32
}

fn reference_air_destination(source: Cell, destination: Cell) -> bool {
    let (Some((source_kind, source_density, _)), Some((destination_kind, destination_density, _))) =
        (properties(source), properties(destination))
    else {
        return false;
    };
    match source_kind {
        POWDER | LIQUID => destination_kind == EMPTY || destination_kind == GAS,
        GAS => {
            destination_kind == EMPTY
                || (destination_kind == GAS && source_density < destination_density)
        }
        _ => false,
    }
}

const fn reference_hash(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^ (value >> 16)
}

/// Encodes the independently specified signed Q3.5 fan target in `Wall.aux`.
pub fn reference_encode_fan_aux(target_x: f32, target_y: f32) -> u32 {
    let x = reference_quantize_fan_component(target_x);
    let y = reference_quantize_fan_component(target_y);
    FAN_TAG | u32::from(x as u8) | (u32::from(y as u8) << 8)
}

/// Decodes a Phase 7 fan tag, leaving every other auxiliary value opaque.
pub fn reference_decode_fan_aux(aux: u32) -> Option<[f32; 2]> {
    if aux & FAN_TAG_MASK != FAN_TAG {
        return None;
    }
    let x = (aux as u8) as i8;
    let y = ((aux >> 8) as u8) as i8;
    Some([f32::from(x) / 32.0, f32::from(y) / 32.0])
}

fn reference_quantize_fan_component(value: f32) -> i8 {
    let bounded = if value.is_nan() { 0.0 } else { value };
    (bounded.clamp(-4.0, 127.0 / 32.0) * 32.0)
        .round()
        .clamp(-128.0, 127.0) as i8
}

fn repaired_air(cell: AirCell) -> AirCell {
    AirCell {
        pressure: repaired_air_component(cell.pressure, AIR_PRESSURE_MIN, AIR_PRESSURE_MAX),
        velocity_x: repaired_air_component(cell.velocity_x, AIR_VELOCITY_MIN, AIR_VELOCITY_MAX),
        velocity_y: repaired_air_component(cell.velocity_y, AIR_VELOCITY_MIN, AIR_VELOCITY_MAX),
        ambient_temperature: repaired_air_component(
            cell.ambient_temperature,
            MIN_TEMPERATURE,
            MAX_TEMPERATURE,
        ),
    }
}

fn repaired_air_component(value: f32, minimum: f32, maximum: f32) -> f32 {
    if value.is_finite() {
        value.clamp(minimum, maximum)
    } else {
        0.0
    }
}

fn properties(cell: Cell) -> Option<(u32, u32, u32)> {
    match cell.material_id {
        0 => Some((EMPTY, 0, 0)),
        1 => Some((SOLID, 255, 0)),
        2 => Some((POWDER, 180, 0)),
        3 => Some((SOLID, 220, 0)),
        4 => Some((SOLID, 240, 0)),
        5 => Some((LIQUID, 100, 256)),
        6 => Some((LIQUID, 80, 96)),
        7 => Some((GAS, 10, 160)),
        8 => Some((GAS, 4, 224)),
        9 => Some((GAS, 1, 224)),
        10 => Some((SOLID, 180, 0)),
        11 => Some((SOLID, 115, 0)),
        12 => Some((LIQUID, 210, 24)),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct ThermalProperties {
    capacity: f32,
    conductivity: f32,
}

fn thermal_properties(material_id: u32) -> Option<ThermalProperties> {
    let values = match material_id {
        1 => (4.0, 0.05),
        2 => (0.8, 0.10),
        3 => (1.0, 0.20),
        4 => (0.5, 0.50),
        5 => (4.0, 0.30),
        6 => (2.0, 0.10),
        7 => (1.0, 0.08),
        8 => (2.0, 0.12),
        9 => (1.5, 0.35),
        10 => (1.5, 0.25),
        11 => (2.0, 0.25),
        12 => (2.0, 0.30),
        _ => return None,
    };
    Some(ThermalProperties {
        capacity: values.0,
        conductivity: values.1,
    })
}

fn finite_temperature(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(MIN_TEMPERATURE, MAX_TEMPERATURE)
    }
}

fn repair_cell_temperature(cell: &mut Cell) {
    let repaired = finite_temperature(cell.temperature);
    if repaired.to_bits() != cell.temperature.to_bits() {
        cell.flags_lifetime |= REPAIRED_OR_CLAMPED;
        cell.temperature = repaired;
    }
}

fn conduct_pair(left: &mut Cell, right: &mut Cell) {
    repair_cell_temperature(left);
    repair_cell_temperature(right);
    let (Some(a), Some(b)) = (
        thermal_properties(left.material_id),
        thermal_properties(right.material_id),
    ) else {
        return;
    };
    let denominator = a.capacity + b.capacity;
    let equilibrium =
        (a.capacity * left.temperature + b.capacity * right.temperature) / denominator;
    let alpha = a.conductivity.min(b.conductivity);
    left.temperature += alpha * (equilibrium - left.temperature);
    right.temperature += alpha * (equilibrium - right.temperature);
    repair_cell_temperature(left);
    repair_cell_temperature(right);
}

fn initialized_phase_six(mut cell: Cell) -> Option<Cell> {
    if cell.flags_lifetime & THERMAL_INITIALIZED != 0 {
        return None;
    }
    let (temperature, life) = match cell.material_id {
        7 => (200.0, 120),
        8 => (100.0, 0),
        9 => (780.0, 48),
        10 => (0.0, 0),
        11 => (-40.0, 0),
        12 => (1_180.0, 0),
        _ => return None,
    };
    cell.temperature = temperature;
    cell.flags_lifetime = (cell.flags_lifetime & GENERIC_FLAGS) | THERMAL_INITIALIZED | life;
    Some(cell)
}

fn lifetime(cell: Cell) -> u32 {
    cell.flags_lifetime & LIFETIME_MASK
}

fn with_thermal_state(mut cell: Cell, material: MaterialId, life: u32, burning: bool) -> Cell {
    cell.material_id = material as u32;
    cell.flags_lifetime &= GENERIC_FLAGS;
    if material as u32 >= MaterialId::Smoke as u32 && material as u32 <= MaterialId::Lava as u32 {
        cell.flags_lifetime |= THERMAL_INITIALIZED;
    }
    cell.flags_lifetime |= life.min(LIFETIME_MASK) | if burning { BURNING } else { 0 };
    cell
}

fn normalize_thermal_flags(mut cell: Cell) -> Cell {
    let generic = cell.flags_lifetime & GENERIC_FLAGS;
    cell.flags_lifetime = match cell.material_id {
        7 | 9 => generic | THERMAL_INITIALIZED | lifetime(cell),
        10 => {
            let burning = cell.flags_lifetime & BURNING;
            let life = if burning != 0 { lifetime(cell) } else { 0 };
            generic | THERMAL_INITIALIZED | burning | life
        }
        8 | 11 | 12 => generic | THERMAL_INITIALIZED,
        0..=6 => generic,
        _ => cell.flags_lifetime,
    };
    cell
}

fn canonical_empty() -> Cell {
    Cell::default()
}

fn has_material(neighbors: &[Cell], first: MaterialId, second: Option<MaterialId>) -> bool {
    neighbors.iter().any(|neighbor| {
        neighbor.material_id == first as u32
            || second.is_some_and(|material| neighbor.material_id == material as u32)
    })
}

fn count_materials(neighbors: &[Cell], first: MaterialId, second: MaterialId) -> usize {
    neighbors
        .iter()
        .filter(|neighbor| {
            neighbor.material_id == first as u32 || neighbor.material_id == second as u32
        })
        .count()
}

fn evaluate_cell(cell: Cell, neighbors: &[Cell]) -> Cell {
    evaluate_cell_with_air(cell, neighbors, 0.0, true)
}

fn evaluate_phase_seven_cell(cell: Cell, neighbors: &[Cell], pressure: f32) -> Cell {
    evaluate_cell_with_air(cell, neighbors, pressure, false)
}

fn evaluate_cell_with_air(
    mut cell: Cell,
    neighbors: &[Cell],
    pressure: f32,
    apply_room_bath: bool,
) -> Cell {
    repair_cell_temperature(&mut cell);
    cell.flags_lifetime &= !REPAIRED_OR_CLAMPED;
    if let Some(initialized) = initialized_phase_six(cell) {
        return initialized;
    }
    cell = normalize_thermal_flags(cell);
    let pressure = repaired_air_component(pressure, AIR_PRESSURE_MIN, AIR_PRESSURE_MAX);
    let pressure_shift = 2.0 * pressure;

    let touches_quenchant = has_material(neighbors, MaterialId::Water, Some(MaterialId::Ice));
    let touches_igniter = has_material(neighbors, MaterialId::Fire, Some(MaterialId::Lava));
    cell = match cell.material_id {
        3 if cell.temperature >= 1_080.0 => with_thermal_state(cell, MaterialId::Lava, 0, false),
        5 if has_material(neighbors, MaterialId::Lava, None) => {
            cell.temperature = cell.temperature.max(100.0);
            with_thermal_state(cell, MaterialId::Steam, 0, false)
        }
        5 if cell.temperature <= -20.0 => with_thermal_state(cell, MaterialId::Ice, 0, false),
        5 if cell.temperature >= 80.0 + pressure_shift => {
            with_thermal_state(cell, MaterialId::Steam, 0, false)
        }
        6 if cell.temperature >= 180.0 || (touches_igniter && cell.temperature >= 60.0) => {
            cell.temperature = cell.temperature.max(780.0);
            with_thermal_state(cell, MaterialId::Fire, 80, false)
        }
        7 if cell.temperature >= 430.0 => {
            cell.temperature = cell.temperature.max(780.0);
            with_thermal_state(cell, MaterialId::Fire, 32, false)
        }
        7 if lifetime(cell) <= 1 => canonical_empty(),
        7 => with_thermal_state(cell, MaterialId::Smoke, lifetime(cell) - 1, false),
        8 if cell.temperature <= 78.0 + pressure_shift => {
            with_thermal_state(cell, MaterialId::Water, 0, false)
        }
        9 if touches_quenchant || cell.temperature < 620.0 || lifetime(cell) <= 1 => {
            cell.temperature = 200.0;
            with_thermal_state(cell, MaterialId::Smoke, 120, false)
        }
        9 => {
            cell.temperature = cell.temperature.max(780.0);
            with_thermal_state(cell, MaterialId::Fire, lifetime(cell) - 1, false)
        }
        10 if cell.flags_lifetime & BURNING != 0 && touches_quenchant => {
            with_thermal_state(cell, MaterialId::Wood, 0, false)
        }
        10 if cell.flags_lifetime & BURNING != 0 && lifetime(cell) <= 1 => {
            cell.temperature = cell.temperature.max(780.0);
            with_thermal_state(cell, MaterialId::Fire, 24, false)
        }
        10 if cell.flags_lifetime & BURNING != 0 => {
            cell.temperature = cell.temperature.max(700.0);
            with_thermal_state(cell, MaterialId::Wood, lifetime(cell) - 1, true)
        }
        10 if cell.temperature >= 280.0 || (touches_igniter && cell.temperature >= 100.0) => {
            cell.temperature = cell.temperature.max(700.0);
            with_thermal_state(cell, MaterialId::Wood, 160, true)
        }
        10 => with_thermal_state(cell, MaterialId::Wood, 0, false),
        11 if has_material(neighbors, MaterialId::Lava, None) => {
            cell.temperature = cell.temperature.max(100.0);
            with_thermal_state(cell, MaterialId::Steam, 0, false)
        }
        11 if cell.temperature >= -18.0 => with_thermal_state(cell, MaterialId::Water, 0, false),
        12 if count_materials(neighbors, MaterialId::Water, MaterialId::Ice) >= 3 => {
            with_thermal_state(cell, MaterialId::Stone, 0, false)
        }
        12 if cell.temperature <= 880.0 => with_thermal_state(cell, MaterialId::Stone, 0, false),
        _ => cell,
    };

    let source = cell.material_id == MaterialId::Fire as u32
        || cell.material_id == MaterialId::Lava as u32
        || (cell.material_id == MaterialId::Wood as u32 && cell.flags_lifetime & BURNING != 0);
    let active_occupied =
        cell.material_id > MaterialId::Empty as u32 && cell.material_id < MaterialId::Spark as u32;
    if apply_room_bath && active_occupied && !source {
        cell.temperature = finite_temperature(cell.temperature * ROOM_RELAXATION);
    }
    cell
}

fn reference_can_fall_vertically(source: Cell, destination: Cell) -> bool {
    let (Some((source_kind, source_density, _)), Some((destination_kind, destination_density, _))) =
        (properties(source), properties(destination))
    else {
        return false;
    };
    (source_kind == POWDER || source_kind == LIQUID)
        && (destination_kind == EMPTY
            || destination_kind == GAS
            || (source_kind == POWDER
                && destination_kind == LIQUID
                && source_density > destination_density))
}

fn reference_can_fall_diagonally(source: Cell, destination: Cell) -> bool {
    let (Some((source_kind, source_density, _)), Some((destination_kind, destination_density, _))) =
        (properties(source), properties(destination))
    else {
        return false;
    };
    (source_kind == POWDER || source_kind == LIQUID)
        && (destination_kind == EMPTY
            || destination_kind == GAS
            || (source_kind == POWDER
                && destination_kind == LIQUID
                && source_density > destination_density))
}

fn reference_can_rise(source: Cell, destination: Cell) -> bool {
    let (Some((source_kind, source_density, _)), Some((destination_kind, destination_density, _))) =
        (properties(source), properties(destination))
    else {
        return false;
    };
    source_kind == GAS
        && (destination_kind == EMPTY
            || (destination_kind == GAS && source_density < destination_density)
            || ((destination_kind == POWDER || destination_kind == LIQUID)
                && destination_density > source_density))
}

fn reference_can_spread(source: Cell, destination: Cell, random: u32) -> bool {
    let (Some((source_kind, _, dispersion)), Some((destination_kind, _, _))) =
        (properties(source), properties(destination))
    else {
        return false;
    };
    (source_kind == LIQUID || source_kind == GAS)
        && (destination_kind == EMPTY || (source_kind == LIQUID && destination_kind == GAS))
        && (random & 255) < dispersion
}

fn reference_vertical(cells: &mut [Cell; 4], moved: &mut u8, column: usize) {
    let bottom = column + 2;
    if reference_can_fall_vertically(cells[column], cells[bottom]) {
        reference_swap(cells, moved, column, bottom);
    } else if reference_can_rise(cells[bottom], cells[column]) {
        reference_swap(cells, moved, bottom, column);
    }
}

fn reference_free_fall_diagonal(cells: &mut [Cell; 4], moved: &mut u8, column: usize) {
    let bottom = column + 2;
    let target = (1 - column) + 2;
    if !reference_can_fall_vertically(cells[column], cells[bottom])
        && reference_can_fall_diagonally(cells[column], cells[target])
    {
        reference_swap(cells, moved, column, target);
    }
}

fn reference_rise_diagonal(cells: &mut [Cell; 4], moved: &mut u8, column: usize) {
    let bottom = column + 2;
    let target = 1 - column;
    if !reference_can_rise(cells[bottom], cells[column])
        && reference_can_rise(cells[bottom], cells[target])
    {
        reference_swap(cells, moved, bottom, target);
    }
}

fn reference_lateral(
    cells: &mut [Cell; 4],
    moved: &mut u8,
    left: usize,
    right: usize,
    random: u32,
) {
    if reference_can_spread(cells[left], cells[right], random) {
        reference_swap(cells, moved, left, right);
    } else if reference_can_spread(cells[right], cells[left], random) {
        reference_swap(cells, moved, right, left);
    }
}

fn reference_surface_circulation(
    cells: &mut [Cell; 4],
    moved: &mut u8,
    dense_column: usize,
) -> bool {
    let surface = 1 - dense_column;
    let directly_below = dense_column + 2;
    let reservoir = surface + 2;
    let (
        Some((dense_kind, dense_density, _)),
        Some((surface_kind, _, _)),
        Some((direct_kind, direct_density, _)),
        Some((reservoir_kind, reservoir_density, _)),
    ) = (
        properties(cells[dense_column]),
        properties(cells[surface]),
        properties(cells[directly_below]),
        properties(cells[reservoir]),
    )
    else {
        return false;
    };
    if dense_kind != LIQUID
        || (surface_kind != EMPTY && surface_kind != GAS)
        || direct_kind != LIQUID
        || reservoir_kind != LIQUID
        || cells[directly_below].material_id != cells[reservoir].material_id
        || dense_density <= direct_density
        || dense_density <= reservoir_density
    {
        return false;
    }

    let positions =
        (1_u8 << dense_column) | (1_u8 << surface) | (1_u8 << directly_below) | (1_u8 << reservoir);
    if *moved & positions != 0 {
        return false;
    }
    let dense = cells[dense_column];
    let direct = cells[directly_below];
    cells[dense_column] = cells[surface];
    cells[surface] = cells[reservoir];
    cells[directly_below] = dense;
    cells[reservoir] = direct;
    *moved |= positions;
    true
}

fn reference_packed_liquid_block(cells: [Cell; 4]) -> bool {
    cells
        .iter()
        .all(|cell| properties(*cell).is_some_and(|value| value.0 == LIQUID))
}

fn reference_density_exchange(cells: &mut [Cell; 4], moved: &mut u8, dense_column: usize) -> bool {
    let target = (1 - dense_column) + 2;
    let (Some((source_kind, source_density, _)), Some((target_kind, target_density, _))) =
        (properties(cells[dense_column]), properties(cells[target]))
    else {
        return false;
    };
    if source_kind != LIQUID || target_kind != LIQUID || source_density <= target_density {
        return false;
    }
    reference_swap(cells, moved, dense_column, target)
}

fn reference_swap(cells: &mut [Cell; 4], moved: &mut u8, left: usize, right: usize) -> bool {
    let positions = (1_u8 << left) | (1_u8 << right);
    if *moved & positions == 0 {
        cells.swap(left, right);
        *moved |= positions;
        true
    } else {
        false
    }
}

/// Dense scalar world used as the differential oracle for GPU tests.
#[derive(Clone, Debug)]
pub struct World {
    width: u32,
    height: u32,
    cells: Vec<Cell>,
    air_width: u32,
    air_height: u32,
    air_a: Vec<AirCell>,
    air_b: Vec<AirCell>,
    obstruction: Vec<u32>,
}

impl PartialEq for World {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.cells == other.cells
            && self.air_width == other.air_width
            && self.air_height == other.air_height
            && air_slices_equal(&self.air_a, &other.air_a)
            && air_slices_equal(&self.air_b, &other.air_b)
            && self.obstruction == other.obstruction
    }
}

impl World {
    /// Creates an empty world, returning `None` if its allocation size overflows.
    pub fn new(width: u32, height: u32) -> Option<Self> {
        let len = usize::try_from(width.checked_mul(height)?).ok()?;
        let air_width = coarse_extent(width);
        let air_height = coarse_extent(height);
        let air_len = usize::try_from(air_width.checked_mul(air_height)?).ok()?;
        Some(Self {
            width,
            height,
            cells: vec![Cell::default(); len],
            air_width,
            air_height,
            air_a: vec![AirCell::default(); air_len],
            air_b: vec![AirCell::default(); air_len],
            obstruction: vec![0; air_len],
        })
    }

    /// Returns the world width.
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Returns the world height.
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Returns the cell at `(x, y)`, or `None` outside the world.
    pub fn get(&self, x: u32, y: u32) -> Option<Cell> {
        self.index(x, y).map(|index| self.cells[index])
    }

    /// Replaces the cell at `(x, y)` and reports whether it was in bounds.
    pub fn set(&mut self, x: u32, y: u32, cell: Cell) -> bool {
        let Some(index) = self.index(x, y) else {
            return false;
        };
        self.cells[index] = cell;
        true
    }

    /// Returns the dense row-major cells.
    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }

    /// Returns the independently derived coarse-air width.
    pub const fn air_width(&self) -> u32 {
        self.air_width
    }

    /// Returns the independently derived coarse-air height.
    pub const fn air_height(&self) -> u32 {
        self.air_height
    }

    /// Returns canonical row-major atmospheric state at a public tick boundary.
    pub fn air_cells(&self) -> &[AirCell] {
        &self.air_a
    }

    /// Returns the last fully rebuilt row-major obstruction words.
    pub fn obstruction_mask(&self) -> &[u32] {
        &self.obstruction
    }

    /// Returns canonical air at coarse coordinate `(x, y)`.
    pub fn get_air(&self, x: u32, y: u32) -> Option<AirCell> {
        self.air_index(x, y).map(|index| self.air_a[index])
    }

    /// Installs finite bounded canonical air at coarse coordinate `(x, y)`.
    pub fn set_air(&mut self, x: u32, y: u32, air: AirCell) -> bool {
        let Some(index) = self.air_index(x, y) else {
            return false;
        };
        self.air_a[index] = repaired_air(air);
        true
    }

    /// Executes one of the four disjoint 2×2 Margolus partitions in place.
    pub fn apply_partition(&mut self, partition: u32, tick: u32, seed: u32) {
        let offset_x = partition & 1;
        let offset_y = (partition >> 1) & 1;
        if self.width < 2 || self.height < 2 {
            return;
        }

        let mut y = offset_y;
        while y + 1 < self.height {
            let mut x = offset_x;
            while x + 1 < self.width {
                let indices = [
                    self.index_unchecked(x, y),
                    self.index_unchecked(x + 1, y),
                    self.index_unchecked(x, y + 1),
                    self.index_unchecked(x + 1, y + 1),
                ];
                let block = indices.map(|index| self.cells[index]);
                let random = reference_counter_random(indices[0] as u32, tick, partition, seed);
                let updated = update_matter_block(block, random);
                for (index, cell) in indices.into_iter().zip(updated) {
                    self.cells[index] = cell;
                }
                x += 2;
            }
            y += 2;
        }
    }

    /// Executes one matter partition with the previous canonical air velocity.
    pub fn apply_partition_with_air(&mut self, partition: u32, tick: u32, seed: u32) {
        let offset_x = partition & 1;
        let offset_y = (partition >> 1) & 1;
        if self.width < 2 || self.height < 2 {
            return;
        }

        let mut y = offset_y;
        while y + 1 < self.height {
            let mut x = offset_x;
            while x + 1 < self.width {
                let indices = [
                    self.index_unchecked(x, y),
                    self.index_unchecked(x + 1, y),
                    self.index_unchecked(x, y + 1),
                    self.index_unchecked(x + 1, y + 1),
                ];
                let block = indices.map(|index| self.cells[index]);
                let random = reference_counter_random(indices[0] as u32, tick, partition, seed);
                let center_x = x + 1;
                let center_y = y + 1;
                let air_index = self.air_index_for_fine(center_x, center_y);
                let updated = update_matter_block_with_air(block, random, self.air_a[air_index]);
                for (index, cell) in indices.into_iter().zip(updated) {
                    self.cells[index] = cell;
                }
                x += 2;
            }
            y += 2;
        }
    }

    /// Executes one scalar heat-pair color in place.
    ///
    /// Horizontal colors use `axis = 0`; vertical colors use `axis = 1`.
    /// `parity` must be zero or one. Invalid selectors are ignored.
    pub fn apply_heat_color(&mut self, axis: u32, parity: u32) {
        if axis > 1 || parity > 1 {
            return;
        }
        if axis == 0 {
            for y in 0..self.height {
                let mut x = parity;
                while x + 1 < self.width {
                    let left = self.index_unchecked(x, y);
                    let right = self.index_unchecked(x + 1, y);
                    let (left, right) = two_cells_mut(&mut self.cells, left, right);
                    conduct_pair(left, right);
                    x += 2;
                }
            }
        } else {
            let mut y = parity;
            while y + 1 < self.height {
                for x in 0..self.width {
                    let top = self.index_unchecked(x, y);
                    let bottom = self.index_unchecked(x, y + 1);
                    let (top, bottom) = two_cells_mut(&mut self.cells, top, bottom);
                    conduct_pair(top, bottom);
                }
                y += 2;
            }
        }
    }

    /// Evaluates all local thermal transitions and reactions synchronously.
    pub fn apply_reactions(&mut self) {
        let before = self.cells.clone();
        let mut after = before.clone();
        for y in 0..self.height {
            for x in 0..self.width {
                let index = self.index_unchecked(x, y);
                let mut neighbors = Vec::with_capacity(4);
                if x > 0 {
                    neighbors.push(before[self.index_unchecked(x - 1, y)]);
                }
                if x + 1 < self.width {
                    neighbors.push(before[self.index_unchecked(x + 1, y)]);
                }
                if y > 0 {
                    neighbors.push(before[self.index_unchecked(x, y - 1)]);
                }
                if y + 1 < self.height {
                    neighbors.push(before[self.index_unchecked(x, y + 1)]);
                }
                after[index] = evaluate_cell(before[index], &neighbors);
            }
        }
        self.cells = after;
    }

    /// Executes matter, four heat colors, and synchronous reactions for one tick.
    pub fn tick(&mut self, tick: u32, seed: u32) {
        for partition in 0..4 {
            self.apply_partition(partition, tick, seed);
        }
        self.apply_heat_color(0, 0);
        self.apply_heat_color(0, 1);
        self.apply_heat_color(1, 0);
        self.apply_heat_color(1, 1);
        self.apply_reactions();
    }

    /// Exchanges heat between every clipped 4×4 fine block and canonical air.
    pub fn apply_cell_air_coupling(&mut self) {
        for air_y in 0..self.air_height {
            for air_x in 0..self.air_width {
                let air_index = self.air_index_unchecked(air_x, air_y);
                let mut air = repaired_air(self.air_a[air_index]);
                let original_ambient = air.ambient_temperature;
                let start_x = air_x * AIR_SCALE;
                let start_y = air_y * AIR_SCALE;
                let end_x = start_x.saturating_add(AIR_SCALE).min(self.width);
                let end_y = start_y.saturating_add(AIR_SCALE).min(self.height);
                let mut transferred_energy = 0.0_f32;

                for y in start_y..end_y {
                    for x in start_x..end_x {
                        let index = self.index_unchecked(x, y);
                        let cell = &mut self.cells[index];
                        repair_cell_temperature(cell);
                        let legacy_phase_six = (7..=12).contains(&cell.material_id)
                            && cell.flags_lifetime & THERMAL_INITIALIZED == 0;
                        if legacy_phase_six {
                            continue;
                        }
                        let Some(material) = thermal_properties(cell.material_id) else {
                            continue;
                        };
                        let before = cell.temperature;
                        let beta = material.conductivity / 256.0;
                        cell.temperature =
                            finite_temperature(before + beta * (original_ambient - before));
                        transferred_energy += material.capacity * (cell.temperature - before);
                    }
                }

                air.ambient_temperature = repaired_air_component(
                    original_ambient - transferred_energy / AMBIENT_CAPACITY,
                    MIN_TEMPERATURE,
                    MAX_TEMPERATURE,
                );
                self.air_a[air_index] = air;
            }
        }
    }

    /// Produces the complete Phase 7 reaction snapshot without committing it.
    pub fn evaluate_phase_seven_proposals(&self) -> Vec<Cell> {
        let before = &self.cells;
        let mut proposals = before.clone();
        for y in 0..self.height {
            for x in 0..self.width {
                let index = self.index_unchecked(x, y);
                let mut neighbors = Vec::with_capacity(4);
                if x > 0 {
                    neighbors.push(before[self.index_unchecked(x - 1, y)]);
                }
                if x + 1 < self.width {
                    neighbors.push(before[self.index_unchecked(x + 1, y)]);
                }
                if y > 0 {
                    neighbors.push(before[self.index_unchecked(x, y - 1)]);
                }
                if y + 1 < self.height {
                    neighbors.push(before[self.index_unchecked(x, y + 1)]);
                }
                let pressure = self.air_a[self.air_index_for_fine(x, y)].pressure;
                proposals[index] = evaluate_phase_seven_cell(before[index], &neighbors, pressure);
            }
        }
        proposals
    }

    /// Rebuilds obstruction and writes the complete source-adjusted A→B field.
    pub fn apply_air_sources(&mut self, proposals: &[Cell]) {
        assert_eq!(proposals.len(), self.cells.len());
        for air_y in 0..self.air_height {
            for air_x in 0..self.air_width {
                let air_index = self.air_index_unchecked(air_x, air_y);
                let start_x = air_x * AIR_SCALE;
                let start_y = air_y * AIR_SCALE;
                let end_x = start_x.saturating_add(AIR_SCALE).min(self.width);
                let end_y = start_y.saturating_add(AIR_SCALE).min(self.height);
                let mut ordinary_wall = false;
                let mut fan_sum_x = 0.0_f32;
                let mut fan_sum_y = 0.0_f32;
                let mut fan_count = 0_u32;
                let mut fire_or_smoke = 0_u32;
                let mut steam_or_lava = 0_u32;
                let mut fresh_oil_fire = 0_u32;

                for y in start_y..end_y {
                    for x in start_x..end_x {
                        let index = self.index_unchecked(x, y);
                        let stable = self.cells[index];
                        let proposal = proposals[index];
                        if stable.material_id == MaterialId::Wall as u32 {
                            if let Some(target) = reference_decode_fan_aux(stable.aux) {
                                fan_sum_x += target[0];
                                fan_sum_y += target[1];
                                fan_count += 1;
                            } else {
                                ordinary_wall = true;
                            }
                        }
                        if proposal.material_id == MaterialId::Fire as u32
                            || proposal.material_id == MaterialId::Smoke as u32
                        {
                            fire_or_smoke += 1;
                        }
                        if proposal.material_id == MaterialId::Steam as u32
                            || proposal.material_id == MaterialId::Lava as u32
                        {
                            steam_or_lava += 1;
                        }
                        if stable.material_id == MaterialId::Oil as u32
                            && proposal.material_id == MaterialId::Fire as u32
                            && proposal.flags_lifetime & LIFETIME_MASK == 80
                        {
                            fresh_oil_fire += 1;
                        }
                    }
                }

                self.obstruction[air_index] = if ordinary_wall { OBSTRUCTED } else { 0 };
                let input = repaired_air(self.air_a[air_index]);
                let output = if self.air_is_boundary(air_x, air_y) {
                    AirCell::default()
                } else if ordinary_wall {
                    blocked_air(input)
                } else {
                    let mut output = input;
                    if fan_count != 0 {
                        let target_x = fan_sum_x / fan_count as f32;
                        let target_y = fan_sum_y / fan_count as f32;
                        output.velocity_x += (target_x - output.velocity_x) / 4.0;
                        output.velocity_y += (target_y - output.velocity_y) / 4.0;
                    }
                    output.pressure += fire_or_smoke as f32 / 1024.0
                        + steam_or_lava as f32 / 4096.0
                        + fresh_oil_fire as f32 / 2.0;
                    repaired_air(output)
                };
                self.air_b[air_index] = output;
            }
        }
    }

    /// Commits a previously evaluated complete proposal vector.
    pub fn commit_phase_seven_proposals(&mut self, proposals: &[Cell]) {
        assert_eq!(proposals.len(), self.cells.len());
        self.cells.copy_from_slice(proposals);
    }

    /// Applies the independent split pressure pass from scratch B to canonical A.
    pub fn apply_air_pressure(&mut self) {
        let width = self.air_width;
        let height = self.air_height;
        for y in 0..height {
            for x in 0..width {
                let index = row_major_index(width, x, y);
                let center = repaired_air(self.air_b[index]);
                self.air_a[index] = if air_is_boundary(width, height, x, y) {
                    AirCell::default()
                } else if self.obstruction[index] & OBSTRUCTED != 0 {
                    blocked_air(center)
                } else {
                    let west = divergence_neighbor(&self.air_b, &self.obstruction, width, x - 1, y);
                    let east = divergence_neighbor(&self.air_b, &self.obstruction, width, x + 1, y);
                    let north =
                        divergence_neighbor(&self.air_b, &self.obstruction, width, x, y - 1);
                    let south =
                        divergence_neighbor(&self.air_b, &self.obstruction, width, x, y + 1);
                    let divergence = ((east.velocity_x - west.velocity_x)
                        + (south.velocity_y - north.velocity_y))
                        / 2.0;
                    repaired_air(AirCell {
                        pressure: PRESSURE_LOSS * center.pressure
                            - DIVERGENCE_TO_PRESSURE * divergence,
                        velocity_x: center.velocity_x,
                        velocity_y: center.velocity_y,
                        ambient_temperature: center.ambient_temperature,
                    })
                };
            }
        }
    }

    /// Applies the independent pressure-gradient and buoyancy pass from A to B.
    pub fn apply_air_velocity(&mut self) {
        let width = self.air_width;
        let height = self.air_height;
        for y in 0..height {
            for x in 0..width {
                let index = row_major_index(width, x, y);
                let center = repaired_air(self.air_a[index]);
                self.air_b[index] = if air_is_boundary(width, height, x, y) {
                    AirCell::default()
                } else if self.obstruction[index] & OBSTRUCTED != 0 {
                    blocked_air(center)
                } else {
                    let west_index = row_major_index(width, x - 1, y);
                    let east_index = row_major_index(width, x + 1, y);
                    let north_index = row_major_index(width, x, y - 1);
                    let south_index = row_major_index(width, x, y + 1);
                    let west_pressure = no_flux_pressure(
                        &self.air_a,
                        &self.obstruction,
                        west_index,
                        center.pressure,
                    );
                    let east_pressure = no_flux_pressure(
                        &self.air_a,
                        &self.obstruction,
                        east_index,
                        center.pressure,
                    );
                    let north_pressure = no_flux_pressure(
                        &self.air_a,
                        &self.obstruction,
                        north_index,
                        center.pressure,
                    );
                    let south_pressure = no_flux_pressure(
                        &self.air_a,
                        &self.obstruction,
                        south_index,
                        center.pressure,
                    );
                    let gradient_x = (east_pressure - west_pressure) / 2.0;
                    let gradient_y = (south_pressure - north_pressure) / 2.0;
                    let buoyancy = (center.ambient_temperature / 40_000.0).clamp(-0.01, 0.01);
                    let horizontal_blocked = self.obstruction[west_index] & OBSTRUCTED != 0
                        || self.obstruction[east_index] & OBSTRUCTED != 0;
                    let vertical_blocked = self.obstruction[north_index] & OBSTRUCTED != 0
                        || self.obstruction[south_index] & OBSTRUCTED != 0;
                    let velocity_x = if horizontal_blocked {
                        0.0
                    } else {
                        VELOCITY_LOSS * center.velocity_x - PRESSURE_TO_VELOCITY * gradient_x
                    };
                    let velocity_y = if vertical_blocked {
                        0.0
                    } else {
                        VELOCITY_LOSS * center.velocity_y
                            - PRESSURE_TO_VELOCITY * gradient_y
                            - buoyancy
                    };
                    repaired_air(AirCell {
                        pressure: center.pressure,
                        velocity_x,
                        velocity_y,
                        ambient_temperature: center.ambient_temperature,
                    })
                };
            }
        }
    }

    /// Applies convex diffusion and bilinear transport from B back to A.
    pub fn apply_air_transport(&mut self) {
        let width = self.air_width;
        let height = self.air_height;
        for y in 0..height {
            for x in 0..width {
                let index = row_major_index(width, x, y);
                let center = repaired_air(self.air_b[index]);
                self.air_a[index] = if air_is_boundary(width, height, x, y) {
                    AirCell::default()
                } else if self.obstruction[index] & OBSTRUCTED != 0 {
                    blocked_air(center)
                } else {
                    let west = no_flux_air(
                        &self.air_b,
                        &self.obstruction,
                        row_major_index(width, x - 1, y),
                        center,
                    );
                    let east = no_flux_air(
                        &self.air_b,
                        &self.obstruction,
                        row_major_index(width, x + 1, y),
                        center,
                    );
                    let north = no_flux_air(
                        &self.air_b,
                        &self.obstruction,
                        row_major_index(width, x, y - 1),
                        center,
                    );
                    let south = no_flux_air(
                        &self.air_b,
                        &self.obstruction,
                        row_major_index(width, x, y + 1),
                        center,
                    );
                    let pressure = diffuse(
                        center.pressure,
                        west.pressure,
                        east.pressure,
                        north.pressure,
                        south.pressure,
                        AIR_DIFFUSION,
                    );
                    let diffused_x = diffuse(
                        center.velocity_x,
                        west.velocity_x,
                        east.velocity_x,
                        north.velocity_x,
                        south.velocity_x,
                        AIR_DIFFUSION,
                    );
                    let diffused_y = diffuse(
                        center.velocity_y,
                        west.velocity_y,
                        east.velocity_y,
                        north.velocity_y,
                        south.velocity_y,
                        AIR_DIFFUSION,
                    );
                    let diffused_ambient = diffuse(
                        center.ambient_temperature,
                        west.ambient_temperature,
                        east.ambient_temperature,
                        north.ambient_temperature,
                        south.ambient_temperature,
                        AMBIENT_DIFFUSION,
                    );
                    let sample_x =
                        x as f32 - (center.velocity_x * BACKTRACE_SCALE).clamp(-0.5, 0.5);
                    let sample_y =
                        y as f32 - (center.velocity_y * BACKTRACE_SCALE).clamp(-0.5, 0.5);
                    let advected = bilinear_air_sample(
                        &self.air_b,
                        &self.obstruction,
                        width,
                        height,
                        sample_x,
                        sample_y,
                        center,
                    );
                    repaired_air(AirCell {
                        pressure,
                        velocity_x: blend(diffused_x, advected.velocity_x),
                        velocity_y: blend(diffused_y, advected.velocity_y),
                        ambient_temperature: blend(diffused_ambient, advected.ambient_temperature),
                    })
                };
            }
        }
    }

    /// Advances only sources and the three air solver passes.
    pub fn advance_air_only(&mut self) {
        let proposals = self.cells.clone();
        self.apply_air_sources(&proposals);
        self.apply_air_pressure();
        self.apply_air_velocity();
        self.apply_air_transport();
    }

    /// Executes the frozen Phase 7 matter/heat/coupling/reaction/air order.
    pub fn tick_phase_seven(&mut self, tick: u32, seed: u32) {
        for partition in 0..4 {
            self.apply_partition_with_air(partition, tick, seed);
        }
        self.apply_heat_color(0, 0);
        self.apply_heat_color(0, 1);
        self.apply_heat_color(1, 0);
        self.apply_heat_color(1, 1);
        self.apply_cell_air_coupling();
        let proposals = self.evaluate_phase_seven_proposals();
        self.apply_air_sources(&proposals);
        self.commit_phase_seven_proposals(&proposals);
        self.apply_air_pressure();
        self.apply_air_velocity();
        self.apply_air_transport();
    }

    fn index(&self, x: u32, y: u32) -> Option<usize> {
        (x < self.width && y < self.height).then(|| self.index_unchecked(x, y))
    }

    fn index_unchecked(&self, x: u32, y: u32) -> usize {
        (y * self.width + x) as usize
    }

    fn air_index(&self, x: u32, y: u32) -> Option<usize> {
        (x < self.air_width && y < self.air_height).then(|| self.air_index_unchecked(x, y))
    }

    fn air_index_unchecked(&self, x: u32, y: u32) -> usize {
        row_major_index(self.air_width, x, y)
    }

    fn air_index_for_fine(&self, x: u32, y: u32) -> usize {
        self.air_index_unchecked(x / AIR_SCALE, y / AIR_SCALE)
    }

    fn air_is_boundary(&self, x: u32, y: u32) -> bool {
        air_is_boundary(self.air_width, self.air_height, x, y)
    }
}

const fn coarse_extent(fine: u32) -> u32 {
    fine / AIR_SCALE + if fine.is_multiple_of(AIR_SCALE) { 0 } else { 1 }
}

fn air_slices_equal(left: &[AirCell], right: &[AirCell]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left, right)| {
            left.pressure.to_bits() == right.pressure.to_bits()
                && left.velocity_x.to_bits() == right.velocity_x.to_bits()
                && left.velocity_y.to_bits() == right.velocity_y.to_bits()
                && left.ambient_temperature.to_bits() == right.ambient_temperature.to_bits()
        })
}

fn row_major_index(width: u32, x: u32, y: u32) -> usize {
    (y * width + x) as usize
}

fn air_is_boundary(width: u32, height: u32, x: u32, y: u32) -> bool {
    x == 0 || y == 0 || x + 1 == width || y + 1 == height
}

fn blocked_air(input: AirCell) -> AirCell {
    AirCell {
        ambient_temperature: repaired_air(input).ambient_temperature,
        ..AirCell::default()
    }
}

fn divergence_neighbor(
    air: &[AirCell],
    obstruction: &[u32],
    width: u32,
    x: u32,
    y: u32,
) -> AirCell {
    let index = row_major_index(width, x, y);
    if obstruction[index] & OBSTRUCTED != 0 {
        AirCell::default()
    } else {
        repaired_air(air[index])
    }
}

fn no_flux_pressure(air: &[AirCell], obstruction: &[u32], index: usize, center: f32) -> f32 {
    if obstruction[index] & OBSTRUCTED != 0 {
        center
    } else {
        repaired_air(air[index]).pressure
    }
}

fn no_flux_air(air: &[AirCell], obstruction: &[u32], index: usize, center: AirCell) -> AirCell {
    if obstruction[index] & OBSTRUCTED != 0 {
        center
    } else {
        repaired_air(air[index])
    }
}

fn diffuse(center: f32, west: f32, east: f32, north: f32, south: f32, rate: f32) -> f32 {
    center + rate * (north + east + south + west - 4.0 * center)
}

fn blend(diffused: f32, advected: f32) -> f32 {
    (1.0 - ADVECTION_MIX) * diffused + ADVECTION_MIX * advected
}

fn bilinear_air_sample(
    air: &[AirCell],
    obstruction: &[u32],
    width: u32,
    height: u32,
    x: f32,
    y: f32,
    center: AirCell,
) -> AirCell {
    let x0 = x.floor() as i64;
    let y0 = y.floor() as i64;
    let fraction_x = x - x0 as f32;
    let fraction_y = y - y0 as f32;
    let samples = [
        air_sample_tap(air, obstruction, width, height, x0, y0, center),
        air_sample_tap(air, obstruction, width, height, x0 + 1, y0, center),
        air_sample_tap(air, obstruction, width, height, x0, y0 + 1, center),
        air_sample_tap(air, obstruction, width, height, x0 + 1, y0 + 1, center),
    ];
    AirCell {
        pressure: bilinear_component(
            samples.map(|sample| sample.pressure),
            fraction_x,
            fraction_y,
        ),
        velocity_x: bilinear_component(
            samples.map(|sample| sample.velocity_x),
            fraction_x,
            fraction_y,
        ),
        velocity_y: bilinear_component(
            samples.map(|sample| sample.velocity_y),
            fraction_x,
            fraction_y,
        ),
        ambient_temperature: bilinear_component(
            samples.map(|sample| sample.ambient_temperature),
            fraction_x,
            fraction_y,
        ),
    }
}

fn air_sample_tap(
    air: &[AirCell],
    obstruction: &[u32],
    width: u32,
    height: u32,
    x: i64,
    y: i64,
    center: AirCell,
) -> AirCell {
    if x < 0 || y < 0 || x >= i64::from(width) || y >= i64::from(height) {
        return AirCell::default();
    }
    let index = row_major_index(width, x as u32, y as u32);
    if obstruction[index] & OBSTRUCTED != 0 {
        center
    } else {
        repaired_air(air[index])
    }
}

fn bilinear_component(samples: [f32; 4], fraction_x: f32, fraction_y: f32) -> f32 {
    let top = samples[0] + fraction_x * (samples[1] - samples[0]);
    let bottom = samples[2] + fraction_x * (samples[3] - samples[2]);
    top + fraction_y * (bottom - top)
}

fn two_cells_mut(cells: &mut [Cell], first: usize, second: usize) -> (&mut Cell, &mut Cell) {
    debug_assert!(first < second);
    let (left, right) = cells.split_at_mut(second);
    (&mut left[first], &mut right[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn counter_known_answers_are_hard_coded() {
        let vectors = [
            ((0, 0, 0, 0), 0x9E87_9B1E),
            ((7, 3, 1, 11), 0x4885_4760),
            ((123_456, 99, 3, 0xDEAD_BEEF), 0x5B84_4578),
        ];
        for ((index, tick, partition, seed), expected) in vectors {
            assert_eq!(
                reference_counter_random(index, tick, partition, seed),
                expected
            );
        }
    }

    #[test]
    fn phase_seven_literals_fan_encoding_and_jury_bounds_are_hard_coded() {
        assert_eq!(AIR_SCALE, 4);
        assert_eq!([AIR_PRESSURE_MIN, AIR_PRESSURE_MAX], [-32.0, 32.0]);
        assert_eq!([AIR_VELOCITY_MIN, AIR_VELOCITY_MAX], [-4.0, 4.0]);
        assert_eq!(PRESSURE_LOSS, 255.0 / 256.0);
        assert_eq!(VELOCITY_LOSS, 63.0 / 64.0);
        assert_eq!(AIR_DIFFUSION, 1.0 / 32.0);
        assert_eq!(AMBIENT_DIFFUSION, 1.0 / 64.0);

        let world = World::new(9, 10).unwrap();
        assert_eq!([world.air_width(), world.air_height()], [3, 3]);
        let encoded = reference_encode_fan_aux(2.5, -4.0);
        assert_eq!(encoded, 0x464e_8050);
        assert_eq!(reference_decode_fan_aux(encoded), Some([2.5, -4.0]));
        assert_eq!(reference_encode_fan_aux(99.0, f32::NAN), 0x464e_007f);
        assert_eq!(
            reference_encode_fan_aux(f32::INFINITY, f32::NEG_INFINITY),
            0x464e_807f
        );
        assert_eq!(reference_decode_fan_aux(0x1234_8050), None);

        assert_eq!(
            reference_air_threshold(Cell::with_material(MaterialId::Sand), 4.0),
            51
        );
        assert_eq!(
            reference_air_threshold(Cell::with_material(MaterialId::Water), 4.0),
            76
        );
        assert_eq!(
            reference_air_threshold(Cell::with_material(MaterialId::Smoke), 4.0),
            115
        );
        assert_eq!(
            reference_air_threshold(Cell::with_material(MaterialId::Steam), 4.0),
            128
        );
        assert_eq!(
            reference_air_threshold(Cell::with_material(MaterialId::Lava), 4.0),
            38
        );

        let determinant = PRESSURE_LOSS * VELOCITY_LOSS;
        for squared_sine in [0.0_f32, 1.0, 2.0] {
            let trace = PRESSURE_LOSS + VELOCITY_LOSS
                - DIVERGENCE_TO_PRESSURE * PRESSURE_TO_VELOCITY * squared_sine;
            assert!(1.0 - determinant > 0.0);
            assert!(1.0 - trace + determinant > 0.0);
            assert!(1.0 + trace + determinant > 0.0);
        }
    }

    #[test]
    fn phase_seven_air_matter_domains_pair_order_and_liquid_guard_are_exact() {
        let wall = tagged_cell(MaterialId::Wall, 90);
        let sand = tagged_cell(MaterialId::Sand, 1);
        let empty_right = tagged_cell(MaterialId::Empty, 2);
        let empty_down = tagged_cell(MaterialId::Empty, 3);
        let rightward = AirCell {
            velocity_x: 4.0,
            ..AirCell::default()
        };
        let tied = AirCell {
            velocity_x: 4.0,
            velocity_y: 4.0,
            ..AirCell::default()
        };

        assert_eq!(
            update_matter_block_with_air([sand, empty_right, wall, wall], 3, rightward),
            [empty_right, sand, wall, wall],
            "random 3 has x-top low byte 38, below Sand threshold 51"
        );
        assert_eq!(
            update_matter_block_with_air([sand, empty_right, wall, wall], 0, rightward),
            [sand, empty_right, wall, wall],
            "random 0 has x-top low byte 163, above Sand threshold 51"
        );
        assert_eq!(
            update_matter_block_with_air([sand, empty_right, empty_down, wall], 3, tied),
            [empty_right, sand, empty_down, wall],
            "axis/order bit zero chooses horizontal first"
        );
        assert_eq!(
            update_matter_block_with_air([sand, empty_right, empty_down, wall], 1, tied),
            [empty_down, empty_right, sand, wall],
            "axis/order bit one chooses vertical first"
        );

        let water = tagged_cell(MaterialId::Water, 10);
        let oil = tagged_cell(MaterialId::Oil, 11);
        let downward = AirCell {
            velocity_y: 4.0,
            ..AirCell::default()
        };
        for random in [0, 1, 2, 3, 7, u32::MAX] {
            assert_eq!(
                update_matter_block_with_air([water, wall, oil, wall], random, downward),
                [water, wall, oil, wall],
                "wind must not directly exchange two liquids"
            );
        }

        let fire = tagged_cell(MaterialId::Fire, 12);
        let steam = tagged_cell(MaterialId::Steam, 13);
        assert_eq!(
            update_matter_block_with_air([fire, steam, wall, wall], 3, rightward),
            [steam, fire, wall, wall],
            "a lighter gas may advect into a denser gas"
        );
    }

    #[test]
    fn phase_seven_sources_distinguish_oil_ignition_from_fire_life_81() {
        let mut world = World::new(12, 12).unwrap();
        world.set_air(
            1,
            1,
            AirCell {
                pressure: 1.0,
                velocity_x: 1.0,
                velocity_y: -1.0,
                ambient_temperature: 42.0,
            },
        );
        world.set(4, 4, initialized(MaterialId::Oil, 180.0, 0, false));
        world.set(5, 4, initialized(MaterialId::Fire, 780.0, 81, false));
        world.set(
            6,
            4,
            Cell {
                aux: reference_encode_fan_aux(2.0, -2.0),
                ..Cell::with_material(MaterialId::Wall)
            },
        );
        let proposals = world.evaluate_phase_seven_proposals();
        assert_eq!(
            proposals[(4 * 12 + 4) as usize].material(),
            Some(MaterialId::Fire)
        );
        assert_eq!(
            proposals[(4 * 12 + 4) as usize].flags_lifetime & LIFETIME_MASK,
            80
        );
        assert_eq!(
            proposals[(4 * 12 + 5) as usize].flags_lifetime & LIFETIME_MASK,
            80
        );
        world.apply_air_sources(&proposals);
        let source = world.air_b[row_major_index(3, 1, 1)];
        assert_eq!(source.pressure, 1.0 + 0.5 + 2.0 / 1024.0);
        assert_eq!(source.velocity_x, 1.25);
        assert_eq!(source.velocity_y, -1.25);
        assert_eq!(source.ambient_temperature, 42.0);
        assert_eq!(world.obstruction_mask()[4], 0);

        world.commit_phase_seven_proposals(&proposals);
        let next_proposals = world.evaluate_phase_seven_proposals();
        world.apply_air_sources(&next_proposals);
        assert_eq!(
            world.air_b[4].pressure,
            1.0 + 2.0 / 1024.0,
            "the Oil impulse must not replay after the proposal is committed"
        );

        let mut life_81_only = World::new(12, 12).unwrap();
        life_81_only.set(4, 4, initialized(MaterialId::Fire, 780.0, 81, false));
        let proposals = life_81_only.evaluate_phase_seven_proposals();
        life_81_only.apply_air_sources(&proposals);
        assert_eq!(life_81_only.air_b[4].pressure, 1.0 / 1024.0);

        world.set(7, 4, Cell::with_material(MaterialId::Wall));
        let proposals = world.evaluate_phase_seven_proposals();
        world.apply_air_sources(&proposals);
        assert_eq!(world.obstruction_mask()[4], OBSTRUCTED);
        assert_air_bits_eq(
            world.air_b[4],
            AirCell {
                ambient_temperature: 42.0,
                ..AirCell::default()
            },
        );
    }

    #[test]
    fn split_solver_pressure_gradient_buoyancy_and_transport_vectors_are_exact() {
        let mut pressure = World::new(20, 20).unwrap();
        let width = pressure.air_width();
        let center = row_major_index(width, 2, 2);
        pressure.air_b[center] = AirCell {
            pressure: 8.0,
            ambient_temperature: 10.0,
            ..AirCell::default()
        };
        pressure.air_b[row_major_index(width, 1, 2)].velocity_x = -2.0;
        pressure.air_b[row_major_index(width, 3, 2)].velocity_x = 2.0;
        pressure.air_b[row_major_index(width, 2, 1)].velocity_y = -1.0;
        pressure.air_b[row_major_index(width, 2, 3)].velocity_y = 1.0;
        pressure.apply_air_pressure();
        assert_eq!(pressure.air_a[center].pressure, 7.21875);
        assert_eq!(pressure.air_a[center].ambient_temperature, 10.0);

        let mut velocity = World::new(20, 20).unwrap();
        velocity.air_a[center] = AirCell {
            pressure: 0.0,
            velocity_x: 1.0,
            velocity_y: 1.0,
            ambient_temperature: 400.0,
        };
        velocity.air_a[row_major_index(width, 1, 2)].pressure = -4.0;
        velocity.air_a[row_major_index(width, 3, 2)].pressure = 4.0;
        velocity.air_a[row_major_index(width, 2, 1)].pressure = -2.0;
        velocity.air_a[row_major_index(width, 2, 3)].pressure = 2.0;
        velocity.apply_air_velocity();
        assert_eq!(velocity.air_b[center].velocity_x, -0.015625);
        assert_close(velocity.air_b[center].velocity_y, 0.474_375, 1.0e-7);

        velocity.obstruction[row_major_index(width, 3, 2)] = OBSTRUCTED;
        velocity.apply_air_velocity();
        assert_eq!(velocity.air_b[center].velocity_x, 0.0);
        assert_close(velocity.air_b[center].velocity_y, 0.474_375, 1.0e-7);

        let mut diffusion = World::new(28, 28).unwrap();
        let width = diffusion.air_width();
        let center = row_major_index(width, 3, 3);
        diffusion.air_b[center] = AirCell {
            pressure: 8.0,
            ambient_temperature: 64.0,
            ..AirCell::default()
        };
        diffusion.apply_air_transport();
        assert_eq!(diffusion.air_a[center].pressure, 7.0);
        assert_eq!(diffusion.air_a[center].ambient_temperature, 61.0);

        let mut bilinear = World::new(28, 28).unwrap();
        let width = bilinear.air_width();
        for y in 0..bilinear.air_height() {
            for x in 0..width {
                bilinear.air_b[row_major_index(width, x, y)] = AirCell {
                    velocity_x: 4.0,
                    ambient_temperature: 100.0 * x as f32,
                    ..AirCell::default()
                };
            }
        }
        bilinear.apply_air_transport();
        let center = bilinear.air_a[row_major_index(width, 3, 3)];
        assert_eq!(center.velocity_x, 4.0);
        assert_eq!(center.ambient_temperature, 287.5);
        assert_air_bits_eq(bilinear.air_a[0], AirCell::default());
        assert_air_bits_eq(
            bilinear.air_a[row_major_index(width, width - 1, 3)],
            AirCell::default(),
        );
    }

    #[test]
    fn cell_air_coupling_conserves_energy_skips_legacy_and_clips_partial_blocks() {
        let mut world = World::new(12, 12).unwrap();
        world.set_air(
            1,
            1,
            AirCell {
                ambient_temperature: 100.0,
                ..AirCell::default()
            },
        );
        world.set(4, 4, initialized(MaterialId::Metal, 0.0, 0, false));
        world.set(5, 4, initialized(MaterialId::Water, 200.0, 0, false));
        let legacy = Cell {
            material_id: MaterialId::Steam as u32,
            flags_lifetime: 0,
            temperature: -123.0,
            aux: 77,
        };
        world.set(6, 4, legacy);
        let before_scale: f32 = 16.0 * 100.0 + 0.5 * 0.0 + 4.0 * 200.0;
        let error_bound = 128.0 * f32::EPSILON * before_scale.max(1.0);
        world.apply_cell_air_coupling();
        let metal = world.get(4, 4).unwrap();
        let water = world.get(5, 4).unwrap();
        let ambient = world.get_air(1, 1).unwrap().ambient_temperature;
        assert_eq!(metal.temperature, 0.195_312_5);
        assert_eq!(water.temperature, 199.882_81);
        assert_eq!(world.get(6, 4), Some(legacy));
        assert!((0.0..=100.0).contains(&metal.temperature));
        assert!((100.0..=200.0).contains(&water.temperature));
        let after = 16.0 * ambient + 0.5 * metal.temperature + 4.0 * water.temperature;
        assert!((after - before_scale).abs() <= error_bound);

        let mut partial = World::new(5, 5).unwrap();
        assert_eq!([partial.air_width(), partial.air_height()], [2, 2]);
        partial.set_air(
            1,
            1,
            AirCell {
                ambient_temperature: 100.0,
                ..AirCell::default()
            },
        );
        partial.set(4, 4, initialized(MaterialId::Metal, 0.0, 0, false));
        partial.apply_cell_air_coupling();
        assert_eq!(partial.get(4, 4).unwrap().temperature, 0.195_312_5);
        assert_eq!(partial.get_air(1, 1).unwrap().ambient_temperature, 99.993_9);
    }

    #[test]
    fn pressure_shift_thresholds_and_phase_seven_no_bath_are_exact() {
        let vectors = [(-32.0, 16.0, 14.0), (0.0, 80.0, 78.0), (32.0, 144.0, 142.0)];
        for (pressure, boiling, condensation) in vectors {
            let water = evaluate_phase_seven_cell(
                initialized(MaterialId::Water, boiling, 0, false),
                &[],
                pressure,
            );
            assert_eq!(water.material(), Some(MaterialId::Steam));
            let water_below = evaluate_phase_seven_cell(
                initialized(MaterialId::Water, boiling - 0.001, 0, false),
                &[],
                pressure,
            );
            assert_eq!(water_below.material(), Some(MaterialId::Water));
            let steam = evaluate_phase_seven_cell(
                initialized(MaterialId::Steam, condensation, 0, false),
                &[],
                pressure,
            );
            assert_eq!(steam.material(), Some(MaterialId::Water));
            let steam_above = evaluate_phase_seven_cell(
                initialized(MaterialId::Steam, condensation + 0.001, 0, false),
                &[],
                pressure,
            );
            assert_eq!(steam_above.material(), Some(MaterialId::Steam));
        }

        let metal =
            evaluate_phase_seven_cell(initialized(MaterialId::Metal, 100.0, 0, false), &[], 0.0);
        assert_eq!(metal.temperature, 100.0);
        assert_eq!(
            evaluate_cell(initialized(MaterialId::Metal, 100.0, 0, false), &[]).temperature,
            100.0 * ROOM_RELAXATION
        );
    }

    #[test]
    fn sealed_wall_has_no_cross_field_pressure_velocity_or_heat_leakage() {
        let mut world = World::new(20, 20).unwrap();
        for y in 0..20 {
            world.set(8, y, Cell::with_material(MaterialId::Wall));
        }
        world.set_air(
            1,
            2,
            AirCell {
                pressure: 8.0,
                velocity_x: 2.0,
                ambient_temperature: 400.0,
                ..AirCell::default()
            },
        );
        for _ in 0..256 {
            world.advance_air_only();
            let right = world.get_air(3, 2).unwrap();
            assert_air_bits_eq(right, AirCell::default());
        }
        for y in 0..world.air_height() {
            assert_eq!(
                world.obstruction_mask()[row_major_index(world.air_width(), 2, y)],
                OBSTRUCTED
            );
        }
    }

    #[test]
    fn air_biased_matter_preserves_water_oil_payloads_layers_and_shafts() {
        let mut stable = World::new(12, 12).unwrap();
        for x in 0..12 {
            stable.set(x, 3, tagged_cell(MaterialId::Wall, 50 + x));
            stable.set(x, 4, tagged_cell(MaterialId::Oil, 100 + x));
            stable.set(x, 5, tagged_cell(MaterialId::Water, 200 + x));
            stable.set(x, 6, tagged_cell(MaterialId::Wall, 250 + x));
        }
        stable.set_air(
            1,
            1,
            AirCell {
                velocity_x: 4.0,
                velocity_y: -4.0,
                ..AirCell::default()
            },
        );
        let before = stable.cells().to_vec();
        for partition in 0..4 {
            stable.apply_partition_with_air(partition, 0, 0x51a5_cafe);
        }
        assert_eq!(stable.cells(), before.as_slice());

        let wall = tagged_cell(MaterialId::Wall, 300);
        let water = tagged_cell(MaterialId::Water, 301);
        let oil = tagged_cell(MaterialId::Oil, 302);
        let shaft = [water, wall, oil, wall];
        for random in [0, 1, 2, 3, 7, 0x1234_5678, u32::MAX] {
            for air in [
                AirCell {
                    velocity_x: 4.0,
                    ..AirCell::default()
                },
                AirCell {
                    velocity_y: -4.0,
                    ..AirCell::default()
                },
            ] {
                assert_eq!(update_matter_block_with_air(shaft, random, air), shaft);
            }
        }

        let mixed = [
            tagged_cell(MaterialId::Water, 401),
            tagged_cell(MaterialId::Empty, 402),
            tagged_cell(MaterialId::Oil, 403),
            tagged_cell(MaterialId::Smoke, 404),
        ];
        let updated = update_matter_block_with_air(
            mixed,
            3,
            AirCell {
                velocity_x: 4.0,
                velocity_y: 4.0,
                ..AirCell::default()
            },
        );
        for original in mixed {
            assert_eq!(updated.iter().filter(|&&cell| cell == original).count(), 1);
        }
    }

    #[test]
    fn quiescent_and_worst_modes_remain_bounded_for_one_hundred_thousand_steps() {
        let mut quiescent = World::new(20, 20).unwrap();
        for _ in 0..100_000 {
            quiescent.advance_air_only();
        }
        assert!(
            quiescent
                .air_cells()
                .iter()
                .all(|&air| air_bits_equal(air, AirCell::default()))
        );

        let build_mode = |diagonal: bool| {
            let mut world = World::new(20, 20).unwrap();
            for y in 1..4 {
                for x in 1..4 {
                    let sign = if if diagonal {
                        (x + 2 * y) % 2 == 0
                    } else {
                        (x + y) % 2 == 0
                    } {
                        1.0
                    } else {
                        -1.0
                    };
                    world.set_air(
                        x,
                        y,
                        AirCell {
                            pressure: 16.0 * sign,
                            velocity_x: 2.0 * sign,
                            velocity_y: -2.0 * sign,
                            ambient_temperature: 100.0 * sign,
                        },
                    );
                }
            }
            world
        };
        for mut world in [build_mode(false), build_mode(true)] {
            let initial_norm = air_norm(world.air_cells());
            for _ in 0..100_000 {
                world.advance_air_only();
                for air in world.air_cells() {
                    assert!(air.pressure.is_finite());
                    assert!(air.velocity_x.is_finite());
                    assert!(air.velocity_y.is_finite());
                    assert!(air.ambient_temperature.is_finite());
                    assert!((AIR_PRESSURE_MIN..=AIR_PRESSURE_MAX).contains(&air.pressure));
                    assert!((AIR_VELOCITY_MIN..=AIR_VELOCITY_MAX).contains(&air.velocity_x));
                    assert!((AIR_VELOCITY_MIN..=AIR_VELOCITY_MAX).contains(&air.velocity_y));
                    assert!((MIN_TEMPERATURE..=MAX_TEMPERATURE).contains(&air.ambient_temperature));
                }
            }
            assert!(air_norm(world.air_cells()) < initial_norm * 1.0e-4);
        }
    }

    #[test]
    fn complete_phase_seven_tick_replays_cells_air_and_scratch_exactly() {
        let build = || {
            let mut world = World::new(13, 13).unwrap();
            for x in 0..13 {
                world.set(x, 12, Cell::with_material(MaterialId::Wall));
            }
            world.set(
                4,
                4,
                Cell {
                    aux: reference_encode_fan_aux(2.0, -0.5),
                    ..Cell::with_material(MaterialId::Wall)
                },
            );
            world.set(5, 4, initialized(MaterialId::Steam, 150.0, 0, false));
            world.set(6, 4, initialized(MaterialId::Smoke, 250.0, 100, false));
            world.set(5, 5, initialized(MaterialId::Oil, 180.0, 0, false));
            world.set(6, 5, initialized(MaterialId::Fire, 780.0, 20, false));
            world.set(8, 8, tagged_cell(MaterialId::Water, 500));
            world.set(8, 9, tagged_cell(MaterialId::Oil, 501));
            world.set_air(
                1,
                1,
                AirCell {
                    pressure: 2.0,
                    velocity_x: 0.5,
                    velocity_y: -0.25,
                    ambient_temperature: 80.0,
                },
            );
            world
        };

        let mut first = build();
        let mut replay = build();
        for tick in 0..64 {
            first.tick_phase_seven(tick, 0x51a5_cafe);
            replay.tick_phase_seven(tick, 0x51a5_cafe);
        }
        assert_eq!(first, replay);
        assert!(first.air_cells().iter().all(|air| {
            air.pressure.is_finite()
                && air.velocity_x.is_finite()
                && air.velocity_y.is_finite()
                && air.ambient_temperature.is_finite()
        }));
        assert!(
            first
                .cells()
                .iter()
                .all(|cell| cell.temperature.is_finite())
        );
    }

    #[test]
    fn sand_falls_and_walls_do_not_move() {
        let mut world = World::new(5, 5).unwrap();
        world.set(2, 0, Cell::with_material(MaterialId::Sand));
        world.set(0, 4, Cell::with_material(MaterialId::Wall));
        world.set(1, 4, Cell::with_material(MaterialId::Wall));
        world.set(2, 4, Cell::with_material(MaterialId::Wall));
        world.set(3, 4, Cell::with_material(MaterialId::Wall));
        world.set(4, 4, Cell::with_material(MaterialId::Wall));

        for tick in 0..8 {
            world.tick(tick, 17);
        }

        assert_eq!(world.get(2, 3).unwrap().material(), Some(MaterialId::Sand));
        assert!(
            world.cells()[20..]
                .iter()
                .all(|cell| cell.material() == Some(MaterialId::Wall))
        );
    }

    #[test]
    fn competing_grains_conserve_the_single_opening() {
        let block = [
            Cell::with_material(MaterialId::Sand),
            Cell::with_material(MaterialId::Sand),
            Cell::with_material(MaterialId::Wall),
            Cell::with_material(MaterialId::Empty),
        ];
        let updated = update_matter_block(block, 1);
        assert_eq!(count(&updated, MaterialId::Sand), 2);
        assert_eq!(count(&updated, MaterialId::Wall), 1);
        assert_eq!(updated[3].material(), Some(MaterialId::Sand));
    }

    #[test]
    fn odd_dimensions_and_tiny_worlds_are_bounded() {
        let mut odd = World::new(3, 5).unwrap();
        odd.set(2, 0, Cell::with_material(MaterialId::Sand));
        for tick in 0..4 {
            odd.tick(tick, 3);
        }
        assert_eq!(odd.cells().len(), 15);

        let mut tiny = World::new(1, 1).unwrap();
        tiny.set(0, 0, Cell::with_material(MaterialId::Sand));
        tiny.tick(0, 0);
        assert_eq!(tiny.get(0, 0).unwrap().material(), Some(MaterialId::Sand));
    }

    proptest! {
        #[test]
        fn every_local_rule_conserves_complete_payloads_and_vertical_order(
            values in prop::array::uniform4(0u8..16),
            random in any::<u32>(),
        ) {
            let mut block = values.map(|value| Cell {
                material_id: match value {
                    0..=13 => u32::from(value),
                    14 => 99,
                    _ => u32::MAX,
                },
                ..Cell::default()
            });
            for (position, cell) in block.iter_mut().enumerate() {
                cell.flags_lifetime = 0x1000_0000 | position as u32;
                cell.temperature = position as f32 + 0.25;
                cell.aux = 0xa500_0000 | position as u32;
            }
            let updated = update_matter_block(block, random);
            for original in block {
                prop_assert_eq!(updated.iter().filter(|&&cell| cell == original).count(), 1);
            }
            for position in 0..4 {
                if properties(block[position]).is_none_or(|value| value.0 == SOLID) {
                    prop_assert_eq!(updated[position], block[position]);
                }
            }
            for column in 0..2 {
                let below = column + 2;
                let both_liquid = properties(block[column]).is_some_and(|value| value.0 == LIQUID)
                    && properties(block[below]).is_some_and(|value| value.0 == LIQUID);
                let directly_transposed = updated[column] == block[below]
                    && updated[below] == block[column];
                prop_assert!(!(both_liquid && directly_transposed));
            }
            if !block
                .iter()
                .any(|cell| properties(*cell).is_some_and(|value| value.0 == POWDER))
            {
                prop_assert!(top_liquid_density(updated) <= top_liquid_density(block));
            }
        }

    }

    #[test]
    fn independent_behavior_examples_are_hard_coded() {
        let wall = Cell::with_material(MaterialId::Wall);
        let sand_water = update_matter_block(
            [
                Cell::with_material(MaterialId::Sand),
                wall,
                Cell::with_material(MaterialId::Water),
                wall,
            ],
            0,
        );
        assert_eq!(sand_water[0].material(), Some(MaterialId::Water));
        assert_eq!(sand_water[2].material(), Some(MaterialId::Sand));

        let water_oil = update_matter_block(
            [
                Cell::with_material(MaterialId::Water),
                wall,
                Cell::with_material(MaterialId::Oil),
                wall,
            ],
            0,
        );
        assert_eq!(water_oil[0].material(), Some(MaterialId::Water));
        assert_eq!(water_oil[2].material(), Some(MaterialId::Oil));

        let smoke = update_matter_block(
            [
                Cell::with_material(MaterialId::Empty),
                wall,
                Cell::with_material(MaterialId::Smoke),
                wall,
            ],
            0,
        );
        assert_eq!(smoke[0].material(), Some(MaterialId::Smoke));
        assert_eq!(smoke[2].material(), Some(MaterialId::Empty));

        let oil_blocked = update_matter_block(
            [
                Cell::with_material(MaterialId::Oil),
                wall,
                Cell::with_material(MaterialId::Water),
                wall,
            ],
            0,
        );
        assert_eq!(oil_blocked[0].material(), Some(MaterialId::Oil));
        assert_eq!(oil_blocked[2].material(), Some(MaterialId::Water));

        let sand_diagonal = update_matter_block(
            [
                Cell::with_material(MaterialId::Sand),
                wall,
                wall,
                Cell::with_material(MaterialId::Empty),
            ],
            0,
        );
        assert_eq!(sand_diagonal[0].material(), Some(MaterialId::Empty));
        assert_eq!(sand_diagonal[3].material(), Some(MaterialId::Sand));

        let gas_diagonal = update_matter_block(
            [
                wall,
                Cell::with_material(MaterialId::Empty),
                Cell::with_material(MaterialId::Smoke),
                wall,
            ],
            0,
        );
        assert_eq!(gas_diagonal[1].material(), Some(MaterialId::Smoke));
        assert_eq!(gas_diagonal[2].material(), Some(MaterialId::Empty));

        let oil_row = [
            wall,
            wall,
            Cell::with_material(MaterialId::Oil),
            Cell::with_material(MaterialId::Empty),
        ];
        assert_eq!(update_matter_block(oil_row, 0), oil_row);
        assert_eq!(
            update_matter_block(oil_row, 3)[3].material(),
            Some(MaterialId::Oil),
        );

        let future = [
            Cell::with_material(MaterialId::Steam),
            wall,
            Cell::with_material(MaterialId::Empty),
            wall,
        ];
        assert_eq!(update_matter_block(future, 0), future);

        let left = Cell {
            aux: 11,
            ..Cell::with_material(MaterialId::Sand)
        };
        let right = Cell {
            aux: 22,
            ..Cell::with_material(MaterialId::Sand)
        };
        let contention = update_matter_block(
            [left, right, wall, Cell::with_material(MaterialId::Empty)],
            0,
        );
        assert_eq!(contention[0], left);
        assert_eq!(contention[3], right);
    }

    #[test]
    fn liquid_surface_circulation_is_mirrored_and_preserves_complete_cells() {
        let dense = tagged_cell(MaterialId::Water, 1);
        let surface = tagged_cell(MaterialId::Empty, 2);
        let direct = tagged_cell(MaterialId::Oil, 3);
        let reservoir = tagged_cell(MaterialId::Oil, 4);

        assert_eq!(
            update_matter_block([dense, surface, direct, reservoir], 0),
            [surface, reservoir, dense, direct]
        );
        assert_eq!(
            update_matter_block([surface, dense, reservoir, direct], 1),
            [reservoir, surface, direct, dense]
        );

        let smoke_surface = tagged_cell(MaterialId::Smoke, 5);
        assert_eq!(
            update_matter_block([dense, smoke_surface, direct, reservoir], 0),
            [smoke_surface, reservoir, dense, direct]
        );

        let lower_empty = tagged_cell(MaterialId::Empty, 6);
        assert_eq!(
            update_matter_block([dense, surface, direct, lower_empty], 0),
            [lower_empty, surface, direct, dense]
        );

        let unlike_reservoir = tagged_cell(MaterialId::Water, 7);
        let lava = tagged_cell(MaterialId::Lava, 8);
        assert_eq!(
            update_matter_block([lava, surface, unlike_reservoir, direct], 0),
            [lava, surface, unlike_reservoir, direct]
        );
    }

    #[test]
    fn packed_density_exchange_is_single_random_ordered_and_stable_when_layered() {
        let water_left = tagged_cell(MaterialId::Water, 1);
        let water_right = tagged_cell(MaterialId::Water, 2);
        let oil_left = tagged_cell(MaterialId::Oil, 3);
        let oil_right = tagged_cell(MaterialId::Oil, 4);
        let packed = [water_left, water_right, oil_left, oil_right];

        assert_eq!(
            update_matter_block(packed, 0),
            [oil_right, water_right, oil_left, water_left]
        );
        assert_eq!(
            update_matter_block(packed, 2),
            [water_left, oil_left, water_right, oil_right]
        );

        let layered = [oil_left, oil_right, water_left, water_right];
        for random in [0, 1, 2, 3, 0x1234_5678, u32::MAX] {
            assert_eq!(update_matter_block(layered, random), layered);
        }
    }

    #[test]
    fn vertical_liquid_shafts_and_partial_interfaces_never_transpose() {
        let wall = tagged_cell(MaterialId::Wall, 9);
        let water = tagged_cell(MaterialId::Water, 1);
        let oil = tagged_cell(MaterialId::Oil, 2);
        let other_oil = tagged_cell(MaterialId::Oil, 3);
        let shaft = [water, wall, oil, wall];
        let partial = [water, wall, oil, other_oil];

        for random in [0, 1, 2, 3, 4, 7, 0x1234_5678, u32::MAX] {
            assert_eq!(update_matter_block(shaft, random), shaft);
            assert_eq!(update_matter_block(partial, random), partial);
        }
    }

    #[test]
    fn open_water_stream_enters_oil_through_surface_circulation() {
        let mut world = World::new(6, 6).unwrap();
        let dense = tagged_cell(MaterialId::Water, 1);
        let surface = tagged_cell(MaterialId::Empty, 2);
        let direct = tagged_cell(MaterialId::Oil, 3);
        let reservoir = tagged_cell(MaterialId::Oil, 4);
        world.set(2, 2, dense);
        world.set(3, 2, surface);
        world.set(2, 3, direct);
        world.set(3, 3, reservoir);

        world.apply_partition(0, 0, 0x51a5_cafe);

        assert_eq!(world.get(2, 2), Some(surface));
        assert_eq!(world.get(3, 2), Some(reservoir));
        assert_eq!(world.get(2, 3), Some(dense));
        assert_eq!(world.get(3, 3), Some(direct));
    }

    #[test]
    fn perturbed_packed_inversion_forms_fingers_then_layers_deterministically() {
        const WIDTH: u32 = 12;
        const HEIGHT: u32 = 14;
        let build = || {
            let mut world = World::new(WIDTH, HEIGHT).unwrap();
            for x in 0..WIDTH {
                world.set(x, 0, Cell::with_material(MaterialId::Wall));
                world.set(x, HEIGHT - 1, Cell::with_material(MaterialId::Wall));
            }
            for y in 0..HEIGHT {
                world.set(0, y, Cell::with_material(MaterialId::Wall));
                world.set(WIDTH - 1, y, Cell::with_material(MaterialId::Wall));
            }
            for y in 5..9 {
                for x in 1..WIDTH - 1 {
                    world.set(x, y, Cell::with_material(MaterialId::Water));
                }
            }
            for y in 9..13 {
                for x in 1..WIDTH - 1 {
                    world.set(x, y, Cell::with_material(MaterialId::Oil));
                }
            }
            world.set(4, 8, Cell::with_material(MaterialId::Oil));
            world.set(5, 9, Cell::with_material(MaterialId::Water));
            world
        };

        let mut first = build();
        let mut replay = build();
        let mut previous_moment = liquid_vertical_moment(&first);
        for tick in 0..256 {
            for partition in 0..4 {
                first.apply_partition(partition, tick, 0x51a5_cafe);
                replay.apply_partition(partition, tick, 0x51a5_cafe);
                let next_moment = liquid_vertical_moment(&first);
                assert!(
                    next_moment >= previous_moment,
                    "liquid vertical moment fell at tick {tick}, partition {partition}"
                );
                previous_moment = next_moment;
            }
            if tick == 1 {
                let water_depths = (1..WIDTH - 1)
                    .map(|x| deepest_material_y(&first, x, MaterialId::Water).unwrap())
                    .collect::<Vec<_>>();
                assert_ne!(
                    water_depths.iter().min(),
                    water_depths.iter().max(),
                    "the unstable interface must form nonuniform fingers"
                );
            }
        }

        assert_eq!(first, replay, "identical seed/ticks must replay exactly");
        assert!((1..WIDTH - 1).all(|x| liquid_column_is_layered(&first, x)));
        assert_eq!(count(first.cells(), MaterialId::Water), 40);
        assert_eq!(count(first.cells(), MaterialId::Oil), 40);
    }

    #[test]
    fn already_layered_oil_over_water_world_is_stable() {
        let mut world = World::new(8, 6).unwrap();
        for x in 0..8 {
            world.set(x, 0, Cell::with_material(MaterialId::Oil));
            world.set(x, 1, Cell::with_material(MaterialId::Oil));
            world.set(x, 2, Cell::with_material(MaterialId::Water));
            world.set(x, 3, Cell::with_material(MaterialId::Water));
            world.set(x, 4, Cell::with_material(MaterialId::Wall));
            world.set(x, 5, Cell::with_material(MaterialId::Wall));
        }
        let initial = world.clone();
        for tick in 0..16 {
            for partition in 0..4 {
                world.apply_partition(partition, tick, 0x1234_5678);
            }
        }
        assert_eq!(world, initial);
    }

    #[test]
    fn phase_six_motion_literals_are_independent_and_density_ordered() {
        let wall = Cell::with_material(MaterialId::Wall);
        let fire_through_steam = update_matter_block(
            [
                Cell::with_material(MaterialId::Steam),
                wall,
                Cell::with_material(MaterialId::Fire),
                wall,
            ],
            0,
        );
        assert_eq!(fire_through_steam[0].material(), Some(MaterialId::Fire));
        assert_eq!(fire_through_steam[2].material(), Some(MaterialId::Steam));

        let steam_through_smoke = update_matter_block(
            [
                Cell::with_material(MaterialId::Smoke),
                wall,
                Cell::with_material(MaterialId::Steam),
                wall,
            ],
            0,
        );
        assert_eq!(steam_through_smoke[0].material(), Some(MaterialId::Steam));
        assert_eq!(steam_through_smoke[2].material(), Some(MaterialId::Smoke));

        let lava = update_matter_block(
            [
                Cell::with_material(MaterialId::Lava),
                wall,
                Cell::with_material(MaterialId::Empty),
                wall,
            ],
            0,
        );
        assert_eq!(lava[2].material(), Some(MaterialId::Lava));
    }

    #[test]
    fn every_phase_threshold_and_hysteresis_band_is_inclusive() {
        let cases = [
            (MaterialId::Water, -20.0, MaterialId::Ice),
            (MaterialId::Ice, -18.0, MaterialId::Water),
            (MaterialId::Water, 80.0, MaterialId::Steam),
            (MaterialId::Steam, 78.0, MaterialId::Water),
            (MaterialId::Stone, 1_080.0, MaterialId::Lava),
            (MaterialId::Lava, 880.0, MaterialId::Stone),
        ];
        for (material, temperature, expected) in cases {
            let output = evaluate_cell(initialized(material, temperature, 0, false), &[]);
            assert_eq!(
                output.material(),
                Some(expected),
                "{material:?} at {temperature}"
            );
        }

        assert_eq!(
            evaluate_cell(initialized(MaterialId::Water, -19.5, 0, false), &[]).material(),
            Some(MaterialId::Water)
        );
        assert_eq!(
            evaluate_cell(initialized(MaterialId::Ice, -18.5, 0, false), &[]).material(),
            Some(MaterialId::Ice)
        );
        assert_eq!(
            evaluate_cell(initialized(MaterialId::Water, 79.5, 0, false), &[]).material(),
            Some(MaterialId::Water)
        );
        assert_eq!(
            evaluate_cell(initialized(MaterialId::Steam, 78.5, 0, false), &[]).material(),
            Some(MaterialId::Steam)
        );
        assert_eq!(
            evaluate_cell(initialized(MaterialId::Stone, 1_079.0, 0, false), &[]).material(),
            Some(MaterialId::Stone)
        );
        assert_eq!(
            evaluate_cell(initialized(MaterialId::Lava, 881.0, 0, false), &[]).material(),
            Some(MaterialId::Lava)
        );

        let ice_in_band = evaluate_cell(initialized(MaterialId::Ice, -19.0, 0, false), &[]);
        let water_in_band = evaluate_cell(initialized(MaterialId::Water, -19.0, 0, false), &[]);
        assert_eq!(ice_in_band.material(), Some(MaterialId::Ice));
        assert_eq!(water_in_band.material(), Some(MaterialId::Water));
        let steam_in_band = evaluate_cell(initialized(MaterialId::Steam, 79.0, 0, false), &[]);
        let water_hot_band = evaluate_cell(initialized(MaterialId::Water, 79.0, 0, false), &[]);
        assert_eq!(steam_in_band.material(), Some(MaterialId::Steam));
        assert_eq!(water_hot_band.material(), Some(MaterialId::Water));
    }

    #[test]
    fn fresh_phase_six_defaults_are_observable_before_lifecycle() {
        let defaults = [
            (MaterialId::Smoke, 200.0, 120),
            (MaterialId::Steam, 100.0, 0),
            (MaterialId::Fire, 780.0, 48),
            (MaterialId::Wood, 0.0, 0),
            (MaterialId::Ice, -40.0, 0),
            (MaterialId::Lava, 1_180.0, 0),
        ];
        for (material, temperature, life) in defaults {
            let input = Cell {
                material_id: material as u32,
                flags_lifetime: 0x1234_0000,
                temperature: -123.0,
                aux: 0xfeed_beef,
            };
            let output = evaluate_cell(input, &[]);
            assert_eq!(output.material(), Some(material));
            assert_eq!(output.temperature, temperature);
            assert_eq!(lifetime(output), life);
            assert_eq!(
                output.flags_lifetime & GENERIC_FLAGS,
                0x1234_0000 & GENERIC_FLAGS
            );
            assert_eq!(
                output.flags_lifetime & THERMAL_INITIALIZED,
                THERMAL_INITIALIZED
            );
            assert_eq!(output.aux, input.aux);
        }
    }

    #[test]
    fn thermal_owned_bits_are_normalized_without_touching_opaque_payload() {
        let generic = 0x1555_0000 & GENERIC_FLAGS;
        let owned = LIFETIME_MASK | REPAIRED_OR_CLAMPED | BURNING | THERMAL_INITIALIZED;
        let water = Cell {
            material_id: MaterialId::Water as u32,
            flags_lifetime: generic | owned,
            temperature: 0.0,
            aux: 0xfeed_beef,
        };
        let water = evaluate_cell(water, &[]);
        assert_eq!(water.flags_lifetime, generic);
        assert_eq!(water.aux, 0xfeed_beef);

        let mut steam = initialized(MaterialId::Steam, 78.0, 0, false);
        steam.flags_lifetime |= generic | REPAIRED_OR_CLAMPED | BURNING | 37;
        steam.aux = 17;
        let water = evaluate_cell(steam, &[]);
        assert_eq!(water.material(), Some(MaterialId::Water));
        assert_eq!(water.flags_lifetime, generic);
        assert_eq!(water.aux, 17);

        let mut lava = initialized(MaterialId::Lava, 880.0, 0, false);
        lava.flags_lifetime |= generic | REPAIRED_OR_CLAMPED | BURNING | 91;
        lava.aux = 23;
        let stone = evaluate_cell(lava, &[]);
        assert_eq!(stone.material(), Some(MaterialId::Stone));
        assert_eq!(stone.flags_lifetime, generic);
        assert_eq!(stone.aux, 23);
    }

    #[test]
    fn weighted_conduction_known_answers_and_payload_ownership() {
        let generic = 0x2345_0000 & GENERIC_FLAGS;
        let mut metal = initialized(MaterialId::Metal, 100.0, 0, false);
        metal.flags_lifetime |= generic;
        metal.aux = 11;
        let mut stone = initialized(MaterialId::Stone, 0.0, 0, false);
        stone.flags_lifetime |= 0x1111_0000 & GENERIC_FLAGS;
        stone.aux = 22;
        let before_energy = 0.5 * metal.temperature + stone.temperature;
        conduct_pair(&mut metal, &mut stone);
        assert_close(metal.temperature, 86.666_664, 1.0e-5);
        assert_close(stone.temperature, 6.666_667, 1.0e-5);
        assert_close(
            0.5 * metal.temperature + stone.temperature,
            before_energy,
            1.0e-5,
        );
        assert_eq!(metal.material(), Some(MaterialId::Metal));
        assert_eq!(metal.flags_lifetime & GENERIC_FLAGS, generic);
        assert_eq!(metal.aux, 11);
        assert_eq!(stone.aux, 22);

        let mut metal = initialized(MaterialId::Metal, 100.0, 0, false);
        let mut wood = initialized(MaterialId::Wood, 0.0, 0, false);
        conduct_pair(&mut metal, &mut wood);
        assert_eq!(metal.temperature, 81.25);
        assert_eq!(wood.temperature, 6.25);

        let mut uniform_a = initialized(MaterialId::Water, 37.0, 0, false);
        let mut uniform_b = initialized(MaterialId::Metal, 37.0, 0, false);
        conduct_pair(&mut uniform_a, &mut uniform_b);
        assert_eq!([uniform_a.temperature, uniform_b.temperature], [37.0, 37.0]);

        let mut first = initialized(MaterialId::Metal, 123.25, 0, false);
        let mut second = initialized(MaterialId::Stone, -47.5, 0, false);
        let mut reversed_first = second;
        let mut reversed_second = first;
        conduct_pair(&mut first, &mut second);
        conduct_pair(&mut reversed_first, &mut reversed_second);
        assert_eq!(first.temperature, reversed_second.temperature);
        assert_eq!(second.temperature, reversed_first.temperature);
    }

    #[test]
    fn heat_colors_do_not_wrap_and_cover_odd_and_tiny_worlds() {
        let mut row = World::new(5, 1).unwrap();
        for x in 0..5 {
            row.set(x, 0, initialized(MaterialId::Metal, 0.0, 0, false));
        }
        row.set(4, 0, initialized(MaterialId::Metal, 100.0, 0, false));
        row.apply_heat_color(0, 0);
        assert_eq!(
            row.get(0, 0).unwrap().temperature,
            0.0,
            "right edge must not wrap"
        );
        assert_eq!(
            row.get(4, 0).unwrap().temperature,
            100.0,
            "odd tail is skipped"
        );
        row.apply_heat_color(0, 1);
        assert_eq!(row.get(3, 0).unwrap().temperature, 25.0);
        assert_eq!(row.get(4, 0).unwrap().temperature, 75.0);

        let mut column = World::new(1, 3).unwrap();
        column.set(0, 0, initialized(MaterialId::Metal, 100.0, 0, false));
        column.set(0, 1, initialized(MaterialId::Metal, 0.0, 0, false));
        column.set(0, 2, initialized(MaterialId::Metal, 0.0, 0, false));
        column.apply_heat_color(1, 0);
        column.apply_heat_color(1, 1);
        assert_eq!(column.get(0, 0).unwrap().temperature, 75.0);
        assert_eq!(column.get(0, 1).unwrap().temperature, 18.75);
        assert_eq!(column.get(0, 2).unwrap().temperature, 6.25);

        let mut tiny = World::new(1, 1).unwrap();
        tiny.set(0, 0, initialized(MaterialId::Water, -20.0, 0, false));
        for axis in 0..2 {
            for parity in 0..2 {
                tiny.apply_heat_color(axis, parity);
            }
        }
        assert_eq!(tiny.get(0, 0).unwrap().temperature, -20.0);
        tiny.apply_reactions();
        assert_eq!(tiny.get(0, 0).unwrap().material(), Some(MaterialId::Ice));
    }

    #[test]
    fn extreme_heat_inputs_are_repaired_clamped_and_finite() {
        let mut left = initialized(MaterialId::Metal, f32::MAX, 0, false);
        let mut right = initialized(MaterialId::Metal, f32::NEG_INFINITY, 0, false);
        conduct_pair(&mut left, &mut right);
        assert!(left.temperature.is_finite());
        assert!(right.temperature.is_finite());
        assert!((MIN_TEMPERATURE..=MAX_TEMPERATURE).contains(&left.temperature));
        assert!((MIN_TEMPERATURE..=MAX_TEMPERATURE).contains(&right.temperature));
    }

    #[test]
    fn spark_and_corrupt_cells_are_inert_to_evaluation_and_complete_ticks() {
        let sentinels = [
            Cell {
                material_id: MaterialId::Spark as u32,
                flags_lifetime: 0x9555_abcd,
                temperature: 321.25,
                aux: 0x1234_5678,
            },
            Cell {
                material_id: 0xffff_fffe,
                flags_lifetime: 0xd5a5_4321,
                temperature: -111.5,
                aux: 0xdead_beef,
            },
        ];

        for sentinel in sentinels {
            assert_eq!(
                evaluate_cell(sentinel, &[]),
                sentinel,
                "inert identifiers must not receive the fixed room bath"
            );

            let mut world = World::new(1, 1).unwrap();
            world.set(0, 0, sentinel);
            world.tick(37, 0x51a5_cafe);
            assert_eq!(world.get(0, 0), Some(sentinel));
        }
    }

    #[test]
    fn ignition_burning_quench_and_lifecycles_are_synchronous() {
        let fire_neighbor = initialized(MaterialId::Fire, 780.0, 20, false);
        let water_neighbor = initialized(MaterialId::Water, 0.0, 0, false);

        let hot_oil = evaluate_cell(initialized(MaterialId::Oil, 180.0, 0, false), &[]);
        assert_eq!(hot_oil.material(), Some(MaterialId::Fire));
        assert_eq!(lifetime(hot_oil), 80);
        assert_eq!(hot_oil.temperature, 780.0);
        assert_eq!(
            evaluate_cell(initialized(MaterialId::Oil, 179.9, 0, false), &[]).material(),
            Some(MaterialId::Oil)
        );
        let contact_oil = evaluate_cell(
            initialized(MaterialId::Oil, 60.0, 0, false),
            &[fire_neighbor],
        );
        assert_eq!(contact_oil.material(), Some(MaterialId::Fire));
        let mut owned_oil = initialized(MaterialId::Oil, 180.0, 0, false);
        owned_oil.flags_lifetime |= 0x2a55_0000 & GENERIC_FLAGS;
        owned_oil.aux = 0xdead_beef;
        let owned_fire = evaluate_cell(owned_oil, &[]);
        assert_eq!(
            owned_fire.flags_lifetime & GENERIC_FLAGS,
            owned_oil.flags_lifetime & GENERIC_FLAGS
        );
        assert_eq!(owned_fire.aux, owned_oil.aux);

        let hot_wood = evaluate_cell(initialized(MaterialId::Wood, 280.0, 0, false), &[]);
        assert_eq!(hot_wood.material(), Some(MaterialId::Wood));
        assert_ne!(hot_wood.flags_lifetime & BURNING, 0);
        assert_eq!(lifetime(hot_wood), 160);
        assert_eq!(hot_wood.temperature, 700.0);
        assert_eq!(
            evaluate_cell(initialized(MaterialId::Wood, 279.9, 0, false), &[]).flags_lifetime
                & BURNING,
            0
        );
        let contact_wood = evaluate_cell(
            initialized(MaterialId::Wood, 100.0, 0, false),
            &[fire_neighbor],
        );
        assert_ne!(contact_wood.flags_lifetime & BURNING, 0);

        let burning = initialized(MaterialId::Wood, 710.0, 1, true);
        let burned_out = evaluate_cell(burning, &[]);
        assert_eq!(burned_out.material(), Some(MaterialId::Fire));
        assert_eq!(lifetime(burned_out), 24);
        let quenched_wood = evaluate_cell(burning, &[water_neighbor]);
        assert_eq!(quenched_wood.material(), Some(MaterialId::Wood));
        assert_eq!(quenched_wood.flags_lifetime & BURNING, 0);
        assert_eq!(lifetime(quenched_wood), 0);

        let fire = initialized(MaterialId::Fire, 700.0, 2, false);
        let surviving = evaluate_cell(fire, &[]);
        assert_eq!(surviving.material(), Some(MaterialId::Fire));
        assert_eq!(lifetime(surviving), 1);
        assert_eq!(surviving.temperature, 780.0);
        let extinguished = evaluate_cell(fire, &[water_neighbor]);
        assert_eq!(extinguished.material(), Some(MaterialId::Smoke));
        assert_eq!(lifetime(extinguished), 120);
        assert_close(extinguished.temperature, 200.0 * ROOM_RELAXATION, 1.0e-6);
        let mut owned_fire = initialized(MaterialId::Fire, 700.0, 1, false);
        owned_fire.flags_lifetime |= 0x1555_0000 & GENERIC_FLAGS;
        owned_fire.aux = 0x1234_5678;
        let owned_smoke = evaluate_cell(owned_fire, &[]);
        assert_eq!(
            owned_smoke.flags_lifetime & GENERIC_FLAGS,
            owned_fire.flags_lifetime & GENERIC_FLAGS
        );
        assert_eq!(owned_smoke.aux, owned_fire.aux);

        let smoke = evaluate_cell(initialized(MaterialId::Smoke, 200.0, 1, false), &[]);
        assert_eq!(smoke, canonical_empty());
    }

    #[test]
    fn lava_water_contacts_flash_and_quench_from_stable_neighbors() {
        let lava = initialized(MaterialId::Lava, 1_180.0, 0, false);
        let water = initialized(MaterialId::Water, 0.0, 0, false);
        let ice = initialized(MaterialId::Ice, -40.0, 0, false);

        let steam = evaluate_cell(water, &[lava]);
        assert_eq!(steam.material(), Some(MaterialId::Steam));
        assert_close(steam.temperature, 100.0 * ROOM_RELAXATION, 1.0e-6);
        let ice_steam = evaluate_cell(ice, &[lava]);
        assert_eq!(ice_steam.material(), Some(MaterialId::Steam));

        let two_contacts = evaluate_cell(lava, &[water, ice]);
        assert_eq!(two_contacts.material(), Some(MaterialId::Lava));
        let three_contacts = evaluate_cell(lava, &[water, ice, water]);
        assert_eq!(three_contacts.material(), Some(MaterialId::Stone));
        assert_close(
            three_contacts.temperature,
            1_180.0 * ROOM_RELAXATION,
            1.0e-4,
        );
    }

    #[test]
    fn reaction_snapshot_prevents_same_tick_fire_cascade() {
        let mut world = World::new(3, 1).unwrap();
        world.set(0, 0, initialized(MaterialId::Fire, 780.0, 200, false));
        world.set(1, 0, initialized(MaterialId::Wood, 100.0, 0, false));
        world.set(2, 0, initialized(MaterialId::Wood, 120.0, 0, false));
        world.apply_reactions();
        assert_ne!(world.get(1, 0).unwrap().flags_lifetime & BURNING, 0);
        assert_eq!(world.get(2, 0).unwrap().flags_lifetime & BURNING, 0);
        world.apply_reactions();
        assert_eq!(
            world.get(2, 0).unwrap().flags_lifetime & BURNING,
            0,
            "burning Wood is not cardinal Fire or Lava"
        );
        for _ in 0..159 {
            world.apply_reactions();
        }
        assert_eq!(world.get(1, 0).unwrap().material(), Some(MaterialId::Fire));
        assert_eq!(world.get(2, 0).unwrap().flags_lifetime & BURNING, 0);
        world.apply_reactions();
        assert_ne!(
            world.get(2, 0).unwrap().flags_lifetime & BURNING,
            0,
            "propagation advances only after the middle fuel becomes Fire"
        );
    }

    #[test]
    fn reversible_families_payloads_and_replay_are_conserved() {
        let generic = 0x1555_0000 & GENERIC_FLAGS;
        let mut water = initialized(MaterialId::Water, 80.0, 0, false);
        water.flags_lifetime |= generic;
        water.aux = 0xaaaa_5555;
        let steam = evaluate_cell(water, &[]);
        assert_eq!(steam.material(), Some(MaterialId::Steam));
        assert_eq!(steam.flags_lifetime & GENERIC_FLAGS, generic);
        assert_eq!(steam.aux, water.aux);

        let materials = [
            MaterialId::Water,
            MaterialId::Ice,
            MaterialId::Steam,
            MaterialId::Stone,
            MaterialId::Lava,
        ];
        let mut world = World::new(5, 1).unwrap();
        for (x, material) in materials.into_iter().enumerate() {
            let temperature = match material {
                MaterialId::Water => -20.0,
                MaterialId::Ice => -18.0,
                MaterialId::Steam => 78.0,
                MaterialId::Stone => 1_080.0,
                MaterialId::Lava => 881.0,
                _ => unreachable!(),
            };
            world.set(x as u32, 0, initialized(material, temperature, 0, false));
        }
        let water_family_before = family_count(
            world.cells(),
            &[MaterialId::Water, MaterialId::Ice, MaterialId::Steam],
        );
        let rock_family_before =
            family_count(world.cells(), &[MaterialId::Stone, MaterialId::Lava]);
        world.apply_reactions();
        assert_eq!(
            family_count(
                world.cells(),
                &[MaterialId::Water, MaterialId::Ice, MaterialId::Steam]
            ),
            water_family_before
        );
        assert_eq!(
            family_count(world.cells(), &[MaterialId::Stone, MaterialId::Lava]),
            rock_family_before
        );

        let mut first = World::new(5, 3).unwrap();
        first.set(2, 1, initialized(MaterialId::Fire, 780.0, 8, false));
        first.set(2, 2, initialized(MaterialId::Wood, 120.0, 0, false));
        let mut second = first.clone();
        for tick in 0..12 {
            first.tick(tick, 0x51a5);
            second.tick(tick, 0x51a5);
        }
        assert_eq!(first, second, "oracle replay must be deterministic");
        assert!(
            first
                .cells()
                .iter()
                .all(|cell| cell.temperature.is_finite())
        );
    }

    #[test]
    fn independent_literal_tables_have_hard_coded_sentinels() {
        let steam = properties(Cell::with_material(MaterialId::Steam)).unwrap();
        let fire = properties(Cell::with_material(MaterialId::Fire)).unwrap();
        let lava = properties(Cell::with_material(MaterialId::Lava)).unwrap();
        assert_eq!(steam, (GAS, 4, 224));
        assert_eq!(fire, (GAS, 1, 224));
        assert_eq!(lava, (LIQUID, 210, 24));
        let metal = thermal_properties(MaterialId::Metal as u32).unwrap();
        let wood = thermal_properties(MaterialId::Wood as u32).unwrap();
        assert_eq!((metal.capacity, metal.conductivity), (0.5, 0.50));
        assert_eq!((wood.capacity, wood.conductivity), (1.5, 0.25));
        assert!(thermal_properties(MaterialId::Spark as u32).is_none());
    }

    proptest! {
        #[test]
        fn conducting_pairs_preserve_weighted_energy_within_the_frozen_bound(
            first_index in 0usize..12,
            second_index in 0usize..12,
            first_temperature in -200.0f32..2000.0,
            second_temperature in -200.0f32..2000.0,
        ) {
            let materials = [
                MaterialId::Wall,
                MaterialId::Sand,
                MaterialId::Stone,
                MaterialId::Metal,
                MaterialId::Water,
                MaterialId::Oil,
                MaterialId::Smoke,
                MaterialId::Steam,
                MaterialId::Fire,
                MaterialId::Wood,
                MaterialId::Ice,
                MaterialId::Lava,
            ];
            let first_material = materials[first_index];
            let second_material = materials[second_index];
            let first_properties = thermal_properties(first_material as u32).unwrap();
            let second_properties = thermal_properties(second_material as u32).unwrap();
            let before = first_properties.capacity * first_temperature
                + second_properties.capacity * second_temperature;
            let scale = (first_properties.capacity * first_temperature).abs()
                + (second_properties.capacity * second_temperature).abs();
            let bound = 16.0 * f32::EPSILON * scale.max(1.0);
            let mut first = initialized(first_material, first_temperature, 0, false);
            let mut second = initialized(second_material, second_temperature, 0, false);
            conduct_pair(&mut first, &mut second);
            let after = first_properties.capacity * first.temperature
                + second_properties.capacity * second.temperature;
            prop_assert!(first.temperature.is_finite());
            prop_assert!(second.temperature.is_finite());
            prop_assert!(
                (after - before).abs() <= bound,
                "weighted energy drift {} exceeds {} for {:?}/{:?}",
                (after - before).abs(),
                bound,
                first_material,
                second_material,
            );
        }
    }

    fn initialized(material: MaterialId, temperature: f32, life: u32, burning: bool) -> Cell {
        Cell {
            material_id: material as u32,
            flags_lifetime: THERMAL_INITIALIZED | life | if burning { BURNING } else { 0 },
            temperature,
            aux: 0,
        }
    }

    fn assert_close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}"
        );
    }

    fn family_count(cells: &[Cell], materials: &[MaterialId]) -> usize {
        cells
            .iter()
            .filter(|cell| {
                materials
                    .iter()
                    .any(|material| cell.material_id == *material as u32)
            })
            .count()
    }

    fn tagged_cell(material: MaterialId, tag: u32) -> Cell {
        Cell {
            flags_lifetime: 0x1000_0000 | tag,
            temperature: tag as f32 + 0.25,
            aux: 0xa500_0000 | tag,
            ..Cell::with_material(material)
        }
    }

    fn liquid_vertical_moment(world: &World) -> u64 {
        let mut moment = 0_u64;
        for y in 0..world.height() {
            for x in 0..world.width() {
                let density = match world.get(x, y).unwrap().material_id {
                    5 => 100_u64,
                    6 => 80_u64,
                    12 => 210_u64,
                    _ => 0,
                };
                moment += density * u64::from(y);
            }
        }
        moment
    }

    fn top_liquid_density(cells: [Cell; 4]) -> u32 {
        [cells[0], cells[1]]
            .into_iter()
            .filter_map(properties)
            .filter(|value| value.0 == LIQUID)
            .map(|value| value.1)
            .sum()
    }

    fn deepest_material_y(world: &World, x: u32, material: MaterialId) -> Option<u32> {
        (0..world.height())
            .rev()
            .find(|&y| world.get(x, y).unwrap().material_id == material as u32)
    }

    fn liquid_column_is_layered(world: &World, x: u32) -> bool {
        let mut reached_water = false;
        for y in 0..world.height() {
            match world.get(x, y).unwrap().material_id {
                5 => reached_water = true,
                6 if reached_water => return false,
                _ => {}
            }
        }
        true
    }

    fn air_bits_equal(left: AirCell, right: AirCell) -> bool {
        left.pressure.to_bits() == right.pressure.to_bits()
            && left.velocity_x.to_bits() == right.velocity_x.to_bits()
            && left.velocity_y.to_bits() == right.velocity_y.to_bits()
            && left.ambient_temperature.to_bits() == right.ambient_temperature.to_bits()
    }

    fn assert_air_bits_eq(actual: AirCell, expected: AirCell) {
        assert!(
            air_bits_equal(actual, expected),
            "expected {expected:?}, got {actual:?}"
        );
    }

    fn air_norm(air: &[AirCell]) -> f64 {
        air.iter()
            .map(|cell| {
                f64::from(cell.pressure).powi(2)
                    + f64::from(cell.velocity_x).powi(2)
                    + f64::from(cell.velocity_y).powi(2)
                    + (f64::from(cell.ambient_temperature) / 100.0).powi(2)
            })
            .sum::<f64>()
            .sqrt()
    }

    fn count(cells: &[Cell], material: MaterialId) -> usize {
        cells
            .iter()
            .filter(|cell| cell.material_id == material as u32)
            .count()
    }
}
