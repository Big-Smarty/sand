//! Test-only scalar reference rules. This crate is never used by the runtime.

use sand_shared::{Cell, MaterialId};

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
    let first_column = (random & 1) as usize;

    if !reference_surface_circulation(&mut cells, &mut moved, first_column) {
        reference_surface_circulation(&mut cells, &mut moved, 1 - first_column);
    }

    reference_vertical(&mut cells, &mut moved, first_column);
    reference_vertical(&mut cells, &mut moved, 1 - first_column);

    let first_diagonal = ((random >> 1) & 1) as usize;
    reference_free_fall_diagonal(&mut cells, &mut moved, first_diagonal);
    reference_free_fall_diagonal(&mut cells, &mut moved, 1 - first_diagonal);
    reference_rise_diagonal(&mut cells, &mut moved, first_diagonal);
    reference_rise_diagonal(&mut cells, &mut moved, 1 - first_diagonal);

    if reference_packed_liquid_block(cells)
        && !reference_density_exchange(&mut cells, &mut moved, first_diagonal)
    {
        reference_density_exchange(&mut cells, &mut moved, 1 - first_diagonal);
    }

    let lateral_random = reference_hash(random ^ 0xA511_E9B3);
    let rows = if random & 4 == 0 {
        [(2, 3), (0, 1)]
    } else {
        [(0, 1), (2, 3)]
    };
    reference_lateral(&mut cells, &mut moved, rows[0].0, rows[0].1, lateral_random);
    reference_lateral(
        &mut cells,
        &mut moved,
        rows[1].0,
        rows[1].1,
        lateral_random.rotate_left(11),
    );
    cells
}

const fn reference_hash(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^ (value >> 16)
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

fn evaluate_cell(mut cell: Cell, neighbors: &[Cell]) -> Cell {
    repair_cell_temperature(&mut cell);
    cell.flags_lifetime &= !REPAIRED_OR_CLAMPED;
    if let Some(initialized) = initialized_phase_six(cell) {
        return initialized;
    }
    cell = normalize_thermal_flags(cell);

    let touches_quenchant = has_material(neighbors, MaterialId::Water, Some(MaterialId::Ice));
    let touches_igniter = has_material(neighbors, MaterialId::Fire, Some(MaterialId::Lava));
    cell = match cell.material_id {
        3 if cell.temperature >= 1_080.0 => with_thermal_state(cell, MaterialId::Lava, 0, false),
        5 if has_material(neighbors, MaterialId::Lava, None) => {
            cell.temperature = cell.temperature.max(100.0);
            with_thermal_state(cell, MaterialId::Steam, 0, false)
        }
        5 if cell.temperature <= -20.0 => with_thermal_state(cell, MaterialId::Ice, 0, false),
        5 if cell.temperature >= 80.0 => with_thermal_state(cell, MaterialId::Steam, 0, false),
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
        8 if cell.temperature <= 78.0 => with_thermal_state(cell, MaterialId::Water, 0, false),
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
    if active_occupied && !source {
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
#[derive(Clone, Debug, PartialEq)]
pub struct World {
    width: u32,
    height: u32,
    cells: Vec<Cell>,
}

impl World {
    /// Creates an empty world, returning `None` if its allocation size overflows.
    pub fn new(width: u32, height: u32) -> Option<Self> {
        let len = usize::try_from(width.checked_mul(height)?).ok()?;
        Some(Self {
            width,
            height,
            cells: vec![Cell::default(); len],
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

    fn index(&self, x: u32, y: u32) -> Option<usize> {
        (x < self.width && y < self.height).then(|| self.index_unchecked(x, y))
    }

    fn index_unchecked(&self, x: u32, y: u32) -> usize {
        (y * self.width + x) as usize
    }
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

    fn count(cells: &[Cell], material: MaterialId) -> usize {
        cells
            .iter()
            .filter(|cell| cell.material_id == material as u32)
            .count()
    }
}
