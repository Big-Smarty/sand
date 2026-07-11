//! Test-only scalar reference rules. This crate is never used by the runtime.

use sand_shared::{Cell, MaterialId};

const EMPTY: u32 = 0;
const SOLID: u32 = 1;
const POWDER: u32 = 2;
const LIQUID: u32 = 3;
const GAS: u32 = 4;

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
    reference_vertical(&mut cells, &mut moved, first_column);
    reference_vertical(&mut cells, &mut moved, 1 - first_column);

    let first_diagonal = ((random >> 1) & 1) as usize;
    reference_fall_diagonal(&mut cells, &mut moved, first_diagonal);
    reference_fall_diagonal(&mut cells, &mut moved, 1 - first_diagonal);
    reference_rise_diagonal(&mut cells, &mut moved, first_diagonal);
    reference_rise_diagonal(&mut cells, &mut moved, 1 - first_diagonal);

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
        _ => None,
    }
}

fn reference_can_fall(source: Cell, destination: Cell) -> bool {
    let (Some((source_kind, source_density, _)), Some((destination_kind, destination_density, _))) =
        (properties(source), properties(destination))
    else {
        return false;
    };
    (source_kind == POWDER || source_kind == LIQUID)
        && (destination_kind == EMPTY
            || destination_kind == GAS
            || (destination_kind == LIQUID && source_density > destination_density))
}

fn reference_can_rise(source: Cell, destination: Cell) -> bool {
    let (Some((source_kind, source_density, _)), Some((destination_kind, destination_density, _))) =
        (properties(source), properties(destination))
    else {
        return false;
    };
    source_kind == GAS
        && (destination_kind == EMPTY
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
    if reference_can_fall(cells[column], cells[bottom]) {
        reference_swap(cells, moved, column, bottom);
    } else if reference_can_rise(cells[bottom], cells[column]) {
        reference_swap(cells, moved, bottom, column);
    }
}

fn reference_fall_diagonal(cells: &mut [Cell; 4], moved: &mut u8, column: usize) {
    let bottom = column + 2;
    let target = (1 - column) + 2;
    if !reference_can_fall(cells[column], cells[bottom])
        && reference_can_fall(cells[column], cells[target])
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

fn reference_swap(cells: &mut [Cell; 4], moved: &mut u8, left: usize, right: usize) {
    let positions = (1_u8 << left) | (1_u8 << right);
    if *moved & positions == 0 {
        cells.swap(left, right);
        *moved |= positions;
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
            cells: vec![Cell::with_material(MaterialId::Empty); len],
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

    /// Executes all four partitions that form one simulation tick.
    pub fn tick(&mut self, tick: u32, seed: u32) {
        for partition in 0..4 {
            self.apply_partition(partition, tick, seed);
        }
    }

    fn index(&self, x: u32, y: u32) -> Option<usize> {
        (x < self.width && y < self.height).then(|| self.index_unchecked(x, y))
    }

    fn index_unchecked(&self, x: u32, y: u32) -> usize {
        (y * self.width + x) as usize
    }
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
            assert_eq!(
                sand_shared::counter_random(index, tick, partition, seed),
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
        fn every_local_rule_conserves_materials(values in prop::array::uniform4(0u8..8), random in any::<u32>()) {
            let block = values.map(|value| Cell::with_material(match value {
                0 => MaterialId::Empty,
                1 => MaterialId::Wall,
                2 => MaterialId::Sand,
                3 => MaterialId::Stone,
                4 => MaterialId::Metal,
                5 => MaterialId::Water,
                6 => MaterialId::Oil,
                _ => MaterialId::Smoke,
            }));
            let updated = update_matter_block(block, random);
            for material in [
                MaterialId::Empty, MaterialId::Wall, MaterialId::Sand, MaterialId::Stone,
                MaterialId::Metal, MaterialId::Water, MaterialId::Oil, MaterialId::Smoke,
            ] {
                prop_assert_eq!(count(&block, material), count(&updated, material));
            }
        }

        #[test]
        fn independent_rule_matches_production_for_full_cells(
            ids in prop::array::uniform4(0u32..16),
            payloads in prop::array::uniform4(any::<u32>()),
            random in any::<u32>(),
        ) {
            let block = core::array::from_fn(|index| Cell {
                material_id: ids[index],
                flags_lifetime: payloads[index],
                temperature: payloads[index] as f32,
                aux: !payloads[index],
            });
            prop_assert_eq!(
                update_matter_block(block, random),
                sand_shared::update_matter_block(block, random)
            );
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
        assert_eq!(water_oil[0].material(), Some(MaterialId::Oil));
        assert_eq!(water_oil[2].material(), Some(MaterialId::Water));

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

    fn count(cells: &[Cell], material: MaterialId) -> usize {
        cells
            .iter()
            .filter(|cell| cell.material_id == material as u32)
            .count()
    }
}
