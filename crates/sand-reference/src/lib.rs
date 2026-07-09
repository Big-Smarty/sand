//! Test-only scalar reference rules. This crate is never used by the runtime.

use sand_shared::{Cell, MaterialId, counter_random};

/// Applies the Phase 3 Empty/Wall/Sand rule to one row-major 2×2 block.
///
/// Indices are top-left, top-right, bottom-left, and bottom-right. Sand first
/// falls vertically into Empty, then may move diagonally when directly blocked.
/// Every move is a swap, so material counts are conserved.
pub fn update_sand_block(mut cells: [Cell; 4], random: u32) -> [Cell; 4] {
    let order = if random & 1 == 0 { [0, 1] } else { [1, 0] };

    for column in order {
        let below = column + 2;
        if is_material(cells[column], MaterialId::Sand)
            && is_material(cells[below], MaterialId::Empty)
        {
            cells.swap(column, below);
        }
    }

    for column in order {
        let below = column + 2;
        let diagonal = (1 - column) + 2;
        if is_material(cells[column], MaterialId::Sand)
            && !is_material(cells[below], MaterialId::Empty)
            && is_material(cells[diagonal], MaterialId::Empty)
        {
            cells.swap(column, diagonal);
        }
    }

    cells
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
                let random = counter_random(indices[0] as u32, tick, partition, seed);
                let updated = update_sand_block(block, random);
                for (index, cell) in indices.into_iter().zip(updated) {
                    self.cells[index] = cell;
                }
                x += 2;
            }
            y += 2;
        }
    }

    /// Executes all four partitions that form one Phase 3 simulation tick.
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

fn is_material(cell: Cell, material: MaterialId) -> bool {
    cell.material_id == material as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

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
        let updated = update_sand_block(block, 1);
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
        fn every_local_rule_conserves_materials(values in prop::array::uniform4(0u8..3), random in any::<u32>()) {
            let block = values.map(|value| Cell::with_material(match value {
                0 => MaterialId::Empty,
                1 => MaterialId::Wall,
                _ => MaterialId::Sand,
            }));
            let updated = update_sand_block(block, random);
            for material in [MaterialId::Empty, MaterialId::Wall, MaterialId::Sand] {
                prop_assert_eq!(count(&block, material), count(&updated, material));
            }
        }
    }

    fn count(cells: &[Cell], material: MaterialId) -> usize {
        cells
            .iter()
            .filter(|cell| cell.material_id == material as u32)
            .count()
    }
}
