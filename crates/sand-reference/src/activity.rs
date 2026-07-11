//! Independent scalar oracle for Phase 8 fine-tile activity scheduling.

use super::{
    World, conduct_pair, reference_counter_random, two_cells_mut, update_matter_block_with_air,
};
use sand_shared::Cell;

/// Fine-grid width and height represented by one Phase 8 activity tile.
pub const ACTIVITY_TILE_SIZE: u32 = 16;

const MATTER_LANES_PER_AXIS: u32 = 8;
const HEAT_LANES_PER_AXIS: u32 = 8;
const HEAT_HALVES: u32 = 2;

/// Independently derived activity masks and row-major compact tile list.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ActivityPlan {
    tile_width: u32,
    tile_height: u32,
    base_mask: Vec<u32>,
    scheduled_mask: Vec<u32>,
    compact_tiles: Vec<u32>,
}

impl ActivityPlan {
    /// Returns the number of activity tiles along the fine-grid x axis.
    pub const fn tile_width(&self) -> u32 {
        self.tile_width
    }

    /// Returns the number of activity tiles along the fine-grid y axis.
    pub const fn tile_height(&self) -> u32 {
        self.tile_height
    }

    /// Returns the independently probed row-major zero-or-one activity mask.
    pub fn base_mask(&self) -> &[u32] {
        &self.base_mask
    }

    /// Returns the exact row-major 3x3-halo zero-or-one mask.
    pub fn scheduled_mask(&self) -> &[u32] {
        &self.scheduled_mask
    }

    /// Returns scheduled tile indices compacted in deterministic row-major order.
    ///
    /// Production compaction order is intentionally unspecified. This order is only
    /// the scalar oracle's canonical representation of the scheduled set.
    pub fn compact_tiles(&self) -> &[u32] {
        &self.compact_tiles
    }

    /// Validates that `order` contains every scheduled tile exactly once.
    pub fn validate_compact_order(&self, order: &[u32]) -> Result<(), ActivityOrderError> {
        let tile_count = self.scheduled_mask.len();
        let mut seen = vec![false; tile_count];
        for &tile in order {
            let Ok(index) = usize::try_from(tile) else {
                return Err(ActivityOrderError::TileOutOfRange);
            };
            if index >= tile_count {
                return Err(ActivityOrderError::TileOutOfRange);
            }
            if seen[index] {
                return Err(ActivityOrderError::DuplicateTile);
            }
            if self.scheduled_mask[index] == 0 {
                return Err(ActivityOrderError::UnscheduledTile);
            }
            seen[index] = true;
        }
        if self
            .scheduled_mask
            .iter()
            .zip(seen)
            .any(|(&scheduled, seen)| scheduled != 0 && !seen)
        {
            return Err(ActivityOrderError::MissingScheduledTile);
        }
        Ok(())
    }
}

/// Rejection reason for a caller-supplied compact tile order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActivityOrderError {
    /// A tile index does not name an allocated activity tile.
    TileOutOfRange,
    /// The order contains one tile more than once.
    DuplicateTile,
    /// The order contains an in-range tile that the exact halo did not schedule.
    UnscheduledTile,
    /// At least one scheduled tile is absent from the order.
    MissingScheduledTile,
}

impl core::fmt::Display for ActivityOrderError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(match self {
            Self::TileOutOfRange => "compact tile index is out of range",
            Self::DuplicateTile => "compact tile order contains a duplicate",
            Self::UnscheduledTile => "compact tile order contains an unscheduled tile",
            Self::MissingScheduledTile => "compact tile order omits a scheduled tile",
        })
    }
}

impl std::error::Error for ActivityOrderError {}

impl World {
    /// Probes the current tick, applies an exact Chebyshev-one halo, and compacts it.
    ///
    /// This implementation duplicates the Phase 8 tile mappings and iterates the
    /// independent scalar matter and heat rules. It does not call a production
    /// classifier or sparse-dispatch mapping helper.
    pub fn activity_plan(&self, tick: u32, seed: u32) -> ActivityPlan {
        let (tile_width, tile_height) = activity_extents(self.width, self.height);
        let tile_count = usize::try_from(tile_width * tile_height)
            .expect("reference activity tile count must fit usize");
        let mut base_mask = vec![0; tile_count];
        for tile_y in 0..tile_height {
            for tile_x in 0..tile_width {
                let index = tile_index(tile_width, tile_x, tile_y);
                base_mask[index] = u32::from(self.tile_changes(tile_x, tile_y, tick, seed));
            }
        }
        let scheduled_mask = dilate_chebyshev_one(&base_mask, tile_width, tile_height);
        let compact_tiles = scheduled_mask
            .iter()
            .enumerate()
            .filter(|&(_, &scheduled)| scheduled != 0)
            .map(|(index, _)| u32::try_from(index).expect("tile index must fit u32"))
            .collect();
        ActivityPlan {
            tile_width,
            tile_height,
            base_mask,
            scheduled_mask,
            compact_tiles,
        }
    }

    /// Executes the Phase 8 sparse fine chain in canonical row-major compact order.
    ///
    /// The unchanged Phase 7 coupling, reaction, source, commit, and air tail then
    /// executes densely. The returned plan describes the tick-start probe.
    pub fn tick_phase_eight_activity(&mut self, tick: u32, seed: u32) -> ActivityPlan {
        let plan = self.activity_plan(tick, seed);
        let order = plan.compact_tiles.clone();
        self.execute_activity_tick(tick, seed, &plan, &order);
        plan
    }

    /// Executes one Phase 8 activity tick in a caller-selected compact tile order.
    ///
    /// `order` must contain the exact scheduled set once each. Its ordering affects
    /// only tile iteration within one color: all p0 tiles execute before any p1 tile,
    /// and the same separate-pass rule applies to every matter and heat color.
    pub fn tick_phase_eight_activity_in_order(
        &mut self,
        tick: u32,
        seed: u32,
        order: &[u32],
    ) -> Result<ActivityPlan, ActivityOrderError> {
        let plan = self.activity_plan(tick, seed);
        plan.validate_compact_order(order)?;
        self.execute_activity_tick(tick, seed, &plan, order);
        Ok(plan)
    }

    fn tile_changes(&self, tile_x: u32, tile_y: u32, tick: u32, seed: u32) -> bool {
        for partition in 0..4 {
            for local_y in 0..MATTER_LANES_PER_AXIS {
                for local_x in 0..MATTER_LANES_PER_AXIS {
                    let (origin_x, origin_y) =
                        matter_origin(tile_x, tile_y, local_x, local_y, partition);
                    if self.matter_primitive_changes(origin_x, origin_y, partition, tick, seed) {
                        return true;
                    }
                }
            }
        }

        for axis in 0..2 {
            for parity in 0..2 {
                for half in 0..HEAT_HALVES {
                    for local_y in 0..HEAT_LANES_PER_AXIS {
                        for local_x in 0..HEAT_LANES_PER_AXIS {
                            let (first_x, first_y, second_x, second_y) = heat_endpoints(
                                tile_x, tile_y, local_x, local_y, axis, parity, half,
                            );
                            if self.heat_primitive_changes(first_x, first_y, second_x, second_y) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }

    fn matter_primitive_changes(
        &self,
        origin_x: u32,
        origin_y: u32,
        partition: u32,
        tick: u32,
        seed: u32,
    ) -> bool {
        if origin_x + 1 >= self.width || origin_y + 1 >= self.height {
            return false;
        }
        let indices = [
            self.index_unchecked(origin_x, origin_y),
            self.index_unchecked(origin_x + 1, origin_y),
            self.index_unchecked(origin_x, origin_y + 1),
            self.index_unchecked(origin_x + 1, origin_y + 1),
        ];
        let before = indices.map(|index| self.cells[index]);
        let random = reference_counter_random(indices[0] as u32, tick, partition, seed);
        let air_index = self.air_index_for_fine(origin_x + 1, origin_y + 1);
        let after = update_matter_block_with_air(before, random, self.air_a[air_index]);
        !cell_arrays_equal_bits(before, after)
    }

    fn heat_primitive_changes(
        &self,
        first_x: u32,
        first_y: u32,
        second_x: u32,
        second_y: u32,
    ) -> bool {
        if first_x >= self.width
            || first_y >= self.height
            || second_x >= self.width
            || second_y >= self.height
        {
            return false;
        }
        let before = [
            self.cells[self.index_unchecked(first_x, first_y)],
            self.cells[self.index_unchecked(second_x, second_y)],
        ];
        let mut after = before;
        let (first, second) = after.split_at_mut(1);
        conduct_pair(&mut first[0], &mut second[0]);
        !cell_arrays_equal_bits(before, after)
    }

    fn execute_activity_tick(&mut self, tick: u32, seed: u32, plan: &ActivityPlan, order: &[u32]) {
        for partition in 0..4 {
            self.apply_activity_partition(partition, tick, seed, plan.tile_width, order);
        }
        for (axis, parity) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            self.apply_activity_heat(axis, parity, plan.tile_width, order);
        }

        self.apply_cell_air_coupling();
        let proposals = self.evaluate_phase_seven_proposals();
        self.apply_air_sources(&proposals);
        self.commit_phase_seven_proposals(&proposals);
        self.apply_air_pressure();
        self.apply_air_velocity();
        self.apply_air_transport();
    }

    fn apply_activity_partition(
        &mut self,
        partition: u32,
        tick: u32,
        seed: u32,
        tile_width: u32,
        order: &[u32],
    ) {
        for &tile in order {
            let tile_x = tile % tile_width;
            let tile_y = tile / tile_width;
            for local_y in 0..MATTER_LANES_PER_AXIS {
                for local_x in 0..MATTER_LANES_PER_AXIS {
                    let (origin_x, origin_y) =
                        matter_origin(tile_x, tile_y, local_x, local_y, partition);
                    if origin_x + 1 >= self.width || origin_y + 1 >= self.height {
                        continue;
                    }
                    let indices = [
                        self.index_unchecked(origin_x, origin_y),
                        self.index_unchecked(origin_x + 1, origin_y),
                        self.index_unchecked(origin_x, origin_y + 1),
                        self.index_unchecked(origin_x + 1, origin_y + 1),
                    ];
                    let block = indices.map(|index| self.cells[index]);
                    let random = reference_counter_random(indices[0] as u32, tick, partition, seed);
                    let air_index = self.air_index_for_fine(origin_x + 1, origin_y + 1);
                    let updated =
                        update_matter_block_with_air(block, random, self.air_a[air_index]);
                    for (index, cell) in indices.into_iter().zip(updated) {
                        self.cells[index] = cell;
                    }
                }
            }
        }
    }

    fn apply_activity_heat(&mut self, axis: u32, parity: u32, tile_width: u32, order: &[u32]) {
        for &tile in order {
            let tile_x = tile % tile_width;
            let tile_y = tile / tile_width;
            for half in 0..HEAT_HALVES {
                for local_y in 0..HEAT_LANES_PER_AXIS {
                    for local_x in 0..HEAT_LANES_PER_AXIS {
                        let (first_x, first_y, second_x, second_y) =
                            heat_endpoints(tile_x, tile_y, local_x, local_y, axis, parity, half);
                        if first_x >= self.width
                            || first_y >= self.height
                            || second_x >= self.width
                            || second_y >= self.height
                        {
                            continue;
                        }
                        let first = self.index_unchecked(first_x, first_y);
                        let second = self.index_unchecked(second_x, second_y);
                        let (first, second) = two_cells_mut(&mut self.cells, first, second);
                        conduct_pair(first, second);
                    }
                }
            }
        }
    }
}

const fn activity_extent(fine: u32) -> u32 {
    fine / ACTIVITY_TILE_SIZE
        + if fine.is_multiple_of(ACTIVITY_TILE_SIZE) {
            0
        } else {
            1
        }
}

const fn activity_extents(width: u32, height: u32) -> (u32, u32) {
    (activity_extent(width), activity_extent(height))
}

const fn tile_index(tile_width: u32, tile_x: u32, tile_y: u32) -> usize {
    (tile_y * tile_width + tile_x) as usize
}

const fn matter_origin(
    tile_x: u32,
    tile_y: u32,
    local_x: u32,
    local_y: u32,
    partition: u32,
) -> (u32, u32) {
    (
        ACTIVITY_TILE_SIZE * tile_x + 2 * local_x + (partition & 1),
        ACTIVITY_TILE_SIZE * tile_y + 2 * local_y + ((partition >> 1) & 1),
    )
}

const fn heat_endpoints(
    tile_x: u32,
    tile_y: u32,
    local_x: u32,
    local_y: u32,
    axis: u32,
    parity: u32,
    half: u32,
) -> (u32, u32, u32, u32) {
    let tile_origin_x = ACTIVITY_TILE_SIZE * tile_x;
    let tile_origin_y = ACTIVITY_TILE_SIZE * tile_y;
    if axis == 0 {
        let first_x = tile_origin_x + 2 * local_x + parity;
        let first_y = tile_origin_y + local_y + 8 * half;
        (first_x, first_y, first_x + 1, first_y)
    } else {
        let first_x = tile_origin_x + local_x + 8 * half;
        let first_y = tile_origin_y + 2 * local_y + parity;
        (first_x, first_y, first_x, first_y + 1)
    }
}

fn dilate_chebyshev_one(base: &[u32], tile_width: u32, tile_height: u32) -> Vec<u32> {
    let mut scheduled = vec![0; base.len()];
    for tile_y in 0..tile_height {
        for tile_x in 0..tile_width {
            let min_x = tile_x.saturating_sub(1);
            let max_x = (tile_x + 1).min(tile_width - 1);
            let min_y = tile_y.saturating_sub(1);
            let max_y = (tile_y + 1).min(tile_height - 1);
            let mut neighbor_y = min_y;
            'neighbors: while neighbor_y <= max_y {
                let mut neighbor_x = min_x;
                while neighbor_x <= max_x {
                    if base[tile_index(tile_width, neighbor_x, neighbor_y)] != 0 {
                        scheduled[tile_index(tile_width, tile_x, tile_y)] = 1;
                        break 'neighbors;
                    }
                    neighbor_x += 1;
                }
                neighbor_y += 1;
            }
        }
    }
    scheduled
}

fn cell_arrays_equal_bits<const N: usize>(left: [Cell; N], right: [Cell; N]) -> bool {
    left.into_iter()
        .zip(right)
        .all(|(left, right)| cell_equal_bits(left, right))
}

fn cell_equal_bits(left: Cell, right: Cell) -> bool {
    left.material_id == right.material_id
        && left.flags_lifetime == right.flags_lifetime
        && left.temperature.to_bits() == right.temperature.to_bits()
        && left.aux == right.aux
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AIR_SCALE, reference_hash};
    use sand_shared::{AirCell, MaterialId};

    #[test]
    fn geometry_and_canonical_origin_mappings_are_exact() {
        assert_eq!(ACTIVITY_TILE_SIZE, 16);
        assert_eq!(activity_extents(0, 0), (0, 0));
        assert_eq!(activity_extents(1, 16), (1, 1));
        assert_eq!(activity_extents(17, 31), (2, 2));
        assert_eq!(activity_extents(32, 33), (2, 3));

        assert_eq!(matter_origin(2, 3, 7, 6, 0), (46, 60));
        assert_eq!(matter_origin(2, 3, 7, 6, 1), (47, 60));
        assert_eq!(matter_origin(2, 3, 7, 6, 2), (46, 61));
        assert_eq!(matter_origin(2, 3, 7, 6, 3), (47, 61));

        assert_eq!(heat_endpoints(2, 3, 7, 6, 0, 0, 0), (46, 54, 47, 54));
        assert_eq!(heat_endpoints(2, 3, 7, 6, 0, 1, 1), (47, 62, 48, 62));
        assert_eq!(heat_endpoints(2, 3, 7, 6, 1, 0, 0), (39, 60, 39, 61));
        assert_eq!(heat_endpoints(2, 3, 7, 6, 1, 1, 1), (47, 61, 47, 62));

        let plan = World::new(33, 31).unwrap().activity_plan(0, 0);
        assert_eq!([plan.tile_width(), plan.tile_height()], [3, 2]);
        assert_eq!(plan.base_mask(), &[0; 6]);
        assert_eq!(plan.scheduled_mask(), &[0; 6]);
        assert!(plan.compact_tiles().is_empty());
    }

    #[test]
    fn exact_probe_detects_every_matter_partition_and_heat_color() {
        for partition in 0..4 {
            let mut world = World::new(40, 40).unwrap();
            let (x, y) = matter_origin(1, 1, 2, 3, partition);
            world.set(x, y, Cell::with_material(MaterialId::Water));
            world.set(x, y + 1, Cell::with_material(MaterialId::Wall));
            assert!(world.matter_primitive_changes(x, y, partition, 7, 0x1234_5678));
            assert_eq!(
                world.activity_plan(7, 0x1234_5678).base_mask()[tile_index(3, 1, 1)],
                1
            );
        }

        for (axis, parity) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let mut world = World::new(40, 40).unwrap();
            let (x0, y0, x1, y1) = heat_endpoints(1, 1, 2, 3, axis, parity, 1);
            let mut cold = Cell::with_material(MaterialId::Metal);
            cold.temperature = -80.0;
            let mut hot = Cell::with_material(MaterialId::Water);
            hot.temperature = 920.0;
            world.set(x0, y0, cold);
            world.set(x1, y1, hot);
            assert!(world.heat_primitive_changes(x0, y0, x1, y1));
            assert_eq!(
                world.activity_plan(0, 0).base_mask()[tile_index(3, 1, 1)],
                1
            );
        }
    }

    #[test]
    fn probe_is_bit_exact_and_rechecks_counter_randomness_each_tick() {
        let mut signed_zero = World::new(2, 1).unwrap();
        let mut negative = Cell::with_material(MaterialId::Metal);
        negative.temperature = -0.0;
        signed_zero.set(0, 0, negative);
        signed_zero.set(1, 0, Cell::with_material(MaterialId::Metal));
        assert_eq!(signed_zero.activity_plan(0, 0).base_mask(), &[1]);

        let mut repaired_empty = World::new(1, 2).unwrap();
        let invalid = Cell {
            temperature: f32::NAN,
            ..Cell::default()
        };
        repaired_empty.set(0, 0, invalid);
        assert_eq!(repaired_empty.activity_plan(0, 0).base_mask(), &[1]);

        let mut probabilistic = World::new(2, 2).unwrap();
        probabilistic.set(0, 0, Cell::with_material(MaterialId::Wall));
        probabilistic.set(1, 0, Cell::with_material(MaterialId::Wall));
        probabilistic.set(0, 1, Cell::with_material(MaterialId::Oil));
        let rejected = probabilistic.activity_plan(1, 0x51a5_cafe);
        let accepted = probabilistic.activity_plan(2, 0x51a5_cafe);
        assert_eq!(probabilistic.cells()[2].material_id, MaterialId::Oil as u32);
        assert_eq!(rejected.base_mask(), &[0]);
        assert_eq!(accepted.base_mask(), &[1]);
    }

    #[test]
    fn halo_compaction_and_order_validation_are_exact() {
        let mut base = vec![0; 20];
        base[tile_index(5, 2, 2)] = 1;
        assert_eq!(
            dilate_chebyshev_one(&base, 5, 4),
            vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0]
        );

        let empty = World::new(31, 31).unwrap().activity_plan(0, 0);
        assert!(empty.compact_tiles().is_empty());
        assert_eq!(empty.validate_compact_order(&[]), Ok(()));
        assert_eq!(
            empty.validate_compact_order(&[0]),
            Err(ActivityOrderError::UnscheduledTile)
        );

        let mut all = World::new(31, 31).unwrap();
        for cell in &mut all.cells {
            cell.temperature = f32::NAN;
        }
        let all = all.activity_plan(0, 0);
        assert_eq!(all.base_mask(), &[1, 1, 1, 1]);
        assert_eq!(all.scheduled_mask(), &[1, 1, 1, 1]);
        assert_eq!(all.compact_tiles(), &[0, 1, 2, 3]);
        assert_eq!(all.validate_compact_order(&[3, 1, 0, 2]), Ok(()));
        assert_eq!(
            all.validate_compact_order(&[0, 1, 2]),
            Err(ActivityOrderError::MissingScheduledTile)
        );
        assert_eq!(
            all.validate_compact_order(&[0, 1, 2, 2]),
            Err(ActivityOrderError::DuplicateTile)
        );
        assert_eq!(
            all.validate_compact_order(&[0, 1, 2, 4]),
            Err(ActivityOrderError::TileOutOfRange)
        );
    }

    #[test]
    fn canonical_primitives_cross_horizontal_vertical_and_corner_tile_edges() {
        let mut horizontal_dense = World::new(18, 4).unwrap();
        horizontal_dense.set(15, 0, Cell::with_material(MaterialId::Water));
        horizontal_dense.set(15, 1, Cell::with_material(MaterialId::Wall));
        let mut horizontal_sparse = horizontal_dense.clone();
        horizontal_dense.apply_partition_with_air(1, 0, 7);
        horizontal_sparse.apply_activity_partition(1, 0, 7, 2, &[0]);
        assert_world_bits_eq(&horizontal_sparse, &horizontal_dense);
        assert_eq!(
            horizontal_sparse.get(16, 1).unwrap().material_id,
            MaterialId::Water as u32
        );

        let mut vertical_dense = World::new(4, 18).unwrap();
        vertical_dense.set(0, 15, Cell::with_material(MaterialId::Water));
        let mut vertical_sparse = vertical_dense.clone();
        vertical_dense.apply_partition_with_air(2, 0, 7);
        vertical_sparse.apply_activity_partition(2, 0, 7, 1, &[0]);
        assert_world_bits_eq(&vertical_sparse, &vertical_dense);
        assert_eq!(
            vertical_sparse.get(0, 16).unwrap().material_id,
            MaterialId::Water as u32
        );

        let mut corner_dense = World::new(18, 18).unwrap();
        corner_dense.set(15, 15, Cell::with_material(MaterialId::Water));
        corner_dense.set(15, 16, Cell::with_material(MaterialId::Wall));
        let mut corner_sparse = corner_dense.clone();
        corner_dense.apply_partition_with_air(3, 0, 7);
        corner_sparse.apply_activity_partition(3, 0, 7, 2, &[0]);
        assert_world_bits_eq(&corner_sparse, &corner_dense);
        assert_eq!(
            corner_sparse.get(16, 16).unwrap().material_id,
            MaterialId::Water as u32
        );

        let mut horizontal_heat_dense = boundary_heat_world(18, 4, 15, 1, 16, 1);
        let mut horizontal_heat_sparse = horizontal_heat_dense.clone();
        horizontal_heat_dense.apply_heat_color(0, 1);
        horizontal_heat_sparse.apply_activity_heat(0, 1, 2, &[0]);
        assert_world_bits_eq(&horizontal_heat_sparse, &horizontal_heat_dense);

        let mut vertical_heat_dense = boundary_heat_world(4, 18, 1, 15, 1, 16);
        let mut vertical_heat_sparse = vertical_heat_dense.clone();
        vertical_heat_dense.apply_heat_color(1, 1);
        vertical_heat_sparse.apply_activity_heat(1, 1, 1, &[0]);
        assert_world_bits_eq(&vertical_heat_sparse, &vertical_heat_dense);
    }

    #[test]
    fn causal_halo_fixture_matches_dense_through_later_colors_and_heat() {
        let mut initial = World::new(32, 16).unwrap();
        initial.set(14, 0, Cell::with_material(MaterialId::Water));
        initial.set(14, 1, Cell::with_material(MaterialId::Wall));
        initial.set(15, 2, Cell::with_material(MaterialId::Wall));
        let mut hot_metal = Cell::with_material(MaterialId::Metal);
        hot_metal.temperature = 1_000.0;
        initial.set(17, 2, hot_metal);

        let plan = initial.activity_plan(0, 0x1020_3040);
        assert_eq!(plan.base_mask(), &[1, 0]);
        assert_eq!(plan.scheduled_mask(), &[1, 1]);
        assert_eq!(plan.compact_tiles(), &[0, 1]);

        let mut causal = initial.clone();
        causal.apply_partition_with_air(0, 0, 0x1020_3040);
        assert_eq!(
            causal.get(15, 1).unwrap().material_id,
            MaterialId::Water as u32
        );
        causal.apply_partition_with_air(1, 0, 0x1020_3040);
        assert_eq!(
            causal.get(16, 1).unwrap().material_id,
            MaterialId::Water as u32
        );
        causal.apply_partition_with_air(2, 0, 0x1020_3040);
        assert_eq!(
            causal.get(16, 2).unwrap().material_id,
            MaterialId::Water as u32
        );
        causal.apply_partition_with_air(3, 0, 0x1020_3040);
        let before_heat = causal.get(16, 2).unwrap().temperature.to_bits();
        causal.apply_heat_color(0, 0);
        assert_ne!(
            causal.get(16, 2).unwrap().temperature.to_bits(),
            before_heat
        );

        let mut dense = initial.clone();
        dense.tick_phase_seven(0, 0x1020_3040);
        let mut sparse = initial;
        sparse
            .tick_phase_eight_activity_in_order(0, 0x1020_3040, &[1, 0])
            .unwrap();
        assert_world_bits_eq(&sparse, &dense);
        assert_ne!(
            sparse.get(17, 2).unwrap().temperature.to_bits(),
            1_000.0_f32.to_bits()
        );
    }

    #[test]
    fn partial_odd_and_tiny_extents_match_dense() {
        let extents = [1, 2, 15, 16, 17, 31, 32, 33];
        for &width in &extents {
            for &height in &extents {
                let initial = patterned_world(width, height, width ^ height.rotate_left(7));
                let mut dense = initial.clone();
                dense.tick_phase_seven(11, 0x5eed_0008);
                let mut sparse = initial;
                let mut order = sparse
                    .activity_plan(11, 0x5eed_0008)
                    .compact_tiles()
                    .to_vec();
                order.reverse();
                sparse
                    .tick_phase_eight_activity_in_order(11, 0x5eed_0008, &order)
                    .unwrap();
                assert_world_bits_eq(&sparse, &dense);
            }
        }
    }

    #[test]
    fn row_major_reversed_and_shuffled_compaction_match_dense_across_ticks() {
        let initial = patterned_world(49, 35, 0xc001_d00d);
        let mut dense = initial.clone();
        let mut row_major = initial.clone();
        let mut reversed = initial.clone();
        let mut shuffled = initial;

        for tick in 0..8 {
            dense.tick_phase_seven(tick, 0xa11c_e008);
            row_major.tick_phase_eight_activity(tick, 0xa11c_e008);

            let mut reverse_order = reversed
                .activity_plan(tick, 0xa11c_e008)
                .compact_tiles()
                .to_vec();
            reverse_order.reverse();
            reversed
                .tick_phase_eight_activity_in_order(tick, 0xa11c_e008, &reverse_order)
                .unwrap();

            let mut shuffled_order = shuffled
                .activity_plan(tick, 0xa11c_e008)
                .compact_tiles()
                .to_vec();
            deterministic_shuffle(&mut shuffled_order, tick ^ 0x91e1_0da5);
            shuffled
                .tick_phase_eight_activity_in_order(tick, 0xa11c_e008, &shuffled_order)
                .unwrap();

            assert_world_bits_eq(&row_major, &dense);
            assert_world_bits_eq(&reversed, &dense);
            assert_world_bits_eq(&shuffled, &dense);
        }
    }

    fn boundary_heat_world(
        width: u32,
        height: u32,
        first_x: u32,
        first_y: u32,
        second_x: u32,
        second_y: u32,
    ) -> World {
        let mut world = World::new(width, height).unwrap();
        let mut cold = Cell::with_material(MaterialId::Water);
        cold.temperature = -100.0;
        let mut hot = Cell::with_material(MaterialId::Metal);
        hot.temperature = 1_000.0;
        world.set(first_x, first_y, cold);
        world.set(second_x, second_y, hot);
        world
    }

    fn patterned_world(width: u32, height: u32, seed: u32) -> World {
        let mut world = World::new(width, height).unwrap();
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                let hash = reference_hash(index ^ seed);
                let material = match hash % 17 {
                    0 | 1 => MaterialId::Wall,
                    2 | 3 => MaterialId::Sand,
                    4 | 5 => MaterialId::Water,
                    6 => MaterialId::Oil,
                    7 => MaterialId::Smoke,
                    8 => MaterialId::Steam,
                    9 => MaterialId::Metal,
                    10 => MaterialId::Wood,
                    11 => MaterialId::Ice,
                    12 => MaterialId::Lava,
                    _ => MaterialId::Empty,
                };
                let mut cell = Cell::with_material(material);
                cell.flags_lifetime |= (hash & 0x1fff) << 16;
                cell.aux = reference_hash(hash ^ 0x9e37_79b9);
                if material != MaterialId::Empty {
                    cell.temperature = (i32::try_from((hash >> 16) % 801).unwrap() - 200) as f32;
                }
                world.set(x, y, cell);
            }
        }
        for air_y in 0..world.air_height() {
            for air_x in 0..world.air_width() {
                if air_x == 0
                    || air_y == 0
                    || air_x + 1 == world.air_width()
                    || air_y + 1 == world.air_height()
                {
                    continue;
                }
                let hash = reference_hash(air_y * world.air_width() + air_x + seed.rotate_left(11));
                let sign = if hash & 1 == 0 { 1.0 } else { -1.0 };
                world.set_air(
                    air_x,
                    air_y,
                    AirCell {
                        pressure: sign * (hash & 7) as f32 / 4.0,
                        velocity_x: sign * ((hash >> 3) & 3) as f32 / 4.0,
                        velocity_y: -sign * ((hash >> 5) & 3) as f32 / 4.0,
                        ambient_temperature: sign * ((hash >> 8) & 31) as f32,
                    },
                );
            }
        }
        assert_eq!(AIR_SCALE, 4);
        world
    }

    fn deterministic_shuffle(values: &mut [u32], mut state: u32) {
        for index in (1..values.len()).rev() {
            state = reference_hash(state ^ u32::try_from(index).unwrap());
            values.swap(index, usize::try_from(state).unwrap() % (index + 1));
        }
    }

    fn assert_world_bits_eq(actual: &World, expected: &World) {
        assert_eq!(
            [actual.width, actual.height],
            [expected.width, expected.height]
        );
        assert_eq!(actual.cells.len(), expected.cells.len());
        for (index, (&actual, &expected)) in actual.cells.iter().zip(&expected.cells).enumerate() {
            assert!(
                cell_equal_bits(actual, expected),
                "Cell {index} differs: actual={actual:?}, expected={expected:?}"
            );
        }
        assert_eq!(actual.air_width, expected.air_width);
        assert_eq!(actual.air_height, expected.air_height);
        assert_eq!(actual.air_a.len(), expected.air_a.len());
        assert_eq!(actual.air_b.len(), expected.air_b.len());
        for (name, actual, expected) in [
            ("A", &actual.air_a, &expected.air_a),
            ("B", &actual.air_b, &expected.air_b),
        ] {
            for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(
                    [
                        actual.pressure.to_bits(),
                        actual.velocity_x.to_bits(),
                        actual.velocity_y.to_bits(),
                        actual.ambient_temperature.to_bits(),
                    ],
                    [
                        expected.pressure.to_bits(),
                        expected.velocity_x.to_bits(),
                        expected.velocity_y.to_bits(),
                        expected.ambient_temperature.to_bits(),
                    ],
                    "air {name}[{index}] differs: actual={actual:?}, expected={expected:?}"
                );
            }
        }
        assert_eq!(actual.obstruction, expected.obstruction);
    }
}
