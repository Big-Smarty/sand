#![no_std]
#![warn(missing_docs)]

//! Host/shader ABI and pure simulation vocabulary.

use bytemuck::{Pod, Zeroable};

/// Stable material identifiers. `Empty` is reserved for an unoccupied cell.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaterialId {
    /// No material.
    Empty = 0,
    /// Immovable boundary or user wall.
    Wall = 1,
    /// Dense granular material.
    Sand = 2,
    /// Solid rock.
    Stone = 3,
    /// Heat-conducting solid.
    Metal = 4,
    /// Liquid water.
    Water = 5,
    /// Flammable liquid.
    Oil = 6,
    /// Rising gas.
    Smoke = 7,
    /// Hot water vapor.
    Steam = 8,
    /// Short-lived combustion material.
    Fire = 9,
    /// Flammable solid.
    Wood = 10,
    /// Frozen water.
    Ice = 11,
    /// Hot molten rock.
    Lava = 12,
    /// Electrical energy marker.
    Spark = 13,
}

impl MaterialId {
    /// Decodes a stable numeric material identifier.
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Empty),
            1 => Some(Self::Wall),
            2 => Some(Self::Sand),
            3 => Some(Self::Stone),
            4 => Some(Self::Metal),
            5 => Some(Self::Water),
            6 => Some(Self::Oil),
            7 => Some(Self::Smoke),
            8 => Some(Self::Steam),
            9 => Some(Self::Fire),
            10 => Some(Self::Wood),
            11 => Some(Self::Ice),
            12 => Some(Self::Lava),
            13 => Some(Self::Spark),
            _ => None,
        }
    }
}

/// One authoritative simulation cell.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Cell {
    /// Material identifier.
    pub material_id: u32,
    /// Packed flags and lifetime counter.
    pub flags_lifetime: u32,
    /// Visual thermal state.
    pub temperature: f32,
    /// Material-specific auxiliary state.
    pub aux: u32,
}

impl Cell {
    /// Creates a zero-initialized cell containing `material`.
    pub const fn with_material(material: MaterialId) -> Self {
        Self {
            material_id: material as u32,
            flags_lifetime: 0,
            temperature: 0.0,
            aux: 0,
        }
    }

    /// Returns the decoded material, or `None` for corrupt/future identifiers.
    pub const fn material(self) -> Option<MaterialId> {
        MaterialId::from_u32(self.material_id)
    }
}

/// Coarse atmospheric field cell.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct AirCell {
    /// Pressure-like scalar.
    pub pressure: f32,
    /// Horizontal velocity.
    pub velocity_x: f32,
    /// Vertical velocity.
    pub velocity_y: f32,
    /// Ambient temperature.
    pub ambient_temperature: f32,
}

/// Push constants shared by compute phases.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SimPushConstants {
    /// Grid width.
    pub width: u32,
    /// Grid height.
    pub height: u32,
    /// Simulation tick.
    pub tick: u32,
    /// Margolus partition index.
    pub partition: u32,
    /// Global random seed.
    pub seed: u32,
    /// Number of queued edits.
    pub edit_count: u32,
    /// Reserved ABI field.
    pub reserved0: u32,
    /// Reserved ABI field.
    pub reserved1: u32,
}

/// A host-generated cell edit.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct EditCell {
    /// Linear cell index.
    pub index: u32,
    /// New material identifier.
    pub material_id: u32,
    /// User parameter.
    pub parameter: u32,
    /// Monotonic command sequence.
    pub sequence: u32,
}

/// Deterministic integer hash used as a lightweight counter-based random stream.
pub const fn counter_hash(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^ (value >> 16)
}

/// Produces a scheduling-independent Philox-style random word from counters.
///
/// The stream uses repeated keyed multiplication/xor rounds and a Weyl key
/// schedule in the style of Philox. It deliberately stays in 32 bits instead
/// of reproducing Random123's wide multiply, which would require optional
/// shader-int64 support on the Phase 3 target.
pub const fn counter_random(index: u32, tick: u32, partition: u32, seed: u32) -> u32 {
    let mut word = index ^ tick.wrapping_mul(0x9e37_79b9) ^ partition.wrapping_mul(0x85eb_ca6b);
    let mut key = seed ^ tick.rotate_left(13) ^ partition.rotate_right(7);
    word = philox_style_round(word, key);
    key = key.wrapping_add(0x9e37_79b9);
    word = philox_style_round(word, key);
    key = key.wrapping_add(0x9e37_79b9);
    word = philox_style_round(word, key);
    key = key.wrapping_add(0x9e37_79b9);
    word = philox_style_round(word, key);
    key = key.wrapping_add(0x9e37_79b9);
    word = philox_style_round(word, key);
    key = key.wrapping_add(0x9e37_79b9);
    philox_style_round(word, key)
}

const fn philox_style_round(word: u32, key: u32) -> u32 {
    let product = word.wrapping_mul(0xd256_d193);
    product ^ product.rotate_right(15) ^ key
}

/// Applies the Empty/Wall/Sand rule to one row-major 2×2 block.
///
/// Indices are top-left, top-right, bottom-left, and bottom-right. Sand first
/// swaps vertically with Empty, then swaps diagonally with Empty when directly
/// blocked. Only swaps occur, so every material count is conserved.
pub fn update_sand_block(mut cells: [Cell; 4], random: u32) -> [Cell; 4] {
    if random & 1 == 0 {
        fall_vertical(&mut cells, 0);
        fall_vertical(&mut cells, 1);
        fall_diagonal(&mut cells, 0);
        fall_diagonal(&mut cells, 1);
    } else {
        fall_vertical(&mut cells, 1);
        fall_vertical(&mut cells, 0);
        fall_diagonal(&mut cells, 1);
        fall_diagonal(&mut cells, 0);
    }

    cells
}

fn fall_vertical(cells: &mut [Cell; 4], column: usize) {
    let below = column + 2;
    if has_material(cells[column], MaterialId::Sand)
        && has_material(cells[below], MaterialId::Empty)
    {
        swap_cells(cells, column, below);
    }
}

fn fall_diagonal(cells: &mut [Cell; 4], column: usize) {
    let below = column + 2;
    let diagonal = (1 - column) + 2;
    if has_material(cells[column], MaterialId::Sand)
        && !has_material(cells[below], MaterialId::Empty)
        && has_material(cells[diagonal], MaterialId::Empty)
    {
        swap_cells(cells, column, diagonal);
    }
}

fn has_material(cell: Cell, material: MaterialId) -> bool {
    cell.material_id == material as u32
}

#[allow(clippy::manual_swap)] // Array::swap is not lowerable by the pinned rust-gpu alpha.
fn swap_cells(cells: &mut [Cell; 4], left: usize, right: usize) {
    let temporary = cells[left];
    cells[left] = cells[right];
    cells[right] = temporary;
}

/// Compile-time Cell ABI size.
pub const CELL_BYTES: usize = core::mem::size_of::<Cell>();
/// Compile-time AirCell ABI size.
pub const AIR_CELL_BYTES: usize = core::mem::size_of::<AirCell>();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_sizes_are_stable() {
        assert_eq!(CELL_BYTES, 16);
        assert_eq!(AIR_CELL_BYTES, 16);
        assert_eq!(core::mem::size_of::<SimPushConstants>(), 32);
        assert_eq!(core::mem::size_of::<EditCell>(), 16);
    }

    #[test]
    fn counter_hash_is_repeatable_and_nontrivial() {
        assert_eq!(counter_hash(7), counter_hash(7));
        assert_ne!(counter_hash(7), counter_hash(8));
    }

    #[test]
    fn material_ids_decode_without_transmute() {
        assert_eq!(MaterialId::from_u32(2), Some(MaterialId::Sand));
        assert_eq!(MaterialId::from_u32(99), None);
    }

    #[test]
    fn counter_random_is_partitioned() {
        assert_eq!(counter_random(7, 3, 1, 11), counter_random(7, 3, 1, 11));
        assert_ne!(counter_random(7, 3, 1, 11), counter_random(7, 3, 2, 11));
    }

    #[test]
    fn sand_block_rule_conserves_a_fall() {
        let block = [
            Cell::with_material(MaterialId::Sand),
            Cell::with_material(MaterialId::Wall),
            Cell::with_material(MaterialId::Empty),
            Cell::with_material(MaterialId::Wall),
        ];
        let updated = update_sand_block(block, 0);
        assert_eq!(updated[0].material(), Some(MaterialId::Empty));
        assert_eq!(updated[2].material(), Some(MaterialId::Sand));
    }
}
