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

/// One authoritative simulation cell.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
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
}
