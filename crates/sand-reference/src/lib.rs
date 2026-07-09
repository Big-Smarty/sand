//! Test-only scalar reference rules. This crate is never used by the runtime.

use sand_shared::{Cell, MaterialId, counter_hash};

/// Returns a deterministic random value for a cell and tick.
pub fn random_for(index: u32, tick: u32, seed: u32) -> u32 {
    counter_hash(index ^ tick.rotate_left(13) ^ seed)
}

/// Whether a cell is immovable.
pub fn is_wall(cell: Cell) -> bool {
    cell.material_id == MaterialId::Wall as u32
}
