#![warn(missing_docs)]

//! GPU simulation orchestration. Vulkan integration is added phase by phase.

pub mod gpu;

/// Configuration for a bounded simulation world.
#[derive(Clone, Copy, Debug)]
pub struct SimulationConfig {
    /// World width in cells.
    pub width: u32,
    /// World height in cells.
    pub height: u32,
    /// Global random seed.
    pub seed: u32,
}

/// A compact host-side edit batch passed to the GPU at a frame boundary.
#[derive(Clone, Debug, Default)]
pub struct EditBatch {
    /// Ordered edits; overlapping edits use the last sequence number.
    pub edits: Vec<sand_shared::EditCell>,
}

/// State exposed to the application without exposing GPU allocations.
#[derive(Clone, Copy, Debug, Default)]
pub struct Telemetry {
    /// Completed full-tick count.
    pub ticks: u64,
    /// Last measured GPU time in milliseconds.
    pub gpu_ms: f32,
    /// Number of active cells in the last statistics pass.
    pub active_cells: u32,
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            seed: 1,
        }
    }
}
