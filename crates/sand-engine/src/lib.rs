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

impl Default for SimulationConfig {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            seed: 1,
        }
    }
}
