#![warn(missing_docs)]

//! GPU simulation orchestration. Vulkan integration is added phase by phase.

pub mod gpu;
pub mod persistence;
pub mod screenshot;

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
    /// Ordered edits; overlapping edits use the greatest sequence number.
    /// Equal sequences use the later input command.
    pub edits: Vec<sand_shared::EditCell>,
}

/// Fine-grid execution schedule selected for one complete simulation tick.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SimulationSchedule {
    /// Execute every matter and heat workgroup directly.
    #[default]
    Dense,
    /// Probe, halo, compact, and indirectly execute changing fine tiles.
    Activity,
}

/// Stable stage identifier used by GPU timestamp telemetry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SimulationStage {
    /// Upload and apply the coalesced edit batch.
    ApplyEdits,
    /// Probe exact current-tick fine-tile changes.
    ActivityProbe,
    /// Dilate the base activity mask by one Chebyshev tile.
    ActivityHalo,
    /// Reset the indirect command to `{0, 1, 1}`.
    IndirectReset,
    /// Compact the scheduled mask into the indirect tile list.
    ActivityCompact,
    /// Matter partition zero.
    MatterP0,
    /// Matter partition one.
    MatterP1,
    /// Matter partition two.
    MatterP2,
    /// Matter partition three.
    MatterP3,
    /// Horizontal even thermal-pair color.
    HeatH0,
    /// Horizontal odd thermal-pair color.
    HeatH1,
    /// Vertical even thermal-pair color.
    HeatV0,
    /// Vertical odd thermal-pair color.
    HeatV1,
    /// Fine-cell and canonical ambient-heat coupling.
    CellAmbientCoupling,
    /// Stable-snapshot thermal and reaction proposal evaluation.
    ThermalEvaluate,
    /// Air source, fan, and obstruction evaluation.
    AirSources,
    /// Commit thermal and reaction proposals.
    ThermalCommit,
    /// Pressure solve.
    AirPressure,
    /// Velocity solve.
    AirVelocity,
    /// Pressure, velocity, and ambient transport.
    AirTransport,
    /// Material statistics scan.
    MaterialStatistics,
    /// Thermal event and state diagnostic scan.
    ThermalDiagnostics,
}

/// Timestamp interval for one completed simulation stage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GpuStageTiming {
    /// Stage delimited by this interval.
    pub stage: SimulationStage,
    /// Raw timestamp delta after applying the queue-family valid-bit mask.
    pub duration_ticks: u64,
    /// Duration rounded once from raw ticks using the device timestamp period.
    pub nanoseconds: u64,
}

/// Coherent optional telemetry for one completed full simulation tick.
#[derive(Clone, Debug, PartialEq)]
pub struct Telemetry {
    /// Completed wrapping public tick count after this sample.
    pub sample_tick: u32,
    /// Schedule that produced this sample.
    pub effective_schedule: SimulationSchedule,
    /// Complete raw GPU timestamp delta, or `None` without timestamp support.
    pub gpu_tick_ticks: Option<u64>,
    /// Complete GPU duration in rounded nanoseconds, or `None` without support.
    pub gpu_tick_ns: Option<u64>,
    /// Number of nonempty authoritative fine Cells after this tick.
    pub occupied_cell_count: u32,
    /// Indirectly scheduled fine tiles, present only for activity ticks.
    pub scheduled_tile_count: Option<u32>,
    /// Total number of 16×16 fine tiles in the world.
    pub total_tile_count: u32,
    /// Per-stage timestamp intervals in graph execution order.
    pub stages: Vec<GpuStageTiming>,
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

impl EditBatch {
    /// Returns an index-ordered batch containing at most one edit per cell.
    ///
    /// For overlapping edits, the greatest sequence wins. If two commands use
    /// the same sequence, the later command in the input wins. Out-of-bounds
    /// indices and unknown material identifiers are discarded before upload.
    pub fn coalesced(&self, cell_count: u32) -> Self {
        let mut edits: Vec<_> = self
            .edits
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, edit)| {
                edit.index < cell_count
                    && sand_shared::MaterialId::from_u32(edit.material_id).is_some()
            })
            .collect();
        edits.sort_by_key(|(input_order, edit)| (edit.index, edit.sequence, *input_order));

        let mut unique = Vec::with_capacity(edits.len());
        for (_, edit) in edits {
            if unique
                .last()
                .is_some_and(|previous: &sand_shared::EditCell| previous.index == edit.index)
            {
                *unique.last_mut().expect("checked above") = edit;
            } else {
                unique.push(edit);
            }
        }
        Self { edits: unique }
    }
}

#[cfg(test)]
mod tests {
    use super::EditBatch;
    use sand_shared::{EditCell, MaterialId};

    #[test]
    fn edits_coalesce_by_index_and_sequence() {
        let batch = EditBatch {
            edits: vec![
                edit(3, MaterialId::Wall, 1, 10),
                edit(1, MaterialId::Sand, 2, 7),
                edit(3, MaterialId::Sand, 3, 11),
                edit(1, MaterialId::Wall, 4, 7),
            ],
        };

        let coalesced = batch.coalesced(8);
        assert_eq!(coalesced.edits.len(), 2);
        assert_eq!(coalesced.edits[0].index, 1);
        assert_eq!(coalesced.edits[0].material_id, MaterialId::Wall as u32);
        assert_eq!(coalesced.edits[0].parameter, 4);
        assert_eq!(coalesced.edits[0].sequence, 7);
        assert_eq!(coalesced.edits[1].index, 3);
        assert_eq!(coalesced.edits[1].material_id, MaterialId::Sand as u32);
        assert_eq!(coalesced.edits[1].parameter, 3);
        assert_eq!(coalesced.edits[1].sequence, 11);
    }

    #[test]
    fn edits_drop_invalid_destinations_and_materials() {
        let batch = EditBatch {
            edits: vec![
                edit(0, MaterialId::Sand, 0, 0),
                EditCell {
                    index: 1,
                    material_id: u32::MAX,
                    ..Default::default()
                },
                edit(4, MaterialId::Wall, 0, 0),
            ],
        };

        assert_eq!(batch.coalesced(4).edits.len(), 1);
    }

    fn edit(index: u32, material: MaterialId, parameter: u32, sequence: u32) -> EditCell {
        EditCell {
            index,
            material_id: material as u32,
            parameter,
            sequence,
        }
    }
}
