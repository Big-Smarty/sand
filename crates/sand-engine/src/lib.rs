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
