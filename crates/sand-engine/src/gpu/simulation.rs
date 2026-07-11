//! Authoritative GPU Cell/air fields and ordered simulation TaskGraphs.

use std::{
    mem::size_of,
    slice,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use sand_shared::{
    ActivityDimensions, ActivityMask, ActivitySeed, AirCell, AirDimensions, Cell, CompactTile,
    DebugCounters, EditCell, IndirectDispatch, MaterialId, SimPushConstants, ThermalDiagnostics,
    checked_activity_dimensions, checked_air_dimensions,
};
use thiserror::Error;
use vulkano::{
    buffer::{Buffer, BufferCreateInfo, BufferUsage},
    descriptor_set::{
        DescriptorBufferInfo, DescriptorSet, WriteDescriptorSet,
        allocator::StandardDescriptorSetAllocator,
    },
    device::DeviceOwned,
    memory::allocator::{AllocationCreateInfo, DeviceLayout, MemoryTypeFilter},
    pipeline::{
        ComputePipeline, Pipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo, compute::ComputePipelineCreateInfo,
    },
    query::{QueryPool, QueryPoolCreateInfo, QueryResultFlags, QueryType},
    sync::PipelineStage,
};
use vulkano_taskgraph::{
    Id, QueueFamilyType, Task, TaskContext, TaskResult,
    command_buffer::RecordingCommandBuffer,
    graph::{CompileInfo, ExecutableTaskGraph, ResourceMap, TaskGraph},
    resource::{AccessTypes, HostAccessType},
};

use crate::persistence::{PersistenceError, Snapshot};
use crate::{
    EditBatch, GpuStageTiming, SimulationConfig, SimulationSchedule, SimulationStage, Telemetry,
};

use super::GpuContext;

/// A failure while creating or executing authoritative Cell/air state.
#[derive(Debug, Error)]
pub enum SimulationError {
    /// A dimension is zero or the grid size cannot be represented by the ABI.
    #[error("invalid simulation extent {width}x{height}")]
    InvalidExtent {
        /// Requested width.
        width: u32,
        /// Requested height.
        height: u32,
    },
    /// Persistent simulation buffers require exactly one frame in flight.
    #[error("GPU simulation requires one frame in flight, but the context has {0}")]
    InvalidFlightFrames(u32),
    /// The requested grid would exceed a compute dispatch-axis limit.
    #[error("simulation dispatch groups {requested:?} exceed device limits {limit:?}")]
    DispatchLimit {
        /// Required workgroup counts for X and Y.
        requested: [u32; 2],
        /// Device workgroup-count limits for X and Y.
        limit: [u32; 2],
    },
    /// The activity tile count exceeds the indirect-dispatch X-axis limit.
    #[error("activity dispatch groups {requested} exceed device X-axis limit {limit}")]
    ActivityDispatchLimit {
        /// Required compact-tile group count.
        requested: u32,
        /// Device workgroup-count limit for X.
        limit: u32,
    },
    /// A Vulkan or TaskGraph object could not be created.
    #[error("could not create simulation resource: {0}")]
    Create(String),
    /// The simulation flight could not be waited.
    #[error("could not wait for simulation flight: {0}")]
    FlightWait(String),
    /// The graph could not be executed.
    #[error("could not execute simulation graph: {0}")]
    Execute(String),
    /// Snapshot validation failed.
    #[error(transparent)]
    Persistence(#[from] PersistenceError),
    /// A snapshot cannot replace a differently sized existing allocation.
    #[error("snapshot extent {actual:?} does not match simulation extent {expected:?}")]
    SnapshotExtent {
        /// Existing simulation extent.
        expected: [u32; 2],
        /// Snapshot extent.
        actual: [u32; 2],
    },
    /// A submitted multi-buffer operation failed and may have left partial state.
    #[error("simulation state is unusable after a submitted GPU operation failed")]
    Poisoned,
}

#[derive(Debug)]
struct SimulationWorld {
    constants: SimPushConstants,
    edits: Vec<EditCell>,
    timestamp_pool: Option<Arc<QueryPool>>,
    timing_schedule: Option<SimulationSchedule>,
}

#[derive(Clone, Copy, Debug)]
struct PendingTelemetry {
    sample_tick: u32,
    effective_schedule: SimulationSchedule,
}

#[derive(Clone, Debug)]
enum TelemetryEpoch {
    Pending(PendingTelemetry),
    Ready(Telemetry),
}

const DENSE_STAGES: [SimulationStage; 18] = [
    SimulationStage::ApplyEdits,
    SimulationStage::MatterP0,
    SimulationStage::MatterP1,
    SimulationStage::MatterP2,
    SimulationStage::MatterP3,
    SimulationStage::HeatH0,
    SimulationStage::HeatH1,
    SimulationStage::HeatV0,
    SimulationStage::HeatV1,
    SimulationStage::CellAmbientCoupling,
    SimulationStage::ThermalEvaluate,
    SimulationStage::AirSources,
    SimulationStage::ThermalCommit,
    SimulationStage::AirPressure,
    SimulationStage::AirVelocity,
    SimulationStage::AirTransport,
    SimulationStage::MaterialStatistics,
    SimulationStage::ThermalDiagnostics,
];

const ACTIVITY_STAGES: [SimulationStage; 22] = [
    SimulationStage::ApplyEdits,
    SimulationStage::ActivityProbe,
    SimulationStage::ActivityHalo,
    SimulationStage::IndirectReset,
    SimulationStage::ActivityCompact,
    SimulationStage::MatterP0,
    SimulationStage::MatterP1,
    SimulationStage::MatterP2,
    SimulationStage::MatterP3,
    SimulationStage::HeatH0,
    SimulationStage::HeatH1,
    SimulationStage::HeatV0,
    SimulationStage::HeatV1,
    SimulationStage::CellAmbientCoupling,
    SimulationStage::ThermalEvaluate,
    SimulationStage::AirSources,
    SimulationStage::ThermalCommit,
    SimulationStage::AirPressure,
    SimulationStage::AirVelocity,
    SimulationStage::AirTransport,
    SimulationStage::MaterialStatistics,
    SimulationStage::ThermalDiagnostics,
];

const ACTIVITY_QUERY_COUNT: u32 = ACTIVITY_STAGES.len() as u32 + 1;

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum RestoreFailureInjection {
    #[default]
    None,
    BeforeSubmission,
    AfterSubmission,
}

#[cfg(test)]
struct PhaseEightScratchReadback {
    proposals: Vec<Cell>,
    air_b: Vec<AirCell>,
    obstruction: Vec<u32>,
    base_activity: Vec<ActivitySeed>,
    scheduled_activity: Vec<ActivityMask>,
    compact_tiles: Vec<CompactTile>,
}

/// GPU-owned matter, thermal, reaction, and diagnostic simulation state.
///
/// The Cell buffer and canonical atmospheric A buffer are authoritative
/// production state at every public tick boundary. Host access is limited to
/// edit/persistence/inspection transfers and compact diagnostics; test builds
/// add staged full-state readback solely for bounded validation worlds.
pub struct GpuSimulation {
    resources: Arc<vulkano_taskgraph::resource::Resources>,
    queue: Arc<vulkano::device::Queue>,
    flight: Id<vulkano_taskgraph::resource::Flight>,
    execution_gate: Arc<Mutex<()>>,
    cells: Id<Buffer>,
    _proposals: Id<Buffer>,
    air_a: Id<Buffer>,
    air_b: Id<Buffer>,
    obstruction_mask: Id<Buffer>,
    _activity_base: Id<Buffer>,
    _activity_scheduled: Id<Buffer>,
    _compact_tiles: Id<Buffer>,
    indirect_command: Id<Buffer>,
    counters: Id<Buffer>,
    thermal_diagnostics: Id<Buffer>,
    transfer_readback: Id<Buffer>,
    transfer_upload: Id<Buffer>,
    air_transfer_readback: Id<Buffer>,
    air_transfer_upload: Id<Buffer>,
    dense_graph: ExecutableTaskGraph<SimulationWorld>,
    activity_graph: Option<ExecutableTaskGraph<SimulationWorld>>,
    edit_graph: ExecutableTaskGraph<SimulationWorld>,
    world: SimulationWorld,
    cell_count: u32,
    air_dimensions: AirDimensions,
    activity_dimensions: ActivityDimensions,
    tick: u32,
    requested_schedule: SimulationSchedule,
    force_dense_next_tick: bool,
    timestamp_valid_bits: Option<u32>,
    timestamp_period_ns: f32,
    telemetry_epoch: Option<TelemetryEpoch>,
    poisoned: Arc<AtomicBool>,
    #[cfg(test)]
    restore_failure_injection: RestoreFailureInjection,
}

pub(crate) struct SimulationRenderSource {
    pub(crate) resources: Arc<vulkano_taskgraph::resource::Resources>,
    pub(crate) flight: Id<vulkano_taskgraph::resource::Flight>,
    pub(crate) execution_gate: Arc<Mutex<()>>,
    pub(crate) poisoned: Arc<AtomicBool>,
    pub(crate) cells: Id<Buffer>,
    pub(crate) air: Id<Buffer>,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

/// One synchronized fine Cell and its owning coarse atmospheric Cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InspectedState {
    /// Fine-grid coordinates of [`Self::cell`].
    pub cell_coordinates: [u32; 2],
    /// Coarse-grid coordinates of [`Self::air`].
    pub air_coordinates: [u32; 2],
    /// Complete authoritative fine Cell.
    pub cell: Cell,
    /// Complete canonical coarse AirCell from the same idle state.
    pub air: AirCell,
}

impl GpuSimulation {
    /// Allocates an empty authoritative grid and compiles persistent simulation graphs.
    pub fn new(context: &GpuContext, config: SimulationConfig) -> Result<Self, SimulationError> {
        Self::new_with_schedule(context, config, SimulationSchedule::Dense)
    }

    /// Allocates a grid with an explicit full-tick execution schedule.
    ///
    /// Dense remains the ordinary-constructor default until the frozen Phase 8
    /// benchmark promotion gate has been met. Explicit activity construction
    /// rejects extents whose compact tile count cannot fit one indirect X-axis
    /// dispatch.
    pub fn new_with_schedule(
        context: &GpuContext,
        config: SimulationConfig,
        schedule: SimulationSchedule,
    ) -> Result<Self, SimulationError> {
        let Some(cell_count) = config.width.checked_mul(config.height) else {
            return Err(SimulationError::InvalidExtent {
                width: config.width,
                height: config.height,
            });
        };
        if cell_count == 0 {
            return Err(SimulationError::InvalidExtent {
                width: config.width,
                height: config.height,
            });
        }
        let air_dimensions = checked_air_dimensions(config.width, config.height).ok_or(
            SimulationError::InvalidExtent {
                width: config.width,
                height: config.height,
            },
        )?;
        let activity_dimensions = checked_activity_dimensions(config.width, config.height).ok_or(
            SimulationError::InvalidExtent {
                width: config.width,
                height: config.height,
            },
        )?;

        let flight_frames = context.resources().flight(context.flight()).frame_count();
        if flight_frames != 1 {
            return Err(SimulationError::InvalidFlightFrames(flight_frames));
        }
        let limits = context
            .device()
            .physical_device()
            .properties()
            .max_compute_work_group_count;
        let edit_groups = cell_count.div_ceil(64);
        let matter_groups = [config.width.div_ceil(16), config.height.div_ceil(16)];
        let horizontal_heat_groups = [config.width.div_ceil(16), config.height.div_ceil(8)];
        let vertical_heat_groups = [config.width.div_ceil(8), config.height.div_ceil(16)];
        let air_groups = [
            air_dimensions.width.div_ceil(8),
            air_dimensions.height.div_ceil(8),
        ];
        let required_groups = [
            edit_groups
                .max(matter_groups[0])
                .max(horizontal_heat_groups[0])
                .max(vertical_heat_groups[0])
                .max(air_groups[0]),
            matter_groups[1]
                .max(horizontal_heat_groups[1])
                .max(vertical_heat_groups[1])
                .max(air_groups[1]),
        ];
        if schedule == SimulationSchedule::Activity && activity_dimensions.count > limits[0] {
            return Err(SimulationError::ActivityDispatchLimit {
                requested: activity_dimensions.count,
                limit: limits[0],
            });
        }
        if required_groups[0] > limits[0] || required_groups[1] > limits[1] {
            return Err(SimulationError::DispatchLimit {
                requested: required_groups,
                limit: [limits[0], limits[1]],
            });
        }
        let queue_family = &context.device().physical_device().queue_family_properties()
            [context.queue().queue_family_index() as usize];
        let timestamp_valid_bits = queue_family.timestamp_valid_bits;
        let timestamp_period_ns = context
            .device()
            .physical_device()
            .properties()
            .timestamp_period;
        let timestamp_pool = timestamp_valid_bits
            .map(|_| {
                QueryPool::new(
                    context.device(),
                    &QueryPoolCreateInfo {
                        query_count: ACTIVITY_QUERY_COUNT,
                        ..QueryPoolCreateInfo::new(QueryType::Timestamp)
                    },
                )
            })
            .transpose()
            .map_err(|error| SimulationError::Create(error.to_string()))?;

        let resources = context.resources();
        let test_transfer_src = if cfg!(test) {
            BufferUsage::TRANSFER_SRC
        } else {
            BufferUsage::empty()
        };
        let cells = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::STORAGE_BUFFER
                        | BufferUsage::TRANSFER_SRC
                        | BufferUsage::TRANSFER_DST,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                    ..Default::default()
                },
                DeviceLayout::new_unsized::<[Cell]>(cell_count as u64)
                    .ok_or_else(|| SimulationError::Create("cell layout overflow".into()))?,
            )
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let edits = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::STORAGE_BUFFER,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_HOST
                        | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                    ..Default::default()
                },
                DeviceLayout::new_unsized::<[EditCell]>(cell_count as u64)
                    .ok_or_else(|| SimulationError::Create("edit layout overflow".into()))?,
            )
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let proposals = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::STORAGE_BUFFER | test_transfer_src,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                    ..Default::default()
                },
                DeviceLayout::new_unsized::<[Cell]>(cell_count as u64)
                    .ok_or_else(|| SimulationError::Create("proposal layout overflow".into()))?,
            )
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let air_layout = DeviceLayout::new_unsized::<[AirCell]>(air_dimensions.count as u64)
            .ok_or_else(|| SimulationError::Create("air layout overflow".into()))?;
        let create_air_buffer = || {
            resources.create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::STORAGE_BUFFER
                        | BufferUsage::TRANSFER_SRC
                        | BufferUsage::TRANSFER_DST,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                    ..Default::default()
                },
                air_layout,
            )
        };
        let air_a =
            create_air_buffer().map_err(|error| SimulationError::Create(error.to_string()))?;
        let air_b =
            create_air_buffer().map_err(|error| SimulationError::Create(error.to_string()))?;
        let obstruction_mask = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::STORAGE_BUFFER
                        | BufferUsage::TRANSFER_SRC
                        | BufferUsage::TRANSFER_DST,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                    ..Default::default()
                },
                DeviceLayout::new_unsized::<[u32]>(air_dimensions.count as u64)
                    .ok_or_else(|| SimulationError::Create("air mask layout overflow".into()))?,
            )
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let activity_base = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::STORAGE_BUFFER | test_transfer_src,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                    ..Default::default()
                },
                DeviceLayout::new_unsized::<[ActivitySeed]>(activity_dimensions.count as u64)
                    .ok_or_else(|| {
                        SimulationError::Create("base activity layout overflow".into())
                    })?,
            )
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let activity_scheduled = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::STORAGE_BUFFER | test_transfer_src,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                    ..Default::default()
                },
                DeviceLayout::new_unsized::<[ActivityMask]>(activity_dimensions.count as u64)
                    .ok_or_else(|| {
                        SimulationError::Create("scheduled activity layout overflow".into())
                    })?,
            )
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let compact_tiles = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::STORAGE_BUFFER | test_transfer_src,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                    ..Default::default()
                },
                DeviceLayout::new_unsized::<[CompactTile]>(activity_dimensions.count as u64)
                    .ok_or_else(|| {
                        SimulationError::Create("compact tile layout overflow".into())
                    })?,
            )
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let indirect_command = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::STORAGE_BUFFER
                        | BufferUsage::INDIRECT_BUFFER
                        | BufferUsage::TRANSFER_DST,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_HOST
                        | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                    ..Default::default()
                },
                DeviceLayout::new_sized::<IndirectDispatch>(),
            )
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let counters = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::STORAGE_BUFFER,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_HOST
                        | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                    ..Default::default()
                },
                DeviceLayout::new_sized::<DebugCounters>(),
            )
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let thermal_diagnostics = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::STORAGE_BUFFER,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_HOST
                        | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                    ..Default::default()
                },
                DeviceLayout::new_sized::<ThermalDiagnostics>(),
            )
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let transfer_readback = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::TRANSFER_DST,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_HOST
                        | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                    ..Default::default()
                },
                DeviceLayout::new_unsized::<[Cell]>(cell_count as u64)
                    .ok_or_else(|| SimulationError::Create("readback layout overflow".into()))?,
            )
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let transfer_upload = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::TRANSFER_SRC,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_HOST
                        | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                    ..Default::default()
                },
                DeviceLayout::new_unsized::<[Cell]>(cell_count as u64)
                    .ok_or_else(|| SimulationError::Create("test upload layout overflow".into()))?,
            )
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let air_transfer_readback = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::TRANSFER_DST,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_HOST
                        | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                    ..Default::default()
                },
                DeviceLayout::new_unsized::<[AirCell]>(air_dimensions.count as u64).ok_or_else(
                    || SimulationError::Create("air readback layout overflow".into()),
                )?,
            )
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let air_transfer_upload = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::TRANSFER_SRC,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_HOST
                        | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                    ..Default::default()
                },
                DeviceLayout::new_unsized::<[AirCell]>(air_dimensions.count as u64)
                    .ok_or_else(|| SimulationError::Create("air upload layout overflow".into()))?,
            )
            .map_err(|error| SimulationError::Create(error.to_string()))?;

        let module = super::load_shader_module(context.device())
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let edit_pipeline = create_compute_pipeline(context, &module, "apply_edits")?;
        let matter_pipeline = create_compute_pipeline(context, &module, "matter_partition")?;
        let thermal_pair_pipeline = create_compute_pipeline(context, &module, "thermal_pair")?;
        let activity_probe_pipeline = create_compute_pipeline(context, &module, "activity_probe")?;
        let activity_halo_pipeline = create_compute_pipeline(context, &module, "activity_halo")?;
        let activity_compact_pipeline =
            create_compute_pipeline(context, &module, "activity_compact")?;
        let sparse_matter_pipeline =
            create_compute_pipeline(context, &module, "matter_partition_sparse")?;
        let sparse_thermal_pair_pipeline =
            create_compute_pipeline(context, &module, "thermal_pair_sparse")?;
        let thermal_evaluate_pipeline =
            create_compute_pipeline(context, &module, "thermal_evaluate")?;
        let thermal_commit_pipeline = create_compute_pipeline(context, &module, "thermal_commit")?;
        let air_cell_couple_pipeline =
            create_compute_pipeline(context, &module, "air_cell_couple")?;
        let air_sources_pipeline = create_compute_pipeline(context, &module, "air_sources")?;
        let air_pressure_pipeline = create_compute_pipeline(context, &module, "air_pressure")?;
        let air_velocity_pipeline = create_compute_pipeline(context, &module, "air_velocity")?;
        let air_transport_pipeline = create_compute_pipeline(context, &module, "air_transport")?;
        let statistics_pipeline = create_compute_pipeline(context, &module, "count_materials")?;
        let thermal_diagnostics_pipeline =
            create_compute_pipeline(context, &module, "thermal_diagnostics")?;
        let allocator = Arc::new(StandardDescriptorSetAllocator::new(
            context.device(),
            &Default::default(),
        ));
        let physical_cells = resources.buffer(cells).buffer().clone();
        let physical_edits = resources.buffer(edits).buffer().clone();
        let physical_proposals = resources.buffer(proposals).buffer().clone();
        let physical_air_a = resources.buffer(air_a).buffer().clone();
        let physical_air_b = resources.buffer(air_b).buffer().clone();
        let physical_obstruction_mask = resources.buffer(obstruction_mask).buffer().clone();
        let physical_activity_base = resources.buffer(activity_base).buffer().clone();
        let physical_activity_scheduled = resources.buffer(activity_scheduled).buffer().clone();
        let physical_compact_tiles = resources.buffer(compact_tiles).buffer().clone();
        let physical_indirect_command = resources.buffer(indirect_command).buffer().clone();
        let physical_counters = resources.buffer(counters).buffer().clone();
        let physical_thermal_diagnostics = resources.buffer(thermal_diagnostics).buffer().clone();
        let edit_set = DescriptorSet::new(
            &allocator,
            &edit_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_cells),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_edits),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let matter_set = DescriptorSet::new(
            &allocator,
            &matter_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_cells),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_air_a),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let thermal_pair_set = DescriptorSet::new(
            &allocator,
            &thermal_pair_pipeline.layout().set_layouts()[0],
            &[WriteDescriptorSet::buffer(
                0,
                &DescriptorBufferInfo {
                    buffer: Some(&physical_cells),
                    ..Default::default()
                },
            )],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let activity_probe_set = DescriptorSet::new(
            &allocator,
            &activity_probe_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_cells),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_air_a),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    2,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_activity_base),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let activity_halo_set = DescriptorSet::new(
            &allocator,
            &activity_halo_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_activity_base),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_activity_scheduled),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let activity_compact_set = DescriptorSet::new(
            &allocator,
            &activity_compact_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_activity_scheduled),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_compact_tiles),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    2,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_indirect_command),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let sparse_matter_set = DescriptorSet::new(
            &allocator,
            &sparse_matter_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_cells),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_air_a),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    2,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_compact_tiles),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let sparse_thermal_pair_set = DescriptorSet::new(
            &allocator,
            &sparse_thermal_pair_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_cells),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_compact_tiles),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let thermal_evaluate_set = DescriptorSet::new(
            &allocator,
            &thermal_evaluate_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_cells),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_proposals),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    2,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_thermal_diagnostics),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    3,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_air_a),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let air_cell_couple_set = DescriptorSet::new(
            &allocator,
            &air_cell_couple_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_cells),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_air_a),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let air_sources_set = DescriptorSet::new(
            &allocator,
            &air_sources_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_cells),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_proposals),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    2,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_air_a),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    3,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_air_b),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    4,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_obstruction_mask),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let air_pressure_set = DescriptorSet::new(
            &allocator,
            &air_pressure_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_air_b),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_air_a),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    2,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_obstruction_mask),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let air_velocity_set = DescriptorSet::new(
            &allocator,
            &air_velocity_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_air_a),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_air_b),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    2,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_obstruction_mask),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let air_transport_set = DescriptorSet::new(
            &allocator,
            &air_transport_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_air_b),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_air_a),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    2,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_obstruction_mask),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let thermal_commit_set = DescriptorSet::new(
            &allocator,
            &thermal_commit_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_cells),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_proposals),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let statistics_set = DescriptorSet::new(
            &allocator,
            &statistics_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_cells),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_counters),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;
        let thermal_diagnostics_set = DescriptorSet::new(
            &allocator,
            &thermal_diagnostics_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_cells),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_thermal_diagnostics),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| SimulationError::Create(error.to_string()))?;

        let mut task_graph = TaskGraph::new(resources);
        task_graph.add_host_buffer_access(edits, HostAccessType::Write);
        task_graph.add_host_buffer_access(counters, HostAccessType::Write);
        task_graph.add_host_buffer_access(thermal_diagnostics, HostAccessType::Write);
        let edit_node = task_graph
            .create_task_node(
                "apply coalesced edits",
                QueueFamilyType::Compute,
                ComputeTask {
                    pipeline: edit_pipeline.clone(),
                    descriptor_set: edit_set.clone(),
                    kind: ComputeKind::Edits,
                    host_buffer: Some(edits),
                },
            )
            .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
            .buffer_access(edits, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .build();
        let mut previous = edit_node;
        for partition in 0..4 {
            let node = task_graph
                .create_task_node(
                    "matter partition",
                    QueueFamilyType::Compute,
                    ComputeTask {
                        pipeline: matter_pipeline.clone(),
                        descriptor_set: matter_set.clone(),
                        kind: ComputeKind::Matter(partition),
                        host_buffer: None,
                    },
                )
                .buffer_access(
                    cells,
                    AccessTypes::COMPUTE_SHADER_STORAGE_READ
                        | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
                )
                .buffer_access(air_a, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .build();
            task_graph
                .add_edge(previous, node)
                .map_err(|error| SimulationError::Create(error.to_string()))?;
            previous = node;
        }
        for partition in 0..4 {
            let node = task_graph
                .create_task_node(
                    "thermal pair color",
                    QueueFamilyType::Compute,
                    ComputeTask {
                        pipeline: thermal_pair_pipeline.clone(),
                        descriptor_set: thermal_pair_set.clone(),
                        kind: ComputeKind::ThermalPair(partition),
                        host_buffer: None,
                    },
                )
                .buffer_access(
                    cells,
                    AccessTypes::COMPUTE_SHADER_STORAGE_READ
                        | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
                )
                .build();
            task_graph
                .add_edge(previous, node)
                .map_err(|error| SimulationError::Create(error.to_string()))?;
            previous = node;
        }
        let air_cell_couple_node = task_graph
            .create_task_node(
                "cell ambient coupling",
                QueueFamilyType::Compute,
                ComputeTask {
                    pipeline: air_cell_couple_pipeline.clone(),
                    descriptor_set: air_cell_couple_set.clone(),
                    kind: ComputeKind::CellAmbientCoupling,
                    host_buffer: None,
                },
            )
            .buffer_access(
                cells,
                AccessTypes::COMPUTE_SHADER_STORAGE_READ
                    | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
            )
            .buffer_access(
                air_a,
                AccessTypes::COMPUTE_SHADER_STORAGE_READ
                    | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
            )
            .build();
        task_graph
            .add_edge(previous, air_cell_couple_node)
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let thermal_evaluate_node = task_graph
            .create_task_node(
                "thermal evaluate",
                QueueFamilyType::Compute,
                ComputeTask {
                    pipeline: thermal_evaluate_pipeline.clone(),
                    descriptor_set: thermal_evaluate_set.clone(),
                    kind: ComputeKind::ThermalEvaluate,
                    host_buffer: Some(thermal_diagnostics),
                },
            )
            .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .buffer_access(proposals, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
            .buffer_access(air_a, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .buffer_access(
                thermal_diagnostics,
                AccessTypes::COMPUTE_SHADER_STORAGE_READ
                    | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
            )
            .build();
        task_graph
            .add_edge(air_cell_couple_node, thermal_evaluate_node)
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let air_sources_node = task_graph
            .create_task_node(
                "air sources and obstruction",
                QueueFamilyType::Compute,
                ComputeTask {
                    pipeline: air_sources_pipeline.clone(),
                    descriptor_set: air_sources_set.clone(),
                    kind: ComputeKind::AirSources,
                    host_buffer: None,
                },
            )
            .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .buffer_access(proposals, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .buffer_access(air_a, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .buffer_access(air_b, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
            .buffer_access(obstruction_mask, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
            .build();
        task_graph
            .add_edge(thermal_evaluate_node, air_sources_node)
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let thermal_commit_node = task_graph
            .create_task_node(
                "thermal commit",
                QueueFamilyType::Compute,
                ComputeTask {
                    pipeline: thermal_commit_pipeline.clone(),
                    descriptor_set: thermal_commit_set.clone(),
                    kind: ComputeKind::ThermalCommit,
                    host_buffer: None,
                },
            )
            .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
            .buffer_access(proposals, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .build();
        task_graph
            .add_edge(air_sources_node, thermal_commit_node)
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let air_pressure_node = task_graph
            .create_task_node(
                "air pressure",
                QueueFamilyType::Compute,
                ComputeTask {
                    pipeline: air_pressure_pipeline.clone(),
                    descriptor_set: air_pressure_set.clone(),
                    kind: ComputeKind::AirPressure,
                    host_buffer: None,
                },
            )
            .buffer_access(air_b, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .buffer_access(air_a, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
            .buffer_access(obstruction_mask, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .build();
        task_graph
            .add_edge(thermal_commit_node, air_pressure_node)
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let air_velocity_node = task_graph
            .create_task_node(
                "air velocity",
                QueueFamilyType::Compute,
                ComputeTask {
                    pipeline: air_velocity_pipeline.clone(),
                    descriptor_set: air_velocity_set.clone(),
                    kind: ComputeKind::AirVelocity,
                    host_buffer: None,
                },
            )
            .buffer_access(air_a, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .buffer_access(air_b, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
            .buffer_access(obstruction_mask, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .build();
        task_graph
            .add_edge(air_pressure_node, air_velocity_node)
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let air_transport_node = task_graph
            .create_task_node(
                "air transport",
                QueueFamilyType::Compute,
                ComputeTask {
                    pipeline: air_transport_pipeline.clone(),
                    descriptor_set: air_transport_set.clone(),
                    kind: ComputeKind::AirTransport,
                    host_buffer: None,
                },
            )
            .buffer_access(air_b, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .buffer_access(air_a, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
            .buffer_access(obstruction_mask, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .build();
        task_graph
            .add_edge(air_velocity_node, air_transport_node)
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let statistics_node = task_graph
            .create_task_node(
                "material statistics",
                QueueFamilyType::Compute,
                ComputeTask {
                    pipeline: statistics_pipeline.clone(),
                    descriptor_set: statistics_set.clone(),
                    kind: ComputeKind::Statistics,
                    host_buffer: Some(counters),
                },
            )
            .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .buffer_access(
                counters,
                AccessTypes::COMPUTE_SHADER_STORAGE_READ
                    | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
            )
            .build();
        task_graph
            .add_edge(air_transport_node, statistics_node)
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let thermal_diagnostics_node = task_graph
            .create_task_node(
                "thermal diagnostics",
                QueueFamilyType::Compute,
                ComputeTask {
                    pipeline: thermal_diagnostics_pipeline.clone(),
                    descriptor_set: thermal_diagnostics_set.clone(),
                    kind: ComputeKind::ThermalDiagnostics { reset: false },
                    host_buffer: None,
                },
            )
            .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .buffer_access(
                thermal_diagnostics,
                AccessTypes::COMPUTE_SHADER_STORAGE_READ
                    | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
            )
            .build();
        task_graph
            .add_edge(statistics_node, thermal_diagnostics_node)
            .map_err(|error| SimulationError::Create(error.to_string()))?;

        // SAFETY: every node uses the context's compute-capable queue and only
        // accesses buffers from the same Resources collection. The 18-node
        // linear edge chain orders all Cell conflicts through edits, four
        // matter partitions, four disjoint heat colors, coupling, evaluate,
        // sources, commit, and both scans. It also orders canonical A from the
        // matter reads through coupling's read/write and evaluate/source reads,
        // then B/mask source writes -> pressure B/mask reads and A write ->
        // velocity A/mask reads and B write -> transport B/mask reads and final
        // canonical A write. One coarse invocation uniquely owns its clipped
        // fine block and A destination during coupling, and each air/source
        // pass uniquely owns its complete destination AirCell/mask word. Within
        // one heat color, fixed pair parity and stride two exclude Cell overlap.
        // Evaluate fully overwrites one proposal per checked index before both
        // sources and commit read it. Declared host diagnostic/counter resets
        // are flushed before their queue-family-scope atomic dispatches.
        let dense_graph = unsafe {
            task_graph.compile(&CompileInfo {
                queues: &[context.queue()],
                present_queue: None,
                flight_id: context.flight(),
                ..Default::default()
            })
        }
        .map_err(|error| SimulationError::Create(format!("{error:?}")))?;

        let activity_graph = if activity_dimensions.count <= limits[0] {
            let mut activity_task_graph = TaskGraph::new(resources);
            activity_task_graph.add_host_buffer_access(edits, HostAccessType::Write);
            activity_task_graph.add_host_buffer_access(counters, HostAccessType::Write);
            activity_task_graph.add_host_buffer_access(thermal_diagnostics, HostAccessType::Write);
            let activity_edit_node = activity_task_graph
                .create_task_node(
                    "apply coalesced edits",
                    QueueFamilyType::Compute,
                    ComputeTask {
                        pipeline: edit_pipeline.clone(),
                        descriptor_set: edit_set.clone(),
                        kind: ComputeKind::Edits,
                        host_buffer: Some(edits),
                    },
                )
                .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
                .buffer_access(edits, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .build();
            let probe_node = activity_task_graph
                .create_task_node(
                    "activity probe",
                    QueueFamilyType::Compute,
                    ComputeTask {
                        pipeline: activity_probe_pipeline,
                        descriptor_set: activity_probe_set,
                        kind: ComputeKind::ActivityProbe,
                        host_buffer: None,
                    },
                )
                .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .buffer_access(air_a, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .buffer_access(activity_base, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
                .build();
            activity_task_graph
                .add_edge(activity_edit_node, probe_node)
                .map_err(|error| SimulationError::Create(error.to_string()))?;
            let halo_node = activity_task_graph
                .create_task_node(
                    "activity halo",
                    QueueFamilyType::Compute,
                    ComputeTask {
                        pipeline: activity_halo_pipeline,
                        descriptor_set: activity_halo_set,
                        kind: ComputeKind::ActivityHalo,
                        host_buffer: None,
                    },
                )
                .buffer_access(activity_base, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .buffer_access(
                    activity_scheduled,
                    AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
                )
                .build();
            activity_task_graph
                .add_edge(probe_node, halo_node)
                .map_err(|error| SimulationError::Create(error.to_string()))?;
            let reset_node = activity_task_graph
                .create_task_node(
                    "indirect command reset",
                    QueueFamilyType::Compute,
                    IndirectResetTask {
                        command: indirect_command,
                    },
                )
                .buffer_access(indirect_command, AccessTypes::COPY_TRANSFER_WRITE)
                .build();
            activity_task_graph
                .add_edge(halo_node, reset_node)
                .map_err(|error| SimulationError::Create(error.to_string()))?;
            let compact_node = activity_task_graph
                .create_task_node(
                    "activity compact",
                    QueueFamilyType::Compute,
                    ComputeTask {
                        pipeline: activity_compact_pipeline,
                        descriptor_set: activity_compact_set,
                        kind: ComputeKind::ActivityCompact,
                        host_buffer: None,
                    },
                )
                .buffer_access(activity_scheduled, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .buffer_access(compact_tiles, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
                .buffer_access(
                    indirect_command,
                    AccessTypes::COMPUTE_SHADER_STORAGE_READ
                        | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
                )
                .build();
            activity_task_graph
                .add_edge(reset_node, compact_node)
                .map_err(|error| SimulationError::Create(error.to_string()))?;

            let mut activity_previous = compact_node;
            for partition in 0..4 {
                let node = activity_task_graph
                    .create_task_node(
                        "sparse matter partition",
                        QueueFamilyType::Compute,
                        ComputeTask {
                            pipeline: sparse_matter_pipeline.clone(),
                            descriptor_set: sparse_matter_set.clone(),
                            kind: ComputeKind::SparseMatter {
                                partition,
                                command: indirect_command,
                                tile_count: activity_dimensions.count,
                            },
                            host_buffer: None,
                        },
                    )
                    .buffer_access(
                        cells,
                        AccessTypes::COMPUTE_SHADER_STORAGE_READ
                            | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
                    )
                    .buffer_access(air_a, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                    .buffer_access(compact_tiles, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                    .buffer_access(indirect_command, AccessTypes::INDIRECT_COMMAND_READ)
                    .build();
                activity_task_graph
                    .add_edge(activity_previous, node)
                    .map_err(|error| SimulationError::Create(error.to_string()))?;
                activity_previous = node;
            }
            for partition in 0..4 {
                let node = activity_task_graph
                    .create_task_node(
                        "sparse thermal pair color",
                        QueueFamilyType::Compute,
                        ComputeTask {
                            pipeline: sparse_thermal_pair_pipeline.clone(),
                            descriptor_set: sparse_thermal_pair_set.clone(),
                            kind: ComputeKind::SparseThermalPair {
                                partition,
                                command: indirect_command,
                                tile_count: activity_dimensions.count,
                            },
                            host_buffer: None,
                        },
                    )
                    .buffer_access(
                        cells,
                        AccessTypes::COMPUTE_SHADER_STORAGE_READ
                            | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
                    )
                    .buffer_access(compact_tiles, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                    .buffer_access(indirect_command, AccessTypes::INDIRECT_COMMAND_READ)
                    .build();
                activity_task_graph
                    .add_edge(activity_previous, node)
                    .map_err(|error| SimulationError::Create(error.to_string()))?;
                activity_previous = node;
            }

            let activity_couple_node = activity_task_graph
                .create_task_node(
                    "cell ambient coupling",
                    QueueFamilyType::Compute,
                    ComputeTask {
                        pipeline: air_cell_couple_pipeline,
                        descriptor_set: air_cell_couple_set,
                        kind: ComputeKind::CellAmbientCoupling,
                        host_buffer: None,
                    },
                )
                .buffer_access(
                    cells,
                    AccessTypes::COMPUTE_SHADER_STORAGE_READ
                        | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
                )
                .buffer_access(
                    air_a,
                    AccessTypes::COMPUTE_SHADER_STORAGE_READ
                        | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
                )
                .build();
            activity_task_graph
                .add_edge(activity_previous, activity_couple_node)
                .map_err(|error| SimulationError::Create(error.to_string()))?;
            let activity_evaluate_node = activity_task_graph
                .create_task_node(
                    "thermal evaluate",
                    QueueFamilyType::Compute,
                    ComputeTask {
                        pipeline: thermal_evaluate_pipeline,
                        descriptor_set: thermal_evaluate_set,
                        kind: ComputeKind::ThermalEvaluate,
                        host_buffer: Some(thermal_diagnostics),
                    },
                )
                .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .buffer_access(proposals, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
                .buffer_access(air_a, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .buffer_access(
                    thermal_diagnostics,
                    AccessTypes::COMPUTE_SHADER_STORAGE_READ
                        | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
                )
                .build();
            activity_task_graph
                .add_edge(activity_couple_node, activity_evaluate_node)
                .map_err(|error| SimulationError::Create(error.to_string()))?;
            let activity_sources_node = activity_task_graph
                .create_task_node(
                    "air sources and obstruction",
                    QueueFamilyType::Compute,
                    ComputeTask {
                        pipeline: air_sources_pipeline,
                        descriptor_set: air_sources_set,
                        kind: ComputeKind::AirSources,
                        host_buffer: None,
                    },
                )
                .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .buffer_access(proposals, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .buffer_access(air_a, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .buffer_access(air_b, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
                .buffer_access(obstruction_mask, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
                .build();
            activity_task_graph
                .add_edge(activity_evaluate_node, activity_sources_node)
                .map_err(|error| SimulationError::Create(error.to_string()))?;
            let activity_commit_node = activity_task_graph
                .create_task_node(
                    "thermal commit",
                    QueueFamilyType::Compute,
                    ComputeTask {
                        pipeline: thermal_commit_pipeline,
                        descriptor_set: thermal_commit_set,
                        kind: ComputeKind::ThermalCommit,
                        host_buffer: None,
                    },
                )
                .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
                .buffer_access(proposals, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .build();
            activity_task_graph
                .add_edge(activity_sources_node, activity_commit_node)
                .map_err(|error| SimulationError::Create(error.to_string()))?;
            let activity_pressure_node = activity_task_graph
                .create_task_node(
                    "air pressure",
                    QueueFamilyType::Compute,
                    ComputeTask {
                        pipeline: air_pressure_pipeline,
                        descriptor_set: air_pressure_set,
                        kind: ComputeKind::AirPressure,
                        host_buffer: None,
                    },
                )
                .buffer_access(air_b, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .buffer_access(air_a, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
                .buffer_access(obstruction_mask, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .build();
            activity_task_graph
                .add_edge(activity_commit_node, activity_pressure_node)
                .map_err(|error| SimulationError::Create(error.to_string()))?;
            let activity_velocity_node = activity_task_graph
                .create_task_node(
                    "air velocity",
                    QueueFamilyType::Compute,
                    ComputeTask {
                        pipeline: air_velocity_pipeline,
                        descriptor_set: air_velocity_set,
                        kind: ComputeKind::AirVelocity,
                        host_buffer: None,
                    },
                )
                .buffer_access(air_a, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .buffer_access(air_b, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
                .buffer_access(obstruction_mask, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .build();
            activity_task_graph
                .add_edge(activity_pressure_node, activity_velocity_node)
                .map_err(|error| SimulationError::Create(error.to_string()))?;
            let activity_transport_node = activity_task_graph
                .create_task_node(
                    "air transport",
                    QueueFamilyType::Compute,
                    ComputeTask {
                        pipeline: air_transport_pipeline,
                        descriptor_set: air_transport_set,
                        kind: ComputeKind::AirTransport,
                        host_buffer: None,
                    },
                )
                .buffer_access(air_b, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .buffer_access(air_a, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
                .buffer_access(obstruction_mask, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .build();
            activity_task_graph
                .add_edge(activity_velocity_node, activity_transport_node)
                .map_err(|error| SimulationError::Create(error.to_string()))?;
            let activity_statistics_node = activity_task_graph
                .create_task_node(
                    "material statistics",
                    QueueFamilyType::Compute,
                    ComputeTask {
                        pipeline: statistics_pipeline.clone(),
                        descriptor_set: statistics_set.clone(),
                        kind: ComputeKind::Statistics,
                        host_buffer: Some(counters),
                    },
                )
                .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .buffer_access(
                    counters,
                    AccessTypes::COMPUTE_SHADER_STORAGE_READ
                        | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
                )
                .build();
            activity_task_graph
                .add_edge(activity_transport_node, activity_statistics_node)
                .map_err(|error| SimulationError::Create(error.to_string()))?;
            let activity_diagnostics_node = activity_task_graph
                .create_task_node(
                    "thermal diagnostics",
                    QueueFamilyType::Compute,
                    ComputeTask {
                        pipeline: thermal_diagnostics_pipeline.clone(),
                        descriptor_set: thermal_diagnostics_set.clone(),
                        kind: ComputeKind::ThermalDiagnostics { reset: false },
                        host_buffer: None,
                    },
                )
                .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
                .buffer_access(
                    thermal_diagnostics,
                    AccessTypes::COMPUTE_SHADER_STORAGE_READ
                        | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
                )
                .build();
            activity_task_graph
                .add_edge(activity_statistics_node, activity_diagnostics_node)
                .map_err(|error| SimulationError::Create(error.to_string()))?;

            // SAFETY: the 22-node chain extends the dense proof with four
            // fully ordered activity nodes. Probe/base and halo/scheduled are
            // complete unique-destination writes; reset writes the exact
            // command before compact atomically appends at most one unique tile
            // per scheduled flag. Compact happens-before every indirect
            // command/list read. Each sparse color retains global canonical
            // origins, disjoint writes, global randomness, and a radius-six
            // dependency cone contained by the immutable one-tile halo. The
            // unchanged dense tail retains every Phase 7 A/B/mask/proposal,
            // diagnostic, host-flush, and linear hazard proof.
            let compiled = unsafe {
                activity_task_graph.compile(&CompileInfo {
                    queues: &[context.queue()],
                    present_queue: None,
                    flight_id: context.flight(),
                    ..Default::default()
                })
            }
            .map_err(|error| SimulationError::Create(format!("{error:?}")))?;
            Some(compiled)
        } else {
            None
        };

        let mut edit_task_graph = TaskGraph::new(resources);
        edit_task_graph.add_host_buffer_access(edits, HostAccessType::Write);
        edit_task_graph.add_host_buffer_access(counters, HostAccessType::Write);
        edit_task_graph.add_host_buffer_access(thermal_diagnostics, HostAccessType::Write);
        let edit_only_node = edit_task_graph
            .create_task_node(
                "apply paused edits",
                QueueFamilyType::Compute,
                ComputeTask {
                    pipeline: edit_pipeline,
                    descriptor_set: edit_set,
                    kind: ComputeKind::Edits,
                    host_buffer: Some(edits),
                },
            )
            .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_WRITE)
            .buffer_access(edits, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .build();
        let edit_statistics_node = edit_task_graph
            .create_task_node(
                "paused edit statistics",
                QueueFamilyType::Compute,
                ComputeTask {
                    pipeline: statistics_pipeline,
                    descriptor_set: statistics_set,
                    kind: ComputeKind::Statistics,
                    host_buffer: Some(counters),
                },
            )
            .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .buffer_access(
                counters,
                AccessTypes::COMPUTE_SHADER_STORAGE_READ
                    | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
            )
            .build();
        edit_task_graph
            .add_edge(edit_only_node, edit_statistics_node)
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let edit_diagnostics_node = edit_task_graph
            .create_task_node(
                "paused current thermal diagnostics",
                QueueFamilyType::Compute,
                ComputeTask {
                    pipeline: thermal_diagnostics_pipeline,
                    descriptor_set: thermal_diagnostics_set,
                    kind: ComputeKind::ThermalDiagnostics { reset: true },
                    host_buffer: Some(thermal_diagnostics),
                },
            )
            .buffer_access(cells, AccessTypes::COMPUTE_SHADER_STORAGE_READ)
            .buffer_access(
                thermal_diagnostics,
                AccessTypes::COMPUTE_SHADER_STORAGE_READ
                    | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
            )
            .build();
        edit_task_graph
            .add_edge(edit_statistics_node, edit_diagnostics_node)
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        // SAFETY: all three compute nodes use this context and Resources. The
        // linear edges order the edit grid write before both read-only scans;
        // every mapped edit/counter/diagnostic write is declared and flushed
        // before the dispatch that consumes its buffer.
        let edit_graph = unsafe {
            edit_task_graph.compile(&CompileInfo {
                queues: &[context.queue()],
                present_queue: None,
                flight_id: context.flight(),
                ..Default::default()
            })
        }
        .map_err(|error| SimulationError::Create(format!("{error:?}")))?;

        let mut simulation = Self {
            resources: resources.clone(),
            queue: context.queue().clone(),
            flight: context.flight(),
            execution_gate: context.execution_gate().clone(),
            cells,
            _proposals: proposals,
            air_a,
            air_b,
            obstruction_mask,
            _activity_base: activity_base,
            _activity_scheduled: activity_scheduled,
            _compact_tiles: compact_tiles,
            indirect_command,
            counters,
            thermal_diagnostics,
            transfer_readback,
            transfer_upload,
            air_transfer_readback,
            air_transfer_upload,
            dense_graph,
            activity_graph,
            edit_graph,
            world: SimulationWorld {
                constants: SimPushConstants {
                    width: config.width,
                    height: config.height,
                    seed: config.seed,
                    ..Default::default()
                },
                edits: Vec::new(),
                timestamp_pool,
                timing_schedule: None,
            },
            cell_count,
            air_dimensions,
            activity_dimensions,
            tick: 0,
            requested_schedule: schedule,
            force_dense_next_tick: false,
            timestamp_valid_bits,
            timestamp_period_ns,
            telemetry_epoch: None,
            poisoned: Arc::new(AtomicBool::new(false)),
            #[cfg(test)]
            restore_failure_injection: RestoreFailureInjection::None,
        };

        simulation.initialize_air()?;
        let initialize = EditBatch {
            edits: (0..cell_count)
                .map(|index| EditCell {
                    index,
                    material_id: MaterialId::Empty as u32,
                    sequence: 0,
                    ..Default::default()
                })
                .collect(),
        };
        simulation.step(&initialize)?;
        simulation.tick = 0;
        simulation.telemetry_epoch = None;
        Ok(simulation)
    }

    fn initialize_air(&self) -> Result<(), SimulationError> {
        use vulkano_taskgraph::command_buffer::FillBufferInfo;

        let indirect_reset = IndirectDispatch::RESET;
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        // SAFETY: construction has not exposed the simulation, the flight is
        // idle, all three complete fill writes name exact buffers from this
        // Resources collection with TRANSFER_DST usage, and the indirect reset
        // is one aligned 12-byte in-bounds update to the exact same-device
        // TRANSFER_DST allocation. Pinned TaskGraph tracks both operations at
        // COPY/TRANSFER_WRITE (CLEAR is image-only there).
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |command_buffer, _context| {
                    // SAFETY: every complete buffer write is declared below;
                    // zero bits are canonical AirCell and obstruction defaults.
                    command_buffer.fill_buffer(&FillBufferInfo {
                        dst_buffer: self.air_a,
                        ..Default::default()
                    });
                    command_buffer.fill_buffer(&FillBufferInfo {
                        dst_buffer: self.air_b,
                        ..Default::default()
                    });
                    command_buffer.fill_buffer(&FillBufferInfo {
                        dst_buffer: self.obstruction_mask,
                        ..Default::default()
                    });
                    // SAFETY: the complete typed command write is declared
                    // below and satisfies Vulkan's four-byte alignment and
                    // 65,536-byte update limit.
                    command_buffer.update_buffer(self.indirect_command, 0, &indirect_reset);
                    Ok(())
                },
                [],
                [
                    (self.air_a, AccessTypes::COPY_TRANSFER_WRITE),
                    (self.air_b, AccessTypes::COPY_TRANSFER_WRITE),
                    (self.obstruction_mask, AccessTypes::COPY_TRANSFER_WRITE),
                    (self.indirect_command, AccessTypes::COPY_TRANSFER_WRITE),
                ],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))
    }

    /// Creates a new authoritative allocation restored from a validated snapshot.
    pub fn from_snapshot(
        context: &GpuContext,
        snapshot: &Snapshot,
    ) -> Result<Self, SimulationError> {
        Self::from_snapshot_with_schedule(context, snapshot, SimulationSchedule::Dense)
    }

    /// Creates an explicitly scheduled allocation restored from a snapshot.
    pub fn from_snapshot_with_schedule(
        context: &GpuContext,
        snapshot: &Snapshot,
        schedule: SimulationSchedule,
    ) -> Result<Self, SimulationError> {
        let mut simulation = Self::new_with_schedule(
            context,
            SimulationConfig {
                width: snapshot.width(),
                height: snapshot.height(),
                seed: snapshot.seed(),
            },
            schedule,
        )?;
        simulation.restore_snapshot(snapshot)?;
        Ok(simulation)
    }

    /// Uploads edits and executes matter, thermal, air, reaction, and diagnostic phases.
    pub fn step(&mut self, edits: &EditBatch) -> Result<(), SimulationError> {
        self.ensure_usable()?;
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Err(error) = self.resources.flight(self.flight).wait(None) {
            self.telemetry_epoch = None;
            self.mark_poisoned();
            return Err(SimulationError::FlightWait(error.to_string()));
        }
        let edits = edits.coalesced(self.cell_count);
        self.world.constants.tick = self.tick;
        self.world.constants.edit_count = edits.edits.len() as u32;
        self.world.edits = edits.edits;
        let effective_schedule = if self.force_dense_next_tick {
            SimulationSchedule::Dense
        } else {
            self.requested_schedule
        };
        self.world.timing_schedule = Some(effective_schedule);
        let graph = match effective_schedule {
            SimulationSchedule::Dense => &self.dense_graph,
            SimulationSchedule::Activity => {
                self.activity_graph
                    .as_ref()
                    .ok_or(SimulationError::ActivityDispatchLimit {
                        requested: self.activity_dimensions.count,
                        limit: self
                            .queue
                            .device()
                            .physical_device()
                            .properties()
                            .max_compute_work_group_count[0],
                    })?
            }
        };
        let resource_map =
            ResourceMap::new(graph).map_err(|error| SimulationError::Execute(error.to_string()))?;
        // SAFETY: this type exclusively owns the grid graph. The oldest flight
        // frame was waited above, the map is exhaustive, descriptor buffers are
        // the exact physical resources declared by every task, and no host grid
        // access occurs while the graph is executing. Every grid and proposal
        // conflict has a declared access and linear happens-before path.
        if let Err(error) = unsafe { graph.execute(resource_map, &self.world, || {}) } {
            self.telemetry_epoch = None;
            self.mark_poisoned();
            return Err(SimulationError::Execute(error.to_string()));
        }
        self.tick = self.tick.wrapping_add(1);
        self.telemetry_epoch = Some(TelemetryEpoch::Pending(PendingTelemetry {
            sample_tick: self.tick,
            effective_schedule,
        }));
        if self.force_dense_next_tick {
            self.force_dense_next_tick = false;
        }
        Ok(())
    }

    /// Applies edits and refreshes current diagnostics without simulating or advancing the tick.
    pub fn apply_edits(&mut self, edits: &EditBatch) -> Result<(), SimulationError> {
        self.ensure_usable()?;
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Err(error) = self.resources.flight(self.flight).wait(None) {
            self.telemetry_epoch = None;
            self.mark_poisoned();
            return Err(SimulationError::FlightWait(error.to_string()));
        }
        let edits = edits.coalesced(self.cell_count);
        self.world.constants.tick = self.tick;
        self.world.constants.edit_count = edits.edits.len() as u32;
        self.world.edits = edits.edits;
        self.world.timing_schedule = None;
        let resource_map = ResourceMap::new(&self.edit_graph)
            .map_err(|error| SimulationError::Execute(error.to_string()))?;
        // SAFETY: the shared execution gate excludes all other graphs, the
        // oldest frame is waited, the physical map is exhaustive, descriptors
        // match declared IDs, and edit -> statistics -> diagnostics orders the
        // only grid hazard while leaving thermal state unchanged.
        if let Err(error) = unsafe { self.edit_graph.execute(resource_map, &self.world, || {}) } {
            self.telemetry_epoch = None;
            self.mark_poisoned();
            return Err(SimulationError::Execute(error.to_string()));
        }
        self.telemetry_epoch = None;
        Ok(())
    }

    /// Captures a complete validated snapshot through an explicit staged transfer.
    pub fn snapshot(&self) -> Result<Snapshot, SimulationError> {
        self.ensure_usable()?;
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let cells = self.read_cells_locked()?;
        let air_cells = self.read_air_locked()?;
        Snapshot::new_with_air(
            self.world.constants.width,
            self.world.constants.height,
            self.world.constants.seed,
            self.tick,
            cells,
            air_cells,
        )
        .map_err(Into::into)
    }

    /// Restores a same-sized validated snapshot without advancing its tick.
    pub fn restore_snapshot(&mut self, snapshot: &Snapshot) -> Result<(), SimulationError> {
        self.ensure_usable()?;
        let expected = [self.world.constants.width, self.world.constants.height];
        let actual = [snapshot.width(), snapshot.height()];
        if actual != expected {
            return Err(SimulationError::SnapshotExtent { expected, actual });
        }
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Err(error) = self.resources.flight(self.flight).wait_idle() {
            self.telemetry_epoch = None;
            self.mark_poisoned();
            return Err(SimulationError::FlightWait(error.to_string()));
        }
        #[cfg(test)]
        if self.restore_failure_injection == RestoreFailureInjection::BeforeSubmission {
            self.restore_failure_injection = RestoreFailureInjection::None;
            return Err(SimulationError::Execute(
                "injected pre-submission restore failure".into(),
            ));
        }
        let cells = snapshot.cells();
        let air_cells = snapshot.air_cells();
        debug_assert_eq!(snapshot.air_width(), self.air_dimensions.width);
        debug_assert_eq!(snapshot.air_height(), self.air_dimensions.height);
        debug_assert_eq!(air_cells.len(), self.air_dimensions.count as usize);
        let counters = counters_for_cells(cells);
        // SAFETY: the gate and idle wait exclude all other authoritative use.
        // The only pre-submit host writes target private staging allocations;
        // every complete transfer access is declared, and the Cell/AirCell
        // staging and authoritative allocations have identical layouts.
        let execute_result = unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |command_buffer, context| {
                    let byte_len = std::mem::size_of_val(cells) as u64;
                    context
                        .write_buffer::<[Cell]>(self.transfer_upload, ..byte_len)
                        .copy_from_slice(cells);
                    let air_byte_len = std::mem::size_of_val(air_cells) as u64;
                    context
                        .write_buffer::<[AirCell]>(self.air_transfer_upload, ..air_byte_len)
                        .copy_from_slice(air_cells);
                    // SAFETY: exact declared equal-sized source/destination IDs;
                    // the default region copies the complete validated world.
                    command_buffer.copy_buffer(
                        &vulkano_taskgraph::command_buffer::CopyBufferInfo {
                            src_buffer: self.transfer_upload,
                            dst_buffer: self.cells,
                            ..Default::default()
                        },
                    );
                    // SAFETY: canonical and scratch air destinations have the
                    // exact same complete AirCell layout as the declared upload.
                    command_buffer.copy_buffer(
                        &vulkano_taskgraph::command_buffer::CopyBufferInfo {
                            src_buffer: self.air_transfer_upload,
                            dst_buffer: self.air_a,
                            ..Default::default()
                        },
                    );
                    command_buffer.copy_buffer(
                        &vulkano_taskgraph::command_buffer::CopyBufferInfo {
                            src_buffer: self.air_transfer_upload,
                            dst_buffer: self.air_b,
                            ..Default::default()
                        },
                    );
                    // SAFETY: the complete obstruction scratch write is
                    // declared and zero is its only valid empty encoding.
                    command_buffer.fill_buffer(
                        &vulkano_taskgraph::command_buffer::FillBufferInfo {
                            dst_buffer: self.obstruction_mask,
                            ..Default::default()
                        },
                    );
                    Ok(())
                },
                [
                    (self.transfer_upload, HostAccessType::Write),
                    (self.air_transfer_upload, HostAccessType::Write),
                ],
                [
                    (self.transfer_upload, AccessTypes::COPY_TRANSFER_READ),
                    (self.cells, AccessTypes::COPY_TRANSFER_WRITE),
                    (self.air_transfer_upload, AccessTypes::COPY_TRANSFER_READ),
                    (self.air_a, AccessTypes::COPY_TRANSFER_WRITE),
                    (self.air_b, AccessTypes::COPY_TRANSFER_WRITE),
                    (self.obstruction_mask, AccessTypes::COPY_TRANSFER_WRITE),
                ],
                [],
            )
        };
        if let Err(error) = execute_result {
            self.telemetry_epoch = None;
            self.mark_poisoned();
            return Err(SimulationError::Execute(error.to_string()));
        }
        #[cfg(test)]
        if self.restore_failure_injection == RestoreFailureInjection::AfterSubmission {
            self.restore_failure_injection = RestoreFailureInjection::None;
            self.telemetry_epoch = None;
            self.mark_poisoned();
            return Err(SimulationError::Execute(
                "injected post-submission restore failure".into(),
            ));
        }
        if let Err(error) = self.resources.flight(self.flight).wait_idle() {
            self.telemetry_epoch = None;
            self.mark_poisoned();
            return Err(SimulationError::FlightWait(error.to_string()));
        }

        // The canonical multi-buffer copy is complete. Publish its derived
        // host-visible diagnostics while the same gate still excludes every
        // reader. A failure from this point cannot roll the canonical buffers
        // back, so it poisons the simulation before seed/tick publication.
        let diagnostics_result = unsafe {
            // SAFETY: both complete host writes are declared, the flight is
            // idle, and the execution gate excludes their compute/read users.
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |_command_buffer, context| {
                    *context.write_buffer::<DebugCounters>(self.counters, ..) = counters;
                    *context.write_buffer::<ThermalDiagnostics>(self.thermal_diagnostics, ..) =
                        ThermalDiagnostics::default();
                    Ok(())
                },
                [
                    (self.counters, HostAccessType::Write),
                    (self.thermal_diagnostics, HostAccessType::Write),
                ],
                [],
                [],
            )
        };
        if let Err(error) = diagnostics_result {
            self.telemetry_epoch = None;
            self.mark_poisoned();
            return Err(SimulationError::Execute(error.to_string()));
        }
        if let Err(error) = self.resources.flight(self.flight).wait_idle() {
            self.telemetry_epoch = None;
            self.mark_poisoned();
            return Err(SimulationError::FlightWait(error.to_string()));
        }
        self.world.constants.seed = snapshot.seed();
        self.world.constants.edit_count = 0;
        self.world.edits.clear();
        self.world.timing_schedule = None;
        self.tick = snapshot.tick();
        self.force_dense_next_tick = true;
        self.telemetry_epoch = None;
        Ok(())
    }

    /// Reads one cell through the explicit inspector staging path.
    pub fn inspect_cell(&self, index: u32) -> Result<Option<Cell>, SimulationError> {
        Ok(self.inspect_state(index)?.map(|state| state.cell))
    }

    /// Reads one fine Cell and its canonical coarse AirCell from one idle state.
    pub fn inspect_state(&self, index: u32) -> Result<Option<InspectedState>, SimulationError> {
        self.ensure_usable()?;
        if index >= self.cell_count {
            return Ok(None);
        }
        let x = index % self.world.constants.width;
        let y = index / self.world.constants.width;
        let air_coordinates = [x / sand_shared::AIR_SCALE, y / sand_shared::AIR_SCALE];
        let air_index = air_coordinates[1] * self.air_dimensions.width + air_coordinates[0];
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        let cell_region = [vulkano_taskgraph::command_buffer::BufferCopy {
            src_offset: index as u64 * size_of::<Cell>() as u64,
            dst_offset: 0,
            size: size_of::<Cell>() as u64,
            ..Default::default()
        }];
        let air_region = [vulkano_taskgraph::command_buffer::BufferCopy {
            src_offset: air_index as u64 * size_of::<AirCell>() as u64,
            dst_offset: 0,
            size: size_of::<AirCell>() as u64,
            ..Default::default()
        }];
        // SAFETY: the gate/idle wait exclude other access, both exact sources
        // and staging destinations are declared, and the checked typed regions
        // lie wholly inside their corresponding allocations.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |command_buffer, _context| {
                    // SAFETY: region bounds and resource identities are proven above.
                    command_buffer.copy_buffer(
                        &vulkano_taskgraph::command_buffer::CopyBufferInfo {
                            src_buffer: self.cells,
                            dst_buffer: self.transfer_readback,
                            regions: &cell_region,
                            ..Default::default()
                        },
                    );
                    command_buffer.copy_buffer(
                        &vulkano_taskgraph::command_buffer::CopyBufferInfo {
                            src_buffer: self.air_a,
                            dst_buffer: self.air_transfer_readback,
                            regions: &air_region,
                            ..Default::default()
                        },
                    );
                    Ok(())
                },
                [],
                [
                    (self.cells, AccessTypes::COPY_TRANSFER_READ),
                    (self.transfer_readback, AccessTypes::COPY_TRANSFER_WRITE),
                    (self.air_a, AccessTypes::COPY_TRANSFER_READ),
                    (self.air_transfer_readback, AccessTypes::COPY_TRANSFER_WRITE),
                ],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        let mut cell = Cell::default();
        let mut air = AirCell::default();
        // SAFETY: the copy is complete and this separately declared host read
        // covers exactly the first staged Cell and AirCell.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |_command_buffer, context| {
                    cell = *context
                        .read_buffer::<Cell>(self.transfer_readback, ..size_of::<Cell>() as u64);
                    air = *context.read_buffer::<AirCell>(
                        self.air_transfer_readback,
                        ..size_of::<AirCell>() as u64,
                    );
                    Ok(())
                },
                [
                    (self.transfer_readback, HostAccessType::Read),
                    (self.air_transfer_readback, HostAccessType::Read),
                ],
                [],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        Ok(Some(InspectedState {
            cell_coordinates: [x, y],
            air_coordinates,
            cell,
            air,
        }))
    }

    /// Returns the number of completed simulation ticks.
    pub const fn tick_count(&self) -> u32 {
        self.tick
    }

    /// Waits only for the currently submitted main simulation flight.
    ///
    /// This boundary does not read timestamps, counters, or activity state and
    /// does not submit the post-timer telemetry host-read task. Benchmark code
    /// uses it to stop blocking wall time at the exact end of GPU tick work,
    /// then resolves [`Self::telemetry`] outside the measured interval.
    pub fn wait_for_tick_completion(&mut self) -> Result<(), SimulationError> {
        self.ensure_usable()?;
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Err(error) = self.resources.flight(self.flight).wait_idle() {
            self.telemetry_epoch = None;
            self.mark_poisoned();
            return Err(SimulationError::FlightWait(error.to_string()));
        }
        Ok(())
    }

    /// Returns the requested schedule before restore-forced dense fallback.
    pub const fn requested_schedule(&self) -> SimulationSchedule {
        self.requested_schedule
    }

    /// Selects the schedule used by subsequent complete ticks.
    ///
    /// A successful restore still forces its first complete tick through Dense,
    /// after which this requested mode resumes.
    pub fn set_schedule(&mut self, schedule: SimulationSchedule) -> Result<(), SimulationError> {
        if schedule == SimulationSchedule::Activity && self.activity_graph.is_none() {
            return Err(SimulationError::ActivityDispatchLimit {
                requested: self.activity_dimensions.count,
                limit: self
                    .queue
                    .device()
                    .physical_device()
                    .properties()
                    .max_compute_work_group_count[0],
            });
        }
        self.requested_schedule = schedule;
        Ok(())
    }

    /// Returns the checked fine activity-tile extent and element count.
    pub const fn activity_dimensions(&self) -> ActivityDimensions {
        self.activity_dimensions
    }

    /// Returns the checked coarse atmospheric extent and element count.
    pub const fn air_dimensions(&self) -> AirDimensions {
        self.air_dimensions
    }

    /// Returns the latest coherent full-tick telemetry sample, if one exists.
    ///
    /// Construction, restore, and successful paused edit submissions expose no
    /// sample. Resolving a pending sample waits the main flight, reads timestamp
    /// results, then performs one symmetric post-timer TaskGraph host-read task
    /// for counters and the indirect command.
    pub fn telemetry(&mut self) -> Result<Option<Telemetry>, SimulationError> {
        self.ensure_usable()?;
        let pending = match self.telemetry_epoch.clone() {
            None => return Ok(None),
            Some(TelemetryEpoch::Ready(sample)) => return Ok(Some(sample)),
            Some(TelemetryEpoch::Pending(pending)) => pending,
        };

        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Err(error) = self.resources.flight(self.flight).wait_idle() {
            self.telemetry_epoch = None;
            self.mark_poisoned();
            return Err(SimulationError::FlightWait(error.to_string()));
        }

        let (gpu_tick_ticks, gpu_tick_ns, stages) = if let (Some(pool), Some(valid_bits)) =
            (&self.world.timestamp_pool, self.timestamp_valid_bits)
        {
            let stage_order = stages_for_schedule(pending.effective_schedule);
            let query_count = stage_order.len() as u32 + 1;
            let mut raw = vec![0_u64; query_count as usize];
            let available = pool
                .get_results(0, query_count, &mut raw, QueryResultFlags::empty())
                .map_err(|error| SimulationError::Execute(error.to_string()))?;
            if !available {
                return Err(SimulationError::Execute(
                    "idle timestamp results unexpectedly unavailable".into(),
                ));
            }
            let mask = timestamp_mask(valid_bits).ok_or_else(|| {
                SimulationError::Create(format!(
                    "invalid queue timestamp width {valid_bits}; expected 1..=64"
                ))
            })?;
            let mut stage_timings = Vec::with_capacity(stage_order.len());
            let mut stage_sum = 0_u64;
            for (index, &stage) in stage_order.iter().enumerate() {
                let duration_ticks = timestamp_delta(raw[index], raw[index + 1], mask);
                stage_sum = stage_sum.wrapping_add(duration_ticks) & mask;
                stage_timings.push(GpuStageTiming {
                    stage,
                    duration_ticks,
                    nanoseconds: timestamp_nanoseconds(duration_ticks, self.timestamp_period_ns),
                });
            }
            let full_ticks = timestamp_delta(raw[0], raw[raw.len() - 1], mask);
            if stage_sum != full_ticks {
                return Err(SimulationError::Execute(format!(
                    "timestamp stage sum {stage_sum} does not match full tick {full_ticks}"
                )));
            }
            (
                Some(full_ticks),
                Some(timestamp_nanoseconds(full_ticks, self.timestamp_period_ns)),
                stage_timings,
            )
        } else {
            (None, None, Vec::new())
        };

        let mut counters = DebugCounters::default();
        let mut command = IndirectDispatch::default();
        // SAFETY: the main flight is idle under the shared execution gate. Both
        // complete typed allocations are host-visible random-access buffers and
        // declared as the only accesses in this task. Pinned TaskGraph submits
        // an otherwise-empty command buffer and invalidates noncoherent mapped
        // ranges before these reads; the identical task executes for Dense and
        // Activity and is waited below before telemetry returns.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |_command_buffer, context| {
                    counters = *context.read_buffer::<DebugCounters>(self.counters, ..);
                    command = *context.read_buffer::<IndirectDispatch>(self.indirect_command, ..);
                    Ok(())
                },
                [
                    (self.counters, HostAccessType::Read),
                    (self.indirect_command, HostAccessType::Read),
                ],
                [],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        if let Err(error) = self.resources.flight(self.flight).wait_idle() {
            self.telemetry_epoch = None;
            self.mark_poisoned();
            return Err(SimulationError::FlightWait(error.to_string()));
        }
        if command.group_count_y != 1
            || command.group_count_z != 1
            || command.group_count_x > self.activity_dimensions.count
        {
            self.telemetry_epoch = None;
            self.mark_poisoned();
            return Err(SimulationError::Execute(format!(
                "invalid indirect command [{}, {}, {}] for {} tiles",
                command.group_count_x,
                command.group_count_y,
                command.group_count_z,
                self.activity_dimensions.count
            )));
        }

        let sample = Telemetry {
            sample_tick: pending.sample_tick,
            effective_schedule: pending.effective_schedule,
            gpu_tick_ticks,
            gpu_tick_ns,
            occupied_cell_count: counters.occupied_cells(),
            scheduled_tile_count: (pending.effective_schedule == SimulationSchedule::Activity)
                .then_some(command.group_count_x),
            total_tile_count: self.activity_dimensions.count,
            stages,
        };
        self.telemetry_epoch = Some(TelemetryEpoch::Ready(sample.clone()));
        Ok(Some(sample))
    }

    /// Waits for the statistics pass and returns the latest compact counters.
    ///
    /// This reads only the dedicated diagnostic buffer; the authoritative grid
    /// remains GPU-owned. Call it at a debug cadence because it waits the flight.
    pub fn debug_counters(&self) -> Result<DebugCounters, SimulationError> {
        self.ensure_usable()?;
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        let mut output = DebugCounters::default();
        // SAFETY: the prior statistics dispatch is idle, the counter allocation
        // is host-visible, this is its only current access, and the complete
        // host read is declared before TaskContext maps it.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |_command_buffer, context| {
                    output = *context.read_buffer::<DebugCounters>(self.counters, ..);
                    Ok(())
                },
                [(self.counters, HostAccessType::Read)],
                [],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        Ok(output)
    }

    /// Waits for the latest compact thermal event and state diagnostics.
    ///
    /// Full ticks report lifecycle events plus final state counts. Edit-only
    /// submissions reset event counts and rescan current state without running
    /// any thermal rule. Like material counters, this explicit debug read waits
    /// the shared flight and never maps the authoritative grid.
    pub fn thermal_diagnostics(&self) -> Result<ThermalDiagnostics, SimulationError> {
        self.ensure_usable()?;
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        let mut output = ThermalDiagnostics::default();
        // SAFETY: all prior lifecycle and diagnostic atomics are idle, the
        // allocation is host-visible, the execution gate excludes other graph
        // access, and the complete typed host read is declared before mapping.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |_command_buffer, context| {
                    output =
                        *context.read_buffer::<ThermalDiagnostics>(self.thermal_diagnostics, ..);
                    Ok(())
                },
                [(self.thermal_diagnostics, HostAccessType::Read)],
                [],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        Ok(output)
    }

    pub(crate) fn render_source(&self) -> SimulationRenderSource {
        SimulationRenderSource {
            resources: self.resources.clone(),
            flight: self.flight,
            execution_gate: self.execution_gate.clone(),
            poisoned: self.poisoned.clone(),
            cells: self.cells,
            air: self.air_a,
            width: self.world.constants.width,
            height: self.world.constants.height,
        }
    }

    fn read_cells_locked(&self) -> Result<Vec<Cell>, SimulationError> {
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        // SAFETY: the caller holds the shared execution gate and the flight is
        // idle. Exact complete copy accesses and compatible usages are declared.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |command_buffer, _context| {
                    // SAFETY: the default region copies the equal-sized complete buffers.
                    command_buffer.copy_buffer(
                        &vulkano_taskgraph::command_buffer::CopyBufferInfo {
                            src_buffer: self.cells,
                            dst_buffer: self.transfer_readback,
                            ..Default::default()
                        },
                    );
                    Ok(())
                },
                [],
                [
                    (self.cells, AccessTypes::COPY_TRANSFER_READ),
                    (self.transfer_readback, AccessTypes::COPY_TRANSFER_WRITE),
                ],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        let mut output = Vec::new();
        // SAFETY: the staged transfer is complete and this complete host read is declared.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |_command_buffer, context| {
                    output = context
                        .read_buffer::<[Cell]>(self.transfer_readback, ..)
                        .to_vec();
                    Ok(())
                },
                [(self.transfer_readback, HostAccessType::Read)],
                [],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        Ok(output)
    }

    fn read_air_locked(&self) -> Result<Vec<AirCell>, SimulationError> {
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        // SAFETY: the caller holds the shared execution gate and the flight is
        // idle. Canonical A and its exact equal-sized staging destination have
        // compatible transfer usages and complete declared accesses.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |command_buffer, _context| {
                    // SAFETY: the default region copies both equal-sized complete buffers.
                    command_buffer.copy_buffer(
                        &vulkano_taskgraph::command_buffer::CopyBufferInfo {
                            src_buffer: self.air_a,
                            dst_buffer: self.air_transfer_readback,
                            ..Default::default()
                        },
                    );
                    Ok(())
                },
                [],
                [
                    (self.air_a, AccessTypes::COPY_TRANSFER_READ),
                    (self.air_transfer_readback, AccessTypes::COPY_TRANSFER_WRITE),
                ],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        let mut output = Vec::new();
        // SAFETY: the canonical-air copy is complete and this complete host
        // read is separately declared before TaskContext maps the staging ID.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |_command_buffer, context| {
                    output = context
                        .read_buffer::<[AirCell]>(self.air_transfer_readback, ..)
                        .to_vec();
                    Ok(())
                },
                [(self.air_transfer_readback, HostAccessType::Read)],
                [],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        Ok(output)
    }

    #[cfg(test)]
    fn read_buffer_for_test<T>(
        &self,
        source: Id<Buffer>,
        element_count: u32,
    ) -> Result<Vec<T>, SimulationError>
    where
        T: vulkano::buffer::BufferContents + Copy,
    {
        let byte_len = u64::from(element_count)
            .checked_mul(size_of::<T>() as u64)
            .ok_or_else(|| SimulationError::Create("test readback byte size overflow".into()))?;
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        let regions = [vulkano_taskgraph::command_buffer::BufferCopy {
            size: byte_len,
            ..Default::default()
        }];
        // SAFETY: test-only source allocations include TRANSFER_SRC, the shared
        // Cell staging allocation is host-visible TRANSFER_DST and at least as
        // large as every proposal, air, mask, or tile payload, and the explicit
        // complete typed byte range is declared and in bounds under the gate.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |command_buffer, _context| {
                    command_buffer.copy_buffer(
                        &vulkano_taskgraph::command_buffer::CopyBufferInfo {
                            src_buffer: source,
                            dst_buffer: self.transfer_readback,
                            regions: &regions,
                            ..Default::default()
                        },
                    );
                    Ok(())
                },
                [],
                [
                    (source, AccessTypes::COPY_TRANSFER_READ),
                    (self.transfer_readback, AccessTypes::COPY_TRANSFER_WRITE),
                ],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        let mut output = Vec::new();
        // SAFETY: the copy is complete, T is a valid BufferContents view of the
        // exact aligned range, and the only complete host read is declared.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |_command_buffer, context| {
                    output = context
                        .read_buffer::<[T]>(self.transfer_readback, ..byte_len)
                        .to_vec();
                    Ok(())
                },
                [(self.transfer_readback, HostAccessType::Read)],
                [],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        Ok(output)
    }

    #[cfg(test)]
    fn readback_phase_eight_scratch_for_test(
        &self,
    ) -> Result<PhaseEightScratchReadback, SimulationError> {
        Ok(PhaseEightScratchReadback {
            proposals: self.read_buffer_for_test(self._proposals, self.cell_count)?,
            air_b: self.read_buffer_for_test(self.air_b, self.air_dimensions.count)?,
            obstruction: self
                .read_buffer_for_test(self.obstruction_mask, self.air_dimensions.count)?,
            base_activity: self
                .read_buffer_for_test(self._activity_base, self.activity_dimensions.count)?,
            scheduled_activity: self
                .read_buffer_for_test(self._activity_scheduled, self.activity_dimensions.count)?,
            compact_tiles: self
                .read_buffer_for_test(self._compact_tiles, self.activity_dimensions.count)?,
        })
    }

    #[cfg(test)]
    fn overwrite_cells_for_test(&self, cells: &[Cell]) -> Result<(), SimulationError> {
        self.ensure_usable()?;
        use vulkano_taskgraph::command_buffer::CopyBufferInfo;

        assert_eq!(cells.len(), self.cell_count as usize);
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        // SAFETY: the flight is idle, the test owns the simulation, both exact
        // physical buffers and complete host/copy accesses are declared, and
        // their Cell layouts and transfer usages match.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |command_buffer, context| {
                    let byte_len = std::mem::size_of_val(cells) as u64;
                    context
                        .write_buffer::<[Cell]>(self.transfer_upload, ..byte_len)
                        .copy_from_slice(cells);
                    // SAFETY: source and destination are the exact declared
                    // equal-sized buffers; the default region copies all cells.
                    command_buffer.copy_buffer(&CopyBufferInfo {
                        src_buffer: self.transfer_upload,
                        dst_buffer: self.cells,
                        ..Default::default()
                    });
                    Ok(())
                },
                [(self.transfer_upload, HostAccessType::Write)],
                [
                    (self.transfer_upload, AccessTypes::COPY_TRANSFER_READ),
                    (self.cells, AccessTypes::COPY_TRANSFER_WRITE),
                ],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))
    }

    #[cfg(test)]
    pub(crate) fn overwrite_air_for_test(&self, air: &[AirCell]) -> Result<(), SimulationError> {
        use vulkano_taskgraph::command_buffer::{CopyBufferInfo, FillBufferInfo};

        self.ensure_usable()?;
        assert_eq!(air.len(), self.air_dimensions.count as usize);
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        // SAFETY: the test owns the idle simulation; the exact complete host
        // upload and both equal-sized copy destinations are declared below.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |command_buffer, context| {
                    let byte_len = std::mem::size_of_val(air) as u64;
                    context
                        .write_buffer::<[AirCell]>(self.air_transfer_upload, ..byte_len)
                        .copy_from_slice(air);
                    // SAFETY: source/destination layouts and complete accesses match.
                    command_buffer.copy_buffer(&CopyBufferInfo {
                        src_buffer: self.air_transfer_upload,
                        dst_buffer: self.air_a,
                        ..Default::default()
                    });
                    command_buffer.copy_buffer(&CopyBufferInfo {
                        src_buffer: self.air_transfer_upload,
                        dst_buffer: self.air_b,
                        ..Default::default()
                    });
                    command_buffer.fill_buffer(&FillBufferInfo {
                        dst_buffer: self.obstruction_mask,
                        ..Default::default()
                    });
                    Ok(())
                },
                [(self.air_transfer_upload, HostAccessType::Write)],
                [
                    (self.air_transfer_upload, AccessTypes::COPY_TRANSFER_READ),
                    (self.air_a, AccessTypes::COPY_TRANSFER_WRITE),
                    (self.air_b, AccessTypes::COPY_TRANSFER_WRITE),
                    (self.obstruction_mask, AccessTypes::COPY_TRANSFER_WRITE),
                ],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))
    }

    #[cfg(test)]
    fn inject_restore_failure_for_test(&mut self, point: RestoreFailureInjection) {
        self.restore_failure_injection = point;
    }

    #[cfg(test)]
    pub(crate) fn inject_post_submission_restore_failure_for_test(&mut self) {
        self.inject_restore_failure_for_test(RestoreFailureInjection::AfterSubmission);
    }

    /// Reads the authoritative cells after waiting idle for differential tests.
    ///
    /// This deliberately compiles a separate declared host-read graph and is
    /// not part of the production frame path.
    #[doc(hidden)]
    #[cfg(test)]
    pub fn readback_for_test(&self) -> Result<Vec<Cell>, SimulationError> {
        self.ensure_usable()?;
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.read_cells_locked()
    }

    /// Reads canonical atmospheric state after waiting idle for differential tests.
    #[doc(hidden)]
    #[cfg(test)]
    pub fn readback_air_for_test(&self) -> Result<Vec<AirCell>, SimulationError> {
        self.ensure_usable()?;
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.read_air_locked()
    }

    fn ensure_usable(&self) -> Result<(), SimulationError> {
        if self.poisoned.load(Ordering::Acquire) {
            Err(SimulationError::Poisoned)
        } else {
            Ok(())
        }
    }

    fn mark_poisoned(&self) {
        self.poisoned.store(true, Ordering::Release);
    }
}

impl Drop for GpuSimulation {
    fn drop(&mut self) {
        // Raw-bound descriptors and pipelines stored in the graph must outlive
        // every submitted command that references them. Keep the owner alive
        // until its single flight is idle; drop cannot report device failure.
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let _ = self.resources.flight(self.flight).wait_idle();
    }
}

fn counters_for_cells(cells: &[Cell]) -> DebugCounters {
    let mut counters = DebugCounters::default();
    for cell in cells {
        if let Some(count) = counters.material_counts.get_mut(cell.material_id as usize) {
            *count = count.saturating_add(1);
        } else {
            counters.invalid_count = counters.invalid_count.saturating_add(1);
        }
    }
    counters
}

fn timestamp_mask(valid_bits: u32) -> Option<u64> {
    match valid_bits {
        1..=63 => Some((1_u64 << valid_bits) - 1),
        64 => Some(u64::MAX),
        _ => None,
    }
}

fn timestamp_delta(start: u64, end: u64, mask: u64) -> u64 {
    end.wrapping_sub(start) & mask
}

fn timestamp_nanoseconds(ticks: u64, period_ns: f32) -> u64 {
    ((ticks as f64) * f64::from(period_ns)).round() as u64
}

fn create_compute_pipeline(
    context: &GpuContext,
    module: &Arc<vulkano::shader::ShaderModule>,
    name: &str,
) -> Result<Arc<ComputePipeline>, SimulationError> {
    let entry = module
        .entry_point(name)
        .ok_or_else(|| SimulationError::Create(format!("missing shader entry point {name}")))?;
    let stage = PipelineShaderStageCreateInfo::new(&entry);
    let layout = PipelineLayout::from_stages(context.device(), slice::from_ref(&stage))
        .map_err(|error| SimulationError::Create(error.to_string()))?;
    ComputePipeline::new(
        context.device(),
        None,
        &ComputePipelineCreateInfo::new(stage, &layout),
    )
    .map_err(|error| SimulationError::Create(error.to_string()))
}

#[derive(Clone, Copy, Debug)]
enum ComputeKind {
    Edits,
    Matter(u32),
    ThermalPair(u32),
    ActivityProbe,
    ActivityHalo,
    ActivityCompact,
    SparseMatter {
        partition: u32,
        command: Id<Buffer>,
        tile_count: u32,
    },
    SparseThermalPair {
        partition: u32,
        command: Id<Buffer>,
        tile_count: u32,
    },
    ThermalEvaluate,
    ThermalCommit,
    CellAmbientCoupling,
    AirSources,
    AirPressure,
    AirVelocity,
    AirTransport,
    Statistics,
    ThermalDiagnostics {
        reset: bool,
    },
}

impl ComputeKind {
    fn stage(self) -> SimulationStage {
        match self {
            Self::Edits => SimulationStage::ApplyEdits,
            Self::Matter(0) | Self::SparseMatter { partition: 0, .. } => SimulationStage::MatterP0,
            Self::Matter(1) | Self::SparseMatter { partition: 1, .. } => SimulationStage::MatterP1,
            Self::Matter(2) | Self::SparseMatter { partition: 2, .. } => SimulationStage::MatterP2,
            Self::Matter(3) | Self::SparseMatter { partition: 3, .. } => SimulationStage::MatterP3,
            Self::ThermalPair(0) | Self::SparseThermalPair { partition: 0, .. } => {
                SimulationStage::HeatH0
            }
            Self::ThermalPair(1) | Self::SparseThermalPair { partition: 1, .. } => {
                SimulationStage::HeatH1
            }
            Self::ThermalPair(2) | Self::SparseThermalPair { partition: 2, .. } => {
                SimulationStage::HeatV0
            }
            Self::ThermalPair(3) | Self::SparseThermalPair { partition: 3, .. } => {
                SimulationStage::HeatV1
            }
            Self::Matter(_)
            | Self::ThermalPair(_)
            | Self::SparseMatter { .. }
            | Self::SparseThermalPair { .. } => {
                unreachable!("graph construction restricts fine colors to 0..4")
            }
            Self::ActivityProbe => SimulationStage::ActivityProbe,
            Self::ActivityHalo => SimulationStage::ActivityHalo,
            Self::ActivityCompact => SimulationStage::ActivityCompact,
            Self::CellAmbientCoupling => SimulationStage::CellAmbientCoupling,
            Self::ThermalEvaluate => SimulationStage::ThermalEvaluate,
            Self::AirSources => SimulationStage::AirSources,
            Self::ThermalCommit => SimulationStage::ThermalCommit,
            Self::AirPressure => SimulationStage::AirPressure,
            Self::AirVelocity => SimulationStage::AirVelocity,
            Self::AirTransport => SimulationStage::AirTransport,
            Self::Statistics => SimulationStage::MaterialStatistics,
            Self::ThermalDiagnostics { .. } => SimulationStage::ThermalDiagnostics,
        }
    }
}

fn stages_for_schedule(schedule: SimulationSchedule) -> &'static [SimulationStage] {
    match schedule {
        SimulationSchedule::Dense => &DENSE_STAGES,
        SimulationSchedule::Activity => &ACTIVITY_STAGES,
    }
}

fn stage_timing_indices(
    schedule: SimulationSchedule,
    stage: SimulationStage,
) -> Option<(u32, u32)> {
    let stages = stages_for_schedule(schedule);
    stages
        .iter()
        .position(|&candidate| candidate == stage)
        .map(|index| (index as u32 + 1, stages.len() as u32 + 1))
}

unsafe fn begin_stage_timing(
    command_buffer: &mut RecordingCommandBuffer<'_>,
    world: &SimulationWorld,
    stage: SimulationStage,
) {
    let (Some(pool), Some(schedule)) = (&world.timestamp_pool, world.timing_schedule) else {
        return;
    };
    let Some((end_query, query_count)) = stage_timing_indices(schedule, stage) else {
        return;
    };
    if end_query == 1 {
        // SAFETY: the private same-device timestamp pool has 23 slots, the
        // schedule uses exactly 19 or 23, and Flight(1) plus the execution gate
        // excludes query reuse, result reads, and destruction. This first task
        // command-resets the full used range before any timestamp write.
        unsafe {
            command_buffer
                .as_raw()
                .reset_query_pool(pool, 0, query_count)
        };
        // SAFETY: slot zero is reset, in range, and written by the retained
        // graphics/compute queue whose family reports timestamp bits.
        unsafe {
            command_buffer
                .as_raw()
                .write_timestamp(pool, 0, PipelineStage::AllCommands)
        };
    }
}

unsafe fn end_stage_timing(
    command_buffer: &mut RecordingCommandBuffer<'_>,
    world: &SimulationWorld,
    stage: SimulationStage,
) {
    let (Some(pool), Some(schedule)) = (&world.timestamp_pool, world.timing_schedule) else {
        return;
    };
    let Some((end_query, query_count)) = stage_timing_indices(schedule, stage) else {
        return;
    };
    debug_assert!(end_query < query_count && query_count <= ACTIVITY_QUERY_COUNT);
    // SAFETY: every graph stage owns one unique reset, in-range boundary slot;
    // the linear edge chain orders the AllCommands writes, and the private pool
    // cannot be read or reset concurrently under the gate and Flight(1).
    unsafe {
        command_buffer
            .as_raw()
            .write_timestamp(pool, end_query, PipelineStage::AllCommands)
    };
}

struct ComputeTask {
    pipeline: Arc<ComputePipeline>,
    descriptor_set: Arc<DescriptorSet>,
    kind: ComputeKind,
    host_buffer: Option<Id<Buffer>>,
}

impl Task for ComputeTask {
    type World = SimulationWorld;

    unsafe fn execute(
        &self,
        command_buffer: &mut RecordingCommandBuffer<'_>,
        context: &mut TaskContext<'_>,
        world: &Self::World,
    ) -> TaskResult {
        let mut constants = world.constants;
        let stage = self.kind.stage();
        // SAFETY: full graphs assign this task's stable stage exactly once;
        // edit-only execution disables timing in `SimulationWorld`.
        unsafe { begin_stage_timing(command_buffer, world, stage) };
        let tile_count = constants
            .width
            .div_ceil(sand_shared::ACTIVITY_TILE_SIZE)
            .checked_mul(constants.height.div_ceil(sand_shared::ACTIVITY_TILE_SIZE))
            .expect("validated activity tile count");
        let groups = match self.kind {
            ComputeKind::Edits => [constants.edit_count.div_ceil(64), 1, 1],
            ComputeKind::Matter(partition) => {
                constants.partition = partition;
                [
                    constants.width.div_ceil(16),
                    constants.height.div_ceil(16),
                    1,
                ]
            }
            ComputeKind::ThermalPair(partition) => {
                constants.partition = partition;
                if partition < 2 {
                    [
                        constants.width.div_ceil(16),
                        constants.height.div_ceil(8),
                        1,
                    ]
                } else {
                    [
                        constants.width.div_ceil(8),
                        constants.height.div_ceil(16),
                        1,
                    ]
                }
            }
            ComputeKind::ActivityProbe
            | ComputeKind::ActivityHalo
            | ComputeKind::ActivityCompact => [tile_count.div_ceil(64), 1, 1],
            ComputeKind::SparseMatter {
                partition,
                tile_count: expected_tile_count,
                ..
            }
            | ComputeKind::SparseThermalPair {
                partition,
                tile_count: expected_tile_count,
                ..
            } => {
                constants.partition = partition;
                debug_assert_eq!(tile_count, expected_tile_count);
                [1, 1, 1]
            }
            ComputeKind::ThermalEvaluate
            | ComputeKind::ThermalCommit
            | ComputeKind::Statistics
            | ComputeKind::ThermalDiagnostics { .. } => {
                [(constants.width * constants.height).div_ceil(64), 1, 1]
            }
            ComputeKind::CellAmbientCoupling
            | ComputeKind::AirSources
            | ComputeKind::AirPressure
            | ComputeKind::AirVelocity
            | ComputeKind::AirTransport => [
                constants.width.div_ceil(32),
                constants.height.div_ceil(32),
                1,
            ],
        };
        if groups[0] == 0 || groups[1] == 0 {
            // SAFETY: even a zero-work task owns and closes its unique boundary.
            unsafe { end_stage_timing(command_buffer, world, stage) };
            return Ok(());
        }
        if matches!(self.kind, ComputeKind::Edits) {
            let byte_len = (world.edits.len() * size_of::<EditCell>()) as u64;
            let mapped = context.write_buffer::<[EditCell]>(self.host_buffer(), ..byte_len);
            mapped.copy_from_slice(&world.edits);
        } else if matches!(self.kind, ComputeKind::Statistics) {
            *context.write_buffer::<DebugCounters>(self.host_buffer(), ..) =
                DebugCounters::default();
        } else if matches!(
            self.kind,
            ComputeKind::ThermalEvaluate | ComputeKind::ThermalDiagnostics { reset: true }
        ) {
            *context.write_buffer::<ThermalDiagnostics>(self.host_buffer(), ..) =
                ThermalDiagnostics::default();
        }
        // SAFETY: the pipeline is a compute pipeline built from this task's
        // shader entry point and all required dynamic state is supplied below.
        unsafe { command_buffer.bind_pipeline_compute(&self.pipeline) };
        // SAFETY: the reflected push-constant range exactly matches the shared
        // repr(C), Pod SimPushConstants ABI used to build this pipeline.
        unsafe { command_buffer.push_constants(self.pipeline.layout(), 0, &constants) };
        // SAFETY: set 0 was allocated from this pipeline's reflected layout;
        // it contains the exact physical buffers declared in the task node and
        // uses no dynamic offsets. TaskGraph owns their synchronization.
        unsafe {
            command_buffer.as_raw().bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.pipeline.layout(),
                0,
                &[self.descriptor_set.as_raw()],
                &[],
            )
        };
        match self.kind {
            ComputeKind::SparseMatter {
                command,
                tile_count: expected_tile_count,
                ..
            }
            | ComputeKind::SparseThermalPair {
                command,
                tile_count: expected_tile_count,
                ..
            } => {
                // SAFETY: `command` is the exact 12-byte same-device buffer in
                // this node's declared INDIRECT_COMMAND_READ access set. It has
                // STORAGE, INDIRECT, and TRANSFER_DST usage at aligned offset
                // zero. The reset -> compact -> consumer edge chain initializes
                // `{x, 1, 1}` and makes it visible, while compaction appends one
                // unique in-range tile per set mask and proves
                // `x <= expected_tile_count <= max groups[0]`. The descriptor's
                // compact prefix therefore contains exactly x valid tiles;
                // shader bounds checks and canonical global origins contain all
                // Cell/A accesses. Pipelines, descriptors, and push constants
                // are reflected from this task's exact sparse entry point.
                debug_assert!(expected_tile_count != 0);
                unsafe { command_buffer.dispatch_indirect(command, 0) };
            }
            _ => {
                // SAFETY: group counts are finite ceil-divisions of validated
                // dimensions and each shader bounds-checks every invocation.
                unsafe { command_buffer.dispatch(groups) };
            }
        }
        // SAFETY: the timestamp follows every command recorded by this stage
        // and uses the unique boundary selected from the active graph order.
        unsafe { end_stage_timing(command_buffer, world, stage) };
        Ok(())
    }
}

struct IndirectResetTask {
    command: Id<Buffer>,
}

impl Task for IndirectResetTask {
    type World = SimulationWorld;

    unsafe fn execute(
        &self,
        command_buffer: &mut RecordingCommandBuffer<'_>,
        _context: &mut TaskContext<'_>,
        world: &Self::World,
    ) -> TaskResult {
        let reset = IndirectDispatch::RESET;
        // SAFETY: the activity graph assigns the reset stage one unique query
        // boundary; edit-only and dense graphs never execute this task.
        unsafe { begin_stage_timing(command_buffer, world, SimulationStage::IndirectReset) };
        // SAFETY: this task executes on the retained compute/transfer-capable
        // same-device queue outside a render pass. `command` is its exact
        // declared TRANSFER_DST allocation; offset zero is four-aligned and the
        // nonzero 12-byte repr(C) update lies in bounds and below Vulkan's
        // 65,536-byte command-update limit.
        unsafe { command_buffer.update_buffer(self.command, 0, &reset) };
        // SAFETY: this closes the reset task after its transfer update.
        unsafe { end_stage_timing(command_buffer, world, SimulationStage::IndirectReset) };
        Ok(())
    }
}

impl ComputeTask {
    fn host_buffer(&self) -> Id<Buffer> {
        // The ID is needed for TaskContext's declared host write. Only edit,
        // reset, and statistics tasks call this helper; descriptors
        // intentionally do not expose their bound resource IDs.
        match self.kind {
            ComputeKind::Edits
            | ComputeKind::Statistics
            | ComputeKind::ThermalEvaluate
            | ComputeKind::ThermalDiagnostics { reset: true } => self
                .host_buffer
                .expect("host-writing task always carries its mapped buffer"),
            ComputeKind::Matter(_)
            | ComputeKind::ThermalPair(_)
            | ComputeKind::ActivityProbe
            | ComputeKind::ActivityHalo
            | ComputeKind::ActivityCompact
            | ComputeKind::SparseMatter { .. }
            | ComputeKind::SparseThermalPair { .. }
            | ComputeKind::ThermalCommit
            | ComputeKind::CellAmbientCoupling
            | ComputeKind::AirSources
            | ComputeKind::AirPressure
            | ComputeKind::AirVelocity
            | ComputeKind::AirTransport
            | ComputeKind::ThermalDiagnostics { reset: false } => {
                unreachable!("non-resetting compute tasks do not map host buffers")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::*;
    use sand_reference::World;
    use sand_shared::MaterialId;

    #[test]
    fn phase_eight_stage_boundaries_and_timestamp_math_are_exact() {
        assert_eq!(DENSE_STAGES.len(), 18);
        assert_eq!(ACTIVITY_STAGES.len(), 22);
        assert_eq!(DENSE_STAGES[0], SimulationStage::ApplyEdits);
        assert_eq!(ACTIVITY_STAGES[1], SimulationStage::ActivityProbe);
        assert_eq!(ACTIVITY_STAGES[4], SimulationStage::ActivityCompact);
        assert_eq!(
            *DENSE_STAGES.last().unwrap(),
            SimulationStage::ThermalDiagnostics
        );
        assert_eq!(
            *ACTIVITY_STAGES.last().unwrap(),
            SimulationStage::ThermalDiagnostics
        );
        for (schedule, stages) in [
            (SimulationSchedule::Dense, DENSE_STAGES.as_slice()),
            (SimulationSchedule::Activity, ACTIVITY_STAGES.as_slice()),
        ] {
            for (index, &stage) in stages.iter().enumerate() {
                assert_eq!(
                    stage_timing_indices(schedule, stage),
                    Some((index as u32 + 1, stages.len() as u32 + 1))
                );
            }
        }

        assert_eq!(timestamp_mask(0), None);
        assert_eq!(timestamp_mask(8), Some(0xff));
        assert_eq!(timestamp_mask(64), Some(u64::MAX));
        assert_eq!(timestamp_mask(65), None);
        assert_eq!(timestamp_delta(250, 3, 0xff), 9);
        assert_eq!(
            timestamp_delta(u64::MAX - 2, 4, u64::MAX),
            7,
            "64-bit wrapping subtraction must not shift by 64"
        );

        let stage_ticks = [1_u64, 2, 3, 5, 8, 13, 21];
        let period = 10.019_f32;
        let rounded_stage_sum = stage_ticks
            .iter()
            .map(|&ticks| timestamp_nanoseconds(ticks, period))
            .sum::<u64>();
        let rounded_full = timestamp_nanoseconds(stage_ticks.iter().sum(), period);
        assert!(rounded_stage_sum.abs_diff(rounded_full) <= stage_ticks.len() as u64);
    }

    #[test]
    fn gpu_matches_independent_scalar_exit_scenarios() {
        if std::env::var_os("SAND_GPU_TESTS").is_none() {
            eprintln!("skipping Vulkan integration test; set SAND_GPU_TESTS=1 to run it");
            return;
        }

        rejects_unsafe_context_and_dispatch_configs();
        counters_cover_every_slot_and_reset();
        gpu_preserves_opaque_cell_payloads();
        snapshot_inspector_and_paused_edits_round_trip();
        phase_six_custom_gpu_acceptance();
        phase_seven_custom_gpu_acceptance();
        phase_eight_activity_gpu_equivalence_and_telemetry();

        for (name, width, height, cells, ticks) in scenarios() {
            let context = GpuContext::headless(super::super::GpuContextConfig {
                validation: true,
                ..Default::default()
            })
            .expect("GPU context");
            let config = SimulationConfig {
                width,
                height,
                seed: 17,
            };
            let mut gpu = GpuSimulation::new(&context, config).expect("GPU simulation");
            let mut activity_gpu =
                GpuSimulation::new_with_schedule(&context, config, SimulationSchedule::Activity)
                    .expect("activity GPU simulation");
            let mut cpu = World::new(width, height).expect("CPU world");
            let initial = EditBatch {
                edits: cells
                    .iter()
                    .enumerate()
                    .map(|(index, &material)| EditCell {
                        index: index as u32,
                        material_id: material as u32,
                        sequence: index as u32,
                        ..Default::default()
                    })
                    .collect(),
            };
            let no_edits = EditBatch::default();
            for (index, material) in cells.iter().copied().enumerate() {
                assert!(cpu.set(
                    index as u32 % width,
                    index as u32 / width,
                    edited_cell(material),
                ));
            }
            for tick in 0..ticks {
                gpu.step(if tick == 0 { &initial } else { &no_edits })
                    .expect("GPU tick");
                activity_gpu
                    .step(if tick == 0 { &initial } else { &no_edits })
                    .expect("activity GPU tick");
                cpu.tick_phase_seven(tick, 17);
                let tick_name = format!("{name} at tick {tick}");
                let gpu_cells = gpu.readback_for_test().expect("per-tick cell readback");
                assert_cells_match(&tick_name, &gpu_cells, cpu.cells());
                let activity_cells = activity_gpu
                    .readback_for_test()
                    .expect("per-tick activity cell readback");
                assert_cells_bits_match(
                    &format!("{tick_name} dense/activity"),
                    &gpu_cells,
                    &activity_cells,
                );
                assert_cells_match(
                    &format!("{tick_name} activity"),
                    &activity_cells,
                    cpu.cells(),
                );
                let gpu_air = gpu
                    .readback_air_for_test()
                    .expect("per-tick canonical-air readback");
                assert_air_matches(&tick_name, &gpu_air, cpu.air_cells());
                let activity_air = activity_gpu
                    .readback_air_for_test()
                    .expect("per-tick activity canonical-air readback");
                assert_air_bits_match(
                    &format!("{tick_name} dense/activity air"),
                    &gpu_air,
                    &activity_air,
                );
                assert_air_matches(
                    &format!("{tick_name} activity air"),
                    &activity_air,
                    cpu.air_cells(),
                );
            }
            let gpu_cells = gpu.readback_for_test().expect("readback");
            assert_cells_match(name, &gpu_cells, cpu.cells());
            assert_counters(
                name,
                gpu.debug_counters().expect("debug counters"),
                cpu.cells(),
            );
            assert_counters(
                &format!("{name} activity"),
                activity_gpu
                    .debug_counters()
                    .expect("activity debug counters"),
                cpu.cells(),
            );
            let thermal_diagnostics = gpu
                .thermal_diagnostics()
                .expect("thermal diagnostics readback");
            assert_current_thermal_counts(name, thermal_diagnostics, cpu.cells());
            let activity_diagnostics = activity_gpu
                .thermal_diagnostics()
                .expect("activity thermal diagnostics readback");
            assert_eq!(activity_diagnostics, thermal_diagnostics);
            if !name.starts_with("phase6 ") {
                assert_conserved(name, &cells, cpu.cells());
            }
            assert_phase_four_semantics(name, width, height, cpu.cells());
            assert_phase_six_semantics(name, &cells, cpu.cells());
        }
    }

    fn phase_eight_activity_gpu_equivalence_and_telemetry() {
        let context = GpuContext::headless(super::super::GpuContextConfig {
            validation: true,
            ..Default::default()
        })
        .expect("Phase 8 activity GPU context");
        for (width, height, seed) in [
            (1_u32, 33_u32, 0xa11c_0001_u32),
            (2, 31, 0xa11c_0002),
            (15, 17, 0xa11c_0003),
            (16, 16, 0xa11c_0004),
            (17, 15, 0xa11c_0005),
            (31, 2, 0xa11c_0006),
            (32, 33, 0xa11c_0007),
            (33, 32, 0xa11c_0008),
            (3, 29, 0xa11c_0009),
            (7, 18, 0xa11c_000a),
            (18, 7, 0xa11c_000b),
            (23, 33, 0xa11c_000c),
            (33, 23, 0xa11c_000d),
            (30, 31, 0xa11c_000e),
            (31, 30, 0xa11c_000f),
            (17, 17, 0xa11c_0010),
        ] {
            let config = SimulationConfig {
                width,
                height,
                seed,
            };
            let mut dense = GpuSimulation::new(&context, config).expect("dense Phase 8 world");
            let mut activity =
                GpuSimulation::new_with_schedule(&context, config, SimulationSchedule::Activity)
                    .expect("activity Phase 8 world");
            assert_eq!(dense.telemetry().unwrap(), None);
            assert_eq!(activity.telemetry().unwrap(), None);

            let cells = (0..width * height)
                .map(|index| {
                    let hash = sand_shared::counter_hash(index ^ seed);
                    let material_id = if hash & 3 == 0 { 0 } else { 1 + hash % 12 };
                    let mut cell = sand_shared::default_cell_for_material_id(material_id);
                    cell.flags_lifetime |= (hash & 0x1fff) << 16;
                    if material_id != MaterialId::Wall as u32 {
                        cell.aux = sand_shared::counter_hash(hash ^ 0x9e37_79b9);
                    }
                    cell
                })
                .collect::<Vec<_>>();
            dense
                .overwrite_cells_for_test(&cells)
                .expect("dense fixture upload");
            activity
                .overwrite_cells_for_test(&cells)
                .expect("activity fixture upload");
            let mut dense_reference = reference_world(width, height, &cells);
            let mut activity_reference = reference_world(width, height, &cells);

            for tick in 0..8 {
                dense.step(&EditBatch::default()).expect("dense tick");
                activity.step(&EditBatch::default()).expect("activity tick");
                dense_reference.tick_phase_seven(tick, seed);
                let plan = activity_reference.tick_phase_eight_activity(tick, seed);
                let name = format!("Phase 8 {width}x{height} seed {seed:#x} tick {tick}");
                assert_cells_match(&name, dense_reference.cells(), activity_reference.cells());
                assert_air_bits_match(
                    &format!("{name} reference air"),
                    dense_reference.air_cells(),
                    activity_reference.air_cells(),
                );
                let dense_cells = dense.readback_for_test().expect("dense Cell readback");
                let activity_cells = activity
                    .readback_for_test()
                    .expect("activity Cell readback");
                assert_cells_bits_match(
                    &format!("{name} dense/activity"),
                    &dense_cells,
                    &activity_cells,
                );
                assert_cells_match(
                    &format!("{name} dense"),
                    &dense_cells,
                    dense_reference.cells(),
                );
                assert_cells_match(
                    &format!("{name} activity"),
                    &activity_cells,
                    activity_reference.cells(),
                );
                assert_air_bits_match(
                    &format!("{name} GPU air"),
                    &dense.readback_air_for_test().expect("dense air readback"),
                    &activity
                        .readback_air_for_test()
                        .expect("activity air readback"),
                );

                let dense_telemetry = dense.telemetry().unwrap().unwrap();
                assert_eq!(dense_telemetry.sample_tick, tick + 1);
                assert_eq!(
                    dense_telemetry.effective_schedule,
                    SimulationSchedule::Dense
                );
                assert_eq!(dense_telemetry.scheduled_tile_count, None);
                let activity_telemetry = activity.telemetry().unwrap().unwrap();
                assert_eq!(activity_telemetry.sample_tick, tick + 1);
                assert_eq!(
                    activity_telemetry.effective_schedule,
                    SimulationSchedule::Activity
                );
                assert_eq!(
                    activity_telemetry.scheduled_tile_count,
                    Some(plan.compact_tiles().len() as u32)
                );
                assert_eq!(
                    activity_telemetry.total_tile_count,
                    plan.tile_width() * plan.tile_height()
                );
                let dense_scratch = dense
                    .readback_phase_eight_scratch_for_test()
                    .expect("dense scratch readback");
                let activity_scratch = activity
                    .readback_phase_eight_scratch_for_test()
                    .expect("activity scratch readback");
                assert_cells_bits_match(
                    &format!("{name} proposals"),
                    &dense_scratch.proposals,
                    &activity_scratch.proposals,
                );
                assert_air_bits_match(
                    &format!("{name} scratch B"),
                    &dense_scratch.air_b,
                    &activity_scratch.air_b,
                );
                assert_eq!(
                    dense_scratch.obstruction, activity_scratch.obstruction,
                    "{name} obstruction scratch"
                );
                assert_eq!(
                    activity_scratch
                        .base_activity
                        .iter()
                        .map(|seed| seed.value)
                        .collect::<Vec<_>>(),
                    plan.base_mask(),
                    "{name} base activity"
                );
                assert_eq!(
                    activity_scratch
                        .scheduled_activity
                        .iter()
                        .map(|mask| mask.value)
                        .collect::<Vec<_>>(),
                    plan.scheduled_mask(),
                    "{name} scheduled activity"
                );
                let compact_count = activity_telemetry.scheduled_tile_count.unwrap() as usize;
                let mut compact_set = activity_scratch.compact_tiles[..compact_count]
                    .iter()
                    .map(|tile| tile.tile_index)
                    .collect::<Vec<_>>();
                compact_set.sort_unstable();
                assert_eq!(compact_set, plan.compact_tiles(), "{name} compact set");
                assert_eq!(
                    dense.debug_counters().unwrap(),
                    activity.debug_counters().unwrap(),
                    "{name} counters"
                );
                assert_eq!(
                    dense.thermal_diagnostics().unwrap(),
                    activity.thermal_diagnostics().unwrap(),
                    "{name} thermal diagnostics"
                );
                if dense_telemetry.gpu_tick_ticks.is_some() {
                    assert_eq!(dense_telemetry.stages.len(), DENSE_STAGES.len());
                    assert_eq!(activity_telemetry.stages.len(), ACTIVITY_STAGES.len());
                } else {
                    assert!(dense_telemetry.stages.is_empty());
                    assert!(activity_telemetry.stages.is_empty());
                }
            }

            activity
                .apply_edits(&EditBatch::default())
                .expect("paused telemetry invalidation");
            assert_eq!(activity.telemetry().unwrap(), None);
            let snapshot = activity.snapshot().expect("activity snapshot");
            activity
                .restore_snapshot(&snapshot)
                .expect("activity restore");
            assert_eq!(activity.telemetry().unwrap(), None);
            activity
                .step(&EditBatch::default())
                .expect("forced dense tick");
            assert_eq!(
                activity.telemetry().unwrap().unwrap().effective_schedule,
                SimulationSchedule::Dense
            );
            activity
                .step(&EditBatch::default())
                .expect("resumed activity tick");
            assert_eq!(
                activity.telemetry().unwrap().unwrap().effective_schedule,
                SimulationSchedule::Activity
            );
        }
    }

    fn phase_six_custom_gpu_acceptance() {
        let context = GpuContext::headless(super::super::GpuContextConfig {
            validation: true,
            ..Default::default()
        })
        .expect("Phase 6 acceptance GPU context");
        custom_liquid_circulation_and_blocking_are_exact(&context);
        custom_conduction_rates_match_reference(&context);
        custom_weighted_energy_is_bounded(&context);
        custom_inclusive_transitions_match_reference(&context);
        custom_odd_and_tiny_payloads_match_reference(&context);
        custom_combustion_is_synchronous(&context);
        custom_fire_extinction_is_bounded(&context);
        custom_mid_burn_snapshot_replays(&context);
        custom_event_diagnostics_are_exact(&context);
    }

    fn phase_seven_custom_gpu_acceptance() {
        let context = GpuContext::headless(super::super::GpuContextConfig {
            validation: true,
            ..Default::default()
        })
        .expect("Phase 7 acceptance GPU context");
        custom_pressure_pulse_is_analytic_and_dissipative(&context);
        custom_walls_block_air_and_preserve_tangential_flow(&context);
        custom_fan_and_fire_drive_air(&context);
        custom_oil_ignition_impulse_is_exact_and_one_shot(&context);
        custom_pressure_shift_thresholds_are_exact(&context);
        custom_odd_partial_and_tiny_air_grids_match_reference(&context);
        custom_mid_convection_snapshot_replays_cells_and_air(&context);
        custom_air_does_not_reintroduce_liquid_transposition(&context);
        custom_restore_failure_boundaries_are_transactional(&context);
        custom_worst_air_mode_is_bounded_for_2048_ticks(&context);
    }

    fn custom_pressure_pulse_is_analytic_and_dissipative(context: &GpuContext) {
        const WIDTH: u32 = 20;
        const HEIGHT: u32 = 20;
        const SEED: u32 = 0x7000_0001;
        let cells = vec![Cell::default(); (WIDTH * HEIGHT) as usize];
        let (mut gpu, mut reference) = custom_world(context, WIDTH, HEIGHT, SEED, &cells);
        let mut initial_air = vec![AirCell::default(); reference.air_cells().len()];
        let center = (2 * reference.air_width() + 2) as usize;
        initial_air[center].pressure = 8.0;
        install_air(&gpu, &mut reference, &initial_air);
        let initial_norm = air_norm(&initial_air);

        step_custom(&mut gpu, &mut reference, 0, SEED, "analytic pressure pulse");
        let after_one = gpu
            .readback_air_for_test()
            .expect("one-tick pressure-pulse air");
        let expected_center = (255.0_f32 / 256.0 * 8.0) * (1.0 - 4.0 / 32.0);
        assert!(
            (after_one[center].pressure - expected_center).abs() <= 1.0e-6,
            "center pressure {} did not match analytic {expected_center}",
            after_one[center].pressure,
        );
        let west = (2 * reference.air_width() + 1) as usize;
        let expected_neighbor = (255.0_f32 / 256.0 * 8.0) / 32.0;
        assert!(
            (after_one[west].pressure - expected_neighbor).abs() <= 1.0e-6,
            "neighbor pressure {} did not match analytic {expected_neighbor}",
            after_one[west].pressure,
        );

        for tick in 1..2_048 {
            gpu.step(&EditBatch::default())
                .expect("long pressure-pulse GPU tick");
            reference.tick_phase_seven(tick, SEED);
            if tick % 256 == 255 || tick == 2_047 {
                assert_gpu_state_matches_reference(
                    &format!("pressure pulse long run tick {tick}"),
                    &gpu,
                    &reference,
                );
            }
        }
        let final_air = gpu
            .readback_air_for_test()
            .expect("long pressure-pulse air");
        assert_air_is_finite_and_bounded("pressure pulse long run", &final_air);
        assert!(
            air_norm(&final_air) < initial_norm * 0.01,
            "open pressure pulse did not dissipate sufficiently: initial {initial_norm}, final {}",
            air_norm(&final_air),
        );
    }

    fn custom_walls_block_air_and_preserve_tangential_flow(context: &GpuContext) {
        const WIDTH: u32 = 28;
        const HEIGHT: u32 = 20;
        const SEED: u32 = 0x7000_0002;
        let mut cells = vec![Cell::default(); (WIDTH * HEIGHT) as usize];
        for y in 0..HEIGHT {
            cells[(y * WIDTH + 12) as usize] = Cell::with_material(MaterialId::Wall);
        }
        let (mut gpu, mut reference) = custom_world(context, WIDTH, HEIGHT, SEED, &cells);
        let mut initial_air = vec![AirCell::default(); reference.air_cells().len()];
        let left = (2 * reference.air_width() + 2) as usize;
        let right = (2 * reference.air_width() + 4) as usize;
        initial_air[left] = AirCell {
            pressure: 8.0,
            velocity_x: 2.0,
            velocity_y: 2.0,
            ambient_temperature: 400.0,
        };
        install_air(&gpu, &mut reference, &initial_air);

        step_custom(
            &mut gpu,
            &mut reference,
            0,
            SEED,
            "sealed wall and tangential channel",
        );
        let after_one = gpu.readback_air_for_test().expect("wall one-tick air");
        assert!(
            after_one[left].velocity_x.abs() < 0.1,
            "the wall did not suppress normal flow: {:?}",
            after_one[left],
        );
        assert!(
            after_one[left].velocity_y.abs() > 0.5
                && after_one[left].velocity_y.abs() > after_one[left].velocity_x.abs(),
            "a wall-normal constraint incorrectly removed tangential flow: {:?}",
            after_one[left],
        );
        assert_air_bits_match(
            "sealed wall first tick",
            &after_one[right..=right],
            &[AirCell::default()],
        );
        for tick in 1..64 {
            step_custom(&mut gpu, &mut reference, tick, SEED, "sealed wall long run");
        }
        let final_air = gpu.readback_air_for_test().expect("wall final air");
        assert_air_bits_match(
            "sealed wall final tick",
            &final_air[right..=right],
            &[AirCell::default()],
        );
    }

    fn custom_fan_and_fire_drive_air(context: &GpuContext) {
        const WIDTH: u32 = 12;
        const HEIGHT: u32 = 12;
        // For the relevant tick-0/tick-1 partitions this seed rejects generic
        // Steam spreading (bytes 237/239/253) while accepting rightward wind
        // advection (byte 0).
        const SEED: u32 = 0x161e;
        let fan = Cell {
            aux: sand_shared::encode_fan_aux(4.0, 0.0),
            ..Cell::with_material(MaterialId::Wall)
        };
        let mut cells = vec![fan; (WIDTH * HEIGHT) as usize];
        let gas_index = (4 * WIDTH + 4) as usize;
        let destination = gas_index + 1;
        cells[gas_index] = matter_payload_cell(MaterialId::Steam, 0x701);
        // A lifetime-one Smoke barrier prevents generic lateral spreading in
        // the spin-up tick, then burns out to create the wind destination.
        cells[destination] = custom_cell(MaterialId::Smoke, 200.0, 1, false, 0x702);
        let (mut gpu, mut reference) = custom_world(context, WIDTH, HEIGHT, SEED, &cells);
        let before_wind = step_custom(&mut gpu, &mut reference, 0, SEED, "fan spin-up");
        assert_eq!(before_wind[gas_index].material(), Some(MaterialId::Steam));
        assert_eq!(before_wind[destination].material(), Some(MaterialId::Empty));
        let center = (reference.air_width() + 1) as usize;
        let first_air = gpu.readback_air_for_test().unwrap()[center];
        let first_velocity = first_air.velocity_x;
        assert!(first_velocity > 0.5, "fan did not create rightward flow");
        let moved = step_custom(
            &mut gpu,
            &mut reference,
            1,
            SEED,
            "fan-biased Steam advection",
        );
        let second_velocity = gpu.readback_air_for_test().unwrap()[center].velocity_x;
        assert!(
            second_velocity > first_velocity && second_velocity < sand_shared::FAN_TARGET_MAX,
            "bounded fan relaxation did not approach its target: {first_velocity} -> {second_velocity}",
        );
        assert_eq!(moved[gas_index].material(), Some(MaterialId::Empty));
        assert_eq!(moved[destination].material(), Some(MaterialId::Steam));
        assert_eq!(moved[destination].aux, 0xa600_0701);

        const PLUME_WIDTH: u32 = 20;
        const PLUME_HEIGHT: u32 = 20;
        let mut plume_cells = vec![Cell::default(); (PLUME_WIDTH * PLUME_HEIGHT) as usize];
        for y in 8..12 {
            for x in 8..12 {
                plume_cells[(y * PLUME_WIDTH + x) as usize] =
                    Cell::with_material(MaterialId::Spark);
            }
        }
        plume_cells[(9 * PLUME_WIDTH + 9) as usize] =
            custom_cell(MaterialId::Fire, 780.0, 40, false, 0x703);
        let (mut plume_gpu, mut plume_reference) =
            custom_world(context, PLUME_WIDTH, PLUME_HEIGHT, SEED, &plume_cells);
        step_custom(
            &mut plume_gpu,
            &mut plume_reference,
            0,
            SEED,
            "Fire-driven plume",
        );
        let plume_center = (2 * plume_reference.air_width() + 2) as usize;
        let plume_air = plume_gpu.readback_air_for_test().unwrap()[plume_center];
        assert!(
            plume_air.ambient_temperature > 0.0,
            "Fire did not heat ambient air: {plume_air:?}",
        );
        assert!(
            plume_air.velocity_y < 0.0,
            "hot ambient air did not accelerate upward: {plume_air:?}",
        );

        let mut cold_cells = vec![Cell::default(); (PLUME_WIDTH * PLUME_HEIGHT) as usize];
        for y in 8..12 {
            for x in 8..12 {
                cold_cells[(y * PLUME_WIDTH + x) as usize] = Cell::with_material(MaterialId::Spark);
            }
        }
        cold_cells[(9 * PLUME_WIDTH + 9) as usize] =
            custom_cell(MaterialId::Metal, -200.0, 0, false, 0x706);
        let (mut cold_gpu, mut cold_reference) =
            custom_world(context, PLUME_WIDTH, PLUME_HEIGHT, SEED, &cold_cells);
        step_custom(
            &mut cold_gpu,
            &mut cold_reference,
            0,
            SEED,
            "cold-patch downdraft",
        );
        let cold_center = (2 * cold_reference.air_width() + 2) as usize;
        let cold_air = cold_gpu.readback_air_for_test().unwrap()[cold_center];
        assert!(
            cold_air.ambient_temperature < 0.0,
            "cold Metal did not cool ambient air: {cold_air:?}",
        );
        assert!(
            cold_air.velocity_y > 0.0,
            "cold ambient air did not accelerate downward: {cold_air:?}",
        );
    }

    fn custom_oil_ignition_impulse_is_exact_and_one_shot(context: &GpuContext) {
        const WIDTH: u32 = 20;
        const HEIGHT: u32 = 20;
        const SEED: u32 = 0x7000_0003;
        let target = (9 * WIDTH + 9) as usize;
        let center_air = 2 * 5 + 2;

        let build = |cell: Cell, ambient_temperature: f32| {
            let mut cells = vec![Cell::default(); (WIDTH * HEIGHT) as usize];
            for y in 8..12 {
                for x in 8..12 {
                    cells[(y * WIDTH + x) as usize] = Cell::with_material(MaterialId::Spark);
                }
            }
            cells[target] = cell;
            let (gpu, mut reference) = custom_world(context, WIDTH, HEIGHT, SEED, &cells);
            let mut air = vec![AirCell::default(); reference.air_cells().len()];
            air[center_air].ambient_temperature = ambient_temperature;
            install_air(&gpu, &mut reference, &air);
            (gpu, reference)
        };

        let (mut oil_gpu, mut oil_reference) =
            build(custom_cell(MaterialId::Oil, 180.0, 0, false, 0x730), 180.0);
        let oil_after = step_custom(
            &mut oil_gpu,
            &mut oil_reference,
            0,
            SEED,
            "one-shot Oil ignition impulse",
        );
        assert_eq!(oil_after[target].material(), Some(MaterialId::Fire));
        assert_eq!(oil_after[target].flags_lifetime & 0xffff, 80);
        let oil_air = oil_gpu.readback_air_for_test().unwrap();
        let split_and_diffuse = (255.0_f32 / 256.0) * (1.0 - 4.0 / 32.0);
        let expected_oil_pressure = (0.5 + 1.0 / 1024.0) * split_and_diffuse;
        assert!(
            (oil_air[center_air].pressure - expected_oil_pressure).abs() <= 1.0e-6,
            "Oil impulse pressure {} did not match analytic {expected_oil_pressure}",
            oil_air[center_air].pressure,
        );

        let (mut life_81_gpu, mut life_81_reference) = build(
            custom_cell(MaterialId::Fire, 780.0, 81, false, 0x731),
            780.0,
        );
        let life_81_after = step_custom(
            &mut life_81_gpu,
            &mut life_81_reference,
            0,
            SEED,
            "non-Oil Fire lifetime-81 control",
        );
        assert_eq!(life_81_after[target].material(), Some(MaterialId::Fire));
        assert_eq!(life_81_after[target].flags_lifetime & 0xffff, 80);
        let control_pressure = life_81_gpu.readback_air_for_test().unwrap()[center_air].pressure;
        let expected_control_pressure = (1.0 / 1024.0) * split_and_diffuse;
        assert!(
            (control_pressure - expected_control_pressure).abs() <= 1.0e-6,
            "lifetime-81 control pressure {control_pressure} did not match {expected_control_pressure}",
        );
        assert!(
            (oil_air[center_air].pressure - control_pressure - 0.5 * split_and_diffuse).abs()
                <= 1.0e-6,
            "Oil contributed more or less than one exact half-unit source impulse",
        );

        let boundary_snapshot = oil_gpu.snapshot().expect("post-ignition snapshot");
        let first_pressure = boundary_snapshot.air_cells()[center_air].pressure;
        let expected_cells = step_custom(
            &mut oil_gpu,
            &mut oil_reference,
            1,
            SEED,
            "post-ignition ordinary source",
        );
        let expected_air = oil_gpu.readback_air_for_test().unwrap();
        assert!(
            expected_air[center_air].pressure < first_pressure,
            "the half-unit Oil impulse replayed after the stable Cell became Fire",
        );

        oil_gpu
            .restore_snapshot(&boundary_snapshot)
            .expect("restore post-ignition snapshot");
        let mut replay_reference = reference_world_with_air(
            WIDTH,
            HEIGHT,
            boundary_snapshot.cells(),
            boundary_snapshot.air_cells(),
        );
        let replay_cells = step_custom(
            &mut oil_gpu,
            &mut replay_reference,
            boundary_snapshot.tick(),
            SEED,
            "post-ignition snapshot-boundary replay",
        );
        assert_eq!(replay_cells, expected_cells);
        assert_air_bits_match(
            "post-ignition snapshot-boundary air replay",
            &oil_gpu.readback_air_for_test().unwrap(),
            &expected_air,
        );
    }

    fn custom_pressure_shift_thresholds_are_exact(context: &GpuContext) {
        const WIDTH: u32 = 12;
        const HEIGHT: u32 = 12;
        const SEED: u32 = 0x7000_0004;
        for (pressure, boiling, condensation) in
            [(-32.0, 16.0, 14.0), (0.0, 80.0, 78.0), (32.0, 144.0, 142.0)]
        {
            for (material, temperature, expected) in [
                (MaterialId::Water, boiling, MaterialId::Steam),
                (MaterialId::Steam, condensation, MaterialId::Water),
            ] {
                let mut cells =
                    vec![Cell::with_material(MaterialId::Spark); (WIDTH * HEIGHT) as usize];
                let target = (5 * WIDTH + 5) as usize;
                cells[target] = custom_cell(material, temperature, 12, false, 0x704);
                let (mut gpu, mut reference) = custom_world(context, WIDTH, HEIGHT, SEED, &cells);
                let mut air = vec![AirCell::default(); reference.air_cells().len()];
                air[(reference.air_width() + 1) as usize] = AirCell {
                    pressure,
                    ambient_temperature: temperature,
                    ..AirCell::default()
                };
                install_air(&gpu, &mut reference, &air);
                let result = step_custom(
                    &mut gpu,
                    &mut reference,
                    0,
                    SEED,
                    "pressure-shifted Water/Steam threshold",
                );
                assert_eq!(
                    result[target].material(),
                    Some(expected),
                    "{material:?} at pressure {pressure} and temperature {temperature} did not become {expected:?}",
                );
            }
        }
    }

    fn custom_odd_partial_and_tiny_air_grids_match_reference(context: &GpuContext) {
        const SEED: u32 = 0x7000_0005;
        for (width, height) in [(1, 1), (3, 5), (5, 5), (13, 10)] {
            let cells = vec![Cell::default(); (width * height) as usize];
            let (mut gpu, mut reference) = custom_world(context, width, height, SEED, &cells);
            assert_eq!(gpu.air_dimensions().width, reference.air_width());
            assert_eq!(gpu.air_dimensions().height, reference.air_height());
            let mut air = vec![AirCell::default(); reference.air_cells().len()];
            for (index, cell) in air.iter_mut().enumerate() {
                let sign = if index & 1 == 0 { 1.0 } else { -1.0 };
                *cell = AirCell {
                    pressure: 2.0 * sign,
                    velocity_x: 0.5 * sign,
                    velocity_y: -0.25 * sign,
                    ambient_temperature: 20.0 * sign,
                };
            }
            install_air(&gpu, &mut reference, &air);
            for tick in 0..8 {
                step_custom(
                    &mut gpu,
                    &mut reference,
                    tick,
                    SEED,
                    "odd/tiny/partial coarse grid",
                );
            }
            let result = gpu.readback_air_for_test().unwrap();
            assert_air_is_finite_and_bounded("odd/tiny/partial coarse grid", &result);
            if reference.air_width() < 3 || reference.air_height() < 3 {
                assert_air_bits_match(
                    "coarse grid without an interior",
                    &result,
                    &vec![AirCell::default(); result.len()],
                );
            }
        }
    }

    fn custom_mid_convection_snapshot_replays_cells_and_air(context: &GpuContext) {
        const WIDTH: u32 = 20;
        const HEIGHT: u32 = 20;
        const SEED: u32 = 0x7000_0006;
        let mut cells = vec![Cell::default(); (WIDTH * HEIGHT) as usize];
        for y in 8..12 {
            for x in 8..12 {
                cells[(y * WIDTH + x) as usize] = Cell::with_material(MaterialId::Spark);
            }
        }
        cells[(9 * WIDTH + 9) as usize] = custom_cell(MaterialId::Fire, 780.0, 80, false, 0x705);
        cells[(10 * WIDTH + 10) as usize] = Cell {
            aux: sand_shared::encode_fan_aux(2.0, -0.5),
            ..Cell::with_material(MaterialId::Wall)
        };
        let (mut gpu, mut reference) = custom_world(context, WIDTH, HEIGHT, SEED, &cells);
        let mut air = vec![AirCell::default(); reference.air_cells().len()];
        air[(2 * reference.air_width() + 2) as usize] = AirCell {
            pressure: 2.0,
            velocity_x: 0.5,
            velocity_y: -0.25,
            ambient_temperature: 80.0,
        };
        install_air(&gpu, &mut reference, &air);
        for tick in 0..8 {
            step_custom(
                &mut gpu,
                &mut reference,
                tick,
                SEED,
                "mid-convection prefix",
            );
        }
        let snapshot = gpu.snapshot().expect("mid-convection snapshot");
        assert_eq!(snapshot.tick(), 8);
        assert!(air_norm(snapshot.air_cells()) > 0.0);

        let mut first_run = Vec::new();
        for tick in 8..24 {
            let cells = step_custom(
                &mut gpu,
                &mut reference,
                tick,
                SEED,
                "mid-convection first run",
            );
            let air = gpu.readback_air_for_test().unwrap();
            first_run.push((cells, air));
        }

        gpu.restore_snapshot(&snapshot)
            .expect("restore mid-convection snapshot");
        assert_eq!(gpu.tick_count(), snapshot.tick());
        assert_air_bits_match(
            "mid-convection restored canonical air",
            &gpu.readback_air_for_test().unwrap(),
            snapshot.air_cells(),
        );
        let mut replay_reference =
            reference_world_with_air(WIDTH, HEIGHT, snapshot.cells(), snapshot.air_cells());
        for (offset, (expected_cells, expected_air)) in first_run.iter().enumerate() {
            let tick = snapshot.tick() + offset as u32;
            let replay_cells = step_custom(
                &mut gpu,
                &mut replay_reference,
                tick,
                SEED,
                "mid-convection replay",
            );
            assert_eq!(
                &replay_cells, expected_cells,
                "cell replay diverged at tick {tick}",
            );
            assert_air_bits_match(
                &format!("air replay tick {tick}"),
                &gpu.readback_air_for_test().unwrap(),
                expected_air,
            );
        }
    }

    fn custom_air_does_not_reintroduce_liquid_transposition(context: &GpuContext) {
        const SEED: u32 = 0x7000_0007;
        let wall = matter_payload_cell(MaterialId::Wall, 0x710);
        for (name, upper, lower, velocity_y) in [
            (
                "windy inverted liquid shaft",
                matter_payload_cell(MaterialId::Water, 0x711),
                matter_payload_cell(MaterialId::Oil, 0x712),
                4.0,
            ),
            (
                "windy stable liquid shaft",
                matter_payload_cell(MaterialId::Oil, 0x713),
                matter_payload_cell(MaterialId::Water, 0x714),
                -4.0,
            ),
        ] {
            let mut cells = vec![wall; 9];
            cells[0] = upper;
            cells[3] = lower;
            let (mut gpu, mut reference) = custom_world(context, 3, 3, SEED, &cells);
            install_air(
                &gpu,
                &mut reference,
                &[AirCell {
                    velocity_x: 4.0,
                    velocity_y,
                    ..AirCell::default()
                }],
            );
            let result = step_custom(&mut gpu, &mut reference, 0, SEED, name);
            assert_eq!(
                result, cells,
                "air must not directly exchange two Liquids in a sealed shaft",
            );
        }
    }

    fn custom_restore_failure_boundaries_are_transactional(context: &GpuContext) {
        const WIDTH: u32 = 12;
        const HEIGHT: u32 = 12;
        const SEED: u32 = 0x7000_0009;
        let build_current = || {
            let mut simulation = GpuSimulation::new(
                context,
                SimulationConfig {
                    width: WIDTH,
                    height: HEIGHT,
                    seed: SEED,
                },
            )
            .expect("restore-failure simulation");
            let mut cells = vec![Cell::with_material(MaterialId::Spark); (WIDTH * HEIGHT) as usize];
            cells[(5 * WIDTH + 5) as usize] =
                custom_cell(MaterialId::Fire, 780.0, 40, false, 0x720);
            simulation
                .overwrite_cells_for_test(&cells)
                .expect("restore-failure cell fixture");
            let mut air = vec![AirCell::default(); 9];
            air[4] = AirCell {
                pressure: 2.0,
                velocity_x: 0.5,
                velocity_y: -0.25,
                ambient_temperature: 80.0,
            };
            simulation
                .overwrite_air_for_test(&air)
                .expect("restore-failure air fixture");
            simulation
                .step(&EditBatch::default())
                .expect("restore-failure fixture tick");
            simulation
        };
        let candidate = Snapshot::new_with_air(
            WIDTH,
            HEIGHT,
            0xdead_beef,
            99,
            vec![Cell::default(); (WIDTH * HEIGHT) as usize],
            vec![AirCell::default(); 9],
        )
        .expect("restore-failure candidate snapshot");

        let mut pre_submission = build_current();
        let before = pre_submission.snapshot().expect("pre-failure snapshot");
        let before_counters = pre_submission.debug_counters().unwrap();
        let before_diagnostics = pre_submission.thermal_diagnostics().unwrap();
        let before_telemetry = pre_submission.telemetry().unwrap();
        let before_tick = pre_submission.tick_count();
        pre_submission.inject_restore_failure_for_test(RestoreFailureInjection::BeforeSubmission);
        assert!(matches!(
            pre_submission.restore_snapshot(&candidate),
            Err(SimulationError::Execute(_))
        ));
        assert_eq!(pre_submission.tick_count(), before_tick);
        assert_eq!(pre_submission.snapshot().unwrap(), before);
        assert_eq!(pre_submission.debug_counters().unwrap(), before_counters);
        assert_eq!(
            pre_submission.thermal_diagnostics().unwrap(),
            before_diagnostics,
        );
        assert_eq!(pre_submission.telemetry().unwrap(), before_telemetry);
        assert!(
            !pre_submission
                .render_source()
                .poisoned
                .load(std::sync::atomic::Ordering::Acquire),
            "a pre-submission failure must leave the simulation usable",
        );

        let mut post_submission = build_current();
        let old_tick = post_submission.tick_count();
        post_submission.inject_restore_failure_for_test(RestoreFailureInjection::AfterSubmission);
        assert!(matches!(
            post_submission.restore_snapshot(&candidate),
            Err(SimulationError::Execute(_))
        ));
        assert_eq!(
            post_submission.tick_count(),
            old_tick,
            "a submitted restore failure must not publish the candidate tick",
        );
        assert!(
            post_submission
                .render_source()
                .poisoned
                .load(std::sync::atomic::Ordering::Acquire),
            "rendering must observe the shared poisoned state",
        );
        assert!(matches!(
            post_submission.snapshot(),
            Err(SimulationError::Poisoned)
        ));
        assert!(matches!(
            post_submission.inspect_state(0),
            Err(SimulationError::Poisoned)
        ));
        assert!(matches!(
            post_submission.step(&EditBatch::default()),
            Err(SimulationError::Poisoned)
        ));
        assert!(matches!(
            post_submission.apply_edits(&EditBatch::default()),
            Err(SimulationError::Poisoned)
        ));
        assert!(matches!(
            post_submission.debug_counters(),
            Err(SimulationError::Poisoned)
        ));
        assert!(matches!(
            post_submission.thermal_diagnostics(),
            Err(SimulationError::Poisoned)
        ));
        assert!(matches!(
            post_submission.telemetry(),
            Err(SimulationError::Poisoned)
        ));
    }

    fn custom_worst_air_mode_is_bounded_for_2048_ticks(context: &GpuContext) {
        const WIDTH: u32 = 20;
        const HEIGHT: u32 = 20;
        const SEED: u32 = 0x7000_0008;
        let cells = vec![Cell::default(); (WIDTH * HEIGHT) as usize];
        let (mut gpu, mut reference) = custom_world(context, WIDTH, HEIGHT, SEED, &cells);
        let mut air = vec![AirCell::default(); reference.air_cells().len()];
        for y in 1..reference.air_height() - 1 {
            for x in 1..reference.air_width() - 1 {
                let sign = if (x + y) & 1 == 0 { 1.0 } else { -1.0 };
                air[(y * reference.air_width() + x) as usize] = AirCell {
                    pressure: 16.0 * sign,
                    velocity_x: 2.0 * sign,
                    velocity_y: -2.0 * sign,
                    ambient_temperature: 100.0 * sign,
                };
            }
        }
        let initial_norm = air_norm(&air);
        install_air(&gpu, &mut reference, &air);
        for tick in 0..2_048 {
            gpu.step(&EditBatch::default())
                .expect("worst-mode GPU tick");
            reference.tick_phase_seven(tick, SEED);
            if tick < 8 || tick % 256 == 255 || tick == 2_047 {
                assert_gpu_state_matches_reference(
                    &format!("worst air mode tick {tick}"),
                    &gpu,
                    &reference,
                );
                assert_air_is_finite_and_bounded(
                    "worst air mode",
                    &gpu.readback_air_for_test().unwrap(),
                );
            }
        }
        let final_air = gpu.readback_air_for_test().unwrap();
        assert!(
            air_norm(&final_air) < initial_norm,
            "worst air mode failed to decay: initial {initial_norm}, final {}",
            air_norm(&final_air),
        );
    }

    fn custom_liquid_circulation_and_blocking_are_exact(context: &GpuContext) {
        const SEED: u32 = 0x6000_0009;
        let wall = |tag| matter_payload_cell(MaterialId::Wall, tag);
        let isolated = |block: [Cell; 4]| {
            let mut cells = (0..9).map(|index| wall(100 + index)).collect::<Vec<_>>();
            cells[0] = block[0];
            cells[1] = block[1];
            cells[3] = block[2];
            cells[4] = block[3];
            cells
        };

        let dense = matter_payload_cell(MaterialId::Water, 1);
        let surface = matter_payload_cell(MaterialId::Empty, 2);
        let direct = matter_payload_cell(MaterialId::Oil, 3);
        let reservoir = matter_payload_cell(MaterialId::Oil, 4);
        let circulation = isolated([dense, surface, direct, reservoir]);
        let mut expected = circulation.clone();
        expected[0] = surface;
        expected[1] = reservoir;
        expected[3] = dense;
        expected[4] = direct;
        let (mut gpu, mut reference) = custom_world(context, 3, 3, SEED, &circulation);
        let result = step_custom(
            &mut gpu,
            &mut reference,
            0,
            SEED,
            "exact GPU liquid circulation",
        );
        assert_eq!(result, expected);
        drop(gpu);

        for (name, block) in [
            (
                "sealed GPU liquid shaft",
                [
                    matter_payload_cell(MaterialId::Water, 11),
                    wall(12),
                    matter_payload_cell(MaterialId::Oil, 13),
                    wall(14),
                ],
            ),
            (
                "partial GPU liquid interface",
                [
                    matter_payload_cell(MaterialId::Water, 21),
                    wall(22),
                    matter_payload_cell(MaterialId::Oil, 23),
                    matter_payload_cell(MaterialId::Oil, 24),
                ],
            ),
        ] {
            let cells = isolated(block);
            let (mut gpu, mut reference) = custom_world(context, 3, 3, SEED, &cells);
            let result = step_custom(&mut gpu, &mut reference, 0, SEED, name);
            assert_eq!(result, cells, "{name} must not transpose two liquids");
        }
    }

    fn custom_conduction_rates_match_reference(context: &GpuContext) {
        const WIDTH: u32 = 5;
        const HEIGHT: u32 = 5;
        const SEED: u32 = 0x6000_0001;
        let mut cells = vec![Cell::default(); (WIDTH * HEIGHT) as usize];
        for (row, material) in [MaterialId::Metal, MaterialId::Stone, MaterialId::Wood]
            .into_iter()
            .enumerate()
        {
            let y = row * 2;
            for x in 0..WIDTH as usize {
                cells[y * WIDTH as usize + x] = custom_cell(material, 0.0, 0, false, x as u32);
            }
            cells[y * WIDTH as usize + 2].temperature = 100.0;
        }
        let (mut gpu, mut reference) = custom_world(context, WIDTH, HEIGHT, SEED, &cells);
        let result = step_custom(&mut gpu, &mut reference, 0, SEED, "conduction rates");
        let spread = |row: usize| {
            (0..WIDTH as usize)
                .filter(|&x| x != 2)
                .map(|x| result[row * WIDTH as usize + x].temperature.abs())
                .sum::<f32>()
        };
        let metal = spread(0);
        let stone = spread(2);
        let wood = spread(4);
        assert!(
            metal > stone && metal > wood,
            "Metal must spread heat faster than Stone and Wood: {metal}, {stone}, {wood}"
        );
    }

    fn custom_weighted_energy_is_bounded(context: &GpuContext) {
        const WIDTH: u32 = 12;
        const HEIGHT: u32 = 12;
        const SEED: u32 = 0x6000_0008;
        const CAPACITY: f64 = 2.0;
        let mut cells = vec![Cell::with_material(MaterialId::Spark); (WIDTH * HEIGHT) as usize];
        let first = (4 * WIDTH + 4) as usize;
        let second = first + 1;
        cells[first] = custom_cell(MaterialId::Lava, 1_000.0, 0, false, 1);
        cells[second] = custom_cell(MaterialId::Lava, 1_200.0, 0, false, 2);
        let energy_before = CAPACITY * f64::from(cells[first].temperature)
            + CAPACITY * f64::from(cells[second].temperature);
        let absolute_before = CAPACITY * f64::from(cells[first].temperature.abs())
            + CAPACITY * f64::from(cells[second].temperature.abs());
        let (mut gpu, mut reference) = custom_world(context, WIDTH, HEIGHT, SEED, &cells);
        let mut air = vec![AirCell::default(); reference.air_cells().len()];
        air[(reference.air_width() + 1) as usize].ambient_temperature = 1_100.0;
        install_air(&gpu, &mut reference, &air);
        let result = step_custom(&mut gpu, &mut reference, 0, SEED, "weighted thermal energy");
        // The two equal-capacity Lava cells are isolated by inert Spark. Their
        // ambient starts at their weighted mean, so pair conduction plus the
        // bidirectional air exchange has zero aggregate transfer.
        assert_eq!(result[first].material(), Some(MaterialId::Lava));
        assert_eq!(result[second].material(), Some(MaterialId::Lava));
        let energy_after = CAPACITY * f64::from(result[first].temperature)
            + CAPACITY * f64::from(result[second].temperature);
        let bound = 16.0 * f64::from(f32::EPSILON) * absolute_before.max(1.0);
        assert!(
            (energy_after - energy_before).abs() <= bound,
            "weighted heat error {} exceeds analytic bound {bound}",
            (energy_after - energy_before).abs()
        );
    }

    fn custom_inclusive_transitions_match_reference(context: &GpuContext) {
        const WIDTH: u32 = 12;
        const HEIGHT: u32 = 12;
        const SEED: u32 = 0x6000_0002;
        let cases = [
            (MaterialId::Water, -20.0, MaterialId::Ice),
            (MaterialId::Ice, -18.0, MaterialId::Water),
            (MaterialId::Water, 80.0, MaterialId::Steam),
            (MaterialId::Steam, 78.0, MaterialId::Water),
            (MaterialId::Stone, 1_080.0, MaterialId::Lava),
            (MaterialId::Lava, 880.0, MaterialId::Stone),
        ];
        for (case_index, &(material, temperature, expected)) in cases.iter().enumerate() {
            let mut cells = vec![Cell::with_material(MaterialId::Spark); (WIDTH * HEIGHT) as usize];
            let target = (5 * WIDTH + 5) as usize;
            cells[target] = custom_cell(material, temperature, 0, false, case_index as u32);
            let (mut gpu, mut reference) = custom_world(context, WIDTH, HEIGHT, SEED, &cells);
            let mut air = vec![AirCell::default(); reference.air_cells().len()];
            air[(reference.air_width() + 1) as usize].ambient_temperature = temperature;
            install_air(&gpu, &mut reference, &air);
            let result = step_custom(
                &mut gpu,
                &mut reference,
                0,
                SEED,
                "inclusive phase thresholds",
            );
            assert_eq!(
                result[target].material(),
                Some(expected),
                "inclusive transition failed for {material:?} at {temperature}",
            );
        }
    }

    fn custom_odd_and_tiny_payloads_match_reference(context: &GpuContext) {
        const WIDTH: u32 = 3;
        const HEIGHT: u32 = 5;
        const SEED: u32 = 0x6000_0003;
        let materials = [
            MaterialId::Wall,
            MaterialId::Sand,
            MaterialId::Water,
            MaterialId::Oil,
            MaterialId::Smoke,
            MaterialId::Steam,
            MaterialId::Fire,
            MaterialId::Wood,
            MaterialId::Ice,
            MaterialId::Lava,
            MaterialId::Metal,
            MaterialId::Stone,
            MaterialId::Spark,
            MaterialId::Sand,
            MaterialId::Water,
        ];
        let mut cells = Vec::with_capacity(materials.len());
        for (index, material) in materials.into_iter().enumerate() {
            let (temperature, lifetime) = match material {
                MaterialId::Smoke => (200.0, 12),
                MaterialId::Steam => (100.0, 0),
                MaterialId::Fire => (780.0, 12),
                MaterialId::Ice => (-40.0, 0),
                MaterialId::Lava => (1_180.0, 0),
                _ => (index as f32 - 7.0, 0),
            };
            cells.push(custom_cell(
                material,
                temperature,
                lifetime,
                false,
                index as u32 + 1,
            ));
        }
        cells[12] = Cell {
            material_id: MaterialId::Spark as u32,
            flags_lifetime: 0x0123_0042,
            temperature: 123.0,
            aux: 0x5a00_0012,
        };
        cells[14] = Cell {
            material_id: u32::MAX,
            flags_lifetime: 0x0456_0024,
            temperature: -77.0,
            aux: 0x5a00_0014,
        };
        let inert_before = [cells[12], cells[14]];
        let mut opaque_before: Vec<_> = cells.iter().map(opaque_payload_bits).collect();
        opaque_before.sort_unstable();
        let (mut gpu, mut reference) = custom_world(context, WIDTH, HEIGHT, SEED, &cells);
        let mut result = Vec::new();
        for tick in 0..4 {
            result = step_custom(
                &mut gpu,
                &mut reference,
                tick,
                SEED,
                "odd mixed opaque payload",
            );
        }
        let mut opaque_after: Vec<_> = result.iter().map(opaque_payload_bits).collect();
        opaque_after.sort_unstable();
        assert_eq!(
            opaque_after, opaque_before,
            "odd-grid motion and thermal transitions must preserve opaque payloads"
        );
        assert_eq!(result[12], inert_before[0], "Spark must remain inert");
        assert_eq!(result[14], inert_before[1], "invalid IDs must remain inert");

        let tiny = [custom_cell(MaterialId::Water, -20.0, 0, false, 0x321)];
        let (mut gpu, mut reference) = custom_world(context, 1, 1, SEED, &tiny);
        install_air(
            &gpu,
            &mut reference,
            &[AirCell {
                ambient_temperature: -20.0,
                ..AirCell::default()
            }],
        );
        let result = step_custom(&mut gpu, &mut reference, 0, SEED, "tiny threshold world");
        assert_eq!(result[0].material(), Some(MaterialId::Ice));
        assert_eq!(result[0].aux, tiny[0].aux);
        assert_eq!(
            result[0].flags_lifetime & 0x1fff_0000,
            tiny[0].flags_lifetime & 0x1fff_0000
        );
    }

    fn custom_combustion_is_synchronous(context: &GpuContext) {
        const SEED: u32 = 0x6000_0004;
        let cells = [
            custom_cell(MaterialId::Fire, 780.0, 10, false, 1),
            custom_cell(MaterialId::Wood, 100.0, 0, false, 2),
            custom_cell(MaterialId::Wood, 100.0, 0, false, 3),
        ];
        let (mut gpu, mut reference) = custom_world(context, 3, 1, SEED, &cells);
        let result = step_custom(&mut gpu, &mut reference, 0, SEED, "synchronous combustion");
        const BURNING: u32 = 1 << 30;
        assert_eq!(result[1].material(), Some(MaterialId::Wood));
        assert_ne!(
            result[1].flags_lifetime & BURNING,
            0,
            "Fire must ignite the directly adjacent preheated Wood"
        );
        assert_eq!(result[2].material(), Some(MaterialId::Wood));
        assert_eq!(
            result[2].flags_lifetime & BURNING,
            0,
            "newly ignited Wood must not ignite a second cell in the same tick"
        );
    }

    fn custom_fire_extinction_is_bounded(context: &GpuContext) {
        const SEED: u32 = 0x6000_0005;
        let cells = [custom_cell(MaterialId::Fire, 780.0, 2, false, 1)];
        let (mut gpu, mut reference) = custom_world(context, 1, 1, SEED, &cells);
        for tick in 0..122 {
            let result = step_custom(
                &mut gpu,
                &mut reference,
                tick,
                SEED,
                "bounded Fire extinction",
            );
            match tick {
                0 => assert_eq!(result[0].material(), Some(MaterialId::Fire)),
                1 => assert_eq!(result[0].material(), Some(MaterialId::Smoke)),
                121 => assert_eq!(result[0], Cell::default()),
                _ => {}
            }
        }
        let diagnostics = gpu.thermal_diagnostics().expect("extinction diagnostics");
        assert_eq!(diagnostics.burnouts, 1);
        assert_eq!(diagnostics.burning_cells, 0);
        assert_eq!(
            gpu.debug_counters()
                .unwrap()
                .material_count(MaterialId::Empty),
            1
        );
    }

    fn custom_mid_burn_snapshot_replays(context: &GpuContext) {
        const WIDTH: u32 = 3;
        const HEIGHT: u32 = 3;
        const SEED: u32 = 0x6000_0006;
        let mut cells = vec![custom_cell(MaterialId::Wall, 0.0, 0, false, 1); 9];
        cells[4] = custom_cell(MaterialId::Wood, 700.0, 4, true, 0x222);
        let (mut gpu, mut reference) = custom_world(context, WIDTH, HEIGHT, SEED, &cells);
        for tick in 0..2 {
            step_custom(&mut gpu, &mut reference, tick, SEED, "mid-burn prefix");
        }
        let snapshot = gpu.snapshot().expect("mid-burn snapshot");
        assert_eq!(snapshot.tick(), 2);
        assert_eq!(snapshot.cells()[4].material(), Some(MaterialId::Wood));
        assert_eq!(snapshot.cells()[4].flags_lifetime & 0xffff, 2);
        assert_ne!(snapshot.cells()[4].flags_lifetime & (1 << 30), 0);
        let mut first_run = Vec::new();
        for tick in 2..8 {
            first_run.push(step_custom(
                &mut gpu,
                &mut reference,
                tick,
                SEED,
                "mid-burn first run",
            ));
        }

        gpu.restore_snapshot(&snapshot)
            .expect("restore mid-burn snapshot");
        assert_eq!(gpu.tick_count(), 2);
        assert_air_bits_match(
            "mid-burn restored air",
            &gpu.readback_air_for_test().expect("mid-burn restored air"),
            snapshot.air_cells(),
        );
        assert_eq!(
            gpu.thermal_diagnostics().unwrap(),
            ThermalDiagnostics::default()
        );
        let mut replay_reference =
            reference_world_with_air(WIDTH, HEIGHT, snapshot.cells(), snapshot.air_cells());
        for (offset, expected) in first_run.iter().enumerate() {
            let tick = snapshot.tick() + offset as u32;
            let replay = step_custom(
                &mut gpu,
                &mut replay_reference,
                tick,
                SEED,
                "mid-burn replay",
            );
            assert_eq!(
                &replay, expected,
                "same-device replay must be bit-exact at tick {tick}"
            );
        }
    }

    fn custom_event_diagnostics_are_exact(context: &GpuContext) {
        const WIDTH: u32 = 9;
        const SEED: u32 = 0x6000_0007;
        let mut cells = vec![Cell::default(); WIDTH as usize];
        cells[0] = custom_cell(MaterialId::Metal, 3_000.0, 0, false, 1);
        cells[2] = custom_cell(MaterialId::Water, 80.0, 0, false, 2);
        cells[4] = custom_cell(MaterialId::Oil, 180.0, 0, false, 3);
        cells[6] = custom_cell(MaterialId::Fire, 619.0, 10, false, 4);
        cells[8] = custom_cell(MaterialId::Smoke, 200.0, 1, false, 5);
        let (mut gpu, mut reference) = custom_world(context, WIDTH, 1, SEED, &cells);
        install_air(
            &gpu,
            &mut reference,
            &[
                AirCell {
                    ambient_temperature: 80.0,
                    ..AirCell::default()
                },
                AirCell {
                    ambient_temperature: 180.0,
                    ..AirCell::default()
                },
                AirCell {
                    ambient_temperature: 200.0,
                    ..AirCell::default()
                },
            ],
        );
        let result = step_custom(&mut gpu, &mut reference, 0, SEED, "exact event diagnostics");
        let expected = ThermalDiagnostics {
            repaired_or_clamped: 1,
            phase_transitions: 1,
            ignitions: 1,
            extinguishments: 1,
            burnouts: 1,
            burning_cells: 1,
            hot_cells: 3,
            cold_cells: 0,
        };
        assert_eq!(gpu.thermal_diagnostics().unwrap(), expected);
        assert_current_thermal_counts("exact event diagnostics", expected, &result);
        assert_counters(
            "exact event diagnostics",
            gpu.debug_counters().unwrap(),
            &result,
        );

        gpu.apply_edits(&EditBatch::default())
            .expect("edit-only diagnostic reset");
        let current = ThermalDiagnostics {
            repaired_or_clamped: 0,
            phase_transitions: 0,
            ignitions: 0,
            extinguishments: 0,
            burnouts: 0,
            burning_cells: 1,
            hot_cells: 3,
            cold_cells: 0,
        };
        assert_eq!(gpu.tick_count(), 1);
        assert_eq!(gpu.thermal_diagnostics().unwrap(), current);
        assert_eq!(gpu.readback_for_test().unwrap(), result);
    }

    fn custom_world(
        context: &GpuContext,
        width: u32,
        height: u32,
        seed: u32,
        cells: &[Cell],
    ) -> (GpuSimulation, World) {
        assert_eq!(cells.len(), (width * height) as usize);
        let mut gpu = GpuSimulation::new(
            context,
            SimulationConfig {
                width,
                height,
                seed,
            },
        )
        .expect("custom GPU simulation");
        gpu.set_schedule(SimulationSchedule::Activity)
            .expect("custom world activity schedule");
        gpu.overwrite_cells_for_test(cells)
            .expect("custom GPU upload");
        let reference = reference_world(width, height, cells);
        (gpu, reference)
    }

    fn reference_world(width: u32, height: u32, cells: &[Cell]) -> World {
        let mut reference = World::new(width, height).expect("custom reference world");
        for (index, &cell) in cells.iter().enumerate() {
            assert!(reference.set(index as u32 % width, index as u32 / width, cell));
        }
        reference
    }

    fn install_air(gpu: &GpuSimulation, reference: &mut World, air: &[AirCell]) {
        assert_eq!(
            air.len(),
            (reference.air_width() * reference.air_height()) as usize
        );
        gpu.overwrite_air_for_test(air)
            .expect("custom GPU air upload");
        for y in 0..reference.air_height() {
            for x in 0..reference.air_width() {
                let index = (y * reference.air_width() + x) as usize;
                assert!(reference.set_air(x, y, air[index]));
            }
        }
    }

    fn reference_world_with_air(width: u32, height: u32, cells: &[Cell], air: &[AirCell]) -> World {
        let mut reference = reference_world(width, height, cells);
        assert_eq!(air.len(), reference.air_cells().len());
        for y in 0..reference.air_height() {
            for x in 0..reference.air_width() {
                assert!(reference.set_air(x, y, air[(y * reference.air_width() + x) as usize],));
            }
        }
        reference
    }

    fn step_custom(
        gpu: &mut GpuSimulation,
        reference: &mut World,
        tick: u32,
        seed: u32,
        name: &str,
    ) -> Vec<Cell> {
        assert_eq!(gpu.tick_count(), tick, "unexpected GPU tick for {name}");
        gpu.step(&EditBatch::default()).expect("custom GPU tick");
        reference.tick_phase_seven(tick, seed);
        let cells = gpu.readback_for_test().expect("custom GPU readback");
        assert_cells_match(&format!("{name} tick {tick}"), &cells, reference.cells());
        let air = gpu
            .readback_air_for_test()
            .expect("custom GPU canonical-air readback");
        assert_air_matches(
            &format!("{name} air tick {tick}"),
            &air,
            reference.air_cells(),
        );
        cells
    }

    fn custom_cell(
        material: MaterialId,
        temperature: f32,
        lifetime: u32,
        burning: bool,
        tag: u32,
    ) -> Cell {
        const THERMAL_INITIALIZED: u32 = 1 << 31;
        const THERMAL_BURNING: u32 = 1 << 30;
        let generic = (tag & 0x1fff) << 16;
        Cell {
            material_id: material as u32,
            flags_lifetime: generic
                | THERMAL_INITIALIZED
                | if burning { THERMAL_BURNING } else { 0 }
                | (lifetime & 0xffff),
            temperature,
            aux: 0xa500_0000 | tag,
        }
    }

    fn matter_payload_cell(material: MaterialId, tag: u32) -> Cell {
        Cell {
            material_id: material as u32,
            flags_lifetime: (tag & 0x1fff) << 16,
            temperature: 0.0,
            aux: 0xa600_0000 | tag,
        }
    }

    fn rejects_unsafe_context_and_dispatch_configs() {
        let multi_frame = GpuContext::headless(super::super::GpuContextConfig {
            validation: true,
            frames_in_flight: NonZeroU32::new(2).unwrap(),
        })
        .expect("multi-frame GPU context");
        assert!(matches!(
            GpuSimulation::new(
                &multi_frame,
                SimulationConfig {
                    width: 4,
                    height: 4,
                    seed: 1,
                }
            ),
            Err(SimulationError::InvalidFlightFrames(2))
        ));

        let context = GpuContext::headless(super::super::GpuContextConfig {
            validation: true,
            ..Default::default()
        })
        .expect("single-frame GPU context");
        let limit_y = context
            .device()
            .physical_device()
            .properties()
            .max_compute_work_group_count[1];
        let limit_x = context
            .device()
            .physical_device()
            .properties()
            .max_compute_work_group_count[0];
        if let Some(height) = limit_x
            .checked_add(1)
            .and_then(|tiles| tiles.checked_mul(sand_shared::ACTIVITY_TILE_SIZE))
            .filter(|&height| {
                sand_shared::ACTIVITY_TILE_SIZE
                    .checked_mul(height)
                    .is_some()
            })
        {
            assert!(matches!(
                GpuSimulation::new_with_schedule(
                    &context,
                    SimulationConfig {
                        width: sand_shared::ACTIVITY_TILE_SIZE,
                        height,
                        seed: 1,
                    },
                    SimulationSchedule::Activity,
                ),
                Err(SimulationError::ActivityDispatchLimit { .. })
            ));
        }
        if let Some(width) = limit_x
            .checked_mul(8)
            .and_then(|value| value.checked_add(1))
        {
            assert!(matches!(
                GpuSimulation::new(
                    &context,
                    SimulationConfig {
                        width,
                        height: 1,
                        seed: 1,
                    }
                ),
                Err(SimulationError::DispatchLimit { .. })
            ));
        }
        if let Some(height) = limit_y
            .checked_mul(8)
            .and_then(|value| value.checked_add(1))
        {
            assert!(matches!(
                GpuSimulation::new(
                    &context,
                    SimulationConfig {
                        width: 1,
                        height,
                        seed: 1,
                    }
                ),
                Err(SimulationError::DispatchLimit { .. })
            ));
        }
    }

    fn counters_cover_every_slot_and_reset() {
        let context = GpuContext::headless(super::super::GpuContextConfig {
            validation: true,
            ..Default::default()
        })
        .expect("counter GPU context");
        let config = SimulationConfig {
            width: 28,
            height: 1,
            seed: 1,
        };
        let mut simulation = GpuSimulation::new(&context, config).expect("counter simulation");
        // Isolating each stable ID with a Wall prevents contact reactions from
        // changing the population this counter-ABI test is trying to measure.
        let mut every_slot = vec![Cell::with_material(MaterialId::Wall); 28];
        for material_id in 0..sand_shared::MATERIAL_ID_COUNT as u32 {
            every_slot[material_id as usize * 2] = Cell {
                material_id,
                flags_lifetime: stable_lifecycle_bits(material_id),
                temperature: stable_temperature(material_id),
                aux: material_id.wrapping_mul(31),
            };
        }
        every_slot[27] = Cell {
            material_id: u32::MAX,
            flags_lifetime: 7,
            temperature: -3.5,
            aux: 11,
        };
        simulation
            .overwrite_cells_for_test(&every_slot)
            .expect("inject every counter slot");
        simulation
            .step(&EditBatch::default())
            .expect("count every slot");
        let counters = simulation.debug_counters().expect("all counters");
        let mut expected = [1; sand_shared::MATERIAL_ID_COUNT];
        expected[MaterialId::Wall as usize] = 14;
        assert_eq!(counters.material_counts, expected);
        assert_eq!(counters.invalid_count, 1);

        let all_empty = vec![Cell::with_material(MaterialId::Empty); 28];
        simulation
            .overwrite_cells_for_test(&all_empty)
            .expect("replace counter population");
        simulation
            .step(&EditBatch::default())
            .expect("recount replacement");
        let reset = simulation.debug_counters().expect("reset counters");
        assert_eq!(reset.material_count(MaterialId::Empty), 28);
        assert!(reset.material_counts[1..].iter().all(|&count| count == 0));
        assert_eq!(reset.invalid_count, 0);
    }

    fn gpu_preserves_opaque_cell_payloads() {
        let context = GpuContext::headless(super::super::GpuContextConfig {
            validation: true,
            ..Default::default()
        })
        .expect("payload GPU context");
        let config = SimulationConfig {
            width: 4,
            height: 4,
            seed: 0x5eed_0004,
        };
        let mut simulation = GpuSimulation::new(&context, config).expect("payload simulation");
        let materials = [
            MaterialId::Sand,
            MaterialId::Water,
            MaterialId::Oil,
            MaterialId::Smoke,
            MaterialId::Empty,
            MaterialId::Stone,
            MaterialId::Metal,
            MaterialId::Wall,
        ];
        let cells: Vec<_> = (0..16)
            .map(|index| Cell {
                material_id: materials[index % materials.len()] as u32,
                flags_lifetime: 0x1000_0000 | index as u32,
                temperature: 0.0,
                aux: 0xa500_0000 | index as u32,
            })
            .collect();
        let mut oracle = World::new(4, 4).unwrap();
        for (index, &cell) in cells.iter().enumerate() {
            assert!(oracle.set(index as u32 % 4, index as u32 / 4, cell));
        }
        simulation
            .overwrite_cells_for_test(&cells)
            .expect("inject payload cells");
        simulation
            .step(&EditBatch::default())
            .expect("payload tick");
        oracle.tick_phase_seven(0, config.seed);
        let gpu = simulation.readback_for_test().expect("payload readback");
        assert_cells_match("opaque payload", &gpu, oracle.cells());
        assert_air_matches(
            "opaque payload air",
            &simulation
                .readback_air_for_test()
                .expect("payload air readback"),
            oracle.air_cells(),
        );
        let mut before: Vec<_> = cells.iter().map(opaque_cell_bits).collect();
        let mut after: Vec<_> = gpu.iter().map(opaque_cell_bits).collect();
        before.sort_unstable();
        after.sort_unstable();
        assert_eq!(
            after, before,
            "matter and thermal phases must preserve opaque flags and aux"
        );
    }

    fn snapshot_inspector_and_paused_edits_round_trip() {
        let context = GpuContext::headless(super::super::GpuContextConfig {
            validation: true,
            ..Default::default()
        })
        .expect("snapshot GPU context");
        let config = SimulationConfig {
            width: 4,
            height: 4,
            seed: 0x51a5_0005,
        };
        let mut simulation = GpuSimulation::new(&context, config).expect("snapshot simulation");
        let paused_edit = EditBatch {
            edits: vec![EditCell {
                index: 1,
                material_id: MaterialId::Sand as u32,
                parameter: 0xfeed_beef,
                sequence: 1,
            }],
        };
        simulation.apply_edits(&paused_edit).expect("paused edit");
        assert_eq!(simulation.tick_count(), 0);
        assert_eq!(
            simulation.thermal_diagnostics().unwrap(),
            ThermalDiagnostics::default(),
            "edit-only diagnostics must reset events and count only current state"
        );
        let inspected = simulation.inspect_cell(1).expect("inspect").unwrap();
        assert_eq!(inspected.material(), Some(MaterialId::Sand));
        assert_eq!(inspected.aux, 0xfeed_beef);
        assert_eq!(simulation.inspect_cell(16).expect("OOB inspect"), None);

        simulation
            .apply_edits(&EditBatch {
                edits: vec![EditCell {
                    index: 2,
                    material_id: MaterialId::Fire as u32,
                    parameter: 0x0bad_f00d,
                    sequence: 2,
                }],
            })
            .expect("paused Fire edit");
        let painted_fire = simulation.inspect_cell(2).unwrap().unwrap();
        assert_eq!(painted_fire.material(), Some(MaterialId::Fire));
        assert_eq!(painted_fire.temperature.to_bits(), 780.0_f32.to_bits());
        assert_eq!(painted_fire.flags_lifetime & 0xffff, 48);
        assert_ne!(painted_fire.flags_lifetime & (1 << 31), 0);
        assert_eq!(painted_fire.flags_lifetime & (1 << 30), 0);
        assert_eq!(painted_fire.aux, 0x0bad_f00d);
        assert_eq!(simulation.tick_count(), 0);
        assert_eq!(
            simulation.thermal_diagnostics().unwrap(),
            ThermalDiagnostics {
                burning_cells: 1,
                hot_cells: 1,
                ..Default::default()
            }
        );

        let snapshot = simulation.snapshot().expect("snapshot");
        assert_eq!(snapshot.tick(), 0);
        assert_eq!(snapshot.air_cells(), &[AirCell::default()]);
        simulation
            .step(&EditBatch::default())
            .expect("mutate after save");
        assert_eq!(simulation.tick_count(), 1);
        simulation.restore_snapshot(&snapshot).expect("restore");
        assert_eq!(simulation.tick_count(), 0);
        assert_eq!(simulation.readback_for_test().unwrap(), snapshot.cells());
        assert_air_bits_match(
            "paused restore air",
            &simulation.readback_air_for_test().unwrap(),
            snapshot.air_cells(),
        );
        assert_eq!(simulation.inspect_cell(1).unwrap(), Some(inspected));
        assert_eq!(simulation.inspect_cell(2).unwrap(), Some(painted_fire));
        assert_eq!(
            simulation.thermal_diagnostics().unwrap(),
            ThermalDiagnostics::default(),
            "restore must not retain event or state diagnostics"
        );

        let restored = GpuSimulation::from_snapshot(&context, &snapshot).expect("new restore");
        assert_eq!(restored.tick_count(), snapshot.tick());
        assert_eq!(restored.readback_for_test().unwrap(), snapshot.cells());
        assert_air_bits_match(
            "new snapshot restore air",
            &restored.readback_air_for_test().unwrap(),
            snapshot.air_cells(),
        );
        assert_eq!(
            restored.thermal_diagnostics().unwrap(),
            ThermalDiagnostics::default()
        );
    }

    fn opaque_cell_bits(cell: &Cell) -> (u32, u32, u32) {
        const GENERIC_FLAGS: u32 = 0x1fff_0000;
        (
            cell.material_id,
            cell.flags_lifetime & GENERIC_FLAGS,
            cell.aux,
        )
    }

    fn opaque_payload_bits(cell: &Cell) -> (u32, u32) {
        const GENERIC_FLAGS: u32 = 0x1fff_0000;
        (cell.flags_lifetime & GENERIC_FLAGS, cell.aux)
    }

    fn stable_lifecycle_bits(material_id: u32) -> u32 {
        const THERMAL_INITIALIZED: u32 = 1 << 31;
        THERMAL_INITIALIZED
            | match MaterialId::from_u32(material_id) {
                Some(MaterialId::Smoke) => 120,
                Some(MaterialId::Fire) => 48,
                _ => 0,
            }
    }

    fn stable_temperature(material_id: u32) -> f32 {
        match MaterialId::from_u32(material_id) {
            Some(MaterialId::Smoke) => 200.0,
            Some(MaterialId::Steam) => 100.0,
            Some(MaterialId::Fire) => 780.0,
            Some(MaterialId::Ice) => -40.0,
            Some(MaterialId::Lava) => 1180.0,
            _ => 0.0,
        }
    }

    fn edited_cell(material: MaterialId) -> Cell {
        const THERMAL_INITIALIZED: u32 = 1 << 31;
        let (temperature, lifetime, initialized) = match material {
            MaterialId::Smoke => (200.0, 120, true),
            MaterialId::Steam => (100.0, 0, true),
            MaterialId::Fire => (780.0, 48, true),
            MaterialId::Wood => (0.0, 0, true),
            MaterialId::Ice => (-40.0, 0, true),
            MaterialId::Lava => (1_180.0, 0, true),
            _ => (0.0, 0, false),
        };
        Cell {
            material_id: material as u32,
            flags_lifetime: lifetime | if initialized { THERMAL_INITIALIZED } else { 0 },
            temperature,
            aux: 0,
        }
    }

    fn scenarios() -> Vec<(&'static str, u32, u32, Vec<MaterialId>, u32)> {
        let mut hourglass = vec![MaterialId::Empty; 8 * 8];
        for x in 1..7 {
            hourglass[x] = MaterialId::Sand;
            hourglass[8 + x] = MaterialId::Sand;
            hourglass[6 * 8 + x] = MaterialId::Wall;
        }
        hourglass[6 * 8 + 3] = MaterialId::Empty;
        hourglass[6 * 8 + 4] = MaterialId::Empty;

        let mut competing = vec![MaterialId::Empty; 4 * 5];
        competing[1] = MaterialId::Sand;
        competing[2] = MaterialId::Sand;
        competing[5] = MaterialId::Wall;
        competing[6] = MaterialId::Wall;
        competing[7] = MaterialId::Wall;

        let mut boundary = vec![MaterialId::Empty; 6 * 4];
        boundary[0] = MaterialId::Sand;
        boundary[5] = MaterialId::Sand;
        boundary[18..24].fill(MaterialId::Wall);

        let mut odd = vec![MaterialId::Empty; 5 * 7];
        odd[0] = MaterialId::Sand;
        odd[4] = MaterialId::Sand;
        odd[30..35].fill(MaterialId::Wall);

        let mut settling = vec![MaterialId::Empty; 11 * 12];
        settling[11 * 11..12 * 11].fill(MaterialId::Stone);
        for y in 7..11 {
            settling[y * 11 + 3] = MaterialId::Metal;
            settling[y * 11 + 7] = MaterialId::Metal;
        }
        for y in 0..3 {
            settling[y * 11 + 2..y * 11 + 9].fill(MaterialId::Sand);
        }

        let mut layering = vec![MaterialId::Empty; 4 * 10];
        for y in 0..10 {
            layering[y * 4] = MaterialId::Wall;
            layering[y * 4 + 3] = MaterialId::Metal;
        }
        layering[9 * 4..10 * 4].fill(MaterialId::Stone);
        layering[6 * 4 + 1..6 * 4 + 3].fill(MaterialId::Sand);
        layering[7 * 4 + 1..7 * 4 + 3].fill(MaterialId::Water);
        layering[8 * 4 + 1..8 * 4 + 3].fill(MaterialId::Oil);

        let mut basin = vec![MaterialId::Empty; 11 * 10];
        for y in 2..10 {
            basin[y * 11 + 1] = MaterialId::Stone;
            basin[y * 11 + 9] = MaterialId::Stone;
        }
        basin[9 * 11 + 1..9 * 11 + 10].fill(MaterialId::Stone);
        for y in 2..9 {
            basin[y * 11 + 4..y * 11 + 7].fill(MaterialId::Water);
        }

        let mut gas_rise = vec![MaterialId::Empty; 9 * 9];
        gas_rise[0..9].fill(MaterialId::Metal);
        for y in 0..9 {
            gas_rise[y * 9] = MaterialId::Wall;
            gas_rise[y * 9 + 8] = MaterialId::Wall;
        }
        gas_rise[4 * 9 + 1..4 * 9 + 8].fill(MaterialId::Water);
        gas_rise[5 * 9 + 1..5 * 9 + 8].fill(MaterialId::Water);
        gas_rise[7 * 9 + 2..7 * 9 + 7].fill(MaterialId::Smoke);

        let mut liquid_fingers = vec![MaterialId::Empty; 12 * 14];
        for x in 0..12 {
            liquid_fingers[x] = MaterialId::Wall;
            liquid_fingers[13 * 12 + x] = MaterialId::Wall;
        }
        for y in 0..14 {
            liquid_fingers[y * 12] = MaterialId::Wall;
            liquid_fingers[y * 12 + 11] = MaterialId::Wall;
        }
        for y in 5..9 {
            liquid_fingers[y * 12 + 1..y * 12 + 11].fill(MaterialId::Water);
        }
        for y in 9..13 {
            liquid_fingers[y * 12 + 1..y * 12 + 11].fill(MaterialId::Oil);
        }
        liquid_fingers[8 * 12 + 4] = MaterialId::Oil;
        liquid_fingers[9 * 12 + 5] = MaterialId::Water;

        let mut thermal_chamber = vec![MaterialId::Empty; 12 * 10];
        for x in 0..12 {
            thermal_chamber[x] = MaterialId::Wall;
            thermal_chamber[9 * 12 + x] = MaterialId::Wall;
        }
        for y in 0..10 {
            thermal_chamber[y * 12] = MaterialId::Wall;
            thermal_chamber[y * 12 + 11] = MaterialId::Wall;
        }
        thermal_chamber[8 * 12 + 1..8 * 12 + 11].fill(MaterialId::Stone);
        thermal_chamber[6 * 12 + 1..6 * 12 + 6].fill(MaterialId::Metal);
        thermal_chamber[5 * 12 + 2] = MaterialId::Lava;
        thermal_chamber[5 * 12 + 3] = MaterialId::Ice;
        thermal_chamber[5 * 12 + 4] = MaterialId::Water;
        thermal_chamber[4 * 12 + 5] = MaterialId::Steam;
        thermal_chamber[6 * 12 + 7..6 * 12 + 10].fill(MaterialId::Wood);
        thermal_chamber[7 * 12 + 7..7 * 12 + 10].fill(MaterialId::Wood);
        thermal_chamber[5 * 12 + 7] = MaterialId::Fire;
        thermal_chamber[5 * 12 + 8] = MaterialId::Oil;
        thermal_chamber[4 * 12 + 9] = MaterialId::Smoke;

        vec![
            ("hourglass", 8, 8, hourglass, 8),
            ("competing grains", 4, 5, competing, 5),
            ("boundaries", 6, 4, boundary, 5),
            ("odd dimensions", 5, 7, odd, 6),
            ("tiny", 1, 1, vec![MaterialId::Sand], 2),
            ("phase4 settling", 11, 12, settling, 64),
            ("phase4 layering", 4, 10, layering, 64),
            ("phase4 basin", 11, 10, basin, 96),
            ("phase4 gas rise", 9, 9, gas_rise, 64),
            ("phase4 liquid fingers", 12, 14, liquid_fingers, 256),
            ("phase6 thermal chamber", 12, 10, thermal_chamber, 40),
        ]
    }

    fn assert_conserved(name: &str, before: &[MaterialId], after: &[Cell]) {
        for material in [
            MaterialId::Empty,
            MaterialId::Wall,
            MaterialId::Sand,
            MaterialId::Stone,
            MaterialId::Metal,
            MaterialId::Water,
            MaterialId::Oil,
            MaterialId::Smoke,
        ] {
            assert_eq!(
                before.iter().filter(|&&value| value == material).count(),
                after
                    .iter()
                    .filter(|cell| cell.material() == Some(material))
                    .count(),
                "material conservation failed for {name} and {material:?}",
            );
        }
        for (index, (&initial, current)) in before.iter().zip(after).enumerate() {
            if matches!(
                initial,
                MaterialId::Wall | MaterialId::Stone | MaterialId::Metal
            ) {
                assert_eq!(
                    current.material(),
                    Some(initial),
                    "immovable solid changed at index {index} in {name}",
                );
            }
        }
    }

    fn assert_phase_four_semantics(name: &str, width: u32, height: u32, cells: &[Cell]) {
        let at = |x: u32, y: u32| cells[(y * width + x) as usize].material();
        match name {
            "phase4 settling" => {
                for y in 0..height - 1 {
                    for x in 0..width {
                        if at(x, y) != Some(MaterialId::Sand) {
                            continue;
                        }
                        let mut open_below = at(x, y + 1) == Some(MaterialId::Empty);
                        if x > 0 {
                            open_below |= at(x - 1, y + 1) == Some(MaterialId::Empty);
                        }
                        if x + 1 < width {
                            open_below |= at(x + 1, y + 1) == Some(MaterialId::Empty);
                        }
                        assert!(!open_below, "unsettled sand at ({x}, {y})");
                    }
                }
            }
            "phase4 layering" => {
                assert!((1..=2).all(|x| at(x, 6) == Some(MaterialId::Oil)));
                assert!((1..=2).all(|x| at(x, 7) == Some(MaterialId::Water)));
                assert!((1..=2).all(|x| at(x, 8) == Some(MaterialId::Sand)));
            }
            "phase4 basin" => assert_eq!(
                (6..=8)
                    .flat_map(|y| (2..=8).map(move |x| (x, y)))
                    .filter(|&(x, y)| at(x, y) == Some(MaterialId::Water))
                    .count(),
                21,
                "water must fill the basin's lowest 7x3 rectangle",
            ),
            "phase4 gas rise" => assert_eq!(
                (1..width - 1)
                    .filter(|&x| at(x, 1) == Some(MaterialId::Smoke))
                    .count(),
                5,
                "smoke must cross water and collect beneath the ceiling",
            ),
            "phase4 liquid fingers" => {
                let mut interface_depths = Vec::new();
                for x in 1..width - 1 {
                    let mut water_seen = false;
                    let mut shallowest_water = None;
                    for y in 1..height - 1 {
                        match at(x, y) {
                            Some(MaterialId::Water) => {
                                water_seen = true;
                                shallowest_water.get_or_insert(y);
                            }
                            Some(MaterialId::Oil) => {
                                assert!(!water_seen, "Oil remained below Water at ({x}, {y})")
                            }
                            _ => {}
                        }
                    }
                    interface_depths
                        .push(shallowest_water.expect("every interior column retains Water"));
                }
                assert_ne!(
                    interface_depths.iter().min(),
                    interface_depths.iter().max(),
                    "the settled interface should retain nonuniform fingers"
                );
            }
            _ => {}
        }
    }

    fn assert_phase_six_semantics(name: &str, initial: &[MaterialId], cells: &[Cell]) {
        if !name.starts_with("phase6 ") {
            return;
        }
        for (index, cell) in cells.iter().enumerate() {
            assert!(
                cell.material().is_some(),
                "phase6 scenario produced invalid material at {index}"
            );
            assert!(
                cell.temperature.is_finite() && (-200.0..=2_000.0).contains(&cell.temperature),
                "phase6 scenario produced invalid temperature {} at {index}",
                cell.temperature
            );
            if initial[index] == MaterialId::Wall {
                assert_eq!(
                    cell.material(),
                    Some(MaterialId::Wall),
                    "phase6 boundary changed at {index}"
                );
            }
        }
    }

    fn assert_cells_bits_match(name: &str, actual: &[Cell], expected: &[Cell]) {
        assert_eq!(actual.len(), expected.len(), "cell count mismatch: {name}");
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                [
                    actual.material_id,
                    actual.flags_lifetime,
                    actual.temperature.to_bits(),
                    actual.aux,
                ],
                [
                    expected.material_id,
                    expected.flags_lifetime,
                    expected.temperature.to_bits(),
                    expected.aux,
                ],
                "complete Cell bit mismatch for {name} at {index}"
            );
        }
    }

    fn assert_cells_match(name: &str, gpu: &[Cell], reference: &[Cell]) {
        assert_eq!(gpu.len(), reference.len(), "cell count mismatch: {name}");
        for (index, (gpu, reference)) in gpu.iter().zip(reference).enumerate() {
            assert_eq!(
                gpu.material_id, reference.material_id,
                "material mismatch for {name} at {index}"
            );
            assert_eq!(
                gpu.flags_lifetime, reference.flags_lifetime,
                "flags/lifetime mismatch for {name} at {index}"
            );
            assert_eq!(gpu.aux, reference.aux, "aux mismatch for {name} at {index}");
            let difference = (gpu.temperature - reference.temperature).abs();
            assert!(
                gpu.temperature.is_finite()
                    && reference.temperature.is_finite()
                    && difference <= 1.0e-3,
                "temperature mismatch for {name} at {index}: GPU {}, reference {}, difference {}",
                gpu.temperature,
                reference.temperature,
                difference
            );
        }
    }

    fn assert_air_matches(name: &str, gpu: &[AirCell], reference: &[AirCell]) {
        assert_eq!(gpu.len(), reference.len(), "air count mismatch: {name}");
        for (index, (gpu, reference)) in gpu.iter().zip(reference).enumerate() {
            for (component, gpu, reference, tolerance) in [
                ("pressure", gpu.pressure, reference.pressure, 1.0e-4_f32),
                ("velocity_x", gpu.velocity_x, reference.velocity_x, 1.0e-4),
                ("velocity_y", gpu.velocity_y, reference.velocity_y, 1.0e-4),
                (
                    "ambient_temperature",
                    gpu.ambient_temperature,
                    reference.ambient_temperature,
                    1.0e-3,
                ),
            ] {
                let difference = (gpu - reference).abs();
                assert!(
                    gpu.is_finite() && reference.is_finite() && difference <= tolerance,
                    "{component} mismatch for {name} at {index}: GPU {gpu}, reference {reference}, difference {difference}, tolerance {tolerance}",
                );
            }
        }
    }

    fn assert_air_bits_match(name: &str, actual: &[AirCell], expected: &[AirCell]) {
        assert_eq!(actual.len(), expected.len(), "air count mismatch: {name}");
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
                "air bit mismatch for {name} at {index}",
            );
        }
    }

    fn assert_air_is_finite_and_bounded(name: &str, air: &[AirCell]) {
        for (index, cell) in air.iter().enumerate() {
            assert!(
                sand_shared::air_cell_is_valid(*cell),
                "invalid air for {name} at {index}: {cell:?}",
            );
        }
    }

    fn assert_gpu_state_matches_reference(name: &str, gpu: &GpuSimulation, reference: &World) {
        assert_cells_match(
            name,
            &gpu.readback_for_test().expect("differential cell readback"),
            reference.cells(),
        );
        assert_air_matches(
            name,
            &gpu.readback_air_for_test()
                .expect("differential canonical-air readback"),
            reference.air_cells(),
        );
    }

    fn air_norm(air: &[AirCell]) -> f64 {
        air.iter()
            .map(|cell| {
                f64::from(cell.pressure).powi(2)
                    + f64::from(cell.velocity_x).powi(2)
                    + f64::from(cell.velocity_y).powi(2)
                    + (f64::from(cell.ambient_temperature) / 100.0).powi(2)
            })
            .sum::<f64>()
            .sqrt()
    }

    fn assert_counters(name: &str, counters: DebugCounters, cells: &[Cell]) {
        let mut expected = [0u32; sand_shared::MATERIAL_ID_COUNT];
        let mut invalid = 0;
        for cell in cells {
            if let Some(slot) = expected.get_mut(cell.material_id as usize) {
                *slot += 1;
            } else {
                invalid += 1;
            }
        }
        assert_eq!(
            counters.material_counts, expected,
            "counter mismatch: {name}"
        );
        assert_eq!(counters.invalid_count, invalid, "invalid counter: {name}");
    }

    fn assert_current_thermal_counts(name: &str, diagnostics: ThermalDiagnostics, cells: &[Cell]) {
        const BURNING: u32 = 1 << 30;
        let burning = cells
            .iter()
            .filter(|cell| {
                cell.material_id == MaterialId::Fire as u32
                    || (cell.material_id == MaterialId::Wood as u32
                        && cell.flags_lifetime & BURNING != 0)
            })
            .count() as u32;
        let hot = cells
            .iter()
            .filter(|cell| {
                cell.material_id > MaterialId::Empty as u32
                    && cell.material_id <= MaterialId::Spark as u32
                    && cell.temperature >= 100.0
            })
            .count() as u32;
        let cold = cells
            .iter()
            .filter(|cell| {
                cell.material_id > MaterialId::Empty as u32
                    && cell.material_id <= MaterialId::Spark as u32
                    && cell.temperature <= -20.0
            })
            .count() as u32;
        assert_eq!(diagnostics.burning_cells, burning, "burning count: {name}");
        assert_eq!(diagnostics.hot_cells, hot, "hot count: {name}");
        assert_eq!(diagnostics.cold_cells, cold, "cold count: {name}");
    }
}
