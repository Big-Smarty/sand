//! Authoritative GPU cell grid and ordered matter/thermal TaskGraphs.

use std::{
    mem::size_of,
    slice,
    sync::{Arc, Mutex},
};

use sand_shared::{
    Cell, DebugCounters, EditCell, MaterialId, SimPushConstants, ThermalDiagnostics,
};
use thiserror::Error;
use vulkano::{
    buffer::{Buffer, BufferCreateInfo, BufferUsage},
    descriptor_set::{
        DescriptorBufferInfo, DescriptorSet, WriteDescriptorSet,
        allocator::StandardDescriptorSetAllocator,
    },
    memory::allocator::{AllocationCreateInfo, DeviceLayout, MemoryTypeFilter},
    pipeline::{
        ComputePipeline, Pipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo, compute::ComputePipelineCreateInfo,
    },
};
use vulkano_taskgraph::{
    Id, QueueFamilyType, Task, TaskContext, TaskResult,
    command_buffer::RecordingCommandBuffer,
    graph::{CompileInfo, ExecutableTaskGraph, ResourceMap, TaskGraph},
    resource::{AccessTypes, HostAccessType},
};

use crate::persistence::{PersistenceError, Snapshot};
use crate::{EditBatch, SimulationConfig};

use super::GpuContext;

/// A failure while creating or executing the authoritative matter graph.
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
}

#[derive(Debug)]
struct SimulationWorld {
    constants: SimPushConstants,
    edits: Vec<EditCell>,
}

/// GPU-owned matter, thermal, reaction, and diagnostic simulation state.
///
/// The cell buffer is the authoritative production state. Host access is
/// limited to edit/persistence transfers and compact diagnostics; test builds
/// add a staged cell readback helper solely for small validation worlds.
pub struct GpuSimulation {
    resources: Arc<vulkano_taskgraph::resource::Resources>,
    queue: Arc<vulkano::device::Queue>,
    flight: Id<vulkano_taskgraph::resource::Flight>,
    execution_gate: Arc<Mutex<()>>,
    cells: Id<Buffer>,
    _proposals: Id<Buffer>,
    counters: Id<Buffer>,
    thermal_diagnostics: Id<Buffer>,
    transfer_readback: Id<Buffer>,
    transfer_upload: Id<Buffer>,
    graph: ExecutableTaskGraph<SimulationWorld>,
    edit_graph: ExecutableTaskGraph<SimulationWorld>,
    world: SimulationWorld,
    cell_count: u32,
    tick: u32,
}

pub(crate) struct SimulationRenderSource {
    pub(crate) resources: Arc<vulkano_taskgraph::resource::Resources>,
    pub(crate) flight: Id<vulkano_taskgraph::resource::Flight>,
    pub(crate) execution_gate: Arc<Mutex<()>>,
    pub(crate) cells: Id<Buffer>,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

impl GpuSimulation {
    /// Allocates an empty authoritative grid and compiles persistent simulation graphs.
    pub fn new(context: &GpuContext, config: SimulationConfig) -> Result<Self, SimulationError> {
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
        let required_groups = [
            edit_groups
                .max(matter_groups[0])
                .max(horizontal_heat_groups[0])
                .max(vertical_heat_groups[0]),
            matter_groups[1]
                .max(horizontal_heat_groups[1])
                .max(vertical_heat_groups[1]),
        ];
        if required_groups[0] > limits[0] || required_groups[1] > limits[1] {
            return Err(SimulationError::DispatchLimit {
                requested: required_groups,
                limit: [limits[0], limits[1]],
            });
        }

        let resources = context.resources();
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
                    usage: BufferUsage::STORAGE_BUFFER,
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

        let module = super::load_shader_module(context.device())
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let edit_pipeline = create_compute_pipeline(context, &module, "apply_edits")?;
        let matter_pipeline = create_compute_pipeline(context, &module, "matter_partition")?;
        let thermal_pair_pipeline = create_compute_pipeline(context, &module, "thermal_pair")?;
        let thermal_evaluate_pipeline =
            create_compute_pipeline(context, &module, "thermal_evaluate")?;
        let thermal_commit_pipeline = create_compute_pipeline(context, &module, "thermal_commit")?;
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
        let thermal_evaluate_node = task_graph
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
            .buffer_access(
                thermal_diagnostics,
                AccessTypes::COMPUTE_SHADER_STORAGE_READ
                    | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
            )
            .build();
        task_graph
            .add_edge(previous, thermal_evaluate_node)
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let thermal_commit_node = task_graph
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
        task_graph
            .add_edge(thermal_evaluate_node, thermal_commit_node)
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
            .add_edge(thermal_commit_node, statistics_node)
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
        // accesses buffers from the same Resources collection. The linear
        // edges totally order every conflicting grid access through edits,
        // matter, four disjoint thermal colors, evaluate, commit, statistics,
        // and diagnostics. Within one heat color, the selected-axis pair start
        // has fixed parity and stride two while the other coordinate is unique,
        // so no two invocations own the same Cell. Evaluate fully overwrites
        // one proposal per checked index before commit reads it. Its declared
        // host diagnostic reset and statistics' host counter reset are flushed
        // before their queue-family-scope atomic dispatches.
        let graph = unsafe {
            task_graph.compile(&CompileInfo {
                queues: &[context.queue()],
                present_queue: None,
                flight_id: context.flight(),
                ..Default::default()
            })
        }
        .map_err(|error| SimulationError::Create(format!("{error:?}")))?;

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
            counters,
            thermal_diagnostics,
            transfer_readback,
            transfer_upload,
            graph,
            edit_graph,
            world: SimulationWorld {
                constants: SimPushConstants {
                    width: config.width,
                    height: config.height,
                    seed: config.seed,
                    ..Default::default()
                },
                edits: Vec::new(),
            },
            cell_count,
            tick: 0,
        };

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
        Ok(simulation)
    }

    /// Creates a new authoritative allocation restored from a validated snapshot.
    pub fn from_snapshot(
        context: &GpuContext,
        snapshot: &Snapshot,
    ) -> Result<Self, SimulationError> {
        let mut simulation = Self::new(
            context,
            SimulationConfig {
                width: snapshot.width(),
                height: snapshot.height(),
                seed: snapshot.seed(),
            },
        )?;
        simulation.restore_snapshot(snapshot)?;
        Ok(simulation)
    }

    /// Uploads edits and executes matter, thermal, reaction, and diagnostic phases.
    pub fn step(&mut self, edits: &EditBatch) -> Result<(), SimulationError> {
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.resources
            .flight(self.flight)
            .wait(None)
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        let edits = edits.coalesced(self.cell_count);
        self.world.constants.tick = self.tick;
        self.world.constants.edit_count = edits.edits.len() as u32;
        self.world.edits = edits.edits;
        let resource_map = ResourceMap::new(&self.graph)
            .map_err(|error| SimulationError::Execute(error.to_string()))?;
        // SAFETY: this type exclusively owns the grid graph. The oldest flight
        // frame was waited above, the map is exhaustive, descriptor buffers are
        // the exact physical resources declared by every task, and no host grid
        // access occurs while the graph is executing. Every grid and proposal
        // conflict has a declared access and linear happens-before path.
        unsafe { self.graph.execute(resource_map, &self.world, || {}) }
            .map_err(|error| SimulationError::Execute(error.to_string()))?;
        self.tick = self.tick.wrapping_add(1);
        Ok(())
    }

    /// Applies edits and refreshes current diagnostics without simulating or advancing the tick.
    pub fn apply_edits(&mut self, edits: &EditBatch) -> Result<(), SimulationError> {
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.resources
            .flight(self.flight)
            .wait(None)
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        let edits = edits.coalesced(self.cell_count);
        self.world.constants.tick = self.tick;
        self.world.constants.edit_count = edits.edits.len() as u32;
        self.world.edits = edits.edits;
        let resource_map = ResourceMap::new(&self.edit_graph)
            .map_err(|error| SimulationError::Execute(error.to_string()))?;
        // SAFETY: the shared execution gate excludes all other graphs, the
        // oldest frame is waited, the physical map is exhaustive, descriptors
        // match declared IDs, and edit -> statistics -> diagnostics orders the
        // only grid hazard while leaving thermal state unchanged.
        unsafe { self.edit_graph.execute(resource_map, &self.world, || {}) }
            .map_err(|error| SimulationError::Execute(error.to_string()))
    }

    /// Captures a complete validated snapshot through an explicit staged transfer.
    pub fn snapshot(&self) -> Result<Snapshot, SimulationError> {
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let cells = self.read_cells_locked()?;
        Snapshot::new(
            self.world.constants.width,
            self.world.constants.height,
            self.world.constants.seed,
            self.tick,
            cells,
        )
        .map_err(Into::into)
    }

    /// Restores a same-sized validated snapshot without advancing its tick.
    pub fn restore_snapshot(&mut self, snapshot: &Snapshot) -> Result<(), SimulationError> {
        let expected = [self.world.constants.width, self.world.constants.height];
        let actual = [snapshot.width(), snapshot.height()];
        if actual != expected {
            return Err(SimulationError::SnapshotExtent { expected, actual });
        }
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        let cells = snapshot.cells();
        let counters = counters_for_cells(cells);
        // SAFETY: the gate and idle wait exclude all other grid/diagnostic use.
        // Every host write and complete transfer access is declared; staging
        // and authoritative allocations have identical Cell layouts.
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
                    *context.write_buffer::<DebugCounters>(self.counters, ..) = counters;
                    *context.write_buffer::<ThermalDiagnostics>(self.thermal_diagnostics, ..) =
                        ThermalDiagnostics::default();
                    // SAFETY: exact declared equal-sized source/destination IDs;
                    // the default region copies the complete validated world.
                    command_buffer.copy_buffer(
                        &vulkano_taskgraph::command_buffer::CopyBufferInfo {
                            src_buffer: self.transfer_upload,
                            dst_buffer: self.cells,
                            ..Default::default()
                        },
                    );
                    Ok(())
                },
                [
                    (self.transfer_upload, HostAccessType::Write),
                    (self.counters, HostAccessType::Write),
                    (self.thermal_diagnostics, HostAccessType::Write),
                ],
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
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        self.world.constants.seed = snapshot.seed();
        self.world.constants.edit_count = 0;
        self.world.edits.clear();
        self.tick = snapshot.tick();
        Ok(())
    }

    /// Reads one cell through the explicit inspector staging path.
    pub fn inspect_cell(&self, index: u32) -> Result<Option<Cell>, SimulationError> {
        if index >= self.cell_count {
            return Ok(None);
        }
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        let region = [vulkano_taskgraph::command_buffer::BufferCopy {
            src_offset: index as u64 * size_of::<Cell>() as u64,
            dst_offset: 0,
            size: size_of::<Cell>() as u64,
            ..Default::default()
        }];
        // SAFETY: the gate/idle wait exclude other access, the exact source and
        // staging destination are declared, and the checked Cell-sized region
        // lies wholly inside both allocations.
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
                            regions: &region,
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
        let mut cell = Cell::default();
        // SAFETY: the copy is complete and this separately declared host read
        // covers exactly the first staged Cell.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |_command_buffer, context| {
                    cell = *context
                        .read_buffer::<Cell>(self.transfer_readback, ..size_of::<Cell>() as u64);
                    Ok(())
                },
                [(self.transfer_readback, HostAccessType::Read)],
                [],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        Ok(Some(cell))
    }

    /// Returns the number of completed simulation ticks.
    pub const fn tick_count(&self) -> u32 {
        self.tick
    }

    /// Waits for the statistics pass and returns the latest compact counters.
    ///
    /// This reads only the dedicated diagnostic buffer; the authoritative grid
    /// remains GPU-owned. Call it at a debug cadence because it waits the flight.
    pub fn debug_counters(&self) -> Result<DebugCounters, SimulationError> {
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
            cells: self.cells,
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

    #[cfg(test)]
    fn overwrite_cells_for_test(&self, cells: &[Cell]) -> Result<(), SimulationError> {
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

    /// Reads the authoritative cells after waiting idle for differential tests.
    ///
    /// This deliberately compiles a separate declared host-read graph and is
    /// not part of the production frame path.
    #[doc(hidden)]
    #[cfg(test)]
    pub fn readback_for_test(&self) -> Result<Vec<Cell>, SimulationError> {
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.read_cells_locked()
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
    ThermalEvaluate,
    ThermalCommit,
    Statistics,
    ThermalDiagnostics { reset: bool },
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
            ComputeKind::ThermalEvaluate
            | ComputeKind::ThermalCommit
            | ComputeKind::Statistics
            | ComputeKind::ThermalDiagnostics { .. } => {
                [(constants.width * constants.height).div_ceil(64), 1, 1]
            }
        };
        if groups[0] == 0 || groups[1] == 0 {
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
        // SAFETY: group counts are finite ceil-divisions of u32 dimensions and
        // each shader bounds-checks every global invocation before access.
        unsafe { command_buffer.dispatch(groups) };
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
            | ComputeKind::ThermalCommit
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
                cpu.tick(tick, 17);
                if name.starts_with("phase4 ") || name.starts_with("phase6 ") {
                    let gpu_cells = gpu.readback_for_test().expect("per-tick readback");
                    assert_cells_match(&format!("{name} at tick {tick}"), &gpu_cells, cpu.cells());
                }
            }
            let gpu_cells = gpu.readback_for_test().expect("readback");
            assert_cells_match(name, &gpu_cells, cpu.cells());
            assert_counters(
                name,
                gpu.debug_counters().expect("debug counters"),
                cpu.cells(),
            );
            let thermal_diagnostics = gpu
                .thermal_diagnostics()
                .expect("thermal diagnostics readback");
            assert_current_thermal_counts(name, thermal_diagnostics, cpu.cells());
            if !name.starts_with("phase6 ") {
                assert_conserved(name, &cells, cpu.cells());
            }
            assert_phase_four_semantics(name, width, height, cpu.cells());
            assert_phase_six_semantics(name, &cells, cpu.cells());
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
        const SEED: u32 = 0x6000_0008;
        const CAPACITY: f64 = 2.0;
        let cells = [
            custom_cell(MaterialId::Lava, 1_000.0, 0, false, 1),
            custom_cell(MaterialId::Lava, 1_200.0, 0, false, 2),
        ];
        let energy_before =
            CAPACITY * f64::from(cells[0].temperature) + CAPACITY * f64::from(cells[1].temperature);
        let absolute_before = CAPACITY * f64::from(cells[0].temperature.abs())
            + CAPACITY * f64::from(cells[1].temperature.abs());
        let (mut gpu, mut reference) = custom_world(context, 2, 1, SEED, &cells);
        let result = step_custom(&mut gpu, &mut reference, 0, SEED, "weighted thermal energy");
        // This checked two-cell row has exactly one H0 pair and no other valid
        // heat edge. Both cells remain Lava, so lifecycle applies neither a
        // phase transition nor the room bath and the pair bound is observable
        // directly after the complete GPU tick.
        assert!(
            result
                .iter()
                .all(|cell| cell.material() == Some(MaterialId::Lava))
        );
        let energy_after = CAPACITY * f64::from(result[0].temperature)
            + CAPACITY * f64::from(result[1].temperature);
        let bound = 16.0 * f64::from(f32::EPSILON) * absolute_before.max(1.0);
        assert!(
            (energy_after - energy_before).abs() <= bound,
            "weighted heat error {} exceeds analytic bound {bound}",
            (energy_after - energy_before).abs()
        );
    }

    fn custom_inclusive_transitions_match_reference(context: &GpuContext) {
        const WIDTH: u32 = 1;
        const HEIGHT: u32 = 11;
        const SEED: u32 = 0x6000_0002;
        let mut cells = vec![Cell::default(); HEIGHT as usize];
        let cases = [
            (0, MaterialId::Water, -20.0, MaterialId::Ice),
            (2, MaterialId::Ice, -18.0, MaterialId::Water),
            (4, MaterialId::Water, 80.0, MaterialId::Steam),
            (6, MaterialId::Steam, 78.0, MaterialId::Water),
            (8, MaterialId::Stone, 1_080.0, MaterialId::Lava),
            (10, MaterialId::Lava, 880.0, MaterialId::Stone),
        ];
        for &(index, material, temperature, _) in &cases {
            cells[index] = custom_cell(material, temperature, 0, false, index as u32);
        }
        let (mut gpu, mut reference) = custom_world(context, WIDTH, HEIGHT, SEED, &cells);
        let result = step_custom(
            &mut gpu,
            &mut reference,
            0,
            SEED,
            "inclusive phase thresholds",
        );
        for &(index, _, _, expected) in &cases {
            assert_eq!(
                result[index].material(),
                Some(expected),
                "inclusive transition failed at fixture index {index}"
            );
        }
        let water_family = result
            .iter()
            .filter(|cell| {
                matches!(
                    cell.material(),
                    Some(MaterialId::Water | MaterialId::Ice | MaterialId::Steam)
                )
            })
            .count();
        let stone_family = result
            .iter()
            .filter(|cell| matches!(cell.material(), Some(MaterialId::Stone | MaterialId::Lava)))
            .count();
        assert_eq!(water_family, 4);
        assert_eq!(stone_family, 2);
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
        assert_eq!(
            gpu.thermal_diagnostics().unwrap(),
            ThermalDiagnostics::default()
        );
        let mut replay_reference = reference_world(WIDTH, HEIGHT, snapshot.cells());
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
        let gpu = GpuSimulation::new(
            context,
            SimulationConfig {
                width,
                height,
                seed,
            },
        )
        .expect("custom GPU simulation");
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

    fn step_custom(
        gpu: &mut GpuSimulation,
        reference: &mut World,
        tick: u32,
        seed: u32,
        name: &str,
    ) -> Vec<Cell> {
        assert_eq!(gpu.tick_count(), tick, "unexpected GPU tick for {name}");
        gpu.step(&EditBatch::default()).expect("custom GPU tick");
        reference.tick(tick, seed);
        let cells = gpu.readback_for_test().expect("custom GPU readback");
        assert_cells_match(&format!("{name} tick {tick}"), &cells, reference.cells());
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
        oracle.tick(0, config.seed);
        let gpu = simulation.readback_for_test().expect("payload readback");
        assert_cells_match("opaque payload", &gpu, oracle.cells());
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
        simulation
            .step(&EditBatch::default())
            .expect("mutate after save");
        assert_eq!(simulation.tick_count(), 1);
        simulation.restore_snapshot(&snapshot).expect("restore");
        assert_eq!(simulation.tick_count(), 0);
        assert_eq!(simulation.readback_for_test().unwrap(), snapshot.cells());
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
