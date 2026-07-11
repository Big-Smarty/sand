//! Authoritative GPU cell grid and ordered Phase 3 matter graph.

use std::{
    mem::size_of,
    slice,
    sync::{Arc, Mutex},
};

use sand_shared::{Cell, DebugCounters, EditCell, MaterialId, SimPushConstants};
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

/// GPU-owned simulation state for the Empty/Wall/Sand cellular automaton.
///
/// The cell buffer is the authoritative production state. Host access is
/// limited to edit upload; test builds add a staged readback helper solely for
/// small validation worlds.
pub struct GpuSimulation {
    resources: Arc<vulkano_taskgraph::resource::Resources>,
    queue: Arc<vulkano::device::Queue>,
    flight: Id<vulkano_taskgraph::resource::Flight>,
    execution_gate: Arc<Mutex<()>>,
    cells: Id<Buffer>,
    counters: Id<Buffer>,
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
    /// Allocates an empty authoritative grid and compiles the edit-plus-four-pass graph.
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
        if edit_groups > limits[0] || matter_groups[0] > limits[0] || matter_groups[1] > limits[1] {
            return Err(SimulationError::DispatchLimit {
                requested: [edit_groups.max(matter_groups[0]), matter_groups[1]],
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
        let statistics_pipeline = create_compute_pipeline(context, &module, "count_materials")?;
        let allocator = Arc::new(StandardDescriptorSetAllocator::new(
            context.device(),
            &Default::default(),
        ));
        let physical_cells = resources.buffer(cells).buffer().clone();
        let physical_edits = resources.buffer(edits).buffer().clone();
        let physical_counters = resources.buffer(counters).buffer().clone();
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

        let mut task_graph = TaskGraph::new(resources);
        task_graph.add_host_buffer_access(edits, HostAccessType::Write);
        task_graph.add_host_buffer_access(counters, HostAccessType::Write);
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
            .add_edge(previous, statistics_node)
            .map_err(|error| SimulationError::Create(error.to_string()))?;

        // SAFETY: every node uses the context's compute-capable queue and only
        // accesses buffers from the same Resources collection. Conflicting
        // cell accesses are totally ordered edit -> p0 -> p1 -> p2 -> p3 ->
        // statistics. The statistics task's declared host counter reset occurs
        // before its declared atomic storage read/write dispatch.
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
        // SAFETY: both compute nodes use this context and Resources. The edge
        // orders the edit grid write before statistics grid read, while each
        // mapped host write is declared and flushed before its node dispatch.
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
            counters,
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

    /// Uploads a coalesced edit batch and executes all four ordered partitions.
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
        // access occurs while the graph is executing.
        unsafe { self.graph.execute(resource_map, &self.world, || {}) }
            .map_err(|error| SimulationError::Execute(error.to_string()))?;
        self.tick = self.tick.wrapping_add(1);
        Ok(())
    }

    /// Applies edits and refreshes statistics without running matter or advancing the tick.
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
        // match declared IDs, and edit -> statistics orders the grid hazard.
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
        // SAFETY: the gate and idle wait exclude all other grid/counter use.
        // Both host writes and the complete transfer accesses are declared;
        // staging and authoritative allocations have identical Cell layouts.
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
    Statistics,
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
            ComputeKind::Statistics => [(constants.width * constants.height).div_ceil(64), 1, 1],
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
        // The ID is needed for TaskContext's declared host write. Only edit and
        // statistics tasks call this helper; descriptors intentionally do not
        // expose their bound resource IDs.
        match self.kind {
            ComputeKind::Edits | ComputeKind::Statistics => self
                .host_buffer
                .expect("host-writing task always carries its mapped buffer"),
            ComputeKind::Matter(_) => unreachable!("matter tasks do not map host buffers"),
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
        gpu_preserves_full_cell_payloads();
        snapshot_inspector_and_paused_edits_round_trip();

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
                    Cell::with_material(material),
                ));
            }
            for tick in 0..ticks {
                gpu.step(if tick == 0 { &initial } else { &no_edits })
                    .expect("GPU tick");
                cpu.tick(tick, 17);
                if name.starts_with("phase4 ") {
                    assert_eq!(
                        gpu.readback_for_test().expect("per-tick readback"),
                        cpu.cells(),
                        "per-tick differential mismatch for {name} at tick {tick}",
                    );
                }
            }
            assert_eq!(
                gpu.readback_for_test().expect("readback"),
                cpu.cells(),
                "{name}"
            );
            assert_counters(
                name,
                gpu.debug_counters().expect("debug counters"),
                cpu.cells(),
            );
            assert_conserved(name, &cells, cpu.cells());
            assert_phase_four_semantics(name, width, height, cpu.cells());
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
        if let Some(height) = limit_y
            .checked_mul(16)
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
            width: 15,
            height: 1,
            seed: 1,
        };
        let mut simulation = GpuSimulation::new(&context, config).expect("counter simulation");
        let mut every_slot = Vec::new();
        for material_id in 0..sand_shared::MATERIAL_ID_COUNT as u32 {
            every_slot.push(Cell {
                material_id,
                flags_lifetime: material_id.wrapping_mul(17),
                temperature: f32::from_bits(0x3f80_0000 + material_id),
                aux: material_id.wrapping_mul(31),
            });
        }
        every_slot.push(Cell {
            material_id: u32::MAX,
            flags_lifetime: 7,
            temperature: -3.5,
            aux: 11,
        });
        simulation
            .overwrite_cells_for_test(&every_slot)
            .expect("inject every counter slot");
        simulation
            .step(&EditBatch::default())
            .expect("count every slot");
        let counters = simulation.debug_counters().expect("all counters");
        assert_eq!(
            counters.material_counts,
            [1; sand_shared::MATERIAL_ID_COUNT]
        );
        assert_eq!(counters.invalid_count, 1);

        let all_empty = vec![Cell::with_material(MaterialId::Empty); 15];
        simulation
            .overwrite_cells_for_test(&all_empty)
            .expect("replace counter population");
        simulation
            .step(&EditBatch::default())
            .expect("recount replacement");
        let reset = simulation.debug_counters().expect("reset counters");
        assert_eq!(reset.material_count(MaterialId::Empty), 15);
        assert!(reset.material_counts[1..].iter().all(|&count| count == 0));
        assert_eq!(reset.invalid_count, 0);
    }

    fn gpu_preserves_full_cell_payloads() {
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
                temperature: f32::from_bits(0x3f00_0000 + index as u32),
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
        assert_eq!(gpu, oracle.cells());
        let mut before: Vec<_> = cells.iter().map(cell_bits).collect();
        let mut after: Vec<_> = gpu.iter().map(cell_bits).collect();
        before.sort_unstable();
        after.sort_unstable();
        assert_eq!(
            after, before,
            "matter dispatch must swap complete Cell payloads"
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
        let inspected = simulation.inspect_cell(1).expect("inspect").unwrap();
        assert_eq!(inspected.material(), Some(MaterialId::Sand));
        assert_eq!(inspected.aux, 0xfeed_beef);
        assert_eq!(simulation.inspect_cell(16).expect("OOB inspect"), None);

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

        let restored = GpuSimulation::from_snapshot(&context, &snapshot).expect("new restore");
        assert_eq!(restored.tick_count(), snapshot.tick());
        assert_eq!(restored.readback_for_test().unwrap(), snapshot.cells());
    }

    fn cell_bits(cell: &Cell) -> (u32, u32, u32, u32) {
        (
            cell.material_id,
            cell.flags_lifetime,
            cell.temperature.to_bits(),
            cell.aux,
        )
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
            _ => {}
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
}
