//! Authoritative GPU cell grid and ordered Phase 3 matter graph.

use std::{mem::size_of, slice, sync::Arc};

use sand_shared::{Cell, EditCell, MaterialId, SimPushConstants};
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
    #[cfg(test)]
    queue: Arc<vulkano::device::Queue>,
    flight: Id<vulkano_taskgraph::resource::Flight>,
    #[cfg(test)]
    cells: Id<Buffer>,
    #[cfg(test)]
    readback: Id<Buffer>,
    graph: ExecutableTaskGraph<SimulationWorld>,
    world: SimulationWorld,
    cell_count: u32,
    tick: u32,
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
                    usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_SRC,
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
        #[cfg(test)]
        let readback = resources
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

        let module = super::load_shader_module(context.device())
            .map_err(|error| SimulationError::Create(error.to_string()))?;
        let edit_pipeline = create_compute_pipeline(context, &module, "apply_edits")?;
        let matter_pipeline = create_compute_pipeline(context, &module, "matter_partition")?;
        let allocator = Arc::new(StandardDescriptorSetAllocator::new(
            context.device(),
            &Default::default(),
        ));
        let physical_cells = resources.buffer(cells).buffer().clone();
        let physical_edits = resources.buffer(edits).buffer().clone();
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

        let mut task_graph = TaskGraph::new(resources);
        task_graph.add_host_buffer_access(edits, HostAccessType::Write);
        let edit_node = task_graph
            .create_task_node(
                "apply coalesced edits",
                QueueFamilyType::Compute,
                ComputeTask {
                    pipeline: edit_pipeline,
                    descriptor_set: edit_set,
                    kind: ComputeKind::Edits,
                    edit_buffer: Some(edits),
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
                        edit_buffer: None,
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

        // SAFETY: every node uses the context's compute-capable queue and only
        // accesses buffers from the same Resources collection. Conflicting
        // cell accesses are totally ordered edit -> partition 0 -> 1 -> 2 -> 3.
        let graph = unsafe {
            task_graph.compile(&CompileInfo {
                queues: &[context.queue()],
                present_queue: None,
                flight_id: context.flight(),
                ..Default::default()
            })
        }
        .map_err(|error| SimulationError::Create(format!("{error:?}")))?;

        let mut simulation = Self {
            resources: resources.clone(),
            #[cfg(test)]
            queue: context.queue().clone(),
            flight: context.flight(),
            #[cfg(test)]
            cells,
            #[cfg(test)]
            readback,
            graph,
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

    /// Uploads a coalesced edit batch and executes all four ordered partitions.
    pub fn step(&mut self, edits: &EditBatch) -> Result<(), SimulationError> {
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

    /// Returns the number of completed simulation ticks.
    pub const fn tick_count(&self) -> u32 {
        self.tick
    }

    /// Reads the authoritative cells after waiting idle for differential tests.
    ///
    /// This deliberately compiles a separate declared host-read graph and is
    /// not part of the production frame path.
    #[doc(hidden)]
    #[cfg(test)]
    pub fn readback_for_test(&self) -> Result<Vec<Cell>, SimulationError> {
        use vulkano_taskgraph::command_buffer::CopyBufferInfo;

        self.resources
            .flight(self.flight)
            .wait_idle()
            .map_err(|error| SimulationError::FlightWait(error.to_string()))?;
        let readback = self.readback;
        // SAFETY: both buffers belong to this Resources collection, have the
        // required transfer usages and identical Cell-sized layouts, the
        // simulation flight is idle, and the complete copy accesses are declared.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |command_buffer, _context| {
                    // SAFETY: source and destination are the exact declared
                    // buffers; default regions copy their equal complete sizes.
                    command_buffer.copy_buffer(&CopyBufferInfo {
                        src_buffer: self.cells,
                        dst_buffer: readback,
                        ..Default::default()
                    });
                    Ok(())
                },
                [],
                [
                    (self.cells, AccessTypes::COPY_TRANSFER_READ),
                    (readback, AccessTypes::COPY_TRANSFER_WRITE),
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
        // SAFETY: the simulation flight is idle, this call is the sole access
        // to the grid, and the complete mapped host read is declared here.
        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight,
                |_command_buffer, context| {
                    output = context.read_buffer::<[Cell]>(readback, ..).to_vec();
                    Ok(())
                },
                [(readback, HostAccessType::Read)],
                [],
                [],
            )
        }
        .map_err(|error| SimulationError::Execute(error.to_string()))?;
        Ok(output)
    }
}

impl Drop for GpuSimulation {
    fn drop(&mut self) {
        // Raw-bound descriptors and pipelines stored in the graph must outlive
        // every submitted command that references them. Keep the owner alive
        // until its single flight is idle; drop cannot report device failure.
        let _ = self.resources.flight(self.flight).wait_idle();
    }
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
}

struct ComputeTask {
    pipeline: Arc<ComputePipeline>,
    descriptor_set: Arc<DescriptorSet>,
    kind: ComputeKind,
    edit_buffer: Option<Id<Buffer>>,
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
        };
        if groups[0] == 0 || groups[1] == 0 {
            return Ok(());
        }
        if matches!(self.kind, ComputeKind::Edits) {
            let byte_len = (world.edits.len() * size_of::<EditCell>()) as u64;
            let mapped = context.write_buffer::<[EditCell]>(self.edit_buffer(), ..byte_len);
            mapped.copy_from_slice(&world.edits);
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
    fn edit_buffer(&self) -> Id<Buffer> {
        // The ID is needed for TaskContext's declared host write. Only the edit
        // task calls this helper; the descriptor itself intentionally does not
        // expose its bound resource IDs.
        match self.kind {
            ComputeKind::Edits => self
                .edit_buffer
                .expect("edit task always carries its upload buffer"),
            ComputeKind::Matter(_) => unreachable!("matter tasks do not upload edits"),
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
    fn gpu_matches_scalar_phase_three_scenarios() {
        if std::env::var_os("SAND_GPU_TESTS").is_none() {
            eprintln!("skipping Vulkan integration test; set SAND_GPU_TESTS=1 to run it");
            return;
        }

        rejects_unsafe_context_and_dispatch_configs();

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
            }
            assert_eq!(
                gpu.readback_for_test().expect("readback"),
                cpu.cells(),
                "{name}"
            );
            assert_conserved(name, &cells, cpu.cells());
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

        vec![
            ("hourglass", 8, 8, hourglass, 8),
            ("competing grains", 4, 5, competing, 5),
            ("boundaries", 6, 4, boundary, 5),
            ("odd dimensions", 5, 7, odd, 6),
            ("tiny", 1, 1, vec![MaterialId::Sand], 2),
        ]
    }

    fn assert_conserved(name: &str, before: &[MaterialId], after: &[Cell]) {
        for material in [MaterialId::Empty, MaterialId::Wall, MaterialId::Sand] {
            assert_eq!(
                before.iter().filter(|&&value| value == material).count(),
                after
                    .iter()
                    .filter(|cell| cell.material() == Some(material))
                    .count(),
                "material conservation failed for {name} and {material:?}",
            );
        }
    }
}
