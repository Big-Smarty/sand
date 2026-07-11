//! Window-surface and TaskGraph presentation lifecycle.
//!
//! This module is the audited boundary for the unsafe TaskGraph compile,
//! execute, and draw contracts used by the Phase 2 fullscreen renderer.

use std::{
    any::Any,
    slice,
    sync::{Arc, Mutex},
};

use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use thiserror::Error;
use vulkano::{
    Validated, VulkanError,
    descriptor_set::{
        DescriptorBufferInfo, DescriptorSet, WriteDescriptorSet,
        allocator::StandardDescriptorSetAllocator,
    },
    device::Device,
    format::Format,
    image::ImageUsage,
    pipeline::{
        DynamicState, GraphicsPipeline, Pipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo,
        graphics::{
            GraphicsPipelineCreateInfo,
            color_blend::{ColorBlendAttachmentState, ColorBlendState},
            input_assembly::InputAssemblyState,
            multisample::MultisampleState,
            rasterization::RasterizationState,
            vertex_input::VertexInputState,
            viewport::{Viewport, ViewportState},
        },
    },
    render_pass::Subpass,
    swapchain::{ColorSpace, Surface, SurfaceCapabilities, Swapchain, SwapchainCreateInfo},
};
use vulkano_taskgraph::{
    ClearValues, Id, QueueFamilyType, Task, TaskContext, TaskResult,
    command_buffer::RecordingCommandBuffer,
    graph::{AttachmentInfo, CompileInfo, ExecutableTaskGraph, ExecuteError, TaskGraph},
    resource::{AccessTypes, Flight, ImageLayoutType, Resources},
    resource_map,
};

use super::{GpuContext, GpuSimulation, load_shader_module};

/// A failure while creating, resizing, or executing presentation resources.
#[derive(Debug, Error)]
pub enum PresentationError {
    /// Native surface creation failed.
    #[error("could not create Vulkan surface: {0}")]
    Surface(String),
    /// Surface capability discovery failed.
    #[error("could not query surface capabilities: {0}")]
    SurfaceCapabilities(String),
    /// Surface format discovery failed.
    #[error("could not query surface formats: {0}")]
    SurfaceFormats(String),
    /// The surface reported no usable image format.
    #[error("the Vulkan surface reported no formats")]
    NoSurfaceFormat,
    /// The surface cannot provide enough images for the configured flight.
    #[error("the surface supports at most {maximum} images, but the flight requires {required}")]
    InsufficientImages {
        /// Maximum image count reported by the surface.
        maximum: u32,
        /// Minimum image count required by the flight.
        required: u32,
    },
    /// Physical swapchain creation or recreation failed.
    #[error("could not create or recreate swapchain: {0}")]
    Swapchain(String),
    /// TaskGraph compilation failed.
    #[error("could not compile presentation task graph: {0}")]
    GraphCompile(String),
    /// The simulation was created from a different GPU context.
    #[error("simulation and presentation must share the same GPU context and flight")]
    MismatchedSimulationContext,
    /// The compiled graph did not expose the expected render subpass.
    #[error("compiled presentation graph did not expose its render subpass")]
    MissingSubpass,
    /// Shader loading or entry-point lookup failed.
    #[error("could not load presentation shader: {0}")]
    Shader(String),
    /// Graphics pipeline construction failed.
    #[error("could not create presentation pipeline: {0}")]
    Pipeline(String),
    /// The virtual-to-physical resource map could not be built.
    #[error("could not map presentation resources: {0}")]
    ResourceMap(String),
    /// Waiting for the oldest frame failed.
    #[error("could not wait for the presentation flight: {0}")]
    FlightWait(String),
    /// TaskGraph execution failed for a reason other than an out-of-date swapchain.
    #[error("could not execute presentation graph: {0}")]
    Execute(String),
}

/// Result of a requested presentation frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameOutcome {
    /// A fullscreen frame was submitted and presented.
    Presented,
    /// Rendering was skipped because one or both window dimensions were zero.
    SkippedZeroExtent,
    /// Acquire or presentation reported an out-of-date swapchain; recreation is queued.
    SwapchainOutOfDate,
}

/// Owns the physical swapchain and its compiled fullscreen TaskGraph.
pub struct Presentation {
    device: Arc<Device>,
    resources: Arc<Resources>,
    flight: Id<Flight>,
    execution_gate: Arc<Mutex<()>>,
    surface: Arc<Surface>,
    swapchain: Option<Id<Swapchain>>,
    format: Format,
    color_space: ColorSpace,
    virtual_swapchain: Id<Swapchain>,
    graph: ExecutableTaskGraph<PresentationWorld>,
    world: PresentationWorld,
    recreate_swapchain: bool,
}

struct PresentationWorld {
    viewport: Viewport,
    constants: sand_shared::SimPushConstants,
}

enum RecreateOutcome {
    Ready,
    ZeroExtent,
    OutOfDate,
}

impl Presentation {
    /// Creates a native surface, swapchain, virtual framebuffer, and compiled graph.
    ///
    /// `window` is retained by Vulkano's surface and must belong to the same
    /// display used to construct [`GpuContext::for_display`].
    pub fn from_window<W>(
        context: &GpuContext,
        simulation: &GpuSimulation,
        window: &Arc<W>,
        requested_extent: [u32; 2],
    ) -> Result<Self, PresentationError>
    where
        W: HasWindowHandle + HasDisplayHandle + Any + Send + Sync,
    {
        let surface = Surface::try_from_window(context.instance(), window)
            .map_err(|error| PresentationError::Surface(error.to_string()))?;
        Self::new(context, simulation, surface, requested_extent)
    }

    fn new(
        context: &GpuContext,
        simulation: &GpuSimulation,
        surface: Arc<Surface>,
        requested_extent: [u32; 2],
    ) -> Result<Self, PresentationError> {
        let source = simulation.render_source();
        if !Arc::ptr_eq(context.resources(), &source.resources)
            || context.flight() != source.flight
            || !Arc::ptr_eq(context.execution_gate(), &source.execution_gate)
        {
            return Err(PresentationError::MismatchedSimulationContext);
        }
        let capabilities = context
            .device()
            .physical_device()
            .surface_capabilities(&surface, &Default::default())
            .map_err(|error| PresentationError::SurfaceCapabilities(error.to_string()))?;
        let (format, color_space) = context
            .device()
            .physical_device()
            .surface_formats(&surface, &Default::default())
            .map_err(|error| PresentationError::SurfaceFormats(error.to_string()))?
            .first()
            .copied()
            .ok_or(PresentationError::NoSurfaceFormat)?;
        let flight_frames = context.resources().flight(context.flight()).frame_count();
        let extent = choose_extent(
            capabilities.current_extent,
            capabilities.min_image_extent,
            capabilities.max_image_extent,
            requested_extent,
        );
        let swapchain = extent
            .map(|extent| {
                create_physical_swapchain(
                    context.resources(),
                    &surface,
                    &capabilities,
                    flight_frames,
                    format,
                    color_space,
                    extent,
                )
            })
            .transpose()?
            .flatten();

        let mut task_graph = TaskGraph::new(context.resources());
        let virtual_swapchain = task_graph.add_swapchain(&SwapchainCreateInfo {
            image_format: format,
            image_color_space: color_space,
            image_usage: ImageUsage::COLOR_ATTACHMENT,
            ..Default::default()
        });
        let framebuffer = task_graph.add_framebuffer();
        let render_node = task_graph
            .create_task_node(
                "fullscreen presentation",
                QueueFamilyType::Graphics,
                FullscreenTask {
                    pipeline: None,
                    descriptor_set: None,
                    color_target: virtual_swapchain.current_image_id(),
                },
            )
            .framebuffer(framebuffer)
            .color_attachment(
                virtual_swapchain.current_image_id(),
                AccessTypes::COLOR_ATTACHMENT_WRITE,
                ImageLayoutType::Optimal,
                &AttachmentInfo {
                    clear: true,
                    ..Default::default()
                },
            )
            .buffer_access(source.cells, AccessTypes::FRAGMENT_SHADER_STORAGE_READ)
            .build();

        // SAFETY: the graph has one graphics node and one color-attachment
        // write, so there are no unordered conflicting accesses. The selected
        // queue supports graphics, belongs to this graph's device, and is also
        // the presentation queue. The flight belongs to the same Resources.
        let mut graph = unsafe {
            task_graph.compile(&CompileInfo {
                queues: &[context.queue()],
                present_queue: Some(context.queue()),
                flight_id: context.flight(),
                ..Default::default()
            })
        }
        .map_err(|error| PresentationError::GraphCompile(format!("{error:?}")))?;

        let node = graph
            .task_node_mut(render_node)
            .map_err(|_| PresentationError::MissingSubpass)?;
        let subpass = node
            .subpass()
            .cloned()
            .ok_or(PresentationError::MissingSubpass)?;
        let task = node
            .task_mut()
            .downcast_mut::<FullscreenTask>()
            .ok_or(PresentationError::MissingSubpass)?;
        let pipeline = create_pipeline(context, &subpass)?;
        let allocator = Arc::new(StandardDescriptorSetAllocator::new(
            context.device(),
            &Default::default(),
        ));
        let physical_cells = context.resources().buffer(source.cells).buffer().clone();
        let descriptor_set = DescriptorSet::new(
            &allocator,
            &pipeline.layout().set_layouts()[0],
            &[WriteDescriptorSet::buffer(
                0,
                &DescriptorBufferInfo {
                    buffer: Some(&physical_cells),
                    ..Default::default()
                },
            )],
            &[],
        )
        .map_err(|error| PresentationError::Pipeline(error.to_string()))?;
        task.pipeline = Some(pipeline);
        task.descriptor_set = Some(descriptor_set);

        Ok(Self {
            device: context.device().clone(),
            resources: context.resources().clone(),
            flight: context.flight(),
            execution_gate: context.execution_gate().clone(),
            surface,
            swapchain,
            format,
            color_space,
            virtual_swapchain,
            graph,
            world: PresentationWorld {
                viewport: Viewport {
                    offset: [0.0, 0.0],
                    extent: extent.unwrap_or([1, 1]).map(|value| value as f32),
                    min_depth: 0.0,
                    max_depth: 1.0,
                },
                constants: sand_shared::SimPushConstants {
                    width: source.width,
                    height: source.height,
                    ..Default::default()
                },
            },
            recreate_swapchain: swapchain.is_none(),
        })
    }

    /// Defers swapchain recreation until the next nonzero render request.
    pub fn request_resize(&mut self) {
        self.recreate_swapchain = true;
    }

    /// Waits, records the fullscreen draw, submits it, and presents it.
    pub fn render(
        &mut self,
        requested_extent: [u32; 2],
        pre_present_notify: impl FnOnce(),
    ) -> Result<FrameOutcome, PresentationError> {
        if requested_extent.contains(&0) {
            return Ok(FrameOutcome::SkippedZeroExtent);
        }

        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.resources
            .flight(self.flight)
            .wait(None)
            .map_err(|error| PresentationError::FlightWait(error.to_string()))?;
        if self.recreate_swapchain {
            match self.recreate(requested_extent)? {
                RecreateOutcome::Ready => {}
                RecreateOutcome::ZeroExtent => return Ok(FrameOutcome::SkippedZeroExtent),
                RecreateOutcome::OutOfDate => return Ok(FrameOutcome::SwapchainOutOfDate),
            }
        }
        let swapchain = self
            .swapchain
            .expect("a successful recreation installs a physical swapchain");
        let resource_map = resource_map!(
            &self.graph,
            self.virtual_swapchain => swapchain,
        )
        .map_err(|error| PresentationError::ResourceMap(error.to_string()))?;

        // SAFETY: this is the only graph and thread using the retained flight
        // or swapchain. The oldest frame was waited above and the resource map
        // is exhaustive. Physical swapchains are created here with the same
        // format, color space, color-attachment usage, and exclusive sharing as
        // the virtual swapchain, and the graph declares the complete access.
        match unsafe {
            self.graph
                .try_execute(resource_map, &self.world, pre_present_notify)
        } {
            Ok(()) => Ok(FrameOutcome::Presented),
            Err(Validated::Error(ExecuteError::Swapchain {
                error: VulkanError::OutOfDate,
                ..
            })) => {
                self.recreate_swapchain = true;
                Ok(FrameOutcome::SwapchainOutOfDate)
            }
            Err(error) => Err(PresentationError::Execute(error.to_string())),
        }
    }

    /// Waits for all submitted frames, used during graceful application exit.
    pub fn wait_idle(&self) -> Result<(), PresentationError> {
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.resources
            .wait_idle()
            .map_err(|error| PresentationError::FlightWait(error.to_string()))
    }

    fn recreate(
        &mut self,
        requested_extent: [u32; 2],
    ) -> Result<RecreateOutcome, PresentationError> {
        let capabilities = self
            .device
            .physical_device()
            .surface_capabilities(&self.surface, &Default::default())
            .map_err(|error| PresentationError::SurfaceCapabilities(error.to_string()))?;
        let extent = choose_extent(
            capabilities.current_extent,
            capabilities.min_image_extent,
            capabilities.max_image_extent,
            requested_extent,
        );
        let Some(extent) = extent else {
            return Ok(RecreateOutcome::ZeroExtent);
        };
        let next_swapchain = if let Some(swapchain) = self.swapchain {
            match self
                .resources
                .try_recreate_swapchain(swapchain, |create_info| SwapchainCreateInfo {
                    image_extent: extent,
                    ..*create_info
                }) {
                Ok(swapchain) => Some(swapchain),
                Err(Validated::Error(VulkanError::OutOfDate)) => {
                    // Vulkano retires the underlying old swapchain before the
                    // failed creation call. Remove its TaskGraph ID so the next
                    // frame creates a genuinely fresh swapchain instead of
                    // retrying recreation on a retired handle.
                    drop(
                        self.resources
                            .try_remove_swapchain(swapchain)
                            .map_err(|error| PresentationError::Swapchain(error.to_string()))?,
                    );
                    // This exceptional path pays for a device-idle wait so the
                    // presentation engine releases the retired generation and
                    // TaskGraph can reclaim its slot before a fresh creation.
                    self.resources
                        .wait_idle()
                        .map_err(|error| PresentationError::FlightWait(error.to_string()))?;
                    None
                }
                Err(error) => return Err(PresentationError::Swapchain(error.to_string())),
            }
        } else {
            let flight_frames = self.resources.flight(self.flight).frame_count();
            create_physical_swapchain(
                &self.resources,
                &self.surface,
                &capabilities,
                flight_frames,
                self.format,
                self.color_space,
                extent,
            )?
        };
        self.swapchain = next_swapchain;
        let Some(_) = self.swapchain else {
            return Ok(RecreateOutcome::OutOfDate);
        };
        self.world.viewport.extent = extent.map(|value| value as f32);
        self.recreate_swapchain = false;
        Ok(RecreateOutcome::Ready)
    }
}

fn choose_extent(
    current: Option<[u32; 2]>,
    minimum: [u32; 2],
    maximum: [u32; 2],
    requested: [u32; 2],
) -> Option<[u32; 2]> {
    let extent = current.unwrap_or_else(|| {
        [
            requested[0].clamp(minimum[0], maximum[0]),
            requested[1].clamp(minimum[1], maximum[1]),
        ]
    });
    (!extent.contains(&0)).then_some(extent)
}

fn create_physical_swapchain(
    resources: &Arc<Resources>,
    surface: &Arc<Surface>,
    capabilities: &SurfaceCapabilities,
    flight_frames: u32,
    format: Format,
    color_space: ColorSpace,
    extent: [u32; 2],
) -> Result<Option<Id<Swapchain>>, PresentationError> {
    let desired_images = capabilities.min_image_count.max(flight_frames + 1);
    let min_image_count = match capabilities.max_image_count {
        Some(maximum) if maximum < flight_frames => {
            return Err(PresentationError::InsufficientImages {
                maximum,
                required: flight_frames,
            });
        }
        Some(maximum) => desired_images.min(maximum),
        None => desired_images,
    };
    let composite_alpha = capabilities
        .supported_composite_alpha
        .into_iter()
        .next()
        .ok_or_else(|| {
            PresentationError::Swapchain("surface has no composite-alpha mode".into())
        })?;

    match resources.try_create_swapchain(
        surface,
        &SwapchainCreateInfo {
            min_image_count,
            image_format: format,
            image_color_space: color_space,
            image_extent: extent,
            image_usage: ImageUsage::COLOR_ATTACHMENT,
            composite_alpha,
            ..Default::default()
        },
    ) {
        Ok(swapchain) => Ok(Some(swapchain)),
        Err(Validated::Error(VulkanError::OutOfDate)) => Ok(None),
        Err(error) => Err(PresentationError::Swapchain(error.to_string())),
    }
}

fn create_pipeline(
    context: &GpuContext,
    subpass: &Subpass,
) -> Result<Arc<GraphicsPipeline>, PresentationError> {
    let module = load_shader_module(context.device())
        .map_err(|error| PresentationError::Shader(error.to_string()))?;
    let vertex = module
        .entry_point("fullscreen_vertex")
        .ok_or_else(|| PresentationError::Shader("missing fullscreen_vertex entry point".into()))?;
    let fragment = module
        .entry_point("present_cells_fragment")
        .ok_or_else(|| {
            PresentationError::Shader("missing present_cells_fragment entry point".into())
        })?;
    let stages = [
        PipelineShaderStageCreateInfo::new(&vertex),
        PipelineShaderStageCreateInfo::new(&fragment),
    ];
    let layout = PipelineLayout::from_stages(context.device(), &stages)
        .map_err(|error| PresentationError::Pipeline(error.to_string()))?;

    GraphicsPipeline::new(
        context.device(),
        None,
        &GraphicsPipelineCreateInfo {
            stages: &stages,
            vertex_input_state: Some(&VertexInputState::default()),
            input_assembly_state: Some(&InputAssemblyState::default()),
            viewport_state: Some(&ViewportState::default()),
            rasterization_state: Some(&RasterizationState::default()),
            multisample_state: Some(&MultisampleState::default()),
            color_blend_state: Some(&ColorBlendState {
                attachments: &[ColorBlendAttachmentState::default()],
                ..Default::default()
            }),
            dynamic_state: &[DynamicState::Viewport],
            subpass: Some(subpass.into()),
            ..GraphicsPipelineCreateInfo::new(&layout)
        },
    )
    .map_err(|error| PresentationError::Pipeline(error.to_string()))
}

struct FullscreenTask {
    pipeline: Option<Arc<GraphicsPipeline>>,
    descriptor_set: Option<Arc<DescriptorSet>>,
    color_target: Id<vulkano::image::Image>,
}

impl Task for FullscreenTask {
    type World = PresentationWorld;

    fn clear_values(&self, values: &mut ClearValues<'_>, _world: &Self::World) {
        values.set(self.color_target, [0.01, 0.02, 0.015, 1.0]);
    }

    unsafe fn execute(
        &self,
        command_buffer: &mut RecordingCommandBuffer<'_>,
        _task_context: &mut TaskContext<'_>,
        world: &Self::World,
    ) -> TaskResult {
        // SAFETY: viewport 0 is dynamic in the bound pipeline and the slice
        // contains one valid finite viewport matching the current swapchain.
        unsafe { command_buffer.set_viewport(0, slice::from_ref(&world.viewport)) };
        let pipeline = self
            .pipeline
            .as_ref()
            .expect("pipeline is installed immediately after graph compilation");
        // SAFETY: the pipeline was created for this task node's subpass and all
        // state it requires before drawing is supplied in this method.
        unsafe { command_buffer.bind_pipeline_graphics(pipeline) };
        // SAFETY: the shared 32-byte push constants match both shader stages'
        // reflected range and contain the retained simulation dimensions.
        unsafe { command_buffer.push_constants(pipeline.layout(), 0, &world.constants) };
        let descriptor_set = self
            .descriptor_set
            .as_ref()
            .expect("descriptor set is installed with the graphics pipeline");
        // SAFETY: set 0 uses the pipeline's reflected layout, names the exact
        // authoritative physical buffer declared by this node's fragment-read
        // access, has a full-range descriptor, and uses no dynamic offsets.
        unsafe {
            command_buffer.as_raw().bind_descriptor_sets(
                PipelineBindPoint::Graphics,
                pipeline.layout(),
                0,
                &[descriptor_set.as_raw()],
                &[],
            )
        };
        // SAFETY: the bound pipeline has no vertex inputs, uses triangle-list
        // assembly, and the rust-gpu vertex shader accepts indices 0 through 2.
        unsafe { command_buffer.draw(3, 1, 0, 0) };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use sand_shared::{EditCell, MaterialId, SimPushConstants};
    use vulkano::{
        buffer::{BufferCreateInfo, BufferUsage},
        descriptor_set::{
            DescriptorBufferInfo, DescriptorSet, WriteDescriptorSet,
            allocator::StandardDescriptorSetAllocator,
        },
        format::Format,
        image::{ImageCreateInfo, ImageUsage},
        memory::allocator::{AllocationCreateInfo, DeviceLayout, MemoryTypeFilter},
        pipeline::Pipeline,
    };
    use vulkano_taskgraph::{
        QueueFamilyType,
        command_buffer::CopyImageToBufferInfo,
        graph::{AttachmentInfo, CompileInfo, ResourceMap, TaskGraph},
        resource::{AccessTypes, HostAccessType, ImageLayoutType},
    };

    use crate::{EditBatch, SimulationConfig};

    use super::{
        FullscreenTask, GpuContext, GpuSimulation, PresentationWorld, choose_extent,
        create_pipeline,
    };

    #[test]
    fn extent_uses_surface_fixed_size() {
        assert_eq!(
            choose_extent(Some([800, 600]), [1, 1], [4096, 4096], [1280, 720]),
            Some([800, 600])
        );
    }

    #[test]
    fn extent_clamps_variable_surface_size() {
        assert_eq!(
            choose_extent(None, [320, 200], [1920, 1080], [100, 2000]),
            Some([320, 1080])
        );
    }

    #[test]
    fn extent_rejects_zero_fixed_surface_size() {
        assert_eq!(
            choose_extent(Some([0, 0]), [1, 1], [4096, 4096], [1, 1]),
            None
        );
    }

    #[test]
    fn offscreen_fragment_reads_authoritative_cells() {
        if std::env::var_os("SAND_GPU_TESTS").is_none() {
            eprintln!("skipping Vulkan integration test; set SAND_GPU_TESTS=1 to run it");
            return;
        }
        const WIDTH: u32 = 15;
        const HEIGHT: u32 = 3;
        let context = GpuContext::headless(super::super::GpuContextConfig {
            validation: true,
            ..Default::default()
        })
        .expect("GPU context");
        let mut simulation = GpuSimulation::new(
            &context,
            SimulationConfig {
                width: WIDTH,
                height: HEIGHT,
                seed: 0x5eed_0004,
            },
        )
        .expect("simulation");
        let mut materials = vec![MaterialId::Wall; (WIDTH * HEIGHT) as usize];
        let stripe = [
            MaterialId::Empty,
            MaterialId::Wall,
            MaterialId::Sand,
            MaterialId::Stone,
            MaterialId::Metal,
            MaterialId::Water,
            MaterialId::Oil,
            MaterialId::Smoke,
        ];
        for (slot, material) in stripe.into_iter().enumerate() {
            materials[WIDTH as usize + slot * 2] = material;
        }
        // A vertically asymmetric 2x2 corner catches row inversion in addition
        // to the horizontal eight-material stripe.
        materials[1] = MaterialId::Stone;
        materials[WIDTH as usize + 1] = MaterialId::Metal;
        simulation
            .step(&EditBatch {
                edits: materials
                    .iter()
                    .enumerate()
                    .map(|(index, &material)| EditCell {
                        index: index as u32,
                        material_id: material as u32,
                        sequence: index as u32,
                        ..Default::default()
                    })
                    .collect(),
            })
            .expect("seed stripe");

        let source = simulation.render_source();
        let resources = context.resources();
        let target = resources
            .create_image(
                &ImageCreateInfo {
                    format: Format::R8G8B8A8_UNORM,
                    extent: [WIDTH, HEIGHT, 1],
                    usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::TRANSFER_SRC,
                    ..Default::default()
                },
                &AllocationCreateInfo::default(),
            )
            .expect("offscreen image");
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
                DeviceLayout::new_unsized::<[u8]>((WIDTH * HEIGHT * 4) as u64).unwrap(),
            )
            .expect("pixel readback");

        let mut task_graph = TaskGraph::new(resources);
        let virtual_target = task_graph.add_image(&ImageCreateInfo {
            format: Format::R8G8B8A8_UNORM,
            extent: [WIDTH, HEIGHT, 1],
            usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::TRANSFER_SRC,
            ..Default::default()
        });
        let framebuffer = task_graph.add_framebuffer();
        let render_node = task_graph
            .create_task_node(
                "offscreen cell presentation",
                QueueFamilyType::Graphics,
                FullscreenTask {
                    pipeline: None,
                    descriptor_set: None,
                    color_target: virtual_target,
                },
            )
            .framebuffer(framebuffer)
            .color_attachment(
                virtual_target,
                AccessTypes::COLOR_ATTACHMENT_WRITE,
                ImageLayoutType::Optimal,
                &AttachmentInfo {
                    clear: true,
                    ..Default::default()
                },
            )
            .buffer_access(source.cells, AccessTypes::FRAGMENT_SHADER_STORAGE_READ)
            .build();
        // SAFETY: the graph has one graphics node; its image write and cell
        // fragment read are complete, compatible declarations on this context.
        let mut graph = unsafe {
            task_graph.compile(&CompileInfo {
                queues: &[context.queue()],
                present_queue: None,
                flight_id: context.flight(),
                ..Default::default()
            })
        }
        .expect("offscreen graph");
        let node = graph.task_node_mut(render_node).unwrap();
        let subpass = node.subpass().unwrap().clone();
        let pipeline = create_pipeline(&context, &subpass).expect("offscreen pipeline");
        let allocator = Arc::new(StandardDescriptorSetAllocator::new(
            context.device(),
            &Default::default(),
        ));
        let physical_cells = resources.buffer(source.cells).buffer().clone();
        let descriptor_set = DescriptorSet::new(
            &allocator,
            &pipeline.layout().set_layouts()[0],
            &[WriteDescriptorSet::buffer(
                0,
                &DescriptorBufferInfo {
                    buffer: Some(&physical_cells),
                    ..Default::default()
                },
            )],
            &[],
        )
        .expect("offscreen descriptor");
        let task = node.task_mut().downcast_mut::<FullscreenTask>().unwrap();
        task.pipeline = Some(pipeline);
        task.descriptor_set = Some(descriptor_set);
        let world = PresentationWorld {
            viewport: vulkano::pipeline::graphics::viewport::Viewport {
                offset: [0.0, 0.0],
                extent: [WIDTH as f32, HEIGHT as f32],
                min_depth: 0.0,
                max_depth: 1.0,
            },
            constants: SimPushConstants {
                width: WIDTH,
                height: HEIGHT,
                ..Default::default()
            },
        };

        let pixels = execute_offscreen(&context, &graph, &world, virtual_target, target, readback);
        let expected: Vec<u8> = materials
            .iter()
            .flat_map(|&material| hard_coded_color(material).to_le_bytes())
            .collect();
        assert_eq!(pixels, expected, "palette or row-major orientation drift");

        simulation
            .step(&EditBatch {
                edits: vec![EditCell {
                    index: WIDTH,
                    material_id: MaterialId::Stone as u32,
                    sequence: u32::MAX,
                    ..Default::default()
                }],
            })
            .expect("edit rendered cell");
        let changed = execute_offscreen(&context, &graph, &world, virtual_target, target, readback);
        assert_ne!(
            &changed[(WIDTH * 4) as usize..][..4],
            &pixels[(WIDTH * 4) as usize..][..4]
        );
        assert_eq!(
            &changed[(WIDTH * 4) as usize..][..4],
            &hard_coded_color(MaterialId::Stone).to_le_bytes(),
        );
    }

    fn hard_coded_color(material: MaterialId) -> u32 {
        match material {
            MaterialId::Empty => 0xFF14_0F0C,
            MaterialId::Wall => 0xFF5C_524C,
            MaterialId::Sand => 0xFF5A_B1D2,
            MaterialId::Stone => 0xFF70_6A64,
            MaterialId::Metal => 0xFFB4_A591,
            MaterialId::Water => 0xFFDC_732D,
            MaterialId::Oil => 0xFF23_7DB9,
            MaterialId::Smoke => 0xBE8C_827D,
            _ => 0xFFFF_00FF,
        }
    }

    fn execute_offscreen(
        context: &GpuContext,
        graph: &vulkano_taskgraph::graph::ExecutableTaskGraph<PresentationWorld>,
        world: &PresentationWorld,
        virtual_target: vulkano_taskgraph::Id<vulkano::image::Image>,
        target: vulkano_taskgraph::Id<vulkano::image::Image>,
        readback: vulkano_taskgraph::Id<vulkano::buffer::Buffer>,
    ) -> Vec<u8> {
        let resources = context.resources();
        resources.flight(context.flight()).wait(None).unwrap();
        let mut map = ResourceMap::new(graph).unwrap();
        map.insert_image(virtual_target, target).unwrap();
        // SAFETY: the oldest frame was waited, this test owns all resources,
        // the physical mapping is exhaustive, and graph declarations are complete.
        unsafe { graph.execute(map, world, || {}) }.unwrap();
        resources.flight(context.flight()).wait_idle().unwrap();
        // SAFETY: the rendered image is idle, both transfer accesses are
        // declared, usages are compatible, and the buffer exactly fits it.
        unsafe {
            vulkano_taskgraph::execute(
                context.queue(),
                resources,
                context.flight(),
                |command_buffer, _task_context| {
                    // SAFETY: source/destination are the exact declared IDs and
                    // the default region covers this single-mip color image.
                    command_buffer.copy_image_to_buffer(&CopyImageToBufferInfo {
                        src_image: target,
                        dst_buffer: readback,
                        ..Default::default()
                    });
                    Ok(())
                },
                [],
                [(readback, AccessTypes::COPY_TRANSFER_WRITE)],
                [(
                    target,
                    AccessTypes::COPY_TRANSFER_READ,
                    ImageLayoutType::Optimal,
                )],
            )
        }
        .unwrap();
        resources.flight(context.flight()).wait_idle().unwrap();
        let mut pixels = Vec::new();
        // SAFETY: transfer completion is waited and the only mapped access is
        // declared as a complete host read of the staging buffer.
        unsafe {
            vulkano_taskgraph::execute(
                context.queue(),
                resources,
                context.flight(),
                |_command_buffer, task_context| {
                    pixels = task_context.read_buffer::<[u8]>(readback, ..).to_vec();
                    Ok(())
                },
                [(readback, HostAccessType::Read)],
                [],
                [],
            )
        }
        .unwrap();
        pixels
    }
}
