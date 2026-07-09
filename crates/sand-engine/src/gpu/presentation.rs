//! Window-surface and TaskGraph presentation lifecycle.
//!
//! This module is the audited boundary for the unsafe TaskGraph compile,
//! execute, and draw contracts used by the Phase 2 fullscreen renderer.

use std::{any::Any, slice, sync::Arc};

use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use thiserror::Error;
use vulkano::{
    Validated, VulkanError,
    device::Device,
    format::Format,
    image::ImageUsage,
    pipeline::{
        DynamicState, GraphicsPipeline, PipelineLayout, PipelineShaderStageCreateInfo,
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

use super::{GpuContext, load_shader_module};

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
        window: &Arc<W>,
        requested_extent: [u32; 2],
    ) -> Result<Self, PresentationError>
    where
        W: HasWindowHandle + HasDisplayHandle + Any + Send + Sync,
    {
        let surface = Surface::try_from_window(context.instance(), window)
            .map_err(|error| PresentationError::Surface(error.to_string()))?;
        Self::new(context, surface, requested_extent)
    }

    fn new(
        context: &GpuContext,
        surface: Arc<Surface>,
        requested_extent: [u32; 2],
    ) -> Result<Self, PresentationError> {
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
                    swapchain: virtual_swapchain,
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
        task.pipeline = Some(create_pipeline(context, &subpass)?);

        Ok(Self {
            device: context.device().clone(),
            resources: context.resources().clone(),
            flight: context.flight(),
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
        .entry_point("presentation_test_fragment")
        .ok_or_else(|| {
            PresentationError::Shader("missing presentation_test_fragment entry point".into())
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
    swapchain: Id<Swapchain>,
}

impl Task for FullscreenTask {
    type World = PresentationWorld;

    fn clear_values(&self, values: &mut ClearValues<'_>, _world: &Self::World) {
        values.set(self.swapchain.current_image_id(), [0.01, 0.02, 0.015, 1.0]);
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
        // SAFETY: the bound pipeline has no vertex inputs, uses triangle-list
        // assembly, and the rust-gpu vertex shader accepts indices 0 through 2.
        unsafe { command_buffer.draw(3, 1, 0, 0) };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::choose_extent;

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
}
