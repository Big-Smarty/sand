//! Window-surface and TaskGraph presentation lifecycle.
//!
//! This module is the audited boundary for the unsafe TaskGraph compile,
//! execute, and draw contracts used by the Phase 2 fullscreen renderer.

use std::{
    any::Any,
    collections::BTreeMap,
    ops::Range,
    slice,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use thiserror::Error;
use vulkano::{
    Validated, VulkanError,
    buffer::{BufferCreateInfo, BufferUsage},
    descriptor_set::{
        DescriptorBufferInfo, DescriptorSet, WriteDescriptorSet,
        allocator::StandardDescriptorSetAllocator,
    },
    device::Device,
    format::Format,
    image::ImageUsage,
    memory::allocator::{AllocationCreateInfo, DeviceLayout, MemoryTypeFilter},
    pipeline::{
        DynamicState, GraphicsPipeline, Pipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo,
        graphics::{
            GraphicsPipelineCreateInfo,
            color_blend::{
                AttachmentBlend, BlendFactor, BlendOp, ColorBlendAttachmentState, ColorBlendState,
            },
            input_assembly::InputAssemblyState,
            multisample::MultisampleState,
            rasterization::RasterizationState,
            vertex_input::VertexInputState,
            viewport::{Scissor, Viewport, ViewportState},
        },
    },
    render_pass::Subpass,
    swapchain::{ColorSpace, Surface, SurfaceCapabilities, Swapchain, SwapchainCreateInfo},
};
use vulkano_taskgraph::{
    ClearValues, Id, QueueFamilyType, Task, TaskContext, TaskResult,
    command_buffer::RecordingCommandBuffer,
    graph::{AttachmentInfo, CompileInfo, ExecutableTaskGraph, ExecuteError, TaskGraph},
    resource::{AccessTypes, Flight, HostAccessType, ImageLayoutType, Resources},
    resource_map,
};

use super::{GpuContext, GpuSimulation, load_shader_module};

const MAX_OVERLAY_VERTICES: usize = 1_000_000;
const OVERLAY_ATLAS_SIDE: u32 = 4_096;
const MAX_OVERLAY_ATLAS_PIXELS: usize = OVERLAY_ATLAS_SIDE as usize * OVERLAY_ATLAS_SIDE as usize;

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
    /// A submitted state restore failed, so authoritative GPU state is uncertain.
    #[error("simulation state is poisoned after a submitted GPU operation failed")]
    Poisoned,
    /// Camera coordinates or scale were non-finite or non-positive.
    #[error(
        "camera center must be finite and physical pixels per cell must be finite and positive"
    )]
    InvalidCamera,
    /// The prepared overlay does not match the current physical target.
    #[error("overlay was prepared for {prepared:?}, current framebuffer is {actual:?}")]
    OverlayExtent {
        /// Extent used during overlay preparation.
        prepared: [u32; 2],
        /// Current physical framebuffer extent.
        actual: [u32; 2],
    },
}

/// Camera parameters consumed by direct cell presentation.
///
/// The center uses grid-cell coordinates and the scale is explicitly physical
/// pixels per cell. Callers that store logical points per cell must multiply by
/// the current window scale factor exactly once before updating presentation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PresentationCamera {
    /// Camera center in grid-cell coordinates.
    pub center: [f32; 2],
    /// Uniform scale in physical pixels per cell.
    pub physical_pixels_per_cell: f32,
}

/// Stable application texture key used by one prepared overlay frame.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum OverlayTextureId {
    /// Texture managed by egui.
    Managed(u64),
    /// Texture registered by the application.
    User(u64),
}

/// Sampling filter supported by the storage-buffer atlas shader.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OverlayFilter {
    /// Select the nearest atlas texel.
    Nearest,
    /// Bilinearly blend the four nearest atlas texels.
    Linear,
}

/// One owned premultiplied-sRGBA texture referenced by an overlay frame.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OverlayTexture {
    /// Stable texture key used by draw records.
    pub id: OverlayTextureId,
    /// Texture width and height.
    pub size: [u32; 2],
    /// Tightly packed RGBA8 bytes in top-to-bottom row order.
    pub rgba8: Vec<u8>,
    /// Clamp-to-edge sampling filter.
    pub filter: OverlayFilter,
}

/// One app-prepared overlay vertex with texture-local normalized UV.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverlayInputVertex {
    /// Position in egui logical points.
    pub position_points: [f32; 2],
    /// Texture-local normalized coordinates.
    pub uv: [f32; 2],
    /// Premultiplied sRGBA8 color.
    pub color_srgba_premultiplied: [u8; 4],
}

/// One ordered non-indexed overlay draw.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OverlayDraw {
    /// Texture sampled by this draw.
    pub texture_id: OverlayTextureId,
    /// Expanded vertex range in [`OverlayFrame::vertices`].
    pub vertices: Range<u32>,
    /// Physical-pixel scissor offset.
    pub scissor_offset: [u32; 2],
    /// Physical-pixel scissor extent.
    pub scissor_extent: [u32; 2],
}

/// Complete owned input for one overlay render.
#[derive(Clone, Debug, PartialEq)]
pub struct OverlayFrame {
    /// Physical pixels per egui logical point.
    pub pixels_per_point: f32,
    /// Physical target extent used when preparing scissors.
    pub framebuffer_extent: [u32; 2],
    /// Textures referenced by this frame.
    pub textures: Vec<OverlayTexture>,
    /// Expanded non-indexed vertices in painter order.
    pub vertices: Vec<OverlayInputVertex>,
    /// Ordered draws over `vertices`.
    pub draws: Vec<OverlayDraw>,
}

/// A rejected overlay packet or bounded atlas upload.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum OverlayError {
    /// Frame scale or extent is invalid.
    #[error("overlay pixels-per-point or framebuffer extent is invalid")]
    InvalidFrame,
    /// Geometry exceeds the fixed renderer capacity.
    #[error("overlay vertex count {requested} exceeds limit {limit}")]
    VertexCapacity {
        /// Submitted expanded vertex count.
        requested: usize,
        /// Fixed renderer limit.
        limit: usize,
    },
    /// A vertex or draw contains invalid coordinates/ranges.
    #[error("overlay geometry or scissor is invalid")]
    InvalidGeometry,
    /// A texture key is missing or duplicated.
    #[error("overlay texture {0:?} is missing or duplicated")]
    InvalidTexture(OverlayTextureId),
    /// A texture has invalid dimensions or byte length.
    #[error("overlay texture {0:?} has invalid dimensions or pixels")]
    InvalidTexturePixels(OverlayTextureId),
    /// Referenced textures do not fit the fixed atlas.
    #[error("overlay textures exceed the {side}x{side} atlas")]
    AtlasCapacity {
        /// Fixed square atlas side in texels.
        side: u32,
    },
}

/// Result of a requested presentation frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameOutcome {
    /// A material/field frame plus overlay was submitted and presented.
    Presented,
    /// Rendering was skipped because one or both window dimensions were zero.
    SkippedZeroExtent,
    /// Acquire or presentation reported an out-of-date swapchain; recreation is queued.
    SwapchainOutOfDate,
}

/// Owns the physical swapchain and its compiled Cell/air/overlay TaskGraph.
pub struct Presentation {
    device: Arc<Device>,
    resources: Arc<Resources>,
    flight: Id<Flight>,
    execution_gate: Arc<Mutex<()>>,
    poisoned: Arc<AtomicBool>,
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
    constants: sand_shared::PresentationPushConstants,
    overlay: PackedOverlayFrame,
}

#[derive(Clone, Debug, PartialEq)]
struct PackedOverlayDraw {
    vertices: Range<u32>,
    scissor: Scissor,
    linear_filter: bool,
}

#[derive(Clone, Debug, PartialEq)]
struct PackedOverlayFrame {
    source_extent: [u32; 2],
    pixels_per_point: f32,
    atlas_extent: [u32; 2],
    atlas: Vec<u32>,
    vertices: Vec<sand_shared::OverlayVertex>,
    draws: Vec<PackedOverlayDraw>,
}

impl Default for PackedOverlayFrame {
    fn default() -> Self {
        Self {
            source_extent: [1, 1],
            pixels_per_point: 1.0,
            atlas_extent: [1, 1],
            atlas: vec![0],
            vertices: Vec::new(),
            draws: Vec::new(),
        }
    }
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

        let overlay_vertices = context
            .resources()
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
                DeviceLayout::new_unsized::<[sand_shared::OverlayVertex]>(
                    MAX_OVERLAY_VERTICES as u64,
                )
                .ok_or_else(|| {
                    PresentationError::Pipeline("overlay vertex layout overflow".into())
                })?,
            )
            .map_err(|error| PresentationError::Pipeline(error.to_string()))?;
        let overlay_atlas = context
            .resources()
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
                DeviceLayout::new_unsized::<[u32]>(MAX_OVERLAY_ATLAS_PIXELS as u64).ok_or_else(
                    || PresentationError::Pipeline("overlay atlas layout overflow".into()),
                )?,
            )
            .map_err(|error| PresentationError::Pipeline(error.to_string()))?;

        let mut task_graph = TaskGraph::new(context.resources());
        task_graph.add_host_buffer_access(overlay_vertices, HostAccessType::Write);
        task_graph.add_host_buffer_access(overlay_atlas, HostAccessType::Write);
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
            .buffer_access(source.air, AccessTypes::FRAGMENT_SHADER_STORAGE_READ)
            .build();
        let overlay_node = task_graph
            .create_task_node(
                "egui overlay",
                QueueFamilyType::Graphics,
                OverlayTask {
                    pipeline: None,
                    descriptor_set: None,
                    vertices: overlay_vertices,
                    atlas: overlay_atlas,
                },
            )
            .framebuffer(framebuffer)
            .color_attachment(
                virtual_swapchain.current_image_id(),
                AccessTypes::COLOR_ATTACHMENT_READ | AccessTypes::COLOR_ATTACHMENT_WRITE,
                ImageLayoutType::Optimal,
                &AttachmentInfo::default(),
            )
            .buffer_access(overlay_vertices, AccessTypes::VERTEX_SHADER_STORAGE_READ)
            .buffer_access(overlay_atlas, AccessTypes::FRAGMENT_SHADER_STORAGE_READ)
            .build();
        task_graph
            .add_edge(render_node, overlay_node)
            .map_err(|error| PresentationError::GraphCompile(error.to_string()))?;

        // SAFETY: the explicit fullscreen -> overlay edge orders the only two
        // graphics nodes and their shared color attachment. Fullscreen declares
        // authoritative Cell and canonical-A fragment reads; overlay declares
        // vertex and atlas storage reads; both graph-wide overlay host writes
        // are declared. The selected queue supports graphics, belongs to this
        // graph's device, and is also the presentation queue. The flight belongs
        // to the same Resources.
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
        let physical_air = context.resources().buffer(source.air).buffer().clone();
        let descriptor_set = DescriptorSet::new(
            &allocator,
            &pipeline.layout().set_layouts()[0],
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
                        buffer: Some(&physical_air),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| PresentationError::Pipeline(error.to_string()))?;
        task.pipeline = Some(pipeline);
        task.descriptor_set = Some(descriptor_set);

        let overlay_graph_node = graph
            .task_node_mut(overlay_node)
            .map_err(|_| PresentationError::MissingSubpass)?;
        let overlay_subpass = overlay_graph_node
            .subpass()
            .cloned()
            .ok_or(PresentationError::MissingSubpass)?;
        let overlay_pipeline = create_overlay_pipeline(context, &overlay_subpass)?;
        let physical_overlay_vertices = context
            .resources()
            .buffer(overlay_vertices)
            .buffer()
            .clone();
        let physical_overlay_atlas = context.resources().buffer(overlay_atlas).buffer().clone();
        let overlay_descriptor_set = DescriptorSet::new(
            &allocator,
            &overlay_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_overlay_vertices),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&physical_overlay_atlas),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .map_err(|error| PresentationError::Pipeline(error.to_string()))?;
        let overlay_task = overlay_graph_node
            .task_mut()
            .downcast_mut::<OverlayTask>()
            .ok_or(PresentationError::MissingSubpass)?;
        overlay_task.pipeline = Some(overlay_pipeline);
        overlay_task.descriptor_set = Some(overlay_descriptor_set);

        Ok(Self {
            device: context.device().clone(),
            resources: context.resources().clone(),
            flight: context.flight(),
            execution_gate: context.execution_gate().clone(),
            poisoned: source.poisoned,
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
                constants: sand_shared::PresentationPushConstants {
                    grid_width: source.width,
                    grid_height: source.height,
                    framebuffer_width: extent.unwrap_or([1, 1])[0],
                    framebuffer_height: extent.unwrap_or([1, 1])[1],
                    center_x: source.width as f32 * 0.5,
                    center_y: source.height as f32 * 0.5,
                    physical_pixels_per_cell: 1.0,
                    field_mode: 0,
                },
                overlay: PackedOverlayFrame::default(),
            },
            recreate_swapchain: swapchain.is_none(),
        })
    }

    /// Defers swapchain recreation until the next nonzero render request.
    pub fn request_resize(&mut self) {
        self.recreate_swapchain = true;
    }

    /// Updates the camera used by subsequent presentation frames.
    pub fn set_camera(&mut self, camera: PresentationCamera) -> Result<(), PresentationError> {
        if !camera.center[0].is_finite()
            || !camera.center[1].is_finite()
            || !camera.physical_pixels_per_cell.is_finite()
            || camera.physical_pixels_per_cell <= 0.0
        {
            return Err(PresentationError::InvalidCamera);
        }
        self.world.constants.center_x = camera.center[0];
        self.world.constants.center_y = camera.center[1];
        self.world.constants.physical_pixels_per_cell = camera.physical_pixels_per_cell;
        Ok(())
    }

    /// Selects the direct GPU field visualization used by subsequent frames.
    ///
    /// Unknown values intentionally fall back to the material palette in the
    /// shader, matching [`sand_shared::presentation_cell_color`].
    pub fn set_field_mode(&mut self, field_mode: u32) {
        self.world.constants.field_mode = field_mode;
    }

    /// Validates, atlas-packs, and retains an owned overlay for the next frame.
    pub fn set_overlay_frame(&mut self, frame: OverlayFrame) -> Result<(), OverlayError> {
        self.world.overlay = pack_overlay_frame(frame)?;
        Ok(())
    }

    /// Clears all overlay draws while retaining the fixed GPU allocations.
    pub fn clear_overlay(&mut self) {
        self.world.overlay = PackedOverlayFrame::default();
    }

    /// Waits, records the selected material/air field and overlay, then presents.
    pub fn render(
        &mut self,
        requested_extent: [u32; 2],
        pre_present_notify: impl FnOnce(),
    ) -> Result<FrameOutcome, PresentationError> {
        let gate = self.execution_gate.clone();
        let _execution = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if self.poisoned.load(Ordering::Acquire) {
            return Err(PresentationError::Poisoned);
        }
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
        let actual_extent = [
            self.world.constants.framebuffer_width,
            self.world.constants.framebuffer_height,
        ];
        if !self.world.overlay.draws.is_empty() && self.world.overlay.source_extent != actual_extent
        {
            return Err(PresentationError::OverlayExtent {
                prepared: self.world.overlay.source_extent,
                actual: actual_extent,
            });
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
        // is exhaustive. The shared poison flag was checked while holding the
        // same execution gate used by every simulation submission. Physical
        // swapchains are created here with the same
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
        self.world.constants.framebuffer_width = extent[0];
        self.world.constants.framebuffer_height = extent[1];
        self.recreate_swapchain = false;
        Ok(RecreateOutcome::Ready)
    }
}

#[derive(Clone, Copy)]
struct AtlasPlacement {
    origin: [u32; 2],
    size: [u32; 2],
    filter: OverlayFilter,
}

fn pack_overlay_frame(frame: OverlayFrame) -> Result<PackedOverlayFrame, OverlayError> {
    if !frame.pixels_per_point.is_finite()
        || frame.pixels_per_point <= 0.0
        || frame.framebuffer_extent.contains(&0)
    {
        return Err(OverlayError::InvalidFrame);
    }
    if frame.vertices.len() > MAX_OVERLAY_VERTICES {
        return Err(OverlayError::VertexCapacity {
            requested: frame.vertices.len(),
            limit: MAX_OVERLAY_VERTICES,
        });
    }

    let mut textures = frame.textures.iter().collect::<Vec<_>>();
    textures.sort_by_key(|texture| texture.id);
    let mut placements = BTreeMap::new();
    let mut cursor = [0_u32, 0_u32];
    let mut row_height = 0_u32;
    for texture in &textures {
        let expected = (texture.size[0] as usize)
            .checked_mul(texture.size[1] as usize)
            .and_then(|pixels| pixels.checked_mul(4));
        if texture.size.contains(&0) || expected != Some(texture.rgba8.len()) {
            return Err(OverlayError::InvalidTexturePixels(texture.id));
        }
        if placements.contains_key(&texture.id) {
            return Err(OverlayError::InvalidTexture(texture.id));
        }
        let allocated = [
            texture.size[0].checked_add(2),
            texture.size[1].checked_add(2),
        ];
        let (Some(width), Some(height)) = (allocated[0], allocated[1]) else {
            return Err(OverlayError::AtlasCapacity {
                side: OVERLAY_ATLAS_SIDE,
            });
        };
        if width > OVERLAY_ATLAS_SIDE || height > OVERLAY_ATLAS_SIDE {
            return Err(OverlayError::AtlasCapacity {
                side: OVERLAY_ATLAS_SIDE,
            });
        }
        if cursor[0] + width > OVERLAY_ATLAS_SIDE {
            cursor[0] = 0;
            cursor[1] = cursor[1]
                .checked_add(row_height)
                .ok_or(OverlayError::AtlasCapacity {
                    side: OVERLAY_ATLAS_SIDE,
                })?;
            row_height = 0;
        }
        if cursor[1] + height > OVERLAY_ATLAS_SIDE {
            return Err(OverlayError::AtlasCapacity {
                side: OVERLAY_ATLAS_SIDE,
            });
        }
        placements.insert(
            texture.id,
            AtlasPlacement {
                origin: [cursor[0] + 1, cursor[1] + 1],
                size: texture.size,
                filter: texture.filter,
            },
        );
        cursor[0] += width;
        row_height = row_height.max(height);
    }
    let atlas_height = (cursor[1] + row_height).max(1);
    let mut atlas = vec![0_u32; OVERLAY_ATLAS_SIDE as usize * atlas_height as usize];
    for texture in textures {
        let placement = placements[&texture.id];
        for dy in 0..placement.size[1] + 2 {
            let source_y = dy.saturating_sub(1).min(placement.size[1] - 1);
            for dx in 0..placement.size[0] + 2 {
                let source_x = dx.saturating_sub(1).min(placement.size[0] - 1);
                let source = ((source_y * placement.size[0] + source_x) * 4) as usize;
                let destination_x = placement.origin[0] - 1 + dx;
                let destination_y = placement.origin[1] - 1 + dy;
                let destination = (destination_y * OVERLAY_ATLAS_SIDE + destination_x) as usize;
                atlas[destination] = u32::from_le_bytes(
                    texture.rgba8[source..source + 4]
                        .try_into()
                        .expect("validated RGBA texel"),
                );
            }
        }
    }

    let mut vertices = frame
        .vertices
        .iter()
        .map(|vertex| sand_shared::OverlayVertex {
            position_points: vertex.position_points,
            atlas_uv: vertex.uv,
            color_rgba8: u32::from_le_bytes(vertex.color_srgba_premultiplied),
        })
        .collect::<Vec<_>>();
    let mut owners = vec![None; vertices.len()];
    let mut draws = Vec::with_capacity(frame.draws.len());
    for draw in frame.draws {
        let start = draw.vertices.start as usize;
        let end = draw.vertices.end as usize;
        let placement = placements
            .get(&draw.texture_id)
            .copied()
            .ok_or(OverlayError::InvalidTexture(draw.texture_id))?;
        let scissor_end = [
            draw.scissor_offset[0].checked_add(draw.scissor_extent[0]),
            draw.scissor_offset[1].checked_add(draw.scissor_extent[1]),
        ];
        if start > end
            || end > vertices.len()
            || !(end - start).is_multiple_of(3)
            || scissor_end[0].is_none_or(|value| value > frame.framebuffer_extent[0])
            || scissor_end[1].is_none_or(|value| value > frame.framebuffer_extent[1])
        {
            return Err(OverlayError::InvalidGeometry);
        }
        for index in start..end {
            let input = frame.vertices[index];
            if !input.position_points[0].is_finite()
                || !input.position_points[1].is_finite()
                || !input.uv[0].is_finite()
                || !input.uv[1].is_finite()
                || owners[index].is_some_and(|owner| owner != draw.texture_id)
            {
                return Err(OverlayError::InvalidGeometry);
            }
            owners[index] = Some(draw.texture_id);
            let uv = [input.uv[0].clamp(0.0, 1.0), input.uv[1].clamp(0.0, 1.0)];
            vertices[index].atlas_uv = [
                (placement.origin[0] as f32 + uv[0] * placement.size[0] as f32)
                    / OVERLAY_ATLAS_SIDE as f32,
                (placement.origin[1] as f32 + uv[1] * placement.size[1] as f32)
                    / atlas_height as f32,
            ];
        }
        if start != end && !draw.scissor_extent.contains(&0) {
            draws.push(PackedOverlayDraw {
                vertices: draw.vertices,
                scissor: Scissor {
                    offset: draw.scissor_offset,
                    extent: draw.scissor_extent,
                },
                linear_filter: placement.filter == OverlayFilter::Linear,
            });
        }
    }
    Ok(PackedOverlayFrame {
        source_extent: frame.framebuffer_extent,
        pixels_per_point: frame.pixels_per_point,
        atlas_extent: [OVERLAY_ATLAS_SIDE, atlas_height],
        atlas,
        vertices,
        draws,
    })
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

fn create_overlay_pipeline(
    context: &GpuContext,
    subpass: &Subpass,
) -> Result<Arc<GraphicsPipeline>, PresentationError> {
    let module = load_shader_module(context.device())
        .map_err(|error| PresentationError::Shader(error.to_string()))?;
    let vertex = module
        .entry_point("overlay_vertex")
        .ok_or_else(|| PresentationError::Shader("missing overlay_vertex entry point".into()))?;
    let fragment = module
        .entry_point("overlay_fragment")
        .ok_or_else(|| PresentationError::Shader("missing overlay_fragment entry point".into()))?;
    let stages = [
        PipelineShaderStageCreateInfo::new(&vertex),
        PipelineShaderStageCreateInfo::new(&fragment),
    ];
    let layout = PipelineLayout::from_stages(context.device(), &stages)
        .map_err(|error| PresentationError::Pipeline(error.to_string()))?;
    let premultiplied = AttachmentBlend {
        src_color_blend_factor: BlendFactor::One,
        dst_color_blend_factor: BlendFactor::OneMinusSrcAlpha,
        color_blend_op: BlendOp::Add,
        src_alpha_blend_factor: BlendFactor::One,
        dst_alpha_blend_factor: BlendFactor::OneMinusSrcAlpha,
        alpha_blend_op: BlendOp::Add,
    };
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
                attachments: &[ColorBlendAttachmentState {
                    blend: Some(premultiplied),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            dynamic_state: &[DynamicState::Viewport, DynamicState::Scissor],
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
        // SAFETY: set 0 uses the pipeline's reflected layout; both full-range
        // descriptors name the exact authoritative Cell and AirCell buffers
        // declared by this node's fragment-read accesses, with no dynamic
        // offsets.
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

struct OverlayTask {
    pipeline: Option<Arc<GraphicsPipeline>>,
    descriptor_set: Option<Arc<DescriptorSet>>,
    vertices: Id<vulkano::buffer::Buffer>,
    atlas: Id<vulkano::buffer::Buffer>,
}

impl Task for OverlayTask {
    type World = PresentationWorld;

    unsafe fn execute(
        &self,
        command_buffer: &mut RecordingCommandBuffer<'_>,
        task_context: &mut TaskContext<'_>,
        world: &Self::World,
    ) -> TaskResult {
        let overlay = &world.overlay;
        if overlay.draws.is_empty() {
            return Ok(());
        }
        let vertex_bytes = std::mem::size_of_val(overlay.vertices.as_slice()) as u64;
        task_context
            .write_buffer::<[sand_shared::OverlayVertex]>(self.vertices, ..vertex_bytes)
            .copy_from_slice(&overlay.vertices);
        let atlas_bytes = std::mem::size_of_val(overlay.atlas.as_slice()) as u64;
        task_context
            .write_buffer::<[u32]>(self.atlas, ..atlas_bytes)
            .copy_from_slice(&overlay.atlas);

        let pipeline = self
            .pipeline
            .as_ref()
            .expect("overlay pipeline installed after graph compilation");
        // SAFETY: the pipeline belongs to this compiled subpass and all dynamic
        // state is supplied below before each draw.
        unsafe { command_buffer.bind_pipeline_graphics(pipeline) };
        // SAFETY: viewport zero is dynamic and exactly matches the target.
        unsafe { command_buffer.set_viewport(0, slice::from_ref(&world.viewport)) };
        let descriptor_set = self
            .descriptor_set
            .as_ref()
            .expect("overlay descriptor installed with pipeline");
        // SAFETY: both full-range storage descriptors name the exact physical
        // buffers represented by this task's declared storage-read IDs.
        unsafe {
            command_buffer.as_raw().bind_descriptor_sets(
                PipelineBindPoint::Graphics,
                pipeline.layout(),
                0,
                &[descriptor_set.as_raw()],
                &[],
            )
        };
        for draw in &overlay.draws {
            let constants = sand_shared::OverlayPushConstants {
                framebuffer_width: world.constants.framebuffer_width,
                framebuffer_height: world.constants.framebuffer_height,
                atlas_width: overlay.atlas_extent[0],
                atlas_height: overlay.atlas_extent[1],
                pixels_per_point: overlay.pixels_per_point,
                linear_filter: u32::from(draw.linear_filter),
                reserved0: 0,
                reserved1: 0,
            };
            // SAFETY: the reflected 32-byte range is shared by both overlay stages.
            unsafe { command_buffer.push_constants(pipeline.layout(), 0, &constants) };
            // SAFETY: the prevalidated physical scissor is nonempty and lies
            // completely inside the current framebuffer.
            unsafe { command_buffer.set_scissor(0, slice::from_ref(&draw.scissor)) };
            // SAFETY: app preparation expanded a triangle list; this range was
            // validated against the uploaded storage prefix and vertex_index
            // directly indexes that same prefix.
            unsafe {
                command_buffer.draw(
                    draw.vertices.end - draw.vertices.start,
                    1,
                    draw.vertices.start,
                    0,
                )
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use sand_shared::{
        AirCell, EditCell, FIELD_MODE_AMBIENT_TEMPERATURE, FIELD_MODE_PRESSURE,
        FIELD_MODE_VELOCITY, MaterialId, PRESENTATION_BACKGROUND_RGBA8, PresentationPushConstants,
        encode_fan_aux,
    };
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
    #[cfg(target_os = "linux")]
    use winit::{
        application::ApplicationHandler,
        dpi::LogicalSize,
        event::WindowEvent,
        event_loop::{ActiveEventLoop, EventLoop},
        platform::{wayland::EventLoopBuilderExtWayland, x11::EventLoopBuilderExtX11},
        window::{Window, WindowId},
    };

    #[cfg(target_os = "linux")]
    use crate::persistence::Snapshot;
    use crate::{EditBatch, SimulationConfig};

    use super::{
        FullscreenTask, GpuContext, GpuSimulation, OverlayDraw, OverlayError, OverlayFilter,
        OverlayFrame, OverlayInputVertex, OverlayTask, OverlayTexture, OverlayTextureId,
        PackedOverlayFrame, PresentationWorld, choose_extent, create_overlay_pipeline,
        create_pipeline, pack_overlay_frame,
    };
    #[cfg(target_os = "linux")]
    use super::{Presentation, PresentationCamera, PresentationError};

    fn overlay_triangle() -> OverlayFrame {
        OverlayFrame {
            pixels_per_point: 2.0,
            framebuffer_extent: [20, 10],
            textures: vec![OverlayTexture {
                id: OverlayTextureId::Managed(0),
                size: [1, 1],
                rgba8: vec![10, 20, 30, 128],
                filter: OverlayFilter::Linear,
            }],
            vertices: vec![
                OverlayInputVertex {
                    position_points: [1.0, 1.0],
                    uv: [0.0, 0.0],
                    color_srgba_premultiplied: [255; 4],
                },
                OverlayInputVertex {
                    position_points: [4.0, 1.0],
                    uv: [1.0, 0.0],
                    color_srgba_premultiplied: [255; 4],
                },
                OverlayInputVertex {
                    position_points: [1.0, 4.0],
                    uv: [0.0, 1.0],
                    color_srgba_premultiplied: [255; 4],
                },
            ],
            draws: vec![OverlayDraw {
                texture_id: OverlayTextureId::Managed(0),
                vertices: 0..3,
                scissor_offset: [2, 1],
                scissor_extent: [8, 7],
            }],
        }
    }

    #[test]
    fn overlay_pack_is_bounded_deterministic_and_guttered() {
        let packed = pack_overlay_frame(overlay_triangle()).unwrap();
        assert_eq!(packed.source_extent, [20, 10]);
        assert_eq!(packed.pixels_per_point, 2.0);
        assert_eq!(packed.atlas_extent, [4096, 3]);
        assert_eq!(packed.atlas[0], u32::from_le_bytes([10, 20, 30, 128]));
        assert_eq!(packed.atlas[1], packed.atlas[0]);
        assert_eq!(packed.atlas[4096], packed.atlas[0]);
        assert_eq!(packed.draws.len(), 1);
        assert!(packed.draws[0].linear_filter);
        assert_eq!(packed.draws[0].scissor.offset, [2, 1]);
        assert_eq!(packed.draws[0].vertices, 0..3);
        assert_eq!(packed.vertices[0].position_points, [1.0, 1.0]);
        assert_eq!(packed.vertices[0].color_rgba8, u32::MAX);
        assert_eq!(packed.vertices[0].atlas_uv, [1.0 / 4096.0, 1.0 / 3.0]);
    }

    #[test]
    fn overlay_pack_rejects_bad_pixels_and_scissors() {
        let mut bad_pixels = overlay_triangle();
        bad_pixels.textures[0].rgba8.pop();
        assert_eq!(
            pack_overlay_frame(bad_pixels),
            Err(OverlayError::InvalidTexturePixels(
                OverlayTextureId::Managed(0)
            ))
        );

        let mut bad_scissor = overlay_triangle();
        bad_scissor.draws[0].scissor_extent = [19, 10];
        assert_eq!(
            pack_overlay_frame(bad_scissor),
            Err(OverlayError::InvalidGeometry)
        );
    }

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

    #[cfg(target_os = "linux")]
    struct PoisonedPresentationTestApp {
        context: Option<GpuContext>,
        simulation: Option<GpuSimulation>,
        candidate: Snapshot,
        window: Option<Arc<Window>>,
        presentation: Option<Presentation>,
        assertions_completed: bool,
        cleaned_up_in_exiting: bool,
    }

    #[cfg(target_os = "linux")]
    impl ApplicationHandler for PoisonedPresentationTestApp {
        fn resumed(&mut self, event_loop: &ActiveEventLoop) {
            if self.window.is_some() {
                return;
            }
            let window = Arc::new(
                event_loop
                    .create_window(
                        Window::default_attributes()
                            .with_title("Sand poisoned-presentation test")
                            .with_visible(false)
                            .with_inner_size(LogicalSize::new(64.0, 64.0)),
                    )
                    .expect("hidden poison-test window"),
            );
            let size = window.inner_size();
            let extent = [size.width.max(1), size.height.max(1)];
            let context = self.context.as_ref().expect("test context");
            let simulation = self.simulation.as_mut().expect("test simulation");
            let mut presentation = Presentation::from_window(context, simulation, &window, extent)
                .expect("poison-test presentation");

            simulation.inject_post_submission_restore_failure_for_test();
            assert!(matches!(
                simulation.restore_snapshot(&self.candidate),
                Err(super::super::SimulationError::Execute(_))
            ));

            presentation
                .set_camera(PresentationCamera {
                    center: [4.0, 4.0],
                    physical_pixels_per_cell: 2.0,
                })
                .expect("CPU-only camera setter remains usable after poisoning");
            presentation.set_field_mode(FIELD_MODE_PRESSURE);
            let notify_window = window.clone();
            assert!(matches!(
                presentation.render(extent, move || notify_window.pre_present_notify()),
                Err(PresentationError::Poisoned)
            ));
            presentation
                .wait_idle()
                .expect("cleanup wait remains usable after poisoning");

            self.window = Some(window);
            self.presentation = Some(presentation);
            self.assertions_completed = true;
            event_loop.exit();
        }

        fn window_event(
            &mut self,
            _event_loop: &ActiveEventLoop,
            _window_id: WindowId,
            _event: WindowEvent,
        ) {
        }

        fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
            if let Some(presentation) = self.presentation.take() {
                presentation
                    .wait_idle()
                    .expect("poison-test presentation cleanup");
                drop(presentation);
            }
            self.window.take();
            self.simulation.take();
            self.context.take();
            self.cleaned_up_in_exiting = true;
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn poisoned_restore_rejects_actual_presentation_render_and_allows_cleanup() {
        if std::env::var_os("SAND_GPU_TESTS").is_none() {
            eprintln!("skipping Vulkan integration test; set SAND_GPU_TESTS=1 to run it");
            return;
        }
        if std::env::var_os("WAYLAND_DISPLAY").is_none() && std::env::var_os("DISPLAY").is_none() {
            eprintln!("skipping presentation poison test; no Linux display is available");
            return;
        }

        let mut builder = EventLoop::<()>::builder();
        EventLoopBuilderExtWayland::with_any_thread(&mut builder, true);
        EventLoopBuilderExtX11::with_any_thread(&mut builder, true);
        let event_loop = match builder.build() {
            Ok(event_loop) => event_loop,
            Err(error) => {
                eprintln!("skipping presentation poison test; display is unavailable: {error}");
                return;
            }
        };
        let context = GpuContext::for_display(
            super::super::GpuContextConfig {
                validation: true,
                ..Default::default()
            },
            &event_loop,
        )
        .expect("validation-enabled display GPU context");
        let simulation = GpuSimulation::new(
            &context,
            SimulationConfig {
                width: 8,
                height: 8,
                seed: 0x5eed_7007,
            },
        )
        .expect("poison-test simulation");
        let candidate = Snapshot::new(
            8,
            8,
            0xdead_beef,
            99,
            vec![sand_shared::Cell::default(); 8 * 8],
        )
        .expect("poison-test restore candidate");
        let mut app = PoisonedPresentationTestApp {
            context: Some(context),
            simulation: Some(simulation),
            candidate,
            window: None,
            presentation: None,
            assertions_completed: false,
            cleaned_up_in_exiting: false,
        };

        event_loop
            .run_app(&mut app)
            .expect("poison-test event loop");
        assert!(app.assertions_completed);
        assert!(app.cleaned_up_in_exiting);
        assert!(app.presentation.is_none());
        assert!(app.window.is_none());
        assert!(app.simulation.is_none());
        assert!(app.context.is_none());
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
        let overlay_vertices = resources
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
                DeviceLayout::new_unsized::<[sand_shared::OverlayVertex]>(6).unwrap(),
            )
            .expect("overlay vertices");
        let overlay_atlas = resources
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
                DeviceLayout::new_unsized::<[u32]>(4096 * 3).unwrap(),
            )
            .expect("overlay atlas");

        let mut task_graph = TaskGraph::new(resources);
        task_graph.add_host_buffer_access(overlay_vertices, HostAccessType::Write);
        task_graph.add_host_buffer_access(overlay_atlas, HostAccessType::Write);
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
            .buffer_access(source.air, AccessTypes::FRAGMENT_SHADER_STORAGE_READ)
            .build();
        let overlay_node = task_graph
            .create_task_node(
                "offscreen overlay",
                QueueFamilyType::Graphics,
                OverlayTask {
                    pipeline: None,
                    descriptor_set: None,
                    vertices: overlay_vertices,
                    atlas: overlay_atlas,
                },
            )
            .framebuffer(framebuffer)
            .color_attachment(
                virtual_target,
                AccessTypes::COLOR_ATTACHMENT_READ | AccessTypes::COLOR_ATTACHMENT_WRITE,
                ImageLayoutType::Optimal,
                &AttachmentInfo::default(),
            )
            .buffer_access(overlay_vertices, AccessTypes::VERTEX_SHADER_STORAGE_READ)
            .buffer_access(overlay_atlas, AccessTypes::FRAGMENT_SHADER_STORAGE_READ)
            .build();
        task_graph.add_edge(render_node, overlay_node).unwrap();
        // SAFETY: the explicit edge orders both graphics nodes; image
        // read/write, cell/overlay storage reads, and both host writes are
        // complete compatible declarations on this context.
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
        let physical_air = resources.buffer(source.air).buffer().clone();
        let descriptor_set = DescriptorSet::new(
            &allocator,
            &pipeline.layout().set_layouts()[0],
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
                        buffer: Some(&physical_air),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .expect("offscreen descriptor");
        let task = node.task_mut().downcast_mut::<FullscreenTask>().unwrap();
        task.pipeline = Some(pipeline);
        task.descriptor_set = Some(descriptor_set);
        let overlay_graph_node = graph.task_node_mut(overlay_node).unwrap();
        let overlay_subpass = overlay_graph_node.subpass().unwrap().clone();
        let overlay_pipeline =
            create_overlay_pipeline(&context, &overlay_subpass).expect("overlay pipeline");
        let overlay_descriptor = DescriptorSet::new(
            &allocator,
            &overlay_pipeline.layout().set_layouts()[0],
            &[
                WriteDescriptorSet::buffer(
                    0,
                    &DescriptorBufferInfo {
                        buffer: Some(&resources.buffer(overlay_vertices).buffer().clone()),
                        ..Default::default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    1,
                    &DescriptorBufferInfo {
                        buffer: Some(&resources.buffer(overlay_atlas).buffer().clone()),
                        ..Default::default()
                    },
                ),
            ],
            &[],
        )
        .expect("overlay descriptor");
        let overlay_task = overlay_graph_node
            .task_mut()
            .downcast_mut::<OverlayTask>()
            .unwrap();
        overlay_task.pipeline = Some(overlay_pipeline);
        overlay_task.descriptor_set = Some(overlay_descriptor);
        let mut world = PresentationWorld {
            viewport: vulkano::pipeline::graphics::viewport::Viewport {
                offset: [0.0, 0.0],
                extent: [WIDTH as f32, HEIGHT as f32],
                min_depth: 0.0,
                max_depth: 1.0,
            },
            constants: PresentationPushConstants {
                grid_width: WIDTH,
                grid_height: HEIGHT,
                framebuffer_width: WIDTH,
                framebuffer_height: HEIGHT,
                center_x: WIDTH as f32 * 0.5,
                center_y: HEIGHT as f32 * 0.5,
                physical_pixels_per_cell: 1.0,
                field_mode: 0,
            },
            overlay: PackedOverlayFrame::default(),
        };

        let pixels = execute_offscreen(&context, &graph, &world, virtual_target, target, readback);
        let expected: Vec<u8> = materials
            .iter()
            .flat_map(|&material| hard_coded_color(material).to_le_bytes())
            .collect();
        assert_eq!(pixels, expected, "palette or row-major orientation drift");

        world.constants.center_x = 1.0;
        world.constants.center_y = 1.0;
        world.constants.physical_pixels_per_cell = 2.0;
        let camera_pixels =
            execute_offscreen(&context, &graph, &world, virtual_target, target, readback);
        assert_eq!(
            &camera_pixels[..4],
            &PRESENTATION_BACKGROUND_RGBA8.to_le_bytes(),
            "camera must draw the fixed background outside the grid",
        );
        assert_eq!(
            &camera_pixels[((WIDTH + 7) * 4) as usize..][..4],
            &hard_coded_color(MaterialId::Metal).to_le_bytes(),
            "camera center must sample the expected row-major cell",
        );
        world.constants.center_x = WIDTH as f32 * 0.5;
        world.constants.center_y = HEIGHT as f32 * 0.5;
        world.constants.physical_pixels_per_cell = 1.0;

        world.overlay = pack_overlay_frame(OverlayFrame {
            pixels_per_point: 1.0,
            framebuffer_extent: [WIDTH, HEIGHT],
            textures: vec![OverlayTexture {
                id: OverlayTextureId::Managed(0),
                size: [1, 1],
                rgba8: vec![128, 0, 0, 128],
                filter: OverlayFilter::Nearest,
            }],
            vertices: vec![
                overlay_vertex([0.0, 0.0]),
                overlay_vertex([4.0, 0.0]),
                overlay_vertex([0.0, 3.0]),
                overlay_vertex([0.0, 3.0]),
                overlay_vertex([4.0, 0.0]),
                overlay_vertex([4.0, 3.0]),
            ],
            draws: vec![OverlayDraw {
                texture_id: OverlayTextureId::Managed(0),
                vertices: 0..6,
                scissor_offset: [1, 0],
                scissor_extent: [2, HEIGHT],
            }],
        })
        .unwrap();
        let overlay_pixels =
            execute_offscreen(&context, &graph, &world, virtual_target, target, readback);
        assert_eq!(&overlay_pixels[..4], &pixels[..4], "scissor left edge");
        assert_eq!(
            &overlay_pixels[(3 * 4) as usize..][..4],
            &pixels[(3 * 4) as usize..][..4],
            "scissor right edge",
        );
        let destination = hard_coded_color(MaterialId::Stone).to_le_bytes();
        let expected_blend = [
            128_u8.saturating_add(((destination[0] as u16 * 127 + 127) / 255) as u8),
            ((destination[1] as u16 * 127 + 127) / 255) as u8,
            ((destination[2] as u16 * 127 + 127) / 255) as u8,
            255,
        ];
        assert_eq!(
            &overlay_pixels[4..8],
            &expected_blend,
            "premultiplied atlas sample must blend over cells",
        );
        world.overlay = PackedOverlayFrame::default();

        let field_y = 2;
        simulation
            .apply_edits(&EditBatch {
                edits: [
                    (4, MaterialId::Empty, 0),
                    (5, MaterialId::Empty, 0),
                    (6, MaterialId::Wall, encode_fan_aux(1.0, -1.0)),
                    (7, MaterialId::Wall, 0),
                    (8, MaterialId::Empty, 0),
                ]
                .into_iter()
                .enumerate()
                .map(|(sequence, (x, material, parameter))| EditCell {
                    index: field_y * WIDTH + x,
                    material_id: material as u32,
                    parameter,
                    sequence: sequence as u32,
                })
                .collect(),
            })
            .expect("seed field presentation cells");
        let mut air = vec![AirCell::default(); simulation.air_dimensions().count as usize];
        air[1] = AirCell {
            pressure: 4.0,
            velocity_x: -2.0,
            velocity_y: 4.0,
            ambient_temperature: 1_000.0,
        };
        air[2] = AirCell {
            pressure: -4.0,
            velocity_x: 4.0,
            velocity_y: -2.0,
            ambient_temperature: -100.0,
        };
        simulation
            .overwrite_air_for_test(&air)
            .expect("seed canonical presentation air");

        world.constants.field_mode = FIELD_MODE_PRESSURE;
        let pressure =
            execute_offscreen(&context, &graph, &world, virtual_target, target, readback);
        assert_eq!(pixel_at(&pressure, WIDTH, 4, field_y), [128, 0, 0, 255]);
        assert_eq!(
            pixel_at(&pressure, WIDTH, 5, field_y),
            pixel_at(&pressure, WIDTH, 4, field_y),
            "fine cells in one 4x4 coarse block must sample the same air",
        );
        assert_eq!(pixel_at(&pressure, WIDTH, 8, field_y), [0, 0, 128, 255]);
        assert_eq!(
            pixel_at(&pressure, WIDTH, 6, field_y),
            [0x40, 0xc0, 0xff, 0xff],
            "tagged fans override every field palette",
        );
        assert_eq!(
            pixel_at(&pressure, WIDTH, 7, field_y),
            hard_coded_color(MaterialId::Wall).to_le_bytes(),
            "ordinary Walls override every field palette",
        );

        world.constants.field_mode = FIELD_MODE_VELOCITY;
        let velocity =
            execute_offscreen(&context, &graph, &world, virtual_target, target, readback);
        assert_eq!(pixel_at(&velocity, WIDTH, 4, field_y), [128, 128, 255, 255]);
        assert_eq!(pixel_at(&velocity, WIDTH, 8, field_y), [255, 0, 128, 255]);

        world.constants.field_mode = FIELD_MODE_AMBIENT_TEMPERATURE;
        let ambient = execute_offscreen(&context, &graph, &world, virtual_target, target, readback);
        assert_eq!(pixel_at(&ambient, WIDTH, 4, field_y), [255, 128, 0, 255]);
        assert_eq!(pixel_at(&ambient, WIDTH, 8, field_y), [0, 0, 128, 255]);

        world.constants.field_mode = u32::MAX;
        let fallback =
            execute_offscreen(&context, &graph, &world, virtual_target, target, readback);
        assert_eq!(
            pixel_at(&fallback, WIDTH, 4, field_y),
            hard_coded_color(MaterialId::Empty).to_le_bytes(),
            "unknown field modes must fall back to materials",
        );
        world.constants.field_mode = 0;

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

    fn pixel_at(pixels: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let offset = ((y * width + x) * 4) as usize;
        pixels[offset..offset + 4].try_into().unwrap()
    }

    fn overlay_vertex(position_points: [f32; 2]) -> OverlayInputVertex {
        OverlayInputVertex {
            position_points,
            uv: [0.5, 0.5],
            color_srgba_premultiplied: [255; 4],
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
