//! Vulkan device and TaskGraph resource ownership.
//!
//! A [`GpuContext`] owns the one `vulkano_taskgraph::resource::Resources`
//! collection permitted for its Vulkan device. Keeping that ownership in one
//! place prevents independent subsystems from creating competing
//! synchronization state for the same buffers and images.

use std::{
    num::NonZeroU32,
    sync::{Arc, Mutex},
};

use raw_window_handle::HasDisplayHandle;
use thiserror::Error;
use vulkano::{
    VulkanLibrary,
    device::{
        Device, DeviceCreateInfo, DeviceExtensions, DeviceFeatures, Queue, QueueCreateInfo,
        QueueFlags, physical::PhysicalDeviceType,
    },
    instance::{
        Instance, InstanceCreateFlags, InstanceCreateInfo, InstanceExtensions,
        debug::ValidationFeatureEnable,
    },
    swapchain::Surface,
};
use vulkano_taskgraph::{
    Id,
    resource::{Flight, Resources, ResourcesCreateInfo},
};

const VALIDATION_LAYER: &str = "VK_LAYER_KHRONOS_validation";

/// Vulkan initialization options shared by headless tests and the application.
#[derive(Clone, Copy, Debug)]
pub struct GpuContextConfig {
    /// Enable the Khronos validation layer and synchronization validation.
    pub validation: bool,
    /// Maximum number of CPU frames that may be submitted ahead of the GPU.
    pub frames_in_flight: NonZeroU32,
}

impl Default for GpuContextConfig {
    fn default() -> Self {
        Self {
            validation: cfg!(debug_assertions),
            // One frame minimizes input latency and makes synchronization bugs
            // easier to diagnose during the early simulation phases.
            frames_in_flight: NonZeroU32::MIN,
        }
    }
}

/// A failure while constructing the Vulkan/TaskGraph ownership root.
#[derive(Debug, Error)]
pub enum GpuInitError {
    /// The platform Vulkan loader could not be opened.
    #[error("could not load Vulkan: {0}")]
    Loader(String),
    /// Vulkan instance layer enumeration failed.
    #[error("could not enumerate Vulkan layers: {0}")]
    LayerEnumeration(String),
    /// Validation was requested but the Khronos validation layer is absent.
    #[error("validation requested but {VALIDATION_LAYER} is unavailable")]
    ValidationUnavailable,
    /// Required window-system Vulkan extensions could not be determined.
    #[error("could not determine display extensions: {0}")]
    DisplayExtensions(String),
    /// Vulkan instance creation failed.
    #[error("could not create Vulkan instance: {0}")]
    Instance(String),
    /// Physical-device enumeration failed.
    #[error("could not enumerate Vulkan physical devices: {0}")]
    PhysicalDevices(String),
    /// No physical device met the required feature, extension, and queue constraints.
    #[error(
        "no Vulkan device supports the required graphics, compute, and presentation capabilities"
    )]
    NoSuitableDevice,
    /// Logical-device creation failed.
    #[error("could not create Vulkan device: {0}")]
    Device(String),
    /// TaskGraph resource tracking initialization failed.
    #[error("could not create TaskGraph resources: {0}")]
    Resources(String),
    /// TaskGraph flight creation failed.
    #[error("could not create TaskGraph flight: {0}")]
    Flight(String),
}

/// Owns the Vulkan instance, device, queue, TaskGraph resources, and flight.
///
/// Construct one context for the process. Vulkano TaskGraph permits only one
/// [`Resources`] collection for a given device, because that collection owns
/// the authoritative synchronization state for every registered resource.
#[derive(Debug)]
pub struct GpuContext {
    instance: Arc<Instance>,
    device: Arc<Device>,
    queue: Arc<Queue>,
    resources: Arc<Resources>,
    flight: Id<Flight>,
    execution_gate: Arc<Mutex<()>>,
}

impl GpuContext {
    /// Creates a compute-capable context that does not require presentation.
    pub fn headless(config: GpuContextConfig) -> Result<Self, GpuInitError> {
        Self::create(
            config,
            InstanceExtensions::empty(),
            DeviceExtensions::empty(),
            |_physical, _family| true,
        )
    }

    /// Creates a graphics/compute context that can present to `display`.
    ///
    /// The actual surface is intentionally created later, after winit creates a
    /// window. Queue presentation support is checked against the display here.
    pub fn for_display(
        config: GpuContextConfig,
        display: &impl HasDisplayHandle,
    ) -> Result<Self, GpuInitError> {
        let instance_extensions = Surface::try_required_extensions(display)
            .map_err(|error| GpuInitError::DisplayExtensions(error.to_string()))?;
        let device_extensions = DeviceExtensions {
            khr_swapchain: true,
            ..DeviceExtensions::empty()
        };

        Self::create(
            config,
            instance_extensions,
            device_extensions,
            |physical, family| {
                physical
                    .try_presentation_support(family, display)
                    .unwrap_or(false)
            },
        )
    }

    fn create(
        config: GpuContextConfig,
        mut instance_extensions: InstanceExtensions,
        device_extensions: DeviceExtensions,
        supports_presentation: impl Fn(&vulkano::device::physical::PhysicalDevice, u32) -> bool,
    ) -> Result<Self, GpuInitError> {
        // SAFETY: this loads the platform Vulkan implementation. Vulkano's
        // Instance retains the returned Arc<VulkanLibrary>, so its entry points
        // remain loaded for every instance-derived object's lifetime.
        let library = unsafe { VulkanLibrary::new() }
            .map_err(|error| GpuInitError::Loader(error.to_string()))?;

        let mut enabled_layers = Vec::new();
        let mut validation_features = Vec::new();
        if config.validation {
            let available = library
                .layer_properties()
                .map_err(|error| GpuInitError::LayerEnumeration(error.to_string()))?
                .any(|layer| layer.name() == VALIDATION_LAYER);
            if !available {
                return Err(GpuInitError::ValidationUnavailable);
            }
            enabled_layers.push(VALIDATION_LAYER);
            validation_features.push(ValidationFeatureEnable::SynchronizationValidation);
            instance_extensions.ext_validation_features = true;
        }

        let instance = Instance::try_new(
            &library,
            &InstanceCreateInfo {
                flags: InstanceCreateFlags::ENUMERATE_PORTABILITY,
                enabled_layers: &enabled_layers,
                enabled_extensions: &instance_extensions,
                enabled_validation_features: &validation_features,
                ..Default::default()
            },
        )
        .map_err(|error| GpuInitError::Instance(error.to_string()))?;

        let required_features = DeviceFeatures {
            vulkan_memory_model: true,
            ..DeviceFeatures::empty()
        };
        let (physical, queue_family_index) = instance
            .enumerate_physical_devices()
            .map_err(|error| GpuInitError::PhysicalDevices(error.to_string()))?
            .filter(|physical| physical.supported_extensions().contains(&device_extensions))
            .filter(|physical| physical.supported_features().contains(&required_features))
            .filter_map(|physical| {
                let family = physical
                    .queue_family_properties()
                    .iter()
                    .enumerate()
                    .find(|(index, properties)| {
                        properties
                            .queue_flags
                            .contains(QueueFlags::GRAPHICS | QueueFlags::COMPUTE)
                            && supports_presentation(&physical, *index as u32)
                    })
                    .map(|(index, _)| index as u32)?;
                Some((physical, family))
            })
            .min_by_key(|(physical, _)| match physical.properties().device_type {
                PhysicalDeviceType::DiscreteGpu => 0,
                PhysicalDeviceType::IntegratedGpu => 1,
                PhysicalDeviceType::VirtualGpu => 2,
                PhysicalDeviceType::Cpu => 3,
                PhysicalDeviceType::Other => 4,
                _ => 5,
            })
            .ok_or(GpuInitError::NoSuitableDevice)?;

        let (device, mut queues) = Device::try_new(
            &physical,
            &DeviceCreateInfo {
                enabled_extensions: &device_extensions,
                enabled_features: &required_features,
                queue_create_infos: &[QueueCreateInfo {
                    queue_family_index,
                    ..Default::default()
                }],
                ..Default::default()
            },
        )
        .map_err(|error| GpuInitError::Device(error.to_string()))?;
        let queue = queues.next().ok_or(GpuInitError::NoSuitableDevice)?;

        // These bounded slot-map capacities are comfortably above the planned
        // graph while avoiding TaskGraph's very large generic defaults.
        let resources = Resources::try_new(
            &device,
            &ResourcesCreateInfo {
                max_buffers: 4_096,
                max_images: 4_096,
                max_swapchains: 8,
                max_flights: 8,
                ..Default::default()
            },
        )
        .map_err(|error| GpuInitError::Resources(error.to_string()))?;
        let flight = resources
            .create_flight(config.frames_in_flight.get())
            .map_err(|error| GpuInitError::Flight(error.to_string()))?;

        tracing::info!(
            device = %physical.properties().device_name,
            device_type = ?physical.properties().device_type,
            queue_family_index,
            frames_in_flight = config.frames_in_flight.get(),
            validation = config.validation,
            "initialized Vulkan TaskGraph context"
        );

        Ok(Self {
            instance,
            device,
            queue,
            resources,
            flight,
            execution_gate: Arc::new(Mutex::new(())),
        })
    }

    /// Returns the Vulkan instance used to create surfaces.
    pub fn instance(&self) -> &Arc<Instance> {
        &self.instance
    }

    /// Returns the selected logical device.
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// Returns the graphics/compute queue used by compiled task graphs.
    pub fn queue(&self) -> &Arc<Queue> {
        &self.queue
    }

    /// Returns the device's sole TaskGraph resource collection.
    pub fn resources(&self) -> &Arc<Resources> {
        &self.resources
    }

    /// Returns the flight used for frame pacing and deferred destruction.
    pub fn flight(&self) -> Id<Flight> {
        self.flight
    }

    pub(crate) fn execution_gate(&self) -> &Arc<Mutex<()>> {
        &self.execution_gate
    }
}
