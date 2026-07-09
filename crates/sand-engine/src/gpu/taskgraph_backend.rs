//! Containment boundary for Vulkano TaskGraph's experimental unsafe contracts.
//!
//! The executable probe is added in Phase 1 after the exact pinned APIs have
//! been compiled from source. No unsafe call may escape this module.

/// Exact Vulkano source revision whose invariants this module implements.
#[allow(dead_code)]
pub const VULKANO_REVISION: &str = "de25be62563a856f5139e27bcd4d7b721ee807a3";

#[cfg(test)]
mod tests {
    use std::{slice, sync::Arc};
    use vulkano::{
        VulkanLibrary,
        buffer::{BufferCreateInfo, BufferUsage},
        descriptor_set::{
            DescriptorBufferInfo, DescriptorSet, WriteDescriptorSet,
            allocator::StandardDescriptorSetAllocator,
        },
        device::{Device, DeviceCreateInfo, DeviceFeatures, QueueCreateInfo, QueueFlags},
        instance::{
            Instance, InstanceCreateFlags, InstanceCreateInfo, InstanceExtensions,
            debug::ValidationFeatureEnable,
        },
        memory::allocator::{AllocationCreateInfo, DeviceLayout, MemoryTypeFilter},
        pipeline::{
            ComputePipeline, Pipeline, PipelineBindPoint, PipelineLayout,
            PipelineShaderStageCreateInfo, compute::ComputePipelineCreateInfo,
        },
        shader::{ShaderModule, ShaderModuleCreateInfo, spirv::bytes_to_words},
    };
    use vulkano_taskgraph::resource::{
        AccessTypes, HostAccessType, Resources, ResourcesCreateInfo,
    };

    #[test]
    fn rust_gpu_module_dispatches_through_taskgraph() {
        if std::env::var_os("SAND_GPU_TESTS").is_none() {
            eprintln!("skipping Vulkan integration test; set SAND_GPU_TESTS=1 to run it");
            return;
        }
        // SAFETY: the process loads the system Vulkan loader and does not unload it while any
        // instance-derived object exists.
        let library = unsafe { VulkanLibrary::new() }.expect("Vulkan loader");
        let instance_extensions = InstanceExtensions {
            ext_validation_features: true,
            ..InstanceExtensions::empty()
        };
        let instance = Instance::new(
            &library,
            &InstanceCreateInfo {
                flags: InstanceCreateFlags::ENUMERATE_PORTABILITY,
                enabled_layers: &["VK_LAYER_KHRONOS_validation"],
                enabled_extensions: &instance_extensions,
                enabled_validation_features: &[ValidationFeatureEnable::SynchronizationValidation],
                ..Default::default()
            },
        )
        .expect("instance");
        let (physical, family) = instance
            .enumerate_physical_devices()
            .expect("enumerate")
            .find_map(|p| {
                p.queue_family_properties()
                    .iter()
                    .position(|q| q.queue_flags.intersects(QueueFlags::COMPUTE))
                    .map(|i| (p, i as u32))
            })
            .expect("compute device");
        let (device, mut queues) = Device::new(
            &physical,
            &DeviceCreateInfo {
                enabled_features: &DeviceFeatures {
                    vulkan_memory_model: true,
                    ..DeviceFeatures::empty()
                },
                queue_create_infos: &[QueueCreateInfo {
                    queue_family_index: family,
                    ..Default::default()
                }],
                ..Default::default()
            },
        )
        .expect("device");
        let queue = queues.next().expect("queue");
        let resources =
            Resources::new(&device, &ResourcesCreateInfo::default()).expect("resources");
        let flight = resources.create_flight(1).expect("flight");
        let buffer = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::STORAGE_BUFFER,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                        | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                    ..Default::default()
                },
                DeviceLayout::new_unsized::<[u32]>(64).expect("layout"),
            )
            .expect("buffer");

        let words = bytes_to_words(include_bytes!(
            "../../../../assets/shaders/generated/sand_shaders.spv"
        ))
        .expect("SPIR-V words");
        // SAFETY: xtask validates these pinned, committed bytes with spirv-val before they are accepted.
        let module = unsafe { ShaderModule::new(&device, &ShaderModuleCreateInfo::new(&words)) }
            .expect("shader module");
        let entry = module.entry_point("probe_increment").expect("entry point");
        let stage = PipelineShaderStageCreateInfo::new(&entry);
        let layout = PipelineLayout::from_stages(&device, slice::from_ref(&stage)).expect("layout");
        let pipeline = ComputePipeline::new(
            &device,
            None,
            &ComputePipelineCreateInfo::new(stage, &layout),
        )
        .expect("pipeline");
        let allocator = Arc::new(StandardDescriptorSetAllocator::new(
            &device,
            &Default::default(),
        ));
        let physical_buffer = resources.buffer(buffer).buffer().clone();
        let set = DescriptorSet::new(
            &allocator,
            &pipeline.layout().set_layouts()[0],
            &[WriteDescriptorSet::buffer(
                0,
                &DescriptorBufferInfo {
                    buffer: Some(&physical_buffer),
                    ..Default::default()
                },
            )],
            &[],
        )
        .expect("descriptor set");

        // SAFETY: this is the only executing graph; the single flight is idle, the buffer's host
        // and device accesses are declared, the descriptor maps that same buffer, and no other
        // thread accesses it during execution.
        unsafe {
            vulkano_taskgraph::execute(
                &queue,
                &resources,
                flight,
                |cbf, tcx| {
                    for (i, value) in tcx.write_buffer::<[u32]>(buffer, ..).iter_mut().enumerate() {
                        *value = i as u32;
                    }
                    cbf.bind_pipeline_compute(&pipeline);
                    cbf.push_constants(
                        pipeline.layout(),
                        0,
                        &sand_shared::SimPushConstants {
                            tick: 1,
                            ..Default::default()
                        },
                    );
                    // SAFETY: set 0 contains exactly the physical buffer declared in this task's
                    // access set, its reflected layout is the pipeline layout, and it has no
                    // dynamic offsets.
                    cbf.as_raw().bind_descriptor_sets(
                        PipelineBindPoint::Compute,
                        pipeline.layout(),
                        0,
                        &[set.as_raw()],
                        &[],
                    );
                    cbf.dispatch([1, 1, 1]);
                    Ok(())
                },
                [(buffer, HostAccessType::Write)],
                [(
                    buffer,
                    AccessTypes::COMPUTE_SHADER_STORAGE_READ
                        | AccessTypes::COMPUTE_SHADER_STORAGE_WRITE,
                )],
                [],
            )
        }
        .expect("execute compute");
        resources.flight(flight).wait_idle().expect("wait");
        let mut output = Vec::new();
        // SAFETY: the prior flight is idle, this is the only graph touching the buffer, and the
        // complete host read is declared before the mapped slice is accessed.
        unsafe {
            vulkano_taskgraph::execute(
                &queue,
                &resources,
                flight,
                |_cbf, tcx| {
                    output = tcx.read_buffer::<[u32]>(buffer, ..).to_vec();
                    Ok(())
                },
                [(buffer, HostAccessType::Read)],
                [],
                [],
            )
        }
        .expect("readback");
        assert_eq!(output, (1..=64).collect::<Vec<_>>());
    }
}
