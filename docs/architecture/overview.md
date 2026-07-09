# Architecture overview

`sand-app` owns window/input/UI; `sand-engine` owns GPU state and graphs; `sand-shared` owns ABI and pure rules; `sand-shaders` owns SPIR-V entry points; `sand-reference` is test-only; `xtask` owns reproducible tooling. The frame is input → GPU edit → four matter partitions → thermal/air fields → direct presentation → egui overlay.

`sand_engine::gpu::GpuContext` is the GPU ownership root. It owns the Vulkan instance, one graphics/compute queue, logical device, the device's sole TaskGraph `Resources` collection, and one `Flight`. Headless tests and the windowed application use the same selection and validation path; the display constructor additionally enables swapchain support and rejects queues without presentation support.
