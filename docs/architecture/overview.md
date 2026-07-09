# Architecture overview

`sand-app` owns window/input/UI; `sand-engine` owns GPU state and graphs; `sand-shared` owns ABI and pure rules; `sand-shaders` owns SPIR-V entry points; `sand-reference` is test-only; `xtask` owns reproducible tooling. The frame is input → GPU edit → four matter partitions → thermal/air fields → direct presentation → egui overlay.

`sand_engine::gpu::GpuContext` is the GPU ownership root. It owns the Vulkan instance, one graphics/compute queue, logical device, the device's sole TaskGraph `Resources` collection, and one `Flight`. Headless tests and the windowed application use the same selection and validation path; the display constructor additionally enables swapchain support and rejects queues without presentation support.

`sand_engine::gpu::Presentation` is the window-independent presentation boundary. It accepts any raw-window-handle-compatible window, creates the surface and physical swapchain, compiles a graph against virtual swapchain/framebuffer IDs, and retains the exact device, `Resources`, and flight used at construction. That retained identity prevents safe callers from accidentally executing the graph with a different context. `sand-app` only translates winit lifecycle events into `request_resize`, `render`, and `wait_idle` calls; unsafe Vulkan and TaskGraph commands remain inside `sand-engine`.

Phase 3 defines the matter rule once in portable terms and implements it twice: rust-gpu is authoritative in production, while `sand-reference` is a test-only scalar differential oracle. The oracle is never linked into `sand-app`. Both use the shared `Cell` ABI, material IDs, counter inputs, four partition offsets, and row-major indexing.
