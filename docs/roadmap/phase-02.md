# Phase 2 — Vulkan application and TaskGraph lifecycle

Implement instance/device/queue selection, one Resources collection, Flight(1), swapchain, graph adapter, resize/out-of-date handling, and fullscreen test rendering.

Status: complete.

Implemented evidence:

- `GpuContext` owns the instance, selected graphics/compute/presentation queue, device, sole TaskGraph `Resources` collection, and configurable nonzero flight.
- The winit lifecycle creates a physical surface/swapchain and maps it to a virtual TaskGraph swapchain and framebuffer.
- A validated rust-gpu fullscreen vertex/fragment pair renders without a vertex buffer.
- Rendering skips zero extents, defers resize and scale-factor recreation, recovers from `OutOfDate`, and waits the flight idle on shutdown.
- Unit tests cover fixed and clamped swapchain extents. The real compute path passes with synchronization validation.
- On 2026-07-10, the app presented continuously on AMD Radeon 760M/RADV under Wayland/niri with Vulkan validation enabled, survived a compositor resize, and exited through the compositor close request without validation output.

Exit gate: windowed/headless validation-clean presentation and graceful shutdown.

Exit gate result: passed. Reproduce with `SAND_GPU_TESTS=1 cargo test -p sand-engine --lib`, `just shaders`, `just check`, and `RUST_LOG=info cargo run -p sand-app`; resize and close the window during the last command.
