# UI and toolchain research

Use `egui 0.35` and `egui-winit 0.35` for input and layout, with an in-tree renderer represented as TaskGraph nodes. `egui_winit_vulkano` is stale and uses blocking legacy command submission. The current machine already has Vulkan headers, validation, RADV, RenderDoc, SPIR-V Tools, CMake, Ninja, Clang, and shaderc. Install host Rust 1.97, cargo-gpu 0.10 alpha, test/audit tools, and optionally Lavapipe.
