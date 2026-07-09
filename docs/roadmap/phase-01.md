# Phase 1 — Research, governance, and GPU probe

Create the workspace, toolchain pins, docs, licenses, agent roles, and shader manifest. Compile a minimal rust-gpu compute shader, validate it, dispatch it through pinned TaskGraph, and read back a known result with validation enabled.

Status: complete. Evidence: `cargo +1.97.0 check`, `cargo clippy --workspace --all-targets -- -D warnings`, independent `spirv-val`, and `SAND_GPU_TESTS=1 cargo test -p sand-engine --lib` all pass on the local Vulkan device.
