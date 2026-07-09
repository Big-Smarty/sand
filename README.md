# Sand

GPU-first 2D falling-sand sandbox inspired by Powder Toy. The authoritative cellular simulation is implemented in Rust-GPU SPIR-V and scheduled by Vulkano TaskGraph.

## Current status

Greenfield project. See [ROADMAP.md](ROADMAP.md), [RESEARCH.md](RESEARCH.md), and [VULKANO_TASKGRAPH_GAMEPLAN.md](VULKANO_TASKGRAPH_GAMEPLAN.md).

## Build prerequisites

- Linux x86-64 with Vulkan 1.2 and a compute/graphics/present queue.
- Host Rust 1.97.0.
- `cargo-gpu 0.10.0-alpha.1` with its pinned nightly.
- Vulkan validation layers and SPIR-V Tools.

Use `just check` for the complete host, shader, documentation, and GPU verification suite.
