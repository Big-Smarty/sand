# Sand

GPU-first 2D falling-sand sandbox inspired by Powder Toy. The authoritative cellular simulation is implemented in Rust-GPU SPIR-V and scheduled by Vulkano TaskGraph.

## Current status

Pre-alpha with roadmap Phases 1–3 complete: the project has a validated rust-gpu compute path, a validation-clean Vulkano TaskGraph fullscreen presentation lifecycle, and an authoritative GPU Empty/Wall/Sand cellular automaton. Generic materials and direct cell presentation begin in Phase 4. See [STATUS.md](STATUS.md), [TODO.md](TODO.md), [ROADMAP.md](ROADMAP.md), [RESEARCH.md](RESEARCH.md), and [VULKANO_TASKGRAPH_GAMEPLAN.md](VULKANO_TASKGRAPH_GAMEPLAN.md).

## Build prerequisites

- Linux x86-64 with Vulkan 1.2 and a compute/graphics/present queue.
- Host Rust 1.97.0.
- `cargo-gpu 0.10.0-alpha.1` with its pinned nightly.
- Vulkan validation layers and SPIR-V Tools.

Use `just shaders` to rebuild and independently validate SPIR-V. Use `just check` for formatting, lint, host tests, and documentation tests. Run `SAND_GPU_TESTS=1 cargo test -p sand-engine --lib` for the real Vulkan compute test and `RUST_LOG=info cargo run -p sand-app` for windowed presentation validation.
