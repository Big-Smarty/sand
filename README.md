# Sand

GPU-first 2D falling-sand sandbox inspired by Powder Toy. The authoritative cellular simulation is implemented in Rust-GPU SPIR-V and scheduled by Vulkano TaskGraph.

## Current status

Pre-alpha with roadmap Phases 1–4 complete: the project has an authoritative GPU solid/powder/liquid/gas simulation, direct cell presentation, exact debug counters, and validation-clean Vulkano TaskGraph lifecycle. Interactive tools, UI, and persistence begin in Phase 5. See [STATUS.md](STATUS.md), [TODO.md](TODO.md), [ROADMAP.md](ROADMAP.md), [RESEARCH.md](RESEARCH.md), and [VULKANO_TASKGRAPH_GAMEPLAN.md](VULKANO_TASKGRAPH_GAMEPLAN.md).

## Build prerequisites

- Linux x86-64 with Vulkan 1.2 and a compute/graphics/present queue.
- Host Rust 1.97.0.
- `cargo-gpu 0.10.0-alpha.1` with its pinned nightly.
- Vulkan validation layers and SPIR-V Tools.

Use `just shaders` to rebuild and independently validate SPIR-V. Use `just check` for formatting, lint, host tests, and documentation tests. Run `SAND_GPU_TESTS=1 cargo test -p sand-engine --lib` for the real Vulkan compute test and `RUST_LOG=info cargo run -p sand-app` for windowed presentation validation.
