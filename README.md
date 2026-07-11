# Sand

GPU-first 2D falling-sand sandbox inspired by Powder Toy. The authoritative cellular simulation is implemented in Rust-GPU SPIR-V and scheduled by Vulkano TaskGraph.

## Current status

Pre-alpha with roadmap Phases 1–6 complete: the project has an authoritative GPU solid/powder/liquid/gas simulation, conservative Water/Oil circulation, colored heat transport, Ice/Steam/Lava phases, Wood/Oil/Smoke combustion, direct camera presentation, an in-tree TaskGraph egui overlay, interactive tools, exact diagnostics, bounded saves, and deterministic screenshots. Coarse pressure, velocity, and ambient heat begin in Phase 7. See [STATUS.md](STATUS.md), [TODO.md](TODO.md), [ROADMAP.md](ROADMAP.md), [RESEARCH.md](RESEARCH.md), and [VULKANO_TASKGRAPH_GAMEPLAN.md](VULKANO_TASKGRAPH_GAMEPLAN.md).

## Build prerequisites

- Linux x86-64 with Vulkan 1.2 and a compute/graphics/present queue.
- Host Rust 1.97.0.
- `cargo-gpu 0.10.0-alpha.1` with its pinned nightly.
- Vulkan validation layers and SPIR-V Tools.

Use `just shaders` to rebuild and independently validate SPIR-V. Use `just check` for formatting, lint, host tests, and documentation tests. Run `SAND_GPU_TESTS=1 cargo test -p sand-engine --lib` for the real Vulkan compute test and `RUST_LOG=info cargo run -p sand-app` for windowed presentation validation.

## Sandbox controls

Brush, Erase, Inspect, and Pan are available in the left panel; right-drag temporarily erases and middle-drag pans. The wheel zooms around the cursor. Space toggles pause, period queues one exact tick while paused, `B/E/I/H` select tools, brackets change brush radius, and number keys select materials. Save and Load use `sand.sandsave` in the working directory. Screenshot writes the first collision-safe `sand-screenshot*.png` name.
