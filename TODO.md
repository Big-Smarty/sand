# Project TODO

This file is the actionable work queue. `ROADMAP.md` owns phase completion, while `STATUS.md` describes the current overall state. Check an item only after its stated behavior is implemented, documented, and verified.

Last reviewed: 2026-07-11

## Phase 2 — Vulkan application and TaskGraph lifecycle

- [x] Create a winit 0.30 application lifecycle and graceful close path.
- [x] Prove a rust-gpu compute dispatch and readback through Vulkano TaskGraph.
- [x] Centralize instance, device, queue, the sole `Resources` collection, and `Flight(1)` in a reusable engine context.
- [x] Create a window surface and choose a graphics/compute/presentation queue.
- [x] Create the physical and virtual swapchains and a TaskGraph framebuffer.
- [x] Compile a fullscreen rust-gpu vertex/fragment shader pipeline.
- [x] Execute validation-clean acquire, render, and present operations.
- [x] Handle zero-sized windows, resize/scale changes, TaskGraph's hidden suboptimal result, and out-of-date swapchains.
- [x] Add a repeatable headless/windowed Phase 2 validation procedure.
- [x] Update the GPU lifecycle, synchronization, shader, and buffer documentation with verified behavior.

## Phase 3 — Authoritative state and core matter CA

- [x] Begin Phase 3 only after the Phase 2 exit gate is recorded and `ROADMAP.md` is checked.
- [x] Review and document the Phase 3 authoritative-grid architecture and acceptance tests before allocation.
- [x] Verify the shared material/cell/random ABI and scalar four-partition oracle.
- [x] Coalesce and upload deterministic non-overlapping edit batches.
- [x] Allocate the authoritative device-local `Cell` grid through TaskGraph `Resources`.
- [x] Compile rust-gpu edit and Empty/Wall/Sand Margolus kernels.
- [x] Build four ordered compute nodes with complete access declarations.
- [x] Differentially test hourglass, competing-grain, boundary, odd-dimension, and conservation scenarios on GPU.
## Phase 4 — Generic materials and presentation

- [x] Begin Phase 4 only after the Phase 3 exit gate is recorded and `ROADMAP.md` is checked.
- [x] Expand the detailed Phase 4 design and acceptance scenarios before implementation.
- [x] Add shared material metadata for Stone, Metal, Water, Oil, and Smoke.
- [x] Implement generic solid, powder, liquid, and gas behavior and differential scenarios.
- [x] Replace the presentation test color with direct authoritative-cell rendering and debug counters.

## Phase 5 — Interactive sandbox and persistence

- [x] Begin Phase 5 only after the Phase 4 exit gate is recorded and `ROADMAP.md` is checked.
- [x] Expand the detailed Phase 5 architecture, formats, and acceptance tests before implementation.
- [x] Integrate egui/egui-winit input and an in-tree TaskGraph overlay renderer.
- [x] Add the validated physical-pixel camera presentation ABI and fixed outside-grid background.
- [x] Add palette/tools, camera, pause/step, inspector, and screenshots.
- [x] Add versioned save/load with strict corrupt/unsupported-data rejection.
- [x] Pass high-DPI, input-routing, UI, screenshot, round-trip, and corrupt-save tests.

## Phase 6 — Thermal phases and combustion

- [x] Begin Phase 6 only after the Phase 5 exit gate is recorded and `ROADMAP.md` is checked.
- [x] Freeze Cell ownership, thermal constants, synchronous reaction semantics, graph topology, and acceptance fixtures before allocation.
- [x] Replace direct vertical Liquid/Liquid transposition with a frozen, conservative 2×2 circulation/fingering rule; explicitly test Water/Oil pools and sealed shafts.
- [x] Add Phase 6 metadata/defaults for Ice, Steam, Fire, Wood, and Lava with density-aware gas motion.
- [x] Implement four race-free heat colors plus proposal/commit phase and combustion tasks.
- [x] Add compact thermal diagnostics, edit-only reset, and exact persistence/inspector behavior.
- [x] Add independent CPU thermal oracle and per-tick validation-enabled GPU differentials.
- [x] Pass transition, conduction, combustion, bounded-error, replay, persistence, UI, and live-window gates.

## Phase 7 — Pressure, velocity, and ambient heat

- [x] Begin Phase 7 implementation only after the Phase 6 exit gate is recorded and `ROADMAP.md` is checked.
- [x] Freeze AirCell ownership, solver stability, coupling, persistence V2, visualization, and acceptance fixtures before allocation.
- [x] Allocate canonical/scratch coarse-air fields and obstruction state through the sole TaskGraph `Resources` owner.
- [x] Implement stable pressure, velocity, transport, source, obstruction, fan, and cell/air coupling passes with complete access declarations.
- [x] Couple bounded air motion back into mobile matter without reintroducing direct Liquid/Liquid transposition.
- [x] Add pressure-sensitive Water/Steam hysteresis, V1-to-V2 persistence migration, field inspection, and overlays.
- [x] Add an independent coarse-air oracle and long-run analytic, differential, replay, wall, fan, buoyancy, and conservation gates.
- [x] Pass shader, workspace, validation-enabled GPU, persistence, overlay, resize, and live-window gates.

## Phase 8 — Activity scheduling and optimization

- [x] Begin Phase 8 implementation only after the Phase 7 exit gate is recorded and `ROADMAP.md` is checked.
- [x] Freeze dense-equivalence semantics, activity-tile/halo ownership, compaction ABI, indirect-dispatch flow, telemetry, and benchmark fixtures before allocation.
- [ ] Establish reproducible dense Phase 7 Radeon 760M baselines and profile each TaskGraph stage.
- [x] Add conservative fine-tile activity and halo wakeup without suppressing live air, heat, fan, Wall-edit, proposal/source, diagnostic, or restore-poison work.
- [x] Add bounded GPU compaction and indirect Cell dispatch while retaining globally correct pressure/velocity/transport passes.
- [ ] Measure packing and fusion candidates and keep only changes supported by validation and benchmark evidence.
- [ ] Pass dense/sparse Cell, air, diagnostic, replay, poison, shader, validation-enabled GPU, live-window, and `100 ms` p95 performance gates.

## Maintenance

- [ ] Keep dependency pins and generated shader hashes reproducible after every relevant change.
- [ ] Keep `ROADMAP.md`, `TODO.md`, `STATUS.md`, and detailed phase documents synchronized before every implementation handoff.
