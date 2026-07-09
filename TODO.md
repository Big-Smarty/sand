# Project TODO

This file is the actionable work queue. `ROADMAP.md` owns phase completion, while `STATUS.md` describes the current overall state. Check an item only after its stated behavior is implemented, documented, and verified.

Last reviewed: 2026-07-10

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

## Later phases

- [x] Begin Phase 3 only after the Phase 2 exit gate is recorded and `ROADMAP.md` is checked.
- [x] Review and document the Phase 3 authoritative-grid architecture and acceptance tests before allocation.
- [x] Verify the shared material/cell/random ABI and scalar four-partition oracle.
- [ ] Coalesce and upload deterministic non-overlapping edit batches.
- [ ] Allocate the authoritative device-local `Cell` grid through TaskGraph `Resources`.
- [ ] Compile rust-gpu edit and Empty/Wall/Sand Margolus kernels.
- [ ] Build four ordered compute nodes with complete access declarations.
- [ ] Differentially test hourglass, competing-grain, boundary, odd-dimension, and conservation scenarios on GPU.
- [ ] Convert newly discovered later-phase work into the corresponding detailed phase document before implementation.

## Maintenance

- [ ] Keep dependency pins and generated shader hashes reproducible after every relevant change.
- [ ] Keep `ROADMAP.md`, `TODO.md`, `STATUS.md`, and detailed phase documents synchronized before every implementation handoff.
