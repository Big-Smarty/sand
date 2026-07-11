# Project status

Last updated: 2026-07-11

## Overall

- Completed roadmap phases: 6 of 10 (60%).
- Next phase: Phase 7 — pressure, velocity, and ambient heat.
- Release state: pre-alpha thermal sandbox.
- Working tree expectation: clean after each verified commit.

## Available now

- Pinned Rust 1.97 host toolchain and rust-gpu 0.10.0-alpha.1 shader toolchain.
- Exact Vulkano/Vulkano TaskGraph revision `de25be62563a856f5139e27bcd4d7b721ee807a3`.
- Committed and independently validated rust-gpu SPIR-V with a reproducibility manifest.
- A real Vulkan TaskGraph compute dispatch/readback test with synchronization validation.
- Reusable headless/display Vulkan context owning the device's sole TaskGraph `Resources` collection and a nonzero-configured flight.
- Validation-clean physical/virtual swapchain TaskGraph presentation with a rust-gpu fullscreen pipeline.
- Deferred resize and scale-factor recreation, requested/reported zero-extent skipping, retired-swapchain recovery, and device-idle shutdown.
- Documented GPU ABI types, materials, edits, telemetry, research index, and ten-phase architecture.
- Winit 0.30 window shell with current egui/egui-winit dependencies.
- Portable shared material decoding/counter randomness and a property-tested scalar Empty/Wall/Sand four-partition oracle.
- Independently validated rust-gpu edit and 8×8-workgroup Margolus partition entry points sharing the oracle's pure 2×2 rule.
- Deterministically coalesced edit upload, exact device-preferred authoritative `Cell` grid, and explicit full-grid Empty initialization.
- Five-node linear compute TaskGraph (`apply edits → p0 → p1 → p2 → p3`) with complete storage access declarations and raw-descriptor identity proofs.
- Test-only staged transfer readback and validation-enabled full-cell differential coverage for hourglass, competing grains, boundaries, odd/tiny dimensions, and conservation.
- Frozen 16-byte material metadata for Empty/Wall/Sand/Stone/Metal/Water/Oil/Smoke, with future IDs inert until their owning phases.
- Generic race-free powder/liquid/gas motion with an independently implemented scalar oracle and validation-enabled settling/layering/basin/gas-rise gates.
- Exact 14-ID plus invalid GPU debug counters, including reset verification and nonzero complete-Cell payload conservation.
- Direct nearest-cell presentation from authoritative storage, an exact offscreen pixel/orientation/edit test, and a live validation-clean 320×180 demo scene.
- A frozen camera-aware presentation ABI with validated grid-space center, physical-pixel zoom, current framebuffer extent, exact nearest-cell mapping, and a fixed outside-grid background.
- Egui 0.35 input ownership, palette/tools, clipped brushes, pan/zoom, pause/exact step, and synchronized one-cell inspection.
- An in-tree second TaskGraph graphics node for egui with bounded expanded vertices, a guttered RGBA8 storage atlas, physical scissors, and premultiplied blending over authoritative cells.
- Bounded V1 full-cell saves with CRC32 and strict corruption rejection, atomic replacement, synchronized GPU snapshot/restore, and deterministic collision-safe PNG screenshots.
- Context-owned execution gating that makes safe simulation, presentation, counter, diagnostic, and drop APIs mutually exclusive across TaskGraph executions.
- Conservative Water/Oil density displacement routes an open interface through a four-position circulation, limits packed inversions to one diagonal exchange per block, and blocks impossible sealed-shaft passage instead of vertically teleporting Oil into Water's source.
- Active Steam, Fire, Wood, Ice, and Lava metadata/defaults, density-aware gas motion, hysteretic Water/Ice/Steam and Stone/Lava phases, synchronous contact reactions, and bounded combustion lifecycles.
- Four disjoint in-place heat colors followed by stable-snapshot thermal evaluation/commit, with complete TaskGraph access declarations and a compact edit-safe diagnostic buffer.
- Independent scalar thermal/circulation oracle coverage, exact full-Cell persistence/inspection/screenshot behavior for all 14 stable IDs, and deterministic mid-burn replay.
- Wayland shutdown orders egui's borrowed clipboard state before event-loop teardown, then waits/drops presentation and releases the window; live compositor close now exits 0 without a coredump.

## Not started

- Activity scheduling, advanced materials, performance tuning, and release packaging.

## In progress

- Phase 7 AirCell ownership, split-solver stability, coupling, persistence V2, field visualization, and acceptance criteria are frozen. Coarse-air allocation and production implementation are next; no Phase 7 production state has been added yet.

## Latest verification

- `cargo clippy --workspace --all-targets -- -D warnings`: passed.
- `cargo test --workspace`: passed.
- `spirv-val --target-env vulkan1.2 assets/shaders/generated/sand_shaders.spv`: passed.
- `SAND_GPU_TESTS=1 cargo test -p sand-engine --lib`: passed on AMD RADV with Vulkan validation and synchronization validation.
- Phase 6 host gates pass 23 shared-rule tests, 26 independent-reference tests, 25 engine tests, and 13 app tests; exact transition, conduction, combustion, diagnostics, persistence, replay, and Water/Oil circulation vectors are included.
- Phase 6's full 25-test validation-enabled engine suite passes on AMD RADV, including per-tick GPU/reference thermal and liquid scenarios, exact diagnostics/edit-only behavior, persistence/inspection, and presentation pixels.
- The committed 12-entry-point shader module passes `spirv-val`; both source hashes and output hash exactly match `SHADERS.lock`.
- The expanded validation-enabled GPU suite continues to pass all Phase 3 full-cell differential scenarios and staged readback.
- Validation-enabled Phase 4 GPU differential, complete-payload, all-counter-slot/reset, and offscreen exact-pixel tests passed on AMD RADV.
- Validation-enabled Phase 5 offscreen pixels proved camera background/orientation, overlay ordering, atlas sampling, premultiplied blending, and physical scissor clipping.
- Phase 5 pure tests passed for 1.0/1.5/2.0 DPI scissors, camera round trips, input ownership, clipped brush edits, pause/step, transactional texture deltas, save corruption, atomic replacement, and deterministic screenshot pixels.
- `RUST_LOG=info cargo run -p sand-app` rendered every Phase 6 palette entry and the thermal demo on Wayland/niri with validation enabled; pause/inspection decoded complete Cell state, compositor resize from 936×1134 to 700×1134 succeeded, and two independently observed compositor closes exited 0 without validation output or coredumps.

## Known risks

- Vulkano TaskGraph is pinned to an unreleased experimental revision and relies on project-side safety invariants.
- Rust-GPU is an alpha toolchain and requires an exact nightly.
- Pinned TaskGraph treats `SUBOPTIMAL_KHR` as success without exposing it; the app recreates on winit resize/scale signals and on `OutOfDate`.
