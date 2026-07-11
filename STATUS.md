# Project status

Last updated: 2026-07-11

## Overall

- Completed roadmap phases: 7 of 10 (70%).
- Next phase: Phase 8 — activity scheduling and optimization.
- Release state: pre-alpha atmospheric sandbox.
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
- The original ordered matter chain (`apply edits → p0 → p1 → p2 → p3`) retained inside the current eighteen-node TaskGraph with complete storage access declarations and raw-descriptor identity proofs.
- Test-only staged transfer readback and validation-enabled full-cell differential coverage for hourglass, competing grains, boundaries, odd/tiny dimensions, and conservation.
- Frozen 16-byte material metadata for Empty/Wall/Sand/Stone/Metal/Water/Oil/Smoke, with future IDs inert until their owning phases.
- Generic race-free powder/liquid/gas motion with an independently implemented scalar oracle and validation-enabled settling/layering/basin/gas-rise gates.
- Exact 14-ID plus invalid GPU debug counters, including reset verification and nonzero complete-Cell payload conservation.
- Direct nearest-cell presentation from authoritative storage, an exact offscreen pixel/orientation/edit test, and a live validation-clean 320×180 demo scene.
- A frozen camera-aware presentation ABI with validated grid-space center, physical-pixel zoom, current framebuffer extent, exact nearest-cell mapping, and a fixed outside-grid background.
- Egui 0.35 input ownership, palette/tools, clipped brushes, pan/zoom, pause/exact step, and synchronized one-cell inspection.
- An in-tree second TaskGraph graphics node for egui with bounded expanded vertices, a guttered RGBA8 storage atlas, physical scissors, and premultiplied blending over authoritative cells.
- Bounded CRC32 persistence with strict V1 decode/V2 encode validation, atomic replacement, synchronized GPU snapshot/restore, and deterministic collision-safe PNG screenshots.
- Context-owned execution gating that makes safe simulation, presentation, counter, diagnostic, and drop APIs mutually exclusive across TaskGraph executions.
- Conservative Water/Oil density displacement routes an open interface through a four-position circulation, limits packed inversions to one diagonal exchange per block, and blocks impossible sealed-shaft passage instead of vertically teleporting Oil into Water's source.
- Active Steam, Fire, Wood, Ice, and Lava metadata/defaults, density-aware gas motion, hysteretic Water/Ice/Steam and Stone/Lava phases, synchronous contact reactions, and bounded combustion lifecycles.
- Four disjoint in-place heat colors followed by stable-snapshot thermal evaluation/commit, with complete TaskGraph access declarations and a compact edit-safe diagnostic buffer.
- Independent scalar thermal/circulation oracle coverage, exact full-Cell persistence/inspection/screenshot behavior for all 14 stable IDs, and deterministic mid-burn replay.
- Device-local canonical/scratch coarse `AirCell` fields plus an obstruction mask, with checked partial-block extents and exact 16-byte ABI/persistence records.
- An eighteen-node TaskGraph tick with locally conservative Cell/ambient coupling, stable split pressure/velocity/transport, bounded fans and sources, pressure-sensitive Water/Steam phases, and air-biased matter motion that preserves the no-direct-Liquid/Liquid invariant.
- V2 Cell+air persistence with strict V1 migration, transactional restore/poison behavior, pressure/velocity/ambient overlays, quantized fan tools, and synchronized Cell/Air inspection.
- Wayland shutdown orders egui's borrowed clipboard state before event-loop teardown, then waits/drops presentation and releases the window; live compositor close now exits 0 without a coredump.
- Selectable Dense and exact Activity TaskGraphs over the same GPU-owned state, with 16×16 current-tick probing, one-tile halo, bounded atomic compaction, and indirect matter/heat dispatch while the complete Phase 7 tail remains dense.
- Private per-stage timestamp queries and epoch-coherent explicit telemetry for completed tick, effective schedule, raw/rounded GPU time, occupied Cells, scheduled tiles, total tiles, and stable stage intervals; normal frames perform no host telemetry read.
- An independently written activity oracle, test-only full scratch differentials, a frozen five-scene release runner, exact fixture hashes, raw JSON reports, Radeon identity checks, and Dense/Activity promotion comparison that retains Dense unless measured evidence earns a switch.

## Not started

- Advanced materials and release packaging.

## In progress

- Phase 8 scheduler, oracle, shaders, engine graphs, timestamp telemetry, and `phase8_release_v1` runner are implemented and independently reviewed. Dense remains the default. Official three-trial Dense/Activity evidence, validation smoke, packing/fusion experiments, live-window verification, and final documentation reconciliation remain open.

## Latest verification

- `cargo clippy --workspace --all-targets -- -D warnings`: passed.
- `cargo test --workspace`: passed.
- `spirv-val --target-env vulkan1.2 assets/shaders/generated/sand_shaders.spv`: passed.
- `SAND_GPU_TESTS=1 cargo test -p sand-engine --lib`: passed on AMD RADV with Vulkan validation and synchronization validation.
- Phase 7 host gates pass 35 shared-rule tests, 36 independent-reference tests, 35 engine tests, and 14 app tests; analytic stability, coarse-air vectors, coupling, pressure phases, persistence, overlays, replay, and inherited Water/Oil circulation regressions are included.
- The full 35-test validation-enabled engine suite passes on AMD RADV in 8.58 seconds, including per-tick Cell+air differentials, 2,048-tick pressure-pulse/checkerboard stress, and an actual hidden-window `Presentation::render` rejection after injected post-submit restore failure while CPU-only setters and cleanup remain usable.
- The committed 17-entry-point shader module passes `spirv-val`; shader source SHA-256 `b9b41e9fc34446fd8a5535259d6cfdb998499ed70bc840e03df3e93d08da5129`, shared source SHA-256 `0576da66da1ffe49700caa691634689360a0074a2f03723890f937b45e9d1e91`, and output SHA-256 `715ad1f02c5304237198313fc724ac1ea49638303b9e2eddd2e84df5c852193c` exactly match `SHADERS.lock`.
- The expanded validation-enabled GPU suite continues to pass all Phase 3 full-cell differential scenarios and staged readback.
- Validation-enabled Phase 4 GPU differential, complete-payload, all-counter-slot/reset, and offscreen exact-pixel tests passed on AMD RADV.
- Validation-enabled Phase 5 offscreen pixels proved camera background/orientation, overlay ordering, atlas sampling, premultiplied blending, and physical scissor clipping.
- Phase 5 pure tests passed for 1.0/1.5/2.0 DPI scissors, camera round trips, input ownership, clipped brush edits, pause/step, transactional texture deltas, save corruption, atomic replacement, and deterministic screenshot pixels.
- `RUST_LOG=info cargo run -p sand-app` rendered all four Phase 7 display modes on Wayland/niri with validation enabled, painted and decoded a `(1, 0)` tagged fan, inspected synchronized Cell `(181, 84)` and AirCell `(45, 21)` state, retained the complete scrollable inspector through a `936x1134` to `700x800` resize, and exited zero on compositor close without validation or shutdown errors.
- Phase 8 host gates pass 41 shared-rule tests, 44 independent-reference tests, 36 engine tests, 14 app tests, and 7 exact benchmark-runner tests; `just check` and the 22-entry shader lock/reflection test are green.
- The expanded validation-enabled engine suite passes 36/36 in 79.66 seconds, including Activity execution of inherited material/thermal/air regressions and 16 fixed partial-grid seeds × 8 ticks with per-tick bit-exact Cell, proposal, A, B, obstruction, counter, diagnostic, activity-mask, and compact-set checks.
- Unofficial one-warmup/one-sample release smokes at 1920×1080 completed all five Dense and Activity scenes, matched final V2 hashes and diagnostics across schedules, reported 19/23 query boundaries and 0–8,160 scheduled tiles, and kept the Activity sample wall time below 100 ms in every scene. Official three-trial verdict evidence remains pending.

## Known risks

- Vulkano TaskGraph is pinned to an unreleased experimental revision and relies on project-side safety invariants.
- Rust-GPU is an alpha toolchain and requires an exact nightly.
- Pinned TaskGraph treats `SUBOPTIMAL_KHR` as success without exposing it; the app recreates on winit resize/scale signals and on `OutOfDate`.
- Heat and air use floating-point visual fields: tolerance-based cross-vendor agreement is required, but bit-exact long-trajectory replay is promised only on the same backend/device.
