# Project status

Last updated: 2026-07-11

## Overall

- Completed roadmap phases: 3 of 10 (30%).
- Next phase: Phase 4 — generic materials and presentation.
- Release state: pre-alpha; no playable simulation yet.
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

## Not started

- Interactive UI renderer, saves, heat, air, activity scheduling, performance tuning, and release packaging.

## In progress

- Phase 4 metadata, generic Stone/Metal/Water/Oil/Smoke behavior, debug counters, and direct authoritative-cell presentation. The ABI, rule ordering, synchronization, and acceptance fixtures were frozen before implementation.

## Latest verification

- `cargo clippy --workspace --all-targets -- -D warnings`: passed.
- `cargo test --workspace`: passed.
- `spirv-val --target-env vulkan1.2 assets/shaders/generated/sand_shaders.spv`: passed.
- `SAND_GPU_TESTS=1 cargo test -p sand-engine --lib`: passed on AMD RADV with Vulkan validation and synchronization validation.
- The same validation-enabled GPU suite passed full-cell Phase 3 differential exit scenarios through the production five-node graph and staged readback.
- `RUST_LOG=info target/debug/sand-app`: presented continuously on Wayland/niri with validation enabled; compositor resize and close were exercised without validation errors.

## Known risks

- Vulkano TaskGraph is pinned to an unreleased experimental revision and relies on project-side safety invariants.
- Rust-GPU is an alpha toolchain and requires an exact nightly.
- Pinned TaskGraph treats `SUBOPTIMAL_KHR` as success without exposing it; the app recreates on winit resize/scale signals and on `OutOfDate`.
