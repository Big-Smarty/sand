# Shaders and ABI

Rust-GPU entry points use fixed names, set/binding numbers, push-constant ranges, and workgroup sizes. The generated cargo-gpu manifest currently records source paths and entry-point names; descriptor and push-constant ABI remains defined by shader source, shared `repr(C)` types, Vulkano reflection during pipeline construction, and explicit host/GPU tests. SPIR-V is independently validated before loading. Fallback modules must preserve the same ABI.

The pinned module currently exposes twenty-two entry points:

- `probe_increment`: 64-thread compute probe with storage buffer set 0/binding 0 and `SimPushConstants`.
- `fullscreen_vertex`: generates one oversized screen triangle and UV coordinates from `vertex_index`; it has no vertex-buffer inputs.
- `present_cells_fragment`: reads authoritative `Cell` storage at set 0/binding 0 and canonical `AirCell` A at binding 1, plus a dedicated 32-byte `PresentationPushConstants` range. It maps the Vulkan fragment-coordinate pixel center through physical framebuffer extent, grid-space camera center, and physical pixels per cell to a nearest row-major Cell and its scale-four coarse AirCell. Material, pressure, velocity/positive-pressure, and ambient-temperature modes use shared exact mappings; samples outside the grid emit fixed packed RGBA8 `0xFF0F0A08` rather than a clamped edge Cell.
- `overlay_vertex`: reads expanded 20-byte `OverlayVertex` storage at set 0/binding 0, converts logical-point positions to physical-pixel clip space with `OverlayPushConstants`, and forwards atlas UV/premultiplied color.
- `overlay_fragment`: reads the packed RGBA8 atlas at set 0/binding 1, performs bounded nearest or bilinear storage-buffer sampling, and modulates the premultiplied vertex color.
- `apply_edits`: one 64-thread invocation per host-coalesced edit, writing unique authoritative cell indices.
- `matter_partition`: 8×8 invocations, each owning one bounded 2×2 block of the selected partition, reading previous-tick canonical A at set 0/binding 1 for the block center, then calling the shared air-advection and generic matter rule on binding-0 Cells.
- `thermal_pair`: 8×8 invocations, each owning one checked horizontal or vertical pair in the selected even/odd heat color and calling the shared weighted-conduction rule through set 0/binding 0.
- `activity_probe`: 64 threads with one global invocation per 16×16 tile;
  reads Cells at binding 0 and canonical A at binding 1, then fully writes one
  `ActivitySeed` at binding 2 after probing all four matter and heat colors with
  exact global origins, current tick/seed, canonical A, and complete Cell bits.
- `activity_halo`: 64 threads; reads base seeds at binding 0 and fully writes the
  in-bounds Chebyshev-one `ActivityMask` at binding 1.
- `activity_compact`: 64 threads; reads scheduled masks at binding 0, atomically
  appends unique `CompactTile` records at binding 1, and increments only x of
  the reset `IndirectDispatch` at binding 2.
- `matter_partition_sparse`: 8×8 local lanes and one indirect workgroup per
  compact tile; Cells are read/write at binding 0, A is read at binding 1, and
  compact indices are read at binding 2. Randomness and ownership use global
  canonical origins, and cross-tile writes are not clipped.
- `thermal_pair_sparse`: 8×8 local lanes and one indirect workgroup per compact
  tile; Cells are read/write at binding 0 and compact indices are read at
  binding 1. Each lane covers both disjoint row/column halves for the selected
  color, including legal H1/V1 boundary crossings.
- `air_cell_couple`: 8×8 invocations, each owning one clipped 4×4 fine block and its canonical AirCell; Cells are read/write at set 0/binding 0 and A is read/write at binding 1.
- `thermal_evaluate`: one 64-thread invocation per Cell; reads the stable grid at set 0/binding 0 and canonical pressure at binding 3, writes one complete proposal at binding 1 without the retired fixed room bath, and atomically adds lifecycle/reaction events to binding 2.
- `air_sources`: 8×8 invocations; reads stable Cells at binding 0, packed proposals at binding 1, and canonical A at binding 2, then fully overwrites packed B at binding 3 and one obstruction word at binding 4. Outer destinations become exact default, but an outer ordinary Wall still records obstruction for adjacent interior stencils.
- `thermal_commit`: one 64-thread invocation per Cell; writes authoritative binding 0 from the four packed proposal words at binding 1.
- `air_pressure`: 8×8 invocations; reads stable B at binding 0 and obstruction at binding 2, then fully overwrites packed A at binding 1.
- `air_velocity`: 8×8 invocations; reads stable A at binding 0 and obstruction at binding 2, then fully overwrites packed B at binding 1.
- `air_transport`: 8×8 invocations; reads stable B at binding 0 and obstruction at binding 2, then fully overwrites canonical packed A at binding 1. Sources, pressure, velocity, and transport all force outer-ring destinations to default.
- `count_materials`: one 64-thread invocation per cell, reading set 0/binding 0 and atomically incrementing the stable-ID or invalid slot in set 0/binding 1.
- `thermal_diagnostics`: one 64-thread invocation per committed Cell, reading set 0/binding 0 and atomically adding burning/hot/cold state counts to binding 1.

`cargo gpu` builds all seventeen into `assets/shaders/generated/sand_shaders.spv`. The generated manifest and SPIR-V `OpEntryPoint` set contain the same exact names. `SHADERS.lock` records rust-gpu `0.10.0-alpha.1`, target `spirv-unknown-vulkan1.2`, shader-source SHA-256 `b9b41e9fc34446fd8a5535259d6cfdb998499ed70bc840e03df3e93d08da5129`, shared-source SHA-256 `0576da66da1ffe49700caa691634689360a0074a2f03723890f937b45e9d1e91`, and output SHA-256 `715ad1f02c5304237198313fc724ac1ea49638303b9e2eddd2e84df5c852193c`. `just shaders` reproduces the module for Vulkan 1.2 and runs `spirv-val`; any generated-byte or shader-reachable source change requires updating and reviewing the lock hashes in the same commit. Rich generated reflection metadata is a later tooling task, not a current manifest guarantee.

Empirical alpha-toolchain constraint: rust-gpu `0.10.0-alpha.1` cannot lower the standard array `swap`, `map`, or `IntoIterator` implementations used by the shared 2×2 rule. The shared function therefore uses explicit fixed-array indexing and small straight-line helpers. This is equivalent host behavior and avoids optional capabilities or shader-only rule duplication.

The same compiler cannot reliably lower destructuring of `Option<MaterialMetadata>` aggregates. Shader-reachable code therefore uses a total numeric-ID lookup that returns inert diagnostic metadata for future/corrupt IDs; the ergonomic host lookup remains optional. Statistics uses queue-family-scope integer atomics with acquire-release uniform-memory semantics, satisfying the Vulkan memory model without the optional device-scope capability.

The alpha compiler also silently drops a compute entry point whose interface contains separate read-only and writable runtime arrays of the same aggregate type. `thermal_evaluate` remains typed because its diagnostic and air bindings make its interface distinct, but `thermal_commit` views proposal binding 1 as packed `u32` words and reconstructs the four `repr(C)` Cell fields explicitly. Phase 7 likewise keeps typed AirCell inputs while exposing every ping-pong output as four packed `u32` words. Generated-manifest and `OpEntryPoint` checks freeze the workaround; descriptor reflection still exposes ordinary storage buffers and `spirv-val` validates the result.

`PresentationPushConstants` is independent from the compute-only `SimPushConstants`, despite both occupying 32 bytes. Its exact fields are `u32 grid_width`, `u32 grid_height`, `u32 framebuffer_width`, `u32 framebuffer_height`, `f32 center_x`, `f32 center_y`, `f32 physical_pixels_per_cell`, and `u32 field_mode`. Modes 0–3 select materials, pressure, velocity/positive pressure, and ambient temperature; unknown values fall back to materials. Ordinary Wall remains gray and tagged fan Wall uses packed RGBA8 `0xFFFFC040` in every mode. Camera coordinates use top-left grid corners, while fragment positions use top-left physical framebuffer coordinates. Shared host/shader mapping tests freeze pixel-center, pan, zoom, boundary, invalid-scale, size, offset, coarse mapping, and exact field colors.

`OverlayPushConstants` is also 32 bytes: physical framebuffer width/height, atlas width/height, points-to-pixels scale, nearest/linear selector, and two zero reserved words. The overlay pipeline has no conventional vertex input; `vertex_index` addresses the declared storage buffer. Its blend factors are premultiplied `One`/`OneMinusSrcAlpha` for color and alpha, with dynamic physical-pixel scissor per ordered draw.
