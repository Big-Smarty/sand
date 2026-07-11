# Shaders and ABI

Rust-GPU entry points use fixed names, set/binding numbers, push-constant ranges, and workgroup sizes. The generated cargo-gpu manifest currently records source paths and entry-point names; descriptor and push-constant ABI remains defined by shader source, shared `repr(C)` types, Vulkano reflection during pipeline construction, and explicit host/GPU tests. SPIR-V is independently validated before loading. Fallback modules must preserve the same ABI.

The pinned module currently exposes twelve entry points:

- `probe_increment`: 64-thread compute probe with storage buffer set 0/binding 0 and `SimPushConstants`.
- `fullscreen_vertex`: generates one oversized screen triangle and UV coordinates from `vertex_index`; it has no vertex-buffer inputs.
- `present_cells_fragment`: reads authoritative `Cell` storage at set 0/binding 0 and a dedicated 32-byte `PresentationPushConstants` range. It maps the Vulkan fragment-coordinate pixel center through physical framebuffer extent, grid-space camera center, and physical pixels per cell to a nearest row-major cell; samples outside the grid emit fixed packed RGBA8 `0xFF0F0A08` rather than a clamped edge cell.
- `overlay_vertex`: reads expanded 20-byte `OverlayVertex` storage at set 0/binding 0, converts logical-point positions to physical-pixel clip space with `OverlayPushConstants`, and forwards atlas UV/premultiplied color.
- `overlay_fragment`: reads the packed RGBA8 atlas at set 0/binding 1, performs bounded nearest or bilinear storage-buffer sampling, and modulates the premultiplied vertex color.
- `apply_edits`: one 64-thread invocation per host-coalesced edit, writing unique authoritative cell indices.
- `matter_partition`: 8×8 invocations, each owning one bounded 2×2 block of the selected partition and calling the shared generic matter rule.
- `thermal_pair`: 8×8 invocations, each owning one checked horizontal or vertical pair in the selected even/odd heat color and calling the shared weighted-conduction rule through set 0/binding 0.
- `thermal_evaluate`: one 64-thread invocation per Cell; reads the stable grid at set 0/binding 0, writes one complete proposal at binding 1, and atomically adds lifecycle/reaction events to binding 2.
- `thermal_commit`: one 64-thread invocation per Cell; writes authoritative binding 0 from the four packed proposal words at binding 1.
- `count_materials`: one 64-thread invocation per cell, reading set 0/binding 0 and atomically incrementing the stable-ID or invalid slot in set 0/binding 1.
- `thermal_diagnostics`: one 64-thread invocation per committed Cell, reading set 0/binding 0 and atomically adding burning/hot/cold state counts to binding 1.

`cargo gpu` builds all twelve into `assets/shaders/generated/sand_shaders.spv`. The generated manifest records each entry point and `SHADERS.lock` records compiler version, target, entry-point set, SHA-256 for both shader-reachable Rust source files, and output SHA-256. `just shaders` reproduces the module with rust-gpu `0.10.0-alpha.1` for Vulkan 1.2 and runs `spirv-val`; any generated-byte or source change requires updating and reviewing the lock hashes in the same commit. Rich generated reflection metadata is a later tooling task, not a current manifest guarantee.

Empirical alpha-toolchain constraint: rust-gpu `0.10.0-alpha.1` cannot lower the standard array `swap`, `map`, or `IntoIterator` implementations used by the shared 2×2 rule. The shared function therefore uses explicit fixed-array indexing and small straight-line helpers. This is equivalent host behavior and avoids optional capabilities or shader-only rule duplication.

The same compiler cannot reliably lower destructuring of `Option<MaterialMetadata>` aggregates. Shader-reachable code therefore uses a total numeric-ID lookup that returns inert diagnostic metadata for future/corrupt IDs; the ergonomic host lookup remains optional. Statistics uses queue-family-scope integer atomics with acquire-release uniform-memory semantics, satisfying the Vulkan memory model without the optional device-scope capability.

The alpha compiler also silently drops a compute entry point whose interface contains separate read-only and writable runtime arrays of the same `Cell` aggregate type. `thermal_evaluate` remains typed because its third diagnostic binding makes its interface distinct, but the two-buffer commit entry views binding 1 as a packed `u32` runtime array and reconstructs the four `repr(C)` Cell words explicitly. Generated-manifest and `OpEntryPoint` checks freeze the workaround; descriptor reflection still exposes an ordinary storage buffer and `spirv-val` validates the result.

`PresentationPushConstants` is independent from the compute-only `SimPushConstants`, despite both currently occupying 32 bytes. Its exact fields are `u32 grid_width`, `u32 grid_height`, `u32 framebuffer_width`, `u32 framebuffer_height`, `f32 center_x`, `f32 center_y`, `f32 physical_pixels_per_cell`, and zero `f32 reserved`. Camera coordinates use top-left grid corners, while fragment positions use top-left physical framebuffer coordinates. Shared host/shader mapping tests freeze pixel-center, pan, zoom, boundary, invalid-scale, size, and offset behavior.

`OverlayPushConstants` is also 32 bytes: physical framebuffer width/height, atlas width/height, points-to-pixels scale, nearest/linear selector, and two zero reserved words. The overlay pipeline has no conventional vertex input; `vertex_index` addresses the declared storage buffer. Its blend factors are premultiplied `One`/`OneMinusSrcAlpha` for color and alpha, with dynamic physical-pixel scissor per ordered draw.
