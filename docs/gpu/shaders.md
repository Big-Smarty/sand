# Shaders and ABI

Rust-GPU entry points use fixed names, set/binding numbers, push-constant ranges, and workgroup sizes. The generated cargo-gpu manifest currently records source paths and entry-point names; descriptor and push-constant ABI remains defined by shader source, shared `repr(C)` types, Vulkano reflection during pipeline construction, and explicit host/GPU tests. SPIR-V is independently validated before loading. Fallback modules must preserve the same ABI.

The pinned module currently exposes six entry points:

- `probe_increment`: 64-thread compute probe with storage buffer set 0/binding 0 and `SimPushConstants`.
- `fullscreen_vertex`: generates one oversized screen triangle and UV coordinates from `vertex_index`; it has no vertex-buffer inputs.
- `present_cells_fragment`: reads authoritative `Cell` storage at set 0/binding 0, maps interpolated full-viewport UV to a nearest row-major cell, and emits the shared packed material color.
- `apply_edits`: one 64-thread invocation per host-coalesced edit, writing unique authoritative cell indices.
- `matter_partition`: 8×8 invocations, each owning one bounded 2×2 block of the selected partition and calling the shared generic matter rule.
- `count_materials`: one 64-thread invocation per cell, reading set 0/binding 0 and atomically incrementing the stable-ID or invalid slot in set 0/binding 1.

`cargo gpu` builds all six into `assets/shaders/generated/sand_shaders.spv`. The generated manifest records each entry point and `SHADERS.lock` records compiler version, target, source location, entry-point set, and SHA-256. `just shaders` reproduces the module with rust-gpu `0.10.0-alpha.1` for Vulkan 1.2 and runs `spirv-val`; any generated-byte change requires updating and reviewing the lock hash in the same commit. Rich generated reflection metadata is a later tooling task, not a current manifest guarantee.

Empirical alpha-toolchain constraint: rust-gpu `0.10.0-alpha.1` cannot lower the standard array `swap`, `map`, or `IntoIterator` implementations used by the shared 2×2 rule. The shared function therefore uses explicit fixed-array indexing and small straight-line helpers. This is equivalent host behavior and avoids optional capabilities or shader-only rule duplication.

The same compiler cannot reliably lower destructuring of `Option<MaterialMetadata>` aggregates. Shader-reachable code therefore uses a total numeric-ID lookup that returns inert diagnostic metadata for future/corrupt IDs; the ergonomic host lookup remains optional. Statistics uses queue-family-scope integer atomics with acquire-release uniform-memory semantics, satisfying the Vulkan memory model without the optional device-scope capability.
