# Shaders and ABI

Rust-GPU entry points use fixed names, set/binding numbers, push-constant ranges, and workgroup sizes. The generated cargo-gpu manifest currently records source paths and entry-point names; descriptor and push-constant ABI remains defined by shader source, shared `repr(C)` types, Vulkano reflection during pipeline construction, and explicit host/GPU tests. SPIR-V is independently validated before loading. Fallback modules must preserve the same ABI.

The pinned module currently exposes three entry points:

- `probe_increment`: 64-thread compute probe with storage buffer set 0/binding 0 and `SimPushConstants`.
- `fullscreen_vertex`: generates one oversized screen triangle from `vertex_index`; it has no vertex-buffer inputs.
- `presentation_test_fragment`: emits a fixed dark green Phase 2 test color; Phase 4 replaces it with simulation visualization.

`cargo gpu` builds all three into `assets/shaders/generated/sand_shaders.spv`. The generated manifest records each entry point and `SHADERS.lock` records compiler version, target, source location, entry-point set, and SHA-256. `just shaders` reproduces the module with rust-gpu `0.10.0-alpha.1` for Vulkan 1.2 and runs `spirv-val`; any generated-byte change requires updating and reviewing the lock hash in the same commit. Rich generated reflection metadata is a later tooling task, not a current manifest guarantee.
