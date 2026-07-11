# Rust-GPU research

Primary pin: `0.10.0-alpha.1`, `cargo-gpu`, `nightly-2026-04-11`, with exact `spirv-std`/backend versions. The shader build is isolated from the stable host build. Generated modules are independently validated and reflected. Shared ABI types use `repr(C)`, POD scalars/arrays, explicit padding, and compile-time layout assertions.

Rust-GPU is early-stage. The shader crate avoids allocation, OS APIs, recursion, trait objects, and unsupported dependencies. GLSL fallback is an explicit per-entry-point exception, never an automatic silent substitution.

Empirical 2026-07-11 observations on the pinned alpha: shader-reachable fixed-array `swap`/iteration and `Option<repr(C) aggregate>` destructuring fail lowering, so portable rules use straight-line indexing and total inert-fallback metadata. An entry point with separate read-only and writable runtime arrays of the same aggregate can disappear silently; thermal commit and every Phase 7 AirCell ping-pong destination therefore use four packed writable `u32` words while retaining typed inputs and the exact 16-byte allocation ABI. Manifest and SPIR-V `OpEntryPoint` tests freeze all 17 entry names. Queue-family-scope `u32` atomics with acquire-release uniform-memory semantics validate for Vulkan 1.2; device scope would require the optional Vulkan memory-model device-scope capability.

Sources: [Rust-GPU](https://github.com/Rust-GPU/rust-gpu/tree/v0.10.0-alpha.1), [SpirvBuilder API](https://rust-gpu.github.io/rust-gpu/api/spirv_builder/), [writing shaders](https://rust-gpu.github.io/rust-gpu/book/writing-shader-crates.html).
