# Phase 3 — Authoritative state and matter CA

Implement shared Cell ABI, edit uploads, four Margolus passes, Philox-style counter RNG, Empty/Wall/Sand, CPU oracle, and invariant tests.

Status: complete (2026-07-11).

Completed: shared material decoding and 32-bit counter randomness; the property-tested scalar four-partition oracle; independently validated `apply_edits`/`matter_partition` rust-gpu entry points; deterministic edit coalescing; an exact device-preferred authoritative grid; declared host edit upload; a compiled five-node linear TaskGraph; and separate test-only transfer readback.

Implementation order:

1. Freeze safe material decoding, cell construction, and a portable counter-based 32-bit random stream shared by host and rust-gpu.
2. Implement a scalar test-only oracle for four in-place disjoint 2×2 partitions with vertical and diagonal sand swaps.
3. Coalesce overlapping host edits by monotonic sequence, upload only unique indices, and apply them on the GPU at a frame boundary.
4. Allocate the device-local authoritative `Cell` grid through the sole TaskGraph `Resources` collection.
5. Add one compute task per Margolus partition with explicit storage read/write access and linear happens-before edges.
6. Differentially read back small test worlds only, comparing every cell against the scalar oracle under validation.

Performance constraints: production frames never read the grid on the CPU; workgroups map one invocation to one disjoint 2×2 block; 32-bit integer randomness avoids optional shader-int64 support; odd/tiny dimensions exit through bounds checks without padding the authoritative grid.

Exit gate: hourglass, competing grains, boundaries, odd dimensions, and conservation tests pass.

Exit evidence (2026-07-11):

- `SAND_GPU_TESTS=1 cargo test -p sand-engine --lib -- --test-threads=1` passed on AMD RADV with Khronos validation and synchronization validation. The production `GpuSimulation` graph matched every `Cell` from the scalar oracle for multi-tick hourglass, competing-grain, boundary, odd-dimension, tiny-world, and conservation scenarios.
- The integration path executed full edit initialization, `apply_edits`, four separately declared and ordered `matter_partition` nodes, staged transfer readback, and a separately declared host read.
- `just check` passed for formatting, workspace clippy with warnings denied, workspace tests, and documentation tests.
- `spirv-val --target-env vulkan1.2 assets/shaders/generated/sand_shaders.spv` passed for the committed shader module and its locked source hash.
