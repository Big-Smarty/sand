# Phase 3 — Authoritative state and matter CA

Implement shared Cell ABI, edit uploads, four Margolus passes, Philox-style counter RNG, Empty/Wall/Sand, CPU oracle, and invariant tests.

Status: in progress.

Completed so far: shared material decoding and 32-bit counter randomness, the property-tested scalar four-partition oracle, and independently validated `apply_edits`/`matter_partition` rust-gpu entry points. Host edit coalescing, authoritative TaskGraph buffer ownership, ordered compute nodes, and GPU differential scenarios remain.

Implementation order:

1. Freeze safe material decoding, cell construction, and a portable counter-based 32-bit random stream shared by host and rust-gpu.
2. Implement a scalar test-only oracle for four in-place disjoint 2×2 partitions with vertical and diagonal sand swaps.
3. Coalesce overlapping host edits by monotonic sequence, upload only unique indices, and apply them on the GPU at a frame boundary.
4. Allocate the device-local authoritative `Cell` grid through the sole TaskGraph `Resources` collection.
5. Add one compute task per Margolus partition with explicit storage read/write access and linear happens-before edges.
6. Differentially read back small test worlds only, comparing every cell against the scalar oracle under validation.

Performance constraints: production frames never read the grid on the CPU; workgroups map one invocation to one disjoint 2×2 block; 32-bit integer randomness avoids optional shader-int64 support; odd/tiny dimensions exit through bounds checks without padding the authoritative grid.

Exit gate: hourglass, competing grains, boundaries, odd dimensions, and conservation tests pass.
