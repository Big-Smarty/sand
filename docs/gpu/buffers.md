# GPU buffers

Document every buffer with element type, byte size, producer, consumer, access mode, lifetime, and flight ownership. The initial hot state is a 16-byte `Cell`; coarse `AirCell`, edits, materials, statistics, activity, UI geometry, and staging resources are separate. No CPU reads the authoritative grid during normal frames.

Phase 2 presentation deliberately allocates no vertex buffer: `fullscreen_vertex` derives all three positions from `vertex_index`. The only Phase 1 buffer remains the 64-element `u32` integration-test storage buffer, created through `Resources`, host-written, compute-read/written, flight-waited, and host-read. It is test-only and never part of a production frame.

The authoritative grid is one device-local storage buffer of `width × height` 16-byte `Cell` elements in row-major order. Its current producer/consumer chain is edit application, four in-place disjoint 2×2 matter passes, four in-place disjoint heat-pair colors, in-place Cell/ambient coupling, stable thermal evaluation and air-source reads, synchronous reaction commit, statistics, thermal diagnostics, and direct presentation. It lives for the simulation session and belongs to the context's single flight. Small differential tests may request a declared host readback after waiting the flight; production frames never map or copy it to the CPU.

The grid uses `STORAGE_BUFFER | TRANSFER_SRC | TRANSFER_DST` and `PREFER_DEVICE`; its allocation is exactly `width × height × 16` bytes with no odd-dimension padding. Because Vulkan allocation contents are undefined, construction uploads one valid Empty edit for every index through the production edit kernel before exposing the simulation. The persistent edit buffer is `width × height × 16` bytes, uses `STORAGE_BUFFER` with `PREFER_HOST | HOST_SEQUENTIAL_WRITE`, and only its coalesced prefix is written for a step; the pinned TaskGraph flushes the mapped allocation before submission. Coalescing orders by index, keeps the greatest sequence, uses later input order for equal sequences, and discards invalid destinations and materials.

Phase 3 test readback allocates a separate equally sized `TRANSFER_DST`, host-random-access buffer, records a declared whole-grid copy from the authoritative `TRANSFER_SRC`, waits the flight idle, and then performs a separately declared host read. This path is diagnostic and is not called by the production frame.

Phase 4 material metadata is a compile-time shared 16-byte value, not a runtime GPU buffer. `MaterialMetadata` stores behavior, density, dispersion, and packed RGBA8 as four `u32` fields. The statistics buffer is one persistent 60-byte `DebugCounters`: 14 `u32` stable-ID counts followed by one invalid-ID count. It is host-visible random-access storage, reset through a declared host write immediately before the statistics dispatch, atomically written by that dispatch, and read only on explicit debug or Phase 8 telemetry requests after the shared flight is idle. `occupied_cell_count` is total minus Empty plus invalid identifiers; scheduled tile count is a separate fact.

Direct presentation binds the authoritative Cell buffer and canonical coarse-air A buffer themselves. It adds no Cell/air texture, sampled image, palette buffer, or CPU staging path. Test-only offscreen presentation uses a color-attachment/transfer-source image and a host-visible transfer destination solely to verify exact pixels.

Phase 5 camera presentation still adds no buffer or image. Its grid/framebuffer extents, grid-space center, and physical pixels per cell travel in a dedicated 32-byte push-constant range. The framebuffer fields follow the actual swapchain or offscreen target extent; the grid fields retain the authoritative buffer dimensions.

Phase 5 promotes one full-grid host-sequential `TRANSFER_SRC` upload buffer and one full-grid host-random-access `TRANSFER_DST` readback buffer into persistent simulation-owned resources. Phase 7 adds a corresponding bounded pair sized to canonical `AirCell × air_count`. They are touched only by explicit save/load/inspection requests under the execution gate; normal frames never use them. Inspector copies one checked 16-byte Cell and its owning 16-byte AirCell to offset zero in their separate staging buffers while observing one idle state. Snapshot copies the exact complete grid and canonical A. Restore validates first, uploads Cells and air, copies air into both A and B, clears mask scratch, waits completion, then publishes independently derived counters, cleared diagnostics, seed, and tick.

The Phase 5 overlay owns two fixed host-visible storage buffers for the presentation lifetime. Expanded `OverlayVertex` is 20 bytes (`f32x2` logical position, `f32x2` atlas UV, packed premultiplied RGBA8); the buffer holds at most 1,000,000 vertices. The atlas buffer holds at most 4096×4096 packed RGBA8 `u32` texels. Each accepted frame deterministically shelf-packs referenced textures with one duplicated edge gutter, rewrites UVs to atlas coordinates, and uploads only its validated vertex/atlas prefixes through `TaskContext`. Capacity, dimensions, byte lengths, draw ranges, scissors, and finite coordinates are checked before the retained frame changes; nothing truncates silently.

Phase 6 allocates one device-preferred storage-only proposal buffer with the same exact `Cell × width × height` layout as the authoritative grid. `thermal_evaluate` completely overwrites it once per tick from a stable grid snapshot; Phase 7 `air_sources` reads every completed proposal before `thermal_commit` consumes it. No presentation, persistence, transfer, or normal host path observes it. Test builds add transfer-source usage solely for declared Phase 8 full-scratch differentials. The rust-gpu source/commit entries view proposal bytes as four `u32` words per Cell to work around an alpha-toolchain duplicate-runtime-array issue, while the allocation and host ABI remain `Cell`-sized and the four fields are reconstructed exactly.

The persistent thermal diagnostic buffer is one host-visible 32-byte `ThermalDiagnostics`: repaired/clamped, phase-transition, ignition, extinguishment, burnout, burning-cell, hot-cell, and cold-cell `u32` counters. Full simulation resets it through the evaluate task's declared host write, atomically adds event counts during evaluation, and atomically adds committed-state counts in the final scan. The edit-only graph resets all eight words and scans only current state. Restore writes zero diagnostics independently of the exact Cell transfer. Explicit diagnostic reads wait the shared flight and gate before a declared typed host read.

Phase 7 allocates two exact device-preferred `AirCell × air_count` buffers, canonical A and scratch B. Each 16-byte element stores bounded pressure, horizontal and vertical velocity, and ambient temperature. Both buffers use `STORAGE_BUFFER | TRANSFER_SRC | TRANSFER_DST`; construction explicitly zero-fills them before any shader read. Matter, coupling, evaluation, presentation, persistence, inspection, and test readback consume A. Sources copy A to B while applying obstruction, material, explosion, and fan effects; pressure writes A, velocity writes B, and transport restores canonical A. Every destination writes all four components.

The obstruction mask is a device-preferred `u32 × air_count` buffer using storage and transfer source/destination usage. Construction and restore clear it, and every source pass fully overwrites it before pressure, velocity, and transport read it. Bit zero is the only defined blocked bit. Sources and all solver passes reset outer-ring air destinations to exact `AirCell::default()`, while an ordinary Wall in an outer block still writes the mask bit so it can block the adjacent interior stencil. B and the mask are scratch: neither is persisted, inspected, nor presented, and paused edit-only submissions leave both unchanged until the next full tick.

Phase 8 adds four derived allocations for `ceil(width/16) ×
ceil(height/16)` row-major fine tiles. Base activity is one four-byte
`ActivitySeed` per tile and is fully overwritten by the exact classifier;
scheduled activity is a distinct four-byte `ActivityMask` fully overwritten by
the halo pass. The compact list contains at most one four-byte `CompactTile` per
tile, with only its command-count prefix defined. All three are device-preferred
storage; test builds add transfer-source usage for mask/list acceptance
readback. They are neither authoritative nor persisted.

The indirect allocation is one 12-byte `IndirectDispatch` with storage,
indirect, transfer-destination, and host-random-access usage. Construction and
every Activity tick write exact `{0,1,1}` before compaction atomically increments
only x. Its x count is bounded by tile count and the device indirect X-axis
limit. An explicit telemetry request batches this command with `DebugCounters`
in one declared host-read task for both schedules; Dense discards the possibly
stale x value. No normal frame maps any activity allocation.
