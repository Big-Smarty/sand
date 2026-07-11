# Synchronization

TaskGraph edges express happens-before; access declarations express stage/access/layout requirements. One queue and one flight serialize the persistent grid. Host writes occur only after the flight wait and are flushed before submission. Every phase boundary is a separate node or has an explicit compute barrier.

The single `Resources` collection owned by `GpuContext` is the source of truth for resource access state. All buffers, images, swapchains, and flights associated with the device must be created or registered through it. Subsystems receive references or typed IDs; they must never create another `Resources` collection.

The executable probe verifies the ownership path under Vulkan synchronization validation: a declared host write initializes a storage buffer, a declared compute read/write dispatch increments it, the flight is waited idle, and a separately declared host read retrieves the result. Descriptor binding is raw only inside the audited TaskGraph boundary, and its physical buffer must correspond to the same TaskGraph buffer ID declared in the access set.

The presentation graph declares the current swapchain image as a color-attachment write. TaskGraph owns acquire semaphores, image-layout transitions, submission ordering, and presentation. `Presentation::render` waits the oldest flight frame before recreation or execution, ensuring the single flight cannot overlap itself. Swapchain recreation happens only outside graph execution after that frame boundary. The rare retired-swapchain recovery path and graceful shutdown wait the complete `Resources` collection idle so presentation-engine garbage can be reclaimed before resources are replaced or dropped.

The simulation graph has declared host writes on edit upload and compact diagnostics. Its edit node declares edit storage-read and authoritative-grid storage-write. Four distinct matter partitions declare Cell storage read/write plus canonical-A storage read; four heat colors declare Cell storage read/write. Explicit linear edges make the compiler insert whole-buffer compute write-to-read/write barriers between every in-place pass. Heat pairs are disjoint within each color by parity, and each matter invocation uniquely owns its checked 2×2 block. `GpuSimulation::step` waits the oldest single-flight frame before rewriting edits or executing the graph. Raw descriptors name the exact physical buffers represented by those access IDs.

Diagnostic readback is a separate operation after the simulation flight is idle: it declares grid copy-transfer-read and staging copy-transfer-write, waits completion, then declares staging host-read. No authoritative-grid host access is declared or performed.

Phase 4 appends a statistics node after partition 3. Its counter reset is a graph-declared host write recorded through `TaskContext`; submission flushes it before the node's queue-family-scope atomic storage read/writes. The node declares grid compute-storage-read and counter compute-storage-read/write, and the explicit `p3 → statistics` edge provides its happens-before path.

Phase 7's tail is `heat V1 → Cell/ambient coupling → thermal evaluate → air sources → thermal commit → air pressure → air velocity → air transport → statistics → thermal diagnostics`. Coupling declares Cells and A storage read/write; one invocation uniquely owns a clipped 4×4 Cell block and its A destination. Evaluation declares Cell/A reads, complete proposal write, and thermal-diagnostic read/write; its graph-declared host write zeros diagnostics before queue-family acquire-release atomics add events. Sources declare stable-Cell, complete-proposal, and A reads plus full B/mask writes. The explicit `evaluate → sources → commit` path exposes every proposal to both consumers while Cells remain the stable pre-commit side needed to identify Oil→Fire exactly. Commit then declares proposal read and Cell write.

Pressure declares B/mask reads and A write; velocity declares A/mask reads and B write; transport declares B/mask reads and final canonical-A write. Every air invocation uniquely owns its destination and writes all four components, so no atomics are needed. Sources, pressure, velocity, and transport reset every outer-ring air destination, but sources still writes an ordinary outer-Wall obstruction bit before interior solver stencils consume the mask. Statistics and the final thermal scan read committed Cells. The complete 18-node linear path orders every Cell, proposal, A, B, mask, and diagnostic conflict known to the pinned TaskGraph compiler.

Simulation and presentation remain separate compiled graphs but share `Resources`, queue, `Flight(1)`, the physical Cell grid, canonical A, and a context-owned execution mutex. Every GPU-state simulation operation, presentation render, idle wait, diagnostic transfer, and simulation drop locks that gate across wait/map/execute. This turns the unsafe no-overlapping-graphs precondition into a safe API invariant. Sequential state tracking establishes completed Cell/A compute writes → presentation fragment reads, and the next simulation wait/gate establishes presentation fragment reads → subsequent compute writes. `Presentation::render` checks the shared restore-poison flag after acquiring the same gate, closing the check/execute race.

Camera and field-mode updates mutate only CPU-owned presentation push constants and introduce no resource hazard. The render path reads the latest validated constants while it holds exclusive `&mut Presentation`; swapchain recreation updates framebuffer dimensions only after the oldest flight frame is waited. The fullscreen node declares both Cell and canonical-A fragment-storage reads.

The edit-only submission remains a second three-node graph with the same resources and flight: declared host edit/counter/thermal-diagnostic writes and `apply edits → statistics → thermal diagnostics` order the Cell write before both scans. The last task zeros all thermal counters before atomically rebuilding state counts. It neither reads nor writes A, B, or mask, so paused fan/Wall edits affect air only on the next full tick.

Phase 8 keeps the Dense graph and compiles an Activity graph over the same
resources. Its added chain is `edits → probe → halo → indirect reset →
compact →` the eight fine passes. Probe declares Cell/A reads plus base-mask
write; halo declares base read/scheduled write; reset declares
`COPY_TRANSFER_WRITE` on the command; compact declares scheduled read,
compact-list write, and command storage read/write. Every sparse fine node
declares compact-list storage read and command `INDIRECT_COMMAND_READ` in
addition to its inherited Cell/A accesses. Linear edges establish the required
storage/transfer-write to indirect-read barriers. Within each color canonical
global primitives remain disjoint even when they cross tile boundaries, so
unordered compact workgroups introduce no write race or floating reduction.

Timestamp query pools are outside TaskGraph resource tracking. Under the shared
gate and `Flight(1)`, the first task command-resets the exact used private range,
writes boundary zero, and each task writes its unique next boundary at
`AllCommands`. Results are read only after the main flight is idle and before
the next reset. An explicit telemetry request then runs one declared two-buffer
host-read task; pinned TaskGraph submits an otherwise-empty command buffer and
invalidates noncoherent ranges before the closure, so that excluded submission
is waited identically for Dense and Activity. Any failed wait that can represent
previously submitted work invalidates telemetry and poisons the shared GPU
state.

Snapshot, restore, inspection, and test readback use one-shot transfer graphs while holding the same gate after an idle wait. Snapshot copies Cells and canonical A into separate staging buffers. Inspection copies one Cell and its owning AirCell from one idle state. Restore validates before GPU work, writes private Cell/Air staging, copies Cells and the uploaded air to both A and B, and clears mask scratch with complete declared transfer writes. After that copy completes, a second gated step publishes recomputed counters and zero diagnostics; seed and tick change only after both steps finish. Explicit pre-submit failure leaves the old state usable. Once the copy execute is entered, an execute, wait, or post-copy diagnostic-publication error is conservatively treated as possibly submitted, sets the shared poison flag, and claims no rollback. GPU-state simulation calls and rendering then reject; CPU-only presentation setters, immutable metadata, and cleanup waits remain safe.

The presentation graph declares graph-wide host writes for the overlay vertex and atlas buffers. Its fullscreen node declares Cell and canonical-A fragment reads plus color-attachment write. Its second graphics node declares vertex-stage storage-read, fragment-stage storage-read, and color-attachment read/write. The explicit `fullscreen → overlay` edge makes the fullscreen color write happen before overlay blending on the same framebuffer; the host declarations and TaskGraph flush make each `TaskContext` prefix upload visible before its shader read. Presentation still executes under the shared gate after the oldest flight wait, so host prefixes cannot be overwritten while a prior frame reads them.
