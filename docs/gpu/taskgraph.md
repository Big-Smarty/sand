# TaskGraph integration

## Ownership

`sand_engine::gpu::GpuContext` owns the Vulkan instance, logical device, graphics/compute queue, `Resources`, and `Flight`. This is an architectural invariant, not just a convenience: the pinned TaskGraph source registers devices globally and permits only one `Resources` collection for each `Device`, because `Resources` is the authoritative synchronization-state database. Constructing a second collection for the same device panics.

The context has two constructors:

- `headless` requires a queue family with both graphics and compute support so tests exercise the same queue class as the application.
- `for_display` also enables the required instance surface extensions and `khr_swapchain`, then filters queue families for presentation support before device creation.

Both paths require `vulkan_memory_model`, prefer discrete over integrated, virtual, and CPU devices, and optionally enable the Khronos validation layer plus synchronization validation. Validation being requested but unavailable is a typed initialization error, not a silent fallback.

## Resource and flight policy

The initial context uses one frame in flight. This minimizes edit-to-display latency and keeps early synchronization diagnosis simple. The value is configurable with a nonzero type so later profiling can justify a change without allowing an invalid zero-frame flight.

TaskGraph's generic resource defaults allocate extremely large slot-map address spaces. The project instead caps a context at 4,096 buffers, 4,096 images, eight swapchains, and eight flights. These are capacity limits, not immediate Vulkan allocations, and they are deliberately far above the planned graph while bounding bookkeeping.

The adapter owns virtual presentation resources, graph compilation, exhaustive `ResourceMap`, and error conversion. The compute boundary additionally owns audited raw descriptor binding. Both document every unsafe invariant and source-derived limitation from the pinned revision. Bindless, multi-queue execution, and transient aliasing are deferred.

## Presentation graph

The Phase 2 graph has one graphics task node. Its virtual swapchain mirrors the chosen physical format, color space, color-attachment usage, and exclusive sharing; its current image is declared as a color attachment with `COLOR_ATTACHMENT_WRITE` and optimal layout, attached to one virtual framebuffer, and mapped exhaustively to the current physical swapchain before each execution. TaskGraph's `ResourceMap` does not validate all of those compatibility properties, so the adapter establishes them before entering unsafe execution. The graph compiles against the context queue as both graphics and present queue and the context flight.

Pipeline construction happens after graph compilation because TaskGraph creates the render pass and subpass. The task then receives the compiled subpass, installs a graphics pipeline, sets its dynamic viewport, binds the pipeline, and draws three generated vertices. Resize only recreates the physical swapchain and changes the virtual-to-physical mapping; it does not rebuild the graph or pipeline.

Before recreation or execution, the oldest frame is waited. Requested zero extents and fixed `[0, 0]` surface extents never reach Vulkan. Winit resize and scale-factor events queue recreation for the next nonzero frame. `OutOfDate` from acquire or present queues recreation. If Vulkan retires an old swapchain and its recreation still returns `OutOfDate`, the adapter removes that TaskGraph ID, performs an exceptional device-idle garbage collection, and retries later with a fresh swapchain rather than reusing the retired handle. Shutdown waits the complete `Resources` collection idle. `Presentation` retains clones of the construction context's device, `Resources`, and flight ID so its safe methods cannot be called with mismatched TaskGraph ownership.

Pinned-source limitation: `SwapchainState::acquire_next_image` destructures `AcquiredImage` without retaining `is_suboptimal`, and graph presentation treats `SUBOPTIMAL_KHR` as success. TaskGraph therefore cannot report a suboptimal swapchain to this adapter. Proactive recreation on winit surface-size/scale signals is the current bounded workaround; this must be re-audited on every Vulkano revision update.

## Simulation graph

`GpuSimulation` adds one persistent physical authoritative grid, one host-visible edit buffer, one device-preferred proposal buffer, and compact material/thermal diagnostic buffers to the same `Resources` collection. Its Phase 6 compute graph has thirteen linearly ordered nodes: `apply edits → matter p0 → p1 → p2 → p3 → heat H0 → H1 → V0 → V1 → thermal evaluate → thermal commit → statistics → thermal diagnostics`. The apply node declares grid storage-write and edit storage-read; matter and heat nodes declare grid storage-read/write; evaluate declares grid read, proposal write, and diagnostic read/write plus its host reset; commit declares proposal read and grid write; both final scans declare grid read and their respective counter read/write. The graph compiles for the context's compute-capable queue and existing flight. Each task binds persistent descriptor sets containing the exact physical buffer IDs in its declared access set and pushes the shared 32-byte constants before dispatch.

The edit task obtains its mapped prefix through `TaskContext::write_buffer`, so TaskGraph validates the graph-wide host-write declaration and flushes noncoherent memory before submission. Empty edit batches record no edit dispatch, while all matter and thermal tasks still execute. One 64-thread edit invocation owns one unique coalesced index. Matter dispatch uses conservative `ceil(width/16) × ceil(height/16)` workgroups; each 8×8 shader invocation owns one bounded 2×2 block. Horizontal heat dispatch is `ceil(width/16) × ceil(height/8)` and vertical heat dispatch is `ceil(width/8) × ceil(height/16)`; parity and stride two make every pair in a color disjoint. Evaluate, commit, and both scans dispatch `ceil(cell_count/64)`. Odd/tiny tails are checked rather than padded. Construction rejects contexts with more than one flight frame and any grid whose required dispatch exceeds either device axis limit.

The authoritative buffer is never host-mapped. The test-only differential boundary uses a separate one-shot copy graph and host-read graph after flight waits. Both unsafe executions locally prove exclusive graph use, exact resource identity and usage, exhaustive mapping, and complete declared accesses.

Phase 4 presentation takes a typed simulation render source rather than a caller-supplied raw ID. Construction verifies identical `Resources`, flight, and context execution gate. Its graphics node declares authoritative-grid fragment-storage-read and color-target write; the raw descriptor names the same physical grid ID. The full-viewport fragment shader performs direct nearest-cell mapping. Separate simulation/presentation graphs remain safe because every adapter holds the shared execution gate across the oldest-flight wait and unsafe execution, preventing the TOCTOU overlap that independent waits alone would permit.

Phase 5 changes the fullscreen node's push constants without changing its access set. `Presentation` retains authoritative grid dimensions, refreshes physical framebuffer dimensions when installing a recreated swapchain, and accepts validated camera center/scale updates without recompiling the graph. The shader's fixed outside-grid background prevents camera samples from manufacturing reads by clamping to a valid boundary index.

Presentation now has two ordered graphics nodes sharing one framebuffer: fullscreen cells clears/writes, then egui overlay reads/writes the same color attachment without clearing. The overlay node also reads fixed host-visible storage IDs for expanded vertices and the packed atlas; both have graph-wide host-write declarations and are populated through `TaskContext` while recording the node. Pipelines and raw descriptors are installed only after compilation exposes each subpass. The overlay uses dynamic viewport/scissor and one non-indexed draw per prevalidated painter record. An overlay prepared for a stale framebuffer extent is rejected before graph execution, so resize never submits out-of-bounds scissors.

Phase 5 introduced an edit-only graph for paused interaction; Phase 6 extends it to three nodes: `apply edits → statistics → thermal diagnostics`. It reuses the production pipelines and descriptors, declares mapped edit/counter/diagnostic writes, resets event counters, and scans current thermal state without heat, reaction, lifecycle, or tick advancement. Explicit persistence and inspector transfers use one-shot TaskGraphs with complete copy/host access declarations and the same execution gate, rather than exposing raw buffers or mapped authoritative memory. Restore additionally clears thermal diagnostics while copying exact authoritative Cells.
