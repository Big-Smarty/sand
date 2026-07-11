# Synchronization

TaskGraph edges express happens-before; access declarations express stage/access/layout requirements. One queue and one flight serialize the persistent grid. Host writes occur only after the flight wait and are flushed before transfer. Every phase boundary is a separate node or has an explicit compute barrier.

The single `Resources` collection owned by `GpuContext` is the source of truth for resource access state. All buffers, images, swapchains, and flights associated with the device must be created or registered through it. Subsystems receive references or typed IDs; they must never create another `Resources` collection.

The executable probe verifies the ownership path under Vulkan synchronization validation: a declared host write initializes a storage buffer, a declared compute read/write dispatch increments it, the flight is waited idle, and a separately declared host read retrieves the result. Descriptor binding is raw only inside the audited TaskGraph boundary, and its physical buffer must correspond to the same TaskGraph buffer ID declared in the access set.

The presentation graph declares the current swapchain image as a color-attachment write. TaskGraph owns acquire semaphores, image-layout transitions, submission ordering, and presentation. `Presentation::render` waits the oldest flight frame before recreation or execution, ensuring the single flight cannot overlap itself. Swapchain recreation happens only outside graph execution after that frame boundary. The rare retired-swapchain recovery path and graceful shutdown wait the complete `Resources` collection idle so presentation-engine garbage can be reclaimed before resources are replaced or dropped.

The Phase 3 matter graph has a declared host write on the edit upload buffer. Its edit node declares edit storage-read and authoritative-grid storage-write. Four distinct partition nodes each declare authoritative-grid storage-read and storage-write, with explicit edges `edit → p0 → p1 → p2 → p3`; the compiler therefore inserts a whole-buffer compute write-to-read/write barrier between every pass. `GpuSimulation::step` waits the oldest single-flight frame before rewriting edits or executing the graph. Raw descriptors name the exact physical buffers represented by those access IDs.

Diagnostic readback is a separate operation after the simulation flight is idle: it declares grid copy-transfer-read and staging copy-transfer-write, waits completion, then declares staging host-read. No authoritative-grid host access is declared or performed.
