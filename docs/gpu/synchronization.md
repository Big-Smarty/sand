# Synchronization

TaskGraph edges express happens-before; access declarations express stage/access/layout requirements. One queue and one flight serialize the persistent grid. Host writes occur only after the flight wait and are flushed before transfer. Every phase boundary is a separate node or has an explicit compute barrier.

The single `Resources` collection owned by `GpuContext` is the source of truth for resource access state. All buffers, images, swapchains, and flights associated with the device must be created or registered through it. Subsystems receive references or typed IDs; they must never create another `Resources` collection.

The executable probe verifies the ownership path under Vulkan synchronization validation: a declared host write initializes a storage buffer, a declared compute read/write dispatch increments it, the flight is waited idle, and a separately declared host read retrieves the result. Descriptor binding is raw only inside the audited TaskGraph boundary, and its physical buffer must correspond to the same TaskGraph buffer ID declared in the access set.
