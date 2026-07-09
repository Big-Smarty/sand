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

The adapter will own virtual resources, graph compilation, exhaustive `ResourceMap`, raw descriptor binding, and error conversion. It documents every unsafe invariant and source-derived limitation from the pinned revision. Bindless, multi-queue execution, and transient aliasing are deferred.
