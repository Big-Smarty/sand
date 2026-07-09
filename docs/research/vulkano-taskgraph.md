# Vulkano TaskGraph source notes

Verified 2026-07-10 against [`de25be6`](https://github.com/vulkano-rs/vulkano/commit/de25be62563a856f5139e27bcd4d7b721ee807a3).

Pinned-source observations:

- TaskGraph is experimental and performs incomplete validation; compilation and execution safety remains the caller's responsibility.
- Conflicting nodes require a happens-before path. Tracking is whole-resource, not buffer-range or image-subresource granular.
- Physical storage must be allocated separately; virtual resources and `ResourceMap` do not validate every usage, size, format, or extent property.
- A persistent simulation grid cannot be used in overlapping frames. The project therefore uses one flight and waits before reuse.
- Automatic barriers occur between task nodes. Dependent dispatches recorded inside one task require explicit barriers.
- Cross-family work introduces binary semaphores and additional submissions; initial ownership transfer behavior has source TODOs.
- The recording wrapper does not completely enforce declared task access. Raw descriptor binding is permitted only by the audited adapter.
- There is no transient allocator, sparse buffers are unsupported, and several host-read/dynamic-rendering paths are unfinished.
- `Resources` globally registers its device and panics if a second collection is created for that device; a single ownership root is required for coherent access state.
- `SwapchainState::acquire_next_image` discards `AcquiredImage::is_suboptimal`. The presentation path likewise accepts `SUBOPTIMAL_KHR` as success, so compiled graph execution cannot notify its caller of suboptimal acquire/present results at this revision.
- Graph execution requires the oldest flight frame to be waited, an exhaustive `ResourceMap`, exclusive execution locks for the flight and swapchains, and caller-guaranteed non-overlap for any subresources used across frames.
- `Swapchain::try_recreate` marks the old swapchain retired before calling `vkCreateSwapchainKHR` and deliberately leaves it retired when creation fails. After such a failure, TaskGraph must remove that physical ID and a later attempt must create a fresh swapchain; retrying `recreate` on the same handle fails validation.
- `SurfaceCapabilities::current_extent` may be fixed at `[0, 0]` while minimized, and `ResourceMap` does not validate all virtual/physical format and usage compatibility. The adapter must reject both requested and reported zero extents and preserve the chosen format, color space, usage, and sharing mode itself.

Any revision update requires a fresh audit of graph compilation, execution,
resources, descriptors, swapchain recreation, and official examples before code
is changed.
