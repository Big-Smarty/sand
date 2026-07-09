# Vulkano TaskGraph source notes

Verified 2026-07-09 against [`de25be6`](https://github.com/vulkano-rs/vulkano/commit/de25be62563a856f5139e27bcd4d7b721ee807a3).

Pinned-source observations:

- TaskGraph is experimental and performs incomplete validation; compilation and execution safety remains the caller's responsibility.
- Conflicting nodes require a happens-before path. Tracking is whole-resource, not buffer-range or image-subresource granular.
- Physical storage must be allocated separately; virtual resources and `ResourceMap` do not validate every usage, size, format, or extent property.
- A persistent simulation grid cannot be used in overlapping frames. The project therefore uses one flight and waits before reuse.
- Automatic barriers occur between task nodes. Dependent dispatches recorded inside one task require explicit barriers.
- Cross-family work introduces binary semaphores and additional submissions; initial ownership transfer behavior has source TODOs.
- The recording wrapper does not completely enforce declared task access. Raw descriptor binding is permitted only by the audited adapter.
- There is no transient allocator, sparse buffers are unsupported, and several host-read/dynamic-rendering paths are unfinished.

Any revision update requires a fresh audit of graph compilation, execution,
resources, descriptors, swapchain recreation, and official examples before code
is changed.
