# GPU buffers

Document every buffer with element type, byte size, producer, consumer, access mode, lifetime, and flight ownership. The initial hot state is a 16-byte `Cell`; coarse `AirCell`, edits, materials, statistics, activity, UI geometry, and staging resources are separate. No CPU reads the authoritative grid during normal frames.

Phase 2 presentation deliberately allocates no vertex buffer: `fullscreen_vertex` derives all three positions from `vertex_index`. The only Phase 1 buffer remains the 64-element `u32` integration-test storage buffer, created through `Resources`, host-written, compute-read/written, flight-waited, and host-read. It is test-only and never part of a production frame.

The Phase 3 authoritative grid is one device-local storage buffer of `width × height` 16-byte `Cell` elements in row-major order. Its producer/consumer chain is edit application followed by four in-place disjoint 2×2 matter passes; later presentation reads it directly. It lives for the simulation session and belongs to the context's single flight. Small differential tests may request a declared host readback after waiting the flight; production frames never map or copy it to the CPU.
