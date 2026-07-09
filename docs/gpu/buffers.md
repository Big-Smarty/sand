# GPU buffers

Document every buffer with element type, byte size, producer, consumer, access mode, lifetime, and flight ownership. The initial hot state is a 16-byte `Cell`; coarse `AirCell`, edits, materials, statistics, activity, UI geometry, and staging resources are separate. No CPU reads the authoritative grid during normal frames.
