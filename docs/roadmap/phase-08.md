# Phase 8 — Activity scheduling and optimization

Add activity tiles, halo wakeup, sleeping, GPU compaction, indirect dispatch, timestamp telemetry, and measured packing/fusion experiments.

Phase 8 starts from the dense Phase 7 eighteen-node result, not the older Cell-only graph. Dense equivalence must cover authoritative Cells, canonical A, scratch B, the obstruction mask, proposal/source order, compact diagnostics, and the shared restore-poison contract. A sleeping fine tile cannot suppress a coarse 4×4 coupling/source block or its halo while air, heat, a fan, or a Wall edit can still affect it; the pressure/velocity/transport solve remains globally correct until a separately proven coarse-air activity scheme replaces it. Compaction and indirect dispatch must preserve outer-ring reservoir resets, outer-Wall mask sealing, full-destination overwrites, V2 replay, and the no-direct-Liquid/Liquid invariant.

Exit gate: dense/sparse Cell, air, diagnostic, replay, and poison invariants match, and the Radeon 760M benchmark meets the 100 ms p95 target.
