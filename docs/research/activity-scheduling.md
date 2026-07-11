# Activity scheduling, indirect dispatch, and timestamp research

Reviewed 2026-07-11 against Vulkano and Vulkano TaskGraph commit
[`de25be6`](https://github.com/vulkano-rs/vulkano/commit/de25be62563a856f5139e27bcd4d7b721ee807a3).
The normative scheduler, ABI, benchmark, and acceptance contract is
[Phase 8](../roadmap/phase-08.md); this note records why that bounded design was
selected.

TaskGraph's native indirect-dispatch wrapper accepts a TaskGraph buffer ID but
its `try_dispatch_indirect` path immediately performs an unchecked ID lookup and
issues `vkCmdDispatchIndirect`. Unlike ordinary Vulkano, it does not verify a
compute queue, same-device identity, `INDIRECT_BUFFER` usage, four-byte offset
alignment, or 12-byte command bounds. Ordinary Vulkano also cannot inspect the
GPU-produced group counts, so those limits remain a caller proof. The Phase 8
adapter therefore proves all of these conditions locally and declares the command as
storage read/write during compaction followed by `INDIRECT_COMMAND_READ` in each
consumer. Pinned compiler tests demonstrate the required storage/transfer-write
to draw-indirect-read barriers across explicitly edged nodes.

TaskGraph also does not track query pools or expose query commands. Timestamp
reset/write uses its documented raw recording-command-buffer escape hatch, with
a private same-device pool, unique in-range slots, command reset before reuse,
`Flight(1)` plus the shared execution gate, and host results only after an idle
wait. The current Radeon 760M selected queue reports 64 timestamp bits and a
10.019 ns period. Simulation remains functional when a future device exposes no
timestamp bits; only the official benchmark verdict requires them.

A TaskGraph-declared host read is not submission-free. The pinned convenience
helper builds and executes a one-node graph, the executor always allocates a
primary command buffer, and the final node emits a submit even when its closure
only calls `TaskContext::read_buffer`. It does correctly invalidate declared
noncoherent host-read ranges before the closure. Phase 8 therefore batches the
counter and indirect-command reads into one identical post-timer task for Dense
and Activity and records its submission/wait as excluded benchmark overhead.

A 16×16 tile matches one existing 8×8 matter workgroup because each invocation
owns a 2×2 origin. It also aligns exactly with a 4×4 block of AirCells (sixteen
total). Heat needs two
independent row/column pairs per lane; treating the existing 16×8 or 8×16 heat
group as a complete tile would silently omit half the edges.

Last-change sleeping was rejected. Counter-random movement can be a no-op on one
tick and move on the next without any intervening Cell write. The chosen
classifier instead probes all four matter and heat colors using the current
tick. A first-difference argument proves that probing the tick-start snapshot is
sufficient, and one Chebyshev tile halo contains the current radius-six
dependency cone. Canonical origins may straddle tiles; clipping writes to a tile
interior would be incorrect.

Only the fine matter/heat chain is compacted initially. Coupling, proposals,
sources, commit, the split air solve, and scans remain dense. This keeps all
Phase 7 complete-destination and hazard proofs intact and avoids stale proposal,
B, mask, or diagnostic records. Activity buffers are derived scratch and do not
change V2 persistence. A successful restore forces one dense tick before
activity resumes; any possibly submitted failure retains the shared poison
contract.

Atomic append order is deliberately not a determinism input. Every tile is
unique, colors remain separate, primitive writes are disjoint within a color,
and counter randomness uses global Cell coordinates rather than compact slots.
Reference and GPU tests must compare the compact list as a set and authoritative
state bit-for-bit.

The release benchmark uses explicit 1920×1080 simulation Cells, not framebuffer
pixels and not the 320×180 app demo. It separates validation correctness from a
validation-off wall-time verdict, reports raw integer samples and timestamp
stages, restores exact fixtures outside the timing interval, and gates on the
worst of three trial p95 values rather than pooling away a slow run. Dense and
activity final state hashes must match for every required scene.

Word masks plus separate nodes are the safe baseline. Packed masks introduce
atomic word contention; fused dispatches require raw device-wide barriers that
TaskGraph would otherwise insert between nodes. Both remain experiments until
validation-clean measurements on the pinned hardware justify a keep/reject
decision.
