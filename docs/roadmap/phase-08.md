# Phase 8 — Activity scheduling and optimization

Add exact fine-tile activity probing, one-tile halo wakeup, GPU compaction,
indirect matter/heat dispatch, timestamp telemetry, a reproducible release
benchmark, and measured packing/fusion decisions without changing Phase 7
simulation results.

Status: in progress (design frozen 2026-07-11 after the Phase 7 exit gate;
shared ABI/oracle, shaders, Dense/Activity graphs, telemetry, and benchmark
runner implemented; official baselines, experiments, and final gates pending).

## Implementation evidence (2026-07-11)

- `c876fc5` adds the exact production activity ABI/probe/halo helpers and 41
  shared-rule tests; `1520f4b` adds the independently written scalar scheduler
  and raises the reference suite to 44 tests.
- `80a62ac` adds the five sparse entry points and a reproducible 22-entry SPIR-V
  module. Shader source hash is
  `80f0ef4c68bcfa38898f686f739692c088c86e314453d83b064e988eb3f3f5ae`,
  shared source hash is
  `b6f866ff27d07388c5f43267b2a307560df398893c18e0f40c6ddf864234be5d`,
  and SPIR-V hash is
  `a89c4a7b78a9691579626fa336839bd0e43c01c23334a8688162b3585af9b9e2`;
  two rebuilds and `spirv-val` passed.
- The engine owns selectable Dense/Activity graphs, exact restore fallback,
  query telemetry, and symmetric host readback. Its validation-enabled suite
  passes 36/36 in 79.66 seconds, including every inherited custom Phase 6/7
  regression under Activity and 16 fixed partial-grid seeds for eight ticks
  each with bit-exact Cell/proposal/A/B/mask/counter/diagnostic comparisons.
- `9161202` adds the exact release runner and freezes all five initial V2 hashes.
  One unofficial release warmup/sample at 1920×1080 passed every scene below
  100 ms, reported all 22 stages, and produced matching Dense/Activity final V2
  hashes and diagnostics. This short smoke is integration evidence only: it is
  not the three-trial promotion verdict or a substitute for the remaining
  packing/fusion experiments.

## Scope and source basis

"Sparse" means compact execution over ordinary persistent buffers. The pinned
TaskGraph revision has no Vulkan sparse-buffer support or transient allocator.
The first implementation sparsifies only the eight fine-grid passes:

```text
matter p0 → p1 → p2 → p3 → heat H0 → H1 → V0 → V1
```

Cell/ambient coupling, thermal evaluation, air sources, commit, pressure,
velocity, transport, material statistics, and thermal diagnostics remain dense.
This deliberately preserves complete proposal overwrite, the stable
`evaluate → sources → commit` transition boundary, complete B/mask writes,
outer-reservoir resets, outer-Wall sealing, canonical A ownership, fan effects,
pressure-sensitive phases, exact diagnostics, and restore poison behavior.

The indirect and timestamp contracts come from Vulkano/TaskGraph commit
`de25be62563a856f5139e27bcd4d7b721ee807a3`. TaskGraph's
[`dispatch_indirect`](https://github.com/vulkano-rs/vulkano/blob/de25be62563a856f5139e27bcd4d7b721ee807a3/vulkano-taskgraph/src/command_buffer/commands/pipeline.rs#L72-L136)
resolves a TaskGraph buffer ID and issues the command without validating usage,
offset, size, or queue/device capability. The ordinary
Vulkano
[validator](https://github.com/vulkano-rs/vulkano/blob/de25be62563a856f5139e27bcd4d7b721ee807a3/vulkano/src/command_buffer/commands/pipeline.rs#L112-L165)
checks the compute queue, same device, `INDIRECT_BUFFER` usage, aligned offset,
and 12-byte bounds. GPU-produced group-count limits remain a separate caller
proof from the `DispatchIndirectCommand` safety contract. TaskGraph maps
`INDIRECT_COMMAND_READ` to the Vulkan draw-indirect stage/access and its compiler
tests prove storage/transfer-write to indirect-read barriers across edged nodes.

TaskGraph exposes no query-pool resource or query commands. Timestamp reset and
writes therefore use the underlying pinned Vulkano recording command buffer
through the audited `as_raw()` boundary. Query lifetime, reset/write order,
indices, selected queue capability, result availability, and host synchronization
remain project proofs. Detailed evidence is indexed by
[activity-scheduling research](../research/activity-scheduling.md).

## Fine-tile ABI and allocation

`ACTIVITY_TILE_SIZE` is the public constant `16`. For a nonempty authoritative
world:

```text
tile_width  = ceil(grid_width  / 16)
tile_height = ceil(grid_height / 16)
tile_count  = checked(tile_width * tile_height)
```

Tile indices are row-major. Every extent, byte size, dispatch count, and
`tile_count × 16 × 16` relation is checked before allocation. Partial edge tiles
contain only in-bounds Cells.

The shared ABI adds distinct four-byte wrapper types for the base mask,
scheduled mask, and compact index. Distinct types avoid the pinned rust-gpu
alpha bug that can silently drop an entry point containing read-only and
writable runtime arrays of the same aggregate type.

| Buffer | Element/count | Usage | Ownership |
|---|---|---|---|
| Base activity | `ActivitySeed × tile_count` | storage | classifier fully overwrites |
| Scheduled mask | `ActivityMask × tile_count` | storage | halo fully overwrites |
| Compact list | `CompactTile × tile_count` | storage | compaction overwrites its exact prefix |
| Indirect command | one `IndirectDispatch` | storage, indirect, transfer-destination; host-visible random-access | reset + compaction + symmetric explicit telemetry read |

`IndirectDispatch` is `repr(C)`, exactly 12 bytes at alignment four, and stores
`group_count_x`, `group_count_y`, `group_count_z`. The reset task uses an exact
12-byte `update_buffer` to write `{0, 1, 1}` every full activity tick; a buffer
fill cannot express that pattern. Construction performs the same declared write
before either graph or telemetry can observe the allocation. One compaction invocation per scheduled
tile atomically increments `group_count_x` and stores its unique tile index at
the returned slot. Therefore the prefix and group count are bounded by
`tile_count` without overflow. Zero x groups are valid and intentionally skip
all eight fine passes in a completely sleeping world.

The command is consumed at byte offset zero. Activity mode is available only
when `tile_count <= max_compute_work_group_count[0]`; an explicit activity-only
constructor returns a typed dispatch-limit error when this cannot be proven.
The ordinary constructor follows the measured promotion rule below and falls
back to Dense if a promoted Activity default is unsupported for the requested
extent. The compact list is never treated as deterministically ordered.

At the `1920 × 1080` benchmark extent there are `120 × 68 = 8,160` tiles. Two
word masks, one compact list, and one command consume less than 100 KiB. A
packed-bit alternative is an experiment, not the normative ABI.

## Exact current-tick activity probe

The classifier runs after the current edit application. One invocation owns one
tile, reads the tick-start Cells plus canonical A, and asks whether the dense
fine passes can make a bit-visible change.

For tile origin `(16*tx, 16*ty)`, local lane coordinates `lx,ly ∈ [0,7]`, and
matter partition `p ∈ [0,3]`, the exact canonical origin is:

```text
origin_x = 16*tx + 2*lx + (p & 1)
origin_y = 16*ty + 2*ly + ((p >> 1) & 1)
```

The probe uses that global origin, tick, seed, partition, counter-random
domains, and canonical A sample at `((origin_x+1)/4, (origin_y+1)/4)`. It never
reuses one even origin with four different random partition values.

For heat parity `q ∈ [0,1]` and half `s ∈ [0,1]`, the first endpoints are:

```text
Hq: x = 16*tx + 2*lx + q, y = 16*ty + ly + 8*s; second = (x+1, y)
Vq: x = 16*tx + lx + 8*s, y = 16*ty + 2*ly + q; second = (x, y+1)
```

Out-of-bounds pairs are skipped exactly as in the dense shaders. A tile is
seeded when any complete output Cell differs bit-for-bit from its input.
Temperature comparison uses `to_bits`; `f32` equality would incorrectly treat
`-0.0` and `+0.0` as equal. The probe also catches the exact finite
repair/clamp that a dense heat pair would apply to an Empty or inert Cell.

Cheap conservative early-outs are allowed only when they cannot hide a changing
primitive. No epsilon, age counter, last-tick-change bit, or probabilistic sleep
decision is permitted. Re-probing the current tick is required because a
counter-random lateral move can reject at tick N and accept at N+1 with no
intervening Cell change.

Probing all colors against the tick-start snapshot is sufficient by a
first-difference argument. If a later color changes only because an earlier
color changed its input, the earliest changing primitive is itself visible in
the probe. If no earlier primitive changed, the later probe observes exactly
its dense input.

The production classifier may call shared pure rules; `sand-reference` must own
an independently written scalar probe with duplicated literals and canonical
origin iteration. Shared tests freeze all mapping and bit-comparison helpers,
while independent tests prevent production logic from self-confirming.

## Halo and canonical primitive ownership

A second dense tile kernel uniquely writes:

```text
scheduled[t] = OR(base[n])
               for every in-bounds tile n with Chebyshev distance <= 1
```

The scheduled mask is immutable for all eight sparse passes. One tile halo is
sufficient because the complete dependency cone is strictly smaller than a
tile:

- four sequential 2×2 matter colors move influence at most four fine Cells per
  axis;
- H0/H1 add at most two horizontal Cells;
- V0/V1 add at most two vertical Cells;
- the resulting `L∞` radius is at most six, below sixteen.

Each primitive belongs to the tile containing its canonical global origin:

- matter: the 2×2 block's top-left Cell;
- horizontal heat: the pair's left Cell;
- vertical heat: the pair's top Cell.

Writes are never clipped to the owning tile. Odd matter partitions and H1/V1
legitimately cross tile boundaries. Global parity and canonical ownership retain
the dense graph's disjoint-write proof. A bare implementation that maps one
tile and then clamps all writes to its interior is incorrect.

One 8×8 workgroup covers all 2×2 origins of one 16×16 tile for a matter
partition. A sparse heat workgroup processes two independent rows for H0/H1 or
two independent columns for V0/V1 per lane so the same one-workgroup-per-tile
indirect command covers a complete tile. The two per-lane pairs are disjoint
within a color and preserve the dense global origin set, parity, and canonical
ownership; compact execution order is intentionally unspecified.

The radius-six proof belongs only to the current eight passes. Any longer-range
rule, sparse evaluation/coupling, fusion, or Phase 9 Spark propagation must
reopen it before reusing this scheduler.

## Compaction determinism and indirect safety

Base and scheduled flags are fully overwritten before compaction. Each tile
invocation appends at most once, so the list contains no duplicates and
`command.x <= tile_count`. Atomic append order may differ across runs, but it
cannot affect authoritative output:

- every compact tile is unique;
- every color remains a separate, linearly ordered task;
- primitives within one color remain globally disjoint;
- randomness uses global Cell origin, tick, partition, and seed, never compact
  slot or workgroup order;
- no floating-point reduction crosses tile workgroups.

Tests compare compact entries as a sorted set. Cells, proposal, canonical A,
scratch B, obstruction mask, counters, and diagnostics must remain exact
regardless of list order; compact-list byte order intentionally need not match.

The reset node declares `COPY_TRANSFER_WRITE` on the command. Compaction
declares scheduled-mask storage read, compact-list storage write, and command
storage read/write for the atomic increment. Every indirect fine node declares
compact-list storage read and command `INDIRECT_COMMAND_READ`, in addition to
its existing Cell/A accesses. Explicit edges provide reset → compact and compact
→ every indirect consumer happens-before paths.

TaskGraph's `try_update_buffer` is also an unchecked passthrough. The reset
task's local `SAFETY:` proof covers a compute/transfer-capable queue, same-device
physical command buffer, exact declared ID, `TRANSFER_DST`, no active render
pass, offset zero, and one nonzero four-aligned 12-byte write within the Vulkan
65,536-byte update limit and allocation bounds.

Every `dispatch_indirect` unsafe block must prove:

- command and list IDs name the exact physical buffers in the node access set;
- execution uses the retained compute-capable queue and same device with no
  active render pass;
- the command has `INDIRECT_BUFFER`, storage, transfer-destination, and
  host-visible random-access allocation;
- byte offset zero is four-aligned and the complete 12-byte command is in range;
- `{x, 1, 1}` is fully initialized and `x <= tile_count <= device limit`;
- the list prefix has exactly x in-bounds unique entries;
- compact tile mapping plus local IDs cannot address outside Cells/A;
- the bound pipeline, descriptors, and push constants match the reflected ABI;
- the explicit edge chain makes every producer visible before indirect/list
  reads.

No same-tick dense retry is allowed after activity execution may have submitted.
An analytically impossible compaction overflow or command invariant failure is
fatal/poison-worthy, never a reason to advance authoritative state twice.

## Dense and activity graphs

The Phase 7 eighteen-node dense graph remains compiled and behaviorally
unchanged. The activity graph adds four nodes after edit application:

```text
apply edits
  → activity probe → halo → indirect reset → compact
  → matter p0 → p1 → p2 → p3
  → heat H0 → H1 → V0 → V1
  → Cell/ambient coupling
  → thermal evaluate → air sources → thermal commit
  → air pressure → air velocity → air transport
  → material statistics → thermal diagnostics
```

It therefore has 22 linearly ordered task nodes. Dense and activity graphs use
the same Cells, proposal, A, B, mask, counters, diagnostics, queue,
`Resources`, `Flight(1)`, and execution gate. Schedule selection occurs before
execution through an explicit `Dense` or `Activity` mode. Dense remains the safe
default until the frozen benchmark promotion rule is met; indirect bounds are a
second mandatory check even after Activity earns promotion.

Both graphs must match after every tick in:

- every complete Cell and temperature bit;
- every complete proposal Cell;
- canonical A and scratch B component bits;
- every obstruction word;
- material counters and thermal diagnostics;
- tick and seed.

The base mask, scheduled mask, compact order, and indirect command are derived
scratch, not persisted state. Their values may differ while the scheduled tile
set remains correct.

## Restore, edits, and poison

Paused edit-only submission remains dense
`apply edits → statistics → thermal diagnostics`. It need not rebuild activity:
the next full tick probes post-edit Cells before any sparse pass.

Snapshot and V2 remain Cells plus canonical A only. Activity scratch requires no
V3 format. After a successful restore, the CPU sets `force_dense_next_tick`; the
first restored tick uses the unchanged dense graph, and the following activity
tick fully rebuilds every mask, command, and list prefix. This is conservative
even if scratch held arbitrary pre-restore values.

`force_dense_next_tick` clears only after that dense tick executes and its
flight submission succeeds. A failed pre-submit attempt retains the force flag;
a possibly submitted execution failure poisons state and cannot silently consume
or retry the guarantee.

The force flag publishes only after the canonical multi-buffer copy, counter and
diagnostic publication, seed, and tick all succeed. Pre-submit restore failure
leaves it and all scheduler/public state unchanged. A possibly submitted copy,
wait, or post-copy publication failure retains the Phase 7 shared poison
contract. Activity telemetry is a GPU-state API and rejects poisoned state;
`Presentation::render` observes the same flag, while immutable metadata,
CPU-only presentation setters, and cleanup waits remain callable.

## Timestamp telemetry

The selected queue family may expose zero timestamp bits. In that case
simulation remains supported and GPU timing is `None`; the official Radeon gate
requires timestamps. The current Radeon 760M reports 64 valid bits,
`timestampComputeAndGraphics = true`, and period `10.019 ns`.

`GpuSimulation` owns one private timestamp `QueryPool` when supported. The dense
graph needs 19 boundaries for 18 tasks; the activity graph needs 23 boundaries
for 22 tasks. The first apply task command-resets the complete used range and
writes boundary zero before edit upload/dispatch. Every task writes its next
unique boundary at `AllCommands`, including a zero-work edit task and the
transfer reset task. Query indices are always strictly less than pool count;
this local proof compensates for a pinned raw validator off-by-one weakness.

Results are read only after a gated flight-idle wait and before the next reset.
For valid-bit count `b`, the exact mask is:

```text
mask = if b == 64 { u64::MAX } else { (1u64 << b) - 1 }
delta = end.wrapping_sub(start) & mask
```

The delta is multiplied by the device timestamp period. Integer nanoseconds are
rounded once for telemetry/benchmark output. Raw per-stage tick deltas summed
modulo the valid-bit mask must equal the raw full-tick delta; independently rounded nanoseconds
may differ from the rounded full tick by at most the number of reported stages.
Query reset, writes, results, and drop are all excluded from overlapping graph
access by the existing gate and `Flight(1)`.

The public identifiers are frozen as:

```text
Telemetry.sample_tick: u32
Telemetry.effective_schedule: SimulationSchedule::{Dense, Activity}
Telemetry.gpu_tick_ticks: Option<u64>
Telemetry.gpu_tick_ns: Option<u64>
Telemetry.occupied_cell_count: u32
Telemetry.scheduled_tile_count: Option<u32>
Telemetry.total_tile_count: u32
Telemetry.stages: Vec<GpuStageTiming>

GpuStageTiming.stage: SimulationStage
GpuStageTiming.duration_ticks: u64
GpuStageTiming.nanoseconds: u64
```

`sample_tick` is the completed persisted/public `u32` tick count after the
measured graph; its shader push-constant tick was `sample_tick - 1` modulo
`u32`, and it wraps with that same counter rather than inventing an unpersisted
64-bit epoch. Dense telemetry
uses `scheduled_tile_count = None`, never zero or total. `SimulationStage` has
stable variants `ApplyEdits`, `ActivityProbe`, `ActivityHalo`, `IndirectReset`,
`ActivityCompact`, `MatterP0..P3`, `HeatH0`, `HeatH1`, `HeatV0`, `HeatV1`,
`CellAmbientCoupling`, `ThermalEvaluate`, `AirSources`, `ThermalCommit`,
`AirPressure`, `AirVelocity`, `AirTransport`, `MaterialStatistics`, and
`ThermalDiagnostics`; dense samples omit the four activity-only stages.

Telemetry is an epoch-coherent optional sample. Construction and successful
restore expose no sample until a full tick completes. Successful paused
`apply_edits` invalidates the prior sample because counters then describe a
newer state than its timestamps. A successful full tick publishes one pending
sample with that tick's effective schedule; an explicit request waits the main
flight under the gate before reading it. Failures proven to occur before
submission preserve the prior sample, while a possibly submitted failure
invalidates it and poisons GPU state.

After the main-flight wait, telemetry obtains query results and executes one
two-buffer TaskGraph host-read task that batches `DebugCounters` with the
12-byte host-visible command, then waits for that task before returning. The
pinned `vulkano_taskgraph::execute` helper records and submits an otherwise
empty primary command buffer even when the task closure only calls
`read_buffer`; it also invalidates noncoherent declared host-read allocations
before the closure. This symmetric post-timer submission is explicit benchmark
overhead, not part of the measured tick. Activity uses `group_count_x`; Dense
performs the identical batched task and command read for cadence symmetry but
returns `scheduled_tile_count = None`. There is no per-sample GPU copy, and both
schedules receive the same post-timer submission/wait cadence before the next
sample.

The retired `active_cells` name is not reused: occupied Cells and scheduled
tiles are different facts. Normal frames do not read timestamps, counters, or
activity buffers; telemetry remains an explicit synchronized request.

## Reproducible Radeon benchmark

The gating fixture is `phase8_release_v1`, independent of the 320×180 live demo
and any `SimulationConfig::default()`:

```text
fine extent       1920 × 1080 = 2,073,600 Cells
air extent         480 ×  270 =   129,600 AirCells
seed               0x5eed0008
flight             1
build              --release
validation         off for the performance verdict
trials             3 per scene
warmup             64 ticks after exact snapshot restore
samples            200 contiguous blocking ticks per trial
```

Every measured tick uses an empty edit batch. Restore, construction, fixture
generation/upload, telemetry readback (including its batched host-read
submission/wait), state hashing, and report serialization are outside the
interval. Submit time begins immediately before `step` and ends when submission
returns. Blocking wall time begins at the same point and ends immediately after
the main flight-idle wait returns, before query results, the batched
counter/command task, hashes, or report work. Each tick then records full GPU
time, per-stage GPU intervals, and scheduled tiles outside both timers.
Nearest-rank percentiles use `ceil(p × N) - 1`; with 200 samples p50 is sorted
index 99 and p95 index 189. Trials remain separate and the worst trial p95 is
the reported verdict.

Required deterministic scenes are:

| Scene | Initial occupied fine Cells | Purpose |
|---|---:|---|
| `empty_still` | 0 | sleeping/reset/indirect lower bound |
| `air_checkerboard` | 0 | global air cost with no fine work |
| `localized_6_25` | 129,600 central mixed Cells | useful spatial sparsity |
| `distributed_6_25` | 129,600 distributed Cells | equal occupancy touching almost every tile |
| `dense_75` | 1,555,200 Cells | high-occupancy fallback/worst case |

`empty_still` and `air_checkerboard` use canonical Empty Cells. For an interior
coarse coordinate `(ax, ay)`, `air_checkerboard` uses sign `+1` when
`(ax+ay)%2==0` and `-1` otherwise, with exact components
`(pressure, vx, vy, ambient) = sign*(4, 1, -0.5, 40)`; its complete outer coarse
ring is exact default.

The occupied predicates are exact:

```text
localized_6_25:   720 <= x < 1200 && 405 <= y < 675
distributed_6_25: x % 4 == 0 && y % 4 == 0
dense_75:          (x + y) % 4 != 0
```

For every occupied row-major Cell index `i`, compute
`h = counter_hash(i ^ 0x5eed0008)` and select material ID `1 + h % 12`, covering
all Phase 1–7 nonempty materials and never Spark. Start from that material's
canonical default Cell, OR generic flag payload `(h & 0x1fff) << 16`, and set
non-Wall `aux = counter_hash(h ^ 0x9e3779b9)`. Wall is ordinary with `aux=0`
unless `(h >> 24) & 0xf == 0`; tagged fans then use exact target components
selected from `[-1, 0, 1, 2]` by bits 8–9 and 10–11 through the public Q3.5
encoder. These formulas, dimensions, seed, tick zero, and complete canonical air
form a V2 snapshot. Every non-`air_checkerboard` scene starts with canonical
default air in every coarse Cell.

Fixture and state hashes are SHA-256 of the exact V2 encoding, which includes
dimensions, seed, tick, complete little-endian Cells, canonical A, and CRC.
Initial fixture hashes are frozen in the runner tests once generated. Final
hashes must match across all three trials and between Dense and Activity for a
scene; changing occupancy during warmup/measurement is expected.

The Phase 8 performance gate is:

> Every required scene using the production activity scheduler has worst-trial
> blocking wall p95 at or below 100,000,000 ns on AMD Radeon 760M RADV, release
> build, validation off.

GPU p95 is diagnostic; blocking wall p95 is authoritative because it includes
CPU recording/submission and GPU completion. A short validation-enabled release
run is a separate non-performance correctness gate. The runner records schema
version, git commit/dirty state, shader hash, fixture hash, exact arguments,
device/vendor/driver, queue timestamp facts, validation state, raw integer
samples, percentiles, diagnostics, and state hashes. It warns about external GPU
load and power policy but never changes system settings.

`xtask phase8-benchmark` owns the versioned runner and stable JSON report. The
root `justfile` exposes dense baseline, activity verdict, validation smoke, and
dense/activity comparison commands. Official evidence refuses a debug build,
wrong fixture, wrong target device, missing timestamps, validation-on verdict,
or dirty worktree. The target identity is PCI vendor/device `0x1002:0x1900`
with the RADV driver ID, not only a mutable device-name string. Best-effort
pre/post evidence records GPU busy/clock/temperature/DPM policy, AC state, CPU
model/governor, kernel, and `rustc -Vv`; missing sensors warn but do not mutate
the machine or invalidate otherwise identified evidence.

The validation smoke uses Activity mode, all five scenes, one trial, eight
warmup ticks, sixteen samples, release build, validation on, and writes
`target/benchmarks/phase8-validation.json`; it has no timing verdict. Dense and
Activity performance reports write `phase8-dense.json` and
`phase8-activity.json` in the same directory.

Activity becomes the production default only when it improves worst-trial wall
p95 by at least 10% versus Dense on both `empty_still` and `localized_6_25`,
regresses no other required scene by more than 5%, matches every state hash, and
meets the 100 ms gate. Otherwise Dense remains the safe default and the activity
path stays explicit until a later measured revision earns promotion.

## Packing and fusion experiments

The production baseline uses two `u32` masks and separate TaskGraph nodes. Phase
8 must measure, not assume, both alternatives:

1. packed mask bits versus word masks for memory, classifier/halo/compaction GPU
   time, and whole-tick p95;
2. separate nodes versus a fused multi-dispatch activity task with exact
   device-wide producer/consumer barriers.

TaskGraph inserts barriers only between nodes; a fused task must use the raw
pipeline-barrier boundary and carry a larger local safety proof. Reset fusion
requires `COPY/TRANSFER_WRITE → COMPUTE_SHADER/SHADER_STORAGE_READ|WRITE`;
probe→halo and halo→compact require compute storage write→read/write barriers.
No fusion may
combine the four matter colors, four heat colors, or any air passes without an
equivalent device-wide barrier between dependent dispatches. Experimental code
may be removed after measurements, but the dated commands, hardware facts,
raw-report hashes, results, and keep/reject decision remain in research docs.
Only a validation-clean candidate that preserves hashes, improves worst-trial
p95 by at least 5% on both `empty_still` and `localized_6_25`, and regresses no
required scene by more than 2% may replace the simple word-mask/separate-node
design. A result inside those bounds is treated as noise and rejected.

## Independent oracle and acceptance

`sand-reference` gains an independently written tile probe, halo, arbitrary
compact-order executor, and dense/activity differential path. It must not import
the production classifier or sparse mapping helpers. Reversed and shuffled
compact lists must produce the same state as row-major and dense execution.

Required evidence before Phase 8 can close:

- ABI tests freeze tile size/extents, all four-byte wrappers, 12-byte indirect
  command, telemetry names/units, descriptor bindings, and entry-point names.
- Exact activity probes cover every matter partition and heat color, bitwise
  temperature changes, next-tick counter-random acceptance, zero/all activity,
  partial tiles, and dimensions 1, 2, 15, 16, 17, 31, 32, and 33 per axis.
- Halo and compact tests prove exact 3×3 dilation, no duplicates, in-range
  prefix, zero-group behavior, full activity, and order-independent results.
- Matter and H1/V1 primitives straddling horizontal, vertical, and corner tile
  boundaries match dense output without clipping.
- An adversarial edge fixture makes an early matter color enable later matter
  colors and then heat across a tile boundary; the final halo-only change must
  match dense output.
- Validation-enabled GPU tests compare dense/activity Cells, proposal, A, B,
  mask, counters, diagnostics, seed, and tick after every step for empty,
  all-active, random, wind, heat-gradient, pressure-phase, fan/Wall,
  odd/partial, combustion, Water/Oil pool, and sealed-shaft worlds. Random
  coverage uses at least 16 fixed seeds across boundary-biased odd/partial
  dimensions for at least eight ticks each with per-tick full scratch checks.
- Proposal comparison uses a test-only declared proposal transfer/readback (or
  an exact GPU digest), because the production proposal allocation remains
  storage-only and never becomes a normal-frame host path.
- Mid-convection and mid-combustion snapshot/restore replay remains exact. The
  first restored tick is dense; following activity ticks rebuild scratch.
- Pre/post-submit restore failures, shared poison, real presentation rejection,
  allowed setters, and cleanup waits remain green.
- The dense graph remains available, and activity mode falls back before
  execution when indirect bounds cannot be proved.
- The ordinary constructor's default follows the recorded 10%-improvement /
  5%-maximum-regression promotion verdict rather than selecting Activity merely
  because the indirect command fits.
- Timestamp boundary order, both 64-bit and masked wrap, unavailable-device
  behavior, exact raw stage-tick sums, bounded rounded-nanosecond sums, and
  no-normal-frame-read behavior pass unit/integration tests. Telemetry proves
  its counter/command host reads are batched into one symmetric post-timer
  TaskGraph submission for Dense and Activity.
- Both mask-packing and node-fusion experiments have recorded reproducible
  measurements and reviewed keep/reject decisions.
- `phase8_release_v1` dense/activity final hashes match for every scene, the
  validation smoke is clean, and every production-activity worst-trial blocking
  wall p95 meets 100 ms on the Radeon 760M.
- Generated shader sources/output/manifest/lock, `spirv-val`, `just check`, the
  validation-enabled GPU suite, live UI/resize/close, architecture, buffer,
  synchronization, research, root-state, and later-phase documents are all
  reconciled.

Exit gate: dense/activity Cell, proposal, air, mask, diagnostic, replay, poison,
and presentation invariants match exactly; timestamp and experiment evidence is
recorded; and every `phase8_release_v1` activity scene meets the Radeon 760M
100 ms worst-trial blocking-wall p95 target.
