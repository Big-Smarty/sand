# Phase 7 — Pressure, velocity, and ambient heat

Add a deterministic coarse atmospheric field with bounded pressure, velocity,
ambient heat, obstruction, convection, fans, explosions, material advection,
field inspection, and direct GPU overlays.

Status: complete (exit gate passed 2026-07-11).

## Source basis and scope

Powder Toy is a behavioral reference only; no GPL implementation is copied. Its
pinned revision uses a four-particle-cell coarse air scale, applies pressure from
velocity divergence before velocity from pressure gradients, smooths and
backtraces its fields, couples particle and ambient heat in opposite directions,
and persists pressure, velocity, ambient heat, walls, and fan state. Relevant
primary sources are the pinned [grid and air
constants](https://github.com/The-Powder-Toy/The-Powder-Toy/blob/d947ed2626c7f7dc331a5e04a6e8f00e645ec824/src/SimulationConfig.h#L10-L41),
[pressure/velocity
solver](https://github.com/The-Powder-Toy/The-Powder-Toy/blob/d947ed2626c7f7dc331a5e04a6e8f00e645ec824/src/simulation/Air.cpp#L260-L496),
[ambient transport and Boussinesq
buoyancy](https://github.com/The-Powder-Toy/The-Powder-Toy/blob/d947ed2626c7f7dc331a5e04a6e8f00e645ec824/src/simulation/Air.cpp#L79-L253),
[particle/air
coupling](https://github.com/The-Powder-Toy/The-Powder-Toy/blob/d947ed2626c7f7dc331a5e04a6e8f00e645ec824/src/simulation/Simulation.cpp#L2340-L2478),
[update
order](https://github.com/The-Powder-Toy/The-Powder-Toy/blob/d947ed2626c7f7dc331a5e04a6e8f00e645ec824/src/simulation/Simulation.cpp#L3740-L3752),
[snapshot/restore](https://github.com/The-Powder-Toy/The-Powder-Toy/blob/d947ed2626c7f7dc331a5e04a6e8f00e645ec824/src/simulation/Editing.cpp#L14-L61),
[fan tool](https://github.com/The-Powder-Toy/The-Powder-Toy/blob/d947ed2626c7f7dc331a5e04a6e8f00e645ec824/src/gui/game/tool/WallTool.cpp#L8-L30),
and [field
display](https://github.com/The-Powder-Toy/The-Powder-Toy/blob/d947ed2626c7f7dc331a5e04a6e8f00e645ec824/src/graphics/Renderer.cpp#L940-L1031).
Backward-traced bilinear advection follows the bounded interpolation argument in
Stam's primary [Stable
Fluids](https://www.dgp.toronto.edu/public_user/stam/reality/Research/pdf/ns.pdf)
paper, without adopting its full incompressible projection solver.

This phase implements a visual, damped acoustic/transport model rather than a
scientific Navier–Stokes solver. It does not add surface tension, per-Cell
momentum, destructive pressure transitions, or an unbounded explosion system.
Spark and the bounded advanced layer remain owned by Phase 9.

## Air ABI, extents, and ownership

`AIR_SCALE` is the public constant `4`. For a nonempty authoritative grid:

```text
air_width  = ceil(grid_width  / AIR_SCALE)
air_height = ceil(grid_height / AIR_SCALE)
air_count  = air_width * air_height
```

Every multiplication and byte-size conversion is checked before allocation.
Odd and partial edge blocks contain only their in-bounds fine Cells. A coarse
index is row-major, and fine Cell `(x, y)` maps to
`(y / 4) * air_width + (x / 4)`.

The existing `repr(C)` `AirCell` remains exactly 16 bytes, aligned to four:

| Byte | Field | Meaning and invariant |
|---:|---|---|
| 0 | `f32 pressure` | finite and clamped to `[-32, 32]` |
| 4 | `f32 velocity_x` | finite and clamped to `[-4, 4]` |
| 8 | `f32 velocity_y` | finite and clamped to `[-4, 4]`; positive is down |
| 12 | `f32 ambient_temperature` | Phase 6 Celsius-like offset, clamped to `[-200, 2000]` |

`GpuSimulation` owns two exact device-local `AirCell × air_count` buffers. `A`
is canonical at every public tick boundary and is the only side persisted,
inspected, or presented. `B` is scratch. Both use
`STORAGE_BUFFER | TRANSFER_SRC | TRANSFER_DST` and `PREFER_DEVICE`, are
explicitly zero-initialized before any shader reads them, and belong to the
context's sole `Flight(1)`. A device-local `u32 × air_count` mask is fully
overwritten by every source pass; bit zero means blocked and all other bits are
zero. Dedicated bounded air upload/readback staging buffers support explicit
persistence, inspection, and tests only. No production frame maps an air field.

The solver uses these frozen constants:

| Constant | Exact value |
|---|---:|
| Pressure loss `lp` | `255 / 256` |
| Velocity loss `lv` | `63 / 64` |
| Divergence-to-pressure `a` | `1 / 4` |
| Pressure-gradient-to-velocity `b` | `1 / 4` |
| Pressure/velocity diffusion `d` | `1 / 32` |
| Ambient diffusion `dh` | `1 / 64` |
| Backtrace scale | `1 / 8` |
| Advection mix `m` | `1 / 4` |
| Ambient heat capacity per coarse block | `16` |

Every shader repairs a non-finite input to zero before clamping, although
construction, V2 decode, and every prior pass normally make repair unreachable.
Every pass clamps its output rather than relying only on the final pass.

## Walls, fans, and matter sources

Any ordinary `Wall` Cell makes its whole 4×4 coarse block obstructed. This
conservative approximation lets a one-Cell-thick wall line seal air. An
explicitly tagged fan Wall remains a solid obstacle to fine matter but does not
set the coarse air mask. If a coarse block contains both an ordinary Wall and a
fan, ordinary obstruction wins and all fan/source effects in that block are
ignored.

Phase 7 gives one documented meaning to `Wall.aux` while preserving every other
value as opaque payload:

```text
aux & 0xffff0000 == 0x464e0000       // ASCII-like "FN" tag
target_x = (aux bits 0..7  as i8) / 32
target_y = (aux bits 8..15 as i8) / 32
```

The public encoder clamps and rounds each requested component to the signed
Q3.5 range `[-4, 127/32]`; decode accepts only the exact tag. Multiple fans in
one unobstructed block use the arithmetic mean target. The source pass applies
the bounded relaxation `v += (target - v) / 4`, never an accumulating additive
fan force. A Fan tool paints tagged Wall Cells with two UI velocity controls in
steps of `1/32`; ordinary Wall painting continues to write `aux = 0`.

One source invocation owns one coarse destination and scans at most sixteen
stable pre-reaction Cells plus their completely evaluated proposal records. It
uses proposal material state for ordinary sources and adds this exact pressure
before clamping:

```text
(Fire count + Smoke count) / 1024
  + (Steam count + Lava count) / 4096
  + freshly_ignited_oil_fire_count / 2
```

`freshly_ignited_oil_fire_count` means an index whose stable input is Oil and
whose proposal is Fire with low-16 lifetime 80. Comparing both sides of the
transition is required: an arbitrary valid Fire with lifetime 81 also reaches
80 during evaluation and must not explode. The source pass runs after every
proposal is complete but before commit, so the Oil→Fire comparison is exact,
uses no persisted marker, and cannot replay across a tick-boundary snapshot.
Blocked blocks retain their ambient temperature but force pressure and both
velocity components to zero. Fine Cells in the outer coarse ring still couple
against current canonical A, which is normally default but may contain a
bounded V2-restored value until the next full tick. The source pass then
publishes exact room-state default. This open-ring reset deliberately vents the
locally conservative coupling exchange rather than claiming closed-world global
energy conservation. An outer ordinary Wall remains recorded in the mask so it can
seal the adjacent interior stencil; fans and all other source effects are
discarded there. Pressure, velocity, and transport likewise overwrite every
outer-ring destination with exact default.

## Race-free graph and shader interfaces

The full tick is one 18-node linear TaskGraph:

```text
apply edits
  → matter p0 → p1 → p2 → p3
  → heat H0 → H1 → V0 → V1
  → cell/ambient coupling
  → thermal evaluate
  → air sources A→B
  → thermal commit
  → air pressure B→A
  → air velocity A→B
  → air transport B→A
  → material statistics → thermal diagnostics
```

Ambient coupling precedes reaction evaluation because it is a heat-transport
step: the resulting Cell temperatures and canonical pressure participate in the
same stable reaction snapshot. The source pass reads the stable Cells and the
fully overwritten proposals before commit, derives every ordinary source from
the proposed state, and identifies Oil ignition only from an Oil→Fire pair.
Commit then publishes the same proposals before the air solve and final scans.
Matter reads the previous tick's canonical velocity. At graph completion A is
canonical again.

The new rust-gpu entry points use 8×8 workgroups and dispatch
`ceil(air_width/8) × ceil(air_height/8)`:

| Entry point | Set 0 bindings and access |
|---|---|
| `air_cell_couple` | 0 Cells read/write; 1 A read/write |
| `air_sources` | 0 stable Cells read; 1 proposals packed-`u32` read; 2 A read; 3 B packed-`u32` write; 4 mask write |
| `air_pressure` | 0 B read; 1 A packed-`u32` write; 2 mask read |
| `air_velocity` | 0 A read; 1 B packed-`u32` write; 2 mask read |
| `air_transport` | 0 B read; 1 A packed-`u32` write; 2 mask read |

Each invocation uniquely owns its coarse AirCell, mask word, and clipped 4×4
Cell block when coupling; no air update needs atomics. Destination air buffers
are physically `AirCell` arrays, but every ping-pong entry exposes its output as
four packed `u32` words per element. This proactively preserves the established
rust-gpu alpha workaround for entry points containing read-only and writable
runtime arrays of the same aggregate type. Manifest and `OpEntryPoint` tests
must prove all five entries survive compilation.

`matter_partition` gains read-only binding 1 for canonical A. `thermal_evaluate`
keeps Cells/proposals/diagnostics at bindings 0/1/2 and gains read-only binding
3 for A. `present_cells_fragment` keeps Cells at binding 0 and gains canonical A
at binding 1. Every raw descriptor must name the exact physical TaskGraph ID in
its node's access set.

The apply, matter, heat, proposal, statistics, and diagnostic accesses retain
their Phase 6 definitions. Coupling declares Cells and A storage read/write;
sources declare stable-Cell/proposal/A reads and B/mask writes; commit still
declares proposal read and Cell write; each solver pass declares its input/mask
reads and destination write. The explicit `evaluate → sources → commit` path
makes every proposal visible to both consumers while retaining a stable old
Cell snapshot for transition comparison. All other linear edges provide every
write-to-read/write happens-before path. The context execution gate, oldest
flight wait, exhaustive `ResourceMap`, and single queue continue to exclude
simulation, presentation, persistence, inspection, and edit-only overlap.

Paused edit-only submission remains
`apply edits → statistics → thermal diagnostics`. It does not change either air
side, rebuild the mask, couple heat, or advance the tick; a paused fan or Wall
edit takes atmospheric effect on the next explicitly requested full tick.

## Pressure, velocity, transport, and boundaries

For one unobstructed interior coarse Cell, use the stable input snapshot and
checked cardinal neighbors. A blocked velocity neighbor contributes zero to
divergence. A blocked pressure or transport neighbor contributes the center
scalar, giving a no-flux boundary. After velocity update, `velocity_x` is zeroed
when either horizontal neighbor is blocked and `velocity_y` is zeroed when
either vertical neighbor is blocked.

Pressure pass, B to A:

```text
D  = ((vxE - vxW) + (vyS - vyN)) / 2
p1 = clamp(lp * p0 - a * D, -32, 32)
```

Velocity pass, A to B:

```text
Gx = (pE - pW) / 2
Gy = (pS - pN) / 2
buoyancy = clamp(ambient_temperature / 40000, -0.01, 0.01)

vx1 = clamp(lv * vx0 - b * Gx,              -4, 4)
vy1 = clamp(lv * vy0 - b * Gy - buoyancy,   -4, 4)
```

Positive ambient temperature therefore accelerates upward. Transport first
applies the five-point convex filters:

```text
L(q)       = qN + qE + qS + qW - 4q
p_diffused = p + d  * L(p)
v_diffused = v + d  * L(v)
h_diffused = h + dh * L(h)
```

Air lattice samples live at `(x + 0.5, y + 0.5)`. Backtrace from that point by
`clamp(v / 8, -0.5, 0.5)` per component and bilinearly sample the input B field.
Out-of-domain taps use `AirCell::default()`; blocked taps use the center input.
Pressure is not advected. The final values are:

```text
v_out = (1 - m) * v_diffused + m * v_advected
h_out = (1 - m) * h_diffused + m * h_advected
p_out = p_diffused
```

Every A/B destination is fully overwritten. Sources first copy all four A
components to B before applying mask, fan, and pressure changes. Pressure copies
velocity and ambient temperature from B while replacing pressure in A;
velocity copies pressure and ambient temperature from A while replacing both
velocity components in B; transport writes all four A components from B. No
scratch value is inherited from an earlier tick merely because a pass does not
mathematically change that component.

Every source, pressure, velocity, and transport destination on the outermost
coarse ring is set to `AirCell::default()`, creating an open zero-pressure,
zero-velocity, room-temperature reservoir throughout the split solve rather
than only at its final pass. This also defines safe behavior for tiny grids: if
no interior coarse Cell exists, the air field remains quiescent while fine
matter/thermal rules still run.

## Analytic stability requirement

A simultaneous pressure/velocity stencil is rejected because its undiffused
Fourier determinant is `lp*lv + a*b*s²`. The earlier candidate constants
`.995`, `.98`, `.20`, and `.25` reach determinant `1.0751` and spectral radius
about `1.0369` for `s² = 2`; relying on unrelated diffusion to suppress that
mode makes later tuning unsafe.

For the frozen split update and a periodic unobstructed Fourier mode, let
`s² = sin²(kx) + sin²(ky) <= 2`. Its longitudinal pressure/velocity matrix has:

```text
determinant = lp * lv
trace       = lp + lv - a*b*s²
```

The three strict Jury conditions hold:

```text
1 - determinant > 0
1 - trace + determinant = (1-lp)(1-lv) + a*b*s² > 0
1 + trace + determinant = (1+lp)(1+lv) - a*b*s² > 0
```

Here `a*b*s² <= 1/8`, far below `(1+lp)(1+lv)`. Transverse velocity contracts by
`lv`. The five-point diffusion coefficients are at most `1/32 < 1/4`, so every
filtered output is a convex combination. Bilinear sampling and the final `1/4`
advection mix are also convex and cannot create a new component-wise extremum.
Wall substitutions remove coupling or replace it with the center, open
boundaries dissipate, and every affine source is explicitly clamped. Unit tests
must freeze the inequalities as well as long-run empirical bounds.

## Cell/ambient energy exchange and reactions

Phase 7 removes the Phase 6 fixed `1023/1024` room bath. One coarse invocation
uses the original ambient value A for every thermally active fine Cell in its
block. For material heat capacity `Ci`, conductivity `Ki`, and temperature
`Ti`:

```text
beta_i = Ki / 256
Ti'    = Ti + beta_i * (A - Ti)
dE_i   = Ci * (Ti' - Ti)
A'     = A - sum(dE_i) / 16
```

All finite materials with positive capacity and conductivity participate,
including Fire, burning Wood, and Lava; Empty, Spark, and invalid identifiers do
not. A Phase 6 material from Smoke through Lava without `THERMAL_INITIALIZED` is
skipped so its first evaluation still installs exact fresh defaults without an
ambient change. The maximum aggregate ambient mixing weight under the frozen
material table is `0.0046875`; Cell updates and A are convex combinations and
cannot overshoot. In real arithmetic the pass conserves
`16*A + sum(Ci*Ti)`; the accepted floating error is
`128 * f32::EPSILON * max(1, 16*abs(A) + sum(Ci*abs(Ti)))`. The
sum-of-magnitudes scale cannot be reduced by cancellation between hot and cold
inputs.

Phase 7 explicitly extends the Phase 6 Water/Steam thresholds with bounded
local pressure while preserving all zero-pressure vectors and the two-degree
hysteresis:

```text
shift = 2 * local_pressure
Water >= 80 + shift  → Steam
Steam <= 78 + shift  → Water
```

The pressure bound gives boiling thresholds `[16, 144]` and condensation
thresholds `[14, 142]`. Positive pressure raises both thresholds; negative
pressure lowers both. Water/Ice, Stone/Lava, contact flash, ignition, quenching,
and lifecycle rules remain unchanged. Reaction evaluation reads canonical A
after coupling but before the current air solve, so every Cell uses one stable
pressure snapshot and cannot observe a neighbor's reaction.

## Air influence on matter and liquid compatibility

Without air-to-matter coupling a fan would move only a diagnostic field. Each
matter partition therefore samples canonical A at its 2×2 block center and runs
a directional advection pre-pass before the existing gravity/circulation rule.
For the selected axis:

```text
threshold = min(256, floor(32 * abs(axis_velocity) * advection))
```

The frozen behavioral coefficients are Sand `0.4`, Water/Oil `0.6`,
Smoke/Fire `0.9`, Steam `1.0`, Lava `0.3`, and zero for all solids, Empty,
Spark, and invalid identifiers. The greater-magnitude axis is attempted first;
an exact counter-random bit breaks ties, and both axes are attempted in that
order through the existing moved-position mask. The shader samples the coarse
AirCell containing fine-grid block center `(origin_x + 1, origin_y + 1)`. From
the existing partition-local `random` word it derives these exact domains with
the already frozen `counter_hash`:

```text
axis/order = counter_hash(random ^ 0x243f6a88)
x top      = counter_hash(random ^ 0x85a308d3)
x bottom   = counter_hash(random ^ 0x13198a2e)
y left     = counter_hash(random ^ 0x03707344)
y right    = counter_hash(random ^ 0xa4093822)
```

`axis/order` bit zero breaks equal-magnitude axis ties, bit one selects the
first horizontal row, and bit two selects the first vertical column. Positive x
attempts left→right, negative x right→left, positive y top→bottom, and negative
y bottom→top; zero performs no pair attempt on that axis. Each pair compares
the low eight bits of its own domain word against the source-material threshold.
Both swapped positions are marked moved, so neither payload can move again in
the second wind axis or the subsequent gravity/circulation rule.

Powder and Liquid may advect only into Empty or Gas. Gas may advect into Empty
or a denser Gas. Air advection never directly exchanges two Liquids, moves
through a solid, or invents/deletes payload, and pressure does not directly
change fine occupancy. These restrictions preserve the Phase 4/6 Water/Oil
decision: an open interface may circulate or form diagonal fingers under the
existing bounded rule, while a sealed one-Cell shaft remains blocked. Air
velocity biases available conservative routes but cannot replace the occupancy
rule.

## V2 persistence and synchronized transfers

`Snapshot` gains exact derived `air_width`, `air_height`, and canonical
row-major `Vec<AirCell>` state with accessors and a bounded constructor accepting
Cells plus air. The existing Cell-only constructor remains useful and creates a
zeroed derived air field. Encoding always writes V2; decoding supports V1 by
synthesizing the same zeroed field. V1 Cell validation and exact finite
temperature-bit behavior remain unchanged.

V2 is little-endian with this exact 88-byte header:

| Offset | Field |
|---:|---|
| 0 | magic `SANDSAV\0` (8 bytes) |
| 8 | `u16 version = 2` |
| 10 | `u16 header_bytes = 88` |
| 12 | `u32 flags = 0` |
| 16 | `u32 grid_width` |
| 20 | `u32 grid_height` |
| 24 | `u32 seed` |
| 28 | `u32 tick` |
| 32 | `u64 cell_count` |
| 40 | `u64 cell_payload_bytes` |
| 48 | `u32 CRC32` |
| 52 | `u32 reserved0 = 0` |
| 56 | `u32 air_scale = 4` |
| 60 | `u32 air_width` |
| 64 | `u32 air_height` |
| 68 | `u32 reserved1 = 0` |
| 72 | `u64 air_count` |
| 80 | `u64 air_payload_bytes` |

The header is followed by all 16-byte Cell records and then all 16-byte AirCell
records (`pressure`, `velocity_x`, `velocity_y`, `ambient_temperature` as exact
little-endian `f32` bits). CRC32 covers the entire file with bytes 48–51 treated
as zero, retaining V1's checksum convention. Decode validates version-specific
header size, zero flags/reserved words, exact derived scale/extents/counts,
checked byte relations and configured allocation bounds before allocation,
exact total length/no trailing data, CRC, stable Cell IDs, finite Cell
temperatures, and finite in-range air components. Unsupported versions and
corrupt, bounded, and I/O failures remain distinct.

The bounded file reader accounts for both payloads before allocation. Under
`SaveLimits`, it computes the checked global cap `88 + 32*max_cells` (valid
nonempty worlds always have `air_count <= cell_count`) and rejects the next byte
beyond it. After the fixed header is available, decode requires the exact
checked length `88 + 16*cell_count + 16*air_count` before allocating either
vector.

An explicit snapshot holds the common execution gate, waits idle, and copies
Cells plus canonical A into separate declared staging buffers. Restore validates
everything before GPU work, uploads the complete Cells and canonical air, copies
the air state into both A and B, fills the scratch mask with zero, waits for that
canonical copy, then publishes recomputed counters and cleared diagnostics in a
second gated host-visible step. Seed/tick publish only after both steps complete;
the mask is rebuilt on the next full tick. File I/O, validation, bounds, private
staging, and explicitly injected pre-submission failures leave all public state
unchanged and usable. Once the one-shot copy execute is entered, any execute,
wait, or post-copy diagnostic-publication failure is conservatively treated as
possibly submitted: rollback is not promised, the simulation is poisoned, and
candidate seed/tick never publish. Subsequent GPU-state simulation operations
and `Presentation::render` return typed poisoned-state errors. Immutable
tick/extent metadata, CPU-only presentation setters, and cleanup `wait_idle`
remain callable. The poison flag is shared through the typed render source with
any existing `Presentation`. Mid-convection and mid-explosion save/restore must
replay deterministically. Screenshots remain material-mode images but use the
same Cell color helper as presentation, including the fan color.

## Presentation, tools, and inspection

`PresentationPushConstants` remains 32 bytes at alignment four. Its first seven
fields and offsets are unchanged; the final byte-28 word changes from required
zero `f32 reserved` to `u32 field_mode`:

| Value | Mode |
|---:|---|
| 0 | material palette |
| 1 | pressure |
| 2 | velocity/positive pressure |
| 3 | ambient temperature |

Unknown modes fall back to material presentation. The fragment shader maps its
fine Cell index through the existing camera, derives the coarse air index by
division by four, and samples nearest AirCell. Outside-grid pixels retain
`0xFF0F0A08`. In field modes ordinary Wall remains its material gray and a
tagged fan Wall uses packed RGBA8 `0xFFFFC040`; other fine Cells show:

```text
pressure: r = clamp( p / 8, 0, 1), g = 0, b = clamp(-p / 8, 0, 1)

velocity: r = clamp(abs(vx) / 4, 0, 1)
          g = clamp(max(p, 0) / 8, 0, 1)
          b = clamp(abs(vy) / 4, 0, 1)

ambient when h >= 0: (clamp(h/1000), clamp(h/2000), 0, 1)
ambient when h <  0: (0, 0, clamp(-h/200), 1)
```

The fullscreen graphics node declares both Cells and A as fragment-storage
reads and binds them at set 0 bindings 0 and 1; the existing fullscreen → egui
edge and overlay resources remain unchanged. Presentation still acquires no CPU
air copy. Offscreen tests freeze camera-to-air mapping, exact field colors,
Wall/fan visibility, outside background, overlay ordering, and resize behavior.

The left panel adds field-mode controls and the Fan tool's quantized target. A
checked fine Cell inspection derives its coarse index and performs one explicit
16-byte air staging transfer under the execution gate, returning Cell and
AirCell values from the same idle state. Inspector UI reports pressure,
velocity, ambient temperature, coarse coordinates, and decoded fan state without
polling either authoritative buffer during normal frames.

## Independent oracle and acceptance

`sand-reference` remains test-only and must own separate row-major A/B/mask
vectors. It duplicates every literal table, source scan, masked stencil,
bilinear sampler, coupling loop, pressure-shift rule, and matter-advection rule;
it must not import production air update helpers. Its row-major scalar passes
must structurally differ from GPU dispatch while matching the frozen graph
order. CPU/GPU differential checks compare Cell integer fields exactly, Cell
temperature under the Phase 6 tolerance, air pressure/velocity within `1e-4`,
and ambient temperature within `1e-3` after every short-scenario tick. Long-run
tests assert invariants rather than trajectory equality.

Required evidence before Phase 7 can close:

- ABI tests freeze `AirCell`, mask, fan tag/Q3.5 encoding, push-constant size,
  offsets, modes, and every new descriptor binding/entry-point name.
- Hard-coded source, fan, blocked-cell, pressure, gradient, buoyancy, diffusion,
  bilinear, boundary, clamp, and partial-block vectors pass for production and
  independent oracle implementations.
- The analytic Jury inequalities are asserted from the public constants. A
  quiescent field remains bit-exact for 100,000 CPU ticks; checkerboard and
  diagonal worst modes remain finite, bounded, and decaying for 100,000 CPU
  ticks.
- Validation-enabled GPU tests run pressure-pulse and worst-mode fields for at
  least 2,048 ticks without a validation message, non-finite value, or bound
  violation. Open pulses dissipate toward room state.
- A sealed Wall spanning the field has exact zero cross-wall pressure,
  velocity, and ambient leakage; channels preserve tangential flow; odd, tiny,
  and partial 4×4 worlds never read or write out of bounds.
- Hot and cold patches accelerate with opposite vertical signs. Fire heats
  ambient air and creates a rising plume; a tagged fan approaches its target and
  advects Steam/Smoke in that direction, while an ordinary Wall blocks it.
- Oil ignition contributes exactly one `1/2` explosion impulse. Subsequent
  ticks contain only documented hot-material sources, and a tick-boundary
  snapshot cannot repeat the impulse. A non-Oil Fire with lifetime 81 reaches
  80 without producing the Oil impulse.
- Coupling conserves `16*A + sum(Ci*Ti)` within the frozen error bound, never
  overshoots, replaces the old room bath, and preserves exact first-tick legacy
  initialization.
- Pressure `-32`, `0`, and `32` prove Water/Steam thresholds
  `16/14`, `80/78`, and `144/142`; every other Phase 6 transition and lifecycle
  fixture remains green.
- Fan-biased matter preserves the complete-Cell multiset and opaque payloads,
  never directly exchanges two Liquids, and passes the wide Water/Oil pool,
  stable Oil-over-Water, and sealed-shaft regressions.
- V1 migration creates exact zero air. V2 known bytes/CRC and exact AirCell
  round trips pass, along with bad scale, extent, count, payload length,
  checksum, non-finite, out-of-range, truncated, trailing, future-version, and
  configured-bound rejection before allocation.
- GPU snapshot → advance → restore → replay matches canonical A and Cells for
  mid-convection and mid-explosion worlds. Corrupt and injected pre-submission
  failures leave all GPU state, counters, seed, and tick unchanged. An injected
  post-submission execution failure poisons the simulation and never publishes
  the candidate seed/tick; subsequent GPU-state simulation operations and
  `Presentation::render` reject the shared poisoned state, and no rollback of
  partially executed device work is claimed. Immutable metadata, CPU-only
  presentation setters, and cleanup waits remain callable.
- Exact offscreen pressure/velocity/ambient pixels, Wall/fan overrides,
  camera/coarse mapping, egui ordering, and live high-DPI resize/close pass under
  Vulkan validation and synchronization validation.
- `just shaders`, generated source/output hashes, manifest entry checks,
  `spirv-val --target-env vulkan1.2`, `just check`, the validation-enabled GPU
  suite, and a live UI session all pass. Architecture, buffer, shader,
  synchronization, persistence, research, root-state, and later-phase documents
  are reconciled before the phase-closeout commit.

## Verified implementation evidence

- Shared production rules pass 35 tests covering AirCell/extents/bounds ABI,
  fan Q3.5 encoding, sources and obstruction, split-solver vectors, strict Jury
  inequalities, 100,000-tick quiescent/worst modes, ambient energy exchange,
  pressure-shifted phases, field colors, and exact wind domains/liquid guards.
  The structurally independent `sand-reference` implementation passes 36 tests,
  including its own A/B/mask solver, clipped coupling, sealed-wall leakage,
  100,000-tick stability, complete Phase 7 replay, and inherited Phase 3–6 gates.
- The engine passes all 35 tests with Vulkan validation and synchronization
  validation on AMD RADV in 8.58 seconds. GPU/reference comparisons cover exact
  pressure pulses, walls/channels, fan-biased Steam, hot/cold buoyancy, Fire
  plumes, one-shot Oil ignition, pressure thresholds, odd/partial/tiny worlds,
  mid-convection and post-ignition replay, restore failure boundaries, and the
  Water/Oil transposition regression. A real hidden Wayland presentation created
  before injected post-submit failure rejects `render` with the typed poisoned
  error while camera/field setters and cleanup waits remain usable. Pressure-pulse
  and checkerboard/worst-mode stress run through 2,048 GPU ticks while remaining
  finite and bounded.
- All 17 bounded persistence tests pass V2 known bytes/CRC, exact AirCell bits,
  V1 migration, configured bounds, atomic replacement, and every malformed air
  relation/component. Screenshot tests preserve deterministic material colors
  and the fan override. The app passes 14 pure interaction/overlay tests,
  including exact fan `aux` painting.
- Validation-enabled offscreen presentation passes exact pressure, velocity,
  ambient-temperature, ordinary-Wall, tagged-fan, unknown-mode fallback,
  fine-to-coarse mapping, outside-background, camera, and egui ordering pixels.
- The generated Vulkan 1.2 module contains exactly 17 manifest and SPIR-V entry
  points and passes `spirv-val`. `SHADERS.lock` matches shader source SHA-256
  `b9b41e9fc34446fd8a5535259d6cfdb998499ed70bc840e03df3e93d08da5129`,
  shared source SHA-256
  `0576da66da1ffe49700caa691634689360a0074a2f03723890f937b45e9d1e91`,
  and output SHA-256
  `715ad1f02c5304237198313fc724ac1ea49638303b9e2eddd2e84df5c852193c`.
- `just check` passes formatting, warning-denied workspace clippy, all workspace
  tests, and documentation tests with 35 shared, 36 reference, 35 engine, and 14
  app tests.
- A validation-enabled Wayland/niri session on AMD Radeon 760M RADV rendered all
  four display modes, painted a tagged fan with target `(1, 0)`, and inspected
  the same fine/coarse location as Cell `(181, 84)` and AirCell `(45, 21)`.
  The inspector decoded `aux = 0x464e0020`, the exact fan target `(1, 0)`, and
  live pressure, velocity, and ambient-temperature values. The compositor then
  resized the window from `936x1134` to `700x800`; the scrollable panel retained
  access to the complete synchronized inspector. Compositor close exited the
  application with status zero and no Vulkan validation, synchronization, or
  shutdown error.

Exit gate: bounded pressure propagation, exact obstruction, fan/material
advection, pressure-sensitive Water/Steam behavior, conservative ambient heat,
open-boundary convection, V1→V2 persistence, field overlays, analytic stability,
long-run CPU stability, and validation-enabled GPU stability all pass with the
recorded evidence above.

Exit gate result: passed 2026-07-11. All analytic, host, shader, persistence,
validation-enabled GPU, offscreen presentation, live UI, resize, inspection,
and clean-close requirements above are green.
