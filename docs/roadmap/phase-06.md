# Phase 6 — Thermal phases and combustion

Add deterministic colored heat transport, hysteretic phase changes, Ice, Steam, Fire, Wood, Lava, synchronous contact reactions, bounded lifecycle state, and compact thermal diagnostics.

Status: in progress (design frozen 2026-07-11).

## Temperature and Cell ownership

The authoritative grid remains one row-major 16-byte `Cell` buffer. Temperature is a Celsius-like offset from a 20 °C room baseline: stored `0.0` is ordinary room temperature, preserving the benign interpretation of existing Phase 5 saves and edits. Every thermal input and output is made finite and clamped to `[-200, 2000]`; repair/clamp events are diagnostic rather than silent.

Matter continues to swap the complete Cell. Thermal code owns `temperature`, the low 16 lifetime bits of `flags_lifetime`, transient repair bit 29, bit 30 (`BURNING`), and bit 31 (`THERMAL_INITIALIZED`). Bits 16–28 and `aux` remain opaque payload and survive motion, reversible phases, ignition, and extinction. Canonical destruction to Empty clears the complete Cell. Legacy Phase 6 materials lacking the initialization bit receive the exact fresh defaults below and return unchanged on their first thermal tick; lifecycle decrement, reactions, and the room bath begin on the following tick. Ordinary Phase 1–5 materials retain stored temperature zero.

| Material | Motion | Density | Dispersion / 256 | Heat capacity | Conductivity | Fresh temperature | Fresh life |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty | Empty | 0 | 0 | 0 | 0 | 0 | 0 |
| Wall | Solid | 255 | 0 | 4.0 | 0.05 | 0 | 0 |
| Sand | Powder | 180 | 0 | 0.8 | 0.10 | 0 | 0 |
| Stone | Solid | 220 | 0 | 1.0 | 0.20 | 0 | 0 |
| Metal | Solid | 240 | 0 | 0.5 | 0.50 | 0 | 0 |
| Water | Liquid | 100 | 256 | 4.0 | 0.30 | 0 | 0 |
| Oil | Liquid | 80 | 96 | 2.0 | 0.10 | 0 | 0 |
| Smoke | Gas | 10 | 160 | 1.0 | 0.08 | 200 | 120 |
| Steam | Gas | 4 | 224 | 2.0 | 0.12 | 100 | 0 |
| Fire | Gas | 1 | 224 | 1.5 | 0.35 | 780 | 48 |
| Wood | Solid | 180 | 0 | 1.5 | 0.25 | 0 | 0 |
| Ice | Solid | 115 | 0 | 2.0 | 0.25 | -40 | 0 |
| Lava | Liquid | 210 | 24 | 2.0 | 0.30 | 1180 | 0 |

Spark and corrupt identifiers remain inert and insulating until Phase 9. Gas displacement is density-aware, so Fire rises through Steam and Smoke, and Steam rises through Smoke.

## Heat transport

One tick executes four separate pair colors in the fixed order horizontal-even, horizontal-odd, vertical-even, vertical-odd. Horizontal color `p` owns `(2x+p, y) ↔ (2x+p+1, y)`; vertical color `p` owns `(x, 2y+p) ↔ (x, 2y+p+1)`. Each invocation owns both complete cells of one checked pair, so a color has no overlapping writes. Odd tails are skipped rather than padded or wrapped.

For two conducting cells, using heat capacity `C`, conductivity `K`, and original temperatures:

```text
Teq   = (Ca × Ta + Cb × Tb) / (Ca + Cb)
alpha = min(Ka, Kb)
Ta'   = Ta + alpha × (Teq - Ta)
Tb'   = Tb + alpha × (Teq - Tb)
```

Empty, Spark, and invalid cells do not conduct. The update is symmetric and conserves `C×T` up to bounded `f32` rounding. Pure tests freeze pair reversal, uniform-temperature invariance, Metal-versus-Stone/Wood rates, extreme finite inputs, and the analytic error bound `16 × f32::EPSILON × max(1, |CaTa| + |CbTb|)` before any lifecycle bath or chemical source is applied.

## Synchronous phases, reactions, and lifecycles

After all four heat colors, `thermal_evaluate` reads the stable authoritative grid, reads at most four checked cardinal neighbors, and writes exactly one complete proposal Cell per index. It never writes the authoritative grid. `thermal_commit` then reads every proposal and writes exactly one authoritative Cell. This snapshot/apply split prevents neighbor races, color-order-dependent ignition, and same-tick combustion cascades.

Inclusive local hysteresis is:

- Water `<= -20` → Ice; Ice `>= -18` → Water.
- Water `>= 80` → Steam; Steam `<= 78` → Water.
- Stone `>= 1080` → Lava; Lava `<= 880` → Stone.
- Oil `>= 180` → Fire with life 80.
- Smoke `>= 430` → Fire with life 32.
- Wood `>= 280` begins burning in place with life 160.

Cardinal Fire or Lava may ignite preheated Oil (`>= 60`) or Wood (`>= 100`); Wood first enters the solid burning state rather than disappearing. Burning Wood has a 700-temperature floor, is quenched by Water/Ice, and becomes Fire with life 24 when its fuel life expires. Fire has a 780-temperature floor; Water/Ice contact, post-conduction temperature below 620, or lifetime expiration turns it into Smoke. New Smoke receives temperature 200 and life 120; when that nonzero life expires it becomes canonical Empty. Pre-Phase-6 Smoke with zero life is initialized once rather than destroyed immediately.

Water or Ice cardinally adjacent to Lava flashes to Steam at no less than 100. Lava with at least three Water/Ice cardinal neighbors quenches to Stone; one or two contacts cool it through conduction but do not force solidification. Contact decisions read only the stable post-conduction snapshot, so a newly ignited cell cannot ignite a second cell until the next tick.

Phase changes preserve finite temperature, generic flag bits, and `aux`; lifecycle-owned bits are initialized or cleared as specified. After reaction resolution, occupied active non-source materials relax toward room baseline by the binary-exact factor `1023/1024`. Empty, inert Spark/corrupt cells, Fire, burning Wood, and Lava do not receive this fixed bath. Phase 7 replaces the fixed bath with ambient-air coupling.

## GPU graph and diagnostics

The full linear graph is:

```text
apply edits
  → matter p0 → p1 → p2 → p3
  → heat H0 → H1 → V0 → V1
  → thermal evaluate → thermal commit
  → material statistics → thermal diagnostics
```

Heat uses 8×8 workgroups. Horizontal groups are `ceil(width/16) × ceil(height/8)` and vertical groups are `ceil(width/8) × ceil(height/16)`. Evaluate, commit, statistics, and diagnostics use one 64-thread invocation per cell. Dispatch-limit validation covers every shape.

The proposal buffer is device-preferred `Cell × cell_count` scratch, fully overwritten before every read and never persisted or presented. A separate host-visible 32-byte `ThermalDiagnostics` buffer contains repaired/clamped count, phase transitions, ignitions, extinguishments, burnouts, currently burning cells, hot cells, and cold cells. Evaluate resets it through a declared host write and atomically records events; the final diagnostic scan atomically records state counts. The edit-only graph remains non-simulating and becomes `edit → material statistics → reset/current thermal diagnostics`; it never conducts, reacts, changes lifecycle, or advances the tick. Restore resets diagnostics while restoring exact persisted Cells.

Every grid/proposal conflict has a declared storage access and explicit happens-before edge. Queue-family acquire-release `u32` atomics are used only for commutative diagnostics. `Flight(1)`, the context execution gate, and the oldest-frame wait continue to exclude presentation, persistence, inspector, and edit-only overlap. `SimPushConstants` remains the frozen 32-byte ABI; `partition` selects matter or heat color.

## Acceptance

- Hard-coded unit vectors cover every inclusive threshold and both hysteresis bands; pure conduction known answers cover horizontal/vertical colors, no-wrap tails, uniform fields, reversal symmetry, finite clamps, payload ownership, and weighted-energy error.
- The independent `sand-reference` implementation duplicates literal tables and scalar pair iteration without importing production thermal helpers. It clones the stable post-heat world for row-major reaction evaluation, structurally differing from the GPU proposal/commit path.
- Validation-enabled GPU scenarios compare every field after every tick for metal bars, Water/Ice/Steam cycles, Stone/Lava cycles, odd/tiny mixed-payload worlds, and a bounded Wood/Oil/Fire/Smoke chamber. Integer fields are exact; temperature tolerance is `1e-3` plus the stricter per-color energy bound.
- Semantic predicates require Water+Ice+Steam and Stone+Lava family conservation outside contact sources, Metal heat spread faster than Stone/Wood, no same-tick Manhattan fire leap, Wood/Oil monotone fuel consumption, bounded Fire→Smoke→Empty extinction, immutable boundaries, stable IDs, finite bounded temperatures, and independently counted diagnostics/material counters.
- Persistence round-trips all 14 material IDs, finite temperature bits, generic flags, Fire/burning-Wood life, and aux. A mid-burn snapshot advanced, restored, and replayed must match the first run and CPU oracle. Inspector and screenshot tests freeze lifetime/temperature and the five new palette colors.
- Generated SPIR-V, source/output hashes, `spirv-val`, `just check`, validation/synchronization GPU tests, and a live UI palette/inspector/resize/close session must pass.

Exit gate: transition, conduction, combustion, and bounded thermal-error tests pass.
