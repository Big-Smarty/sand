# Phase 4 — Generic materials and presentation

Add material metadata and generic solid/powder/liquid/gas behavior for Stone, Metal, Water, Oil, and Smoke. Add direct cell rendering and debug counters.

Status: in progress (design frozen 2026-07-11).

## Shared metadata ABI

`MaterialMetadata` is a 16-byte `repr(C)`/Pod value with four `u32` fields: behavior, density, dispersion, and packed RGBA8 (`r | g << 8 | b << 16 | a << 24`). Stable behavior values are Empty=0, Solid=1, Powder=2, Liquid=3, and Gas=4. Phase 4 defines explicit metadata for IDs 0–7. Future IDs 8–13 remain decodable but are inert barriers with diagnostic-magenta presentation until their owning phases define them.

| Material | Behavior | Density | Dispersion / 256 | RGBA8 |
|---|---:|---:|---:|---:|
| Empty | 0 | 0 | 0 | `0xFF140F0C` |
| Wall | 1 | 255 | 0 | `0xFF5C524C` |
| Sand | 2 | 180 | 0 | `0xFF5AB1D2` |
| Stone | 1 | 220 | 0 | `0xFF706A64` |
| Metal | 1 | 240 | 0 | `0xFFB4A591` |
| Water | 3 | 100 | 256 | `0xFFDC732D` |
| Oil | 3 | 80 | 96 | `0xFF237DB9` |
| Smoke | 4 | 10 | 160 | `0xBE8C827D` |

## Generic matter rule

The four existing disjoint 2×2 partitions remain the synchronization unit. Within a block, a moved-position mask permits each complete `Cell` to participate in at most one swap. Randomized column/diagonal priority is counter-derived and schedule-independent.

1. Powder and liquid fall vertically into Empty or Gas. Powder displaces liquid; liquid displaces only a lower-density liquid. Gas rises into Empty or condensed mobile matter.
2. A vertically blocked powder/liquid may take a legal downward diagonal; a blocked gas may take a legal upward diagonal. Contention uses deterministic random priority.
3. Unmoved liquid may spread laterally into Empty/Gas and gas into Empty according to its dispersion threshold. Solids and unknown/future materials never move and are never legal destinations.
4. Every action swaps whole `Cell` values, preserving material counts and all flags, lifetime, temperature, and auxiliary payload bits.

`sand-reference` implements the rule independently with a literal class/density table and local counter rounds. Known-answer counter vectors and hard-coded behavior assertions prevent shared production logic from self-confirming.

## GPU graph and diagnostics

The production simulation graph becomes `apply edits → p0 → p1 → p2 → p3 → statistics`. The statistics task resets its compact host-visible buffer through a declared TaskGraph host write, then atomically counts all 14 stable material IDs plus invalid IDs while reading the authoritative grid. It exposes on-demand debug counters without mapping or copying the grid.

Presentation retains a typed internal simulation source and declares the exact authoritative grid as fragment-storage-read. The simulation and presentation graphs share `Resources`, queue, `Flight(1)`, and physical buffer identity. `step` submission followed by presentation's flight wait establishes compute-write → fragment-read ordering. The cell fragment shader uses nearest row-major mapping and the shared metadata palette; unknown/future IDs render diagnostic magenta. An offscreen validation test uses the same fragment pipeline to verify palette, orientation, and edit-to-pixel changes.

## Acceptance scenarios

All scenarios compare every GPU `Cell` against the independent scalar oracle after every tick, assert complete-cell conservation and solid immobility, and add semantic predicates that do not depend on oracle equality.

- Settling: bounded sand around Stone/Metal obstacles reaches a state with no legal downward or diagonal move.
- Layering: an inverted closed Water/Oil slab converges to Oil above Water with no density inversion.
- Basin: a narrow Water column spreads into the lowest rows of a Stone basin.
- Gas rise: Smoke below a Water layer crosses the liquid and collects beneath an immutable ceiling.
- Counters: exact 14-material and invalid counts reset between radically different consecutive worlds.
- Rendering: an eight-material stripe and a 2×2 orientation fixture produce the hard-coded RGBA8 palette through validation-enabled offscreen readback; a GPU edit changes the expected pixel on the next frame.

Verification requires `just shaders`, `just check`, validation/synchronization-enabled GPU differential and counter tests, validation-enabled offscreen render readback, and a windowed resize/close run using live simulation cells.

Exit gate: settling, layering, basin, and gas-rise scenarios pass.
