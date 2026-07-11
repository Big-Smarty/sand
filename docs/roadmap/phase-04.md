# Phase 4 — Generic materials and presentation

Add material metadata and generic solid/powder/liquid/gas behavior for Stone, Metal, Water, Oil, and Smoke. Add direct cell rendering and debug counters.

Status: complete (design frozen and exit gate passed 2026-07-11; liquid-density displacement amended after live validation feedback 2026-07-11).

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

The four existing disjoint 2×2 partitions remain the synchronization unit. Within a block, a moved-position mask permits each complete `Cell` to have at most one destination. Randomized column/diagonal priority is counter-derived and schedule-independent.

1. Powder and liquid fall vertically into Empty or Gas. Powder may displace a lower-density liquid; a Liquid never directly transposes vertically with another Liquid. Gas rises into Empty or denser condensed/mobile matter.
2. A vertically blocked powder/liquid may take a legal free downward diagonal; a blocked gas may take a legal upward diagonal. Contention uses deterministic random priority.
3. Unmoved liquid may spread laterally into Empty/Gas and gas into Empty according to its dispersion threshold. Solids and unknown/future materials never move and are never legal destinations.
4. A dense Liquid over two same-material lighter Liquid cells with an adjacent Empty/Gas surface uses a four-position circulation. `[Dense, Surface; Light0, Light1]` becomes `[Surface, Light1; Dense, Light0]`, mirrored for the other column. The dense cell continues down, directly displaced Light moves sideways, the reservoir Light rises at the adjacent surface, and no Light cell teleports into the Dense cell's exact source.
5. A fully Liquid 2×2 density inversion may perform at most one counter-random-priority top-to-opposite-bottom dense/light diagonal swap. Partially blocked interfaces and sealed one-cell shafts do not exchange liquids. Stable Oil-over-Water never moves.
6. Every action explicitly permutes whole `Cell` values, preserving material counts and all flags, lifetime, temperature, and auxiliary payload bits. The liquid density-weighted top-row moment never increases, so a local action cannot worsen gravitational ordering.

`sand-reference` implements the rule independently with a literal class/density table and local counter rounds. Known-answer counter vectors and hard-coded behavior assertions prevent shared production logic from self-confirming.

## GPU graph and diagnostics

The production simulation graph becomes `apply edits → p0 → p1 → p2 → p3 → statistics`. The statistics task resets its compact host-visible buffer through a declared TaskGraph host write, then atomically counts all 14 stable material IDs plus invalid IDs while reading the authoritative grid. It exposes on-demand debug counters without mapping or copying the grid.

Presentation retains a typed internal simulation source and declares the exact authoritative grid as fragment-storage-read. The simulation and presentation graphs share `Resources`, queue, `Flight(1)`, and physical buffer identity. `step` submission followed by presentation's flight wait establishes compute-write → fragment-read ordering. The cell fragment shader uses nearest row-major mapping and the shared metadata palette; unknown/future IDs render diagnostic magenta. An offscreen validation test uses the same fragment pipeline to verify palette, orientation, and edit-to-pixel changes.

## Acceptance scenarios

All scenarios compare every GPU `Cell` against the independent scalar oracle after every tick, assert complete-cell conservation and solid immobility, and add semantic predicates that do not depend on oracle equality.

- Settling: bounded sand around Stone/Metal obstacles reaches a state with no legal downward or diagonal move.
- Layering: an inverted closed Water/Oil slab converges to Oil above Water with no density inversion.
- Liquid circulation: exact mirrored full-payload block vectors route displaced Oil laterally/up at an adjacent free surface; packed blocks exchange at most one diagonal; direct vertical Water/Oil transposition and sealed-shaft passage are forbidden for every random word.
- Liquid fingers: a perturbed 12×14 Water-over-Oil pool develops a non-flat interface, monotonically improves its density-weighted vertical ordering after every partition, deterministically replays, and reaches no per-column inversion.
- Basin: a narrow Water column spreads into the lowest rows of a Stone basin.
- Gas rise: Smoke below a Water layer crosses the liquid and collects beneath an immutable ceiling.
- Counters: exact 14-material and invalid counts reset between radically different consecutive worlds.
- Rendering: an eight-material stripe and a 2×2 orientation fixture produce the hard-coded RGBA8 palette through validation-enabled offscreen readback; a GPU edit changes the expected pixel on the next frame.

Verification requires `just shaders`, `just check`, validation/synchronization-enabled GPU differential and counter tests, validation-enabled offscreen render readback, and a windowed resize/close run using live simulation cells.

Exit gate: settling, layering, basin, and gas-rise scenarios pass.

## Exit evidence

- `SAND_GPU_TESTS=1 cargo test -p sand-engine --lib -- --test-threads=1 --nocapture` passed on AMD RADV with Khronos validation and synchronization validation. GPU cells matched the independently implemented scalar oracle after every tick.
- Settling passed in an 11×12 Stone-floor/Metal-post fixture after 64 ticks with 21 Sand cells and no legal downward/diagonal vacancy. Layering passed in the 4×10 shaft after 64 ticks with exact Oil/Water/Sand bands. Basin fill passed in the 11×10 Stone U after 96 ticks with all 21 Water cells in the lowest 7×3 rectangle. Gas rise passed in the 9×9 Water chamber after 64 ticks with all five Smoke cells beneath the ceiling.
- GPU property evidence used nonzero distinct flags/lifetime, floating-point temperature bits, and auxiliary payloads, matched the independent oracle, and preserved the sorted complete-Cell multiset. Solid coordinates and all eight Phase 4 material counts remained invariant.
- The production statistics path counted one cell in every stable ID slot 0–13 plus one invalid ID, then reset the same buffer for a consecutive all-Empty population. Exact counts and invalid reset passed.
- The validation-enabled production fragment pipeline rendered a hard-coded eight-material stripe and vertically asymmetric 2×2 orientation fixture to `R8G8B8A8_UNORM`; exact pixel readback passed, and a subsequent GPU edit changed the expected pixel on the next frame.
- `just shaders` rebuilt six rust-gpu entry points and `spirv-val --target-env vulkan1.2` passed with locked SHA-256 `5d393f2751fdb3423f6548c165d5308ec85a24cf66968b0dcd77ce1e8ba5ccb4`. `just check` passed.
- `RUST_LOG=info target/debug/sand-app` created the live 320×180 simulation/presentation path with validation enabled. The focused niri window was resized from 936×1134 to 700×600 through compositor actions and then closed through `CloseRequested`; the process exited 0 with no validation or synchronization output.
- After live feedback exposed same-column Water/Oil backfill, the amended pure rule passed exact mirrored circulation, packed-diagonal, stable-layer, partial/shaft blocking, distinct-payload, all-ID exhaustive permutation, and density-moment tests in both production and the independently written reference. A validation-enabled 256-tick GPU/reference pool differential formed nonuniform fingers and finished layered without a vertical Liquid/Liquid transposition.
