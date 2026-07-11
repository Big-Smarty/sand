# Liquid density displacement

Reviewed 2026-07-11 after live Water/Oil behavior exposed a deterministic same-column displacement artifact. The recommended geometry was adopted in the amended Phase 4 rule and independently validation-tested; no upstream implementation is copied.

## Current artifact

The shared Margolus rule tries vertical motion before diagonal or lateral motion. `can_fall` permits a Liquid to enter a lower-density Liquid, so Water (density 100) directly swaps with Oil (density 80). The complete-Cell swap conserves state, but it puts the displaced Oil in Water's exact source cell and marks both positions moved. Oil therefore cannot take a lateral route in that 2×2 invocation. Four matter partitions per tick make the piston-like exchange especially visible.

Oil moving upward is not itself wrong. A denser fluid above a lighter one is Rayleigh–Taylor unstable: dense fingers descend while lighter fluid rises. The artifact is the uniform, instantaneous two-cell transposition rather than a developing lateral/fingering path. NASA's water-over-oil experiments likewise describe a heavy-over-light interface that develops fingers rather than swapping complete vertical columns: [NASA TM-4456](https://ntrs.nasa.gov/api/citations/19930013982/downloads/19930013982.pdf).

## Pinned behavioral sources

Powder Toy commit [`d947ed2`](https://github.com/The-Powder-Toy/The-Powder-Toy/commit/d947ed2626c7f7dc331a5e04a6e8f00e645ec824) uses the same underlying density collision: WATR weight 30 exceeds OIL weight 20, the movement table permits only the heavier mover to swap, and a displaced particle receives the mover's old location. Powder Toy makes that primitive appear smoother with floating-point position/velocity, air coupling, diagonal retries, and liquid path searches up to 30 cells: [movement table](https://github.com/The-Powder-Toy/The-Powder-Toy/blob/d947ed2626c7f7dc331a5e04a6e8f00e645ec824/src/simulation/SimulationData.cpp#L99-L139), [WATR](https://github.com/The-Powder-Toy/The-Powder-Toy/blob/d947ed2626c7f7dc331a5e04a6e8f00e645ec824/src/simulation/elements/WATR.cpp), [OIL](https://github.com/The-Powder-Toy/The-Powder-Toy/blob/d947ed2626c7f7dc331a5e04a6e8f00e645ec824/src/simulation/elements/OIL.cpp), [liquid fallback](https://github.com/The-Powder-Toy/The-Powder-Toy/blob/d947ed2626c7f7dc331a5e04a6e8f00e645ec824/src/simulation/Simulation.cpp#L3146-L3248).

Modified Margolus automata can use probabilistic whole-block transitions to reduce obvious lattice artifacts while retaining parallel ownership and conservation. Devlin and Schuster demonstrate that approach for granular friction; its exact sand constants are not transferable to two liquids, but the transition technique is compatible with this architecture: [Probabilistic Cellular Automata for Granular Media in Video Games](https://arxiv.org/abs/2008.06341). Falling Turnip is a closer implementation precedent for expressing gravity/fluid behavior as complete 2×2 permutations and property-testing conservation: [design](https://github.com/tranma/falling-sand-game/blob/a10eca64c1b98b3b51813462443aafbbe4ce8476/README.md#L10-L34), [permutation rules](https://github.com/tranma/falling-sand-game/blob/a10eca64c1b98b3b51813462443aafbbe4ce8476/repa/Gravity.hs#L36-L86), [conservation property](https://github.com/tranma/falling-sand-game/blob/a10eca64c1b98b3b51813462443aafbbe4ce8476/repa/QC.hs#L11-L17).

## Recommended bounded rule

Retain the existing race-free 2×2 ownership and complete-Cell permutations, but remove direct vertical Liquid/Liquid transpositions:

1. Preserve vertical falls into Empty/Gas, powder displacement, and gas motion.
2. When a denser Liquid is blocked by a lighter Liquid, first prefer a free downward diagonal.
3. When both lower cells are the same lighter material and the opposite upper cell is Empty/Gas, rotate all four positions as a circulation. For `[Dense, Empty/Gas; Light0, Light1]`, the exact result is `[Empty/Gas, Light1; Dense, Light0]`, with a mirrored rule for the other column. The dense cell continues vertically, the directly displaced light cell moves sideways, the second light cell rises into the adjacent free surface, and the vacancy fills the dense cell's source. Distinct full-Cell payloads remain attached to their cells, and no Oil cell enters Water's exact old position.
4. Only when all four cells are Liquid, permit at most one counter-randomized diagonal dense/light exchange per 2×2 invocation. Normal diagonal falling never exchanges two liquids. This packed-interface exception creates uneven fingers and avoids flipping both columns wholesale.
5. A sealed one-cell-wide inverted shaft has no conservative lateral route and should remain blocked rather than reintroduce the vertical teleport. This limitation must be explicit.

The implemented first step freezes geometry without speculative rate tuning. If diagonal exchange later proves too fast, it may be gated with a deterministic integer probability derived from density contrast and mobility. An Atwood-like density fraction or a density-fraction × dispersion heuristic is suitable only as a visual control; it is not a claim of solving Navier–Stokes. True momentum, surface tension, and vortices require separate directional/velocity/interface state and a larger solver redesign. Phase 7 now applies bounded AirCell velocity before gravity/circulation, but only through Empty/Gas destinations (or Gas into denser Gas). Shared, independent-reference, and validation-enabled GPU fixtures confirm that this bias preserves full payloads, stable Oil-over-Water, wide-pool circulation, and the sealed-shaft no-transposition rule; air does not replace the occupancy rule.

## Required acceptance

- Hard-coded mirrored four-position circulation vectors with distinct full-Cell payloads.
- No vertical Liquid/Liquid transposition for any random word.
- At most one diagonal density exchange per packed 2×2 block; stable Oil-over-Water never moves.
- A deliberately blocked one-cell shaft and a wide perturbed inverted pool that forms fingers and eventually layers.
- Exact permutation/conservation, opaque payload preservation, immovable solids/corrupt IDs, and non-increasing density-weighted vertical moment.
- Counter-known probability pass/fail vectors if rate gating is enabled.
- Independent reference implementation, deterministic replay, every partition/odd-tail boundary, validation-enabled per-tick GPU differential, existing Phase 4 layering, and all Phase 6 thermal gates.

The production change is local to the shared pure 2×2 rule and shader-reachable source; it needs no new GPU buffer, descriptor, TaskGraph node, or hazard. It does require an independently written oracle rule, regenerated SPIR-V/manifest/lock hashes, and refreshed Phase 4 behavioral documentation.
