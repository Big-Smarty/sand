# GPU cellular-automata research

The primary matter update is a four-partition modified Margolus scheme. Disjoint 2×2 ownership prevents destination races and supports swaps without atomics. Wider interactions use colored pair passes. Activity masks and indirect dispatch are deferred until dense correctness is established.

The authoritative state remains GPU-resident. A CPU reference is test-only. Counter-based integer randomness prevents scheduling-dependent choices. Heat and air are floating-point visual fields, so cross-vendor bitwise replay is not promised.

Reference: [Devlin and Schuster](https://arxiv.org/abs/2008.06341). Do not copy code from unlicensed GPU sand demonstrations.
