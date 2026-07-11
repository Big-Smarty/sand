# Phase 9 — Bounded advanced layer

Add Spark as a separate energy layer, metal propagation, interaction fuzzing, stress scenes, and documented shader fallbacks where required.

Phase 7 already owns one bounded Oil→Fire pressure impulse; Phase 9 must not reinterpret that source as the Spark energy layer or make it replay across a snapshot boundary. Spark propagation must coexist with canonical AirCell A/B, fan-tagged `Wall.aux`, pressure-sensitive thermal evaluation, and the eighteen-node hazard order while preserving Water/Oil's no-direct-transposition rule. Any new authoritative persistent buffer or reinterpretation of existing persisted payload requires an explicit V3 migration rather than silently changing V2. Activity scheduling from Phase 8 must wake all Spark/air/thermal consumers, and any fallback shader must preserve the same descriptor and push-constant ABI as its rust-gpu entry point.

Exit gate: energy ownership, propagation, V2→V3 migration when required, one-shot source replay, Cell/air interaction fuzzing, and fallback ABI/parity tests pass.
