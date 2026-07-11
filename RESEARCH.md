# Research index

Research is dated, source-linked, and separated from normative architecture decisions. Claims are marked as documented guarantee, pinned-source observation, or empirical result.

| Topic | Detailed notes | Status |
|---|---|---|
| Vulkano TaskGraph | [VULKANO_TASKGRAPH_GAMEPLAN.md](VULKANO_TASKGRAPH_GAMEPLAN.md), [detailed TaskGraph notes](docs/research/vulkano-taskgraph.md), [source summary](docs/research/vulkano-source.md) | pinned revision reviewed 2026-07-10 |
| Rust-GPU | [rust-gpu.md](docs/research/rust-gpu.md) | pinned alpha behavior reviewed 2026-07-11 |
| GPU CA | [gpu-ca.md](docs/research/gpu-ca.md) | algorithm selected |
| Thermal materials | [thermal-materials.md](docs/research/thermal-materials.md) | Phase 6 behavior, pair transport, reactions, and lifecycles implemented and validation-verified 2026-07-11 |
| Liquid density displacement | [liquid-displacement.md](docs/research/liquid-displacement.md) | four-position circulation implemented and validation-verified 2026-07-11 |
| Coarse air fields | [air-fields.md](docs/research/air-fields.md) | Phase 7 analytic, implementation, GPU, persistence, field-display, and live-window gates verified 2026-07-11 |
| Activity scheduling | [activity-scheduling.md](docs/research/activity-scheduling.md) | Phase 8 tile, indirect-dispatch, timestamp, and benchmark design reviewed against the pinned source 2026-07-11 |
| Powder Toy behavior/licensing | [powder-toy.md](docs/research/powder-toy.md) | behavioral reference only |
| UI and toolchain | [ui-toolchain.md](docs/research/ui-toolchain.md) | egui input, atlas, and TaskGraph overlay verified 2026-07-11 |
| Codex model routing | [models.md](docs/research/models.md) | reviewed 2026-07-09 |

New dependency pins, shader ABI changes, and synchronization changes require a new dated entry here and a matching ADR or architecture update.
