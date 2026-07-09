# Architecture overview

`sand-app` owns window/input/UI; `sand-engine` owns GPU state and graphs; `sand-shared` owns ABI and pure rules; `sand-shaders` owns SPIR-V entry points; `sand-reference` is test-only; `xtask` owns reproducible tooling. The frame is input → GPU edit → four matter partitions → thermal/air fields → direct presentation → egui overlay.
