# Phase 1 — Research, governance, and GPU probe

Create the workspace, toolchain pins, docs, licenses, agent roles, and shader manifest. Compile a minimal rust-gpu compute shader, validate it, dispatch it through pinned TaskGraph, and read back a known result with validation enabled.

Exit gate: `cargo +1.97.0 check`, shader validation, headless GPU roundtrip, and docs link checks pass.
