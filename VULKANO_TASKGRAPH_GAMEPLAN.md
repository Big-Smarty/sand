# Vulkano TaskGraph game plan

The project pins all Vulkano crates to `de25be62563a856f5139e27bcd4d7b721ee807a3` and records source behavior here because docs.rs versions do not represent that unreleased revision.

## Runtime shape

Create one Vulkan instance, one physical/logical device, one queue family supporting graphics, compute, transfer, and presentation, one `Resources` collection, and one `Flight`. Persistent simulation state makes `Flight(1)` mandatory: TaskGraph forbids the same subresource being used by overlapping frames.

Build virtual resources and task nodes once, add explicit edges for every conflicting access, compile the graph, then create graphics pipelines using the generated subpasses. Map every virtual resource exhaustively at execution. Keep physical resource compatibility assertions in the adapter because TaskGraph mapping checks are intentionally limited.

## Graph nodes

The current tick-advancing simulation is one 18-node linear graph:

```text
apply edits
  → matter p0 → p1 → p2 → p3
  → heat H0 → H1 → V0 → V1
  → cell/ambient coupling
  → thermal evaluate → air sources → thermal commit
  → air pressure → air velocity → air transport
  → material statistics → thermal diagnostics
```

The interleaved `evaluate → sources → commit` order lets sources compare stable Cells with complete proposals without exposing a partially committed reaction state. Canonical air A is restored at every completed tick; B and the obstruction mask are scratch. Presentation remains a separate two-node graphics graph: Cells plus canonical A render to the framebuffer, then the egui overlay blends over it. Overlay vertex and atlas prefixes are declared host writes recorded inside the overlay task, not separate upload nodes. Each node declares exact compute/transfer/fragment/color-attachment access. Global phase boundaries are separate nodes because workgroup barriers cannot synchronize separate workgroups.

## Synchronization and failure behavior

TaskGraph does not infer missing happens-before paths from hazards. Graphs must be weakly connected and acyclic. Automatic barriers occur between nodes, while multiple dispatches recorded inside one task need explicit barriers. Resource tracking is whole-resource granularity. Use one queue to avoid ownership-transfer and redundant-semaphore paths.

Handle zero extents, resize, out-of-date swapchains, device loss, and shutdown explicitly. At the pinned revision, TaskGraph discards the acquire suboptimal flag and treats present `SUBOPTIMAL_KHR` as success; proactively recreate on winit resize/scale changes and re-audit that workaround when upgrading. Treat TaskGraph and raw SPIR-V loading as unsafe integration boundaries and run Vulkan synchronization validation in every GPU integration test. A multi-buffer restore validates before GPU work; once its copy execute is entered, an execute, wait, or post-copy diagnostic-publication failure is treated as possibly submitted and poisons simulation GPU-state operations and presentation rendering because TaskGraph cannot roll partially executed device work back.

## Shader and descriptor policy

Rust-GPU produces precompiled SPIR-V for named entry points. The current module contains seventeen exact entry points. The host validates the bytes with `spirv-val`, checks that generated-manifest names and SPIR-V `OpEntryPoint` names match the locked set, then loads the module and validates descriptor/push-constant expectations through Vulkano pipeline reflection and explicit ABI tests. Fixed bindful descriptors are used; bindless is deliberately deferred. GLSL fallback modules are permitted only for a documented rust-gpu blocker and must preserve the same manifest ABI.

Primary sources: [Vulkano TaskGraph source](https://github.com/vulkano-rs/vulkano/tree/de25be62563a856f5139e27bcd4d7b721ee807a3), [execution source](https://github.com/vulkano-rs/vulkano/blob/de25be62563a856f5139e27bcd4d7b721ee807a3/vulkano-taskgraph/src/graph/execute.rs), and [TaskGraph API docs](https://docs.rs/vulkano-taskgraph/0.35.1/vulkano_taskgraph/).
