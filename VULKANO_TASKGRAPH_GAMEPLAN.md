# Vulkano TaskGraph game plan

The project pins all Vulkano crates to `de25be62563a856f5139e27bcd4d7b721ee807a3` and records source behavior here because docs.rs versions do not represent that unreleased revision.

## Runtime shape

Create one Vulkan instance, one physical/logical device, one queue family supporting graphics, compute, transfer, and presentation, one `Resources` collection, and one `Flight`. Persistent simulation state makes `Flight(1)` mandatory: TaskGraph forbids the same subresource being used by overlapping frames.

Build virtual resources and task nodes once, add explicit edges for every conflicting access, compile the graph, then create graphics pipelines using the generated subpasses. Map every virtual resource exhaustively at execution. Keep physical resource compatibility assertions in the adapter because TaskGraph mapping checks are intentionally limited.

## Graph nodes

The initial graph is linear: edit upload/apply, four Margolus matter passes, lifecycle/reactions, four heat pair passes, coarse-air passes, presentation, UI atlas upload, UI overlay, and present. Each node declares exact compute/transfer/fragment/color-attachment access. Global phase boundaries are separate nodes; workgroup barriers cannot synchronize separate workgroups.

## Synchronization and failure behavior

TaskGraph does not infer missing happens-before paths from hazards. Graphs must be weakly connected and acyclic. Automatic barriers occur between nodes, while multiple dispatches recorded inside one task need explicit barriers. Resource tracking is whole-resource granularity. Use one queue to avoid ownership-transfer and redundant-semaphore paths.

Handle zero extents, resize, out-of-date swapchains, device loss, and shutdown explicitly. At the pinned revision, TaskGraph discards the acquire suboptimal flag and treats present `SUBOPTIMAL_KHR` as success; proactively recreate on winit resize/scale changes and re-audit that workaround when upgrading. Treat TaskGraph and raw SPIR-V loading as unsafe integration boundaries and run Vulkan synchronization validation in every GPU integration test.

## Shader and descriptor policy

Rust-GPU produces precompiled SPIR-V for named entry points. The host validates the bytes with `spirv-val`, checks Vulkano reflection against the checked-in manifest, then loads them in one audited module. Fixed bindful descriptors are used; bindless is deliberately deferred. GLSL fallback modules are permitted only for a documented rust-gpu blocker and must preserve the same manifest ABI.

Primary sources: [Vulkano TaskGraph source](https://github.com/vulkano-rs/vulkano/tree/de25be62563a856f5139e27bcd4d7b721ee807a3), [execution source](https://github.com/vulkano-rs/vulkano/blob/de25be62563a856f5139e27bcd4d7b721ee807a3/vulkano-taskgraph/src/graph/execute.rs), and [TaskGraph API docs](https://docs.rs/vulkano-taskgraph/0.35.1/vulkano_taskgraph/).
