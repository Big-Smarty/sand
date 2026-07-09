# Phase 2 — Vulkan application and TaskGraph lifecycle

Implement instance/device/queue selection, one Resources collection, Flight(1), swapchain, graph adapter, resize/out-of-date handling, and fullscreen test rendering.

Status: in progress. The pinned Vulkano crates compile, the audited shader loader and TaskGraph probe are present, and the winit window shell is wired. A reusable context now owns the instance, selected graphics/compute queue, device, sole TaskGraph `Resources` collection, and configurable nonzero flight; its display path also checks presentation support. Surface creation, swapchain, and frame graph integration remain.

Exit gate: windowed/headless validation-clean presentation and graceful shutdown.
