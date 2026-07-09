# Vulkano source notes

Pinned source observation: TaskGraph requires explicit edges, exhaustive virtual mappings, and serialized access to persistent subresources. It has no transient allocator, uses whole-resource tracking, and its command recording validation is incomplete. `Resources` permits one collection per device. At the pinned revision, swapchain acquire drops the suboptimal flag and presentation accepts `SUBOPTIMAL_KHR` without exposing it. The project therefore uses one queue, one flight, persistent scratch resources, validation layers, an audited raw-command adapter, and proactive recreation on window size/scale changes.

Pinned revision: `de25be62563a856f5139e27bcd4d7b721ee807a3`, reviewed 2026-07-10. Re-audit this file whenever the revision changes.
