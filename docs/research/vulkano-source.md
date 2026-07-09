# Vulkano source notes

Pinned source observation: TaskGraph requires explicit edges, exhaustive virtual mappings, and serialized access to persistent subresources. It has no transient allocator, uses whole-resource tracking, and its command recording validation is incomplete. The project therefore uses one queue, one flight, persistent scratch resources, validation layers, and an audited raw-command adapter.

Pinned revision: `de25be62563a856f5139e27bcd4d7b721ee807a3`, reviewed 2026-07-09. Re-audit this file whenever the revision changes.
