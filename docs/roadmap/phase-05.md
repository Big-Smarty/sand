# Phase 5 — Interactive sandbox and persistence

Add egui/egui-winit input, in-tree TaskGraph overlay renderer, palette/tools, camera, pause/step, inspector, screenshots, and versioned save/load.

Status: in progress (design frozen 2026-07-11).

## Application and input ownership

`sand-app` owns `egui::Context`, `egui_winit::State`, interaction state, and pending user commands. Every window event is offered to egui first; close/resize/scale lifecycle events always reach the app, while consumed pointer/keyboard events never paint, pan, zoom, or trigger shortcuts in the world. Coordinates remain logical points through egui and convert exactly once to physical pixels/world cells using the current scale factor and camera. Focus loss releases held tools.

The bounded interaction state contains selected material, Brush/Erase/Inspect/Pan tool, integer brush radius, non-wrapping command ordinal, camera center/zoom, paused flag, and a saturating queued-step count. Brush strokes supercover consecutive cursor cells, stamp clipped integer disks, emit unique index-sorted edits, and never edit under UI capture. Camera transforms are pure invertible functions with finite logical points-per-cell clamped to `[0.25, 128]`; cursor-anchored zoom preserves the world point under the pointer across DPI changes. Space toggles pause; period queues exactly one tick while paused. Inspector reads one explicitly requested cell through a synchronized 16-byte staging transfer, not a production-frame grid read.

Running submits one full edit-plus-four-partition step per requested simulation frame. Paused queued steps each execute exactly one full tick. Paused edits with no queued step use a separate edit/statistics graph and do not increment the tick; paused redraws with neither perform no simulation submit. Presentation replaces the Phase 4 fragment constants with a camera ABI containing grid/framebuffer extents, center, and physical pixels per cell; pixels outside the grid use a fixed background instead of clamping edge cells.

## In-tree overlay renderer

Presentation adds a second graphics task after direct cell rendering on the same framebuffer: `cells → egui overlay`. The app tessellates egui and expands indexed meshes into bounded `OverlayVertex` storage. The overlay task declares host writes and vertex/atlas shader reads, uploads the current vertex prefix and managed font-atlas pixels through `TaskContext`, then issues one alpha-blended draw per physical-pixel clip rectangle with dynamic scissor. Rust-gpu overlay vertex/fragment entry points read storage-bound vertices and RGBA8 atlas pixels; no external Vulkano renderer or legacy submission path is used. Capacities and texture dimensions are checked before upload, and overflow returns a typed error rather than truncating.

High-DPI acceptance covers 1.0, 1.5, and 2.0 scale factors: point/pixel conversion, scissor rounding/clamping, camera mapping, brush footprint, and egui consumption remain stable. A validation-enabled offscreen overlay test checks alpha blending, atlas sampling, clipping, orientation, and ordering over live cell presentation.

## Persistence and screenshots

`Snapshot` contains width, height, seed, tick, and complete row-major `Cell` values. The V1 save format is little-endian: 56-byte header (`SANDSAV\0`, version 1, header length, flags, dimensions, seed/tick, cell/payload lengths, CRC32, reserved) followed by 16 bytes per complete Cell. Decode validates exact length/no trailing bytes, checked dimensions and configured allocation bounds before allocation, CRC, stable material IDs, finite temperatures, flags/reserved/version, and payload relations. Unsupported future versions and corrupt/bounded/IO failures are distinct errors.

Save is an explicit user-requested staged GPU snapshot under the context execution gate. File replacement writes and syncs a unique same-directory temporary file, renames atomically, then syncs the directory on Unix. Load validates fully before replacing GPU state, then uploads complete cells and resumes seed/tick. Failures leave the current simulation and existing save untouched.

Screenshots are explicit user requests. They use a synchronized snapshot, the shared material palette, and a deterministic RGBA8 PNG encoder; filenames are collision-safe. Screenshot/save/inspect transfers may wait the flight but never enter the normal frame path.

## Acceptance

- Pure tests cover camera round trips, high-DPI conversions, brush disks/bounds/sequences, pause/single-step, UI event consumption, scissor conversion, and texture-delta updates.
- Overlay GPU tests prove ordering, blending, clipping, atlas sampling, resize/scale changes, and exact pixels under validation/synchronization validation.
- Persistence tests cover exact V1 layout/CRC, full-cell round trips, bounds, truncated/trailing/bad-checksum/header/flags/reserved/future-version/dimension/length/material/nonfinite-temperature rejection, and atomic replacement cleanup.
- End-to-end tests cover save → mutate → load restoration, screenshot dimensions/colors, inspector identity, and a live high-DPI resize/input/graceful-close session.

Exit gate: high-DPI/input/UI tests and corrupt-save rejection pass.
