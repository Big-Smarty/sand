# Phase 10 — Portability, documentation, and release

Add pinned CI, Lavapipe tests, RADV benchmarks, Wayland/X11 checks, packaging, notices, migration scaffolding, fault injection, and final audits.

The portability matrix must retain V1→V2 fixtures, exact V2 Cell/AirCell replay, the 17-entry shader manifest/lock, 100,000-tick CPU air stability, validation-enabled long GPU air runs, and the shared post-submission restore-poison behavior. Window checks must exercise material plus all three field modes, fan painting, synchronized coarse inspection, high-DPI resize, and graceful close on Wayland and X11. Fault injection must distinguish transactional pre-submit rejection from possibly partial submitted multi-buffer work without attempting an unsound rollback.

Exit gate: clean locked clone build, generated 17-entry shader diff clean, V1/V2 migration and poison fixtures green, all phase gates green, clean Git state, and local v0.1.0 tag.
