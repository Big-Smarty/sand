# Project instructions

## Completion

- Treat the ten phases in `ROADMAP.md` as the source of truth. A full-roadmap task is not complete until every phase gate, test, documentation update, and release check is green.
- For scoped work, complete only the assigned phases and record the wider project as incomplete.
- Mark phase completion directly in `ROADMAP.md` with checkboxes. A phase may be checked only after its detailed exit gate has passed and the evidence is recorded in that phase document.
- Maintain `STATUS.md` as the current project-wide status report. Update it whenever a phase changes state or a meaningful capability, blocker, verification result, dependency pin, or performance result changes.
- Before ending any implementation task, reconcile `ROADMAP.md`, `STATUS.md`, and the detailed phase documents so they describe the same state.

## Documentation and research

- Document public Rust APIs, modules, shader entry points, bindings, buffer layouts, synchronization, safety invariants, and non-obvious performance logic.
- Keep `RESEARCH.md` as the index and put detailed evidence in `docs/research/`. Research current Vulkano and rust-gpu behavior from the pinned source revisions, not stale docs alone.
- Update the corresponding architecture and phase document in the same change as behavior.

## Engineering and Git

- Production simulation state is GPU-owned and runs through Vulkano TaskGraph. CPU simulation code is test-only.
- Every unsafe block needs a local `SAFETY:` proof. Every TaskGraph hazard needs a declared access set and happens-before path.
- Run `just check` (or the narrowest equivalent) before committing. Use conventional atomic commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`); do not commit failing tests, generated drift, secrets, or unrelated edits.
- Preserve user changes. Do not rewrite history or push without explicit instruction.

## Models and delegation

Project agent roles live in `.codex/agents/`. Use GPT-5.6 Sol/high for architecture, unsafe Vulkan, shader correctness, difficult debugging, and final reviews; Terra/medium-high for implementation, research, tests, and routine docs; Luna/low-medium only for mechanical indexing and formatting.

If a requested model or reasoning level is unavailable, fall back by capability: Sol -> generic GPT-5.6 -> GPT-5.5 -> strongest available; Terra -> generic GPT-5.6 -> Sol -> GPT-5.5 -> current; Luna -> Terra -> generic GPT-5.6 -> current. Model availability is surface-specific; do not block work on a model name.

## Security

- Never store administrator passwords, API keys, or other credentials in this repository or shell history. Use one-time interactive authentication or an OS secret service outside the repository.
- Generated SPIR-V is committed only with its manifest, source hash, compiler/toolchain pin, and independent validation evidence.
