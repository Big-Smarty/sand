# Model routing research

Verified 2026-07-09 against the official [model guide](https://learn.chatgpt.com/docs/models)
and [subagent guide](https://learn.chatgpt.com/docs/agent-configuration/subagents).
The concise routing and fallback policy is normative in `AGENTS.md`. Custom
agent files provide actual project-scoped pins; unavailable pins fall back to
inherited session capability rather than blocking work.
