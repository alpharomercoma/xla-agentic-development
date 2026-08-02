# Contributing

## House style for skills

Every `SKILL.md` is a **router**, not a manual. Target 120–250 lines. Bulk content lives in
`references/` and is loaded on demand.

1. **Open with a complexity assessment.** Tell the agent which references to read for a
   simple task versus a complex one, and say explicitly that simple tasks should skip
   most of them. Without this, models read everything and waste the context they need
   for the actual work.
2. **Cover both front-ends.** Every skill addresses JAX/Pallas *and* PyTorch/XLA. Neither
   is an afterthought or a trailing footnote.
3. **Assign a role per stage** in multi-stage workflows: "Your role: you are a capture
   operator. Do NOT interpret the trace." Explicit non-goals keep long workflows from
   drifting.
4. **Cap iterations** on any autonomous loop, with a stated escalation schedule and a
   stop-and-report contract.
5. **Write honesty rails** into any skill that produces a claim. A measurement is not a
   conclusion. Report investigations that found nothing. Never claim an unmeasured
   speedup.
6. **Gate hard.** If a step must succeed before the next is meaningful, say so in
   imperative terms: "Do not declare the kernel working until it matches a reference
   under `interpret=True` *and* on device."

## Sourcing rules

**Never copy from `neuron-agentic-development`.** Not scripts, not reference pages, not
prose. Write everything from scratch. See `ATTRIBUTION.md` for what we do and do not
borrow.

**Never bulk-mirror upstream documentation.** Google Cloud TPU docs are CC BY 4.0, which
creates a per-page attribution obligation. Write original condensed pages and record the
upstream URL in the skill's `references/SOURCES.md`. Condensed pages also load faster,
so this is not only a licensing concern.

**Never write API pages from memory.** Pin a JAX version, verify signatures and import
paths against it, and state the pinned version. The Pallas API surface is experimental
and moves between releases.

## Verification discipline

`VERIFICATION.md` records every example and reference page as either doc-derived or
hardware-verified. Do not mark anything verified that you have not run. If a claim rests
on documentation alone, say so — that is a useful and honest state.

Hardware constants live in `hooks/scripts/detect-tpu.py`, which is canonical. The
generations table in `skills/tpu-pallas-docs/references/architecture/tpu-generations.md`
is checked against it in CI. Never hardcode chip specs anywhere else.

## Before opening a pull request

```bash
claude plugin validate . --strict
shellcheck hooks/scripts/*.sh
ruff check .
```

Every `.py` file carries:

```python
# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
```

## Adding a skill

1. Create `skills/<name>/SKILL.md` with `name` matching the directory (required by the
   agentskills.io spec, which both Claude Code and Codex implement).
2. Symlink it for Codex: `ln -s ../../skills/<name> .agents/skills/<name>`.
3. Add a `references/SOURCES.md` if the skill has reference pages.
4. Update the tables in `README.md`.
5. If an agent should preload it, add it to that agent's `skills:` list — and note that
   an agent naming a nonexistent skill fails validation, so land the skill first.
