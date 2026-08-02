# Attribution

## Structural inspiration

This repository is modeled on [`aws-neuron/neuron-agentic-development`](https://github.com/aws-neuron/neuron-agentic-development)
(Copyright Amazon.com, Inc. or its affiliates), licensed under the Apache License 2.0.

What was borrowed is **methodology and structure**, not content:

- Treating `SKILL.md` as a router with bulk content in `references/`, loaded on demand.
- Tiered reference loading driven by an explicit complexity assessment, so simple tasks
  do not pay for the full reference set.
- Per-stage role assignment in multi-stage workflows ("Your role: you are a test runner.
  Do NOT debug here."), which keeps long pipelines from collapsing into freelancing.
- Iteration caps with escalation schedules for autonomous debugging loops.
- Honesty rails: report investigations that found nothing, do not claim an unmeasured
  speedup, a measurement is not a conclusion.
- Hard gates that block progress until a verifiable condition is met.
- The R-ratio methodology for numerical equivalence and its staged decomposition
  (planned for a later phase of this repository).

## What was not borrowed

No file in this repository is a copy or derivative work of any file in
`neuron-agentic-development`. All scripts, reference pages, examples, and prose are
original. The R-ratio formula itself is mathematics and not subject to copyright; the
implementation here was written from scratch.

Amazon's copyright notice deliberately does **not** appear in our `NOTICE` file, because
we do not redistribute their work.

## Upstream documentation sources

Reference pages in this repository are original condensed writing, not mirrored
documentation. Each page links its upstream source. Per-skill `references/SOURCES.md`
files map every page to the documentation it derives from.

| Source | License | Use here |
|---|---|---|
| [JAX / Pallas](https://github.com/jax-ml/jax) | Apache-2.0 | API behavior, paraphrased with links |
| [Google Cloud TPU documentation](https://docs.cloud.google.com/tpu/docs) | CC BY 4.0 | Hardware specs and provisioning, paraphrased with links |
| [OpenXLA / XLA](https://github.com/openxla/xla) | Apache-2.0 | Compiler flags, HLO semantics |
| [XProf](https://github.com/openxla/xprof) | Apache-2.0 | Profiler tool descriptions |
| [PyTorch/XLA](https://github.com/pytorch/xla) | BSD-3-Clause | Lowering, metrics, debug flags |
| [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) | Apache-2.0 | Headless TPU provisioning workflow |

Google Cloud documentation is CC BY 4.0, which imposes an attribution requirement on any
reuse. We therefore paraphrase and link rather than paste. Should any page ever
incorporate substantial upstream text verbatim, that page carries its own attribution
header and gains an entry in `NOTICE`.
