# XLA Agentic Development

Skills and agents for Google TPU development, usable from both Claude Code and OpenAI
Codex. The skill bodies under `skills/` are the single source of truth; `.agents/skills/`
holds symlinks so Codex discovers them at repo scope.

## Using the skills

Invoke by name — `$tpu-pallas-writing` in Codex, `/tpu-pallas-writing` in Claude Code —
or just describe the task and let description matching route you.

| Skill | Use when |
|---|---|
| `tpu-env-setup` | Provisioning a TPU, installing the stack, or JAX/torch_xla cannot see a device |
| `tpu-colab-provisioning` | You need a TPU right now and don't have a VM |
| `tpu-pallas-writing` | Writing or modifying a custom TPU kernel |
| `tpu-pallas-debugging` | A Pallas kernel won't compile, hangs, or returns wrong numbers |
| `tpu-pallas-docs` | Looking up a Pallas API or TPU hardware detail |
| `tpu-profiling` | Capturing an XProf trace, for JAX or PyTorch/XLA |
| `tpu-profile-analysis` | Deciding where time actually goes |
| `tpu-hlo-artifacts` | Inspecting what XLA compiled, and static FLOP counts |
| `tpu-torch-xla-lowering` | PyTorch/XLA is slow, recompiling, or falling back to CPU |

Agents: `tpu-pallas-agent` (entry point), `tpu-pallas-writer-agent`,
`tpu-pallas-debugger-agent`, `tpu-performance-agent`. Claude Code reads them from
`agents/*.md`; Codex reads the TOML equivalents in `.codex/agents/`.

## Facts that override stale training data

The TPU ecosystem changed substantially through 2026. When working in this repo or on
TPU generally:

- **TorchTPU is announced but not released.** Do not write code against it. PyTorch/XLA
  is the working PyTorch stack.
- **JetStream (read-only Feb 2026), optimum-tpu (archived), and torchprime (archived Jun
  2026) are dead.** For HuggingFace models on TPU, the current path is vLLM TPU via the
  `tpu-inference` plugin.
- **The Cloud TPU API is deprecated and unsupported on tpu7x and later.** Provision
  through Compute Engine or GKE.
- **XProf moved to `openxla/xprof`** and installs standalone with `pip install xprof`.
  TensorBoard is optional now.
- **The TPU Pallas grid is sequential**, not parallel. Revisiting an input slice on
  consecutive iterations skips the HBM fetch — that is the accumulation idiom, not a
  race.
- **f32 matmul silently rounds through bf16** unless higher precision is requested.
- **An XProf capture writes exactly two files** (`xplane.pb` and `trace.json.gz`). The
  multi-file TensorFlow 2.x profile layout no longer exists; do not write tooling against
  it.
- **`aten::` counters in a torch_xla metrics report are CPU fallbacks** — host round-trips
  inside the device graph, and the first thing to fix.

## Contributing

See `CONTRIBUTING.md`. Two rules matter most: never copy from
`neuron-agentic-development`, and never write API pages from memory — pin a JAX version
and verify against it.
