# Getting started

From nothing to a verified TPU kernel.

## What you need

| # | Requirement | Notes |
|---|---|---|
| 1 | Claude Code or OpenAI Codex | Either; skills are shared, agents exist in both formats |
| 2 | A TPU | A Cloud TPU VM, or Colab — see below |
| 3 | Python 3.11+ with `jax[tpu]` | And `torch_xla[pallas]` if you use the PyTorch path |
| 4 | This plugin | Install instructions in the [README](README.md) |

Unlike the Trainium equivalent, **you do not need the agent to run on the TPU host.**
Writing, debugging under `interpret=True`, HLO inspection, and documentation all work from
a laptop. Only device execution and profiling need hardware, and the Colab path reaches it
from a local terminal.

## Step 1: get a TPU

**Fastest — Colab, about a minute:**

```bash
uv tool install google-colab-cli
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,\
https://www.googleapis.com/auth/userinfo.email,\
https://www.googleapis.com/auth/colaboratory
colab whoami                                    # confirm the scopes took

colab --auth=adc new -s work --tpu v6e1
```

All four scopes matter. Ask the agent for `/tpu-colab-provisioning` and it will handle the
rest, including the traps: `--timeout` defaults to 30 seconds which is below TPU
compilation time, and an unstopped session bills to a 24-hour cap.

**Durable — a Cloud TPU VM:** ask for `/tpu-env-setup`. It will route you to Compute
Engine or GKE rather than the deprecated Cloud TPU API, and warn you that `v5litepod-8`
means 8 chips while `v4-8` means 4.

**No TPU at all:** that is workable. Say so, and the agent will use `interpret=True`
throughout. It will not claim anything is hardware-verified.

## Step 2: verify

```bash
python3 skills/tpu-env-setup/scripts/verify_tpu_env.py
```

Reports device nodes, chip generation and its constants, package versions, and
`PJRT_DEVICE` — without taking the libtpu chip lock, so it will not disturb a running
workload. A `ready-cpu-only` verdict is a legitimate state, not a failure.

Once the plugin is installed, the `SessionStart` hook runs this automatically and puts the
chip's VMEM and MXU figures into the agent's context, so kernels get correctly-sized tiles
without a round trip.

## Step 3: write a kernel

Ask the agent, in your own words:

> Write a Pallas TPU kernel that computes a numerically stable row softmax for bf16 input
> of shape [batch, seq, hidden].

What it will do, and why:

1. **Check upstream first.** If `jax/experimental/pallas/ops/tpu/` or tokamax already has
   it, using that beats writing a worse copy.
2. **Read the chip.** MXU is 128×128 through v5p and 256×256 from v6e; VMEM ranges from 16
   to 128 MiB. Tiles depend on which you have.
3. **Design the grid.** Reduction axis last, so the output block is revisited and
   accumulation is free — the TPU grid is sequential, and revisiting elides the HBM fetch.
4. **Check the block shape** against the (8,128) register tiling and the VMEM budget,
   before compiling.
5. **Verify** against a CPU reference under `interpret=True`, then on device.

## Step 4: when it breaks

Paste the error. The agent triages into one of four classes — layout, capacity,
synchronization, numerics — before editing anything, because their fixes are disjoint and
guessing costs a compile cycle each time.

The one worth knowing in advance: **a kernel that is correct under `interpret=True` but
wrong on device is usually not a bug.** f32 matmul rounds through bf16 by default, and the
CPU backend has no MXU, so interpret mode cannot show it. The precision sweep distinguishes
a real bug from a precision-policy mismatch, and "fixing" the latter by loosening the
tolerance is the wrong answer.

## Example prompts

| Goal | Say | Hardware? |
|---|---|---|
| Write a kernel | "Write a Pallas kernel for fused RMSNorm in bf16" | No |
| Understand an API | "What does `pltpu.make_async_copy` do and when do I need it?" | No |
| Check a block shape | "Will a (512, 1024) f32 block fit in VMEM on v5p?" | No |
| Fix a compile error | "This fails with RESOURCE_EXHAUSTED — here's the kernel" | No |
| Diagnose wrong numbers | "Matches in interpret mode, wrong on device" | Yes |
| Speed up PyTorch | "torch_xla training is slow, here's the metrics report" | Yes |
| See what XLA compiled | "Did my elementwise chain actually fuse?" | No |

## What it will not do

The rails are deliberate:

- **It will not call an interpret-mode pass hardware verification.** The CPU backend has
  no MXU.
- **It will not claim an unmeasured speedup.** A hypothesis is stated as one.
- **It will not debug indefinitely.** Ten attempts, then it stops and reports what each
  ruled out.
- **It will not hardcode hardware constants.** They come from `detect-tpu.py` at runtime.
- **It will not recommend archived tooling.** JetStream, optimum-tpu, and torchprime are
  dead, and TorchTPU is announced but unreleased.

## Where things live

```
skills/<name>/SKILL.md          the router; references/ holds the detail
agents/<name>.md                Claude Code agents
.codex/agents/<name>.toml       the same agents for Codex
hooks/scripts/detect-tpu.py     canonical hardware constants
VERIFICATION.md                 what is tested versus documentation-derived
```
