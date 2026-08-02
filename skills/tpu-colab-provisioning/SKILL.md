---
name: tpu-colab-provisioning
description: |
  Get a working TPU in about a minute using the official Google Colab CLI, and run code
  on it headlessly from a local terminal. Covers session lifecycle, running scripts and
  notebooks non-interactively, probing what the runtime actually ships, and the Kaggle
  and Cloud TPU spot fallbacks when one chip is not enough. Use when the user says
  "I need a TPU", "no TPU VM", "use Colab", "colab CLI", "free TPU", "test this on a
  real TPU", "Kaggle TPU", or when a device-dependent task is blocked by having no
  hardware.
argument-hint: "[script to run, or a TPU type: v5e1 | v6e1]"
---

# Colab TPU provisioning

The fastest path from "no hardware" to "a real TPU running your code." Google shipped an
official CLI in June 2026 that is explicitly designed for coding agents.

For a durable VM rather than an ephemeral session, use `tpu-env-setup` instead.

## Setup, once

```bash
uv tool install google-colab-cli      # or: pip install google-colab-cli
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,\
https://www.googleapis.com/auth/userinfo.email,\
https://www.googleapis.com/auth/colaboratory
colab whoami                          # confirm the scopes took
```

The package is `google-colab-cli`; the binary is `colab`. Requires Python ≥ 3.12, and
Linux or macOS — Windows is unsupported.

**All four scopes are load-bearing.** Missing `colaboratory` gives a 403 on the keep-alive
RPC; missing `userinfo.email` gives a 401 on the session backend. Pass `--auth=adc`
explicitly rather than relying on the default, which the CLI's help and its bundled skill
disagree about.

Do not confuse this with `colab-cli` (unofficial, last released 2020, only uploads
notebooks) or `google-colab` (the in-notebook library).

## Running something

One-shot, the right default for an agent — creates, runs, cleans up even on failure:

```bash
colab --auth=adc run --tpu v6e1 train.py
```

Persistent session, when kernel state should survive across calls. State really does
persist: imports, loaded weights, and compiled functions from one `exec` are live in the
next, which matters because JAX compilation is expensive.

```bash
colab --auth=adc new -s work --tpu v6e1
trap 'colab stop -s work' EXIT                    # do not leak a billable VM
colab exec -s work --timeout 1800 -f setup.py
colab exec -s work --timeout 1800 -f train.py     # setup.py state still live
```

Exit codes propagate. `colab run` puts its own chatter on stderr and your script's output
on stdout, so `colab run job.py > out.txt` captures only the script.

Need a package on the VM? `colab install -s work jax` rather than a shell escape.

## Sharp edges

Each of these has bitten real users. Encode them, do not rediscover them.

**`--timeout` defaults to 30 seconds.** TPU compilation alone routinely exceeds that. Every
invocation that touches a TPU needs an explicit, generous timeout. A job killed at 30s
looks like a hang and is not.

**Only `v5e1` and `v6e1` are accepted, and anything else silently becomes `v6e1`.** The CLI
does not validate — `--tpu v5e-8`, `--tpu v6e`, `--tpu nonsense` all resolve to v6e1
without a warning. Pass exactly `v5e1` or `v6e1`. The same silent-fallback behavior
applies to `--gpu`.

**These are single-chip slices.** Not 8-chip pods. Multi-chip work, collectives, and any
sharding beyond one device need Kaggle or Cloud TPU — see the fallbacks below.

**Always `colab stop`.** An unstopped session keeps burning compute units up to a 24-hour
cap. The CLI runs a keep-alive daemon that defeats the usual ~90-minute idle timeout, so
a forgotten session does not quietly die.

**`400` means no entitlement, not a bug.** Accelerator availability is tier-gated and many
accounts get CPU only. Do not retry-loop; report it and suggest a paid tier or a fallback.

**Never invoke `colab repl`, `colab console`, `colab auth`, or `colab drivemount`
interactively from an agent.** They expect a TTY and will hang. Note that `colab auth`
injects VM-side GCP credentials for notebook code — it never fixes a CLI 401 or 403.

**Isolate parallel agents** with `colab --config /tmp/agent-a.json`, or two agents will
contend over the shared session-state file.

**Colab Enterprise has no TPU.** Its `gcloud colab` accelerator enum is GPU-only
(T4, L4, V100, A100). Do not route a TPU request there.

## Probe, do not assume

Colab publishes the Python, JAX, PyTorch, and NumPy versions for its runtimes, but **not**
whether `torch_xla` or `tpu-info` are preinstalled. Find out rather than guessing:

```bash
colab exec -s work --timeout 300 \
  -f "${CLAUDE_PLUGIN_ROOT}/skills/tpu-colab-provisioning/scripts/probe_colab_runtime.py"
```

It reports chip count and kind, package versions, `PJRT_DEVICE`, and whether the Pallas
and torch_xla paths are usable — then prints exactly what to `pip install` for whichever
is missing.

**Never hardcode anything this returns.** Colab rotates runtime images, and the accelerator
you get varies with availability and tier. Read the probe at the start of a session and
branch on it.

## Fallbacks when one chip is not enough

| Need | Use |
|---|---|
| 8 chips, free, ~9h sessions | **Kaggle** — v5e-8, headless via `kaggle kernels push` |
| Real pods, preemptible pricing | **Cloud TPU queued resources** with `--spot` |
| Sustained research access | **TPU Research Cloud** (application-gated) |
| A durable VM you control | `tpu-env-setup` |

Details in `references/fallbacks.md`.

## References

- `references/cli-reference.md` — full command surface, flags, and agent-safety notes
- `references/runtime-contents.md` — what Colab TPU runtimes ship, and what is undocumented
- `references/fallbacks.md` — Kaggle, spot queued resources, TRC
- `references/SOURCES.md` — upstream documentation for every claim here

## Related skills

| Skill | Use when |
|---|---|
| `tpu-env-setup` | You want a durable VM instead of an ephemeral session |
| `tpu-pallas-writing` | You have a chip and are ready to write kernels |
| `tpu-profiling` | Capturing a trace from a Colab session |
