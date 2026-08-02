# Verification status

What has been checked against reality, and what has not. Nothing in this repository is
claimed as tested that was not.

**Pinned versions:** JAX 0.11.0, PyTorch/XLA 2.9.0. Reference pages are written against
these. The Pallas API is experimental and moves between releases.

## Verified by execution

| Item | How | Date |
|---|---|---|
| `hooks/scripts/detect-tpu.py` normalization | Ran against every real accelerator-type spelling (`v4`, `v4-8`, `v5litepod-16`, `v6e-8`, `tpu7x-standard-4t`, `trillium`, `Ironwood`) | 2026-08-02 |
| `hooks/scripts/check-tpu-env.sh` | Ran on a machine with no TPU; confirmed warn-only, exit 0, valid `additionalContext` JSON | 2026-08-02 |
| `skills/tpu-env-setup/scripts/verify_tpu_env.py` | Ran; confirmed it reports missing packages without importing jax | 2026-08-02 |
| `check_block_shapes.py` | Ran against a legal block, a `(4,64)` tiling violation, and a VMEM overflow; all three classified correctly | 2026-08-02 |
| `bisect_block_shape.py` | Ran the v4 shrinking ladder from `(2048, 4096)`; converged to `(2048, 512)` with legal tiling | 2026-08-02 |
| Colab CLI command surface | Ran `colab -h`, `colab help exec`, `colab help new`, `colab skill` against **google-colab-cli 0.6.0** | 2026-08-02 |
| Colab `--timeout` default of 30s | `colab help exec` | 2026-08-02 |
| Colab accepted accelerator values | `colab help new` | 2026-08-02 |
| All Python compiles | `py_compile` across every script | 2026-08-02 |

## Not yet verified on hardware

**Everything requiring a TPU.** No kernel in `examples/`, and no claim in any
`references/` page, has been executed on a real device.

| Item | Blocked on |
|---|---|
| `examples/add.py`, `matmul_accumulate.py`, `softmax.py` | A TPU, or at least a machine with JAX installed for interpret mode |
| `examples/torch_xla_bridge.py` | A TPU with `torch_xla[pallas]` |
| `run_interpret.py`, `precision_sweep.py` | JAX; the precision sweep is meaningless off-TPU by design |
| Pallas API signatures | Verification against an installed JAX 0.11.0 |
| Memory-space spellings (`pltpu.VMEM` vs `pltpu.TPUMemorySpace.VMEM`) | Same; `probe_colab_runtime.py` reports which the installed version exposes |
| SessionStart hook end-to-end in Claude Code | Installing the plugin |
| `.agents/skills` symlink discovery in Codex | A Codex session in this repo |
| Whether one `.claude-plugin/marketplace.json` satisfies both tools | Testing `codex plugin marketplace add`; the entry schemas differ |

### Hardware figures to re-confirm

These feed every tiling calculation, so an error propagates everywhere:

- **tpu7x VMEM (64 MiB) and MXU (256×256)** — taken from the Pallas hardware reference
  rather than a Cloud TPU spec sheet.
- **Per-dtype register tiles** ((16,128) bf16, (32,128) int8) — stated in Cloud TPU
  performance documentation, absent from the current Pallas details page.
- **Roofline peak-FLOPs figures** — vendor peak numbers, not achieved throughput. Use them
  for ratios, not to claim an attainable rate.

### Undocumented upstream

Genuinely not published anywhere official; the skills probe rather than assume:

- Whether `torch_xla` and `tpu-info` are preinstalled on Colab TPU runtimes
- Colab's `libtpu` version and default `PJRT_DEVICE`
- Kaggle's `machine_shape` value for v5e-8, and its TPU quota (sources conflict)

## How to move an item up

Provision a TPU (`tpu-colab-provisioning` is the fastest path), run the item, and record
the result here with a date. If it fails, record that too — a documented failure is worth
more than an untested claim.

Hardware verification currently requires an interactive `gcloud auth application-default
login`, which an agent cannot perform on the user's behalf.
