#!/usr/bin/env bash
# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
#
# SessionStart probe for the TPU development environment.
#
# Two rules govern this script:
#
#   1. Never import jax and never call jax.devices(). Initializing the JAX TPU
#      backend acquires the libtpu chip lock, which would break any workload the
#      user already has running -- including a second agent session. Probe device
#      nodes and site-packages directories instead.
#
#   2. Emit JSON on stdout, never ANSI colour. SessionStart stdout is injected
#      into the model's context, so escape codes land as literal garbage.
#
# Always exits 0. Every finding is a warning: a laptop with no TPU is a normal
# state that should degrade to interpret-mode workflows, not a blocked session.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NOTES=()
WARNINGS=()

note() { NOTES+=("$1"); }
warn() { WARNINGS+=("$1"); }

# --- Locate a Python environment -------------------------------------------
# Precedence: explicit env var, then project-local config, then active venv.
VENV=""
if [[ -n "${TPU_VENV_PATH:-}" ]]; then
  VENV="$TPU_VENV_PATH"
elif [[ -f "${CLAUDE_PROJECT_DIR:-.}/.claude/tpu-dev.local.md" ]]; then
  VENV="$(sed -n 's/^tpu_venv_path:[[:space:]]*//p' \
    "${CLAUDE_PROJECT_DIR:-.}/.claude/tpu-dev.local.md" | head -1 | tr -d '"'"'"'')"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
  VENV="$VIRTUAL_ENV"
fi

PYTHON=""
if [[ -n "$VENV" && -x "$VENV/bin/python" ]]; then
  PYTHON="$VENV/bin/python"
  note "venv=$VENV"
elif [[ -n "$VENV" ]]; then
  warn "TPU_VENV_PATH=$VENV is not a usable virtualenv (no bin/python)"
  PYTHON="$(command -v python3 || true)"
else
  PYTHON="$(command -v python3 || true)"
  note "venv=none (using system python3)"
fi

# --- Package presence ------------------------------------------------------
# find_spec() locates a module without executing it, so this stays safe: importing
# jax would take the chip lock, but finding it does not.
HAVE_TORCH_XLA=0
if [[ -n "$PYTHON" ]]; then
  PKGS="$("$PYTHON" - <<'PY' 2>/dev/null || true
import importlib.util as u

try:
    from importlib.metadata import version, PackageNotFoundError
except ImportError:  # pragma: no cover - Python < 3.8
    version = None

for mod, dist in (("jax", "jax"), ("jaxlib", "jaxlib"),
                  ("libtpu", "libtpu"), ("torch_xla", "torch_xla")):
    try:
        found = u.find_spec(mod) is not None
    except (ImportError, ValueError):
        found = False
    if not found:
        print(f"{mod}\tmissing")
        continue
    v = ""
    if version is not None:
        try:
            v = version(dist)
        except Exception:
            v = ""
    print(f"{mod}\t{v or 'present'}")
PY
)"
  if [[ -n "$PKGS" ]]; then
    while IFS=$'\t' read -r mod state; do
      [[ -z "$mod" ]] && continue
      if [[ "$state" == "missing" ]]; then
        case "$mod" in
          jax)       warn 'jax missing -- pip install "jax[tpu]"' ;;
          jaxlib)    : ;;  # implied by jax; not worth a second warning
          libtpu)    warn "libtpu missing -- required for the TPU backend" ;;
          torch_xla) warn "torch_xla missing -- pip install 'torch_xla[pallas]' for the PyTorch path" ;;
        esac
      else
        note "${mod}=${state}"
        [[ "$mod" == "torch_xla" ]] && HAVE_TORCH_XLA=1
      fi
    done <<<"$PKGS"
  else
    warn "could not probe installed packages"
  fi
else
  warn "no python3 found on PATH"
fi

# --- Hardware, via the canonical constants table ----------------------------
HW=""
if [[ -n "$PYTHON" && -f "$SCRIPT_DIR/detect-tpu.py" ]]; then
  HW="$("$PYTHON" "$SCRIPT_DIR/detect-tpu.py" 2>/dev/null || true)"
fi

if [[ -n "$HW" ]]; then
  read_json() { printf '%s' "$HW" | "$PYTHON" -c "
import json,sys
d=json.load(sys.stdin)
for k in sys.argv[1].split('.'):
    d = d.get(k) if isinstance(d, dict) else None
    if d is None: break
print('' if d is None else d)
" "$1" 2>/dev/null; }

  GEN="$(read_json generation)"
  if [[ -n "$GEN" ]]; then
    note "chip=$GEN"
    note "vmem=$(read_json spec.vmem_mib)MiB"
    note "mxu=$(read_json spec.mxu)x$(read_json spec.mxu)"
    note "hbm=$(read_json spec.hbm_gib)GiB@$(read_json spec.hbm_bw_gbps)GBps"
    [[ "$(read_json spec.megacore)" == "True" ]] && \
      note "megacore=yes (set dimension_semantics to use both cores)"
  elif [[ "$(read_json has_tpu_hardware)" == "True" ]]; then
    warn "TPU device nodes present but generation unidentified -- do not assume tile sizes"
  else
    note "no TPU on this host -- interpret-mode and CPU-backend workflows only"
  fi
fi

# --- Tooling ----------------------------------------------------------------
command -v tpu-info >/dev/null 2>&1 || warn "tpu-info not found -- pip install tpu-info"
command -v xprof    >/dev/null 2>&1 || warn "xprof not found -- pip install xprof"
command -v colab    >/dev/null 2>&1 && note "colab CLI available"

# Contention: another process holding a chip makes every device run fail with a
# lock error that reads like a driver fault. Only report a PID we actually parsed
# from a labelled column -- a guess here is worse than silence.
if command -v tpu-info >/dev/null 2>&1; then
  HOLDER="$(timeout 5 tpu-info 2>/dev/null \
    | grep -iE '^[^a-z]*[0-9]+[^a-z]*\bpid\b|\bpid\b[^0-9]*[0-9]+' \
    | grep -oE '[0-9]+' | head -1 || true)"
  if [[ -n "$HOLDER" ]]; then
    warn "TPU chip held by PID $HOLDER -- device runs will fail with a lock error until it exits"
  fi
fi

# --- Runtime configuration --------------------------------------------------
if [[ -n "${PJRT_DEVICE:-}" ]]; then
  note "PJRT_DEVICE=$PJRT_DEVICE"
elif ((HAVE_TORCH_XLA)); then
  warn "PJRT_DEVICE unset -- torch_xla will not select the TPU (export PJRT_DEVICE=TPU)"
fi

if [[ "${XLA_FLAGS:-}" == *--xla_dump_to=* ]]; then
  DUMP="${XLA_FLAGS##*--xla_dump_to=}"
  DUMP="${DUMP%% *}"
  if [[ -n "$DUMP" && ! -w "$(dirname "$DUMP")" ]]; then
    warn "--xla_dump_to=$DUMP is not writable"
  else
    note "xla_dump_to=$DUMP"
  fi
fi

# --- Emit -------------------------------------------------------------------
# ${array[*]} joins on the first character of IFS only, so build the separator
# explicitly rather than relying on IFS='; '.
join() {
  local sep="$1"; shift
  local out=""
  for item in "$@"; do
    [[ -n "$out" ]] && out+="$sep"
    out+="$item"
  done
  printf '%s' "$out"
}

SUMMARY="TPU environment: "
if ((${#NOTES[@]})); then
  SUMMARY+="$(join ' | ' "${NOTES[@]}")"
else
  SUMMARY+="nothing detected"
fi
if ((${#WARNINGS[@]})); then
  SUMMARY+=$'\nWarnings: '"$(join ' | ' "${WARNINGS[@]}")"
fi

if [[ -n "$PYTHON" ]]; then
  SUMMARY="$SUMMARY" "$PYTHON" -c '
import json, os
print(json.dumps({"hookSpecificOutput": {
    "hookEventName": "SessionStart",
    "additionalContext": os.environ["SUMMARY"],
}}))'
else
  printf '%s\n' "$SUMMARY"
fi

exit 0
