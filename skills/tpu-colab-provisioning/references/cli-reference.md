# Colab CLI reference

Package `google-colab-cli`, binary `colab`, Apache-2.0, from `googlecolab/google-colab-cli`.
Python ≥ 3.12, Linux and macOS.

**Verified against version 0.6.0** by running the binary. Re-check with `colab version`
and `colab -h` if behavior disagrees — the CLI ships its own guidance via `colab skill`
and `colab readme`, which are authoritative for the installed version.

## Mental model

A session is a live Jupyter kernel on a rented VM. `colab new` allocates it, `colab stop`
releases it. **Kernel state persists across separate `colab exec` calls** in the same
session — each invocation reattaches to the same kernel rather than starting a new one.
Build state up incrementally instead of re-importing per call; JAX compilation is
expensive and you do not want to repeat it.

Default working directory is `/content`. Prefer absolute paths.

## Commands

| Command | Purpose |
|---|---|
| `colab new -s NAME [--tpu v6e1]` | Allocate a session |
| `colab exec -s NAME -f FILE` | Run a local `.py` or `.ipynb` on the remote kernel |
| `colab exec -s NAME` | Run piped stdin |
| `colab run [--tpu v6e1] script.py` | `new` + `exec` + `stop` in one shot |
| `colab install -s NAME pkg...` | Install packages (`uv pip install --system`, falls back to pip) |
| `colab sessions` | List active sessions |
| `colab status -s NAME` | Hardware, IDLE/BUSY, last execution |
| `colab log -s NAME [-o out.ipynb]` | Structured events; export the session |
| `colab ls` / `upload` / `download` / `rm` | Remote file operations |
| `colab restart-kernel -s NAME` | Reset the kernel, keep the VM |
| `colab stop -s NAME` | Release the VM |
| `colab skill` / `colab readme` | Print the bundled guidance |
| `colab whoami` | Hidden; prints active email, scopes, audience, expiry |

`colab ls` lists **files in a session**, not sessions. Use `colab sessions` for that.

## Never run from an agent

`colab repl`, `colab console`, `colab auth`, `colab drivemount`. The first two accept piped
stdin and exit on EOF, but run interactively they expect a TTY and hang. `auth` and
`drivemount` genuinely require a human.

Note that `colab auth` injects **VM-side** GCP credentials for notebook code calling
BigQuery or GCS. It has nothing to do with how the CLI authenticates, and it never fixes a
CLI 401 or 403.

## Authentication

The global `--auth` flag takes `adc` or `oauth2` and **must precede the subcommand**:

```bash
colab --auth=adc new -s work --tpu v6e1
```

ADC is the right choice for agents; oauth2 triggers a browser consent flow. Mint ADC with
all four scopes:

```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,\
https://www.googleapis.com/auth/userinfo.email,\
https://www.googleapis.com/auth/colaboratory
```

Each scope is load-bearing: `userinfo.email` for the session backend (else 401),
`colaboratory` for the keep-alive RPC (else 403), and `openid` plus `cloud-platform`
because gcloud rejects scope lists without them.

**Discrepancy worth knowing:** `colab -h` on 0.6.0 reports `--auth` defaults to `oauth2`,
while the bundled `colab skill` says the default is `adc`. Do not rely on the default —
pass `--auth=adc` explicitly and confirm with `colab whoami`.

Verify auth in one call with `colab sessions` (read-only) or `colab whoami`. A 403 against
`colab.pa.googleapis.com` is almost always the missing `colaboratory` scope.

`colab new` pre-flights the keep-alive RPC after allocating; if the token lacks scope it
unassigns the fresh VM so you do not leak a billable assignment, and prints the exact fix.
Follow that message rather than retrying.

## The three edges that cost real time

**`--timeout` defaults to 30 seconds.** Confirmed on 0.6.0. TPU compilation alone routinely
exceeds it. Every TPU invocation needs an explicit generous value:

```bash
colab exec -s work --timeout 1800 -f train.py
```

A job killed at 30s looks like a hang and is not.

**Only `v5e1` and `v6e1` are accepted, and unrecognized values fall through silently.** The
CLI resolves the TPU flag with a single equality check against `"v5e1"`; everything else
becomes v6e1 with no warning. The same applies to `--gpu`, where an unrecognized value
becomes A100. You cannot detect a wrong request from the CLI's behavior — pass the exact
string, then confirm what you got by probing the runtime.

**Always `colab stop`.** A detached keep-alive daemon defeats the normal idle timeout, so
a forgotten session bills until the 24-hour cap. `colab run` without `--keep` self-cleans
even when the script raises. When scripting a persistent session, stop in a trap:

```bash
colab --auth=adc new -s work --tpu v6e1
trap 'colab stop -s work' EXIT
colab exec -s work --timeout 1800 -f train.py
```

## `colab run` specifics

Provisions, runs with `sys.argv` and `__name__ == "__main__"` set as native Python would,
then tears down. Exit codes propagate with CPython semantics.

Stream separation matters for scripting: `colab run` writes its own `[colab]` chatter to
**stderr** and the script's output to **stdout**, so `colab run job.py > out.txt` captures
only your script. `colab exec` streams both live.

A nonexistent script path exits non-zero **before** allocating, so a typo costs nothing.

Works as a shebang: `#!/usr/bin/env -S colab run --tpu v6e1`.

## Parallel agents

Isolate session state with the global `--config` flag, or two agents will fight over
`~/.config/colab-cli/sessions.json`:

```bash
colab --config /tmp/agent-a.json new -s job
```

The keep-alive daemon inherits `--auth` and `--config` automatically.

## Errors

| Symptom | Meaning |
|---|---|
| `400` on `colab new` with an accelerator | No quota or entitlement on this account. Fall back to CPU; do not retry-loop. |
| Job dies at ~30s | `--timeout` left at its default. |
| `403` against `colab.pa.googleapis.com` | Missing `colaboratory` scope. |
| `401` on exec | Missing `userinfo.email` scope, or the backend pruned the VM. |
| "Session not found" / 404 | Backend pruned the VM; local state is cleaned automatically. Re-create. |
| `keep_alive_stopped reason=consecutive_4xx_errors` in `colab log` | Missing `colaboratory` scope. |
| Wedged kernel | `colab restart-kernel -s NAME` keeps the VM and resets the kernel. |

## Terms of service

Colab's disallowed-activities list restricts, for free-tier users **without a positive
compute-unit balance**, remote control such as SSH shells and remote desktops, and
bypassing the notebook UI to interact primarily through another interface. These lift with
a paid plan and positive balance.

Prohibited on every tier: remote proxies, crypto mining, file hosting, torrenting, and
using multiple accounts to work around limits.

`colab exec` and `colab run` are the officially supported non-interactive paths and are
what Google's own agent skill directs agents to use. Version 0.6.0 exposes no `ssh`
subcommand.

## Sources

See `SOURCES.md`.
