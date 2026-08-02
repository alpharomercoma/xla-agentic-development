# Colab CLI reference

Package `google-colab-cli`, binary `colab`, Apache-2.0, from `googlecolab/google-colab-cli`.
Python ≥ 3.12, Linux and macOS only.

## Commands an agent may use

| Command | Purpose |
|---|---|
| `colab new -s NAME --tpu v6e1` | Create a persistent session |
| `colab exec -s NAME -f FILE` | Run a local `.py` or `.ipynb` on the remote kernel |
| `colab exec -s NAME` | Run from stdin |
| `colab run --tpu v6e1 FILE` | Create, run, and stop in one shot |
| `colab stop -s NAME` | Terminate the session |
| `colab list` | Show sessions |
| `colab download` | Fetch artifacts from the runtime |
| `colab log -o out.ipynb` | Replayable execution log |
| `colab skill` | Fetch Google's own agent skill for the CLI |

## Commands an agent must never use

`colab repl`, `colab console`, `colab auth`, `colab drivemount` — all require a TTY and
will hang a non-interactive session.

`colab ssh` works and supports `--proxy-mode` as an OpenSSH `ProxyCommand` for VS Code
Remote-SSH or JetBrains Gateway, but see the ToS note below. Only `ssh-ed25519` and
`ecdsa-*` keys are accepted; **all `ssh-rsa` keys are rejected server-side**.

## Flags that matter

| Flag | Note |
|---|---|
| `--timeout N` | **Defaults to 30 seconds.** Always raise it for TPU work. |
| `--tpu v5e1\|v6e1` | Only these two strings. Anything else silently becomes `v6e1`. |
| `-s NAME` | Always name sessions explicitly so you can stop them. |
| `--config PATH` | Isolate parallel agents into separate config files. |

## The silent-fallback bug

The CLI resolves the TPU flag with a single equality check against `"v5e1"`. Everything
else — `v6e`, `v5e-8`, `v6e1 `, a typo — falls through to v6e1 with no warning and no
error. The same pattern applies to `--gpu`, where an unrecognized value becomes A100.

Consequence: you cannot detect a wrong request from the CLI's behavior. Pass the exact
string, then confirm what you actually received by probing the runtime.

## Session lifecycle

Sessions do not idle out the way interactive notebooks do. The CLI runs a keep-alive
daemon that pings the tunnel every 60 seconds, defeating the ~90-minute idle timeout, and
self-terminates only at a 24-hour cap.

That is convenient for long jobs and expensive for forgotten ones. **Always `colab stop`.**
When scripting, stop in a trap so an interrupted agent still cleans up:

```bash
colab new -s work --tpu v6e1
trap 'colab stop -s work' EXIT
colab exec -s work --timeout 1800 -f train.py
```

## Kernel state

State persists across separate `colab exec` calls within one session. Imports, loaded
weights, and compiled functions from an earlier call are still live in a later one. This
is what makes the persistent-session pattern worth its extra bookkeeping: JAX
compilation is expensive and you do not want to pay it per script.

## Errors

| Symptom | Meaning |
|---|---|
| `400` on `colab new` | No entitlement for that accelerator on this account. Not a bug; do not retry-loop. |
| Job dies at ~30s | `--timeout` was left at its default. |
| Opaque permission error | Missing the `colaboratory` auth scope. |
| `ssh-rsa` key rejected | Only ed25519 and ecdsa are accepted. |
| Session still billing | It was never stopped; the keep-alive daemon prevents idle death. |

## Terms of service

Colab's disallowed-activities list restricts, **for free-tier users without a positive
compute-unit balance**, remote control such as SSH shells and remote desktops, and
bypassing the notebook UI to interact primarily through another interface. These lift
with a paid plan and positive balance.

Prohibited on every tier regardless: connecting to remote proxies, crypto mining, file
hosting, torrenting, and using multiple accounts to work around limits.

`colab exec` is the officially supported non-interactive path and is what Google's own
agent skill uses. Prefer it over `colab ssh` for both policy and simplicity reasons.

## Sources

See `SOURCES.md`.
