# Capturing a JAX profile

Three capture paths. Pick by whether you control the script.

## Context manager — you own the script

```python
import jax

for _ in range(5):                       # warm up: exclude the compiler
    out = step(state, batch)
out.block_until_ready()

with jax.profiler.trace("/tmp/profile"):
    for i in range(5):
        with jax.profiler.StepTraceAnnotation("train", step_num=i):
            out = step(state, batch)
    out.block_until_ready()              # inside the context, before it closes
```

**`block_until_ready()` inside the context is mandatory.** JAX dispatch is asynchronous:
the Python loop returns as soon as work is enqueued, so without it the trace closes while
the device is still running and you capture an empty or truncated profile. This is the
single most common capture failure.

## Explicit start/stop — the loop structure does not suit a context manager

```python
jax.profiler.start_trace("/tmp/profile")
...
out.block_until_ready()
jax.profiler.stop_trace()
```

Same rule applies: the device must be quiesced before `stop_trace()`.

## Server attach — a long-running or remote job

In the workload:

```python
jax.profiler.start_server(9999)
```

Then, from anywhere that can reach it:

```bash
python3 -m jax.collect_profile 9999 5000 --log_dir /tmp/profile
```

The second argument is a duration in milliseconds. This is the right path for a training
job already running, or one you cannot easily edit — no warmup coordination needed, since
by the time you attach it is well past step 0.

## Annotations

Without annotations the trace is an unlabelled wall of operations.

```python
jax.profiler.StepTraceAnnotation("train", step_num=i)   # step boundaries
jax.profiler.TraceAnnotation("attention")                # a named region
@jax.profiler.annotate_function                          # a whole function
```

`StepTraceAnnotation` is what lets the analysis tools compute per-step statistics, so it
is worth adding even to a throwaway capture.

## Options

```python
options = jax.profiler.ProfileOptions()
with jax.profiler.trace("/tmp/profile", profiler_options=options):
    ...
```

`jax.profiler.trace(..., create_perfetto_link=True)` produces a Perfetto UI link instead
of requiring a local XProf server.

## How many steps

Three to five steady-state steps. Fewer gives no variance estimate, so you cannot
distinguish a real regression from run-to-run noise. Many more produces a trace large
enough to be slow to load without telling you anything the first five did not.

## Verifying the capture worked

```bash
find /tmp/profile -name '*.xplane.pb' -size +1k
```

An `xplane.pb` under a kilobyte means the trace closed before any device work landed —
almost always a missing `block_until_ready()`.

## Sources

See `SOURCES.md`.
