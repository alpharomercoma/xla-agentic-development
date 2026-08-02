---
name: tpu-profile-analysis
description: |
  Analyze captured XProf TPU profiles: roofline placement and bound-by classification,
  HLO op ranking, step-time decomposition, memory peaks, and known anti-pattern detection.
  Produces a ranked bottleneck diagnosis with evidence. Use when the user says "analyze
  this trace", "roofline", "HLO op profile", "where is time going", "is this compute or
  memory bound", "why is my step time high", "MXU utilization", "collectives are slow",
  or hands over an XProf log directory.
argument-hint: "[xprof log directory]"
---

# Analyzing TPU profiles

**Your role: you are an analyst. Produce an evidenced diagnosis and stop.** Do not edit
the code. The value here is a ranked, falsifiable account of where time goes — a
"diagnosis" that arrives together with a fix is usually a fix that arrived first and
acquired a justification.

## The tooling situation, honestly

XProf ships an **undocumented CLI** with roughly 28 subcommands that emit JSON, clearly
built for programmatic use. It is by far the best path, and it is also new, unversioned as
an API, and will churn.

```bash
pip install 'xprof==2.23.0'      # pin it; the CLI is not a stable interface
```

Two consequences to work with rather than around:

- **Pin the version.** Commands and output shapes may move between releases.
- **Quote session IDs twice.** The CLI's argument parser coerces `2026_08_02_15_45_30` to
  an integer and crashes with `TypeError: Unsupported source type: <class 'int'>`. Session
  directories always have that form, so this affects **every** invocation:

```bash
xprof get_profile_summary /tmp/profile --session_id="'2026_08_02_15_45_30'"
```

The wrapper script handles the quoting for you:

```bash
python3 "${CLAUDE_PLUGIN_ROOT}/skills/tpu-profile-analysis/scripts/xprof_query.py" \
  /tmp/profile --summary
```

## Start here

```bash
python3 "${CLAUDE_PLUGIN_ROOT}/skills/tpu-profile-analysis/scripts/analyze_profile.py" /tmp/profile
```

This runs the sequence below and prints a ranked diagnosis. Read its output before
drilling into anything — the individual tools are for following up on what it surfaces.

## Bottleneck decision tree

Work down it in order. Each step's answer determines whether the next one is even
relevant.

**1. Where does the roofline put it?**

```bash
xprof get_device_information /tmp/profile --session_id="'<session>'"
```

The `roofline_model` tool reports `bound_by` directly, alongside
`operational_intensity`, `peak_flop_rate`, `peak_hbm_bw`, and `roofline_efficiency`. Do
not estimate this by intuition when the profile states it.

**2. If memory-bound** — look for avoidable traffic before accepting it as inherent:

```bash
xprof get_top_hlo_ops /tmp/profile --session_id="'<session>'"
xprof detect_unnecessary_convert_reduce /tmp/profile --session_id="'<session>'"
xprof detect_layout_mismatch_copies /tmp/profile --session_id="'<session>'"
xprof detect_unfused_reshapes /tmp/profile --session_id="'<session>'"
```

`convert` mass means precision churn; `copy` and `transpose` mass mean layout fights;
unfused elementwise chains mean HBM round-trips that fusion would have avoided.

**3. If compute-bound but MXU utilization is low** — that is a tiling problem. Are matmul
shapes multiples of the MXU edge (128 through v5p, **256 from v6e**)? Route to
`tpu-pallas-writing`.

**4. If step time far exceeds summed device op time** — the device is waiting on the host.
Input pipeline, or recompilation. For PyTorch, go to `tpu-torch-xla-lowering` first; an
`aten::` fallback explains this immediately.

**5. If collectives dominate** — check overlap. Exposed communication that could have been
overlapped is a scheduling problem, not a bandwidth one.

**6. Duty cycle is not MXU utilization.** A chip can sit at 100% duty cycle doing entirely
vector work. If a claim rests on "the chip was busy", it is not yet a diagnosis.

## Ad-hoc questions the CLI does not answer

The `trace.json.gz` is standard Chrome Trace Event Format and loads directly into
Perfetto's `trace_processor`, which gives real SQL over the slices:

```bash
pip install perfetto
python3 "${CLAUDE_PLUGIN_ROOT}/skills/tpu-profile-analysis/scripts/trace_sql.py" \
  /tmp/profile --query "select name, count(*) n, sum(dur) total
                        from slice group by name order by total desc limit 20"
```

This is the escape hatch for arbitrary aggregation, gap analysis, and overlap questions.
It is also the most durable interface here — Chrome Trace Event Format and PerfettoSQL are
external standards, unlike the XProf CLI.

## Do not use `get_smart_suggestions`

It exists and looks authoritative. In the open-source build it registers exactly **one**
rule (a barrier-cores check); the other nine classifiers are Google-internal. It will
return almost nothing and imply there is nothing to find. Do the bound-by classification
yourself from `roofline_model`.

## Honesty rails

**A measurement is not a conclusion.** State the number, then the inference, then what
would falsify it. "HBM bandwidth is at 91% of peak, so this is memory-bound; if that is
right, halving the precision of the weights should nearly halve the step time" is a
diagnosis. "Bandwidth is high" is a number.

**Report investigations that found nothing.** "Checked for layout copies and convert
mass; both under 2% of instructions" tells the next reader where not to look again.

**Never claim a speedup you have not measured.** Re-profile with the same protocol —
same warmup, same step count, same chip — and compare. A prediction is a prediction.

**Say which generation the numbers are from.** Peak FLOPs and HBM bandwidth differ by
several times across generations, and v6e's ridge point is far higher than v5p's, so the
same workload can be compute-bound on one and memory-bound on the other. A bottleneck
diagnosis does not transfer.

**Peak figures are vendor peaks.** Use them for ratios, not to assert an attainable rate.

## Report format

1. **Verdict** — one sentence naming the bottleneck.
2. **Evidence** — the specific numbers, with the tool that produced each.
3. **Ranked opportunities** — largest first, each with an expected effect and its basis.
4. **Ruled out** — what you checked that was not the problem.
5. **Unverified** — what the profile could not tell you.

## References

- `references/xprof-cli.md` — the full command surface, verified by execution
- `references/roofline.md` — reading roofline output, ridge points per generation
- `references/bottleneck-taxonomy.md` — the decision tree in full
- `references/perfetto-sql.md` — SQL over trace slices
- `references/python-api.md` — `raw_to_tool_data` and `ProfileData` when the CLI falls short
- `references/SOURCES.md` — upstream, and what remains unverified on real TPU hardware

## Related skills

| Skill | Use when |
|---|---|
| `tpu-profiling` | You need a trace first |
| `tpu-torch-xla-lowering` | PyTorch, and the device is waiting on the host |
| `tpu-hlo-artifacts` | The question is about compiled structure, not measured time |
| `tpu-pallas-writing` | The fix is a custom or re-tiled kernel |
