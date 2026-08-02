# The XProf CLI

**Verified by execution against xprof 2.23.0**, on a captured profile. This surface is not
in the public documentation — the only reference in the repository is
`plugin/xprof/cli/README.md`, which documents a bazel invocation.

```bash
pip install 'xprof==2.23.0'
```

**Pin the version.** The CLI is new, undocumented, and unversioned as an API. Command names
and output shapes may move between releases. Treat an unpinned upgrade as a breaking
change until proven otherwise.

## The bug you will hit on every call

The CLI is built on `python-fire`, which coerces an argument that looks numeric into an
integer. Session directories are always `YYYY_MM_DD_HH_MM_SS`, which qualifies, so the
plain invocation fails:

```
TypeError: Unsupported source type: <class 'int'>
```

The fix is nested quoting — the inner quotes survive shell expansion and keep the value a
string:

```bash
xprof get_profile_summary /tmp/profile --session_id="'2026_08_02_15_45_30'"
```

`scripts/xprof_query.py` does this for you and discovers the session id from the directory
layout, which is the reason to use it rather than calling `xprof` directly.

## Commands worth knowing

All emit JSON on stdout.

| Command | Answers |
|---|---|
| `get_profile_summary` | Top bottlenecks, step time, HBM usage. Its own help says to start here. |
| `get_device_information` | Device specs and the roofline inputs, including `bound_by` |
| `get_kpi_metrics` | Headline metrics |
| `get_overview` | The overview page as data |
| `get_top_hlo_ops` | HLO operations ranked by time |
| `get_hlo_op_profile` | The per-op profile tree |
| `get_utilization_viewer` | Per-unit utilization |
| `get_memory_profile` | Memory over time |
| `get_peak_allocations` | Peak buffer allocations |
| `list_hlo_modules` / `get_hlo_text` | Compiled modules, and their HLO |
| `list_xplane_events` | Raw trace events |
| `aggregate_xplane_events` | Aggregate events matching a regex |
| `detect_unfused_reshapes` | Reshapes that should have fused |
| `detect_layout_mismatch_copies` | Copies inserted to reconcile layouts |
| `detect_unnecessary_convert_reduce` | Avoidable dtype conversions |
| `server` | The interactive UI |

A working aggregation, run against a real profile:

```bash
xprof aggregate_xplane_events /tmp/logs \
  --session_id="'2026_08_02_15_45_30'" --event_regex="fusion"
```
```json
[{"event": "ynn_fusion", "count": 20, "total_duration_ps": 26511000000,
  "avg_duration_ps": 1325550000.0, "std_dev_ps": 82833043.9}]
```

## Do not use `get_smart_suggestions`

There is a bottleneck-classifier engine behind it with rules for compute-, memory-,
collective-, input-, and host-bound cases. In the open-source build, the registration
function installs **exactly one** rule — a barrier-cores check. The other nine are
Google-internal.

The failure mode is what makes it dangerous: it returns almost nothing and reads as "no
problems found". Classify bound-by yourself from `get_device_information`.

## The Python API underneath

When the CLI does not wrap the tool you need:

```python
from xprof.convert.raw_to_tool_data import xspace_to_tool_names, xspace_to_tool_data

names = xspace_to_tool_names([path_to_xplane_pb])
data, content_type = xspace_to_tool_data([path_to_xplane_pb], "roofline_model", {})
```

Available tools: `trace_viewer`, `trace_viewer@`, `overview_page`,
`input_pipeline_analyzer`, `framework_op_stats`, `kernel_stats`, `memory_profile`,
`memory_viewer`, `pod_viewer`, `op_profile`, `hlo_stats`, `roofline_model`, `graph_viewer`,
`megascale_stats`, `inference_profile`, `perf_counters`, `utilization_viewer`,
`smart_suggestion`.

`tensorboard_plugin_profile` 2.23.0 is now a thin passthrough re-exporting `xprof`, so
either import path works. Neither requires TensorFlow.

## Reading xplane.pb without protobuf

```python
from xprof.profile_data import ProfileData

data = ProfileData.from_file(path)
for plane in data.planes:
    for line in plane.lines:
        for event in line.events:
            event.name, event.start_ns, event.duration_ns, dict(event.stats)
```

A ctypes wrapper over the bundled C++ library. Prefer it over the raw protobuf: the
`xplane.proto` schema lives in `openxla/xla` (not the xprof repo), has no version field,
and has already had four field numbers reserved after deletion. No pip package exposes
`xplane_pb2` except TensorFlow itself.

## Sources

See `SOURCES.md`.
