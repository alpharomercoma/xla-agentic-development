# Sources

Every page in this skill is original condensed writing. Nothing is mirrored.

| Page | Upstream |
|---|---|
| `xprof-cli.md` | [openxla/xprof](https://github.com/openxla/xprof) (Apache-2.0) — CLI surface, `raw_to_tool_data`, `ProfileData`, `profile_plugin.py` file recognition, `smart_suggestion_processor.cc` rule registration |
| `xprof-cli.md` | [XProf documentation](https://openxla.org/xprof) (Apache-2.0) — the tool suite and standalone install |
| `roofline.md` | `xprof/convert/op_stats_to_roofline_model.cc` and `roofline_model.proto` in [openxla/xprof](https://github.com/openxla/xprof) (Apache-2.0) |
| `roofline.md` | Per-generation peak figures from [Cloud TPU documentation](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm) (CC BY 4.0), via `hooks/scripts/detect-tpu.py` |
| `perfetto-sql.md` | [Perfetto trace processor](https://perfetto.dev/docs/analysis/trace-processor); XProf's own `docs/megascale_viewer_sql.md` (Apache-2.0) |
| `python-api.md` | `xprof.convert.raw_to_tool_data`, `xprof.profile_data`, and `xplane_to_tools_data.cc` in [openxla/xprof](https://github.com/openxla/xprof) (Apache-2.0) |
| `bottleneck-taxonomy.md` | Original synthesis over the above |

## Verified by execution

The following were confirmed by installing **xprof 2.23.0** (without TensorFlow), capturing
a profile, and running the tooling on 2026-08-02:

- A capture writes exactly two files: `<host>.xplane.pb` and `<host>.trace.json.gz`.
  Modern XProf recognizes only `xplane.pb`, `xplane.riegeli`, and `hlo_proto.pb` on disk;
  the multi-file TensorFlow 2.x layout (`overview_page.pb`, `kernel_stats.pb`,
  `input_pipeline.pb`, …) is gone. All tools are computed lazily and cached in
  `.cached_tools.json`.
- The CLI exists, has roughly 28 subcommands, and emits JSON.
- `python-fire` coerces `YYYY_MM_DD_HH_MM_SS` session ids to `int` and crashes; nested
  quoting is the workaround, and it affects every invocation.
- `xprof.convert.raw_to_tool_data` and `xprof.profile_data.ProfileData` import and work
  without TensorFlow.
- `trace.json.gz` is Chrome Trace Event Format and loads into Perfetto's
  `trace_processor`, giving SQL over the slices.
- `get_smart_suggestions` registers a single rule in the open-source build.
- `jax.jit(f).lower().compile().cost_analysis()` returns a flat `dict[str, float]`
  including `flops` and `bytes accessed`.
- No pip package exposes `xplane_pb2` except TensorFlow; `xplane.proto` lives in
  `openxla/xla` under `third_party/tsl`, not in the xprof repo.

## Not verified

**All of the above was exercised against a CPU profile.** TPU-specific fields —
`mxu_utilization_percent`, the HBM ridge point, the `op_profile` tree, `memory_viewer`,
`utilization_viewer` — returned zeros or empty. The code paths are device-generic and the
fields exist in the protos, so they are expected to populate on real TPU data, but **that
is inferred, not confirmed.**

Validate against one real TPU profile before trusting a diagnosis from these scripts. The
repository's own TPU test fixture (`tpu_inference_2.xplane.pb`) is committed with UTF-8
corruption and fails to parse, so it cannot serve as a substitute.
