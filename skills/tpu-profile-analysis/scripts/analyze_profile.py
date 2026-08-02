# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Walk the bottleneck decision tree over a captured XProf profile.

Runs the XProf CLI tools in the order the analysis skill prescribes, classifies the
bottleneck from the roofline output rather than from intuition, and reports what was
checked and found clean alongside what was found.

Deliberately does NOT use get_smart_suggestions: in open-source builds it registers a
single rule, so it returns almost nothing and reads as "no problems found".

    python3 analyze_profile.py /tmp/profile
    python3 analyze_profile.py /tmp/profile --session 2026_08_02_15_45_30 --json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_QUERY = Path(__file__).with_name("xprof_query.py")


def load_query():
    spec = importlib.util.spec_from_file_location("xprof_query", _QUERY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dig(data, *keys):
    """Pull a value out of loosely-shaped tool output.

    XProf tools return gviz DataTables and nested dicts whose exact shape varies by
    tool and version, so search rather than assume a path.
    """
    if isinstance(data, dict):
        for key in keys:
            if key in data:
                return data[key]
        for value in data.values():
            found = dig(value, *keys)
            if found is not None:
                return found
    elif isinstance(data, list):
        for item in data:
            found = dig(item, *keys)
            if found is not None:
                return found
    return None


ANTIPATTERNS = (
    ("detect_unnecessary_convert_reduce", "avoidable dtype conversions (precision churn)"),
    ("detect_layout_mismatch_copies", "copies inserted to reconcile layouts"),
    ("detect_unfused_reshapes", "reshapes that should have fused"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logdir", type=Path)
    parser.add_argument("--session", help="defaults to the newest")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    import shutil

    if shutil.which("xprof") is None:
        print(
            "xprof is not on PATH.\n\n"
            "  pip install 'xprof==2.23.0'\n\n"
            "Pin the version: the CLI this script drives is undocumented and not a\n"
            "stable interface. If you cannot install it, the trace.json.gz beside the\n"
            "profile is standard Chrome Trace Event Format and scripts/trace_sql.py\n"
            "will query it through Perfetto instead.",
            file=sys.stderr,
        )
        return 2

    query = load_query()
    sessions = query.find_sessions(args.logdir)
    if not sessions:
        raise SystemExit(
            f"no profile sessions under {args.logdir}; expected "
            "<logdir>/plugins/profile/<YYYY_MM_DD_HH_MM_SS>/"
        )
    session = args.session or sessions[-1]

    # Provenance written by capture_profile.py. Without the chip generation a
    # bottleneck verdict is not transferable and barely interpretable.
    meta_path = args.logdir / "capture_metadata.json"
    meta = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except ValueError:
            pass

    report: dict[str, object] = {"session": session, "capture_metadata": meta or None}
    findings: list[str] = []
    clean: list[str] = []

    summary = query.run(args.logdir, "get_profile_summary", session)
    report["summary"] = summary

    device = query.run(args.logdir, "get_device_information", session)
    report["device"] = device

    top_ops = query.run(args.logdir, "get_top_hlo_ops", session)
    report["top_hlo_ops"] = top_ops

    for tool, label in ANTIPATTERNS:
        result = query.run(args.logdir, tool, session)
        report[tool] = result
        if isinstance(result, dict) and "error" in result:
            continue
        empty = not result or (isinstance(result, list) and not result)
        (clean if empty else findings).append(label)

    bound_by = dig(device, "bound_by", "boundBy") or dig(summary, "bound_by", "boundBy")
    intensity = dig(device, "operational_intensity", "operationalIntensity")
    report["bound_by"] = bound_by

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
        return 0

    print(f"profile : {args.logdir}")
    print(f"session : {session}")
    if meta:
        print(
            f"capture : {meta.get('framework')}, {meta.get('steps_captured')} steps, "
            f"warmup {'excluded' if meta.get('warmup_excluded') else 'INCLUDED'}"
        )
        chip = meta.get("chip")
        spec = meta.get("chip_spec") or {}
        if chip:
            print(
                f"chip    : {chip}  MXU {spec.get('mxu')}x{spec.get('mxu')}  "
                f"HBM {spec.get('hbm_bw_gbps')} GBps"
            )
    else:
        print(
            "capture : no capture_metadata.json. The chip generation is unknown, so a\n"
            "          bottleneck verdict here does not transfer and peak-relative\n"
            "          numbers cannot be checked."
        )

    print("\n--- classification ---")
    if bound_by:
        print(f"bound_by            : {bound_by}")
        if intensity is not None:
            print(f"operational intensity: {intensity}")
    else:
        print(
            "bound_by not found in the tool output. Either the profile has no device\n"
            "data, or this xprof version reports it under a different key. Inspect\n"
            "get_device_information directly before concluding anything."
        )

    if findings:
        print("\n--- found ---")
        for item in findings:
            print(f"  - {item}")
    if clean:
        print("\n--- checked, nothing found ---")
        for item in clean:
            print(f"  - {item}")

    errors = [
        f"{k}: {v['error']}"
        for k, v in report.items()
        if isinstance(v, dict) and "error" in v
    ]
    if errors:
        print("\n--- tools that failed ---")
        for err in errors:
            print(f"  - {err}")
        print(
            "\nIf every tool failed, check that xprof is installed (pip install\n"
            "'xprof==2.23.0') and that the session id was accepted."
        )

    print("\n--- next ---")
    if bound_by and "memory" in str(bound_by).lower():
        print("Memory-bound. Rank HLO ops by bytes moved, then look for avoidable")
        print("traffic: precision churn, layout copies, unfused elementwise chains.")
    elif bound_by and "compute" in str(bound_by).lower():
        print("Compute-bound. Check MXU utilization; if it is low the problem is tiling.")
        print("Matmul shapes should be multiples of the MXU edge -- 128 through v5p,")
        print("256 from v6e. Route to tpu-pallas-writing.")
    else:
        print("Classification is inconclusive from the CLI output. Fall back to SQL over")
        print("the trace slices: scripts/trace_sql.py, which is also the more durable")
        print("interface.")

    print(
        "\nA measurement is not a conclusion. State the number, the inference, and what\n"
        "would falsify it. Do not claim a speedup until you re-profile with the same\n"
        "warmup, step count, and chip."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
