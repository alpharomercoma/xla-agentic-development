# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Call the XProf CLI safely and return parsed JSON.

XProf ships an undocumented CLI of roughly 28 subcommands that emit JSON. It is the best
programmatic path into a profile, with two rough edges this module hides:

  1. Its argument parser coerces a session id like 2026_08_02_15_45_30 into an integer
     and then crashes with "TypeError: Unsupported source type: <class 'int'>". Session
     directories always have that form, so it affects every invocation. The fix is nested
     quoting: --session_id="'2026_08_02_15_45_30'".
  2. The session id must be discovered from the directory layout, which callers should
     not have to know.

Pin xprof==2.23.0. The CLI is not a stable interface and command names or output shapes
may move between releases.

    python3 xprof_query.py /tmp/profile --summary
    python3 xprof_query.py /tmp/profile --tool get_top_hlo_ops
    python3 xprof_query.py /tmp/profile --list-sessions
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

# Verified present in xprof 2.23.0. Grouped by what question each answers.
TOOLS = {
    "get_profile_summary": "top bottlenecks, step time, HBM usage -- start here",
    "get_overview": "overview page",
    "get_kpi_metrics": "headline metrics",
    "get_device_information": "device specs and roofline inputs",
    "get_top_hlo_ops": "HLO ops ranked by time",
    "get_hlo_op_profile": "per-op profile tree",
    "get_memory_profile": "memory over time",
    "get_peak_allocations": "peak buffer allocations",
    "get_utilization_viewer": "per-unit utilization",
    "list_hlo_modules": "compiled modules present",
    "get_hlo_text": "HLO text for a module",
    "list_xplane_events": "raw trace events",
    "aggregate_xplane_events": "aggregate events by regex",
    "detect_unfused_reshapes": "reshapes that should have fused",
    "detect_layout_mismatch_copies": "copies inserted to reconcile layouts",
    "detect_unnecessary_convert_reduce": "avoidable dtype conversions",
}

# Registers only one rule in the open-source build; the rest are Google-internal.
# It returns near-nothing and reads as "nothing to find", which is misleading.
AVOID = {"get_smart_suggestions"}


def find_sessions(logdir: Path) -> list[str]:
    """Session directories live under <logdir>/plugins/profile/<YYYY_MM_DD_HH_MM_SS>."""
    base = logdir / "plugins" / "profile"
    if not base.is_dir():
        # The caller may have passed the session directory itself.
        if (logdir / "..").resolve().name == "profile":
            return [logdir.name]
        return []
    return sorted(d.name for d in base.iterdir() if d.is_dir())


def run(logdir: Path, tool: str, session: str, extra: list[str] | None = None):
    """Invoke one XProf subcommand and parse its JSON output."""
    if shutil.which("xprof") is None:
        raise SystemExit("xprof not on PATH -- pip install 'xprof==2.23.0'")

    # The nested quotes are load-bearing: they keep the CLI's parser from turning an
    # underscore-separated timestamp into an int.
    cmd = ["xprof", tool, str(logdir), f"--session_id=\"'{session}'\""]
    if extra:
        cmd.extend(extra)

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()
        message = tail[-1] if tail else f"exited {proc.returncode}"
        if "Unsupported source type" in (proc.stderr or ""):
            message += (
                "  (the session id was coerced to an int; this wrapper quotes it, so a "
                "different xprof version may have changed the flag)"
            )
        return {"error": message, "tool": tool}

    text = (proc.stdout or "").strip()
    if not text:
        return {"error": "empty output", "tool": tool}
    try:
        return json.loads(text)
    except ValueError:
        # Some subcommands emit text rather than JSON.
        return {"text": text, "tool": tool}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logdir", type=Path)
    parser.add_argument("--session", help="session id; defaults to the newest")
    parser.add_argument("--tool", help="subcommand to run")
    parser.add_argument("--summary", action="store_true", help="shorthand for get_profile_summary")
    parser.add_argument("--list-sessions", action="store_true")
    parser.add_argument("--list-tools", action="store_true")
    parser.add_argument("extra", nargs="*", help="extra flags passed through")
    args = parser.parse_args()

    if args.list_tools:
        width = max(len(t) for t in TOOLS)
        for tool, note in TOOLS.items():
            print(f"  {tool:<{width}}  {note}")
        print("\navoid:")
        for tool in AVOID:
            print(f"  {tool}  registers one rule in OSS builds; misleadingly empty")
        return 0

    if not args.logdir.exists():
        raise SystemExit(f"no such directory: {args.logdir}")

    sessions = find_sessions(args.logdir)
    if args.list_sessions:
        if not sessions:
            print("no sessions found; expected <logdir>/plugins/profile/<timestamp>/")
            return 1
        for session in sessions:
            print(session)
        return 0

    if not sessions:
        raise SystemExit(
            f"no profile sessions under {args.logdir}. Expected "
            "<logdir>/plugins/profile/<YYYY_MM_DD_HH_MM_SS>/"
        )

    session = args.session or sessions[-1]
    tool = args.tool or ("get_profile_summary" if args.summary else None)
    if tool is None:
        raise SystemExit("pass --tool NAME, --summary, or --list-tools")
    if tool in AVOID:
        print(
            f"warning: {tool} registers a single rule in open-source builds and will "
            "look empty regardless of the profile. Classify bound-by from "
            "get_device_information instead.",
            file=sys.stderr,
        )

    result = run(args.logdir, tool, session, args.extra)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 1 if isinstance(result, dict) and "error" in result else 0


if __name__ == "__main__":
    sys.exit(main())
