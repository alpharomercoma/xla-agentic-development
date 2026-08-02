# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Run SQL over an XProf trace using Perfetto's trace_processor.

XProf's trace.json.gz is standard Chrome Trace Event Format, which Perfetto loads
directly -- giving real SQL over the slices. This is the escape hatch for anything the
XProf CLI does not answer: arbitrary aggregation, gap and overlap analysis, per-thread
breakdowns.

It is also the most durable interface available here. Chrome Trace Event Format and
PerfettoSQL are external standards, whereas the XProf CLI is undocumented and expected
to churn.

    pip install perfetto

    python3 trace_sql.py /tmp/profile --top
    python3 trace_sql.py /tmp/profile --query "select name, sum(dur) d from slice
                                               group by name order by d desc limit 20"
    python3 trace_sql.py /tmp/profile --gaps
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import tempfile
from pathlib import Path

PRESETS = {
    "top": (
        "slices ranked by total time",
        """
        select name,
               count(*) as n,
               sum(dur) as total_ns,
               cast(avg(dur) as int) as avg_ns,
               max(dur) as max_ns
        from slice
        group by name
        order by total_ns desc
        limit 25
        """,
    ),
    "gaps": (
        "largest gaps between consecutive slices on the busiest track",
        """
        with busiest as (
          select track_id from slice
          group by track_id order by sum(dur) desc limit 1
        ),
        ordered as (
          select ts, dur, name,
                 lead(ts) over (order by ts) as next_ts
          from slice where track_id = (select track_id from busiest)
        )
        select name, ts, dur, (next_ts - (ts + dur)) as gap_ns
        from ordered
        where next_ts is not null and (next_ts - (ts + dur)) > 0
        order by gap_ns desc
        limit 20
        """,
    ),
    "tracks": (
        "time per track, to see which device or thread dominates",
        """
        select t.id as track_id, t.name as track,
               count(s.id) as slices, sum(s.dur) as total_ns
        from slice s join track t on s.track_id = t.id
        group by t.id, t.name
        order by total_ns desc
        limit 20
        """,
    ),
}


def find_trace(logdir: Path) -> Path | None:
    candidates = sorted(logdir.rglob("*.trace.json.gz"))
    if candidates:
        return candidates[-1]
    candidates = sorted(logdir.rglob("*.trace.json"))
    return candidates[-1] if candidates else None


def run_query(trace: Path, sql: str) -> int:
    try:
        from perfetto.trace_processor import TraceProcessor
    except ImportError:
        print(
            "perfetto is not installed.\n  pip install perfetto\n\n"
            "It loads XProf's trace.json.gz directly, since that file is standard\n"
            "Chrome Trace Event Format.",
            file=sys.stderr,
        )
        return 2

    # trace_processor wants a plain path; decompress into a temp file if needed.
    temp = None
    path = trace
    if trace.suffix == ".gz":
        temp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        with gzip.open(trace, "rb") as src:
            shutil.copyfileobj(src, temp)
        temp.close()
        path = Path(temp.name)

    try:
        processor = TraceProcessor(trace=str(path))
        try:
            rows = list(processor.query(sql))
        finally:
            processor.close()
    except Exception as exc:  # noqa: BLE001 - surface whatever trace_processor raises
        print(f"query failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if temp:
            Path(temp.name).unlink(missing_ok=True)

    if not rows:
        print("(no rows)")
        return 0

    records = [r.__dict__ for r in rows]
    columns = list(records[0])
    widths = {
        c: max(len(c), max(len(str(r.get(c, ""))) for r in records)) for c in columns
    }
    print("  ".join(c.ljust(widths[c]) for c in columns))
    print("  ".join("-" * widths[c] for c in columns))
    for record in records:
        print("  ".join(str(record.get(c, "")).ljust(widths[c]) for c in columns))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logdir", type=Path)
    parser.add_argument("--query", help="PerfettoSQL to run")
    parser.add_argument("--json", action="store_true", help="print the trace header only")
    for name, (desc, _) in PRESETS.items():
        parser.add_argument(f"--{name}", action="store_true", help=desc)
    args = parser.parse_args()

    trace = find_trace(args.logdir) if args.logdir.is_dir() else args.logdir
    if trace is None or not trace.exists():
        raise SystemExit(
            f"no trace.json.gz under {args.logdir}. XProf writes it beside the "
            "xplane.pb in plugins/profile/<session>/."
        )
    print(f"trace : {trace}\n", file=sys.stderr)

    if args.json:
        opener = gzip.open if trace.suffix == ".gz" else open
        with opener(trace, "rt", encoding="utf-8", errors="replace") as handle:
            data = json.load(handle)
        header = {k: v for k, v in data.items() if k != "traceEvents"}
        header["traceEvents"] = f"<{len(data.get('traceEvents', []))} events>"
        print(json.dumps(header, indent=2, sort_keys=True))
        return 0

    sql = args.query
    if sql is None:
        for name, (_, preset) in PRESETS.items():
            if getattr(args, name, False):
                sql = preset
                break
    if sql is None:
        print("pass --query SQL, or one of: " + ", ".join(f"--{n}" for n in PRESETS))
        return 2

    return run_query(trace, sql)


if __name__ == "__main__":
    sys.exit(main())
