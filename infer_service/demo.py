"""Command-line entry point: run all (or one) demonstration scenarios.

Usage::

    python -m infer_service.demo                 # run all scenarios
    python -m infer_service.demo --only cancel_model
    python -m infer_service.demo --json reports/demo_report.json
    python -m infer_service.demo --list
"""

from __future__ import annotations

import argparse
import sys

from .scenarios import (
    SCENARIO_FUNCS,
    _name_of,
    run_all_scenarios,
    write_json_report,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m infer_service.demo",
        description="Three-stage CPU inference service: routing, conversion, "
        "pointwise delivery and cancellation-audit scenarios.",
    )
    parser.add_argument(
        "--only",
        choices=[_name_of(f) for f in SCENARIO_FUNCS],
        help="run a single scenario by name",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        default="reports/demo_report.json",
        help="write a machine-readable JSON report (default: reports/demo_report.json)",
    )
    parser.add_argument("--no-json", action="store_true", help="do not write JSON report")
    parser.add_argument("--list", action="store_true", help="list scenario names and exit")
    args = parser.parse_args(argv)

    if args.list:
        for f in SCENARIO_FUNCS:
            print(f"{_name_of(f):<24} {f.__doc__ or ''}".strip())
        return 0

    reports = run_all_scenarios(verbose=True, only=args.only)
    if not args.no_json:
        try:
            write_json_report(reports, args.json_path)
            print(f"\nJSON report written to {args.json_path}")
        except OSError as exc:
            print(f"\nwarning: could not write JSON report: {exc}", file=sys.stderr)

    return 0 if all(r.ok for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
