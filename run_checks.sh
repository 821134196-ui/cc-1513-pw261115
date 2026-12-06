#!/usr/bin/env bash
# Run the stdlib-only unittest suite and the seven demo scenarios.
set -euo pipefail
cd "$(dirname "$0")"

export PYTHONPATH="/workspace${PYTHONPATH:+:$PYTHONPATH}"

echo "== compileall =="
python3 -m compileall -q infer_service tests

echo "== unittest discover =="
python3 -m unittest discover -s tests -p 'test_*.py' -v

echo "== demo scenarios =="
python3 -m infer_service.demo --json reports/demo_report.json
