#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  for candidate in python3.13 python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; assert (3,11)<=sys.version_info[:2]<=(3,14)' 2>/dev/null; then
      "$candidate" -m venv .venv
      break
    fi
  done
fi
if [ ! -x .venv/bin/python ]; then
  echo "Install Python 3.12 or 3.13 from python.org and rerun this launcher."
  exit 1
fi
if ! .venv/bin/python -c 'import numpy, scipy, matplotlib; from numpy import trapezoid' 2>/dev/null; then
  .venv/bin/python -m pip install -r requirements.txt
fi
exec .venv/bin/python run_lab.py --serve --open "$@"
