#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
exec "$root/run_litenexus.py" run lamgen --mode triple "$@"
