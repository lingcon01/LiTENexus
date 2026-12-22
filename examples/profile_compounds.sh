#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
exec "$root/run_litenexus.py" run admet --smiles_csv "$root/data/admet/example.csv" --task_class absorption_reg "$@"
