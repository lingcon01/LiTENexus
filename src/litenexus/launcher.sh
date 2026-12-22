#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
usage() {
    cat <<'HELP'
./run_litenexus.py run {all|micro|admet|clip|molcraft|lamgen} [module options]
Use ./run_litenexus.py run all for the five examples or ./run_litenexus.py run MODULE --help for inputs.
New results: outputs/run.*/MODULE. Override the parent with OUTPUT_ROOT.
Python environment: set LAMGEN_PYTHON_BIN for LaMGen or PYTHON_BIN for the other modules.
HELP
}
module=${1:-all}
if (( $# )); then shift; fi
case "$module" in
  -h|--help|help) usage; exit 0 ;;
  all) if (( $# )); then usage >&2; exit 2; fi ;;
  check) if (( $# != 1 )); then usage >&2; exit 2; fi ;;
  micro|admet|clip|molcraft|lamgen) ;;
  *) usage >&2; exit 2 ;;
esac
run_python() {
    local mod=$1 script=$2
    shift 2
    local bin=${PYTHON_BIN:-} env_name=core
    local setting=PYTHON_BIN
    if [[ "$mod" == lamgen ]]; then
        bin=${LAMGEN_PYTHON_BIN:-}
        env_name=lamgen
        setting=LAMGEN_PYTHON_BIN
    fi
    if [[ -z "$bin" ]]; then
        if [[ -f "$root/.venv/$env_name/.ready" ]]; then
            bin="$root/.venv/$env_name/bin/python"
        else
            bin=$(command -v python3)
        fi
    fi
    if [[ ! -x "$bin" ]]; then
        echo "Set $setting to a compatible Python executable for $mod." >&2
        return 2
    fi
    "$bin" -u "$script" "$@"
}
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
if [[ "$module" == check ]]; then
    case "$1" in
      micro|admet|clip|molcraft|lamgen) run_python "$1" "$root/src/litenexus/checks.py" "$1" ;;
      *) usage >&2; exit 2 ;;
    esac
    exit
fi
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    run_python "$module" "$root/scripts/infer_${module}.py" --help
    exit
fi
parent=${OUTPUT_ROOT:-"$root/outputs"}
mkdir -p "$parent"
run=$(mktemp -d "$parent/run.XXXXXXXX")
echo "Results: $run"
run_module() {
    local mod=$1
    shift
    local out="$run/$mod"
    mkdir -p "$out"
    local args=()
    case "$mod" in
      micro) args=(--output_sdf "$out/predictions.sdf") ;;
      admet)
        local have_input=0 arg
        for arg in "$@"; do
          case "$arg" in --smiles|--smiles=*|--smiles_csv|--smiles_csv=*|--sdf|--sdf=*) have_input=1 ;; esac
        done
        if (( ! have_input )); then args+=(--smiles CCO); fi
        args+=(--output-dir "$out" --cache_dir "$out/conformers") ;;
      lamgen) args=(--output "$out/generated.csv") ;;
      clip) args=(--output "$out/ranking.csv") ;;
      molcraft)
        local mode=design
        case "${1:-}" in
          design|rerank) mode=$1; shift ;;
        esac
        args=("$mode" --config "$root/configs/molcraft/PRMT5_gradient_smoke.json" --output "$out") ;;
    esac
    echo "Running $mod"
    run_python "$mod" "$root/scripts/infer_${mod}.py" "${args[@]}" "$@" 2>&1 | tee "$run/$mod.log"
}
if [[ "$module" == all ]]; then
    for m in micro admet clip molcraft lamgen; do run_module "$m"; done
else
    run_module "$module" "$@"
fi
echo "Completed: $run"
