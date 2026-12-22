#!/usr/bin/env bash
# Bootstrap isolated inference environments and launch a task from any directory.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
task=${1:-all}
if (( $# )); then shift; fi
case "$task" in
    -h|--help|help)
        echo "Usage: bash run.sh [all|micro|admet|clip|molcraft|lamgen] [task options]"
        echo "Defaults to all five examples. See docs/environment.md for prerequisites."
        exit 0 ;;
    all) if (( $# )); then echo "The all task takes no options." >&2; exit 2; fi ;;
    micro|admet|clip|molcraft|lamgen) ;;
    *) echo "Unknown task: $task. Run bash run.sh --help." >&2; exit 2 ;;
esac

bootstrap() {
    local env_name=$1 torch_version=$2
    local dir="$root/.venv/$env_name"
    local req="$root/configs/environments/$env_name.txt"
    local python=${LITENEXUS_PYTHON:-python3.12}
    local fingerprint
    fingerprint=$(cat "$req" "$root/run.sh" | cksum)
    if [[ -x "$dir/bin/python" && -f "$dir/.ready" && $(cat "$dir/.ready") == "$fingerprint" ]]; then
        return
    fi
    if ! "$python" -c 'import platform,sys; sys.exit(not (sys.version_info[:2] == (3,12) and sys.platform == "linux" and platform.machine() == "x86_64"))' 2>/dev/null; then
        echo "Automatic setup needs Linux x86_64 and Python 3.12 with venv. Set LITENEXUS_PYTHON or see docs/environment.md." >&2
        exit 2
    fi
    echo "Preparing $env_name in $dir"
    "$python" -m venv "$dir"
    local pip=("$dir/bin/python" -m pip --disable-pip-version-check --timeout 120)
    "${pip[@]}" install --upgrade 'pip>=25.2,<27' 'setuptools>=70,<81' wheel
    "${pip[@]}" install "torch==${torch_version}+cu124" --extra-index-url https://download.pytorch.org/whl/cu124
    "${pip[@]}" install -r "$req"
    if [[ "$env_name" == core ]]; then
        "${pip[@]}" install --no-build-isolation 'unicore @ https://codeload.github.com/dptech-corp/Uni-Core/zip/ace6fae1c8479a9751f2bb1e1d6e4047427bc134'
    fi
    "${pip[@]}" check
    printf '%s\n' "$fingerprint" > "$dir/.ready"
}

if [[ "$task" != lamgen && -z "${PYTHON_BIN:-}" ]]; then
    bootstrap core 2.4.0
    export PYTHON_BIN="$root/.venv/core/bin/python"
fi
if [[ "$task" == all || "$task" == lamgen ]] && [[ -z "${LAMGEN_PYTHON_BIN:-}" ]]; then
    bootstrap lamgen 2.6.0
    export LAMGEN_PYTHON_BIN="$root/.venv/lamgen/bin/python"
fi
if [[ "$task" == lamgen ]]; then
    launcher=$LAMGEN_PYTHON_BIN
else
    launcher=$PYTHON_BIN
fi
exec "$launcher" "$root/run_litenexus.py" run "$task" "$@"
