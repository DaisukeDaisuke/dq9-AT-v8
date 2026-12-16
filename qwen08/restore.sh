#!/usr/bin/env bash
# Bootstrap a source-only checkout. Generated state remains beside this script.
set -euo pipefail
usage() {
    printf '%s\n' \
      'bash restore.sh [--assets none|vision|all] [--asset-cache DIR] [--skip-venv]' \
      '  default: install pinned Python dependencies and run a smoke test without models' \
      '  vision: also restore the image encoder and test its forward pass' \
      '  all: also restore Q4_K_M and llama.cpp, then test a synthetic image over loopback' \
      '  asset-cache: reuse verified public files from an existing local directory' \
      '  skip-venv: use the already provisioned PYTHON executable (default: python3)'
}
assets=none
cache=
venv=true
while [[ $# -gt 0 ]]; do
    case "$1" in
        --assets) assets="${2:?missing --assets value}"; shift 2;;
        --asset-cache) cache="${2:?missing --asset-cache directory}"; shift 2;;
        --skip-venv) venv=false; shift;;
        -h|--help) usage; exit 0;;
        *) usage >&2; exit 2;;
    esac
done
case "$assets" in none|vision|all) ;; *) usage >&2; exit 2;; esac
if [[ -n "$cache" ]]; then cache="$(cd -- "$cache" && pwd -P)"; fi
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/.restore-tmp"
mkdir -p -- "$TMPDIR"
python_bin="${PYTHON:-python3}"
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Use Python 3.12"'
if $venv; then
    "$python_bin" -m venv .venv
    python_bin=.venv/bin/python
    "$python_bin" -m pip --isolated install --no-cache-dir --only-binary=:all: \
        --index-url https://pypi.org/simple -r requirements-restore.txt
    "$python_bin" -m pip --isolated install --no-cache-dir --only-binary=:all: \
        --index-url https://download.pytorch.org/whl/cpu -r requirements-torch-cpu.txt
    "$python_bin" -m pip --isolated check
fi
"$python_bin" repro/restore_smoke.py
if [[ "$assets" != none ]]; then
    flags=()
    if [[ -n "$cache" ]]; then flags+=(--asset-cache "$cache"); fi
    "$python_bin" repro/restore_assets.py "$assets" "${flags[@]}"
    "$python_bin" repro/restore_smoke.py --assets "$assets"
fi
if $venv; then
    printf '%s\n' 'For the existing comparisons: source .venv/bin/activate'
fi
