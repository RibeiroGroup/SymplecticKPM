#!/usr/bin/env bash
set -Eeuo pipefail

# Runpod defaults. Override these paths when needed, for example:
#   VENV_DIR=/workspace/venvs/other OUTPUT_ROOT=/workspace/results bash scripts/runpod/fft_gpu.cmd
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd -- "$SCRIPT_DIR/../../src" && pwd)}"
VENV_DIR="${VENV_DIR:-/workspace/venvs/kpm}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/results}"

cd "$REPO_DIR"

if [[ -f "$VENV_DIR/bin/activate" ]]; then
    source "$VENV_DIR/bin/activate"
elif [[ -n "${CONDA_PREFIX:-}" ]]; then
    printf 'Using active Conda environment: %s\n' "$CONDA_PREFIX"
else
    printf 'Error: no Python environment found at %s and no Conda environment is active.\n' "$VENV_DIR" >&2
    exit 1
fi

python - <<'PY'
import cupy as cp
import cufinufft

print(f"CuPy {cp.__version__}; GPU: {cp.cuda.runtime.getDeviceProperties(0)['name']}")
print(f"cuFINUFFT {getattr(cufinufft, '__version__', 'unknown')}")
PY

seed=1
max_freq=10000
cutoff_freq=3000
nyz=800
kpm_moments=10000
nvecs=16
g=100
eps="1e-3"

output_path="$OUTPUT_ROOT/cluster_pkljar_wco6/explore_base_freq"
mkdir -p "$output_path"

base_freq_list=(1900 1940 1960 2000)

for base_freq in "${base_freq_list[@]}"; do
    python -u run_wco6/run.py -O "$output_path" -m lanczos-fft --backend cupy \
        --field-freq "$base_freq" --max-field-freq "$max_freq" \
        --cavity-freq-cutoff "$cutoff_freq" -N "$nyz" -s "$seed" -g "$g" \
        --kpm-moments "$kpm_moments" --nvecs "$nvecs" --nufft-eps "$eps"
done
