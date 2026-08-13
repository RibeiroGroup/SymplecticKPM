#!/usr/bin/env bash
set -Eeuo pipefail

# Runpod defaults. Override these paths when needed, for example:
#   VENV_DIR=/workspace/venvs/other OUTPUT_ROOT=/workspace/results ./sweep_freq_gpu.cmd
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$SCRIPT_DIR}"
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

seed=2
max_freq=10000
kpm_moments=10000
nvecs=16
eps="1e-3"

output_path="$OUTPUT_ROOT/cluster_pkljar_wco6/sweep_N_freq"
mkdir -p "$output_path"

g=100
cavity_freq_list=(1920 1940 1960 1980 2000)
cutoff_freq_list=(3000)
nyz_list=(300 400 500 600)

for nyz in "${nyz_list[@]}"; do
    for base_freq in "${cavity_freq_list[@]}"; do
        for cutoff_freq in "${cutoff_freq_list[@]}"; do
            python -u run_wco6/run.py -O "$output_path" -m lanczos-fft --backend cupy --field-freq "$base_freq" \
                --max-field-freq "$max_freq" --cavity-freq-cutoff "$cutoff_freq" \
                -N "$nyz" -s "$seed" -g "$g" --kpm-moments "$kpm_moments" --nvecs "$nvecs" \
                --sqrt-lanczos-process single --nufft-eps "$eps" --precision single
        done
    done

    for base_freq in "${cavity_freq_list[@]}"; do
        for cutoff_freq in "${cutoff_freq_list[@]}"; do
            python -u run_wco6/run_ipr.py -O "$output_path" -m lanczos-fft --backend cupy --field-freq "$base_freq" \
                --max-field-freq "$max_freq" --cavity-freq-cutoff "$cutoff_freq" \
                -N "$nyz" -s "$seed" -g "$g" --kpm-moments "$kpm_moments" --nvecs "$nvecs" \
                --sqrt-lanczos-process single --nufft-eps "$eps" --batch-size 50000 --precision single
        done
    done
done
