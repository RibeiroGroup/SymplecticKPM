#!/usr/bin/env bash
set -Eeuo pipefail

# Runpod defaults. Override these paths when needed, for example:
#   CONDA_ROOT=/other/miniforge3 CONDA_ENV=/other/env bash scripts/runpod/sweep_freq_1.cmd
#   VENV_DIR=/workspace/venvs/other OUTPUT_ROOT=/workspace/results bash scripts/runpod/sweep_freq_1.cmd
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd -- "$SCRIPT_DIR/../../src" && pwd)}"
CONDA_ROOT="${CONDA_ROOT:-/workspace/miniforge3}"
CONDA_ENV="${CONDA_ENV:-/opt/conda-envs/kpm}"
VENV_DIR="${VENV_DIR:-/workspace/venvs/kpm}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/results}"

cd "$REPO_DIR"

if [[ "${CONDA_PREFIX:-}" == "$CONDA_ENV" ]]; then
    printf 'Using target Conda environment: %s\n' "$CONDA_PREFIX"
elif [[ -f "$CONDA_ROOT/etc/profile.d/conda.sh" ]]; then
    source "$CONDA_ROOT/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
    printf 'Activated Conda environment: %s from %s\n' "$CONDA_ENV" "$CONDA_ROOT"
elif [[ -f "$VENV_DIR/bin/activate" ]]; then
    source "$VENV_DIR/bin/activate"
    printf 'Activated venv: %s\n' "$VENV_DIR"
else
    printf 'Error: cannot activate Conda environment %s from %s, no active Conda environment, and no venv found at %s.\n' "$CONDA_ENV" "$CONDA_ROOT" "$VENV_DIR" >&2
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
cavity_freq_list=(2000)
cutoff_freq_list=(3000)
nyz_list=(800)

for nyz in "${nyz_list[@]}"; do
    for base_freq in "${cavity_freq_list[@]}"; do
        for cutoff_freq in "${cutoff_freq_list[@]}"; do
            python -u run_wco6/run.py -O "$output_path" -m lanczos-fft --backend cupy --field-freq "$base_freq" \
                --max-field-freq "$max_freq" --cavity-freq-cutoff "$cutoff_freq" \
                -N "$nyz" -s "$seed" -g "$g" --kpm-moments "$kpm_moments" --nvecs "$nvecs" \
                --nufft-eps "$eps" 
        done
    done

    for base_freq in "${cavity_freq_list[@]}"; do
        for cutoff_freq in "${cutoff_freq_list[@]}"; do
            python -u run_wco6/run_ipr.py -O "$output_path" -m lanczos-fft --backend cupy --field-freq "$base_freq" \
                --max-field-freq "$max_freq" --cavity-freq-cutoff "$cutoff_freq" \
                -N "$nyz" -s "$seed" -g "$g" --kpm-moments "$kpm_moments" --nvecs "$nvecs" \
                --nufft-eps "$eps" --batch-size 50000 
        done
    done
done
