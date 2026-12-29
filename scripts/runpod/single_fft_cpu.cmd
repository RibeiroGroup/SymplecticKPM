#!/usr/bin/env bash
set -Eeuo pipefail

# Runpod CPU: defaults to 32 vCPUs and persistent output under /workspace.
# Override paths or thread count, for example:
#   CONDA_ROOT=/workspace/miniforge3 CPU_THREADS=16 bash scripts/runpod/single_fft_cpu.cmd
# REPO_DIR is the source directory containing run_wco6 (normally <repo>/src).
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd -- "$SCRIPT_DIR/../../src" && pwd)}"
CONDA_ROOT="${CONDA_ROOT:-/opt/miniforge3}"
CONDA_ENV="${CONDA_ENV:-/opt/conda-envs/kpm}"
VENV_DIR="${VENV_DIR:-/workspace/venvs/kpm}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/results}"
CPU_THREADS="${CPU_THREADS:-32}"

if [[ ! "$CPU_THREADS" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Error: CPU_THREADS must be a positive integer.\n' >&2
    exit 1
fi

cd "$REPO_DIR"

if [[ -n "${CONDA_PREFIX:-}" || -n "${VIRTUAL_ENV:-}" ]]; then
    printf 'Using active Python environment: %s\n' "${CONDA_PREFIX:-${VIRTUAL_ENV:-}}"
elif [[ -f "$CONDA_ROOT/etc/profile.d/conda.sh" ]]; then
    source "$CONDA_ROOT/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
elif [[ -f "$VENV_DIR/bin/activate" ]]; then
    source "$VENV_DIR/bin/activate"
else
    printf 'Error: activate a Python environment with numpy, scipy, matplotlib, tqdm and finufft, or set CONDA_ROOT/CONDA_ENV or VENV_DIR.\n' >&2
    exit 1
fi

# FINUFFT reads OMP_NUM_THREADS; cap BLAS threads to the same CPU budget.
export OMP_NUM_THREADS="$CPU_THREADS"
export OPENBLAS_NUM_THREADS="$CPU_THREADS"
export MKL_NUM_THREADS="$CPU_THREADS"
export BLIS_NUM_THREADS="$CPU_THREADS"
export NUMEXPR_NUM_THREADS="$CPU_THREADS"
export OMP_MAX_ACTIVE_LEVELS=1

python - <<'PYTHON_CHECK'
import numpy
import scipy
import matplotlib
import tqdm
import finufft
import os

print(f"CPU backend: NumPy {numpy.__version__}; FINUFFT {finufft.__version__}; threads={os.environ['OMP_NUM_THREADS']}")
PYTHON_CHECK

output_path="$OUTPUT_ROOT/cluster_pkljar_wco6/fft_cpu"
mkdir -p "$output_path"

seed=1

max_freq=10000
cutoff_freq=4000
kpm_moments=10000
nvecs=16

nyz_list=(50 55 60 65 70 75 80 85 90 95 100 105)

g=100

disorder=0

base_freq=2000
nyz=105
kpm_moments=5000

eps="1e-3"

seed_list=(10 20 30 40 50)
for seed in "${seed_list[@]}"; do
    echo "$seed"
    python -u run_wco6/run_ipr.py -O "$output_path" -m lanczos-fft --backend numpy --field-freq "$base_freq" --max-field-freq "$max_freq" --cavity-freq-cutoff "$cutoff_freq" \
        -N "$nyz" -s "$seed" -g "$g" --kpm-moments "$kpm_moments" --nvecs "$nvecs" --nufft-eps "$eps" --positive-k-components --batch-size 100000 \
        --frequency-disorder-std-cm "$disorder"
done
