#!/usr/bin/env bash
set -Eeuo pipefail

# Runpod defaults. Override these paths when needed, for example:
#   CONDA_ROOT=/other/miniforge3 CONDA_ENV=/other/env bash scripts/runpod/main_disorder_2.cmd
#   VENV_DIR=/workspace/venvs/other OUTPUT_ROOT=/workspace/results bash scripts/runpod/main_disorder_2.cmd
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

seed=100
max_freq=10000

kpm_moments=7000
nvecs=16
nvecs_ipr=8
eps="1e-3"

output_path="$OUTPUT_ROOT/SYMP_KPM_PRODUCTION_DATA/datadump_large"
mkdir -p "$output_path"

g=100
cavity_freq_list=(1920 1930 1940 1950 ) 
# 
# 1960 1970 1980 1990 2000)

Nm=100000

cutoff_freq=5000
nyz=465
disorder=6

for base_freq in "${cavity_freq_list[@]}"; do
    echo "$nyz"
    echo "$base_freq"

    python -u run_wco6/run_ipr.py -O "$output_path" -m lanczos-fft --backend cupy --field-freq "$base_freq" \
	--max-field-freq "$max_freq" --cavity-freq-cutoff "$cutoff_freq" \
	-N "$nyz" -s "$seed" -g "$g" --kpm-moments "$kpm_moments" --nvecs "$nvecs_ipr" \
	--nufft-eps "$eps" --batch-size 300000 --frequency-disorder-std-cm "$disorder" \
	--composition "$Nm" "$Nm" --gpu-devices 0 1

    #python -u run_wco6/run.py -O "$output_path" -m lanczos-fft --backend cupy --field-freq "$base_freq" \
	#--max-field-freq "$max_freq" --cavity-freq-cutoff "$cutoff_freq" \
	#-N "$nyz" -s "$seed" -g "$g" --kpm-moments "$kpm_moments" --nvecs "$nvecs" \
	#--nufft-eps "$eps" --frequency-disorder-std-cm "$disorder"

done
