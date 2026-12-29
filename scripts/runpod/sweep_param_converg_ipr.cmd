#!/usr/bin/env bash
set -Eeuo pipefail

# Runpod defaults. Override these paths when needed, for example:
#   CONDA_ROOT=/other/miniforge3 CONDA_ENV=/other/env bash scripts/runpod/sweep_param_converg_ipr.cmd
#   VENV_DIR=/workspace/venvs/other OUTPUT_ROOT=/workspace/results bash scripts/runpod/sweep_param_converg_ipr.cmd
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

seed=1
max_freq=10000

g=100
base_freq=2000
nyz=328
disorder_list=(0 5)

output_dir="$OUTPUT_ROOT/convergence"

##############################################################################################
##############################################################################################
##############################################################################################

output_path="$output_dir"
nvecs=8
eps="1e-3"
cutoff_freq=5000
kpm_moments_list=(5000 10000)

for moment in "${kpm_moments_list[@]}"; do
	for disorder in "${disorder_list[@]}"; do
			python -u run_wco6/run_ipr.py -O "$output_path" -m lanczos-fft --backend cupy --field-freq "$base_freq" \
						--max-field-freq "$max_freq" --cavity-freq-cutoff "$cutoff_freq" \
						-N "$nyz" -s "$seed" -g "$g" --kpm-moments "$moment" --nvecs "$nvecs" \
						--sqrt-lanczos-process single --nufft-eps "$eps" --batch-size 1_500_000 \
						--frequency-disorder-std-cm "$disorder"
	done
done

##############################################################################################
##############################################################################################
##############################################################################################

mkdir -p "$output_dir"

output_path="$output_dir"
nvecs=8
eps="1e-3"
cutoff_freq=5000
kpm_moments=7000

for disorder in "${disorder_list[@]}"; do
		python -u run_wco6/run_ipr.py -O "$output_path" -m lanczos-fft --backend cupy --field-freq "$base_freq" \
					--max-field-freq "$max_freq" --cavity-freq-cutoff "$cutoff_freq" \
					-N "$nyz" -s "$seed" -g "$g" --kpm-moments "$kpm_moments" --nvecs "$nvecs" \
					--sqrt-lanczos-process single --nufft-eps "$eps" --batch-size 1_500_000 \
					--frequency-disorder-std-cm "$disorder" 
done

##############################################################################################
##############################################################################################
##############################################################################################

output_path="$output_dir"
nvecs=8
eps="1e-5"
cutoff_freq=5000
kpm_moments=7000

for disorder in "${disorder_list[@]}"; do
		python -u run_wco6/run_ipr.py -O "$output_path" -m lanczos-fft --backend cupy --field-freq "$base_freq" \
					--max-field-freq "$max_freq" --cavity-freq-cutoff "$cutoff_freq" \
					-N "$nyz" -s "$seed" -g "$g" --kpm-moments "$kpm_moments" --nvecs "$nvecs" \
					--sqrt-lanczos-process single --nufft-eps "$eps" --batch-size 1_500_000 \
					--frequency-disorder-std-cm "$disorder" --force
done

##############################################################################################
##############################################################################################
##############################################################################################

output_path="$output_dir"
nvecs=16
eps="1e-3"
cutoff_freq=5000
kpm_moments=7000

for disorder in "${disorder_list[@]}"; do
		python -u run_wco6/run_ipr.py -O "$output_path" -m lanczos-fft --backend cupy --field-freq "$base_freq" \
					--max-field-freq "$max_freq" --cavity-freq-cutoff "$cutoff_freq" \
					-N "$nyz" -s "$seed" -g "$g" --kpm-moments "$kpm_moments" --nvecs "$nvecs" \
					--sqrt-lanczos-process single --nufft-eps "$eps" --batch-size 1_500_000 \
					--frequency-disorder-std-cm "$disorder"
done


