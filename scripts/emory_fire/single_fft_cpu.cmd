#!/bin/ksh
# @ initialdir = /fire/ribeiro/tngu464
# @ requirements = (Arch == "R6000") && (OpSys == "AIX61")
# @ class = fire56p
# @ notify_user = tngu464@emory.edu
# @ group = ribeiro
# @ error = log-cpu
# @ queue
#

# REPO_DIR is the source directory containing run_wco6 (<repo>/src).
# Set it explicitly if LoadLeveler copies this script to a spool directory.
SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd -- "$SCRIPT_DIR/../../src" && pwd)}"
FIRE_CONDA_ACTIVATE="${FIRE_CONDA_ACTIVATE:-/firechk/ribeiro/tngu464/miniconda3/bin/activate}"

source "$FIRE_CONDA_ACTIVATE"
conda activate polariton_mm

cd "$REPO_DIR"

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
    python run_wco6/run_ipr.py -m lanczos-fft --field-freq "$base_freq" --max-field-freq "$max_freq" --cavity-freq-cutoff "$cutoff_freq" \
        -N "$nyz" -s "$seed" -g "$g" --kpm-moments "$kpm_moments" --nvecs "$nvecs" --nufft-eps "$eps" --positive-k-components --batch-size 100000 \
        --frequency-disorder-std-cm "$disorder"
done
