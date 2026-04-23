#!/usr/bin/env bash
set -euo pipefail

#####################################################################################################################################
system_type="${1:-order}"
solver="${2:-solve_small}"

N=500
N_cav=$((N / 2))
mass=1

pfv=0
cfreq=600

g=100

moment=1200

nvecs1=32
nvecs2=1

seed=1
grid_size=2000
mpi_ranks="${MPI_RANKS:-6}"
mpi_threads="${MPI_THREADS:-1}"
mpi_launcher="${MPI_LAUNCHER:-mpiexec}"

cx=$((500 * 4 / N))
#####################################################################################################################################

if [[ "$system_type" == "order" ]]; then
    pfreq=296
    pin=100
    run_base="experiment/order"
    extra_pickle_args=()
elif [[ "$system_type" == "disorder" ]]; then
	meanfreq=1000
	gamma=5
	pfreq=$((meanfreq/gamma))
    pin=598
    run_base="experiment/disorder"
    extra_pickle_args=(-rsc --gamma "$gamma")
else
    echo "Usage: $0 [order|disorder] [solve_small|kpm_mpi]" >&2
    exit 1
fi

if [[ "$solver" != "solve_small" && "$solver" != "kpm_mpi" ]]; then
    echo "Usage: $0 [order|disorder] [solve_small|kpm_mpi]" >&2
    exit 1
fi

if [[ "$solver" == "solve_small" ]]; then
    nvecs="$nvecs1"
	upper_root="standard/g${g}_pfv${pfv}"
elif [[ "$solver" == "kpm_mpi" ]]; then
    nvecs="$nvecs2"
	upper_root="kpm_mpi/g${g}_pfv${pfv}"
fi

run_id="${upper_root}/N${N}_cx${cx}_pf${pfreq}_pin${pin}_gamma${gamma}_seed${seed}"
run_root="${run_base}/${run_id}"
system_root="${run_root}"
phonon_root="${run_root}/phonon_dos"
pdos_root="${run_root}/polariton"
pickle_path="${system_root}/system.pkl"

echo "Generating ${system_type} system"

mkdir -p "$system_root" "$phonon_root" "$pdos_root"

cat > "${run_root}/params.json" <<EOF
{
  "system_type": "${system_type}",
  "N": ${N},
  "N_cav": ${N_cav},
  "mass": ${mass},
  "pfreq": ${pfreq},
  "pin": ${pin},
  "cfreq": ${cfreq},
  "g": ${g},
  "moment": ${moment},
  "nvecs": ${nvecs},
  "seed": ${seed},
  "solver": "${solver}"
}
EOF

python experiment/pickle_dyson_phonon.py -N "$N" -f "$pfreq" -m "$mass" -g "$g" -s 1 -p "$pin" -pfv "$pfv" \
    "${extra_pickle_args[@]}" --N-cav "$N_cav" -cz "$cfreq" -cx "$cx" -o "$pickle_path" --xyz x

echo "Finished ${system_type} system. Saved to $pickle_path"

echo "Solving Density of States for Phonon"

if [[ "$solver" == "solve_small" ]]; then
    python run/solve_small.py "$pickle_path" -o "$phonon_root" --phonon --mode-content \
        --kpm --seed "$seed" --nvecs "$nvecs" -m "$moment" --sym -f

    echo "Solving photonic Density of States for Phonon-Microcavity System"

    python run/solve_small.py "$pickle_path" -o "$pdos_root" --sym --mode-content \
        --kpm --seed "$seed" --nvecs "$nvecs" -m "$moment" --sym -f
else
    echo "Solving Density of States for Phonon with MPI-KPM"

    "$mpi_launcher" -n "$mpi_ranks" python run/kpm_mpi.py "$pickle_path" -o "$phonon_root" \
        --phonon --seed "$seed" --nvecs "$nvecs" -m "$moment" --grid-size "$grid_size" \
        --nthreads "$mpi_threads"

    echo "Solving photonic Density of States for Phonon-Microcavity System with MPI-KPM"

    "$mpi_launcher" -n "$mpi_ranks" python run/kpm_mpi.py "$pickle_path" -o "$pdos_root" \
        --seed "$seed" --nvecs "$nvecs" -m "$moment" --grid-size "$grid_size" \
        --nthreads "$mpi_threads"
fi

echo "${system_type^} run complete with ${solver}. Outputs stored in $run_root"
