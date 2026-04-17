#!/usr/bin/env bash
set -euo pipefail

#####################################################################################################################################
N=500
N_cav=$(($N/2))
mass=1

pfreq=296
pin=600
#pfreq=0
#pin=600

pfv=0

cfreq=600
g=100

moment=1200
nvecs=32
seed=1

cx=$((500*4/$N))
#####################################################################################################################################

run_id="N${N}_pf${pfreq}_pin${pin}_pfv${pfv}_cf${cfreq}_g${g}_cx${cx}_seed${seed}"
run_root="experiment/order/${run_id}"
system_root="${run_root}"
phonon_root="${run_root}/phonon_dos"
pdos_root="${run_root}/polariton"

echo "Generating ordered system"

mkdir -p "$system_root" "$phonon_root" "$pdos_root"

pickle_order_path="${system_root}/system.pkl"

cat > "${run_root}/params.json" <<EOF
{
  "system_type": "order",
  "N": ${N},
  "N_cav": ${N_cav},
  "mass": ${mass},
  "pfreq": ${pfreq},
  "pin": ${pin},
  "cfreq": ${cfreq},
  "g": ${g},
  "moment": ${moment},
  "nvecs": ${nvecs},
  "seed": ${seed}
}
EOF

python experiment/pickle_dyson_phonon.py -N $N -f $pfreq -m $mass -g $g -s 1 -p $pin -pfv $pfv \
    --N-cav $N_cav -cz $cfreq -cx ${cx} -o "$pickle_order_path" --xyz x

echo "Finished ordered system. Saved to $pickle_order_path"

echo "Solving Density of States for Phonon"

python run/solve_small.py "$pickle_order_path" -o "$phonon_root" --phonon --mode-content \
    --kpm --seed $seed --nvecs $nvecs -m $moment -f --sym 

echo "Solving photonic Density of States for Phonon-Microcavity System"

python run/solve_small.py "$pickle_order_path" -o "$pdos_root" --sym --mode-content \
    --kpm --seed $seed --nvecs $nvecs -m $moment -f --sym 

echo "Ordered run complete. Outputs stored in $run_root"
