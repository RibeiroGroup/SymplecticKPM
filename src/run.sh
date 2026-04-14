#!/usr/bin/env bash
set -euo pipefail

#
#####################################################################################################################################
N=500
N_cav=$(($N/2))

mass=10

pfreq1=1000
pin1=598

#pfreq2=260
#pin2=300
pfreq2=0
pin2=600

pfv=0

cfreq1=600
cfreq2=600

g=100

moment=1200
nvecs=32
seed=1

cx=4
#####################################################################################################################################

run_id="N${N}_pf1${pfreq1}_pfv${pfv}_g${g}_M${moment}_seed${seed}"

run_root="experiment/sweeps_pf1/${run_id}"

system_root="${run_root}/systems"
phonon_root="${run_root}/phonon_kpm"
polariton_root="${run_root}/polariton_kpm"

echo "Generating system"

mkdir -p "$system_root" "$phonon_root" "$polariton_root"

pickle_disorder_path="${system_root}/disorder.pkl"
pickle_order_path="${system_root}/order.pkl"

cat > "${run_root}/params.json" <<EOF
{
  "N": ${N},
  "N_cav": ${N_cav},
  "mass": ${mass},
  "pfreq1": ${pfreq1},
  "pin1": ${pin1},
  "pfreq2": ${pfreq2},
  "pin2": ${pin2},
  "cfreq1": ${cfreq1},
  "cfreq2": ${cfreq2},
  "g": ${g},
  "moment": ${moment},
  "nvecs": ${nvecs},
  "seed": ${seed}
}
EOF

cat > "${run_root}/README.txt" <<EOF
Run outputs for parameter set:
${run_id}

Files:
- params.json: full input parameter record
- systems/: generated system pickles
- phonon_kpm/: phonon-only KPM and symplectic results
- pdos_kpm/: phonon-microcavity KPM and symplectic results
EOF

python experiment/pickle_dyson_phonon.py -N $N -f $pfreq1 -m $mass -g $g -s 1 -p $pin1 -pfv $pfv -rsc \
    --N-cav $N_cav -cz $cfreq1 -cx $cx -o "$pickle_disorder_path"

echo "Finished disorder system. Saved to $pickle_disorder_path"

python experiment/pickle_dyson_phonon.py -N $N -f $pfreq2 -m $mass -g $g -s 1 -p $pin2 -pfv $pfv \
    --N-cav $N_cav -cz $cfreq2 -cx $cx -o "$pickle_order_path"

echo "Finished order system. Saved to $pickle_order_path"

#####################################################################################################################################
echo "Solving Density of States for Phonon"

python run/solve_small.py "$pickle_disorder_path" -o "$phonon_root" --phonon --mode-content \
    --kpm --seed $seed --nvecs $nvecs -m $moment -f --sym 

python run/solve_small.py "$pickle_order_path" -o "$phonon_root" --phonon --mode-content \
    --kpm --seed $seed --nvecs $nvecs -m $moment -f --sym 

#####################################################################################################################################
echo "Solving photonic Density of States for Phonon-Microcavity System"

python run/solve_small.py "$pickle_order_path" -o "$polariton_root" --mode-content \
    --kpm --seed $seed --nvecs $nvecs -m $moment -f --sym 

python run/solve_small.py "$pickle_disorder_path" -o "$polariton_root" --mode-content \
    --kpm --seed $seed --nvecs $nvecs -m $moment -f --sym

echo "Run complete. Outputs stored in $run_root"
