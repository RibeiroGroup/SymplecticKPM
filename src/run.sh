#!/usr/bin/env bash
set -euo pipefail

#
#####################################################################################################################################
N=512
N_cav=256
mass=100

pfreq1=400
pin1=598

pfreq2=283
pin2=200

cfreq1=600
cfreq2=600

g=200

moment=1200
nvecs=32
#####################################################################################################################################

echo "Generating system"

mkdir -p "experiment/test"

pickle_disorder_path="experiment/test/disorder_500.pkl"
pickle_order_path="experiment/test/order_500.pkl"

python experiment/pickle_dyson_phonon.py -N $N -f $pfreq1 -m $mass -g $g -s 1 -p $pin1 -rsc \
    --N-cav $N_cav -cz $cfreq1 -cx 1 -o "$pickle_disorder_path"

echo "Finish disorder system with 500 sites. Saved to $pickle_disorder_path"

python experiment/pickle_dyson_phonon.py -N $N -f $pfreq2 -m $mass -g $g -s 1 -p $pin2 \
    --N-cav $N_cav -cz $cfreq2 -cx 1 -o "$pickle_order_path"

echo "Finish order system with 500 sites. Saved to $pickle_order_path"

#####################################################################################################################################
echo "Solving Density of States for Phonon"

mkdir -p "experiment/test/phonon_kpm"

kpm_out_path="experiment/test/phonon_kpm"

python run/solve_small.py "$pickle_disorder_path" -o "$kpm_out_path" --phonon --sym --mode-content \
    --kpm  --seed 1 --nvecs $nvecs -m $moment -f

python run/solve_small.py "$pickle_order_path" -o "$kpm_out_path" --phonon --sym --mode-content\
    --kpm  --seed 1 --nvecs $nvecs -m $moment -f

#####################################################################################################################################
echo "Solving photonic Density of States for Phonon-Microcavity System"

mkdir -p "experiment/test/pdos_kpm"

pdos_kpm_out_path="experiment/test/pdos_kpm"

python run/solve_small.py "$pickle_order_path" -o "$pdos_kpm_out_path" --sym --mode-content \
    --kpm --seed 1 --nvecs $nvecs -m $moment -f

python run/solve_small.py "$pickle_disorder_path" -o "$pdos_kpm_out_path" --sym --mode-content \
    --kpm  --seed 1 --nvecs $nvecs -m $moment -f
