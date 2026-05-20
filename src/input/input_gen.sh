#!/bin/bash


for ((N=1000; N < 5001; N = N+1000));
do
    X=awk 'BEGIN{print sqrt(100)}'
    echo $X
    python generate_input.py system1000_gamma1.json --output system"$N"_gamma1.json \
        --set phonon.N="$N" \
        --set cavity.generation.N_cav="$((N/2))" \
        --set cavity.generation.freq_x_cm=$X
done