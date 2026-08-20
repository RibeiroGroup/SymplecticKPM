#!/bin/ksh
# @ initialdir = /fire/ribeiro/tngu464
# @ requirements = (Arch == "R6000") && (OpSys == "AIX61")
# @ class = fire56p
# @ notify_user = tngu464@emory.edu
# @ group = ribeiro
# @ error = log-cpu
# @ queue
#

source ../../../../../../firechk/ribeiro/tngu464/miniconda3/bin/activate
conda activate polariton_mm

export OMP_NUM_THREADS=28

output_path="cluster_pkljar_wco6/sweep_N"
mkdir -p "$output_path"

seed=1

max_freq=10000
cutoff_freq=2100
kpm_moments=10000
nvecs=16

base_freq=1938
nyz_list=(100 110 120 130 140 150)

g=100

eps="1e-3"

for nyz in "${nyz_list[@]}"; do
	echo "$nyz"
	python run_wco6/run.py -O "$output_path" -m lanczos-fft --field-freq "$base_freq" --max-field-freq "$max_freq" --cavity-freq-cutoff "$cutoff_freq" \
		 -N "$nyz" -s "$seed" -g "$g" --force --kpm-moments "$kpm_moments" --nvecs "$nvecs" --nufft-eps "$eps" 
done

for nyz in "${nyz_list[@]}"; do
	echo "$nyz"
	python run_wco6/run_ipr.py -O "$output_path" -m lanczos-fft --field-freq "$base_freq" --max-field-freq "$max_freq" --cavity-freq-cutoff "$cutoff_freq" \
		 -N "$nyz" -s "$seed" -g "$g" --batch-size 60000 --nvecs "$nvecs" --kpm-moments "$kpm_moments" --nufft-eps "$eps"
done
