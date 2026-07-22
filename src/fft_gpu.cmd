#!/bin/ksh
# @ initialdir = /fire/ribeiro/tngu464
# @ requirements = (Arch == "R6000") && (OpSys == "AIX61")
# @ class = fire-gpu
# @ notify_user = tngu464@emory.edu
# @ group = ribeiro
# @ error = log-gpu
# @ queue
#

set -e

. ../../../../../../firechk/ribeiro/tngu464/miniconda3/bin/activate
conda activate polariton_mm

output_path="cluster_pkljar_wco6"

seed=1

base_freq=2000
max_freq=10000
cutoff_freq=3000
nyz=2000
kpm_moments=3000
nvecs=16
g=150

for freq_disorder in 10 20 30 40 50; do
	python run_wco6/run.py \
		-O "$output_path" \
		-m lanczos-fft \
		--backend cupy \
		--field-freq "$base_freq" \
		--max-field-freq "$max_freq" \
		--cavity-freq-cutoff "$cutoff_freq" \
		--field-dim 2 \
		-N "$nyz" \
		-s "$seed" \
		-g "$g" \
		--kpm-moments "$kpm_moments" \
		--nvecs "$nvecs" \
		--frequency-disorder-std-cm "$freq_disorder"

	python run_wco6/run_ipr.py \
		-O "$output_path" \
		-m lanczos-fft \
		--backend cupy \
		--field-freq "$base_freq" \
		--max-field-freq "$max_freq" \
		--cavity-freq-cutoff "$cutoff_freq" \
		--field-dim 2 \
		-N "$nyz" \
		-s "$seed" \
		-g "$g" \
		--kpm-moments "$kpm_moments" \
		--nvecs "$nvecs" \
		--frequency-disorder-std-cm "$freq_disorder" \
		--batch-size 60000 \
		--ipr-group-size 3
done
