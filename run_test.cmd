#!/bin/ksh
# @ initialdir = /fire/ribeiro/tngu464
# @ requirements = (Arch == "R6000") && (OpSys == "AIX61")
# @ class = fire56p
# @ group = ribeiro
# @ error = test_log
# @ environment = OMP_NUM_THREADS=56;OMP_PROC_BIND=true;OMP_PLACES=cores
# @ queue
#

. /firechk/ribeiro/tngu464/miniconda3/etc/profile.d/conda.sh
conda activate polariton_mm

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

export OMP_NUM_THREADS=28
export OMP_PROC_BIND=true
export OMP_PLACES=cores

cd ~/symplectic_mqed/src

mpirun -x LD_LIBRARY_PATH -np 1 python experiment/kpm_solution.py 1 --nthreads 24
