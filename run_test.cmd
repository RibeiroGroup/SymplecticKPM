#!/bin/ksh
# @ initialdir = /fire/ribeiro/tngu464
# @ requirements = (Arch == "R6000") && (OpSys == "AIX61")
# @ class = fire56p
# @ notify_user = tngu464@emory.edu
# @ group = ribeiro
# @ error = test_log2
# @ environment = OMP_NUM_THREADS=56;OMP_PROC_BIND=true;OMP_PLACES=cores
# @ queue
#

source ../../../../firechk/ribeiro/tngu464/miniconda3/bin/activate
conda activate polariton_mm

export OMP_NUM_THREADS=56
export OMP_PROC_BIND=true
export OMP_PLACES=cores

cd src

python test_hessian.py -n 1000

