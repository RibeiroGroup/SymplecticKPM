import pickle
import numpy as np

import core.kpm2 as KPM
import core.phonon_coupling as POL
import core.nufft

from mpi4py import MPI

with open('pickle_jar/hessian_operator.pkl','rb') as handle:
    hessian_operator = pickle.load(handle)

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

seed_local = 1 + rank

rng = np.random.default_rng(seed_local)
stocvec = rng.normal(size = (16, hessian_operator.N1 * 4))

w = hessian_operator.vecdot(stocvec)
