import numpy as np
import multimode_matrix as mm
import parameters as par
import symplectic as sp
import get_mu as dp

def get_modes(epsilon,mz,lc,wm_r,wm_p,amp_r,amp_p,kx,ky,nx,ny,ax,ay,z, n_p):
    '''
    Get mode frequencies
    epsilon: dielectric constant.
    mz: maximum quantum number of photon mode in z direction.
    lc: cavity length in z direction. 
    wm: molecular mode frequency.
    mu: molecular dipole moment. 
    kx: maximum quantum number in x direction. 
    ky: maximum quantum number in y direction.
    nx: number of molecules in x direction for a single line parallel to y axis.
    ny: number of molecules in y direction for a single line parallel to x axis.
    ax: distance between molecules in x direction.
    ay: distance between molecules in y direction.
    z: position of molecules in z direction. Fixed.
    n_molecules: number of molecules that is able to strongly coupled.

    '''
    paramters = par.get_parameters(epsilon,mz,lc,wm_r,wm_p,amp_r,amp_p,kx,ky,nx,ny,ax,ay,z, n_p)
    mat = mm.get_LM_matrix(paramters)
    J = sp.get_symplectic(len(mat))

    M = np.matmul(J,mat) * 1j
    modes = abs(np.real(np.linalg.eigvals(M)))
    

    return modes,mat