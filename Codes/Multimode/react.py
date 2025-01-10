import numpy as np
import model as md
import thermo_functions as tf
import parameters as par

def react(epsilon,mz,lc,wm_r,wm_p,amp_r,amp_p,kx,ky,nx,ny,ax,ay,z, n_p,t, num_run):
    '''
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
    n_molecules: the maximum number of molecules that is able to strongly coupled.
    t: Temperature.
    num_run
    '''
    free_energy = []
    for k in range(n_p):
        fe = 0
        for i in range(num_run):
            eig = md.get_modes(epsilon,mz,lc,wm_r,wm_p,amp_r,amp_p,kx,ky,nx,ny,ax,ay,z, k)[0]
            photon = par.get_parameters(epsilon,mz,lc,wm_r,wm_p,amp_r,amp_p,kx,ky,nx,ny,ax,ay,z, k)[1]
            f_total = 0
            f_photon = 0
            for i in range(len(photon)):
                if photon[i][0] != 0:
                    f_photon = f_photon + tf.free_energy(1,0,np.sqrt(photon[i][0]),t) + tf.free_energy(1,0,np.sqrt(photon[i][1]),t)
                else:
                    f_photon = f_photon  + tf.free_energy(1,0,np.sqrt(photon[i][1]),t)
                
            for j in range(len(eig)):
                f_total = f_total + tf.free_energy(1,0,eig[j],t) 
            fe = fe + f_total/2 - f_photon
        free_energy.append(fe/num_run)

    return np.real(free_energy)