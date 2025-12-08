import copy
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import sqrtm, block_diag, polar, schur,\
    inv as invm, eig
"""
Scripts for calculating the Hessian matrix from 
"""

@dataclass
class VibCouplHessian:
    N_em      : int
    N_vib     : int
    diagonal  : np.ndarray
    dse_block : np.ndarray
    pq_block  : np.ndarray
    qq_block  : np.ndarray

    def __call__(self, omit_dse = False):

        n = self.N_em + self.N_vib
        Hess = np.zeros((2 * n, 2 * n))

        np.fill_diagonal(Hess, self.diagonal)

        if not omit_dse:
            Hess[: self.N_vib, : self.N_vib] += self.dse_block

        Hess[: self.N_vib, self.N_vib : self.N_vib + self.N_em] = self.qq_block
        Hess[self.N_vib : self.N_vib + self.N_em, : self.N_vib] = self.qq_block.T

        Hess[: self.N_vib, n + self.N_vib : ] = self.pq_block
        Hess[n + self.N_vib : , : self.N_vib] = self.pq_block.T

        return Hess

    def half_size(self):
        return self.N_em + self.N_vib

def compute_hessian(
    molecules, field, dipole_scalar, 
    mode_function_val = None,
    dipole_interaction = False,
    verbose = False
    ):
    """
    Construct the Hessian matrix from the molecule and field.
    The Hessian matrix has the property as follows:
    - Is a 2N x 2N matrix with N = # molecules * # of modes per molecules + 2 # wavevectors
    - First N indices are positions, while last N indices are momentum
    - 
    Args:
    + molecule (MoleculeEnsemble object): 
    + field (MultimodeOpticalCavity object)
    + mode_function_val (np.array): result of the calculation of 
        field mode_function on the molecules' sites. This args is 
        required since the mode_function_val can be re-used during 
        the calculation. To obtained, simply use mode_function_eval
        method of MultimodeOpticalCavity object on the molecule
    + coupling_strength (float): additional coupling strength to be
        apply on the model. Use 1 if not dersired.
    + verbose (bool): print stuff for debugging
    """

    # read dipole active data from molecule object
    g = dipole_scalar
    # retrieve data from the MoleculeEnsemble instance
    dipole_moment = molecules.get_all_sites_active_modes_property('dipole_moment')
    reduced_mass = molecules.get_all_sites_active_modes_property('reduced_mass')
    frequency = molecules.get_all_sites_active_modes_property('frequency')

    if mode_function_val is None:
        mode_function_val = field.eval_mode_function(molecules.sites) 

    F_kte, F_ktm = mode_function_val

    # since each molecules may have more than one vibrational modes, the values of 
    # mode function need to be repeated
    F_kte = np.repeat(F_kte, molecules.num_active_modes_per_site, axis = 1)
    F_ktm = np.repeat(F_ktm, molecules.num_active_modes_per_site, axis = 1)
    F_k = np.vstack([F_kte, F_ktm])

    # confirm that box size of the MoleculeEnsemble object and the MultimodeOpticalCavity are the same
    assert molecules.box_dim[0] == field.box_dim[0]
    assert molecules.box_dim[1] == field.box_dim[1]
    assert molecules.box_dim[2] == field.box_dim[2]
    # revision: the volume of the field and the box need not to be the same (??)
    V = field.V

    # calculate number of degree of freedom (DoF)
    # each EM k-vector or mode contributes 2 DoF, 
    N_em = F_kte.shape[0] + F_ktm.shape[0]
    # while each normal mode contribute 1 DoF
    N_vib = frequency.shape[0] 
    # Hessian dimension is 2 times the DoF
    N = (N_em + N_vib)
    N2 = int(N * 2)

    #Hess = np.zeros((N2,N2))

    #################################################################
    ### CALCULATE HESSIAN DIAGONAL & SELF-DIPOLE INTERACTION TERM ###
    #################################################################
    diagonal = np.hstack([
        reduced_mass * frequency**2,
        np.tile(field.omega,2)**2,
        1 / reduced_mass,
        np.ones(N_em)
        ])
    assert len(diagonal) == N2

    #np.fill_diagonal(Hess, diagonal)

    #########################################
    ### CALCULATE DIPOLE INTERACTION TERM ###
    #########################################

    # np.fill_diagonal(Hess, diagonal)

    # factor of 4\pi come from the atomic unit where \epsilon0 = 1/ (4\pi)
    M_omega = 4 * np.pi * reduced_mass * frequency

    # mu_iF.F(R_F) * mu_jG.F*(R_G) + c.c. = 2 * Real[mu_iF.F(R_F) * mu_jG.F*(R_G)] 
    # (with . is dot product, * is multiply, and F* is c.c. of F)
    mu_dot_F = np.einsum('nj,knj->nk',dipole_moment,F_k)
    mu_dot_Fs = np.einsum('nj,knj->nk',dipole_moment,np.conjugate(F_k))

    if dipole_interaction == True:
        mu_dot_F2 = 2 * np.real(
            np.einsum('nk,mk->nm', mu_dot_F, mu_dot_Fs))

        # calculate sqrt(m_{iF}m_{jG} omega_{iF}omega_{jG})
        mmww = np.sqrt(np.einsum('n,m->nm',M_omega, M_omega))
        DSE = mmww * g**2 * mu_dot_F2 / V

        # the diagonal of DSE has an additional factor of 2 due to derivative of q^2
        np.fill_diagonal(DSE, 2 * np.diag(DSE))

    #Hess[:N_vib, :N_vib] += DSE

    #Hess[:N_vib, N_vib:N_vib + N_em] = QQ
    #Hess[N_vib:N_vib + N_em, :N_vib] = QQ.T

    #Hess[:N_vib, N+N_vib:] = QP
    #Hess[N+N_vib:, :N_vib] = QP.T

    elif dipole_interaction == False:
        mu_dot_F2 = 2 * np.real(
            np.einsum('nk,nk->n', mu_dot_F, mu_dot_Fs))

        mmww = M_omega
        DSE = mmww * g**2 * mu_dot_F2 / V
        DSE = np.diag(2 * DSE)

    else:
        raise Exception('Expect argument for dipole_interaction to be a boolean')

    ########################################
    ### CALCULATE THE Q_F - Q_k COUPLING ###
    ########################################
    # this block, denote by QQ, will have dimension dof_F x dof_K
    # thus is located in the upper triangle of the Hessian
    # while the transpose lie in the lower triangle

    omega_k = np.tile(field.omega, 2)
    omega_k = np.tile(omega_k[np.newaxis,:], (N_vib,1))
    coeff = g * np.tile(np.sqrt(M_omega)[:,np.newaxis], (1, N_em)) / np.sqrt(V)

    QQ = 2 * omega_k * coeff * np.real(mu_dot_F)

    #Hess[:N_vib, :N_vib] += DSE

    #Hess[:N_vib, N_vib:N_vib + N_em] = QQ
    #Hess[N_vib:N_vib + N_em, :N_vib] = QQ.T

    #Hess[:N_vib, N+N_vib:] = QP
    #Hess[N+N_vib:, :N_vib] = QP.T

    ########################################
    ### CALCULATE THE Q_F - P_k COUPLING ###
    ########################################
    # this block, denote by QP, will have dimension dof_F x dof_K
    # thus is located in the upper triangle of the Hessian
    # while the transpose lie in the lower triangle

    QP = - 2 * coeff * np.imag(mu_dot_F)

    ##################################
    ### ASEMBLE THE HESSIAN MATRIX ###
    ##################################

    #Hess[:N_vib, :N_vib] += DSE

    #Hess[:N_vib, N_vib:N_vib + N_em] = QQ
    #Hess[N_vib:N_vib + N_em, :N_vib] = QQ.T

    #Hess[:N_vib, N+N_vib:] = QP
    #Hess[N+N_vib:, :N_vib] = QP.T

    return VibCouplHessian(
            N_em = N_em, N_vib = N_vib,
            diagonal = diagonal,
            dse_block = DSE,
            pq_block = QP,
            qq_block = QQ
            )

def getJ(hessian):
    """
    Get the J matrix which is:
    | 0  I|
    |-I  0|
    Args:
    + hessian (np.array): hessian matrix, though, only the shape of
        the matrix is used
    Returns:
    + J (np.array): with the same shape as the Hessian
    """

    assert len(hessian.shape)==2 and hessian.shape[0]==hessian.shape[1]
    assert hessian.shape[0] % 2 == 0

    N = int(hessian.shape[0] / 2)

    J = np.zeros((2 * N, 2 * N))
    J[0:N, N:] = np.eye(N)
    J[N:, 0:N] = -np.eye(N)

    return J

def getJH(hessian):
    n = int(hessian.shape[0] / 2)

    JH_ = np.zeros(hessian.shape)
    JH_[:n,:n] =  hessian[n:,:n] #
    JH_[n:,n:] = -hessian[:n,n:] #
    JH_[n:,:n] = -hessian[:n,:n]
    JH_[:n,n:] =  hessian[n:,n:]

    return JH_

def exact_williamson(hessian):
    """
    Using Williamson theorem on the Hessian matrix.
    Args:
    + hessian (np.array):
    Returns: 
    + omega (np.array): normal modes frequnecies, expected
        the array to be half the size of the hessian matrix
    """

    # assert that the hessian is positive by cholesky decomposition
    np.linalg.cholesky(hessian)

    JH = getJH(hessian)
    omega, _ = np.linalg.eig(JH) 

    assert np.isclose(np.sum(np.real(omega)), 0) 
    omega = np.imag(omega)

    assert np.all(np.sort(omega[omega > 0]) == np.sort(-omega[omega < 0]))

    Lambda = deepcopy(abs(omega))

    omega = omega[omega > 0]

    assert omega.shape[0] == int(hessian.shape[0] / 2)

    return omega

def xxpp_to_xpxp(S):
    """Permutes the entries of the input from xxpp ordering to xpxp ordering.

    Args:
        S (array): input even dimensional square matrix or array

    Returns:
        (array): permuted matrix or array
    """
    shape = S.shape
    n = shape[0]

    if n % 2 != 0:
        raise ValueError("The input array is not even-dimensional")

    n = n // 2
    ind = np.arange(2 * n).reshape(2, -1).T.flatten()

    if len(shape) == 2:
        if shape[0] != shape[1]:
            raise ValueError("The input matrix is not square")
        return S[:, ind][ind]

    return S[ind]

def xpxp_to_xxpp(S):
    """Permutes the entries of the input from xpxp ordering to xxpp ordering.

    Args:
        S (array): input even dimensional square matrix or vector

    Returns:
        (array): permuted matrix or vector
    """
    shape = S.shape
    n = shape[0]

    if n % 2 != 0:
        raise ValueError("The input array is not even-dimensional")

    n = n // 2
    ind = np.arange(2 * n).reshape(-1, 2).T.flatten()

    if len(shape) == 2:
        if shape[0] != shape[1]:
            raise ValueError("The input matrix is not square")
        return S[:, ind][ind]

    return S[ind]

def full_williamson(hessian):
    """
    Calculating the symplectic eigenvalues and the symplectic matrix via Williamson theorem.
    Adapted from: 
        https://strawberryfields.readthedocs.io/en/stable/_modules/strawberryfields/decompositions.html#williamson
    Also see this link for implementation using Schur decomposition:
       https://math.stackexchange.com/questions/1171842/how-do-i-construct-the-symplectic-matrix-in-williamsons-theorem/2682630#2682630 

    Args:
        + hessian (np.ndarray):
    Return:
        + diagonal matrix D and symplectic matrix S such that:
            S @ D @ S.T = hessian
    """

    # utilizing cholesky decomposition to assert that the Hessian is positive-definite
    np.linalg.cholesky(hessian)

    (n, m) = hessian.shape
    n = n // 2

    # calculating H^{-1/2}
    Mm12 = sqrtm(np.linalg.inv(hessian)).real

    # calculating H^{-1/2} J H^{-1/2}
    r1 = Mm12 @ getJH(Mm12)

    s1, K = schur(r1)

    X = np.array([[0, 1], [1, 0]])
    I = np.identity(2)
    seq = []

    # In what follows they construct a permutation matrix p  so that the Schur matrix has
    # only positive elements above the diagonal
    for i in range(n):
        if s1[2 * i, 2 * i + 1] > 0:
            seq.append(I)
        else:
            seq.append(X)

    p = block_diag(*seq)
    Kt = K @ p
    s1t = p @ s1 @ p

    # Also the Schur matrix uses the x_1,p_1, ..., x_n,p_n  ordering thus they use rotmat to
    # go to the ordering x_1, ..., x_n, p_1, ... , p_n
    dd = xpxp_to_xxpp(s1t)
    perm_indices = xpxp_to_xxpp(np.arange(2 * n))

    Ktt = Kt[:, perm_indices]
    Db = np.diag([1 / dd[i, i + n] for i in range(n)] + [1 / dd[i, i + n] for i in range(n)])
    S = Mm12 @ Ktt @ sqrtm(Db)

    return Db, invm(S).T

def getWZ(hessian):
    """
    Get WZ matrix such that 
        X = WZ @ zeta
    given that X is the vector of operator [xi,..., pi,...] for position and momentum 
    operator xi, pi of particle i; 
    zeta is the vector of operator [ai,...,aTi,...] for annihilation and creation 
    operator ai, aTi of particle i; 
    """
    if isinstance(hessian, VibCouplHessian):
        n = hessian.half_size()
        mw = hessian.diagonal[:n]
    elif isinstance(hessian, np.ndarray):
        n = hessian.shape[0] // 2
        mw = np.diag(hessian)[:n]
    
    WZ = np.zeros((n * 2, n * 2), dtype = np.complex128)

    x_coeff = np.array(np.sqrt(1 / (2 * mw)), dtype = np.complex128)
    p_coeff = 1j * np.array(np.sqrt(mw / 2), dtype = np.complex128)
    
    for i in range(n):
        WZ[i,i] = x_coeff[i]
        WZ[i,i + n] = x_coeff[i]

        WZ[n + i,i] = - p_coeff[i]
        WZ[n + i,i+n] = p_coeff[i]

    return WZ / np.sqrt(2)

def get_mode_content(hessian, S):

    WZ = getWZ(hessian)

    N = S.shape[0] // 2
    
    part = S.T @ WZ
    part = part[:N,:] + 1j * part[N:,:]
    part = part * np.conjugate(part)
    part = part[:,:N] - part[:,N:]
    
    return part

if __name__ == '__main__':
    import argparse
    import molecule as MOL
    import electromagnetic as EM
    import constant as CONST

    parser = argparse.ArgumentParser()
    parser.add_argument('gaussian_path', type = str)
    parser.add_argument('--mol_name','-n', type = str, default = 'A')
    parser.add_argument(
        '--N', '-N', default = 100, type = int
        )
    parser.add_argument('--cavity_freq', '-c', type = float)
    parser.add_argument('--mol_freq', '-m', type = float)
    parser.add_argument(
        '--figure_name', '-f', type = str,
        default = 'test'
        )

    args = parser.parse_args()

    ### TEMPERATURE AND SIMULATION BOX DIMENSIONS ###
    # cavity_freq = 2600 if coupling @ 3111
    Lz = np.pi / (CONST.convert_wavenumber(args.cavity_freq) / CONST.c)
    Lx = 5e6
    Ly = 5e6
    V = Lz * Lx * Ly

    ### DEFINE COMPOSITIONS OF THE SYSTEM ###
    N0 = args.N
    compositions = {args.mol_name: args.N}
    gaussian_path_dict = {
        args.mol_name: args.gaussian_path
    }
    ### DEFINE DIPOLE ACTIVE SPECIES AND MODES ###
    molecule = MOL.MoleculeEnsemble(
        compositions = compositions, Lx=Lx, Ly=Ly, Lz=Lz, 
        active_frequency = [args.mol_freq], dipole_threshold = 10, frequency_span = 2,
        gaussian_output_path = gaussian_path_dict, maximum_sites = N0
    )
    print('Active molecular vibrational modes:', 
        CONST.convert_wavenumber_cm(molecule.get_modes(args.mol_name,'active')))

    ### DEFINE CAVITY ###
    n_kvec = int(args.N * len(molecule.get_modes(args.mol_name, 'active')) / 2 )
    cavity = EM.MultimodeOpticalCavity(
        Lx=Lx, Ly=Ly, Lz=Lz, k_vector_int = np.array([[i,0,1] for i in range(n_kvec)])
    )

    # evaluate the mode function  
    FR = cavity.eval_mode_function(molecule)
    omega = compute_exact_polariton_frequency(
        molecule=molecule,field=cavity,
        mode_function_val = FR,
        coupling_strength = 1e-1 / np.sqrt(molecule.get_molar()),
        dipole_interaction = False
        )

    fig,ax = plt.subplots()

    omega_ = np.sort(CONST.convert_wavenumber_cm(omega))
    n = int(len(omega_) / 2)

    ax.plot(np.arange(n), omega_[:n])
    ax.plot(np.arange(n), omega_[n:])

    field_omega = CONST.convert_wavenumber_cm(cavity.get_omega())
    ax.plot(np.arange(n), field_omega[:n], linestyle = 'dashdot')

    ax.hlines(molecule.get_modes(args.mol_name,vib_type = 'active',raw_data = True), 0, n, 
        linestyle = 'dotted', color = 'black')

    ax.set_xlabel('Eigenvalues indices')
    ax.set_ylabel('Frequencies (1/cm)')

    fig.savefig('figure_avoided_crossing/'+args.figure_name+'.jpeg',dpi = 600)



