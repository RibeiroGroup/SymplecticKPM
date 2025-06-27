import copy
import numpy as np
import matplotlib.pyplot as plt
"""
Scripts for calculating the Hessian matrix from 
"""

def mean_field_frequency(
    molecule_frequency, cavity_frequency,
    volume, dipole, coupling_strength):

    assert isinstance(molecule_frequency, float)
    wF = molecule_frequency

    assert isinstance(cavity_frequency, float) or \
            (isinstance(cavity_frequency, np.ndarray) and len(cavity_frequency.shape) == 1)
    wk = cavity_frequency

    assert isinstance(dipole, float)
    mu = dipole 
    assert isinstance(volume, float)
    V = volume

    g = 2 * coupling_strength * mu * np.sqrt(wF / V)
    wF_ = np.sqrt(wF**2 + g**2)

    UP = np.sqrt(wF_**2 + wk**2 + np.sqrt(4 * g**2 * wk**2 + (wF_**2 - wk**2)**2))
    UP /= np.sqrt(2)

    LP = np.sqrt(wF_**2 + wk**2 - np.sqrt(4 * g**2 * wk**2 + (wF_**2 - wk**2)**2))
    LP /= np.sqrt(2)

    return UP, LP

def compute_hessian(
    molecule, field, 
    mode_function_val,
    coupling_strength, 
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
    g = coupling_strength
    _, moldata = molecule.get_dipole_active_data()
    # it is always better to output a organize dict than output tuple of miscellaneous stuff
    mu = moldata['dipole_moment']
    M = moldata['reduced_mass']
    omega = moldata['frequency']

    if verbose:
        print('{} molecules normal mode frequencies considered: with unique modes:'.format(len(omega)))
        print(set(CONST.convert_wavenumber_cm(omega)))

    try:
        assert mode_function_val.shape == (field.n_modes * 2, molecule.maximum_sites, 3)
    except:
        raise Exception('Expected shape {}, input shape {}'.format(
            (field.n_modes * 2, molecule.maximum_sites, 3),mode_function_val.shape)
            )

    # get values of mode function at sites that are occupied
    mode_function_val = mode_function_val[:,:len(molecule.occupations),:]
    # since each molecules may have more than one vibrational modes, the values of 
    # mode function need to be repeated
    # firstly, the number of normal modes at each sites need to be calculated
    repeat_sites = [np.sum(molecule.active_modes[occ]) for occ in molecule.occupations]
    # and then repeat
    mode_function_val = np.repeat(mode_function_val, repeat_sites, axis = 1)

    # confirm that box size of the MoleculeEnsemble object and the MultimodeOpticalCavity are the same
    assert molecule.box_dim[0] == field.box_dim[0]
    assert molecule.box_dim[1] == field.box_dim[1]
    assert molecule.box_dim[2] == field.box_dim[2]
    V = field.box_dim[0] * field.box_dim[1] * field.box_dim[2]

    # calculate number of degree of freedom (DoF)
    # each EM k-vector or mode contributes 2 DoF, 
    dof_k = field.n_modes * 2
    # while each normal mode contribute 1 DoF
    dof_F = mu.shape[0] 
    # Hessian dimension is 2 times the DoF
    N = (dof_k + dof_F)
    N2 = int(N * 2)
    Hess = np.zeros((N2,N2))

    ##################################
    ### CALCULATE HESSIAN DIAGONAL ###
    ##################################
    DqF , DpF = molecule.get_hessian_diag()
    Dqk , Dpk = field.get_hessian_diag()
    diagonal = np.hstack([DqF, Dqk, DpF, Dpk])
    assert len(diagonal) == N2
    np.fill_diagonal(Hess, diagonal)

    #########################################
    ### CALCULATE DIPOLE INTERACTION TERM ###
    #########################################
    M_omega = M * omega

    # mu_iF.F(R_F) * mu_jG.F*(R_G) + c.c. = 2 * Real[mu_iF.F(R_F) * mu_jG.F*(R_G)] 
    # (with . is dot product, * is multiply, and F* is c.c. of F)
    mu_dot_F = np.einsum('nj,knj->nk',mu,mode_function_val)
    mu_dot_Fs = np.einsum('nj,knj->nk',mu,np.conjugate(mode_function_val))

    if dipole_interaction == True:
        mu_dot_F2 = 2 * np.real(
            np.einsum('nk,mk->nm', mu_dot_F, mu_dot_Fs))

        # calculate sqrt(m_{iF}m_{jG} omega_{iF}omega_{jG})
        mmww = np.sqrt(np.einsum('n,m->nm',M_omega, M_omega))
        DSE = mmww * g**2 * mu_dot_F2 / V

        # the diagonal of DSE has an additional factor of 2 due to derivative of q^2
        np.fill_diagonal(DSE, 2 * np.diag(DSE))

    elif dipole_interaction == False:
        mu_dot_F2 = 2 * np.real(
            np.einsum('nk,nk->n', mu_dot_F, mu_dot_Fs))

        mmww = M_omega
        DSE = mmww * g**2 * mu_dot_F2 / V
        DSE = np.diag(2 * DSE)

    else:
        raise Exception('Expect argument for dipole_interaction to be boolean')

    ########################################
    ### CALCULATE THE Q_F - Q_k COUPLING ###
    ########################################
    # this block, denote by QQ, will have dimension dof_F x dof_K
    # thus is located in the upper triangle of the Hessian
    # while the transpose lie in the lower triangle

    omega_k = field.get_omega()
    omega_k = np.tile(omega_k[np.newaxis,:], (dof_F,1))
    coeff = g * np.tile(np.sqrt(M_omega)[:,np.newaxis], (1, dof_k)) / np.sqrt(V)

    QQ = 2 * omega_k * coeff * np.real(mu_dot_F)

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

    Hess[:dof_F, :dof_F] += DSE

    Hess[:dof_F, dof_F:dof_F + dof_k] = QQ
    Hess[dof_F:dof_F + dof_k, :dof_F] = QQ.T

    Hess[:dof_F, N+dof_F:] = QP
    Hess[N+dof_F:, :dof_F] = QP.T

    return Hess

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
    eigval, _ = np.linalg.eig(hessian)

    try: assert np.all(eigval > 0) 
    except AssertionError:
        raise Exception('The Hessian matrix is indefinite! Reduce the coupling strength and try!')

    #J = getJ(hessian)
    #JH = np.matmul(J,hessian)
    JH = getJH(hessian)
    omega, _ = np.linalg.eig(JH) 

    assert np.isclose(np.sum(np.real(omega)), 0) 
    omega = np.imag(omega)

    assert np.all(np.sort(omega[omega > 0]) == np.sort(-omega[omega < 0]))
    omega = omega[omega > 0]

    assert omega.shape[0] == int(hessian.shape[0] / 2)
    return omega

def compute_exact_polariton_frequency(
    molecule, field, 
    mode_function_val,
    coupling_strength, 
    dipole_interaction = False):

    hessian = compute_hessian(
        molecule, field, mode_function_val,
        coupling_strength, dipole_interaction)

    freq = exact_williamson(hessian)

    return freq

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



