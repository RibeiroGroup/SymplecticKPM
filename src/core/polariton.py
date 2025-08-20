import copy
import numpy as np
import matplotlib.pyplot as plt
"""
Scripts for calculating the Hessian matrix from 
"""

def get_coupling_strength(
        dipole, volume, mol_freq, dipole_scale = 1.0, vib_red_mass = None
        ):
    """
    Calculating the coupling strength (e.g. g-term) from molecular vibrational frequency
    dipole moment, and box volume
    Args:
    + dipole (float or np.ndarray): magnitude of dipole moment, preferably in atomic unit
    + volume (float): volume of the simulated box, preferably in atomic unit
    + mol_freq (float): molecular vibrational frequency
    + dipole_scale (float): scalar for dipole moment, calculated from the number of molecules
    Return
    float or np.array, depend on the input: coupling strength
    """
    assert isinstance(mol_freq, np.ndarray) or isinstance(mol_freq, float)
    assert isinstance(dipole, float) or (isinstance(dipole, np.ndarray) and len(dipole) == len(mol_freq))
    assert isinstance(dipole_scale, float)

    if vib_red_mass == None:
        vib_red_mass = 1
    else:
        if isinstance(mol_freq, np.ndarray):
            assert isinstance(vib_red_mass, np.ndarray) and len(vib_red_mass) == len(mol_freq)
        elif isinstance(mol_freq, float):
            assert isinstance(vib_red_mass, float)

    g = 2 * dipole_scale * dipole * np.sqrt(vib_red_mass * mol_freq / volume)
    return g

def analytical_mean_field(mol_freq, cav_freq, coupling_strength):
    """
    Mean field frequency calculated with exact formular for upper/lower polariton
    Input:
    + mol_freq (float): molecular vibrational frequency
    + cav_freq (np.ndarray or float): cavity frequency
    + coupling_strength (float): coupling strength calculated from get_coupling_strength function
    Return:
    + np.ndarray or float: mean field polariton frequencies
    """

    assert isinstance(mol_freq, float)
    wF = mol_freq

    assert isinstance(cav_freq, float) or \
            (isinstance(cav_freq, np.ndarray) and len(cav_freq.shape) == 1)
    wk = cav_freq

    assert isinstance(coupling_strength, float)
    g = coupling_strength

    wF_ = np.sqrt(wF**2 + g**2)

    UP = np.sqrt(wF_**2 + wk**2 + np.sqrt(4 * g**2 * wk**2 + (wF_**2 - wk**2)**2))
    UP /= np.sqrt(2)

    LP = np.sqrt(wF_**2 + wk**2 - np.sqrt(4 * g**2 * wk**2 + (wF_**2 - wk**2)**2))
    LP /= np.sqrt(2)

    return UP, LP

def numerical_mean_field(
    mol_freq, cav_freq, coupling_strength
    ):
    """
    calculating the mean field frequency using numerical scheme based on Williamson theorem,
    e.g. constructing the Hessian matrix H, and diagonalized J.H to find polariton frequencies
    for each cavity frequency
    Input:
    + mol_freq (np.ndarray): array of molecular vibrational frequencies
    + cav_freq (np.ndarray): array of cavity frequency
    + vib_red_mass (np.ndarray): array of vibrational reduced mass
    + coupling_strength (np.ndarray): array of coupling strength. The order of this array
        is assumed to match mol_freq, and vib_red_mass
    """

    assert isinstance(mol_freq, np.ndarray)
    assert isinstance(cav_freq, np.ndarray)
    assert isinstance(coupling_strength, np.ndarray) \
            and len(coupling_strength) == len(mol_freq)

    wF = mol_freq
    g = coupling_strength

    N = 1 + len(mol_freq)
    
    pol_freq_array = []

    for wk in cav_freq:
        Hessian = np.zeros( (N, N) )

        diag = np.concatenate([wF**2 + g**2, np.array([wk**2])])

        np.fill_diagonal(Hessian, diag)

        mol_block = np.einsum('i,j->ij',g,g) / 2

        np.fill_diagonal(mol_block, np.zeros(N))

        Hessian[:len(mol_freq), :len(mol_freq)] += mol_block
        
        qqcoup = g * wk

        Hessian[:len(mol_freq), -1] = qqcoup
        Hessian[-1, :len(mol_freq)] = qqcoup

        pol_freq, _ = np.linalg.eig(Hessian)
        assert np.all(pol_freq > 0)

        pol_freq_array.append(np.sqrt(pol_freq))

    return np.array(pol_freq_array)

def compute_hessian(
    molecules, field, coupling_strength, 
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
    g = coupling_strength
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
    # assert molecules.box_dim[0] == field.box_dim[0]
    # assert molecules.box_dim[1] == field.box_dim[1]
    # assert molecules.box_dim[2] == field.box_dim[2]
    # revision: the volume of the field and the box need not to be the same
    V = field.box_dim[0] * field.box_dim[1] * field.box_dim[2]

    # calculate number of degree of freedom (DoF)
    # each EM k-vector or mode contributes 2 DoF, 
    N_em = F_kte.shape[0] + F_ktm.shape[0]
    # while each normal mode contribute 1 DoF
    N_vib = frequency.shape[0] 
    # Hessian dimension is 2 times the DoF
    N = (N_em + N_vib)
    N2 = int(N * 2)
    Hess = np.zeros((N2,N2))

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
    np.fill_diagonal(Hess, diagonal)

    #########################################
    ### CALCULATE DIPOLE INTERACTION TERM ###
    #########################################
    M_omega = reduced_mass * frequency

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

    Hess[:N_vib, :N_vib] += DSE

    Hess[:N_vib, N_vib:N_vib + N_em] = QQ
    Hess[N_vib:N_vib + N_em, :N_vib] = QQ.T

    Hess[:N_vib, N+N_vib:] = QP
    Hess[N+N_vib:, :N_vib] = QP.T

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

    np.linalg.cholesky(hessian)

    """
    # assert that the hessian is positive by calculating eignevalues of hessian
    eigval, _ = np.linalg.eig(hessian)

    try: assert np.all(eigval > 0) 
    except AssertionError:
        raise Exception('The Hessian matrix is indefinite! Reduce the coupling strength and try!')
    """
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



