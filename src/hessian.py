import copy
import numpy as np
import matplotlib.pyplot as plt

def get(
    molecule, field, mode_function_val,
    coupling_strength
    ):
    """
    Get the Hessian matrix from the molecule and field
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
    """

    # read dipole active data from molecule object
    g = coupling_strength
    _, moldata = molecule.get_dipole_active_data()
    # it is always better to output a organize dict than 
    # output multiple/ tuple of multiple stuff
    mu = moldata['dipole_moment']
    M = moldata['reduced_mass']
    omega = moldata['frequency']

    try:
        assert mode_function_val.shape == (field.n_modes * 2, molecule.maximum_sites, 3)
    except:
        raise Exception('Expected shape {}, input shape {}'.format(
            (field.n_modes * 2, molecule.maximum_sites, 3),mode_function_val.shape)
            )

    mode_function_val = mode_function_val[:,:len(molecule.occupations),:]
    repeat_sites = [np.sum(molecule.active_modes[occ]) for occ in molecule.occupations]
    mode_function_val = np.repeat(mode_function_val, repeat_sites, axis = 1)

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
    # calculate sqrt(m_{iF}m_{jG} omega_{iF}omega_{jG})
    mmww = np.sqrt(np.einsum('n,m->nm',M_omega, M_omega))

    # mu_iF.F(R_F) * mu_jG.F*(R_G) + c.c. = 2 * Real[mu_iF.F(R_F) * mu_jG.F*(R_G)] 
    # (with . is dot product, * is multiply, and F* is c.c. of F)
    mu_dot_F = np.einsum('nj,knj->nk',mu,mode_function_val)
    mu_dot_Fs = np.einsum('nj,knj->nk',mu,np.conjugate(mode_function_val))
    mu_dot_F2 = 2 * np.real(
        np.einsum('nk,mk->nm', mu_dot_F, mu_dot_Fs))

    DSE = mmww * g**2 * mu_dot_F2 / V

    # the diagonal of DSE has an additional factor of 2 due to derivative of q^2
    np.fill_diagonal(DSE, 2 * np.diag(DSE))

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

    assert len(hessian.shape)==2 and hessian.shape[0]==hessian.shape[1]
    assert hessian.shape[0] % 2 == 0

    N = int(hessian.shape[0] / 2)

    J = np.zeros((2 * N, 2 * N))
    J[0:N, N:] = np.eye(N)
    J[N:, 0:N] = -np.eye(N)

    return J

def exact_williamson(hessian):
    eigval, _ = np.linalg.eig(hessian)

    try: assert np.all(eigval > 0) 
    except AssertionError:
        raise Exception('The Hessian matrix is indefinite! Reduce the coupling strength and try!')

    J = getJ(hessian)
    JH = np.matmul(J,hessian)
    omega, _ = np.linalg.eig(JH) 

    assert np.isclose(np.sum(np.real(omega)), 0) 
    omega = np.imag(omega)

    assert np.all(np.sort(omega[omega > 0]) == np.sort(-omega[omega < 0]))
    omega = omega[omega > 0]

    return omega

if __name__ == '__main__':
    import molecule as MOL
    import electromagnetic as EM
    import constant as CONST

    ### TEMPERATURE AND SIMULATION BOX DIMENSIONS ###
    cavity_freq = 2600 #1578.4198 #3100 #2596
    Lz = np.pi / (CONST.convert_wavenumber(cavity_freq) / CONST.c)
    Lx = 12e6 #Lz
    Ly = 12e6 #10e6
    V = Lz * Lx * Ly
    T = 120

    ### DEFINE COMPOSITIONS OF THE SYSTEM ###
    N0 = 200
    x = 0
    compositions = {'B':N0 - x, 'I':N0 - x, 'BI':x}
    gaussian_path_dict = {
        'B': 'gaussian_output/benzenef.out',
        'I': 'gaussian_output/iodine.out',
        'BI': 'gaussian_output/bzcomplexf.out',

    }
    ### DEFINE DIPOLE ACTIVE SPECIES AND MODES ###
    nm_active_freq = 3103 #1578.4198 #3103
    modef = MOL.active_mode_identifier_generator(
        active_freq = [nm_active_freq], mu_threshold = 10, freq_threshold = 2  
    )

    molecule = MOL.MoleculeEnsemble(
        compositions = compositions, T=T, Lx=Lx, Ly=Ly, Lz=Lz, 
        active_mode_identifier = modef,
        gaussian_output_path = gaussian_path_dict, maximum_sites = N0
    )

    cavity = EM.MultimodeOpticalCavity(
        Lx=Lx, Ly=Ly, Lz=Lz, k_vector_int = np.array([[i,0,1] for i in range(200)])
    )

    FR = cavity.eval_mode_function(molecule)
    hessian = get(
        molecule=molecule,field=cavity,
        mode_function_val = FR,
        coupling_strength = 1e-1 / np.sqrt(molecule.get_molar())
        )

    omega = exact_williamson(hessian)

    fig,ax = plt.subplots()

    omega_ = np.sort(CONST.convert_wavenumber_cm(omega))
    n = int(len(omega_) / 2)

    ax.plot(np.arange(n), omega_[:n])
    ax.plot(np.arange(n), omega_[n:])

    field_omega = CONST.convert_wavenumber_cm(cavity.get_omega())
    ax.plot(np.arange(n), field_omega[:n], linestyle = 'dashdot')

    ax.hlines(molecule.get_modes('B',True,True), 0, n, 
        linestyle = 'dotted', color = 'black')

    fig.savefig('figure_avoided_crossing/test.jpeg',dpi = 600)

    from toolbox.partition_function import betaAvib
    betaApol = betaAvib(omega, T)
    betaAbare = betaAvib(cavity.get_omega(), T) + betaAvib(molecule.get_modes('B',True), T) * N0

    print(betaApol)
    print(betaApol - betaAbare)



