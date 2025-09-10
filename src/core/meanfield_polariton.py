import numpy as np

def get_mean_field_coefficient(k_vector, cav_omega):

    re_kte = np.ones(len(cav_omega)) * (2**3/np.pi**3)
    im_kte = np.ones(len(cav_omega)) * (2**3/np.pi**3)
    #im_kte = np.zeros(len(cav_omega))

    re_ktm = np.ones(len(cav_omega)) * (2**3/np.pi**3)
    im_ktm = np.ones(len(cav_omega)) * (2**3/np.pi**3)
    #re_ktm = []
    #im_ktm = []
    """
    for k in k_vector:
        kval = np.linalg.norm(k)
        q = np.linalg.norm(k[:2])
        
        re_ktm.append((2**3/np.pi**3) * (q/kval))
        im_ktm.append((2**3/np.pi**3) * (k[-1]/kval))
    """

    return (re_kte, im_kte, np.array(re_ktm), np.array(im_ktm))

def mean_field_coefficient(
    cavity, rotation_matrix_sampler, 
    Lx = None, Ly = None, Lz = None, N = 1000
    ):
    """
    Approximating the mean field coefficient by Monte Carlo evaluation of 
    e \cdot f_{k\lambda} (R) at N random position and randomly oriented unit vector
    Args:
    + cavity (MultimodeOpticalCavity): cavity
    + rotation_matrix_sampler (python function): function to generate random rotation matrix
        can be found in molecule.py >> sample_rotation_matrix_householder
    + N (int): number of point to be calculate.
    Return:
    + tuple of (mean_real_mu_fte, mean_imag_mu_fte, mean_real_mu_ftm, mean_imag_mu_ftm):
        mean_real_mu_fte: mean of absolute of real value of e \cdot f_{kTE}(R)
        mean_imag_mu_fte: mean of absolute of image value of e \cdot f_{kTE}(R)
        mean_real_mu_ftm: mean of absolute of real value of e \cdot f_{kTM}(R)
        mean_imag_mu_ftm: mean of absolute of image value of e \cdot f_{kTM}(R)
    each is an array of shape (k) with k is the number of wavevector in the cavity object
    """
    Lx = cavity.box_dim[0] if Lx is None else Lx
    Ly = cavity.box_dim[1] if Ly is None else Ly
    Lz = cavity.box_dim[2] if Lz is None else Lz

    mc_position = np.hstack([
        np.random.uniform(low=0,high=Lx,size=(N,1)),
        np.random.uniform(low=0,high=Ly,size=(N,1)),
        np.random.uniform(low=0,high=Lz,size=(N,1)),
    ])

    rotation_matrix = rotation_matrix_sampler(N)

    mc_orientation = np.einsum('nij,j->ni',rotation_matrix,np.array([1,0,0]))

    f_te, f_tm = cavity.eval_mode_function(mc_position)

    mu_fte = np.einsum('kni,ni->kn',f_te,mc_orientation)

    mean_real_mu_fte = np.mean(np.abs(np.real(mu_fte)),axis = 1)
    mean_imag_mu_fte = np.mean(np.abs(np.imag(mu_fte)),axis = 1)

    mu_ftm = np.einsum('kni,ni->kn',f_tm,mc_orientation)

    mean_real_mu_ftm = np.mean(np.abs(np.real(mu_ftm)),axis = 1)
    mean_imag_mu_ftm = np.mean(np.abs(np.imag(mu_ftm)),axis = 1)

    return mean_real_mu_fte, mean_imag_mu_fte, mean_real_mu_ftm, mean_imag_mu_ftm

def get_coupling_strength(
        mol_freq, dipole, volume, vib_red_mass = None, dipole_multiplier = 1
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
    assert isinstance(dipole_multiplier, float)

    if vib_red_mass is None:
        vib_red_mass = 1
    else:
        if isinstance(mol_freq, np.ndarray):
            assert isinstance(vib_red_mass, np.ndarray) and len(vib_red_mass) == len(mol_freq)
        elif isinstance(mol_freq, float):
            assert isinstance(vib_red_mass, float)

    g = dipole_multiplier * dipole * np.sqrt(vib_red_mass * mol_freq / volume)
    return g

def numerical_mean_field(
    molecules, cavity, dipole_multiplier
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

    dipole_moment = np.sqrt(np.hstack(
        [molecules.get_property(spec,'dipole_strength',True) for spec in molecules.active_species]
    ))

    wF = np.sqrt(np.hstack(
        [molecules.get_property(spec,'frequency',True) for spec in molecules.active_species]
    ))

    red_mass = np.sqrt(np.hstack(
        [molecules.get_property(spec,'reduced_mass',True) for spec in molecules.active_species]
    ))

    g = get_coupling_strength(
        wF, dipole_moment, volume = cavity.V, 
        vib_red_mass = red_mass, dipole_multiplier = dipole_multiplier)

    N = 1 + len(wF)
    
    pol_freq_array = []
    bare_freq_array = []

    for wk in cavity.omega:
        Hessian = np.zeros( (N, N) )

        diag = np.concatenate([
            red_mass * wF**2 + 4 * g**2, 
            np.array([wk**2])
            ])

        np.fill_diagonal(Hessian, diag)

        mol_block = 2 * np.einsum('i,j->ij',g,g)

        np.fill_diagonal(mol_block, np.zeros(N))

        Hessian[:len(wF), :len(wF)] += mol_block
        
        qqcoup = 2 * g * wk

        Hessian[:len(wF), -1] = qqcoup
        Hessian[-1, :len(wF)] = qqcoup

        pol_freq, _ = np.linalg.eig(Hessian)
        assert np.all(pol_freq > 0)

        pol_freq_array.append(np.sqrt(pol_freq))
        bare_freq_array.append(np.hstack([wF, wk]))

    return np.array(bare_freq_array), np.array(pol_freq_array)

def full_mean_field(
    molecules, cavity_frequency, dipole_multiplier, 
    mean_field_coefficient, dipole_interaction = False,
    verbose = False
    ):
    """
    Solving for mean field polariton by constructing Hessian and applying Williamsom's theorem
    The difference is that 
    """

    ### Molecular data ###
    omega_m = np.hstack(
        [molecules.get_property(spec,'frequency',True) for spec in molecules.active_species]
        )

    dipole_moment = np.sqrt(np.hstack(
        [molecules.get_property(spec,'dipole_strength',True) for spec in molecules.active_species]
    ))
    dipole_moment *= dipole_multiplier

    reduced_mass = np.hstack(
        [molecules.get_property(spec,'reduced_mass',True) for spec in molecules.active_species]
    )

    V = molecules.V

    #omega_m = np.tile(omega_m, 2)
    #dipole_moment = np.tile(dipole_moment, 2)    #reduced_mass = np.tile(reduced_mass, 2)

    ### Validating the mean field coefficient ###
    if isinstance(mean_field_coefficient, float):
        ckl = mean_field_coefficient * np.ones((4, len(cavity_frequency)))

    elif isinstance(mean_field_coefficient, tuple):
        assert len(mean_field_coefficient) == 4

        ckl = []
        for coef in mean_field_coefficient:
            if isinstance(coef, np.ndarray):
                assert len(coef) == len(cavity_frequency)
            elif isinstance(coef, float):
                coef = np.ones(len(cavity_frequency)) * coef
            else: raise Exception("Unexpected mean_field_coefficient element of type:", type(coef))

            ckl.append(coef)

    else:raise Exception("Unexpected mean_field_coefficient element of type:", type(coef))

    ### Calculating degree of freedom (dof) and size of the Hessian matrix ###
    vib_dof = len(omega_m)
    em_dof = 2
    tot_dof = vib_dof + em_dof

    def hessian(omega_cav, re_fte, im_fte, re_ftm, im_ftm):

        hessian = np.zeros((2 * tot_dof, 2 * tot_dof))

        # Fill the diagonal of the hessian matrix
        coef = 2 * np.sqrt(np.pi) * dipole_moment * np.sqrt(reduced_mass * omega_m / V)

        dse = 4 * coef * coef * (re_fte**2 + im_fte**2 + re_ftm**2 + im_ftm**2)

        diagonal = np.hstack([
            reduced_mass * omega_m**2 + dse,
            np.array([omega_cav, omega_cav])**2,
            1 / reduced_mass,
            np.ones(2)
            ])

        np.fill_diagonal(hessian, diagonal)

        # Dipole self energy and transverse dipole - dipole interaction
        #dse = 2 * np.outer(coef, coef) * (re_fte**2 + im_fte**2 + re_ftm**2 + im_ftm**2)
        #np.fill_diagonal(dse, np.diag(dse) * 2)

        # Q - Q light-matter coupling
        qq = np.vstack([
            2 * omega_cav * re_fte * coef,
            2 * omega_cav * re_ftm * coef 
        ])

        # P - Q light-matter coupling
        pq = np.vstack([
            -2 * im_fte * coef,
            -2 * im_ftm * coef 
        ])

        #hessian[:vib_dof, :vib_dof] += dse

        hessian[:vib_dof, vib_dof: vib_dof + em_dof] = qq.T
        hessian[vib_dof:vib_dof + em_dof, :vib_dof] = qq

        hessian[:vib_dof, tot_dof+vib_dof:] = pq.T
        hessian[tot_dof+vib_dof:, :vib_dof] = pq

        return hessian

    def williamson(hessian):

        n = int(hessian.shape[0] / 2)

        JH = np.zeros(hessian.shape)
        JH[:n,:n] =  hessian[n:,:n] 
        JH[n:,n:] = -hessian[:n,n:] 
        JH[n:,:n] = -hessian[:n,:n]
        JH[:n,n:] =  hessian[n:,n:]

        np.linalg.cholesky(hessian)

        omega, _ = np.linalg.eig(JH) 

        assert np.isclose(np.sum(np.real(omega)), 0) 
        omega = np.imag(omega)

        assert np.all(np.sort(omega[omega > 0]) == np.sort(-omega[omega < 0]))
        omega = omega[omega > 0]

        assert omega.shape[0] == int(hessian.shape[0] / 2)
        return omega

    bare_frequency = []
    polariton_frequency = []
    for i,w in enumerate(cavity_frequency):

        bare_frequency.append(
                np.hstack([omega_m, np.array([w,w])])
                )

        H = hessian(w, ckl[0][i], ckl[1][i], ckl[2][i], ckl[3][i])

        polariton_frequency.append(williamson(H))

    return np.array(bare_frequency), np.array(polariton_frequency)
