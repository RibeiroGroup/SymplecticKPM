import numpy as np

def mean_field_coefficient(cavity, rotation_matrix_sampler, N = 1000):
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
    mc_position = np.hstack([
        np.random.uniform(low=0,high=cavity.Lx,size=(N,1)),
        np.random.uniform(low=0,high=cavity.Ly,size=(N,1)),
        np.random.uniform(low=0,high=cavity.Lz,size=(N,1)),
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

def full_mean_field(
    molecules, field, dipole_scalar, mean_field_coefficient,
    dipole_interaction = False,
    verbose = False
    ):

    g = dipole_scalar

    assert len(mean_field_coefficient) == 4
    for coef in mean_field_coefficient:
        assert len(coef) == len(cavity.omega)

    frequency = 

    hessian = np.zeros()
