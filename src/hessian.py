import copy
import numpy as np

def get(
    reaction, field, coupling_strength = 1, mode_function_val = None
    ):

    g = coupling_strength
    V = reaction.box_dim[0] * reaction.box_dim[1] * reaction.box_dim[2]

    # get the sum of product of molecules and their #normal_modes
    N_ = 0
    for spec in reaction.active_species:
        N_ += len(reaction.get_modes(active = True, species = spec)) * reaction.compositions[spec] 
    
    # get the number of polarization for all k-vector
    K_ = field.n_modes * 2

    # get the size of the Hessian matrix
    H_dim2 = (N_ + K_)
    H_dim = H_dim2 * 2

    """
    repeat_sites = [np.sum(reaction.active_modes[occ]) for occ in reaction.occupations]
    sites = np.repeat(reaction.sites, repeat_sites, axis = 0)
    mode_function_val = field.eval_mode_function(sites).reshape(K_, -1 , 3)
    """

    if mode_function_val:
        assert mode_function_val_.shape == (K_, N_, 3)
        mode_function_val_ = mode_function_val
    elif mode_function_val == None:
        # evaluate the mode function for all sites in the ReactionEnsemble (K x 2 x N_ x 3)
        # K is the number of k-vector
        # reshape to K_ x N_ x 3 == K*2 x N_ x 3
        mode_function_val_ = field.eval_mode_function(reaction.sites).reshape(K_, -1 , 3)
    else: raise Exception

    #Since the molecule occupied the site may has more than one normal mode, we need to
    #repeat the data to shape 
    #        SUM_{all_sites} (#normal_modes_of_mol_in_site) X 3 == N_
    mode_function_val_ = mode_function_val_[:,:len(reaction.occupations),:]
    repeat_sites = [np.sum(reaction.active_modes[occ]) for occ in reaction.occupations]
    mode_function_val = np.repeat(mode_function_val_, repeat_sites, axis = 1)

    H = np.zeros((H_dim, H_dim), dtype = np.complex128)

    ################
    ### DIAGONAL ###
    ################

    dqdqF, dpdpF = reaction.get_hessian_diag()
    dqdqk, dpdpk = field.get_hessian_diag()

    diag = np.hstack([dqdqF, dqdqk, dpdpF, dpdpk])
    assert diag.shape[0] == H_dim

    np.fill_diagonal(H, diag)

    ####################################
    ### Q - Q interaction (B2) block ###
    ####################################

    _, data = reaction.get_dipole_active_data()
    mu = data['dipole_moment']
    omega_F = data['frequency']
    M = data['reduced_mass']

    # calculating \mu \cdot (f + f^*) by einsum
    mu_dot_FpF = np.einsum(
        'kni,ni->kn', mode_function_val + np.conjugate(mode_function_val), mu
    )

    omega_k = field.get_omega()
    omega_k = np.tile(omega_k[:,np.newaxis], (1, N_))
    omega_F = np.tile(omega_F[np.newaxis,:],(K_, 1))
    M = np.tile(M[np.newaxis,:],(K_, 1))

    B2T = g * 2 * omega_k * np.sqrt(M * omega_F / V) * mu_dot_FpF

    H[N_:N_+K_ , 0:N_] = B2T
    H[0:N_ , N_:N_+K_] = B2T.T

    ####################################
    ### Q - P interaction (B3) block ###
    ####################################

    mu_dot_FmF = np.einsum(
        'kni,ni->kn', mode_function_val - np.conjugate(mode_function_val), mu
    )#.reshape(K_, N_)

    B3T = g * 2j * np.sqrt(M * omega_F / V) * mu_dot_FmF

    H[H_dim2+N_: , 0:N_] = B3T
    H[0:N_ , H_dim2+N_:] = B3T.T

    ####################################
    ###  DSE interaction (B1) block  ###
    ####################################

    # calculate mu dot F and F conjugate, each have shape K x N
    mu_dot_F = np.einsum(
        'kni,ni->kn', mode_function_val, mu
    )
    mu_dot_FT = np.einsum(
        'kni,ni->kn', np.conjugate(mode_function_val), mu
    )

    omega_F = data['frequency']
    M = data['reduced_mass']
    coef_ = np.sqrt(np.einsum('i,j->ij',M, M) * np.einsum('i,j->ij',omega_F, omega_F))/V

    B3 = g**2 * 4 * coef_ * np.real( np.einsum('kn,km->nm',mu_dot_F, mu_dot_FT) )

    H[0:N_ , 0:N_] += B3

    return H
