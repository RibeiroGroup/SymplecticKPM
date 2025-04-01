import argparse
import numpy as np
import matplotlib.pyplot as plt

import constant as CONST
import hessian as HESSIAN
import molecule as MOL
import electromagnetic as EM

def get_avoided_crossing(
    reaction, field, coupling_strength,
    mode_function_val, branches = False,
    terminate_on_undefine_hessian = False
    ):

    while True:
        hessian = HESSIAN.get(
            reaction=reaction, field=field,
            coupling_strength=coupling_strength,
            mode_function_val=mode_function_val,
            )
        eigval, _ = np.linalg.eig(hessian)

        if np.all(eigval > 0): 
            break
        elif terminate_on_undefine_hessian:
            raise Exception('Generated Hessian is undefined! Reduced the coupling strength!')
        else:
            coupling_strength = coupling_strength / 2
            print('Undefined Hesian. Divide coupling strength by 2 to', coupling_strength)

    n = int(hessian.shape[0] / 2)
    J = np.zeros(hessian.shape)
    J[:n , n:] = np.eye(n)
    J[n: , :n] = -np.eye(n)
    JH = np.matmul(J, hessian)

    omega, _ = np.linalg.eig(JH)
    omega = np.imag(omega)
    omega = omega[omega >= 0]
    assert len(omega) == n

    return omega

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--cavity_mode','-c', type = float
        )

    args = parser.parse_args()

    OUTROOT = 'gaussian_output/'

    # molecules compositions
    N0 = 100
    x = 0
    T = 100
    assert x <= N0
    compositions = {'B':N0, 'I':N0, 'BI':N0 - x}

    # cavity setup
    kvector_int = EM.generate_kvector_int(10)

    Lx = 5e6
    Ly = 5e6
    Lz = np.pi * 1 / (CONST.convert_wavenumber(args.cavity_mode) / CONST.c)

    modef = MOL.active_mode_identifier_generator(
        active_freq = [args.cavity_mode],  #, 3103
        mu_threshold = 10, freq_threshold = 3
    )

    reaction = MOL.ReactionEnsemble(
        Lx=Lx, Ly=Ly, Lz=Lz, T=T,
        reaction='B+I->BI', 
        compositions = compositions,
        gaussian_output_path = {
            'B': OUTROOT + 'benzenef.out', 
            'I': OUTROOT + 'iodine.out', 
            'BI': OUTROOT + 'bzcomplexf.out'}, 
        maximum_sites = N0,
        active_mode_identifier = modef 
        )

    cavity = EM.MultimodeOpticalCavity(
        Lx=Lx, Ly=Ly, Lz=Lz, k_vector_int=kvector_int
    )

    Cm = reaction.get_molar()
    modefval = cavity.eval_mode_function(reaction)

    omega = get_avoided_crossing(
        reaction=reaction, field = cavity,
        coupling_strength = 5e-1 / np.sqrt(Cm), 
        mode_function_val = modefval
        )



