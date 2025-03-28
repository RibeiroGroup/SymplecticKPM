import args
import numpy as np
import matplotlib.pyplot as plt

import hessian as HESSIAN
import molecule as MOL
import electromagnetic as EM

def get_avoided_crossing(
    reaction, field, coupling_strength,
    mode_function_val, branches = False,
    terminate_on_undefine_hessian = False
    ):

    while True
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
            coupling_strength = coupling_strength / 10
            print('Undefined Hesian. Divide coupling strength by 10 to', coupling_strength)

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
    args = parser.parse_args(
        '--freq','f'
        )

    Lx = 5e6
    Ly = 5e6
    Lz = np.pi * 1 / (CONST.convert_wavenumber(args.freq) / CONST.c)

    OUTROOT = 'gaussian_output/'

    modef = MOL.active_mode_identifier_generator(
        active_freq = [3111],  #, 3103
        mu_threshold = 10, freq_threshold = 3
    )

    reaction = MOL.ReactionEnsemble(
        Lx=Lx, Ly=Ly, Lz=Lz,
        reaction='B+I->BI', 
        decompositions = {'B':100, 'I':0, 'BI':0},
        gaussian_output_path = {
            'B': OUTROOT + 'benzenef.out', 
            'I': OUTROOT + 'iodine.out', 
            'BI': OUTROOT + 'bzcomplexf.out', 
        }
    ) 




