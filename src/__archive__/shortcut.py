import numpy as np

import core.molecule as MOL
import src.core._electromagnetic as EM

output_dict = {
    'B': "gaussian_output/benzenef.out",
    'I': "gaussian_output/iodine.out",
    'BI': "gaussian_output/bzcomplexf.out",
}

def quick_init(
    mol_dim, compositions, cav_dim,
    active_frequency = None, intensity_threshold = 20
    ):
    
    assert len(mol_dim) == 3
    assert len(cav_dim) == 3

    Lx, Ly, Lz = mol_dim
    molecules = MOL.MoleculeEnsemble(
        Lx = Lx, Ly = Ly, Lz = Lz, 
        compositions = compositions,
        gaussian_output_path = output_dict,
        active_frequency = active_frequency, 
        intensity_threshold = intensity_threshold
    )

    Lx, Ly, Lz = cav_dim
    cavity = EM.MultimodeOpticalCavity(Lx = Lx, Ly = Ly, Lz = Lz)

    return molecules , cavity
