# META parameters
output = 'pickle_jar/out_ac_b678'
runtype = 'single'

random_seed = 610
T = 298

# CAVITY settings
Lx = 1e7
Ly = 1e7
# Lz will be calculated based on the cavity base frequency (1/cm)
cavity_frequency = 200

max_qx = 99
max_qy = 0
max_kz = 1

tm0_mode = False

# MOLECULE settings
output_dict = {
    'B': "gaussian_output/benzenef.out",
    'I': "gaussian_output/iodine.out",
    'BI': "gaussian_output/bzcomplexf.out",
}
N_B = 200
N_BI = 0
compositions = {
    'B' : N_B,
    'I' : N_B,
    'BI': N_BI
}
molecule_active_frequency = 678
dipole_threshold = 0
intensity_threshold = 0

# INTERACTION parameters
# real molar is parameter used to calculate the coupling strength
real_molar = 1e-2
# dipole - dipole interaction
dipole_interaction = True

