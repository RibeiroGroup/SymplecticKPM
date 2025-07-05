# META parameters
output = 'pickle_jar/out2_3'
runtype = 'multiple_cavity_frequency'

random_seed = 1507
T = 298

# CAVITY settings
Lx = 2e5
Ly = 2e5
# Lz will be calculated based on the cavity base frequency (1/cm)
cavity_frequency = 1000

max_qx = 200
max_qy = 0
max_kz = 1

tm0_mode = False

# MOLECULE settings
output_dict = {
    'B': "gaussian_output/benzenef.out",
    'I': "gaussian_output/iodine.out",
    'BI': "gaussian_output/bzcomplexf.out",
}
N_B = 150
N_BI = 0
compositions = {
    'B' : N_B,
    'I' : N_B,
    'BI': N_BI
}
molecule_active_frequency = None
intensity_threshold = 5
dipole_threshold = 0

# INTERACTION parameters
# real molar is parameter used to calculate the coupling strength
real_molar = 5e-3
# dipole - dipole interaction
dipole_interaction = True

