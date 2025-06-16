# META parameters
random_seed = 610
T = 298

# CAVITY settings
Lx = 2e6
Ly = 2e6
# Lz will be calculated based on the cavity base frequency (1/cm)
cavity_frequency = 1000

max_qx = 10
max_qy = 0
max_kz = 1

tm0_mode = False

# MOLECULE settings
output_dict = {
    'B': "gaussian_output/benzenef.out",
    'I': "gaussian_output/iodine.out",
    'BI': "gaussian_output/bzcomplexf.out",
}
N_B = 100
N_BI = 0
compositions = {
    'B' : N_B,
    'I' : N_B,
    'BI': N_BI
}
maximum_sites = N_B + N_BI
molecule_active_frequency = None

real_molar = 1e-3

#LIGHT-MATTER COUPLING settings
