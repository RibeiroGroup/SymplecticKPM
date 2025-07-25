#######################
### META parameters ###
#######################
#output = 'pickle_jar/delete_this'
output = 'pickle_jar/out_b512_1478_tm0_200'
runtype = 'multiple_cavity_frequency'

random_seed = 101
T = 298

#######################
### CAVITY settings ###
#######################
Lx = 2e7
Ly = 2e7
# Lz will be calculated based on the cavity base frequency (1/cm)
cavity_frequency = 1478

pace = 10

max_nx = 200 * pace
max_ny = 0
max_nz = 1

tm0_mode = True
tm0_pace = 1

max_nx0 = 156 * tm0_pace
max_ny0 = 0

#########################
### MOLECULE settings ###
#########################
output_dict = {
    'B': "gaussian_output/benzenef.out",
    'I': "gaussian_output/iodine.out",
    'BI': "gaussian_output/bzcomplexf.out",
}
N_B = 512
N_BI = 0
compositions = {
    'B' : N_B,
    'I' : N_B,
    'BI': N_BI
}
molecule_active_frequency = None
dipole_threshold = 0
intensity_threshold = 20

# INTERACTION parameters
# real molar is parameter used to calculate the coupling strength
real_molar = 5e-3
# dipole - dipole interaction
dipole_interaction = True

