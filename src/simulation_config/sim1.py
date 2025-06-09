# general parameters
T = 298

# CAVITY settings
Lx = 2e7
Ly = 2e7
# Lz will be calculated based on the cavity base frequency
cavity_frequency = 500

# MOLECULE settings
output_dict = {
    'B': "gaussian_output/benzenef.out",
    'BI': "gaussian_output/bzcomplexf.out",
}
compositions = {
    'B' : 100,
    'I' : 0,
    'BI': 0
}
