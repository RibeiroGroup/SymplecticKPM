############################################
# RUNNING SCRIPT FOR SYSTEM #1 #############
############################################

import argparse
import sys, os

sys.path.append(os.getcwd() + '/core')

import phonon as PHON
import electromagnetic as EM
import kpm as KPM
import polariton as POL

parser = argparse.ArgumentParser()

parser.add_argument('seed', type = int)
parser.add_argument(
    '--run_williamson', '-d', type = bool, default = False, help = 'run Williamson'
    )
parser.add_argument(
    '--run_kpm1', '-k1', type = bool, default = False, help = 'Run KPM1 (the original one)'
    )
parser.add_argument(
    '--run_kpm2', '-k2', type = bool, default = False help = 'Run KPM2 (the faster one)'
    )

args = parser.parse_args()

if args.run_williamson and args.run_kpm1 and args.run_kpm2:
    preview_mode = True
else:
    preview_mode = False

##############################################
# Phonon Frequency and Number of Grid points #
##############################################

# Using MgO transverse optical mode from literature
wM = 400 # 1/cm
wM_ = CONST.convert_wavenmber(wM)

N_phonon = 400

# distance between two grid points
a = 7.96 * 1e4

#######################################
# Cavity dimension and initialization #
#######################################

Lz = EM.calculate_cavity_length(wM)

Lx = Ly = Lz * 200

field = EM.OpticalCavity(Lx = Lx, Ly = Ly, Lz = Lz)

################## 
# Field k-vector #
##################

kvector = np.array([[i,0,1] for i in range(N_phonon // 2)])

field.calculate_kvector(kvector)

#########################
# Photon initialization #
#########################

phonon = PHON.Phonon(
    cavity_box = (Lx, Ly, Lz), a = a, Nx = N_phonon, Ny = 1, Nz = 1,
    mass = red_mass, frequency = wM_, random_seed = args.seed
)


