import argparse
import numpy as np
import matplotlib.pyplot as plt
from extract_gaussian_out import read_gaussian_out

parser = argparse.ArgumentParser()
parser.add_argument('root')

parser.add_argument('--path_a', '-a')
parser.add_argument('--path_b', '-b')

parser.add_argument('--name_a', '-na')
parser.add_argument('--name_b', '-nb')

parser.add_argument('--figure_name', '-f')

args = parser.parse_args()

freq = np.linspace(10,3300, 10000)

def lorentzian(freq_array, peak, intensity, width = 4):
    x = (freq_array - peak)/width
    return intensity / (1 + x**2)

fig, ax = plt.subplots(2,figsize = (6,4))
linestyles = ['dashdot', '--']

species_dict = {
    args.name_a:read_gaussian_out(args.root + '/' + args.path_a),
    args.name_b:read_gaussian_out(args.root + '/' + args.path_b)
    }

for j, (mol, result) in enumerate(species_dict.items()):
    lineshape = np.zeros(10000)
    dipole_shape = np.zeros(10000)
    for i,peak in enumerate(result['frequency']):
        intensity = result['intensity'][i]
        lineshape += lorentzian(
            freq, peak, intensity
        ) 
        dipole = np.sqrt(result['dipole_strength'][i])
        dipole_shape += lorentzian(
            freq, peak, dipole
        ) 

    ax[0].plot(freq, lineshape, label = mol, linestyle = linestyles[j])
    ax[1].plot(freq, dipole_shape, label = mol, linestyle = linestyles[j])

ax[0].set_xlim(10,3300)
ax[1].set_xlim(10,3300)

ax[0].set_ylabel('IR intensity')
ax[1].set_ylabel(f'Transition dipole \nmagnitude')
ax[1].set_xlabel('Frequency (1/cm)')


ax[0].legend()
fig.savefig('gaussian_spectra/'+args.figure_name+'.jpeg', dpi=600)
