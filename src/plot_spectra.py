import numpy as np
import matplotlib.pyplot as plt
from extract_gaussian_out import read_gaussian_out

benzene_result = read_gaussian_out('gaussian_output/mesitylenef.out')
bzcom_result = read_gaussian_out('gaussian_output/mesicomplexf.out')

freq = np.linspace(10,3300, 10000)

def lorentzian(freq_array, peak, intensity, width = 4):
    x = (freq_array - peak)/width
    return intensity / (1 + x**2)

fig, ax = plt.subplots(2,figsize = (6,4))
linestyles = ['dashdot', '--']

for j, (mol, result) in enumerate({'complex':bzcom_result,'benzene':benzene_result}.items()):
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
fig.savefig('gaussian_spectra/spectra.jpeg', dpi=600)
