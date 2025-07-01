import argparse
import re
import numpy as np

def read_gaussian_out(PATH):
    with open(PATH,'r') as handle:
       lines = handle.readlines()

    number_pattern = r'[-+]?\d*\.\d+|\d+\.?'

    frequencies = []
    ir_intensity = []
    dip_strength = []
    dip_trans_moment = []
    red_masses = []

    for i, line in enumerate(lines):
        if 'SCF Done' in line:
            # for each line with "SCF Done", look for all numbers in the line
            numbers_in_SCF_done_line = re.findall(number_pattern, line)

        if 'Frequencies' in line:
            numbers_in_freq_lines = re.findall(number_pattern, line)
            assert len(numbers_in_freq_lines) <= 3
            frequencies += [float(freq) for freq in numbers_in_freq_lines]

        if 'IR Inten' in line:
            numbers_in_irinten_lines = re.findall(number_pattern, line)
            assert len(numbers_in_freq_lines) == len(numbers_in_irinten_lines)
            ir_intensity += [float(inten) for inten in numbers_in_irinten_lines]

        if 'Dip. str.' in line:
            numbers_in_dipstr_lines = re.findall(number_pattern, line)
            assert len(numbers_in_freq_lines) == len(numbers_in_dipstr_lines)
            dip_strength += [float(dip) for dip in numbers_in_dipstr_lines]

        if 'Red. masses' in line:
            numbers_in_redmass_lines = re.findall(number_pattern, line)
            assert len(numbers_in_freq_lines) == len(numbers_in_redmass_lines)
            red_masses += [float(mass) for mass in numbers_in_redmass_lines]

        if 'Electric dipole transition moment' in line:
            numbers_in_ediptran_lines = (line.split(':')[1]).split()
            numbers_in_ediptran_lines = [float(num.replace('D','e')) for num in numbers_in_ediptran_lines]
            assert len(numbers_in_ediptran_lines) == 3
            dip_trans_moment += [[float(dip) for dip in numbers_in_ediptran_lines]]

        if 'Rotational temperature' in line:
            numbers_in_rottemp_line = re.findall(number_pattern, line)
            rotational_temperature = [float(num) for num in numbers_in_rottemp_line]

        if 'Molecular mass' in line:
            numbers_in_line = re.findall(number_pattern, line)
            assert len(numbers_in_line) == 1
            molecular_mass = float(numbers_in_line[0])

        if 'Rotational symmetry number' in line:
            numbers_in_line = re.findall(number_pattern, line)
            assert len(numbers_in_line) == 1
            rot_sym_number = float(numbers_in_line[0])

    assert len(numbers_in_SCF_done_line) <= 3
    if len(numbers_in_SCF_done_line) == 3:
        scf_energy = float(numbers_in_SCF_done_line[1])

    result = {
        'energy':scf_energy,
        'frequency': np.array(frequencies),
        'intensity':np.array(ir_intensity),
        'reduced_mass':np.array(red_masses),
        'dipole_strength':np.array(dip_strength),
        'dipole_moment':np.array(dip_trans_moment),
        'rotational_temperature':np.array(rotational_temperature),
        'rotational_symmetry_number':rot_sym_number,
        'molecular_mass':molecular_mass
        }

    return result

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('path')

    args = parser.parse_args()

    result = read_gaussian_out(args.path)
    print('Final SCF energy (au): ', result['energy'])
    print('molecular mass (amu)', result['molecular_mass'])
    print(result['rotational_temperature'])
    print(result['rotational_symmetry_number'])
    print('Frequency (cm^{-1}) & IR intensity & dipolar strength (esu^2 cm^2) & Reduced mass (amu)')
    for i,freq in enumerate(result['frequency']):
        print('{:.3f} & {:.3f} & {:.3f} & {:.3f}'.format(
            freq, result['intensity'][i], result['dipole_strength'][i], result['reduced_mass'][i]
        ))
        try:
            print(result['dipole_moment'][i])
        except IndexError:
            print('Warning! No dipole data found!')
