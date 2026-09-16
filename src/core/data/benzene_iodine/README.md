# Benzene–iodine Gaussian data

These original Gaussian outputs were copied from the legacy
`chemeq_optcav/src/gaussian_output` directory:

- `benzenef.out`: benzene (`B`), 30 vibrational modes.
- `iodine.out`: molecular iodine (`I`, I2), one IR-inactive vibrational mode.
- `bzcomplexf.out`: benzene–iodine complex (`BI`), 36 vibrational modes.

`core.benzene_iodine` resolves these files relative to its own location, so
loading them does not depend on the working directory or the legacy repository.
The full outputs retain electronic energies and rotational properties needed
for thermodynamic calculations, as well as the vibrational data.

The reader converts frequencies, masses, transition dipoles, and dipole
strengths to atomic units. Electronic energies are already in Hartree;
rotational temperatures stay in kelvin and IR intensities in km/mol.
Iodine has no printed transition vectors and zero dipole strength; its
transition vector is represented explicitly as zero.
