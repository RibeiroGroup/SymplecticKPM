"""Single-oscillator molecules arranged on parallel yz layers."""

import numpy as np
from scipy.constants import c as speed_of_light, elementary_charge

from core import constant as CONST
from core.molecules import EnsembleWCO6Hessian, generate_hessian_matrix
from core.precision import resolve_precision


class GeneralMolecularEnsemble:
    """Molecular layers sharing one randomly sampled, ordered yz grid.

    Parameters
    ----------
    dimensions : array_like, shape (3,)
        Box lengths (x, y, z) in Bohr.
    frequencies : array_like, shape (n_layers, population)
        Positive oscillator frequencies in cm^-1.
    dipole_moment : float
        Nonnegative transition dipole magnitude in Debye.
    population : int
        Number of molecules per layer; each molecule has one oscillator.
    mass : float
        Positive reduced mass in amu, shared by all oscillators.
    x_coordinates : array_like, shape (n_layers,)
        Distinct layer positions in Bohr inside the box. Their input order
        determines the layer order of all flattened oscillator arrays.
    random_seed : int, optional
        Seed for shared yz positions and independent isotropic orientations.
    dtype : numpy.dtype, optional
        Complex precision; defaults to complex128.

    Notes
    -----
    ``frequencies``, ``masses``, ``dipole_moments``, and ``dipole_vectors``
    are stored in atomic units. ``u`` contains unit directions. Coupled
    Hessians still require an explicit microscopic ``coupling_strength``;
    they do not automatically use the stored dipole magnitudes.
    """

    def __init__(self, dimensions, frequencies, dipole_moment, population,
                 mass, x_coordinates, random_seed=None, dtype=np.complex128):
        self.precision = resolve_precision(dtype)
        self.real_dtype = self.precision.real_dtype
        self.complex_dtype = self.precision.complex_dtype
        self.dtype = self.complex_dtype
        self.dimensions = np.array(dimensions, dtype=self.real_dtype, copy=True)
        if (self.dimensions.shape != (3,)
                or not np.all(np.isfinite(self.dimensions))
                or np.any(self.dimensions <= 0)):
            raise ValueError("dimensions must contain three finite positive lengths")
        self.Lx, self.Ly, self.Lz = self.dimensions
        if (isinstance(population, (bool, np.bool_))
                or not isinstance(population, (int, np.integer)) or population < 1):
            raise ValueError("population must be a positive integer")
        self.population = int(population)
        self.x_coordinates = np.array(x_coordinates, dtype=self.real_dtype, copy=True)
        if (self.x_coordinates.ndim != 1 or self.x_coordinates.size == 0
                or not np.all(np.isfinite(self.x_coordinates))
                or np.any(self.x_coordinates < 0)
                or np.any(self.x_coordinates > self.Lx)):
            raise ValueError("x_coordinates must be a nonempty 1D array inside the box")
        self.N_layer = len(self.x_coordinates)
        self.N_molecule = self.N_layer * self.population
        self._position_ref = 0.5 * self.dimensions
        self._position_scale = 2 * np.pi / (self.dimensions * (1 + 1e-12))
        scaled_x = (self.x_coordinates - self._position_ref[0]) * self._position_scale[0]
        # Match hessian.py's grouping tolerance so layers cannot be merged
        # silently when it extracts the shared-yz geometry.
        for i, x in enumerate(scaled_x):
            if np.any(np.isclose(x, scaled_x[:i])):
                raise ValueError("x_coordinates must be distinct at the Hessian grouping tolerance")

        frequencies_cm = np.asarray(frequencies, dtype=self.real_dtype)
        if (frequencies_cm.shape != (self.N_layer, self.population)
                or not np.all(np.isfinite(frequencies_cm))
                or np.any(frequencies_cm <= 0)):
            raise ValueError("frequencies must be positive with shape (n_layers, population)")
        self.frequencies_cm = frequencies_cm.copy()
        self.frequencies = CONST.convert_wavenumber(frequencies_cm).reshape(-1).astype(self.real_dtype)
        if np.ndim(mass) != 0 or not np.isfinite(mass) or mass <= 0:
            raise ValueError("mass must be a finite positive scalar in amu")
        self.mass_amu = float(mass)
        self.masses = np.full(len(self), CONST.convert_mass(mass), dtype=self.real_dtype)
        self.pinning = self.masses * self.frequencies**2
        if (np.ndim(dipole_moment) != 0 or not np.isfinite(dipole_moment)
                or dipole_moment < 0):
            raise ValueError("dipole_moment must be a finite nonnegative scalar in Debye")
        self.dipole_moment_debye = float(dipole_moment)
        # One Debye = 10^-21 / c_SI coulomb metres.
        dipole_au = self.dipole_moment_debye * 1e-21 / speed_of_light / (elementary_charge * CONST.a0)
        self.dipole_moments = np.full(len(self), dipole_au, dtype=self.real_dtype)

        self.rng = np.random.default_rng(random_seed)
        yz = self.rng.uniform(size=(self.population, 2)) * self.dimensions[1:]
        positions = np.empty((self.N_layer, self.population, 3), dtype=self.real_dtype)
        positions[:, :, 0] = self.x_coordinates[:, None]
        positions[:, :, 1:] = yz[None, :, :]
        self._scaled_R = self._scale_positions(positions.reshape(-1, 3))
        self.scaled_molecule_positions = self._scaled_R.copy()
        # Uniform azimuth and uniform cos(theta) sample the sphere isotropically.
        cos_theta = self.rng.uniform(-1, 1, size=len(self))
        azimuth = self.rng.uniform(0, 2 * np.pi, size=len(self))
        sin_theta = np.sqrt(1 - cos_theta**2)
        self.u = np.column_stack((sin_theta * np.cos(azimuth),
                                  sin_theta * np.sin(azimuth), cos_theta)).astype(self.real_dtype)
        self.dipole_vectors = self.dipole_moments[:, None] * self.u

    def __len__(self):
        return self.N_molecule

    def _scale_positions(self, positions):
        return (np.asarray(positions, dtype=self.real_dtype) - self._position_ref) * self._position_scale

    def scaled_to_original_positions(self, scaled_positions=None):
        if scaled_positions is None:
            scaled_positions = self._scaled_R
        return np.asarray(scaled_positions, dtype=self.real_dtype) / self._position_scale + self._position_ref

    @property
    def R(self):
        return self.scaled_to_original_positions()

    @property
    def molecule_positions(self):
        return self.R

    def atom_positions(self):
        return self.R

    def scaled_atom_positions(self):
        return self._scaled_R.copy()

    def get_hessian(self, form, dtype=None, backend="numpy"):
        dtype = self.dtype if dtype is None else dtype
        if form == "matrix":
            return generate_hessian_matrix(self.frequencies, self.masses, dtype=dtype)
        if form == "operator":
            return EnsembleWCO6Hessian(self.frequencies, self.masses, dtype=dtype, backend=backend)
        raise ValueError(f"Unsupported Hessian form: {form}")
